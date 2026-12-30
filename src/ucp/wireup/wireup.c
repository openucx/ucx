/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "wireup.h"
#include "address.h"
#include "wireup_cm.h"
#include "wireup_ep.h"

#include <ucs/async/async.h>
#include <ucs/datastruct/queue.h>
#include <ucp/core/ucp_ep.h>
#include <ucp/core/ucp_listener.h>
#include <ucp/core/ucp_proxy_ep.h>
#include <ucp/core/ucp_worker.h>
#include <ucp/proto/proto_common.h>
#include <ucs/sys/iovec.h>
#include <ucp/tag/eager.h>
#include <ucp/rndv/proto_rndv.h>

#include <ucp/core/ucp_request.inl>
#include <ucp/proto/proto_am.inl>

/*
 * Description of the protocol in UCX wiki:
 * https://github.com/openucx/ucx/wiki/Connection-establishment
 */


/* Validate wireup message, implemented as a macro to prevent static checker
 * warnings */
#define UCP_WIREUP_MSG_CHECK(_msg, _ep, _msg_type) \
    do { \
        ucs_assert((_msg)->type == (_msg_type)); \
        if ((_msg_type) == UCP_WIREUP_MSG_REQUEST) { \
            ucs_assert(((_msg)->dst_ep_id == UCS_PTR_MAP_KEY_INVALID) != \
                       ((_ep) != NULL)); \
        } else { \
            ucs_assert((_msg)->dst_ep_id != UCS_PTR_MAP_KEY_INVALID); \
            ucs_assert((_ep) != NULL); \
        } \
    } while (0)


size_t ucp_wireup_msg_pack(void *dest, void *arg)
{
    struct iovec *wireup_msg_iov = (struct iovec*)arg;

    return ucs_iov_copy(wireup_msg_iov, 2, 0, dest,
                        wireup_msg_iov[0].iov_len + wireup_msg_iov[1].iov_len,
                        UCS_IOV_COPY_TO_BUF);
}

const char* ucp_wireup_msg_str(uint8_t msg_type)
{
    switch (msg_type) {
    case UCP_WIREUP_MSG_PRE_REQUEST:
        return "PRE_REQ";
    case UCP_WIREUP_MSG_REQUEST:
        return "REQ";
    case UCP_WIREUP_MSG_REPLY:
        return "REP";
    case UCP_WIREUP_MSG_ACK:
        return "ACK";
    case UCP_WIREUP_MSG_EP_CHECK:
        return "EP_CHECK";
    case UCP_WIREUP_MSG_EP_REMOVED:
        return "EP_REMOVED";
    case UCP_WIREUP_MSG_LANES_ADDR_REQUEST:
        return "LANES_ADDR_REQ";
    case UCP_WIREUP_MSG_LANES_ADDR_REPLY:
        return "LANES_ADDR_REP";
    case UCP_WIREUP_MSG_LANES_ADDR_ACK:
        return "LANES_ADDR_ACK";
    default:
        return "<unknown>";
    }
}

static int ucp_wireup_msg_is_lanes_addr(uint8_t msg_type)
{
    return (msg_type == UCP_WIREUP_MSG_LANES_ADDR_REQUEST) ||
           (msg_type == UCP_WIREUP_MSG_LANES_ADDR_REPLY) ||
           (msg_type == UCP_WIREUP_MSG_LANES_ADDR_ACK);
}

static ucp_lane_index_t ucp_wireup_get_msg_lane(ucp_ep_h ep, uint8_t msg_type)
{
    ucp_context_h   context    = ep->worker->context;
    ucp_ep_config_t *ep_config = ucp_ep_config(ep);
    ucp_lane_index_t lane, fallback_lane;

    if ((msg_type == UCP_WIREUP_MSG_ACK) ||
        ucp_wireup_msg_is_lanes_addr(msg_type)) {
        /* Post-failover, wireup_msg_lane may itself be failed - prefer the
         * re-selected operable AM lane. */
        lane          = ep_config->key.am_lane;
        fallback_lane = ep_config->key.wireup_msg_lane;
    } else {
        /* for request/response, try wireup_msg_lane first */
        lane          = ep_config->key.wireup_msg_lane;
        fallback_lane = ep_config->key.am_lane;
    }

    if (lane == UCP_NULL_LANE) {
        lane = fallback_lane;
    }

    if (lane == UCP_NULL_LANE) {
        ucs_fatal("ep %p to %s: could not find a lane to send CONN_%s%s",
                  ep, ucp_ep_peer_name(ep), ucp_wireup_msg_str(msg_type),
                  context->config.ext.unified_mode ?
                  ". try to set UCX_UNIFIED_MODE=n." : "");
    }

    return lane;
}

static inline ucp_rsc_index_t
ucp_wireup_ep_get_rsc_index(ucp_ep_h ep, ucp_lane_index_t lane)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);

    return ucp_wireup_ep_test(uct_ep)?
              ucp_wireup_ep_get_msg_rsc_index(ucp_wireup_ep(uct_ep)) :
              ucp_ep_get_rsc_index(ep, lane);
}

ucs_status_t ucp_wireup_msg_progress(uct_pending_req_t *self)
{
    ucp_request_t *req    = ucs_container_of(self, ucp_request_t, send.uct);
    ucp_ep_h ep           = req->send.ep;
    ucp_context_h context = ep->worker->context;
    ucs_status_t status;
    ssize_t packed_len;
    unsigned am_flags;
    struct iovec wireup_msg_iov[2];
    ucp_rsc_index_t rsc_index;
    ucp_worker_iface_t *wiface;

    UCS_ASYNC_BLOCK(&ep->worker->async);

    if (req->send.wireup.msg_hdr.type == UCP_WIREUP_MSG_REQUEST) {
        if (ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED) {
            ucs_trace("ep %p: not sending wireup message - remote already connected",
                      ep);
            status = UCS_OK;
            goto out_free_req;
        }
    } else if (req->send.wireup.msg_hdr.type == UCP_WIREUP_MSG_PRE_REQUEST) {
        ucs_assert (!(ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED));
    }

    /* send the active message */
    req->send.lane = ucp_wireup_get_msg_lane(ep, req->send.wireup.msg_hdr.type);

    am_flags = 0;
    if ((req->send.wireup.msg_hdr.type == UCP_WIREUP_MSG_REQUEST) ||
        (req->send.wireup.msg_hdr.type == UCP_WIREUP_MSG_PRE_REQUEST)) {
        am_flags |= UCT_SEND_FLAG_SIGNALED;
    }

    VALGRIND_CHECK_MEM_IS_DEFINED(&req->send.wireup.msg_hdr,
                                  sizeof(req->send.wireup.msg_hdr));
    VALGRIND_CHECK_MEM_IS_DEFINED(req->send.buffer, req->send.length);

    wireup_msg_iov[0].iov_base = &req->send.wireup.msg_hdr;
    wireup_msg_iov[0].iov_len  = sizeof(req->send.wireup.msg_hdr);
    if (ucp_wireup_msg_is_lanes_addr(req->send.wireup.msg_hdr.type)) {
        VALGRIND_CHECK_MEM_IS_DEFINED(&req->send.wireup.lanes_info,
                                      sizeof(req->send.wireup.lanes_info));
        wireup_msg_iov[0].iov_len += sizeof(req->send.wireup.lanes_info);
    }

    wireup_msg_iov[1].iov_base = req->send.buffer;
    wireup_msg_iov[1].iov_len  = req->send.length;

    /* bcopy size may be limited by max_bcopy capability, make sure we have
     * enough space.
     * TODO: find reliable way of exchange wireup message without this limit */
    packed_len = wireup_msg_iov[0].iov_len + wireup_msg_iov[1].iov_len;
    rsc_index  = ucp_wireup_ep_get_rsc_index(ep, req->send.lane);
    wiface     = ucp_worker_iface(ep->worker, rsc_index);
    if (packed_len > wiface->attr.cap.am.max_bcopy) {
        ucs_error("ep %p: wireup message size %zu exceeds max bcopy size %zu on "
                  UCT_TL_RESOURCE_DESC_FMT, ep, packed_len,
                  wiface->attr.cap.am.max_bcopy,
                  UCT_TL_RESOURCE_DESC_ARG(&context->tl_rscs[rsc_index].tl_rsc));
        status = UCS_OK;
        goto out_free_req;
    }

    packed_len = uct_ep_am_bcopy(ucp_ep_get_lane(ep, req->send.lane),
                                 UCP_AM_ID_WIREUP, ucp_wireup_msg_pack,
                                 wireup_msg_iov, am_flags);
    if (ucs_unlikely(packed_len < 0)) {
        status = (ucs_status_t)packed_len;
        if (ucs_likely(status == UCS_ERR_NO_RESOURCE)) {
            goto out;
        }

        ucs_diag("failed to send wireup: %s", ucs_status_string(status));
        ucp_ep_set_lanes_failed_schedule(ep, UCS_BIT(req->send.lane), status);

        status = UCS_OK;
        goto out_free_req;
    } else {
        status = UCS_OK;
    }

    switch (req->send.wireup.msg_hdr.type) {
    case UCP_WIREUP_MSG_PRE_REQUEST:
        ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_PRE_REQ_SENT, 0);
        break;
    case UCP_WIREUP_MSG_REQUEST:
        ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_REQ_SENT, 0);
        break;
    case UCP_WIREUP_MSG_REPLY:
    case UCP_WIREUP_MSG_REPLY_RECONFIG:
        ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_REP_SENT, 0);
        break;
    case UCP_WIREUP_MSG_ACK:
        ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_ACK_SENT, 0);
        break;
    }

out_free_req:
    ucs_free(req->send.buffer);
    ucp_request_mem_free(req);
out:
    UCS_ASYNC_UNBLOCK(&ep->worker->async);
    return status;
}

ucs_status_t
ucp_wireup_msg_prepare(ucp_ep_h ep, uint8_t type,
                       const ucp_tl_bitmap_t *tl_bitmap,
                       const ucp_lane_index_t *lanes2remote,
                       ucp_lane_map_t requested_lane_map,
                       ucp_lane_map_t provided_lane_map,
                       ucp_wireup_msg_t *msg_hdr, void **address_p,
                       size_t *address_length_p)
{
    ucp_context_h context = ep->worker->context;
    unsigned pack_flags   = ucp_worker_default_address_pack_flags(ep->worker) |
                            UCP_ADDRESS_PACK_FLAG_TL_RSC_IDX;
    ucp_wireup_msg_lanes_info_t *lanes_info;
    ucs_status_t status;

    msg_hdr->type      = type;
    msg_hdr->err_mode  = ucp_ep_config(ep)->key.err_mode;
    msg_hdr->conn_sn   = ep->conn_sn;
    msg_hdr->src_ep_id = ucp_ep_local_id(ep);
    if (ep->flags & UCP_EP_FLAG_REMOTE_ID) {
        msg_hdr->dst_ep_id = ucp_ep_remote_id(ep);
    } else {
        /* Destination UCP endpoint ID must be packed in case of CM */
        ucs_assert(!ucp_ep_has_cm_lane(ep));
        msg_hdr->dst_ep_id = UCS_PTR_MAP_KEY_INVALID;
    }

    if (ucp_wireup_msg_is_lanes_addr(type)) {
        lanes_info = (ucp_wireup_msg_lanes_info_t *)(msg_hdr + 1);
        lanes_info->requested_lane_map = requested_lane_map;
        lanes_info->provided_lane_map  = provided_lane_map;
    } else {
        ucs_assert((requested_lane_map == 0) && (provided_lane_map == 0));
    }

    /* pack all addresses */
    status = ucp_address_pack(ep->worker, ep, tl_bitmap, pack_flags,
                              context->config.ext.worker_addr_version,
                              lanes2remote, UINT_MAX, address_length_p,
                              address_p);
    if (status != UCS_OK) {
        ucs_error("failed to pack address: %s", ucs_status_string(status));
    }

    return status;
}

/* Both peers must agree on the presence of the token trailer, and they do so
 * by the remote release version. */
static int ucp_wireup_ep_supports_tokens(ucp_ep_h ep)
{
    return ucp_ep_config(ep)->key.dst_version >=
           UCP_MIN_DST_VERSION_WIREUP_ADDR_TOKEN;
}

static size_t ucp_wireup_msg_lanes_state_length(ucp_ep_h ep, uint8_t type)
{
    if ((ucp_ep_config(ep)->key.dst_version >=
         UCP_MIN_DST_VERSION_WIREUP_RECOVERY_READY) &&
        ((type == UCP_WIREUP_MSG_LANES_ADDR_REPLY) ||
         (type == UCP_WIREUP_MSG_LANES_ADDR_ACK))) {
        return sizeof(ucp_wireup_msg_lanes_state_t);
    }

    return 0;
}

static size_t
ucp_wireup_tx_section_bytes(ucp_ep_h ep, ucp_lane_map_t lane_map,
                            uint32_t request_id)
{
    size_t nbytes = 0;
    const void *token;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lane_map) {
        nbytes += ucp_ep_tf_tx_len(ep, lane, request_id, &token);
    }

    return nbytes;
}

static size_t
ucp_wireup_rx_section_bytes(ucp_lane_map_t lane_map,
                            const ucp_wireup_lane_token_t *rx_tokens)
{
    size_t nbytes = 0;
    ucp_lane_index_t lane;

    if (rx_tokens == NULL) {
        return 0;
    }

    ucs_for_each_bit(lane, lane_map) {
        /* Same condition as ucp_wireup_write_token_section(): a NULL token is
         * written as a zero length, so it must not add to the reserved size. */
        if (rx_tokens[lane].token != NULL) {
            nbytes += rx_tokens[lane].len;
        }
    }

    return nbytes;
}

/* @param pack_tx  Copy snapshotted TX tokens. Otherwise copy @a rx_tokens. */
static uint8_t *
ucp_wireup_write_token_section(uint8_t *ptr, ucp_ep_h ep,
                               ucp_lane_map_t lane_map, uint32_t request_id,
                               int pack_tx,
                               const ucp_wireup_lane_token_t *rx_tokens)
{
    unsigned num_tokens = ucs_popcount(lane_map);
    uint8_t *lengths    = ptr;
    uint8_t *tokens     = UCS_PTR_BYTE_OFFSET(ptr, num_tokens);
    unsigned index      = 0;
    const void *token;
    ucp_lane_index_t lane;
    uint8_t len;

    ucs_for_each_bit(lane, lane_map) {
        if (pack_tx) {
            len = ucp_ep_tf_tx_len(ep, lane, request_id, &token);
        } else if ((rx_tokens != NULL) && (rx_tokens[lane].token != NULL) &&
                   (rx_tokens[lane].len > 0)) {
            len   = rx_tokens[lane].len;
            token = rx_tokens[lane].token;
        } else {
            len   = 0;
            token = NULL;
        }

        lengths[index++] = len;
        if (len > 0) {
            memcpy(tokens, token, len);
            tokens += len;
        }
    }

    return tokens;
}

/* Prepend the optional lane state and token trailer to the packed address. */
static ucs_status_t ucp_wireup_pack_token_payload(
        ucp_ep_h ep, uint8_t type, ucp_lane_map_t ready_lane_map,
        ucp_lane_map_t requested_lane_map, ucp_lane_map_t provided_lane_map,
        uint32_t request_id, const ucp_wireup_lane_token_t *rx_tokens,
        void **payload_p, size_t *payload_length_p)
{
    void *address         = *payload_p;
    size_t address_length = *payload_length_p;
    /* One length byte per lane of the TX section and of the RX section */
    size_t num_lengths    = ucs_popcount(provided_lane_map) +
                            ucs_popcount(requested_lane_map);
    size_t tx_bytes       = ucp_wireup_tx_section_bytes(ep, provided_lane_map,
                                                        request_id);
    size_t rx_bytes       = ucp_wireup_rx_section_bytes(requested_lane_map,
                                                        rx_tokens);
    size_t state_length   = ucp_wireup_msg_lanes_state_length(ep, type);
    ucp_wireup_msg_tokens_info_t *tokens_info;
    ucp_wireup_msg_lanes_state_t *lanes_state;
    size_t payload_length;
    uint8_t *ptr;
    void *payload;

    payload_length = state_length + sizeof(*tokens_info) + num_lengths +
                     tx_bytes + rx_bytes + address_length;

    payload = ucs_malloc(payload_length, "wireup_lanes_addr_payload");
    if (payload == NULL) {
        ucs_error("ep %p: failed to allocate %zu bytes of LANES_ADDR payload",
                  ep, payload_length);
        return UCS_ERR_NO_MEMORY;
    }

    if (state_length != 0) {
        lanes_state                 = payload;
        lanes_state->ready_lane_map = ready_lane_map;
    }

    tokens_info             = UCS_PTR_BYTE_OFFSET(payload, state_length);
    tokens_info->request_id = request_id;
    ptr                     = UCS_PTR_TYPE_OFFSET(tokens_info,
                                                  ucp_wireup_msg_tokens_info_t);
    ptr                     = ucp_wireup_write_token_section(
            ptr, ep, provided_lane_map, request_id, 1, NULL);
    ptr                     = ucp_wireup_write_token_section(
            ptr, ep, requested_lane_map, request_id, 0, rx_tokens);
    ucs_assert(ptr == UCS_PTR_BYTE_OFFSET(payload,
                                          payload_length - address_length));
    memcpy(ptr, address, address_length);

    ucs_debug("ep %p: token trailer request_id 0x%x tx %zu rx %zu", ep,
              request_id, tx_bytes, rx_bytes);
    ucs_free(address);
    *payload_p        = payload;
    *payload_length_p = payload_length;
    return UCS_OK;
}

static ucs_status_t ucp_wireup_msg_send_full(
        ucp_ep_h ep, uint8_t type, const ucp_tl_bitmap_t *tl_bitmap,
        const ucp_lane_index_t *lanes2remote, ucp_lane_map_t requested_lane_map,
        ucp_lane_map_t provided_lane_map, ucp_lane_map_t ready_lane_map,
        uint32_t request_id, const ucp_wireup_lane_token_t *rx_tokens)
{
    ucp_request_t *req;
    ucs_status_t status;

    ucs_assert(ep->cfg_index != UCP_WORKER_CFG_INDEX_NULL);

    if (ep->flags & UCP_EP_FLAG_FAILED) {
        ucs_debug("ep %p: not sending WIREUP message (%u), because ep failed",
                  ep, type);
        return UCS_ERR_CONNECTION_RESET;
    }

    /* We cannot allocate from memory pool because it's not thread safe
     * and this function may be called from any thread
     */
    req = ucp_request_mem_alloc("wireup_msg_req");
    if (req == NULL) {
        ucs_error("failed to allocate request for sending WIREUP message");
        status = UCS_ERR_NO_MEMORY;
        goto err;
    }

    req->flags         = 0;
    req->send.ep       = ep;
    req->send.uct.func = ucp_wireup_msg_progress;
    req->send.datatype = ucp_dt_make_contig(1);
    ucp_request_send_state_init(req, ucp_dt_make_contig(1), 0);

    status = ucp_wireup_msg_prepare(ep, type, tl_bitmap, lanes2remote,
                                    requested_lane_map, provided_lane_map,
                                    &req->send.wireup.msg_hdr,
                                    &req->send.buffer, &req->send.length);
    if (status != UCS_OK) {
        ucp_request_mem_free(req);
        goto err;
    }

    if (ucp_wireup_msg_is_lanes_addr(type) &&
        ucp_wireup_ep_supports_tokens(ep)) {
        status = ucp_wireup_pack_token_payload(ep, type, ready_lane_map,
                                               requested_lane_map,
                                               provided_lane_map, request_id,
                                               rx_tokens, &req->send.buffer,
                                               &req->send.length);
        if (status != UCS_OK) {
            ucs_free(req->send.buffer);
            ucp_request_mem_free(req);
            goto err;
        }
    }

    ucp_request_send(req);
    /* coverity[leaked_storage] */
    return UCS_OK;

err:
    ucp_ep_set_lanes_failed_schedule(ep, 0, status);
    return status;
}

static ucs_status_t
ucp_wireup_msg_send(ucp_ep_h ep, uint8_t type, const ucp_tl_bitmap_t *tl_bitmap,
                    const ucp_lane_index_t *lanes2remote)
{
    return ucp_wireup_msg_send_full(ep, type, tl_bitmap, lanes2remote, 0, 0, 0,
                                    0, NULL);
}

static ucp_tl_bitmap_t
ucp_wireup_get_ep_tl_bitmap(ucp_ep_h ep, ucp_lane_map_t lane_map)
{
    ucp_tl_bitmap_t tl_bitmap = UCS_STATIC_BITMAP_ZERO_INITIALIZER;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lane_map) {
        ucs_assert(lane < UCP_MAX_LANES);
        if (ucp_ep_get_rsc_index(ep, lane) == UCP_NULL_RESOURCE) {
            continue;
        }

        UCS_STATIC_BITMAP_SET(&tl_bitmap, ucp_ep_get_rsc_index(ep, lane));
    }

    return tl_bitmap;
}

int ucp_wireup_connect_p2p(ucp_worker_h worker, ucp_rsc_index_t rsc_index,
                           int has_cm_lane)
{
    /* The EP with CM lane has to be connected to remote EP, so prefer native
     * UCT p2p capability. */
    return has_cm_lane ?
           ucp_worker_is_tl_p2p(worker, rsc_index) :
           !ucp_worker_is_tl_2iface(worker, rsc_index);
}

/*
 * Select remote ep address for every remote address entry (because there
 * could be multiple ep addresses per entry). This selection is used to create
 * 'lanes2remote' mapping with the remote lane index for each local lane.
 */
static void
ucp_wireup_match_p2p_lanes(ucp_ep_h ep,
                           const ucp_unpacked_address_t *remote_address,
                           const unsigned *addr_indices,
                           ucp_lane_index_t *lanes2remote)
{
    UCS_STRING_BUFFER_ONSTACK(lane_strb, 64);
    ucp_context_h context = ep->worker->context;
    const ucp_address_entry_t *address;
    unsigned address_index;
    ucp_lane_index_t lane, remote_lane, num_lanes;
    unsigned *ep_addr_indexes;
    unsigned ep_addr_index;
    uint64_t used_remote_lanes;

    /* Initialize the counters of ep address index for each address entry */
    ep_addr_indexes = ucs_alloca(sizeof(ep_addr_index) *
                                 remote_address->address_count);
    for (address_index = 0; address_index < remote_address->address_count;
         ++address_index) {
        ep_addr_indexes[address_index] = 0;
    }

    /* Initialize lanes2remote array */
    for (lane = 0; lane < UCP_MAX_LANES; ++lane) {
        lanes2remote[lane] = UCP_NULL_LANE;
    }

    used_remote_lanes = 0;
    num_lanes         = ucp_ep_num_lanes(ep);
    for (lane = 0; lane < num_lanes; ++lane) {
        if (!ucp_ep_is_lane_p2p(ep, lane)) {
            continue;
        }

        /* Select next remote ep address within the address_index as specified
         * by addr_indices argument
         */
        address_index = addr_indices[lane];
        address       = &remote_address->address_list[address_index];
        ep_addr_index = ep_addr_indexes[address_index]++;
        if (ep_addr_index >= address->num_ep_addrs) {
            /* The peer packs one ep address per own lane on that resource, so
             * this ep selected more lanes towards it than the peer provides */
            ucs_fatal(UCP_EP_LANE_FMT " -> addr[%u] %s: no ep address %u,"
                      " only %u provided",
                      UCP_EP_LANE_ARG(ep, lane, &lane_strb), address_index,
                      ucp_find_tl_name_by_csum(context, address->tl_name_csum),
                      ep_addr_index, address->num_ep_addrs);
        }

        remote_lane        = address->ep_addrs[ep_addr_index].lane;
        lanes2remote[lane] = remote_lane;

        if (used_remote_lanes & UCS_BIT(remote_lane)) {
            ucs_fatal(UCP_EP_LANE_FMT " -> addr[%u]: remote lane %d is"
                      " used more than once",
                      UCP_EP_LANE_ARG(ep, lane, &lane_strb), address_index,
                      remote_lane);
        }

        used_remote_lanes |= UCS_BIT(remote_lane);

        ucs_trace("ep %p: lane[%d]->remote_lane[%d] (address[%d].ep_address[%d])",
                  ep, lane, remote_lane, address_index, ep_addr_index);
    }
}

ucs_status_t
ucp_wireup_find_remote_p2p_addr(ucp_ep_h ep, ucp_lane_index_t remote_lane,
                                const ucp_unpacked_address_t *remote_address,
                                const ucp_address_entry_t **address_entry_p,
                                const ucp_address_entry_ep_addr_t **ep_entry_p)
{
    const ucp_address_entry_t *address;
    unsigned ep_addr_index;

    ucp_unpacked_address_for_each(address, remote_address) {
        for (ep_addr_index = 0; ep_addr_index < address->num_ep_addrs;
             ++ep_addr_index) {
            if (remote_lane == address->ep_addrs[ep_addr_index].lane) {
                *address_entry_p = address;
                *ep_entry_p      = &address->ep_addrs[ep_addr_index];
                return UCS_OK;
            }
        }
    }

    return UCS_ERR_UNREACHABLE;
}

ucs_status_t
ucp_wireup_connect_local(ucp_ep_h ep,
                         const ucp_unpacked_address_t *remote_address,
                         const ucp_lane_index_t *lanes2remote)
{
    UCS_STRING_BUFFER_ONSTACK(lane_strb, 64);
    ucp_lane_index_t lane, remote_lane;
    const ucp_address_entry_t *address_entry;
    const ucp_address_entry_ep_addr_t *ep_entry;
    ucs_status_t status;

    ucs_trace("ep %p: connect local transports", ep);
    ucs_log_indent(1);

    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (!ucp_ep_is_lane_p2p(ep, lane)) {
            continue;
        }

        remote_lane = (lanes2remote == NULL) ? lane : lanes2remote[lane];

        status = ucp_wireup_find_remote_p2p_addr(ep, remote_lane, remote_address,
                                                 &address_entry, &ep_entry);
        if (status != UCS_OK) {
            ucs_error(UCP_EP_LANE_FMT ": no remote ep address for remote"
                      " lane %d",
                      UCP_EP_LANE_ARG(ep, lane, &lane_strb), remote_lane);
            goto out;
        }

        status = ucp_wireup_ep_connect_to_ep_v2(ucp_ep_get_lane(ep, lane),
                                                address_entry, ep_entry);
        if (status != UCS_OK) {
            goto out;
        }
    }

    status = UCS_OK;

out:
    ucs_log_indent(-1);
    return status;
}

static int ucp_ep_has_wireup_msg_pending(ucp_ep_h ucp_ep)
{
    ucp_wireup_ep_t *wireup_ep;
    ucp_lane_index_t lane;

    for (lane = 0; lane < ucp_ep_num_lanes(ucp_ep); ++lane) {
        wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ucp_ep, lane));
        if ((wireup_ep != NULL) && (wireup_ep->pending_count != 0)) {
            return 1;
        }
    }

    return 0;
}

static void ucp_wireup_eps_progress_sched(ucp_ep_h ucp_ep)
{
    /* Use one-shot mode to avoid the need to save prog_id */
    ucs_callbackq_add_oneshot(&ucp_ep->worker->uct->progress_q, ucp_ep,
                              ucp_wireup_eps_progress, ucp_ep);
    ucp_worker_signal_internal(ucp_ep->worker);
}

/*
 * We switch the endpoints in this function (instead in wireup code) since
 * this is guaranteed to run from the main thread.
 */
unsigned ucp_wireup_eps_progress(void *arg)
{
    ucp_ep_h ucp_ep = arg;
    ucp_wireup_ep_t *wireup_ep;
    ucs_queue_head_t tmp_pending_queue;
    ucp_lane_index_t lane;

    UCS_ASYNC_BLOCK(&ucp_ep->worker->async);

    /* If we still have pending wireup messages, send them out first */
    if (ucp_ep_has_wireup_msg_pending(ucp_ep)) {
        /* Reschedule the progress since it's one-shot */
        ucp_wireup_eps_progress_sched(ucp_ep);
        goto out_unblock;
    }

    /* If an error happened on the endpoint (but perhaps the deferred error handler,
     * ucp_worker_iface_err_handle_progress(), was not called yet, avoid changing
     * ep state, and let the error handler take care of cleanup.
     */
    if (ucp_ep->flags & UCP_EP_FLAG_FAILED) {
        ucs_trace("ep %p: not switching wireup eps to ready state because of "
                  "error", ucp_ep);
        goto out_unblock;
    }

    /* Move wireup pending queue to temporary queue and remove references to
     * the wireup progress function
     */
    ucp_wireup_eps_pending_extract(ucp_ep, &tmp_pending_queue);
    for (lane = 0; lane < ucp_ep_num_lanes(ucp_ep); ++lane) {
        wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ucp_ep, lane));
        if ((wireup_ep == NULL) ||
            (!(wireup_ep->flags & UCP_WIREUP_EP_FLAG_READY))) {
            continue;
        }

        ucs_assert(wireup_ep->super.uct_ep != NULL);
        ucs_trace("ep %p: switching wireup_ep %p to ready state", ucp_ep,
                  wireup_ep);

        /* Switch to real transport and destroy proxy endpoint (aux_ep as well) */
        ucp_proxy_ep_replace(&wireup_ep->super);
        ucp_ep_lane_activate(ucp_ep, lane);
    }

    /* Replay pending requests */
    ucs_trace("ep %p: replaying pending requests", ucp_ep);
    ucp_wireup_replay_pending_requests(ucp_ep, &tmp_pending_queue);
    UCS_ASYNC_UNBLOCK(&ucp_ep->worker->async);
    return 1;

out_unblock:
    UCS_ASYNC_UNBLOCK(&ucp_ep->worker->async);
    return 0;
}

void ucp_wireup_update_flags(ucp_ep_h ucp_ep, ucp_lane_map_t lanes,
                             uint32_t new_flags)
{
    ucp_lane_index_t lane;
    ucp_wireup_ep_t *wireup_ep;

    ucs_for_each_bit(lane, lanes) {
        wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ucp_ep, lane));
        if (wireup_ep == NULL) {
            continue;
        }

        ucs_trace("ep %p: wireup_ep=%p flags=0x%x new_flags=0x%x", ucp_ep,
                  wireup_ep, wireup_ep->flags, new_flags);
        wireup_ep->flags |= new_flags;
    }
}

void ucp_wireup_remote_connected(ucp_ep_h ep)
{
    if (ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED) {
        return;
    }

    ucs_trace("ep %p: remote connected, ep_cfg[%u]", ep, ep->cfg_index);
    if (!(ep->flags & UCP_EP_FLAG_CLOSED)) {
        /* set REMOTE_CONNECTED flag if an EP is not closed, otherwise -
         * just make UCT EPs remote connected to remove WIREUP_EP for them
         * and complete flush(LOCAL) operation in UCP EP close procedure
         * (don't set REMOTE_CONNECTED flag to avoid possible wrong behavior
         * in ucp_ep_close_flushed_callback() when a peer was already
         * disconnected, but we set REMOTE_CONNECTED flag again) */
        ucp_ep_update_flags(ep, UCP_EP_FLAG_REMOTE_CONNECTED, 0);
    }

    ucp_wireup_update_flags(ep, UCS_MASK(ucp_ep_num_lanes(ep)),
                            UCP_WIREUP_EP_FLAG_REMOTE_CONNECTED |
                            UCP_WIREUP_EP_FLAG_READY);
    ucp_wireup_eps_progress_sched(ep);
    ucs_assert(ep->flags & UCP_EP_FLAG_REMOTE_ID);
}

static UCS_F_NOINLINE void
ucp_wireup_process_pre_request(ucp_worker_h worker, ucp_ep_h ep,
                               const ucp_wireup_msg_t *msg,
                               const ucp_unpacked_address_t *remote_address)
{
    unsigned ep_init_flags = UCP_EP_INIT_CREATE_AM_LANE |
                             UCP_EP_INIT_CM_WIREUP_CLIENT |
                             ucp_ep_err_mode_init_flags(msg->err_mode);
    unsigned addr_indices[UCP_MAX_LANES];
    int am_need_flush;
    ucs_status_t status;

    UCP_WIREUP_MSG_CHECK(msg, ep, UCP_WIREUP_MSG_PRE_REQUEST);
    ucs_trace("got wireup pre_request from 0x%"PRIx64" src_ep_id 0x%"PRIx64
              " dst_ep_id 0x%"PRIx64" conn_sn %u address version %u/%u",
              remote_address->uuid, msg->src_ep_id, msg->dst_ep_id,
              msg->conn_sn, remote_address->addr_version,
              remote_address->dst_version);

    ucs_assert(ucp_ep_get_cm_wireup_ep(ep) != NULL);
    ucs_assert(ep->flags & UCP_EP_FLAG_CONNECT_WAIT_PRE_REQ);

    status = ucp_ep_config_err_mode_check_mismatch(ep, msg->err_mode);
    if (status != UCS_OK) {
        goto err_ep_set_failed;
    }

    /* restore the EP here to avoid access to incomplete configuration before
       this point */
    ucp_ep_update_remote_id(ep, msg->src_ep_id);

    /* initialize transport endpoints */
    status = ucp_wireup_init_lanes(ep, ep_init_flags, &ucp_tl_bitmap_max,
                                   remote_address, addr_indices,
                                   &am_need_flush);
    if (status != UCS_OK) {
        goto err_ep_set_failed;
    }

    ucp_wireup_send_request(ep);
    return;

err_ep_set_failed:
    ucp_ep_set_lanes_failed_schedule(ep, 0, status);
}

static UCS_F_NOINLINE void
ucp_wireup_process_request(ucp_worker_h worker, ucp_ep_h ep,
                           const ucp_wireup_msg_t *msg,
                           const ucp_unpacked_address_t *remote_address)
{
    uint64_t remote_uuid      = remote_address->uuid;
    int send_reply            = 0;
    unsigned ep_init_flags    = ucp_ep_err_mode_init_flags(msg->err_mode);
    ucp_tl_bitmap_t tl_bitmap = UCS_STATIC_BITMAP_ZERO_INITIALIZER;
    ucp_lane_index_t lanes2remote[UCP_MAX_LANES];
    unsigned addr_indices[UCP_MAX_LANES];
    ucs_status_t status;
    int has_cm_lane, am_need_flush, full_handshake_required;

    UCP_WIREUP_MSG_CHECK(msg, ep, UCP_WIREUP_MSG_REQUEST);
    ucs_trace("got wireup request from 0x%"PRIx64" src_ep_id 0x%"PRIx64
              " dst_ep_id 0x%"PRIx64" conn_sn %d address version %u/%u",
              remote_address->uuid, msg->src_ep_id, msg->dst_ep_id,
              msg->conn_sn, remote_address->addr_version,
              remote_address->dst_version);

    if (ep != NULL) {
        ucs_assert(msg->dst_ep_id != UCS_PTR_MAP_KEY_INVALID);
        ucp_ep_update_remote_id(ep, msg->src_ep_id);
        ep_init_flags |= UCP_EP_INIT_CREATE_AM_LANE;
    } else {
        ucs_assert(msg->dst_ep_id == UCS_PTR_MAP_KEY_INVALID);
        ep = ucp_ep_match_retrieve(worker, remote_uuid,
                                   msg->conn_sn ^
                                   (remote_uuid == worker->uuid),
                                   UCS_CONN_MATCH_QUEUE_EXP);
        if (ep == NULL) {
            /* Create a new endpoint if does not exist */
            status = ucp_ep_create_base(worker, ep_init_flags,
                                        remote_address->name,
                                        "remote-request", &ep);
            if (status != UCS_OK) {
                return;
            }

            /* add internal endpoint to hash */
            ep->conn_sn = msg->conn_sn;
            if (!ucp_ep_match_insert(worker, ep, remote_uuid, ep->conn_sn,
                                     UCS_CONN_MATCH_QUEUE_UNEXP)) {
                if (worker->context->config.features & UCP_FEATURE_STREAM) {
                    ucs_diag("worker %p: created the endpoint %p without"
                             " connection matching, but Stream API support was"
                             " requested on the context %p",
                             worker, ep, worker->context);
                }
            }
        } else {
            status = ucp_ep_config_err_mode_check_mismatch(ep, msg->err_mode);
            if (status != UCS_OK) {
                goto err_set_ep_failed;
            }
        }

        ucp_ep_update_remote_id(ep, msg->src_ep_id);

        /*
         * If the current endpoint already sent a connection request, we have a
         * "simultaneous connect" situation. In this case, only one of the endpoints
         * (instead of both) should respect the connect request, otherwise they
         * will end up being connected to "internal" endpoints on the remote side
         * instead of each other. We use the uniqueness of worker uuid to decide
         * which connect request should be ignored.
         */
        if ((ep->flags & UCP_EP_FLAG_CONNECT_REQ_QUEUED) &&
            (remote_uuid > worker->uuid)) {
            ucs_trace("ep %p: ignoring simultaneous connect request", ep);
            ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_REQ_IGNORED, 0);
            return;
        }
    }

    has_cm_lane = ucp_ep_has_cm_lane(ep);
    if (has_cm_lane) {
        ep_init_flags |= UCP_EP_INIT_CM_WIREUP_SERVER;
    }

    /* Initialize lanes (possible destroy existing lanes) */
    status = ucp_wireup_init_lanes(ep, ep_init_flags, &ucp_tl_bitmap_max,
                                   remote_address, addr_indices,
                                   &am_need_flush);
    if (status != UCS_OK) {
        goto err_set_ep_failed;
    }

    ucp_wireup_match_p2p_lanes(ep, remote_address, addr_indices, lanes2remote);

    /* Full handshake is required in the following cases:
     * 1) CM flow (the client's EP has to be marked as REMOTE_CONNECTED)
     * 2) P2P lanes exist in EP configuration (client-server flow)
     * 3) Old AM lane was replaced (ensures message order) */
    full_handshake_required = has_cm_lane || ucp_ep_config(ep)->p2p_lanes ||
                              am_need_flush;

    /* Send a reply if remote side does not have ep_ptr (active-active flow) or
     * full handshake is required
     */
    send_reply = (msg->dst_ep_id == UCS_PTR_MAP_KEY_INVALID) ||
                 full_handshake_required;

    /* Connect p2p addresses to remote endpoint, if at least one is true: */
    if (/* - EP has not been connected locally yet */
        !(ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED) ||
        /* - EP has CM lane (it is locally connected, since CM lanes are
         *   connected) */
        has_cm_lane) {
        status = ucp_wireup_connect_local(ep, remote_address, lanes2remote);
        if (status != UCS_OK) {
            goto err_set_ep_failed;
        }

        tl_bitmap  = ucp_wireup_get_ep_tl_bitmap(ep,
                                                 ucp_ep_config(ep)->p2p_lanes);
        ucp_ep_update_flags(ep, UCP_EP_FLAG_LOCAL_CONNECTED, 0);

        ucs_assert(send_reply);
    }

    if (!full_handshake_required) {
        /* mark the endpoint as connected to remote */
        ucp_wireup_remote_connected(ep);
    }

    if (send_reply) {
        ucs_trace("ep %p: sending wireup reply", ep);
        ucp_wireup_msg_send(ep,
                            am_need_flush ? UCP_WIREUP_MSG_REPLY_RECONFIG :
                                            UCP_WIREUP_MSG_REPLY,
                            &tl_bitmap, lanes2remote);
    }

    return;

err_set_ep_failed:
    ucp_ep_set_lanes_failed_schedule(ep, 0, status);
}

static unsigned ucp_wireup_send_msg_ack(void *arg)
{
    ucp_ep_h ep = (ucp_ep_h)arg;
    ucs_status_t status;

    /* Send ACK without any address, we've already sent it as part of the request */
    ucs_trace("ep %p: sending wireup ack", ep);

    status = ucp_wireup_msg_send(ep, UCP_WIREUP_MSG_ACK, &ucp_tl_bitmap_min,
                                 NULL);
    return (status == UCS_OK);
}

int ucp_wireup_msg_ack_cb_pred(const ucs_callbackq_elem_t *elem, void *arg)
{
    return ((elem->arg == arg) && (elem->cb == ucp_wireup_send_msg_ack));
}

static void
ucp_wireup_process_reply_common(ucp_worker_h worker, ucp_ep_h ep,
                                const ucp_wireup_msg_t *msg,
                                const ucp_unpacked_address_t *remote_address)
{
    ucs_status_t status;
    int ack;

    ucs_trace("ep %p: got wireup reply src_ep_id 0x%"PRIx64
              " dst_ep_id 0x%"PRIx64" sn %d", ep, msg->src_ep_id,
              msg->dst_ep_id, msg->conn_sn);

    ucp_ep_match_remove_ep(worker, ep);

    /* The EP is already bound to another remote EP (set when a connection
     * request from it was processed, whether accepted or ignored as a
     * simultaneous connect). A reply from a different remote EP means the
     * bound one was destroyed after sending its request (e.g. force closed)
     * and the peer created a new EP to reply to us. */
    if ((ep->flags & UCP_EP_FLAG_REMOTE_ID) &&
        (msg->src_ep_id != ucp_ep_remote_id(ep))) {
        ucs_diag("ep %p: got wireup reply from remote ep 0x%" PRIx64
                 " while bound to remote ep 0x%" PRIxPTR,
                 ep, msg->src_ep_id, ucp_ep_remote_id(ep));
        ucp_ep_set_lanes_failed_schedule(ep, 0, UCS_ERR_CONNECTION_RESET);
        return;
    }

    ucp_ep_update_remote_id(ep, msg->src_ep_id);

    /* Connect p2p addresses to remote endpoint */
    if (!(ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED) ||
        ucp_ep_has_cm_lane(ep)) {

        /*
         * In the wireup reply message, the lane indexes specify which
         * **receiver** ep lane should be connected to a given ep address. So we
         * don't pass 'lanes2remote' mapping, and use local lanes directly.
         */
        status = ucp_wireup_connect_local(ep, remote_address, NULL);
        if (status != UCS_OK) {
            ucp_ep_set_lanes_failed_schedule(ep, 0, status);
            return;
        }

        ucp_ep_update_flags(ep, UCP_EP_FLAG_LOCAL_CONNECTED, 0);
        ack = 1;
    } else {
        ack = 0;
    }

    ucp_wireup_remote_connected(ep);

    if (ack || (msg->type == UCP_WIREUP_MSG_REPLY_RECONFIG)) {
        /* Send `UCP_WIREUP_MSG_ACK` from progress function
         * to avoid calling UCT routines from an async thread */
        ucs_callbackq_add_oneshot(&worker->uct->progress_q, ep,
                                  ucp_wireup_send_msg_ack, ep);
    }
}

static UCS_F_NOINLINE void
ucp_wireup_process_reply(ucp_worker_h worker, ucp_ep_h ep,
                         const ucp_wireup_msg_t *msg,
                         const ucp_unpacked_address_t *remote_address)
{
    UCP_WIREUP_MSG_CHECK(msg, ep, UCP_WIREUP_MSG_REPLY);
    ucp_wireup_process_reply_common(worker, ep, msg, remote_address);
}

static UCS_F_NOINLINE void
ucp_wireup_process_reply_reconfig(ucp_worker_h worker, ucp_ep_h ep,
                                  const ucp_wireup_msg_t *msg,
                                  const ucp_unpacked_address_t *remote_address)
{
    UCP_WIREUP_MSG_CHECK(msg, ep, UCP_WIREUP_MSG_REPLY_RECONFIG);
    ucp_wireup_process_reply_common(worker, ep, msg, remote_address);
}

static void ucp_ep_removed_flush_completion(ucp_request_t *req)
{
    ucs_log_level_t level = UCS_STATUS_IS_ERR(req->status) ?
                                    UCS_LOG_LEVEL_DIAG :
                                    UCS_LOG_LEVEL_DEBUG;

    ucs_log(level, "flushing ep_removed (req %p) completed with status %s", req,
            ucs_status_string(req->status));
    ucp_ep_register_disconnect_progress(req);
}

static UCS_F_NOINLINE void
ucp_wireup_send_ep_removed(ucp_worker_h worker, const ucp_wireup_msg_t *msg,
                           const ucp_unpacked_address_t *remote_address)
{
    /* 1. Request a peer failure detection support from a reply EP to be able
     *    to do discarding of lanes when destroying all UCP EPs in UCP worker
     *    destroy.
     * 2. Create UCP EP with CONNECT_TO_IFACE connection mode to not do
     *    WIREUP_MSG phase between peers which require a direct EP ID.
     * 3. Create UCP EP with AM lane only, because WIREUP_MSGs are sent using
     *    AM lane.
     * 4. Allow selecting auxiliary transports for AM lane.
     */
    unsigned ep_init_flags = UCP_EP_INIT_ERR_MODE_PEER_FAILURE |
                             UCP_EP_INIT_FLAG_INTERNAL |
                             UCP_EP_INIT_CONNECT_TO_IFACE_ONLY |
                             UCP_EP_INIT_CREATE_AM_LANE |
                             UCP_EP_INIT_CREATE_AM_LANE_ONLY |
                             UCP_EP_INIT_ALLOW_AM_AUX_TL;
    ucs_status_t status;
    ucp_ep_h reply_ep;
    unsigned addr_indices[UCP_MAX_LANES];
    ucs_status_ptr_t req;
    int am_need_flush;

    /* If endpoint does not exist - create a temporary endpoint to send a
     * UCP_WIREUP_MSG_EP_REMOVED reply */
    status = ucp_ep_create_base(worker, ep_init_flags, remote_address->name,
                                "wireup ep_check reply", &reply_ep);
    if (status != UCS_OK) {
        ucs_error("failed to create EP: %s", ucs_status_string(status));
        return;
    }

    /* Initialize lanes of the reply EP */
    status = ucp_wireup_init_lanes(reply_ep, ep_init_flags, &ucp_tl_bitmap_max,
                                   remote_address, addr_indices,
                                   &am_need_flush);
    if (status != UCS_OK) {
        goto out_cleanup_lanes;
    }

    ucp_ep_update_remote_id(reply_ep, msg->src_ep_id);
    status = ucp_wireup_msg_send(reply_ep, UCP_WIREUP_MSG_EP_REMOVED,
                                 &ucp_tl_bitmap_min, NULL);
    if (status != UCS_OK) {
        goto out_cleanup_lanes;
    }

    req = ucp_ep_flush_internal(reply_ep, UCP_REQUEST_FLAG_RELEASED,
                                &ucp_request_null_param, NULL,
                                ucp_ep_removed_flush_completion, "close",
                                UCT_FLUSH_FLAG_LOCAL);
    if (UCS_PTR_IS_PTR(req)) {
        return;
    }

out_cleanup_lanes:
    ucp_ep_cleanup_lanes(reply_ep);
    ucp_ep_delete(reply_ep);
}

static UCS_F_NOINLINE
void ucp_wireup_process_ack(ucp_worker_h worker, ucp_ep_h ep,
                            const ucp_wireup_msg_t *msg)
{
    UCP_WIREUP_MSG_CHECK(msg, ep, UCP_WIREUP_MSG_ACK);
    ucs_trace("ep %p: got wireup ack", ep);

    ucs_assert(ep->flags & UCP_EP_FLAG_REMOTE_ID);
    ucs_assert(ep->flags & UCP_EP_FLAG_CONNECT_REP_SENT);

    if (!(ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED)) {
        /* drop the processing of ACK since close protocol or error
         * handling is started */
        ucs_assert(ucp_ep_has_cm_lane(ep) &&
                   (ep->flags & UCP_EP_FLAG_DISCONNECTED_CM_LANE));
        return;
    }

    ucp_wireup_remote_connected(ep);
}

static void
ucp_wireup_augment_aux_tls(ucp_ep_h ep, ucp_lane_map_t lane_map,
                           ucp_tl_bitmap_t *tl_bitmap)
{
    ucp_context_h context = ep->worker->context;
    ucp_rsc_index_t lane_rsc, aux_rsc;
    ucp_lane_index_t lane;
    uint64_t iface_flags;

    ucs_for_each_bit(lane, lane_map) {
        lane_rsc = ucp_ep_get_rsc_index(ep, lane);
        if (lane_rsc == UCP_NULL_RESOURCE) {
            continue;
        }

        UCP_TL_BITMAP_FOR_EACH_BIT(aux_rsc, &context->tl_bitmap) {
            if (UCS_STATIC_BITMAP_GET(*tl_bitmap, aux_rsc)) {
                continue;
            }

            if (context->tl_rscs[aux_rsc].dev_index !=
                context->tl_rscs[lane_rsc].dev_index) {
                continue;
            }

            iface_flags = ucp_worker_iface_get_attr(ep->worker,
                                                    aux_rsc)->cap.flags;
            if (ucs_test_all_flags(iface_flags,
                                   UCT_IFACE_FLAG_CONNECT_TO_IFACE |
                                   UCT_IFACE_FLAG_EP_CHECK)) {
                UCS_STATIC_BITMAP_SET(tl_bitmap, aux_rsc);
            }
        }
    }
}

static ucp_lane_map_t
ucp_wireup_recovery_local_ready(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);
    ucp_lane_map_t ready       = 0;
    ucp_wireup_ep_t *wireup_ep;
    ucp_ep_recovery_probe_t *probe;
    ucp_lane_index_t lane;

    if (arg == NULL) {
        return 0;
    }

    ucs_for_each_bit(lane, lanes) {
        wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ep, lane));
        probe     = &arg->probe[lane];
        if ((wireup_ep != NULL) &&
            !(wireup_ep->flags & UCP_WIREUP_EP_FLAG_READY) &&
            (wireup_ep->flags & UCP_WIREUP_EP_FLAG_LOCAL_CONNECTED) &&
            (probe->comp.func != NULL) && (probe->comp.count == 0) &&
            (probe->comp.status == UCS_OK)) {
            ready |= UCS_BIT(lane);
        }
    }

    return ready;
}

void ucp_wireup_send_lanes_addr_msg(ucp_ep_h ep, uint8_t msg_type,
                                    ucp_lane_map_t requested_lane_map,
                                    ucp_lane_map_t provided_lane_map,
                                    uint32_t request_id,
                                    const ucp_wireup_lane_token_t *rx_tokens)
{
    ucp_lane_map_t ready = 0;
    ucp_tl_bitmap_t tl_bitmap;
    ucp_lane_index_t lane;
    ucs_status_t status;

    if (ucp_wireup_msg_lanes_state_length(ep, msg_type) != 0) {
        ready = ucp_wireup_recovery_local_ready(ep, requested_lane_map |
                                                            provided_lane_map);
    }

    tl_bitmap = ucp_wireup_get_ep_tl_bitmap(ep, provided_lane_map);
    ucp_wireup_augment_aux_tls(ep, provided_lane_map, &tl_bitmap);

    ucs_debug("ep %p: send %s requested=0x%" PRIx64 " provided=0x%" PRIx64
              " request_id=0x%" PRIx32,
              ep, ucp_wireup_msg_str(msg_type), (uint64_t)requested_lane_map,
              (uint64_t)provided_lane_map, request_id);

    status = ucp_wireup_msg_send_full(ep, msg_type, &tl_bitmap, NULL,
                                      requested_lane_map, provided_lane_map,
                                      ready, request_id, rx_tokens);
    if (status != UCS_OK) {
        ucs_diag("ep %p: failed to send %s: %s", ep,
                 ucp_wireup_msg_str(msg_type), ucs_status_string(status));
        return;
    }

    ucs_for_each_bit(lane, ready) {
        ucp_ep_recovery_arg(ep)->probe[lane].ready_sent = 1;
    }
}

ucs_status_t
ucp_wireup_read_token_section(ucp_lane_map_t lane_map, const void *section,
                              size_t avail, size_t *consumed_p,
                              ucp_wireup_lane_token_t *slots)
{
    unsigned num_tokens = ucs_popcount(lane_map);
    const uint8_t *lengths;
    size_t offset;
    unsigned index;
    ucp_lane_index_t lane;

    *consumed_p = 0;
    if (lane_map == 0) {
        return UCS_OK;
    }

    if (avail < num_tokens) {
        return UCS_ERR_MESSAGE_TRUNCATED;
    }

    lengths = section;
    offset  = num_tokens;
    index   = 0;
    ucs_for_each_bit(lane, lane_map) {
        if ((avail - offset) < lengths[index]) {
            return UCS_ERR_MESSAGE_TRUNCATED;
        }

        if ((slots != NULL) && (lengths[index] > 0)) {
            slots[lane].token = UCS_PTR_BYTE_OFFSET(lengths, offset);
            slots[lane].len   = lengths[index];
        }

        offset += lengths[index];
        ++index;
    }

    *consumed_p = offset;
    return UCS_OK;
}

ucs_status_t
ucp_wireup_skip_token_section(ucp_lane_map_t lane_map, const void *section,
                              size_t avail, size_t *consumed_p)
{
    return ucp_wireup_read_token_section(lane_map, section, avail, consumed_p,
                                         NULL);
}

static void
ucp_wireup_derive_rx_tokens(ucp_ep_h ep, ucp_lane_map_t lane_map,
                            const ucp_wireup_lane_token_t *tx_tokens,
                            ucp_wireup_lane_token_t *rx_tokens,
                            int require_open)
{
    ucp_lane_index_t lane;
    ucs_status_t status;
    void *rx_token;
    uint8_t rx_len;

    ucs_for_each_bit(lane, lane_map) {
        if ((tx_tokens[lane].len == 0) || (tx_tokens[lane].token == NULL)) {
            continue;
        }

        status = ucp_ep_tf_derive_rx(ep, lane, tx_tokens[lane].token,
                                     tx_tokens[lane].len, require_open,
                                     &rx_token, &rx_len);
        if (status != UCS_OK) {
            ucs_debug("ep %p: lane %d: rx token was not derived: %s", ep, lane,
                      ucs_status_string(status));
            continue;
        }

        rx_tokens[lane].token = rx_token;
        rx_tokens[lane].len   = rx_len;
    }
}

static void
ucp_wireup_free_lane_tokens(ucp_lane_map_t lane_map,
                            ucp_wireup_lane_token_t *tokens)
{
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lane_map) {
        if (tokens[lane].token == NULL) {
            continue;
        }

        ucs_free((void*)tokens[lane].token);
        tokens[lane].token = NULL;
        tokens[lane].len   = 0;
    }
}

/* A saved reply waits for old endpoint error completions. A later request
 * updates this same reply: the sender matches only the new id.
 * The address bytes are a copy of the request payload. The unpacked form
 * points into the message and does not outlive that handler. */
typedef struct {
    uint32_t                request_id;
    ucp_lane_map_t          requested_lane_map;
    ucp_lane_map_t          provided_lane_map;
    ucp_lane_map_t          skip_lanes;
    ucp_lane_map_t          waiting;
    uint8_t                 scheduled;
    ucp_wireup_lane_token_t rx_tokens[UCP_MAX_LANES];
    void                    *address;
    size_t                  address_length;
} ucp_wireup_tf_reply_t;


/* recovery_arg shares storage with the close request. A sockaddr endpoint
 * does not support failover, so that pointer is not recovery state. */
static ucp_ep_recovery_arg_t *ucp_wireup_tf_recovery_arg(ucp_ep_h ep)
{
    if (!ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) ||
        (ucp_ep_get_cm_lane(ep) != UCP_NULL_LANE)) {
        return NULL;
    }

    return ucp_ep_recovery_arg(ep);
}

static ucp_wireup_tf_reply_t *ucp_wireup_tf_reply_get(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_wireup_tf_recovery_arg(ep);

    if ((arg == NULL) || (arg->tf_reply == NULL)) {
        return NULL;
    }

    return arg->tf_reply;
}

static void ucp_wireup_tf_reply_free(ucp_wireup_tf_reply_t *reply)
{
    if (reply == NULL) {
        return;
    }

    ucp_wireup_free_lane_tokens(reply->provided_lane_map, reply->rx_tokens);
    ucs_free(reply->address);
    ucs_free(reply);
}

static void ucp_wireup_lanes_addr_request_reply(
        ucp_ep_h ep, ucp_wireup_tf_reply_t *reply,
        const ucp_unpacked_address_t *remote_address, const void *address,
        size_t address_length)
{
    ucp_lane_map_t peer_unaware, to_rebuild, rebuilt, provided;
    ucp_lane_index_t lane;
    ucp_ep_recovery_arg_t *arg;
    ucp_ep_recovery_probe_t *probe;
    ucs_status_t status;

    /* Lanes still up take the software path. A lane invalidated for this
     * request is skipped here: its error completion holds it, and the hold
     * puts it in the failed set that rebuild walks. */
    peer_unaware = reply->provided_lane_map & ~ucp_ep_get_failed_lanes(ep) &
                   ~reply->skip_lanes;
    if (peer_unaware != 0) {
        ucs_debug("ep %p: LANES_ADDR_REQ triggering local failover for "
                  "asymmetric failure on lanes 0x%" PRIx64,
                  ep, (uint64_t)peer_unaware);
        status = ucp_ep_failover_reconfig(ep, peer_unaware,
                                          UCS_ERR_CONNECTION_RESET);
        if (status != UCS_OK) {
            /* Deferred: this handler may run in async context. Do not
             * answer on the unrecovered endpoint. */
            ucs_diag("ep %p: local failover for LANES_ADDR_REQ failed: %s", ep,
                     ucs_status_string(status));
            ucp_ep_set_lanes_failed_schedule(ep, 0, status);
            return;
        }
    }

    to_rebuild = reply->provided_lane_map & ucp_ep_get_failed_lanes(ep);
    rebuilt    = ucp_ep_recovery_rebuild_lanes(ep, to_rebuild, remote_address,
                                               address, address_length);

    provided = rebuilt;
    arg      = ucp_ep_recovery_arg(ep);
    if (arg != NULL) {
        ucs_for_each_bit(lane, to_rebuild) {
            if (!ucp_wireup_ep_test(ucp_ep_get_lane(ep, lane))) {
                continue;
            }

            probe = &arg->probe[lane];
            if (probe->peer_request_id != reply->request_id) {
                probe->peer_request_id = reply->request_id;
                probe->remote_ready    = 0;
            }

            probe->ready_sent = 0;
        }
    }

    ucs_debug("ep %p: LANES_ADDR_REQ requested=0x%" PRIx64
              " provided=0x%" PRIx64 " to_rebuild=0x%" PRIx64
              " rebuilt=0x%" PRIx64,
              ep, (uint64_t)reply->requested_lane_map,
              (uint64_t)reply->provided_lane_map, (uint64_t)to_rebuild,
              (uint64_t)rebuilt);

    if (rebuilt != 0) {
        ucp_wireup_eps_progress_sched(ep);
    }

    /* Always reply, even if provided == 0, so the initiator knows the peer
     * handled the request. The reply answers the lanes the request provided,
     * so its RX tokens belong to them. */
    ucp_wireup_send_lanes_addr_msg(ep, UCP_WIREUP_MSG_LANES_ADDR_REPLY,
                                   reply->provided_lane_map, provided,
                                   reply->request_id, reply->rx_tokens);
    ucp_wireup_recovery_progress(ep);
}

static unsigned ucp_wireup_tf_reply_progress(void *arg);

static int
ucp_wireup_tf_reply_remove_filter(const ucs_callbackq_elem_t *elem, void *arg)
{
    return (elem->cb == ucp_wireup_tf_reply_progress) && (elem->arg == arg);
}

static void ucp_wireup_tf_reply_schedule(ucp_ep_h ep)
{
    ucp_wireup_tf_reply_t *reply = ucp_wireup_tf_reply_get(ep);

    if ((reply == NULL) || (reply->waiting != 0) || reply->scheduled) {
        return;
    }

    /* Run after the error handler returns, so the transport has saved the
     * transmit range before the reply rebuilds the lane. */
    reply->scheduled = 1;
    ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                              ucp_wireup_tf_reply_progress, ep);
    ucp_worker_signal_internal(ep->worker);
}

static void ucp_wireup_tf_reply_finish(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_wireup_tf_recovery_arg(ep);
    ucp_unpacked_address_t remote_address;
    ucp_wireup_tf_reply_t *reply;
    ucs_status_t status;

    reply = ucp_wireup_tf_reply_get(ep);
    if ((reply == NULL) || (reply->waiting != 0)) {
        return;
    }

    /* Steal it before sending. A completion nested under the send must not
     * finish this reply again. */
    arg->tf_reply = NULL;
    memset(&remote_address, 0, sizeof(remote_address));
    if (reply->address != NULL) {
        status = ucp_address_unpack(ep->worker, reply->address,
                                    UCP_ADDRESS_PACK_FLAGS_ALL,
                                    &remote_address);
        if (status != UCS_OK) {
            ucs_error("ep %p: deferred address unpack failed: %s", ep,
                      ucs_status_string(status));
            memset(&remote_address, 0, sizeof(remote_address));
        }
    }

    ucp_wireup_lanes_addr_request_reply(ep, reply, &remote_address,
                                        reply->address, reply->address_length);
    ucs_free(remote_address.address_list);
    ucp_wireup_tf_reply_free(reply);
}

static unsigned ucp_wireup_tf_reply_progress(void *arg)
{
    ucp_ep_h ep                  = arg;
    ucp_wireup_tf_reply_t *reply = ucp_wireup_tf_reply_get(ep);

    if (reply == NULL) {
        return 0;
    }

    reply->scheduled = 0;
    if (reply->waiting != 0) {
        return 0;
    }

    ucp_wireup_tf_reply_finish(ep);
    return 1;
}

static ucs_status_t
ucp_wireup_tf_reply_store(ucp_ep_h ep, const ucp_wireup_msg_lanes_info_t *info,
                          uint32_t request_id, ucp_lane_map_t skip_lanes,
                          ucp_lane_map_t waiting,
                          ucp_wireup_lane_token_t *rx_tokens,
                          const void *address, size_t address_length)
{
    ucp_ep_recovery_arg_t *arg = ucp_wireup_tf_recovery_arg(ep);
    ucp_wireup_tf_reply_t *reply;
    void *copy = NULL;

    ucs_assert(arg != NULL);

    if (address_length > 0) {
        copy = ucs_malloc(address_length, "ucp_tf_reply_addr");
        if (copy == NULL) {
            return UCS_ERR_NO_MEMORY;
        }

        memcpy(copy, address, address_length);
    }

    reply = arg->tf_reply;
    if (reply == NULL) {
        reply = ucs_calloc(1, sizeof(*reply), "ucp_tf_reply");
        if (reply == NULL) {
            ucs_free(copy);
            return UCS_ERR_NO_MEMORY;
        }

        arg->tf_reply = reply;
    } else {
        ucp_wireup_free_lane_tokens(reply->provided_lane_map, reply->rx_tokens);
        ucs_free(reply->address);
    }

    reply->request_id         = request_id;
    reply->requested_lane_map = info->requested_lane_map;
    reply->provided_lane_map  = info->provided_lane_map;
    reply->skip_lanes         = skip_lanes;
    /* The sender matches the new id only. A lane this request does not
     * name is no longer answered here. */
    reply->waiting            = (reply->waiting & info->provided_lane_map) |
                                waiting;
    reply->address            = copy;
    reply->address_length     = address_length;
    memcpy(reply->rx_tokens, rx_tokens, sizeof(reply->rx_tokens));
    memset(rx_tokens, 0, sizeof(reply->rx_tokens));
    ucs_debug("ep %p: LANES_ADDR_REQ defer reply id 0x%x waiting 0x%" PRIx64,
              ep, request_id, (uint64_t)reply->waiting);
    /* A lane dropped by this request has no completion that sends the reply. */
    if (reply->waiting == 0) {
        ucp_wireup_tf_reply_schedule(ep);
    }

    return UCS_OK;
}

void ucp_wireup_tf_reply_lanes_failed(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    ucp_wireup_tf_reply_t *reply = ucp_wireup_tf_reply_get(ep);

    if ((reply == NULL) || ((reply->waiting & lanes) == 0)) {
        return;
    }

    reply->waiting &= ~lanes;
    ucs_debug("ep %p: reply waiting 0x%" PRIx64 " cleared 0x%" PRIx64, ep,
              (uint64_t)reply->waiting, (uint64_t)lanes);
    ucp_wireup_tf_reply_schedule(ep);
}

void ucp_wireup_tf_reply_discard(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_wireup_tf_recovery_arg(ep);
    ucp_wireup_tf_reply_t *reply;

    if ((arg == NULL) || (arg->tf_reply == NULL)) {
        return;
    }

    reply = arg->tf_reply;
    if (reply->scheduled) {
        ucs_callbackq_remove_oneshot(&ep->worker->uct->progress_q, ep,
                                     ucp_wireup_tf_reply_remove_filter, ep);
    }

    ucp_wireup_tf_reply_free(reply);
    arg->tf_reply = NULL;
}

static UCS_F_NOINLINE void ucp_wireup_process_lanes_addr_request(
        ucp_worker_h worker, ucp_ep_h ep, const ucp_wireup_msg_t *msg,
        const ucp_wireup_msg_lanes_info_t *lanes_info, uint32_t request_id,
        const ucp_wireup_lane_token_t *tx_tokens,
        const ucp_unpacked_address_t *remote_address, const void *address,
        size_t address_length)
{
    ucp_wireup_tf_reply_t immediate;
    ucp_wireup_lane_token_t rx_tokens[UCP_MAX_LANES];
    ucp_lane_map_t invalidated, pending, already, armed, not_armed;
    ucs_status_t status;

    ucp_ep_update_remote_id(ep, msg->src_ep_id);

    /* A peer token means that lane already failed remotely. Derive the RX
     * token while the queue pair is still installed, then move it to error.
     * Rebuild and the reply wait for that completion, which holds the lane.
     * A request id behind one already accepted for that lane is ignored, so
     * it cannot invalidate the replacement queue pair. */
    memset(rx_tokens, 0, sizeof(rx_tokens));
    invalidated = 0;
    pending     = 0;
    if (request_id != 0) {
        if (!ucp_ep_tf_accept_peer_req(ep, lanes_info->provided_lane_map,
                                       request_id)) {
            ucs_debug("ep %p: LANES_ADDR_REQ id 0x%x is stale", ep, request_id);
            return;
        }

        invalidated = ucp_ep_tf_invalidate_lanes(ep,
                                                 lanes_info->provided_lane_map,
                                                 0, request_id);
        ucp_wireup_derive_rx_tokens(ep, lanes_info->provided_lane_map,
                                    tx_tokens, rx_tokens, 1);
        /* This request replaces the parked reply. A lane already waiting
         * keeps that bit and is not invalidated again. */
        already = 0;
        if (ucp_wireup_tf_reply_get(ep) != NULL) {
            already = ucp_wireup_tf_reply_get(ep)->waiting;
        }

        pending = ucp_ep_tf_lanes_to_invalidate(ep, invalidated) & ~already;
    }

    if ((pending != 0) || (ucp_wireup_tf_reply_get(ep) != NULL)) {
        status = ucp_wireup_tf_reply_store(ep, lanes_info, request_id,
                                           invalidated, pending, rx_tokens,
                                           address, address_length);
        if (status != UCS_OK) {
            goto err;
        }

        /* Installed before the invalidate, so a completion that arrives
         * from it can finish the reply. A lane left out has no completion,
         * so fail it locally instead of leaving it up. */
        armed     = ucp_ep_tf_invalidate_uct_eps(ep, pending);
        not_armed = pending & ~armed;
        if (not_armed != 0) {
            ucp_ep_set_lanes_failed_schedule(ep, not_armed,
                                             UCS_ERR_CONNECTION_RESET);
        }
    } else {
        memset(&immediate, 0, sizeof(immediate));
        immediate.request_id         = request_id;
        immediate.requested_lane_map = lanes_info->requested_lane_map;
        immediate.provided_lane_map  = lanes_info->provided_lane_map;
        immediate.skip_lanes         = invalidated;
        memcpy(immediate.rx_tokens, rx_tokens, sizeof(immediate.rx_tokens));
        memset(rx_tokens, 0, sizeof(rx_tokens));
        ucp_wireup_lanes_addr_request_reply(ep, &immediate, remote_address,
                                            address, address_length);
        ucp_wireup_free_lane_tokens(immediate.provided_lane_map,
                                    immediate.rx_tokens);
    }

    goto out;

err:
    ucs_assert(status == UCS_ERR_NO_MEMORY);
    /* No memory for the deferred reply. Failing lanes cannot recover. */
    ucs_error("ep %p: failed to defer LANES_ADDR reply: %s", ep,
              ucs_status_string(status));
    ucp_wireup_tf_reply_discard(ep);
    ucp_ep_set_lanes_failed_schedule(ep, 0, status);
out:
    ucp_wireup_free_lane_tokens(lanes_info->provided_lane_map, rx_tokens);
}

static ucp_lane_map_t
ucp_wireup_lanes_with_tokens(ucp_lane_map_t lane_map,
                             const ucp_wireup_lane_token_t *tokens)
{
    ucp_lane_map_t lanes = 0;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lane_map) {
        if ((tokens[lane].token != NULL) && (tokens[lane].len > 0)) {
            lanes |= UCS_BIT(lane);
        }
    }

    return lanes;
}

void ucp_wireup_recovery_progress(ucp_ep_h ep)
{
    const ucp_tl_bitmap_t tl_bitmap = UCS_STATIC_BITMAP_ZERO_INITIALIZER;
    ucp_ep_recovery_arg_t *arg      = ucp_ep_recovery_arg(ep);
    ucp_lane_map_t ready            = 0;
    int legacy = ucp_ep_config(ep)->key.dst_version <
                 UCP_MIN_DST_VERSION_WIREUP_RECOVERY_READY;
    ucp_ep_recovery_probe_t *probe;
    ucp_lane_index_t lane;
    ucp_lane_map_t local_ready;
    uint8_t type;
    uint32_t request_id;

    if ((arg == NULL) || (ep->flags & UCP_EP_FLAG_FAILED)) {
        return;
    }

    local_ready = ucp_wireup_recovery_local_ready(ep,
                                                  ucp_ep_get_failed_lanes(ep));
    ucs_for_each_bit(lane, local_ready) {
        probe = &arg->probe[lane];
        if (!legacy && !probe->ready_sent &&
            ((probe->request_id != 0) || (probe->peer_request_id != 0))) {
            /* Tokens were exchanged without waiting for the auxiliary probe.
             * Update readiness using the same exchange id and no tokens. */
            if (probe->peer_request_id != 0) {
                type       = UCP_WIREUP_MSG_LANES_ADDR_REPLY;
                request_id = probe->peer_request_id;
            } else {
                type       = UCP_WIREUP_MSG_LANES_ADDR_ACK;
                request_id = probe->request_id;
            }
            ucs_debug("ep %p: send %s ready lane %d request id 0x%x", ep,
                      ucp_wireup_msg_str(type), lane, request_id);
            if (ucp_wireup_msg_send_full(ep, type, &tl_bitmap, NULL, 0, 0,
                                         UCS_BIT(lane), request_id,
                                         NULL) != UCS_OK) {
                return;
            }
            probe->ready_sent = 1;
        }
        if (legacy || probe->remote_ready) {
            ready |= UCS_BIT(lane);
        }
    }

    if (ready != 0) {
        ucs_for_each_bit(lane, ready) {
            ucp_wireup_ep_destroy_aux_ep(
                    ucp_wireup_ep(ucp_ep_get_lane(ep, lane)));
            ucs_debug("ep %p: recovered p2p-lane[%d] via rsc[%d], "
                      "request id 0x%x peer request id 0x%x",
                      ep, lane, ucp_ep_get_rsc_index(ep, lane),
                      arg->probe[lane].request_id,
                      arg->probe[lane].peer_request_id);
        }
        ucp_wireup_update_flags(ep, ready,
                                UCP_WIREUP_EP_FLAG_REMOTE_CONNECTED |
                                        UCP_WIREUP_EP_FLAG_READY);
        ucp_wireup_eps_progress_sched(ep);
    }
}

static void ucp_wireup_process_lanes_state(ucp_ep_h ep, uint8_t type,
                                           uint32_t request_id,
                                           ucp_lane_map_t ready)
{
    ucp_ep_recovery_arg_t *arg = ucp_wireup_tf_recovery_arg(ep);
    ucp_ep_recovery_probe_t *probe;
    ucp_lane_index_t lane;
    uint32_t expected_id;

    if (arg == NULL) {
        return;
    }

    ucs_for_each_bit(lane, ready) {
        probe       = &arg->probe[lane];
        expected_id = (type == UCP_WIREUP_MSG_LANES_ADDR_REPLY) ?
                              probe->request_id :
                              probe->peer_request_id;
        if ((request_id != 0) && (request_id == expected_id)) {
            probe->remote_ready = 1;
        }
    }
    ucp_wireup_recovery_progress(ep);
}

static void
ucp_wireup_store_rx_tokens(ucp_ep_h ep,
                           const ucp_wireup_msg_lanes_info_t *lanes_info,
                           uint32_t request_id, int from_ack,
                           const ucp_wireup_lane_token_t *rx_tokens)
{
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lanes_info->requested_lane_map) {
        if (rx_tokens[lane].len == 0) {
            continue;
        }

        ucp_ep_tf_save_rx(ep, lane, request_id, from_ack,
                          rx_tokens[lane].token, rx_tokens[lane].len);
    }
}

/* A token in the reply means the remote side already failed that lane.
 * Record it and move the transport endpoint to error. The completion holds
 * the lane and purges it. A lane that stays up takes the software path. */
static ucs_status_t
ucp_wireup_invalidate_unaware_failed_lanes(
        ucp_ep_h ep, const ucp_wireup_msg_lanes_info_t *lanes_info,
        uint32_t request_id, const ucp_wireup_lane_token_t *tx_tokens,
        const ucp_wireup_lane_token_t *rx_tokens)
{
    ucp_lane_map_t invalidated = 0;
    ucp_lane_map_t lanes, leftover, pending, armed;
    ucs_status_t status;

    if (request_id == 0) {
        return UCS_OK;
    }

    lanes = ucp_wireup_lanes_with_tokens(lanes_info->requested_lane_map,
                                         rx_tokens) |
            ucp_wireup_lanes_with_tokens(lanes_info->provided_lane_map,
                                         tx_tokens);
    lanes &= ~ucp_ep_get_failed_lanes(ep);
    if (lanes != 0) {
        invalidated = ucp_ep_tf_invalidate_lanes(ep, lanes, request_id, 0);
    }

    /* Reply RX token is the peer receive position. Store it before the
     * transport endpoint moves to error, including lanes this reply does
     * not move. */
    ucp_wireup_store_rx_tokens(ep, lanes_info, request_id, 0, rx_tokens);
    pending  = ucp_ep_tf_lanes_to_invalidate(ep, invalidated);
    armed    = ucp_ep_tf_invalidate_uct_eps(ep, pending);
    /* A lane that did not move to error still has its transport endpoint. */
    leftover = (lanes & ~invalidated) | (pending & ~armed);
    if (leftover == 0) {
        return UCS_OK;
    }

    status = ucp_ep_failover_reconfig(ep, leftover, UCS_ERR_CONNECTION_RESET);
    if (status != UCS_OK) {
        /* Deferred: this handler may run in async context. Do not answer
         * on the unrecovered endpoint. */
        ucs_diag("ep %p: failover after reply tokens failed: %s", ep,
                 ucs_status_string(status));
        ucp_ep_set_lanes_failed_schedule(ep, 0, status);
        return status;
    }

    return UCS_OK;
}

static UCS_F_NOINLINE void ucp_wireup_process_lanes_addr_reply(
        ucp_worker_h worker, ucp_ep_h ep, const ucp_wireup_msg_t *msg,
        const ucp_wireup_msg_lanes_info_t *lanes_info, uint32_t request_id,
        const ucp_wireup_lane_token_t *tx_tokens,
        const ucp_unpacked_address_t *remote_address, const void *address,
        size_t address_length)
{
    ucp_wireup_lane_token_t rx_tokens[UCP_MAX_LANES];
    ucp_lane_map_t rebuilt, acked;
    ucp_lane_index_t lane;
    ucp_ep_recovery_arg_t *arg;

    ucp_ep_update_remote_id(ep, msg->src_ep_id);

    rebuilt = ucp_ep_recovery_rebuild_lanes(ep,
                                            lanes_info->provided_lane_map &
                                                    ucp_ep_get_failed_lanes(ep),
                                            remote_address, address,
                                            address_length);
    arg     = ucp_ep_recovery_arg(ep);
    if (arg != NULL) {
        ucs_for_each_bit(lane, rebuilt) {
            arg->probe[lane].ready_sent = 0;
        }
    }

    ucp_ep_recovery_on_reply_received(ep);

    ucs_debug("ep %p: LANES_ADDR_REP requested=0x%" PRIx64
              " provided=0x%" PRIx64 " rebuilt=0x%" PRIx64,
              ep, lanes_info->requested_lane_map, lanes_info->provided_lane_map,
              rebuilt);

    if (rebuilt != 0) {
        ucp_wireup_eps_progress_sched(ep);
    }

    /* ucp_ep_recovery_progress owns FAILED-bit clearing and the retry
     * cadence; do not clear or re-send inline here. */

    if (!ucp_wireup_ep_supports_tokens(ep)) {
        /* The ACK exists only to carry tokens, and a peer which does not add
         * the trailer would not know the message type either */
        return;
    }

    ucs_assert(request_id != 0);

    /* Derive RX tokens from the reply TX tokens, including a lane whose
     * exchange is already closed. They go back on the ACK. A destroyed
     * queue pair leaves a hole. */
    memset(rx_tokens, 0, sizeof(rx_tokens));
    ucp_wireup_derive_rx_tokens(ep, lanes_info->provided_lane_map, tx_tokens,
                                rx_tokens, 0);
    acked = ucp_wireup_lanes_with_tokens(lanes_info->provided_lane_map,
                                         rx_tokens);
    ucp_wireup_send_lanes_addr_msg(ep, UCP_WIREUP_MSG_LANES_ADDR_ACK,
                                   lanes_info->provided_lane_map, 0, request_id,
                                   rx_tokens);
    ucp_wireup_free_lane_tokens(lanes_info->provided_lane_map, rx_tokens);
    ucp_ep_tf_lanes_purge_outstanding(ep, lanes_info->requested_lane_map,
                                      request_id, 0, acked);
    ucp_wireup_recovery_progress(ep);
}

/* Locate the lanes info and the optional token trailer of a LANES_ADDR
 * message, and return the packed addresses which follow them. The exchange
 * generation is 0 if the peer added no trailer. TX and RX tokens are returned
 * in @a tx_tokens and @a rx_tokens, indexed by lane. */
static ucs_status_t ucp_wireup_parse_lanes_addr(
        ucp_ep_h ep, const ucp_wireup_msg_t *msg, size_t length,
        const ucp_wireup_msg_lanes_info_t **lanes_info_p,
        ucp_lane_map_t *ready_lane_map_p, uint32_t *request_id_p,
        ucp_wireup_lane_token_t *tx_tokens, ucp_wireup_lane_token_t *rx_tokens,
        const void **address_p)
{
    ucp_lane_index_t num_lanes = ucp_ep_num_lanes(ep);
    size_t state_length = ucp_wireup_msg_lanes_state_length(ep, msg->type);
    const ucp_wireup_msg_tokens_info_t *tokens_info;
    const ucp_wireup_msg_lanes_state_t *lanes_state;
    const ucp_wireup_msg_lanes_info_t *lanes_info;
    size_t remain, consumed;
    ucs_status_t status;
    const void *ptr;

    if (length < (sizeof(*msg) + sizeof(*lanes_info))) {
        ucs_warn("ep %p: dropping truncated %s of %zu bytes", ep,
                 ucp_wireup_msg_str(msg->type), length);
        return UCS_ERR_MESSAGE_TRUNCATED;
    }

    lanes_info    = (const ucp_wireup_msg_lanes_info_t*)(msg + 1);
    ptr           = UCS_PTR_TYPE_OFFSET(lanes_info,
                                        ucp_wireup_msg_lanes_info_t);
    remain        = length - sizeof(*msg) - sizeof(*lanes_info);
    *lanes_info_p = lanes_info;
    *request_id_p = 0;
    *ready_lane_map_p = 0;

    /* A bit past this endpoint indexes ep->ext->uct_eps, which is NULL while
     * the endpoint has at most UCP_MAX_FAST_PATH_LANES lanes. */
    if (((lanes_info->requested_lane_map & ~UCS_MASK(num_lanes)) != 0) ||
        ((lanes_info->provided_lane_map & ~UCS_MASK(num_lanes)) != 0)) {
        ucs_warn("ep %p: dropping %s with a lane map outside the endpoint "
                 "(requested 0x%" PRIx64 " provided 0x%" PRIx64 " lanes %u)",
                 ep, ucp_wireup_msg_str(msg->type),
                 (uint64_t)lanes_info->requested_lane_map,
                 (uint64_t)lanes_info->provided_lane_map, num_lanes);
        return UCS_ERR_INVALID_PARAM;
    }

    if (!ucp_wireup_ep_supports_tokens(ep)) {
        /* The peer adds no token trailer, the addresses follow the lanes info
         * directly */
        *address_p = ptr;
        return UCS_OK;
    }

    if (state_length != 0) {
        if (remain < state_length) {
            ucs_warn("ep %p: dropping %s without lane state", ep,
                     ucp_wireup_msg_str(msg->type));
            return UCS_ERR_MESSAGE_TRUNCATED;
        }

        lanes_state = ptr;
        if (lanes_state->ready_lane_map & ~UCS_MASK(num_lanes)) {
            ucs_warn("ep %p: dropping %s with invalid ready lanes", ep,
                     ucp_wireup_msg_str(msg->type));
            return UCS_ERR_INVALID_PARAM;
        }
        *ready_lane_map_p = lanes_state->ready_lane_map;
        ptr               = UCS_PTR_BYTE_OFFSET(ptr, state_length);
        remain           -= state_length;
    }

    if (remain < sizeof(*tokens_info)) {
        ucs_warn("ep %p: dropping %s without a token trailer", ep,
                 ucp_wireup_msg_str(msg->type));
        return UCS_ERR_MESSAGE_TRUNCATED;
    }

    tokens_info = ptr;
    ptr         = UCS_PTR_TYPE_OFFSET(tokens_info,
                                      ucp_wireup_msg_tokens_info_t);
    remain     -= sizeof(*tokens_info);

    ucs_assert((tx_tokens != NULL) && (rx_tokens != NULL));
    status = ucp_wireup_read_token_section(lanes_info->provided_lane_map, ptr,
                                           remain, &consumed, tx_tokens);
    if (status == UCS_OK) {
        ptr     = UCS_PTR_BYTE_OFFSET(ptr, consumed);
        remain -= consumed;
        status = ucp_wireup_read_token_section(lanes_info->requested_lane_map,
                                               ptr, remain, &consumed,
                                               rx_tokens);
    }

    if (status != UCS_OK) {
        ucs_warn("ep %p: dropping %s with a malformed token section", ep,
                 ucp_wireup_msg_str(msg->type));
        return status;
    }

    *request_id_p = tokens_info->request_id;
    *address_p    = UCS_PTR_BYTE_OFFSET(ptr, consumed);
    return UCS_OK;
}

static ucs_status_t ucp_wireup_msg_handler(void *arg, void *data,
                                           size_t length, unsigned flags)
{
    ucp_worker_h worker                           = arg;
    ucp_wireup_msg_t *msg                         = data;
    ucp_ep_h ep                                   = NULL;
    uint32_t request_id                           = 0;
    ucp_lane_map_t ready                          = 0;
    const ucp_wireup_msg_lanes_info_t *lanes_info = NULL;
    ucp_wireup_lane_token_t tx_tokens[UCP_MAX_LANES];
    ucp_wireup_lane_token_t rx_tokens[UCP_MAX_LANES];
    const void *address_ptr;
    size_t address_length;
    ucp_wireup_msg_lanes_info_t current_lanes;
    ucp_ep_recovery_arg_t *recovery_arg;
    ucp_lane_index_t lane;
    ucp_lane_map_t current;
    ucp_unpacked_address_t remote_address;
    ucs_status_t status;

    UCS_ASYNC_BLOCK(&worker->async);

    if (msg->dst_ep_id != UCS_PTR_MAP_KEY_INVALID) {
        UCP_WORKER_GET_EP_BY_ID(
                &ep, worker, msg->dst_ep_id,
                if (msg->type != UCP_WIREUP_MSG_EP_CHECK) { goto out; },
                "WIREUP message (%d src_ep_id 0x%" PRIx64 " sn %d)", msg->type,
                msg->src_ep_id, msg->conn_sn);

        if ((msg->type == UCP_WIREUP_MSG_EP_CHECK) && (ep != NULL)) {
            /* UCP EP is valid, no need for any other actions when handling
             * EP_CHECK message (e.g. can avoid remote address unpacking) */
            goto out;
        }
    }

    address_ptr = msg + 1;
    if (ucp_wireup_msg_is_lanes_addr(msg->type)) {
        ucs_assert(ep != NULL);
        memset(tx_tokens, 0, sizeof(tx_tokens));
        memset(rx_tokens, 0, sizeof(rx_tokens));
        status = ucp_wireup_parse_lanes_addr(ep, msg, length, &lanes_info,
                                             &ready, &request_id, tx_tokens,
                                             rx_tokens, &address_ptr);
        if ((status != UCS_OK) ||
            ((ready != 0) && (msg->src_ep_id != ucp_ep_remote_id(ep)))) {
            goto out;
        }
    }

    if ((ready != 0) && (lanes_info->requested_lane_map == 0) &&
        (lanes_info->provided_lane_map == 0)) {
        ucp_wireup_process_lanes_state(ep, msg->type, request_id, ready);
        goto out;
    }

    address_length = UCS_PTR_BYTE_DIFF(address_ptr,
                                       UCS_PTR_BYTE_OFFSET(data, length));

    status = ucp_address_unpack(worker, address_ptr, UCP_ADDRESS_PACK_FLAGS_ALL,
                                &remote_address);
    if (status != UCS_OK) {
        ucs_error("failed to unpack address: %s", ucs_status_string(status));
        goto out;
    }

    if (msg->type == UCP_WIREUP_MSG_ACK) {
        ucs_assert(remote_address.address_count == 0);
        ucp_wireup_process_ack(worker, ep, msg);
    } else if (msg->type == UCP_WIREUP_MSG_PRE_REQUEST) {
        ucp_wireup_process_pre_request(worker, ep, msg, &remote_address);
    } else if (msg->type == UCP_WIREUP_MSG_REQUEST) {
        ucp_wireup_process_request(worker, ep, msg, &remote_address);
    } else if (msg->type == UCP_WIREUP_MSG_REPLY) {
        ucp_wireup_process_reply(worker, ep, msg, &remote_address);
    } else if (msg->type == UCP_WIREUP_MSG_REPLY_RECONFIG) {
        ucp_wireup_process_reply_reconfig(worker, ep, msg, &remote_address);
    } else if (msg->type == UCP_WIREUP_MSG_EP_CHECK) {
        ucs_assert((msg->dst_ep_id != UCS_PTR_MAP_KEY_INVALID) && (ep == NULL));
        ucp_wireup_send_ep_removed(worker, msg, &remote_address);
    } else if (msg->type == UCP_WIREUP_MSG_EP_REMOVED) {
        ucs_assert(msg->dst_ep_id != UCS_PTR_MAP_KEY_INVALID);
        ucp_ep_set_lanes_failed_schedule(ep, 0, UCS_ERR_CONNECTION_RESET);
    } else if (msg->type == UCP_WIREUP_MSG_LANES_ADDR_REQUEST) {
        ucs_assert(lanes_info != NULL);
        ucp_wireup_process_lanes_addr_request(worker, ep, msg, lanes_info,
                                              request_id, tx_tokens,
                                              &remote_address, address_ptr,
                                              address_length);
    } else if (msg->type == UCP_WIREUP_MSG_LANES_ADDR_REPLY) {
        ucs_assert(lanes_info != NULL);
        if (ucp_ep_config(ep)->key.dst_version >=
            UCP_MIN_DST_VERSION_WIREUP_RECOVERY_READY) {
            recovery_arg = ucp_ep_recovery_arg(ep);
            current      = 0;
            if (recovery_arg != NULL) {
                ucs_for_each_bit(lane, lanes_info->requested_lane_map |
                                               lanes_info->provided_lane_map) {
                    if (recovery_arg->probe[lane].request_id == request_id) {
                        current |= UCS_BIT(lane);
                    }
                }
            }
            if (current == 0) {
                goto out_free_address;
            }
            current_lanes.requested_lane_map = lanes_info->requested_lane_map &
                                               current;
            current_lanes.provided_lane_map  = lanes_info->provided_lane_map &
                                               current;
            lanes_info                       = &current_lanes;
        }
        status = ucp_wireup_invalidate_unaware_failed_lanes(ep, lanes_info,
                                                            request_id,
                                                            tx_tokens,
                                                            rx_tokens);
        if (status == UCS_OK) {
            ucp_wireup_process_lanes_addr_reply(worker, ep, msg, lanes_info,
                                                request_id, tx_tokens,
                                                &remote_address, address_ptr,
                                                address_length);
        }
    } else if (msg->type == UCP_WIREUP_MSG_LANES_ADDR_ACK) {
        ucs_assert(lanes_info != NULL);
        ucp_wireup_store_rx_tokens(ep, lanes_info, request_id, 1, rx_tokens);
        ucs_debug("ep %p: LANES_ADDR_ACK request_id=0x%" PRIx32
                  " requested=0x%" PRIx64,
                  ep, request_id, lanes_info->requested_lane_map);
        ucp_ep_tf_lanes_purge_outstanding(ep, lanes_info->requested_lane_map,
                                          request_id, 1,
                                          lanes_info->requested_lane_map);
    } else {
        ucs_bug("invalid wireup message");
    }

    if (ready != 0) {
        ucp_wireup_process_lanes_state(ep, msg->type, request_id, ready);
    }

out_free_address:
    ucs_free(remote_address.address_list);

out:
    UCS_ASYNC_UNBLOCK(&worker->async);
    return UCS_OK;
}

uct_ep_h ucp_wireup_extract_lane(ucp_ep_h ep, ucp_lane_index_t lane)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);

    if ((uct_ep != NULL) && ucp_wireup_ep_test(uct_ep)) {
        return ucp_wireup_ep_extract_next_ep(uct_ep);
    } else {
        ucp_ep_set_lane(ep, lane, NULL);
        return uct_ep;
    }
}

static void
ucp_wireup_replay_pending_request(uct_pending_req_t *self, ucp_ep_h ucp_ep)
{
    ucp_request_t *req       = ucs_container_of(self, ucp_request_t, send.uct);
    ucp_lane_index_t am_lane = ucp_ep_get_am_lane(ucp_ep);
    int pending_added;

    ucs_assert(req->send.ep == ucp_ep);

    if ((req->flags & UCP_REQUEST_FLAG_PROTO_SEND) &&
        ((ucp_ep->cfg_index != req->send.proto_config->ep_cfg_index) ||
         ucp_ep->worker->context->config.ext.proto_request_reset)) {
        if (ucp_wireup_ep_test(ucp_ep_get_lane(ucp_ep, am_lane))) {
            ucs_debug("ep %p: adding request %p to pending of lane %d", ucp_ep,
                      req, am_lane);
            req->send.lane = am_lane;
            pending_added  = ucp_request_pending_add(req);

            /* Pending add should always succeed, since am_lane is a wireup_ep */
            ucs_assertv_always(pending_added, "ep=%p req=%p am_lane=%d", ucp_ep,
                               req, am_lane);
        } else {
            /* This path should not be reachable from async thread, because only
             * wireup protocol can trigger an async thread callback, and in this
             * case there would be a wireup ep on am_lane.
             */
            ucp_trace_req(req, "replay proto %s",
                          req->send.proto_config->proto->name);
            ucp_proto_request_restart(req);
        }
    } else {
        ucp_trace_req(req, "replay proto %s lane %d",
                      (req->flags & UCP_REQUEST_FLAG_PROTO_SEND) ?
                      req->send.proto_config->proto->name : "N/A",
                      req->send.lane);
        ucp_request_send(req);
    }
}

void ucp_wireup_replay_pending_requests(ucp_ep_h ucp_ep,
                                        ucs_queue_head_t *tmp_pending_queue)
{
    uct_pending_req_t *uct_req;

    ucp_ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;
    /* Replay pending requests */
    ucs_queue_for_each_extract(uct_req, tmp_pending_queue, priv, 1) {
        ucp_wireup_replay_pending_request(uct_req, ucp_ep);
    }
    ucp_ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
}

static void
ucp_wireup_ep_lane_set_next_ep(ucp_ep_h ep, ucp_lane_index_t lane,
                               uct_ep_h uct_ep)
{
    ucs_trace("ep %p: wireup uct_ep[%d]=%p next set to %p", ep, lane,
              ucp_ep_get_lane(ep, lane), uct_ep);
    ucp_wireup_ep_set_next_ep(ucp_ep_get_lane(ep, lane), uct_ep,
                              ucp_ep_get_rsc_index(ep, lane));
}

static int ucp_wireup_should_activate_wiface(ucp_worker_iface_t *wiface,
                                             ucp_ep_h ep, ucp_lane_index_t lane)
{
    /* Activate worker iface if: a) new protocol selection logic is disabled; or
     * b) lane is used for checking a connection state; or c) the endpoint is a
     * mem-type ep. */
    return !wiface->worker->context->config.ext.proto_enable ||
           (ucp_ep_config(ep)->key.keepalive_lane == lane) ||
           (ep->flags & UCP_EP_FLAG_INTERNAL);
}

ucs_status_t
ucp_wireup_iface_ep_create(ucp_worker_iface_t *wiface,
                           const ucp_address_entry_t *address,
                           unsigned path_index, uct_ep_h *uct_ep_p)
{
    uct_ep_params_t uct_ep_params;

    uct_ep_params.field_mask        = UCT_EP_PARAM_FIELD_IFACE             |
                                      UCT_EP_PARAM_FIELD_DEV_ADDR          |
                                      UCT_EP_PARAM_FIELD_IFACE_ADDR        |
                                      UCT_EP_PARAM_FIELD_IFACE_ADDR_LENGTH |
                                      UCT_EP_PARAM_FIELD_PATH_INDEX;
    uct_ep_params.iface             = wiface->iface;
    uct_ep_params.dev_addr          = address->dev_addr;
    uct_ep_params.iface_addr        = address->iface_addr;
    uct_ep_params.iface_addr_length = address->iface_addr_len;
    uct_ep_params.path_index        = path_index;

    return uct_ep_create(&uct_ep_params, uct_ep_p);
}

static ucs_status_t
ucp_wireup_connect_lane_to_iface(ucp_ep_h ep, ucp_lane_index_t lane,
                                 unsigned path_index,
                                 ucp_worker_iface_t *wiface,
                                 const ucp_address_entry_t *address)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);
    ucs_status_t status;
    uct_ep_h wireup_ep;

    ucs_assert(wiface->attr.cap.flags & UCT_IFACE_FLAG_CONNECT_TO_IFACE);
    ucs_assertv_always((uct_ep == NULL) || ucp_wireup_ep_test(uct_ep),
                       "ep %p: lane %u (uct_ep=%p is_wireup=%d) exists", ep,
                       lane, uct_ep, ucp_wireup_ep_test(uct_ep));

    /* create an endpoint connected to the remote interface */
    ucs_trace("ep %p: connect uct_ep[%d] to addr %p", ep, lane, address);
    status = ucp_wireup_iface_ep_create(wiface, address, path_index, &uct_ep);
    if (status != UCS_OK) {
        /* coverity[leaked_storage] */
        return status;
    }

    if (ucp_ep_get_lane(ep, lane) == NULL) {
        if (/* Create wireup EP in case of CM lane is used, since a WIREUP EP is
             * used to keep user's pending requests and send WIREUP MSGs (if it
             * is WIREUP MSG lane) until CM and WIREUP_MSG phases are done. The
             * lane is added during WIREUP_MSG exchange or created as an initial
             * configuration after a connection request on a server side */
            ucp_ep_has_cm_lane(ep) ||
            /* Create wireup EP in case of presence p2p lanes and forced proto
             * restart since pending flush can be completed out of order on
             * lanes directly connected to iface without wireup EP */
            (ucp_ep_config(ep)->p2p_lanes &&
             ep->worker->context->config.ext.proto_request_reset)) {
            status = ucp_wireup_ep_create(ep, 1, &wireup_ep);
            if (status != UCS_OK) {
                /* coverity[leaked_storage] */
                return status;
            }

            ucp_ep_set_lane(ep, lane, wireup_ep);
            ucp_wireup_ep_lane_set_next_ep(ep, lane, uct_ep);
        } else {
            /* Assign the lane without wireup EP when out-of-band address
             * exchange is used */
            ucs_trace("ep %p: assign uct_ep[%d]=%p", ep, lane, uct_ep);
            ucp_ep_set_lane(ep, lane, uct_ep);
        }
    } else {
        /* If EP already exists, it's a wireup proxy, and we need to update
         * its next_ep instead of replacing it. */
        ucs_assert(ucp_wireup_ep_test(ucp_ep_get_lane(ep, lane)));
        ucs_assert(ucp_proxy_ep_extract(ucp_ep_get_lane(ep, lane)) == NULL);
        ucp_wireup_ep_lane_set_next_ep(ep, lane, uct_ep);
    }

    ucp_ep_lane_activate(ep, lane);
    if (ucp_wireup_should_activate_wiface(wiface, ep, lane)) {
        ucp_worker_iface_progress_ep(wiface);
    }

    return UCS_OK;
}

static ucs_status_t
ucp_wireup_connect_lane_to_ep(ucp_ep_h ep, unsigned ep_init_flags,
                              ucp_lane_index_t lane, unsigned path_index,
                              ucp_rsc_index_t rsc_index,
                              ucp_worker_iface_t *wiface,
                              const ucp_unpacked_address_t *remote_address)
{
    int connect_aux;
    uct_ep_h uct_ep;
    ucs_status_t status;

    if (ucp_ep_get_lane(ep, lane) == NULL) {
        status = ucp_wireup_ep_create(ep, 1, &uct_ep);
        if (status != UCS_OK) {
            /* coverity[leaked_storage] */
            return status;
        }

        ucs_trace("ep %p: assign uct_ep[%d]=%p wireup", ep, lane, uct_ep);
        ucp_ep_set_lane(ep, lane, uct_ep);
    } else {
        uct_ep = ucp_ep_get_lane(ep, lane);
        ucs_assert(ucp_wireup_ep_test(uct_ep));
    }

    ucs_trace("ep %p: connect uct_ep[%d]=%p to remote addr %p wireup", ep,
              lane, uct_ep, remote_address);
    connect_aux = !ucp_ep_init_flags_has_cm(ep_init_flags) &&
                  (lane == ucp_ep_get_wireup_msg_lane(ep));
    status      = ucp_wireup_ep_connect(ucp_ep_get_lane(ep, lane), ep_init_flags,
                                        rsc_index, path_index, connect_aux,
                                        remote_address);
    if (status != UCS_OK) {
        return status;
    }

    if (ucp_wireup_should_activate_wiface(wiface, ep, lane)) {
        ucp_worker_iface_progress_ep(wiface);
    }

    return UCS_OK;
}

static ucs_status_t
ucp_wireup_connect_lane(ucp_ep_h ep, unsigned ep_init_flags,
                        ucp_lane_index_t lane, unsigned path_index,
                        const ucp_unpacked_address_t *remote_address,
                        unsigned addr_index)
{
    ucp_worker_h worker = ep->worker;
    ucp_rsc_index_t rsc_index;
    ucp_worker_iface_t *wiface;
    ucp_address_entry_t *address;

    ucs_trace("ep %p: connect lane[%d]", ep, lane);

    ucs_assert(lane != ucp_ep_get_cm_lane(ep));

    ucs_assert_always(remote_address != NULL);
    ucs_assert_always(remote_address->address_list != NULL);
    ucs_assert_always(addr_index <= remote_address->address_count);

    rsc_index  = ucp_ep_get_rsc_index(ep, lane);
    wiface     = ucp_worker_iface(worker, rsc_index);

    /*
     * create a wireup endpoint which will start connection establishment
     * protocol using an auxiliary transport.
     */
    if (ucp_ep_is_lane_p2p(ep, lane)) {
        return ucp_wireup_connect_lane_to_ep(ep, ep_init_flags, lane,
                                             path_index, rsc_index, wiface,
                                             remote_address);
    } else if (ucp_worker_is_tl_2iface(worker, rsc_index)) {
        address = &remote_address->address_list[addr_index];
        return ucp_wireup_connect_lane_to_iface(ep, lane, path_index, wiface,
                                                address);
    } else {
        return UCS_ERR_UNREACHABLE;
    }
}

static const char *
ucp_wireup_get_lane_index_str(ucp_lane_index_t lane, char *buf, size_t max)
{
    if (lane != UCP_NULL_LANE) {
        ucs_snprintf_safe(buf, max, "%d", lane);
    } else {
        ucs_strncpy_safe(buf, "<none>", max);
    }

    return buf;
}

static void ucp_wireup_print_config(ucp_worker_h worker,
                                    const ucp_ep_config_key_t *key,
                                    const char *title,
                                    const unsigned *addr_indices,
                                    ucp_rsc_index_t cm_index,
                                    ucs_log_level_t log_level)
{
    char am_lane_str[8];
    char wireup_msg_lane_str[8];
    char cm_lane_str[8];
    char keepalive_lane_str[8];
    ucp_lane_index_t lane;

    if (!ucs_log_is_enabled(log_level)) {
        return;
    }

    ucs_log(log_level,
            "%s: am_lane %s wireup_msg_lane %s cm_lane %s keepalive_lane %s"
            " reachable_mds 0x%" PRIx64,
            title,
            ucp_wireup_get_lane_index_str(key->am_lane, am_lane_str,
                                          sizeof(am_lane_str)),
            ucp_wireup_get_lane_index_str(key->wireup_msg_lane,
                                          wireup_msg_lane_str,
                                          sizeof(wireup_msg_lane_str)),
            ucp_wireup_get_lane_index_str(key->cm_lane, cm_lane_str,
                                          sizeof(cm_lane_str)),
            ucp_wireup_get_lane_index_str(key->keepalive_lane, keepalive_lane_str,
                                          sizeof(keepalive_lane_str)),
            key->reachable_md_map);

    for (lane = 0; lane < key->num_lanes; ++lane) {
        UCS_STRING_BUFFER_ONSTACK(strb, 128);
        if (lane == key->cm_lane) {
            ucp_ep_config_cm_lane_info_str(worker, key, lane, cm_index, &strb);
        } else {
            ucp_ep_config_lane_info_str(worker, key, addr_indices, lane,
                                        UCP_NULL_RESOURCE, &strb);
        }
        ucs_log(log_level, "%s: %s", title, ucs_string_buffer_cstr(&strb));
    }

    ucs_log(log_level, "%s: err mode %d, flags 0x%x", title, key->err_mode,
            key->flags);
}

int ucp_wireup_is_reachable(ucp_ep_h ep, unsigned ep_init_flags,
                            ucp_rsc_index_t rsc_index,
                            const ucp_address_entry_t *ae,
                            char *info_str, size_t info_str_size)
{
    ucp_context_h context      = ep->worker->context;
    ucp_worker_iface_t *wiface = ucp_worker_iface(ep->worker, rsc_index);
    uct_iface_is_reachable_params_t params = {
        .field_mask         = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                              UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR |
                              UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR_LENGTH |
                              UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR_LENGTH,
        .device_addr        = ae->dev_addr,
        .iface_addr         = ae->iface_addr,
        .device_addr_length = ae->dev_addr_len,
        .iface_addr_length  = ae->iface_addr_len
    };

    if (info_str != NULL) {
        params.field_mask        |=
                                UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING |
                                UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING_LENGTH;
        params.info_string        = info_str;
        params.info_string_length = info_str_size;
    }

    if (context->tl_rscs[rsc_index].tl_name_csum != ae->tl_name_csum) {
        return 0;
    }

    /* assume reachability is checked by CM, if EP selects lanes
     * during CM phase */
    return (ep_init_flags & UCP_EP_INIT_CM_PHASE) ||
           uct_iface_is_reachable_v2(wiface->iface, &params);
}

static void
ucp_wireup_get_reachable_mds(ucp_ep_h ep, unsigned ep_init_flags,
                             const ucp_unpacked_address_t *remote_address,
                             ucp_ep_config_key_t *key)
{
    ucp_context_h context = ep->worker->context;
    const ucp_ep_config_key_t *prev_config_key;
    ucp_rsc_index_t ae_cmpts[UCP_MAX_MDS]; /* component index for each address entry */
    const ucp_address_entry_t *ae;
    ucp_rsc_index_t cmpt_index;
    ucp_rsc_index_t rsc_index;
    ucp_md_index_t dst_md_index;
    ucp_md_map_t ae_dst_md_map, dst_md_map;
    ucp_md_map_t prev_dst_md_map;
    unsigned num_dst_mds;
    char info_str[UCP_WIREUP_UCT_INFO_SIZE];

    ae_dst_md_map = 0;
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        ucp_unpacked_address_for_each(ae, remote_address) {
            *info_str = '\0';
            if (ucp_wireup_is_reachable(ep, ep_init_flags, rsc_index, ae,
                                        info_str, sizeof(info_str))) {
                ae_dst_md_map         |= UCS_BIT(ae->md_index);
                dst_md_index           = context->tl_rscs[rsc_index].md_index;
                ae_cmpts[ae->md_index] = context->tl_mds[dst_md_index].cmpt_index;
            } else if (context->tl_rscs[rsc_index].tl_name_csum ==
                       ae->tl_name_csum) {
                ucs_debug("ep %p " UCT_TL_RESOURCE_DESC_FMT
                          " cannot reach dst_sys_dev=%u dst_md_index=%d: %s",
                          ep,
                          UCT_TL_RESOURCE_DESC_ARG(
                                  &context->tl_rscs[rsc_index].tl_rsc),
                          ae->sys_dev, ae->md_index,
                          (strlen(info_str) > 0 ? info_str : "n/a"));
            }
        }
    }

    if (ep->cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
        prev_config_key = NULL;
        prev_dst_md_map = 0;
    } else {
        prev_config_key = &ucp_ep_config(ep)->key;
        prev_dst_md_map = prev_config_key->reachable_md_map;
    }

    /* merge with previous configuration */
    dst_md_map  = ae_dst_md_map | prev_dst_md_map;
    num_dst_mds = 0;
    ucs_for_each_bit(dst_md_index, dst_md_map) {
        cmpt_index = UCP_NULL_RESOURCE;
        /* remote md is reachable by the provided address */
        if (UCS_BIT(dst_md_index) & ae_dst_md_map) {
            cmpt_index = ae_cmpts[dst_md_index];
        }
        /* remote md is reachable by previous ep configuration */
        if (UCS_BIT(dst_md_index) & prev_dst_md_map) {
            ucs_assert(prev_config_key != NULL);
            cmpt_index = ucp_ep_config_get_dst_md_cmpt(prev_config_key, dst_md_index);
            if (UCS_BIT(dst_md_index) & ae_dst_md_map) {
                /* we expect previous configuration will not conflict with the
                 * new one
                 */
                ucs_assert_always(cmpt_index == ae_cmpts[dst_md_index]);
            }
        }
        ucs_assert_always(cmpt_index != UCP_NULL_RESOURCE);
        key->dst_md_cmpts[num_dst_mds++] = cmpt_index;
    }
    ucs_assert(num_dst_mds == ucs_popcount(dst_md_map));

    key->reachable_md_map = dst_md_map;
}

static void ucp_wireup_discard_uct_eps(ucp_ep_h ep, uct_ep_h *uct_eps,
                                       ucs_queue_head_t *replay_pending_queue)
{
    ucp_lane_index_t index;

    for (index = 0; index < UCP_MAX_LANES; ++index) {
        if (uct_eps[index] == NULL) {
            continue;
        }

        ucp_worker_discard_uct_ep(ep, uct_eps[index], UCP_NULL_RESOURCE,
                                  UCT_FLUSH_FLAG_LOCAL,
                                  ucp_request_purge_enqueue_cb,
                                  replay_pending_queue,
                                  (ucp_send_nbx_callback_t)ucs_empty_function,
                                  NULL);
    }
}

/* Check if AM lane should be flushed after being operational (wireup process
 * completed) */
static int ucp_wireup_is_am_need_flush(ucp_ep_h ep,
                                       const ucp_ep_config_key_t *key,
                                       const ucp_lane_index_t *reuse_lane_map)
{
    ucp_lane_index_t am_lane = ucp_ep_get_am_lane(ep);

           /* In CM mode, messages are not sent before wireup is completed */
    return !ucp_ep_has_cm_lane(ep) &&
           /* AM lane exists */
           (am_lane != UCP_NULL_LANE) && (key->am_lane != UCP_NULL_LANE) &&
           /* Lane is not being reused by new AM lane */
           (reuse_lane_map[am_lane] != key->am_lane) &&
           /* Lane is operational */
           ((ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED) ||
            !ucp_ep_is_lane_p2p(ep, am_lane));
}

static ucp_lane_index_t ucp_wireup_get_reconfig_msg_lane(ucp_ep_h ep)
{
    /* EP reconfiguration can only occur after wireup
     * request was sent and before reply was received
     * (thus we use UCP_WIREUP_MSG_REQUEST) */
    return ucp_wireup_get_msg_lane(ep, UCP_WIREUP_MSG_REQUEST);
}

static int
ucp_wireup_check_is_reconfigurable(ucp_ep_h ep,
                                   const ucp_ep_config_key_t *new_key,
                                   const ucp_unpacked_address_t *remote_address,
                                   const unsigned *addr_indices)
{
    ucp_context_h context = ep->worker->context;
    ucp_lane_index_t reuse_lane_map[UCP_MAX_LANES];
    ucp_lane_index_t old_lane, new_lane;
    const ucp_ep_config_key_t *old_key;

    if ((ep->cfg_index == UCP_WORKER_CFG_INDEX_NULL) ||
        ucp_ep_has_cm_lane(ep)) {
        return 1;
    }

    old_key = &ucp_ep_config(ep)->key;

    /* TODO: 1) Support lanes which are connected to the same remote MD, but
     *          different remote sys_dev (eg. TCP). */
    for (old_lane = 0; old_lane < old_key->num_lanes; ++old_lane) {
        new_lane = ucp_ep_config_find_match_lane(old_key, old_lane, new_key);

        /* Old config has a lane with same remote MD as new config */
        if ((new_lane != UCP_NULL_LANE) &&
            /* The matching lanes have different remote sys_dev values */
            (old_key->lanes[old_lane].dst_sys_dev !=
             new_key->lanes[new_lane].dst_sys_dev)) {
            return 0;
        }
    }

    /* TODO: 2) Support reconfiguration for multiple lanes that require flush.
     * HW tag matching requires flush and thus not supported for reconfig */
    if ((ucp_ep_get_tag_lane(ep) != UCP_NULL_LANE) ||
        /* Weak fence requires flushing RMA lanes
         * TODO: replace with more specific 'fence mode' check after
         * Michal's PR is merged */
        (context->config.worker_fence_mode != UCP_FENCE_MODE_STRONG)) {
        return 0;
    }

    ucp_ep_config_lanes_intersect(old_key, new_key, ep, remote_address,
                                  addr_indices, reuse_lane_map);

    /*
     * The following conditions describe the cases where flush is
     * required for only a single lane, thus we can perform
     * reconfiguration: */

    /* AM flush is not needed */
    return !ucp_wireup_is_am_need_flush(ep, new_key, reuse_lane_map) ||
           /* AM and wireup lanes are the same lane */
           (ucp_ep_get_am_lane(ep) == ucp_wireup_get_reconfig_msg_lane(ep));
}

static int ucp_wireup_should_reconfigure(ucp_ep_h ep,
                                         const ucp_lane_index_t *reuse_lane_map,
                                         ucp_lane_index_t num_lanes)
{
    ucp_lane_index_t lane;

    if (ucp_ep_has_cm_lane(ep) || (ucp_ep_num_lanes(ep) != num_lanes)) {
        return 1;
    }

    /* Check whether all lanes are reused */
    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (reuse_lane_map[lane] == UCP_NULL_LANE) {
            return 1;
        }
    }

    return 0;
}

static ucp_lane_index_t
ucp_wireup_find_reused_wireup_ep_lane(ucp_ep_h ep,
                                      const ucp_lane_index_t *reuse_lane_map)
{
    ucp_lane_index_t lane;

    for (lane = 0; lane < ucp_ep_num_lanes(ep); lane++) {
        if ((reuse_lane_map[lane] != UCP_NULL_LANE) &&
            ucp_wireup_ep_test(ucp_ep_get_lane(ep, lane))) {
            return reuse_lane_map[lane];
        }
    }

    return UCP_NULL_LANE;
}

static ucp_lane_index_t
ucp_wireup_find_non_reused_lane(ucp_ep_h ep, const ucp_ep_config_key_t *key,
                                const ucp_lane_index_t *reuse_lane_map)
{
    ucp_lane_map_t lane_bitmap = 0;
    ucp_lane_index_t lane;

    for (lane = 0; lane < ucp_ep_num_lanes(ep); lane++) {
        if (reuse_lane_map[lane] != UCP_NULL_LANE) {
            lane_bitmap |= UCS_BIT(reuse_lane_map[lane]);
        }
    }

    lane = ucs_ffs64_safe(~lane_bitmap);
    return (lane < key->num_lanes) ? lane : UCP_NULL_LANE;
}

static ucs_status_t
ucp_wireup_replace_ordered_lane(ucp_ep_h ep, ucp_ep_config_key_t *key,
                                uct_ep_h *new_uct_eps,
                                const ucp_lane_index_t *reuse_lane_map)
{
    uct_ep_h uct_ep   = NULL;
    int am_need_flush = ucp_wireup_is_am_need_flush(ep, key, reuse_lane_map);
    ucp_lane_index_t old_lane, new_wireup_lane, old_wireup_lane;
    ucp_lane_index_t new_order_lane;
    ucp_wireup_ep_t *new_wireup_ep, *old_ep_wrapper;
    uct_ep_h old_wireup_ep, new_aux_ep;
    ucp_rsc_index_t aux_rsc_index;
    int is_p2p, is_wireup_ep;
    ucs_status_t status;

    old_wireup_lane = ucp_wireup_get_reconfig_msg_lane(ep);
    old_lane        = am_need_flush ? ucp_ep_get_am_lane(ep) : old_wireup_lane;
    old_wireup_ep   = ucp_ep_get_lane(ep, old_lane);
    old_ep_wrapper  = ucp_wireup_ep(old_wireup_ep);
    is_wireup_ep    = ucp_wireup_ep_test(old_wireup_ep);

    /* If wireup lane is required for new configuration, select it according
     * to the following priority:
     * 1) If CM lane exists, use it.
     * 2) If old AM lane is replaced, use new AM lane or old reused lane.
     * 3) If a non-reused lane exists, select it and wrap with a new wireup_ep
     *    wrapper.
     * 4) Otherwise select a reused wireup_ep lane (which must exist).
     * The actual wireup messages will be sent from old wireup lane (used as
     * aux), which is guaranteed to support AM. */
    if (ucp_ep_has_cm_lane(ep)) {
        new_wireup_ep   = ucp_ep_get_cm_wireup_ep(ep);
        new_wireup_lane = key->cm_lane;
    } else {
        if (am_need_flush) {
            /* Send wireup reply through old AM lane:
             * 1) If AM is reused, old lane is taken from reuse map.
             * 2) Otherwise, old lane is accessed through new AM lane (used
             * as auxiliary).
             * */
            new_wireup_lane = (reuse_lane_map[old_lane] != UCP_NULL_LANE) ?
                                      reuse_lane_map[old_lane] :
                                      key->am_lane;
        } else {
            new_wireup_lane = ucp_wireup_find_non_reused_lane(ep, key,
                                                              reuse_lane_map);
        }

        if (new_wireup_lane != UCP_NULL_LANE) {
            status = ucp_wireup_ep_create(ep, 1, &uct_ep);
            if (status != UCS_OK) {
                return status;
            }
        } else {
            new_wireup_lane =
                    ucp_wireup_find_reused_wireup_ep_lane(ep, reuse_lane_map);
            ucs_assert(new_wireup_lane != UCP_NULL_LANE);
            uct_ep = ucp_ep_get_lane(ep, new_wireup_lane);
        }
        new_wireup_ep = ucp_wireup_ep(uct_ep);
    }

    ucs_assert(new_wireup_ep != NULL);

    /* Get correct aux_rsc_index either from next_ep or aux_ep */
    aux_rsc_index = ucp_wireup_ep_get_rsc_index(ep, old_lane);

    ucs_assert(aux_rsc_index != UCP_NULL_RESOURCE);
    is_p2p = ucp_ep_config_connect_p2p(ep->worker, &ucp_ep_config(ep)->key,
                                       aux_rsc_index);

    /* Auxiliary is not required when AM flush is done by reused lane */
    if (!am_need_flush || (reuse_lane_map[old_lane] == UCP_NULL_LANE)) {
        if (is_wireup_ep) {
            new_aux_ep = ucp_wireup_ep_extract_msg_ep(old_ep_wrapper);
            /* Remove old wireup_ep as it's not needed anymore. */
            uct_ep_destroy(old_wireup_ep);
        } else {
            new_aux_ep = old_wireup_ep;
        }

        /* Move aux EP to new wireup lane */
        ucp_wireup_ep_set_aux(new_wireup_ep, new_aux_ep, aux_rsc_index, is_p2p);
        ucp_ep_set_lane(ep, old_lane, NULL);
    }

    /* In case old AM lane is flushed, the new lane waits until it finishes */
    new_order_lane              = am_need_flush ? key->am_lane :
                                                  new_wireup_lane;
    new_uct_eps[new_order_lane] = &new_wireup_ep->super.super;
    key->wireup_msg_lane        = new_wireup_lane;
    return UCS_OK;
}

static ucs_status_t
ucp_wireup_check_config_intersect(ucp_ep_h ep, ucp_ep_config_key_t *new_key,
                                  const ucp_unpacked_address_t *remote_address,
                                  const unsigned *addr_indices,
                                  ucp_lane_map_t *connect_lane_bitmap,
                                  ucs_queue_head_t *replay_pending_queue,
                                  int *am_need_flush_p)
{
    uct_ep_h new_uct_eps[UCP_MAX_LANES]            = {NULL};
    ucp_lane_index_t reuse_lane_map[UCP_MAX_LANES] = {UCP_NULL_LANE};
    ucp_ep_config_key_t *old_key;
    ucp_lane_index_t lane, reuse_lane, wireup_lane;
    uct_ep_h uct_ep;
    ucs_status_t status;
    int should_reuse;

    *connect_lane_bitmap = UCS_MASK(new_key->num_lanes);
    *am_need_flush_p     = 0;

    if ((ep->cfg_index == UCP_WORKER_CFG_INDEX_NULL) ||
        !ucp_wireup_check_is_reconfigurable(ep, new_key, remote_address,
                                            addr_indices)) {
        /* nothing to intersect with */
        return ucp_ep_realloc_lanes(ep, new_key->num_lanes);
    }

    ucs_assert(!(ep->flags & UCP_EP_FLAG_INTERNAL));

    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        ucs_assert(ucp_ep_get_lane(ep, lane) != NULL);
    }

    old_key = &ucp_ep_config(ep)->key;
    ucp_ep_config_lanes_intersect(old_key, new_key, ep, remote_address,
                                  addr_indices, reuse_lane_map);

    if (!ucp_wireup_should_reconfigure(ep, reuse_lane_map,
                                       new_key->num_lanes)) {
        return UCS_OK;
    }

    if (ucp_ep_has_cm_lane(ep)) {
        /* CM lane has to be reused by the new EP configuration */
        ucs_assert(reuse_lane_map[ucp_ep_get_cm_lane(ep)] != UCP_NULL_LANE);
        /* wireup lane hasn't been selected by the new configuration: only this
         * function should select it */
        ucs_assertv(new_key->wireup_msg_lane == UCP_NULL_LANE,
                    "new_key->wireup_msg_lane=%u", new_key->wireup_msg_lane);
    }

    if (ucp_wireup_is_am_need_flush(ep, new_key, reuse_lane_map)) {
        wireup_lane  = ucp_ep_get_am_lane(ep);
        should_reuse = (reuse_lane_map[wireup_lane] == new_key->am_lane);
    } else {
        wireup_lane  = ucp_wireup_get_reconfig_msg_lane(ep);
        should_reuse = (reuse_lane_map[wireup_lane] != UCP_NULL_LANE);
    }

    /* wireup lane has to be selected for the old configuration */
    ucs_assert(wireup_lane != UCP_NULL_LANE);

    /* set the correct WIREUP MSG lane */
    if (should_reuse) {
        /* previous wireup lane is part of the new configuration, so reuse it */
        new_key->wireup_msg_lane = reuse_lane_map[wireup_lane];
    } else {
        /* Wireup/AM lane needs to be flushed to maintain message ordering */
        status = ucp_wireup_replace_ordered_lane(ep, new_key, new_uct_eps,
                                                 reuse_lane_map);
        if (status != UCS_OK) {
            return status;
        }
    }

    /* Need to discard only old lanes that won't be used anymore in the new
     * configuration. Also, UCT EPs with the lane index >= old_key->num_lanes
     * could be set in case of CM, we have to not reset them */
    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        reuse_lane = reuse_lane_map[lane];
        uct_ep     = ucp_ep_get_lane(ep, lane);
        if (reuse_lane == UCP_NULL_LANE) {
            if (uct_ep != NULL) {
                ucs_assert(lane != ucp_ep_get_cm_lane(ep));
                ucp_worker_discard_uct_ep(
                        ep, uct_ep, UCP_NULL_RESOURCE, UCT_FLUSH_FLAG_LOCAL,
                        (uct_pending_purge_callback_t)
                                ucs_empty_function_do_assert_void,
                        NULL, (ucp_send_nbx_callback_t)ucs_empty_function,
                        NULL);
                ucp_ep_set_lane(ep, lane, NULL);
            }
        } else if (uct_ep != NULL) {
            if (!ucp_wireup_ep_test(uct_ep) ||
                (ucp_wireup_ep(uct_ep)->super.uct_ep != NULL)) {
                /* no need to connect lane */
                *connect_lane_bitmap &= ~UCS_BIT(reuse_lane);
            }
            new_uct_eps[reuse_lane] = uct_ep;
            ucp_ep_set_lane(ep, lane, NULL);
        }

        ucs_assert(ucp_ep_get_lane(ep, lane) == NULL);
    }

    status = ucp_ep_realloc_lanes(ep, new_key->num_lanes);
    if (status != UCS_OK) {
        ucp_wireup_discard_uct_eps(ep, new_uct_eps, replay_pending_queue);
        return status;
    }

    for (lane = 0; lane < new_key->num_lanes; ++lane) {
        ucp_ep_set_lane(ep, lane, new_uct_eps[lane]);
    }

    *am_need_flush_p = ucp_wireup_is_am_need_flush(ep, new_key, reuse_lane_map);
    return UCS_OK;
}

static ucs_status_t
ucp_wireup_try_select_lanes(ucp_ep_h ep, unsigned ep_init_flags,
                            const ucp_tl_bitmap_t *tl_bitmap,
                            const ucp_unpacked_address_t *remote_address,
                            unsigned *addr_indices, ucp_ep_config_key_t *key,
                            ucp_rsc_index_t *dst_md_storage)
{
    unsigned select_ep_init_flags;
    ucs_status_t status;

    ucp_ep_config_key_reset(key);
    ucp_ep_config_key_set_err_mode(key, ep_init_flags);
    ucp_ep_config_key_init_flags(key, ep_init_flags);
    key->dst_version  = remote_address->dst_version;
    key->dst_md_cmpts = dst_md_storage;

    select_ep_init_flags = ep_init_flags;
    if ((key->err_mode == UCP_ERR_HANDLING_MODE_PEER) &&
        (remote_address->uuid == ep->worker->uuid)) {
        /* Same-worker PEER EPs do not require peer-failure transports. */
        select_ep_init_flags &= ~UCP_EP_INIT_ERR_MODE_PEER_FAILURE;
    }

    status = ucp_wireup_select_lanes(ep, select_ep_init_flags, *tl_bitmap,
                                     remote_address, addr_indices, key, 1);
    if (status != UCS_OK) {
        return status;
    }

    /* Get all reachable MDs from full remote address list and join with
     * current ep configuration
     */
    ucp_wireup_get_reachable_mds(ep, ep_init_flags, remote_address, key);
    return UCS_OK;
}

static void
ucp_wireup_gather_pending_requests(ucp_ep_h ep,
                                   ucs_queue_head_t *replay_pending_queue)
{
    ucp_request_t *req;
    ucp_lane_index_t lane;

    /* Handle wireup EPs */
    ucp_wireup_eps_pending_extract(ep, replay_pending_queue);

    /* rkey ptr requests */
    ucs_queue_for_each(req, &ep->worker->rkey_ptr_reqs,
                       send.rndv.rkey_ptr.queue_elem) {
        if (req->send.ep == ep) {
            ucs_queue_push(replay_pending_queue,
                           (ucs_queue_elem_t*)&req->send.uct.priv);
        }
    }

    /* Requests throttled while waiting for a rndv mtype fragment */
    ucp_proto_rndv_mtype_fc_ep_extract(ep, replay_pending_queue);

    if (ep->cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
        return;
    }

    /* Fully connected lanes */
    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (ucp_wireup_ep_test(ucp_ep_get_lane(ep, lane))) {
            continue;
        }

        uct_ep_pending_purge(ucp_ep_get_lane(ep, lane),
                             ucp_request_purge_enqueue_cb,
                             replay_pending_queue);
    }
}

ucs_status_t ucp_wireup_init_lanes(ucp_ep_h ep, unsigned ep_init_flags,
                                   const ucp_tl_bitmap_t *local_tl_bitmap,
                                   const ucp_unpacked_address_t *remote_address,
                                   unsigned *addr_indices, int *am_need_flush_p)
{
    ucp_worker_h worker    = ep->worker;
    ucp_rsc_index_t cm_idx = UCP_NULL_RESOURCE;
    ucp_tl_bitmap_t tl_bitmap, current_tl_bitmap;
    ucp_rsc_index_t rsc_idx;
    ucp_lane_map_t connect_lane_bitmap;
    ucp_ep_config_key_t key;
    ucp_worker_cfg_index_t new_cfg_index;
    ucp_lane_index_t lane;
    ucs_status_t status;
    char str[32];
    ucs_queue_head_t replay_pending_queue;
    ucp_rsc_index_t dst_mds_mem[UCP_MAX_MDS];
    int is_reconfigurable;

    tl_bitmap = UCS_STATIC_BITMAP_AND(*local_tl_bitmap,
                                      worker->context->tl_bitmap);
    ucs_assert(!UCS_STATIC_BITMAP_IS_ZERO(tl_bitmap));

    ucs_trace("ep %p: initialize lanes", ep);
    ucs_log_indent(1);

    if (!ucp_ep_has_cm_lane(ep)) {
        ucp_ep_update_flags(ep, 0,
                            UCP_EP_FLAG_LOCAL_CONNECTED |
                            UCP_EP_FLAG_REMOTE_CONNECTED);
    }

    ucs_queue_head_init(&replay_pending_queue);
    status = ucp_wireup_try_select_lanes(ep, ep_init_flags, &tl_bitmap,
                                         remote_address, addr_indices, &key,
                                         dst_mds_mem);
    if (status != UCS_OK) {
        goto out;
    }

    /* This function must be used before uct_eps are discarded. Store return
     * value for later use. */
    is_reconfigurable = ucp_wireup_check_is_reconfigurable(ep, &key,
                                                           remote_address,
                                                           addr_indices);

    if (!is_reconfigurable &&
        !ucp_ep_config_is_equal(&ucp_ep_config(ep)->key, &key)) {
        /* Allow to choose only the lanes that were already chosen for case
         * without CM to prevent reconfiguration error.
         */
        UCS_STATIC_BITMAP_RESET_ALL(&current_tl_bitmap);
        for (lane = 0; lane < ucp_ep_config(ep)->key.num_lanes; ++lane) {
            rsc_idx = ucp_ep_config(ep)->key.lanes[lane].rsc_index;
            UCS_STATIC_BITMAP_SET(&current_tl_bitmap, rsc_idx);
            ucs_assertv(UCS_STATIC_BITMAP_GET(tl_bitmap, rsc_idx),
                        "resource that was chosen previously is unavailable: "
                        "tl_rscs[%d]=" UCT_TL_RESOURCE_DESC_FMT,
                        rsc_idx,
                        UCT_TL_RESOURCE_DESC_ARG(
                                &worker->context->tl_rscs[rsc_idx].tl_rsc));
        }
        UCS_STATIC_BITMAP_AND_INPLACE(&tl_bitmap, current_tl_bitmap);

        status = ucp_wireup_try_select_lanes(ep, ep_init_flags, &tl_bitmap,
                                             remote_address, addr_indices, &key,
                                             dst_mds_mem);
        if (status != UCS_OK) {
            goto out;
        }
    }

    if ((ep->cfg_index != UCP_WORKER_CFG_INDEX_NULL) &&
        !ucp_ep_config_is_equal(&ucp_ep_config(ep)->key, &key)) {
        ucp_wireup_gather_pending_requests(ep, &replay_pending_queue);
    }

    status = ucp_wireup_check_config_intersect(ep, &key, remote_address,
                                               addr_indices,
                                               &connect_lane_bitmap,
                                               &replay_pending_queue,
                                               am_need_flush_p);
    if (status != UCS_OK) {
        goto out;
    }

    /* Load new configuration */
    status = ucp_worker_get_ep_config(worker, &key, ep_init_flags,
                                      &new_cfg_index);
    if (status != UCS_OK) {
        goto out;
    }

    if (ep->cfg_index == new_cfg_index) {
#if UCS_ENABLE_ASSERT
        for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
            ucs_assert(ucp_ep_get_lane(ep, lane) != NULL);
        }
#endif
        status = UCS_OK; /* No change */
        goto out;
    }

    cm_idx = ep->ext->cm_idx;

    if (!is_reconfigurable) {
        /*
         * TODO handle a case where we have to change lanes and reconfigure the ep:
         *
         * - if we already have uct ep connected to an address - move it to the new lane index
         * - if we don't yet have connection to an address - create it
         * - if an existing lane is not connected anymore - delete it (possibly)
         * - if the configuration has changed - replay all pending operations on all lanes -
         *   need that every pending callback would return, in case of failure, the number
         *   of lane it wants to be queued on.
         */
        ucs_debug("cannot reconfigure ep %p from [%d] to [%d]", ep, ep->cfg_index,
                  new_cfg_index);
        ucp_wireup_print_config(worker, &ucp_ep_config(ep)->key, "old",
                                NULL, cm_idx, UCS_LOG_LEVEL_ERROR);
        ucp_wireup_print_config(worker, &key, "new", NULL,
                                cm_idx, UCS_LOG_LEVEL_ERROR);
        ucs_fatal("endpoint reconfiguration not supported yet");
    }

    ucp_ep_set_cfg_index(ep, new_cfg_index, 1);

    snprintf(str, sizeof(str), "ep %p", ep);
    ucp_wireup_print_config(worker, &ucp_ep_config(ep)->key, str,
                            addr_indices, cm_idx, UCS_LOG_LEVEL_DEBUG);

    /* establish connections on all underlying endpoints */
    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (ucp_ep_get_cm_lane(ep) == lane) {
            continue;
        }

        if (connect_lane_bitmap & UCS_BIT(lane)) {
            status = ucp_wireup_connect_lane(ep, ep_init_flags, lane,
                                             key.lanes[lane].path_index,
                                             remote_address, addr_indices[lane]);
            if (status != UCS_OK) {
                goto out;
            }
        }

        ucs_assert(ucp_ep_get_lane(ep, lane) != NULL);
    }

    /* If we don't have a p2p transport, we're connected */
    if (!ucp_ep_config(ep)->p2p_lanes) {
        ucp_ep_update_flags(ep, UCP_EP_FLAG_LOCAL_CONNECTED, 0);
    }

    ucp_worker_keepalive_add_ep(ep);
    status = UCS_OK;

out:
    ucp_wireup_replay_pending_requests(ep, &replay_pending_queue);
    ucs_log_indent(-1);
    return status;
}

ucs_status_t ucp_wireup_send_request(ucp_ep_h ep)
{
    ucp_rsc_index_t rsc_index;
    ucs_status_t status;
    ucp_tl_bitmap_t tl_bitmap;

    tl_bitmap = ucp_wireup_get_ep_tl_bitmap(ep, UCS_MASK(ucp_ep_num_lanes(ep)));

    /* TODO make sure such lane would exist */
    rsc_index = ucp_wireup_ep_get_aux_rsc_index(
            ucp_ep_get_lane(ep, ucp_ep_get_wireup_msg_lane(ep)));
    if (rsc_index != UCP_NULL_RESOURCE) {
        UCS_STATIC_BITMAP_SET(&tl_bitmap, rsc_index);
    }

    ucs_debug("ep %p: send wireup request (flags=0x%x)", ep, ep->flags);
    status = ucp_wireup_msg_send(ep, UCP_WIREUP_MSG_REQUEST, &tl_bitmap, NULL);

    ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_REQ_QUEUED, 0);

    return status;
}

ucs_status_t ucp_wireup_send_pre_request(ucp_ep_h ep)
{
    ucs_status_t status;

    ucs_assert(ucp_ep_has_cm_lane(ep));
    ucs_assert(!(ep->flags & UCP_EP_FLAG_CONNECT_PRE_REQ_QUEUED));

    ucs_debug("ep %p: send wireup pre-request (flags=0x%x)", ep, ep->flags);
    status = ucp_wireup_msg_send(ep, UCP_WIREUP_MSG_PRE_REQUEST,
                                 &ucp_tl_bitmap_max, NULL);

    ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_PRE_REQ_QUEUED, 0);

    return status;
}

ucs_status_t ucp_wireup_connect_remote(ucp_ep_h ep, ucp_lane_index_t lane)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);
    ucs_queue_head_t tmp_q;
    ucs_status_t status;
    ucp_request_t *req;
    uct_ep_h wireup_ep;

    ucs_trace("ep %p: connect lane %d to remote peer", ep, lane);

    UCS_ASYNC_BLOCK(&ep->worker->async);

    /* Checking again, with lock held, if already connected, connection is in
     * progress, or the endpoint is in failed state.
     */
    if ((ep->flags & (UCP_EP_FLAG_REMOTE_ID | UCP_EP_FLAG_FAILED)) ||
        ucp_wireup_ep_test(uct_ep)) {
        status = UCS_OK;
        goto out_unlock;
    }

    ucs_assert(!(ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED));

    ucs_trace("ep %p: connect lane %d to remote peer with wireup ep", ep, lane);

    status = ucp_wireup_ep_create(ep, 1, &wireup_ep);
    if (status != UCS_OK) {
        goto err;
    }

    ucp_ep_set_lane(ep, lane, wireup_ep);

    /* Extract all pending requests from the transport endpoint, otherwise they
     * will prevent the wireup message from being sent (because those requests
     * could not be progressed any more after switching to wireup proxy).
     */
    ucs_queue_head_init(&tmp_q);
    uct_ep_pending_purge(uct_ep, ucp_request_purge_enqueue_cb, &tmp_q);

    /* the wireup ep should use the existing [am_lane] as next_ep */
    ucp_wireup_ep_set_next_ep(ucp_ep_get_lane(ep, lane), uct_ep,
                              ucp_ep_get_rsc_index(ep, lane));

    if (!(ep->flags & UCP_EP_FLAG_CONNECT_REQ_QUEUED)) {
        status = ucp_wireup_send_request(ep);
        if (status != UCS_OK) {
            goto err_destroy_wireup_ep;
        }
    }

    ucs_queue_for_each_extract(req, &tmp_q, send.uct.priv, 1) {
        ucs_trace_req("ep %p: requeue request %p after wireup request",
                      req->send.ep, req);
        status = uct_ep_pending_add(ucp_ep_get_lane(ep, lane), &req->send.uct,
                                    (req->send.uct.func == ucp_wireup_msg_progress) ||
                                    (req->send.uct.func == ucp_wireup_ep_progress_pending) ?
                                    UCT_CB_FLAG_ASYNC : 0);
        if (status != UCS_OK) {
            ucs_fatal("wireup proxy function must always return UCS_OK");
        }
    }

    goto out_unlock;

err_destroy_wireup_ep:
    uct_ep_destroy(ucp_ep_get_lane(ep, lane));
err:
    ucp_ep_set_lane(ep, lane, uct_ep); /* restore am lane */
out_unlock:
    UCS_ASYNC_UNBLOCK(&ep->worker->async);
    return status;
}

static uct_ep_h ucp_wireup_get_tl_ep(uct_ep_h uct_ep)
{
    ucp_wireup_ep_t *wireup_ep = ucp_wireup_ep(uct_ep);
    return (wireup_ep == NULL) ? uct_ep : wireup_ep->super.uct_ep;
}

static void
ucp_wireup_fill_is_connected_params(const ucp_address_entry_t *addr_entry,
                                    uct_ep_is_connected_params_t *params)
{
    params->field_mask = 0;
    if (addr_entry->dev_addr != NULL) {
        params->device_addr = addr_entry->dev_addr;
        params->field_mask |= UCT_EP_IS_CONNECTED_FIELD_DEVICE_ADDR;
    }

    if (addr_entry->iface_addr != NULL) {
        params->iface_addr  = addr_entry->iface_addr;
        params->field_mask |= UCT_EP_IS_CONNECTED_FIELD_IFACE_ADDR;
    }
}

/* Return index of remote p2p lane or UCP_NULL_LANE if no connection was
 * found */
static ucp_lane_index_t
ucp_wireup_get_remote_p2p_lane(ucp_ep_h ep, ucp_lane_index_t lane,
                               const ucp_address_entry_t *addr_entry)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);
    uct_ep_is_connected_params_t params;
    const ucp_address_entry_ep_addr_t *ep_entry;

    ucp_wireup_fill_is_connected_params(addr_entry, &params);

    ucs_carray_for_each(ep_entry, addr_entry->ep_addrs,
                        addr_entry->num_ep_addrs) {
        params.field_mask |= UCT_EP_IS_CONNECTED_FIELD_EP_ADDR;
        params.ep_addr     = ep_entry->addr;

        /* Check connection to remote EP address */
        if (uct_ep_is_connected(ucp_wireup_get_tl_ep(uct_ep), &params)) {
            return ep_entry->lane;
        }
    }

    return UCP_NULL_LANE;
}

int ucp_wireup_is_lane_connected(ucp_ep_h ep, ucp_lane_index_t lane,
                                 const ucp_address_entry_t *addr_entry)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);
    uct_ep_is_connected_params_t params;

    ucp_wireup_fill_is_connected_params(addr_entry, &params);

    if (!ucp_ep_is_lane_p2p(ep, lane)) {
        /* Check if lane is connected to remote iface */
        ucs_assertv(addr_entry->num_ep_addrs == 0, "num_ep_addrs=%u",
                    addr_entry->num_ep_addrs);
        return uct_ep_is_connected(ucp_wireup_get_tl_ep(uct_ep), &params);
    }

    return ucp_wireup_get_remote_p2p_lane(ep, lane, addr_entry) !=
           UCP_NULL_LANE;
}

static void ucp_wireup_msg_dump(ucp_worker_h worker, uct_am_trace_type_t type,
                                uint8_t id, const void *data, size_t length,
                                char *buffer, size_t max)
{
    ucp_context_h context       = worker->context;
    const ucp_wireup_msg_t *msg = data;
    const void *addr_ptr        = msg + 1;
    ucp_unpacked_address_t unpacked_address;
    const ucp_address_entry_t *ae;
    ucp_tl_resource_desc_t *rsc;
    unsigned ep_addr_index;
    ucs_status_t status;
    char *p, *end;
    ucp_rsc_index_t tl;

    if (ucp_wireup_msg_is_lanes_addr(msg->type)) {
        snprintf(buffer, max,
                 "WIREUP %s src_ep_id 0x%" PRIx64 " dst_ep_id 0x%" PRIx64,
                 ucp_wireup_msg_str(msg->type), msg->src_ep_id, msg->dst_ep_id);
        return;
    }

    status = ucp_address_unpack(worker, addr_ptr,
                                UCP_ADDRESS_PACK_FLAGS_ALL |
                                UCP_ADDRESS_PACK_FLAG_NO_TRACE,
                                &unpacked_address);
    if (status != UCS_OK) {
        strncpy(unpacked_address.name, "<malformed address>",
                UCP_WORKER_ADDRESS_NAME_MAX);
        unpacked_address.uuid          = 0;
        unpacked_address.address_count = 0;
        unpacked_address.address_list  = NULL;
    }

    p   = buffer;
    end = buffer + max;

    snprintf(p, end - p,
             "WIREUP %s [%s uuid 0x%"PRIx64" src_ep_id 0x%"PRIx64
             " dst_ep_id 0x%"PRIx64" conn_sn %d]",
             ucp_wireup_msg_str(msg->type), unpacked_address.name,
             unpacked_address.uuid, msg->src_ep_id, msg->dst_ep_id,
             msg->conn_sn);
    p += strlen(p);

    if (unpacked_address.address_list == NULL) {
        return; /* No addresses were unpacked */
    }

    ucp_unpacked_address_for_each(ae, &unpacked_address) {
        UCP_TL_BITMAP_FOR_EACH_BIT(tl, &context->tl_bitmap) {
            rsc = &context->tl_rscs[tl];
            if (ae->tl_name_csum == rsc->tl_name_csum) {
                snprintf(p, end - p, " "UCT_TL_RESOURCE_DESC_FMT,
                         UCT_TL_RESOURCE_DESC_ARG(&rsc->tl_rsc));
                p += strlen(p);
                break;
            }
        }
        snprintf(p, end - p, "/md[%d]", ae->md_index);
        p += strlen(p);

        for (ep_addr_index = 0; ep_addr_index < ae->num_ep_addrs;
             ++ep_addr_index) {
            snprintf(p, end - p, "/lane[%d]", ae->ep_addrs[ep_addr_index].lane);
            p += strlen(p);
        }
    }

    ucs_free(unpacked_address.address_list);
}

static unsigned
ucp_cm_ep_init_flags(const ucp_ep_params_t *params)
{
    if (params->field_mask & UCP_EP_PARAM_FIELD_SOCK_ADDR) {
        return UCP_EP_INIT_CM_WIREUP_CLIENT | UCP_EP_INIT_CM_PHASE;
    }
    if (params->field_mask & UCP_EP_PARAM_FIELD_CONN_REQUEST) {
        return UCP_EP_INIT_CM_WIREUP_SERVER | UCP_EP_INIT_CM_PHASE;
    }

    return 0;
}

unsigned ucp_ep_init_flags(const ucp_worker_h worker,
                           const ucp_ep_params_t *params)
{
    unsigned flags = ucp_cm_ep_init_flags(params);

    if (ucp_ep_init_flags_has_cm(flags) &&
        worker->context->config.ext.cm_use_all_devices) {
        /* request AM lane for wireup MSG protocol which enables all devices */
        flags |= UCP_EP_INIT_CREATE_AM_LANE;
    }

    return flags |
           ucp_ep_err_mode_init_flags(ucp_ep_params_err_handling_mode(params));
}

double ucp_wireup_iface_lat_distance_v1(const ucp_worker_iface_t *wiface)
{
    return wiface->worker->context->config.ext.proto_enable ?
        (wiface->attr.latency.c + wiface->distance.latency) :
        wiface->attr.latency.c;
}

double ucp_wireup_iface_lat_distance_v2(const ucp_worker_iface_t *wiface,
                                        int is_prioritized_ep)
{
    ucp_context_h context = wiface->worker->context;
    ucs_linear_func_t lat = wiface->attr.latency;

    if (context->config.ext.proto_enable) {
        lat.c += wiface->distance.latency;
    }
    return ucp_tl_iface_latency_with_priority(context, &lat, is_prioritized_ep);
}

double ucp_wireup_iface_bw_distance(const ucp_worker_iface_t *wiface)
{
    const ucs_sys_dev_distance_t *distance = &wiface->distance;
    const ucp_context_h context            = wiface->worker->context;
    uct_ppn_bandwidth_t bandwidth          = wiface->attr.bandwidth;

    if (context->config.ext.proto_enable) {
        ucp_worker_iface_add_bandwidth(&bandwidth, distance->bandwidth);
    }

    return ucp_tl_iface_bandwidth(context, &bandwidth);
}

UCP_DEFINE_AM(UINT64_MAX, UCP_AM_ID_WIREUP, ucp_wireup_msg_handler,
              ucp_wireup_msg_dump, UCT_CB_FLAG_ASYNC);
