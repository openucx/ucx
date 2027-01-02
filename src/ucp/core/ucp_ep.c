/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) Los Alamos National Security, LLC. 2019 ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "ucp_ep.h"
#include "ucp_worker.h"
#include "ucp_am.h"
#include "ucp_rkey.h"
#include "ucp_ep.inl"
#include "ucp_request.inl"

#include <ucp/dt/dt.h>
#include <ucp/wireup/wireup_ep.h>
#include <ucp/wireup/wireup.h>
#include <ucp/wireup/wireup_cm.h>
#include <ucp/tag/eager.h>
#include <ucp/tag/offload.h>
#include <ucp/proto/proto_common.h>
#include <ucp/proto/proto_repost.h>
#include <ucp/proto/proto_common.inl>
#include <ucp/proto/proto_debug.h>
#include <ucp/rndv/rndv.h>
#include <ucp/rndv/proto_rndv.h>
#include <ucp/stream/stream.h>
#include <ucp/core/ucp_listener.h>
#include <ucp/rma/rma.inl>
#include <ucp/rma/rma.h>

#include <ucs/datastruct/queue.h>
#include <ucs/memory/memtype_cache.h>
#include <ucs/type/init_once.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/debug/log.h>
#include <ucs/debug/debug_int.h>
#include <ucs/sys/string.h>
#include <ucs/sys/sock.h>
#include <ucs/vfs/base/vfs_obj.h>
#include <string.h>

__KHASH_IMPL(ucp_ep_peer_mem_hash, kh_inline, uint64_t,
             ucp_ep_peer_mem_data_t, 1,
             kh_int64_hash_func, kh_int64_hash_equal);

typedef struct {
    double reg_growth;
    double reg_overhead;
    double overhead;
    double latency;
    size_t bw;
} ucp_ep_thresh_params_t;


/**
 * Argument for the setting failed lanes of UCP endpoint
 */
typedef struct {
    ucp_ep_h       ucp_ep; /**< UCP endpoint which has failed lanes. */
    ucp_lane_map_t lanes;  /**< Bitmask of failed lanes. */
    ucs_status_t   status; /**< Failure status for failed lanes. */
} ucp_ep_set_lanes_failed_arg_t;


/**
 * Argument for discarding UCP endpoint's lanes
 */
typedef struct ucp_ep_discard_lanes_arg {
    uct_ep_t               failed_ep;
    /* How many discarding operations on UCT lanes are in-progress if purging of
       the UCP endpoint is required */
    unsigned               discard_counter;
    /* How many destroy operations on UCT will be called */
    unsigned               destroy_counter;
    /* UCP endpoint which should be discarded */
    ucp_ep_h               ucp_ep;
    /* Config to deactivate when discard completes */
    ucp_worker_cfg_index_t deactivate_cfg_index;
    /* Completion status of operations after discarding is * done */
    ucs_status_t           status;
} ucp_ep_discard_lanes_arg_t;


extern const ucp_request_send_proto_t ucp_stream_am_proto;
extern const ucp_request_send_proto_t ucp_am_proto;
extern const ucp_request_send_proto_t ucp_am_reply_proto;

#ifdef ENABLE_STATS
static ucs_stats_class_t ucp_ep_stats_class = {
    .name           = "ucp_ep",
    .num_counters   = UCP_EP_STAT_LAST,
    .class_id       = UCS_STATS_CLASS_ID_INVALID,
    .counter_names  = {
        [UCP_EP_STAT_TAG_TX_EAGER]      = "tx_eager",
        [UCP_EP_STAT_TAG_TX_EAGER_SYNC] = "tx_eager_sync",
        [UCP_EP_STAT_TAG_TX_RNDV]       = "tx_rndv"
    }
};
#endif

static ucs_status_t ucp_ep_failed_op(uct_ep_h ep);
static ssize_t ucp_ep_failed_bc_op(uct_ep_h ep);
static void ucp_ep_failed_destroy(uct_ep_h ep);
static void ucp_ep_recovery_arg_free(ucp_ep_h ep);
static void ucp_ep_tf_cleanup(ucp_ep_h ep);
static void ucp_ep_tf_arg_init(ucp_ep_recovery_arg_t *arg);
static ucp_ep_lane_tf_t *ucp_ep_tf_get(ucp_ep_h ep, ucp_lane_index_t lane);
static void ucp_ep_tf_set_request_id(ucp_ep_h ep, ucp_lane_map_t lanes,
                                     uint32_t request_id);
static int ucp_ep_tf_purge_remove_filter(const ucs_callbackq_elem_t *elem,
                                         void *arg);
static void ucp_ep_recovery_reset_probe(ucp_ep_recovery_probe_t *probe);
static uct_iface_h ucp_failed_tl_iface;
static ucs_init_once_t ucp_failed_tl_iface_once = UCS_INIT_ONCE_INITIALIZER;

static const uct_iface_ops_t ucp_failed_tl_iface_ops = {
    .ep_put_short        = (uct_ep_put_short_func_t)ucp_ep_failed_op,
    .ep_put_bcopy        = (uct_ep_put_bcopy_func_t)ucp_ep_failed_bc_op,
    .ep_put_zcopy        = (uct_ep_put_zcopy_func_t)ucp_ep_failed_op,
    .ep_get_short        = (uct_ep_get_short_func_t)ucp_ep_failed_op,
    .ep_get_bcopy        = (uct_ep_get_bcopy_func_t)ucp_ep_failed_op,
    .ep_get_zcopy        = (uct_ep_get_zcopy_func_t)ucp_ep_failed_op,
    .ep_am_short         = (uct_ep_am_short_func_t)ucp_ep_failed_op,
    .ep_am_short_iov     = (uct_ep_am_short_iov_func_t)ucp_ep_failed_op,
    .ep_am_bcopy         = (uct_ep_am_bcopy_func_t)ucp_ep_failed_bc_op,
    .ep_am_zcopy         = (uct_ep_am_zcopy_func_t)ucp_ep_failed_op,
    .ep_atomic_cswap64   = (uct_ep_atomic_cswap64_func_t)ucp_ep_failed_op,
    .ep_atomic_cswap32   = (uct_ep_atomic_cswap32_func_t)ucp_ep_failed_op,
    .ep_atomic64_post    = (uct_ep_atomic64_post_func_t)ucp_ep_failed_op,
    .ep_atomic32_post    = (uct_ep_atomic32_post_func_t)ucp_ep_failed_op,
    .ep_atomic64_fetch   = (uct_ep_atomic64_fetch_func_t)ucp_ep_failed_op,
    .ep_atomic32_fetch   = (uct_ep_atomic32_fetch_func_t)ucp_ep_failed_op,
    .ep_tag_eager_short  = (uct_ep_tag_eager_short_func_t)ucp_ep_failed_op,
    .ep_tag_eager_bcopy  = (uct_ep_tag_eager_bcopy_func_t)ucp_ep_failed_op,
    .ep_tag_eager_zcopy  = (uct_ep_tag_eager_zcopy_func_t)ucp_ep_failed_op,
    .ep_tag_rndv_zcopy   = (uct_ep_tag_rndv_zcopy_func_t)ucp_ep_failed_op,
    .ep_tag_rndv_cancel  = (uct_ep_tag_rndv_cancel_func_t)ucp_ep_failed_op,
    .ep_tag_rndv_request = (uct_ep_tag_rndv_request_func_t)ucp_ep_failed_op,
    .ep_pending_add      = (uct_ep_pending_add_func_t)ucs_empty_function_return_busy,
    .ep_pending_purge    = (uct_ep_pending_purge_func_t)ucs_empty_function_return_success,
    .ep_flush            = (uct_ep_flush_func_t)ucp_ep_failed_op,
    .ep_fence            = (uct_ep_fence_func_t)ucp_ep_failed_op,
    .ep_check            = (uct_ep_check_func_t)ucs_empty_function_return_success,
    .ep_connect_to_ep    = (uct_ep_connect_to_ep_func_t)ucp_ep_failed_op,
    .ep_destroy          = ucp_ep_failed_destroy,
    .ep_get_address      = (uct_ep_get_address_func_t)ucp_ep_failed_op
};

static ucp_ep_discard_lanes_arg_t ucp_failed_tl_ep_discard_arg = {
    .deactivate_cfg_index = UCP_WORKER_CFG_INDEX_NULL,
    .status               = UCS_ERR_CANCELED
};

static void ucp_failed_tl_iface_init(void)
{
    uct_iface_close_func_t stub_close;
    ucs_status_t status;

    UCS_INIT_ONCE(&ucp_failed_tl_iface_once) {
        status = ucp_stub_iface_open(UCS_ERR_CANCELED, &ucp_failed_tl_iface);
        if (status != UCS_OK) {
            ucs_fatal("failed to create failed tl iface stub");
        }

        stub_close                                   = ucp_failed_tl_iface->ops.iface_close;
        ucp_failed_tl_iface->ops                     = ucp_failed_tl_iface_ops;
        ucp_failed_tl_iface->ops.iface_close         = stub_close;
        ucp_failed_tl_ep_discard_arg.failed_ep.iface = ucp_failed_tl_iface;
    }
}

UCS_STATIC_CLEANUP {
    UCS_CLEANUP_ONCE(&ucp_failed_tl_iface_once) {
        uct_iface_close(ucp_failed_tl_iface);
    }
}

uct_iface_h ucp_failed_tl_iface_get(void)
{
    ucp_failed_tl_iface_init();
    return ucp_failed_tl_iface;
}

int ucp_is_uct_ep_failed(uct_ep_h uct_ep)
{
    return uct_ep->iface->ops.ep_flush == (uct_ep_flush_func_t)ucp_ep_failed_op;
}

static int ucp_ep_recovery_is_lane_connected(ucp_ep_h ep, ucp_lane_index_t lane)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);

    return (uct_ep != NULL) && !ucp_is_uct_ep_failed(uct_ep) &&
           !ucp_wireup_ep_test(uct_ep);
}

void ucp_ep_config_key_reset(ucp_ep_config_key_t *key)
{
    ucp_lane_index_t i;

    memset(key, 0, sizeof(*key));
    key->num_lanes        = 0;
    for (i = 0; i < UCP_MAX_LANES; ++i) {
        key->lanes[i].rsc_index    = UCP_NULL_RESOURCE;
        key->lanes[i].dst_md_index = UCP_NULL_RESOURCE;
        key->lanes[i].dst_sys_dev  = UCS_SYS_DEVICE_ID_UNKNOWN;
        key->lanes[i].path_index   = 0;
        key->lanes[i].lane_types   = 0;
        key->lanes[i].port_speed   = 0;
        key->lanes[i].seg_size     = 0;
    }
    key->am_lane          = UCP_NULL_LANE;
    key->wireup_msg_lane  = UCP_NULL_LANE;
    key->cm_lane          = UCP_NULL_LANE;
    key->keepalive_lane   = UCP_NULL_LANE;
    key->rkey_ptr_lane    = UCP_NULL_LANE;
    key->tag_lane         = UCP_NULL_LANE;
    key->rma_bw_md_map    = 0;
    key->rma_md_map       = 0;
    key->reachable_md_map = 0;
    key->dst_md_cmpts     = NULL;
    key->err_mode         = UCP_ERR_HANDLING_MODE_NONE;
    key->flags            = 0;
    key->dst_version      = UCP_API_MINOR;
    memset(key->am_bw_lanes,  UCP_NULL_LANE, sizeof(key->am_bw_lanes));
    memset(key->rma_lanes,    UCP_NULL_LANE, sizeof(key->rma_lanes));
    memset(key->rma_bw_lanes, UCP_NULL_LANE, sizeof(key->rma_bw_lanes));
    memset(key->amo_lanes,    UCP_NULL_LANE, sizeof(key->amo_lanes));
}

static void ucp_ep_deallocate(ucp_ep_h ep)
{
    UCS_STATS_NODE_FREE(ep->stats);
    ucs_free(ep->ext->uct_eps);
    ucs_free(ep->ext);
    ucs_strided_alloc_put(&ep->worker->ep_alloc, ep);
}

static ucp_ep_h ucp_ep_allocate(ucp_worker_h worker, const char *peer_name)
{
    ucp_ep_h ep;
    ucs_status_t status;

    ep = ucs_strided_alloc_get(&worker->ep_alloc, "ucp_ep");
    if (ep == NULL) {
        ucs_error("Failed to allocate ep");
        goto err;
    }

    ep->ext = ucs_malloc(sizeof(*ep->ext), "ucp_ep_ext");
    if (ep->ext == NULL) {
        ucs_error("failed to allocate ep extension");
        goto err_free_ep;
    }

    ep->ext->ep                           = ep;
    ep->refcount                          = 0;
    ep->cfg_index                         = UCP_WORKER_CFG_INDEX_NULL;
    ep->worker                            = worker;
    ep->am_lane                           = UCP_NULL_LANE;
    ep->flags                             = 0;
    ep->conn_sn                           = UCP_EP_MATCH_CONN_SN_MAX;
#if UCS_ENABLE_ASSERT
    ep->refcounts.create                  =
    ep->refcounts.flush                   =
    ep->refcounts.discard                 =
    ep->refcounts.probe                   = 0;
#endif
    ep->ext->user_data                    = NULL;
    ep->ext->cm_idx                       = UCP_NULL_RESOURCE;
    ep->ext->tf_request_id                = 0;
    ep->ext->local_ep_id                  = UCS_PTR_MAP_KEY_INVALID;
    ep->ext->remote_ep_id                 = UCS_PTR_MAP_KEY_INVALID;
    ep->ext->err_cb                       = NULL;
    ep->ext->close_req                    = NULL;
#if UCS_ENABLE_ASSERT
    ep->ext->ka_last_round                = 0;
#endif
    ep->ext->peer_mem                     = NULL;
    ep->ext->unflushed_lanes              = 0;
    ep->ext->lane_generation              = 0;
    ep->ext->fence_seq                    = 0;
    ep->ext->uct_eps                      = NULL;
    ep->ext->flush_sys_dev_map            = 0;

    UCS_STATIC_ASSERT(sizeof(ep->ext->ep_match) >=
                      sizeof(ep->ext->flush_state));
    memset(&ep->ext->ep_match, 0, sizeof(ep->ext->ep_match));

    ucs_hlist_head_init(&ep->ext->proto_reqs);
    ucs_hlist_head_init(&ep->ext->pending_rma_reqs);

    memset(ep->uct_eps, 0, sizeof(ep->uct_eps));
#if ENABLE_DEBUG_DATA
    ucs_snprintf_zero(ep->peer_name, UCP_WORKER_ADDRESS_NAME_MAX, "%s",
                      peer_name);
#endif
    /* Create statistics */
    status = UCS_STATS_NODE_ALLOC(&ep->stats, &ucp_ep_stats_class,
                                  worker->stats, "-%p", ep);
    if (status != UCS_OK) {
        goto err_free_ep_ext;
    }

    return ep;

err_free_ep_ext:
    ucs_free(ep->ext);
err_free_ep:
    ucs_strided_alloc_put(&worker->ep_alloc, ep);
err:
    return NULL;
}

static int ucp_ep_shall_use_indirect_id(ucp_context_h context,
                                        unsigned ep_init_flags)
{
    return !(ep_init_flags & UCP_EP_INIT_FLAG_INTERNAL) &&
           ((context->config.ext.proto_indirect_id == UCS_CONFIG_ON) ||
            ((context->config.ext.proto_indirect_id == UCS_CONFIG_AUTO) &&
             (ep_init_flags & UCP_EP_INIT_ERR_MODE_FAILOVER_MASK)));
}

void ucp_ep_peer_mem_destroy(ucp_context_h context,
                             ucp_ep_peer_mem_data_t *ppln_data)
{
    ucp_md_map_t md_map;
    ucs_status_t UCS_V_UNUSED status;

    if (ppln_data->flags & UCP_EP_PEER_MEM_FLAG_MEMTYPE_MAP) {
        ucs_memtype_map_unregister(ppln_data->local_ptr, ppln_data->size);
        ppln_data->flags &= ~UCP_EP_PEER_MEM_FLAG_MEMTYPE_MAP;
    }

    md_map = (ppln_data->md_index == UCP_NULL_RESOURCE) ?
             0 : UCS_BIT(ppln_data->md_index);
    status = ucp_mem_rereg_mds(context, 0, NULL, 0, 0, NULL,
                               UCS_MEMORY_TYPE_UNKNOWN, NULL,
                               &ppln_data->uct_memh, &md_map);
    ucs_assertv(status == UCS_OK, "%s", ucs_status_string(status));

    ucp_rkey_destroy(ppln_data->rkey);
}

ucp_ep_peer_mem_data_t*
ucp_ep_peer_mem_get(ucp_context_h context, ucp_ep_h ep, uint64_t address,
                    size_t size, const void *rkey_buf,
                    ucs_memory_type_t local_mem_type,
                    ucp_md_index_t rkey_ptr_md_index)
{
    khash_t(ucp_ep_peer_mem_hash) *peer_mem = ep->ext->peer_mem;
    ucp_lane_index_t mem_type_rma_lane;
    ucp_ep_peer_mem_data_t *data;
    ucp_ep_h mem_type_ep;
    ucp_md_map_t md_map;
    unsigned rkey_index;
    khiter_t iter;
    ucs_status_t status;
    int ret;

    ucs_assert(local_mem_type != UCS_MEMORY_TYPE_UNKNOWN);

    if (ucs_unlikely(peer_mem == NULL)) {
        ep->ext->peer_mem = peer_mem = kh_init(ucp_ep_peer_mem_hash);
    }

    iter = kh_put(ucp_ep_peer_mem_hash, peer_mem, address, &ret);
    ucs_assert_always(ret != UCS_KH_PUT_FAILED);
    data = &kh_val(ep->ext->peer_mem, iter);

    if (ucs_likely(ret == UCS_KH_PUT_KEY_PRESENT)) {
        if (ucs_likely(size <= data->size)) {
            return data; /* found element with proper size */
        }
        ucp_ep_peer_mem_destroy(context, data);
    }

    data->size  = size;
    data->flags = 0;
    ucp_ep_rkey_unpack_internal(ep, rkey_buf, 0, UCS_BIT(rkey_ptr_md_index), 0,
                                UCS_SYS_DEVICE_ID_UNKNOWN, 0, &data->rkey);
    rkey_index = ucs_bitmap2idx(data->rkey->md_map, rkey_ptr_md_index);
    status     = uct_rkey_ptr(data->rkey->tl_rkey[rkey_index].cmpt,
                              &data->rkey->tl_rkey[rkey_index].rkey, address,
                              &data->local_ptr);
    if (status != UCS_OK) {
        ucp_rkey_destroy(data->rkey);
        data->size = 0; /* Make sure hash element is updated next time */
        return NULL;
    }

    if ((data->size > 0) && ucs_memtype_map_is_enabled()) {
        ucs_memtype_map_register(data->local_ptr, data->size,
                                 UCS_MEMORY_TYPE_HOST,
                                 UCS_SYS_DEVICE_ID_UNKNOWN,
                                 UCS_MEM_FLAG_REGISTRABLE);
        data->flags |= UCP_EP_PEER_MEM_FLAG_MEMTYPE_MAP;
    }

    /* Register remote memory segment with memtype ep MD. Without
     * registration fetching data from GPU to CPU will be performance
     * inefficient. */
    mem_type_ep = ep->worker->mem_type_ep[local_mem_type];
    ucs_assert(mem_type_ep != NULL);

    md_map            = 0;
    mem_type_rma_lane = ucp_ep_config(mem_type_ep)->key.rma_bw_lanes[0];
    data->md_index    = ucp_ep_md_index(mem_type_ep, mem_type_rma_lane);
    status            = ucp_mem_rereg_mds(
                          ep->worker->context, UCS_BIT(data->md_index),
                          data->local_ptr, data->size,
                          UCT_MD_MEM_ACCESS_RMA | UCT_MD_MEM_FLAG_HIDE_ERRORS,
                          NULL, UCS_MEMORY_TYPE_HOST, NULL, &data->uct_memh,
                          &md_map);
    if (status != UCS_OK) {
        data->md_index = UCP_NULL_RESOURCE;
        data->uct_memh = NULL;
    } else {
        ucs_assertv(md_map == UCS_BIT(data->md_index),
                    "mdmap=0x%lx, md_index=%u", md_map, data->md_index);
    }

    return data;
}

ucs_status_t ucp_ep_create_base(ucp_worker_h worker, unsigned ep_init_flags,
                                const char *peer_name, const char *message,
                                ucp_ep_h *ep_p)
{
    ucs_status_t status;
    ucp_ep_h ep;

    ep = ucp_ep_allocate(worker, peer_name);
    if (ep == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err;
    }

    ucp_stream_ep_init(ep);
    ucp_am_ep_init(ep);

    if (ucp_ep_shall_use_indirect_id(ep->worker->context, ep_init_flags)) {
        ucp_ep_update_flags(ep, UCP_EP_FLAG_INDIRECT_ID, 0);
    }

    status = UCS_PTR_MAP_PUT(ep, &worker->ep_map, ep,
                             ep->flags & UCP_EP_FLAG_INDIRECT_ID,
                             &ep->ext->local_ep_id);
    if ((status != UCS_OK) && (status != UCS_ERR_NO_PROGRESS)) {
        ucs_error("ep %p: failed to allocate ID: %s", ep,
                  ucs_status_string(status));
        goto err_ep_deallocate;
    }

    ucp_ep_flush_state_reset(ep);

    /* Create endpoint VFS node on demand to avoid memory bloat */
    ucs_vfs_obj_set_dirty(worker, ucp_worker_vfs_refresh);

    /* Insert new UCP endpoint to the UCP worker */
    if (ep_init_flags & UCP_EP_INIT_FLAG_INTERNAL) {
        ucp_ep_update_flags(ep, UCP_EP_FLAG_INTERNAL, 0);
        ucs_list_add_tail(&worker->internal_eps, &ep->ext->ep_list);
    } else {
        ucs_list_add_tail(&worker->all_eps, &ep->ext->ep_list);
        ucs_assert(ep->worker->num_all_eps < UINT_MAX);
        ++ep->worker->num_all_eps;
    }

    ucp_ep_refcount_add(ep, create);

    *ep_p = ep;
    ucs_debug("created ep %p to %s %s", ep, ucp_ep_peer_name(ep), message);
    return UCS_OK;

err_ep_deallocate:
    ucp_ep_deallocate(ep);
err:
    return status;
}

static int
ucp_ep_local_disconnect_progress_remove_filter(const ucs_callbackq_elem_t *elem,
                                               void *arg)
{
    ucp_ep_h ep = (ucp_ep_h)arg;
    ucp_request_t *req;

    if (elem->cb != ucp_ep_local_disconnect_progress) {
        return 0;
    }

    req = (ucp_request_t*)elem->arg;
    if (ep != req->send.ep) {
        return 0;
    }

    /* Expect that only EP flush request can be remained in the callback queue,
     * because reply UCP EP created for sending WIREUP_MSG/EP_REMOVED message is
     * not exposed to a user */
    ucs_assert(req->flags & UCP_REQUEST_FLAG_RELEASED);
    ucs_assert(req->send.uct.func == ucp_ep_flush_progress_pending);

    ucp_request_complete_send(req, req->status);
    return 1;
}

static unsigned ucp_ep_set_lanes_failed_progress(void *arg)
{
    ucp_ep_set_lanes_failed_arg_t *failed_arg = arg;
    ucp_ep_h ucp_ep                           = failed_arg->ucp_ep;
    ucp_worker_h worker                       = ucp_ep->worker;

    UCS_ASYNC_BLOCK(&worker->async);
    ucp_ep_set_lanes_failed(ucp_ep, failed_arg->lanes, failed_arg->status);
    UCS_ASYNC_UNBLOCK(&worker->async);

    ucs_free(failed_arg);
    return 1;
}

static int ucp_ep_set_failed_remove_filter(const ucs_callbackq_elem_t *elem,
                                           void *arg)
{
    ucp_ep_set_lanes_failed_arg_t *set_ep_failed_arg = elem->arg;

    if ((elem->cb == ucp_ep_set_lanes_failed_progress) &&
        (set_ep_failed_arg->ucp_ep == arg)) {
        ucs_free(set_ep_failed_arg);
        return 1;
    }

    return 0;
}

static int ucp_ep_wireup_eps_progress_filter(const ucs_callbackq_elem_t *elem,
                                             void *arg)
{
    return (elem->cb == ucp_wireup_eps_progress) && (elem->arg == arg);
}

static int ucp_ep_remove_filter(const ucs_callbackq_elem_t *elem, void *arg)
{
    if (ucp_wireup_msg_ack_cb_pred(elem, arg) ||
        ucp_listener_accept_cb_remove_filter(elem, arg) ||
        ucp_ep_local_disconnect_progress_remove_filter(elem, arg) ||
        ucp_ep_set_failed_remove_filter(elem, arg) ||
        ucp_ep_wireup_eps_progress_filter(elem, arg) ||
        ucp_proto_rndv_mtype_fc_reschedule_filter(elem, arg) ||
        ucp_ep_tf_purge_remove_filter(elem, arg) ||
        ucp_ep_pending_rma_reqs_resume_filter(elem, arg)) {
        return 1;
    }

    return 0;
}

void ucp_ep_destroy_base(ucp_ep_h ep)
{
    ucp_worker_h worker = ep->worker;
    ucp_ep_peer_mem_data_t data;

    ucp_ep_refcount_field_assert(ep, refcount, ==, 0);
    ucp_ep_refcount_assert(ep, create, ==, 0);
    ucp_ep_refcount_assert(ep, flush, ==, 0);
    ucp_ep_refcount_assert(ep, discard, ==, 0);
    ucp_ep_refcount_assert(ep, probe, ==, 0);

    /* A non-failed endpoint can also have a restart queued for progress. */
    ucp_proto_request_restart_purge(ep, UCS_ERR_CANCELED);
    ucs_assert(ucs_hlist_is_empty(&ep->ext->proto_reqs));
    ucs_assert(ucs_hlist_is_empty(&ep->ext->pending_rma_reqs));

    if (!(ep->flags & UCP_EP_FLAG_INTERNAL)) {
        ucs_assert(worker->num_all_eps > 0);
        --worker->num_all_eps;
    }

    ucp_worker_ep_path_bw_cleanup(ep);
    ucp_worker_keepalive_remove_ep(ep);
    ucp_ep_release_id(ep);
    ucs_list_del(&ep->ext->ep_list);
    if (!ucp_ep_has_cm_lane(ep) && (ucp_ep_recovery_arg(ep) != NULL)) {
        ucp_ep_recovery_arg_free(ep);
    }

    ucs_vfs_obj_remove(ep);
    ucs_callbackq_remove_oneshot(&worker->uct->progress_q, ep,
                                 ucp_ep_remove_filter, ep);
    if (ep->ext->peer_mem != NULL) {
        kh_foreach_value(ep->ext->peer_mem, data, {
            ucp_ep_peer_mem_destroy(worker->context, &data);
        });

        kh_destroy(ucp_ep_peer_mem_hash, ep->ext->peer_mem);
    }
    ucp_ep_deallocate(ep);
}

void ucp_ep_delete(ucp_ep_h ep)
{
    ucp_ep_refcount_assert(ep, create, ==, 1);
    ucp_ep_refcount_remove(ep, create);
}

void ucp_ep_flush_state_reset(ucp_ep_h ep)
{
    ucp_ep_flush_state_t *flush_state = &ep->ext->flush_state;

    ucs_assert(!(ep->flags & UCP_EP_FLAG_ON_MATCH_CTX));
    ucs_assert(!(ep->flags & UCP_EP_FLAG_FLUSH_STATE_VALID) ||
               ((flush_state->send_sn == 0) &&
                (flush_state->cmpl_sn == 0) &&
                ucs_hlist_is_empty(&flush_state->reqs)));

    flush_state->send_sn         = 0;
    flush_state->cmpl_sn         = 0;
    flush_state->mem_in_progress = 0;
    ucs_hlist_head_init(&flush_state->reqs);
    ucp_ep_update_flags(ep, UCP_EP_FLAG_FLUSH_STATE_VALID, 0);
}

void ucp_ep_flush_state_invalidate(ucp_ep_h ep)
{
    ucs_assert(ucs_hlist_is_empty(&ucp_ep_flush_state(ep)->reqs));
    ucp_ep_update_flags(ep, 0, UCP_EP_FLAG_FLUSH_STATE_VALID);
}

/* Since release function resets EP ID to @ref UCS_PTR_MAP_KEY_INVALID and PTR
 * MAP considers @ref UCS_PTR_MAP_KEY_INVALID as direct key, release EP ID is
 * re-entrant function */
void ucp_ep_release_id(ucp_ep_h ep)
{
    ucs_status_t status;

    /* Don't use ucp_ep_local_id() function here to avoid assertion failure,
     * because local_ep_id can be set to @ref UCS_PTR_MAP_KEY_INVALID */
    status = UCS_PTR_MAP_DEL(ep, &ep->worker->ep_map, ep->ext->local_ep_id);
    if ((status != UCS_OK) && (status != UCS_ERR_NO_PROGRESS)) {
        ucs_warn("ep %p local id 0x%" PRIxPTR ": ucs_ptr_map_del failed: %s",
                 ep, ucp_ep_local_id(ep), ucs_status_string(status));
    }

    ep->ext->local_ep_id = UCS_PTR_MAP_KEY_INVALID;
}

/* TODO: err_mode field could be part of flags */
void ucp_ep_config_key_set_err_mode(ucp_ep_config_key_t *key,
                                    unsigned ep_init_flags)
{
    if (ep_init_flags & UCP_EP_INIT_ERR_MODE_FAILOVER) {
        key->err_mode = UCP_ERR_HANDLING_MODE_FAILOVER;
    } else if (ep_init_flags & UCP_EP_INIT_ERR_MODE_PEER_FAILURE) {
        key->err_mode = UCP_ERR_HANDLING_MODE_PEER;
    } else {
        key->err_mode = UCP_ERR_HANDLING_MODE_NONE;
    }
}

void ucp_ep_config_key_init_flags(ucp_ep_config_key_t *key,
                                  unsigned ep_init_flags)
{
    if (ucs_test_all_flags(ep_init_flags,
                           UCP_EP_INIT_CREATE_AM_LANE | UCP_EP_INIT_CM_PHASE)) {
        key->flags |= UCP_EP_CONFIG_KEY_FLAG_INTERMEDIATE;
    }
}

ucs_status_t
ucp_ep_config_err_mode_check_mismatch(ucp_ep_h ep,
                                      ucp_err_handling_mode_t err_mode)
{
    if (!ucp_ep_err_mode_eq(ep, err_mode)) {
        ucs_error("ep %p: asymmetric endpoint configuration is not supported,"
                  " error handling level mismatch (expected: %d, got: %d)",
                  ep, ucp_ep_config(ep)->key.err_mode, err_mode);
        return UCS_ERR_UNSUPPORTED;
    }

    return UCS_OK;
}


/* Handles a case where the existing endpoint is incomplete */
static ucs_status_t
ucp_ep_adjust_params(ucp_ep_h ep, const ucp_ep_params_t *params)
{
    ucs_status_t status;

    if (params->field_mask & UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE) {
        status = ucp_ep_config_err_mode_check_mismatch(ep, params->err_mode);
        if (status != UCS_OK) {
            return status;
        }
    }

    if (params->field_mask & UCP_EP_PARAM_FIELD_ERR_HANDLER) {
        ep->ext->user_data = params->err_handler.arg;
        ep->ext->err_cb    = params->err_handler.cb;
    }

    if (params->field_mask & UCP_EP_PARAM_FIELD_USER_DATA) {
        /* user_data overrides err_handler.arg */
        ep->ext->user_data = params->user_data;
        ep->flags |= UCP_EP_FLAG_USER_DATA_PARAM;
    }

    return UCS_OK;
}

ucs_status_t ucp_ep_evaluate_perf(ucp_ep_h ep,
                                  const ucp_ep_evaluate_perf_param_t *param,
                                  ucp_ep_evaluate_perf_attr_t *attr)
{
    const ucp_worker_h worker               = ep->worker;
    const ucp_context_h context             = worker->context;
    const ucp_ep_config_key_t *key          = &ucp_ep_config(ep)->key;
    double max_bandwidth                    = 0;
    ucp_rsc_index_t max_bandwidth_rsc_index = 0;
    ucp_rsc_index_t rsc_index;
    double bandwidth;
    ucp_lane_index_t lane;
    ucp_worker_iface_t *wiface;
    uct_iface_attr_t *iface_attr;
    ucs_linear_func_t estimated_time;

    if (!ucs_test_all_flags(attr->field_mask,
                            UCP_EP_PERF_ATTR_FIELD_ESTIMATED_TIME &
                            UCP_EP_PERF_PARAM_FIELD_MESSAGE_SIZE)) {
        return UCS_ERR_INVALID_PARAM;
    }

    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (lane == key->cm_lane) {
            /* Skip CM lanes for bandwidth calculation */
            continue;
        }

        rsc_index = key->lanes[lane].rsc_index;
        wiface    = worker->ifaces[rsc_index];
        bandwidth = ucp_tl_iface_bandwidth(context,
                                            &wiface->attr.bandwidth);
        if (bandwidth > max_bandwidth) {
            max_bandwidth           = bandwidth;
            max_bandwidth_rsc_index = rsc_index;
        }
    }

    iface_attr           = ucp_worker_iface_get_attr(worker,
                                                     max_bandwidth_rsc_index);
    estimated_time.c     = ucp_tl_iface_latency(context, &iface_attr->latency);
    estimated_time.m     = param->message_size / max_bandwidth;
    attr->estimated_time = estimated_time.c + estimated_time.m;

    return UCS_OK;
}

ucs_status_t ucp_worker_mem_type_eps_create(ucp_worker_h worker)
{
    ucp_context_h context = worker->context;
    unsigned pack_flags   = ucp_worker_default_address_pack_flags(worker);
    ucp_unpacked_address_t local_address;
    ucs_memory_type_t mem_type;
    ucs_status_t status;
    void *address_buffer;
    size_t address_length;
    ucp_tl_bitmap_t mem_access_tls;
    char ep_name[UCP_WORKER_ADDRESS_NAME_MAX];
    unsigned addr_indices[UCP_MAX_LANES];
    ucp_lane_index_t num_lanes;
    ucp_rsc_index_t rsc_index;

    ucs_memory_type_for_each(mem_type) {
        ucp_context_memaccess_tl_bitmap(context, UCS_BIT(mem_type), 0,
                                        &mem_access_tls);

        /* Exclude transports that map remote memory via rkey pointer
         * since mem_type EP is for in-process communication */
        UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &mem_access_tls) {
            if (context->tl_mds[context->tl_rscs[rsc_index].md_index].attr.flags &
                UCT_MD_FLAG_RKEY_PTR) {
                UCS_STATIC_BITMAP_RESET(&mem_access_tls, rsc_index);
            }
        }

        if (UCP_MEM_IS_HOST(mem_type) ||
            UCS_STATIC_BITMAP_IS_ZERO(mem_access_tls)) {
            continue;
        }

        status = ucp_address_pack(worker, NULL, &mem_access_tls, pack_flags,
                                  context->config.ext.worker_addr_version, NULL,
                                  UINT_MAX, &address_length, &address_buffer);
        if (status != UCS_OK) {
            goto err_cleanup_eps;
        }

        status = ucp_address_unpack(worker, address_buffer, pack_flags,
                                    &local_address);
        if (status != UCS_OK) {
            goto err_free_address_buffer;
        }

        ucs_snprintf_zero(ep_name, UCP_WORKER_ADDRESS_NAME_MAX,
                          "mem_type_ep:%s", ucs_memory_type_names[mem_type]);

        /* create memtype UCP EPs after blocking async context, because they set
         * INTERNAL flag (setting EP flags is expected to be guarded) */
        UCS_ASYNC_BLOCK(&worker->async);
        status = ucp_ep_create_to_worker_addr(worker, &ucp_tl_bitmap_max,
                                              &local_address,
                                              UCP_EP_INIT_FLAG_MEM_TYPE |
                                              UCP_EP_INIT_FLAG_INTERNAL,
                                              ep_name, addr_indices,
                                              &worker->mem_type_ep[mem_type]);
        if (status != UCS_OK) {
            UCS_ASYNC_UNBLOCK(&worker->async);
            goto err_free_address_list;
        }

        num_lanes = ucp_ep_num_lanes(worker->mem_type_ep[mem_type]);
        ucs_assertv_always(num_lanes <= 2, "num_lanes=%u", num_lanes);
        UCS_ASYNC_UNBLOCK(&worker->async);

        ucs_free(local_address.address_list);
        ucs_free(address_buffer);
    }

    return UCS_OK;

err_free_address_list:
    ucs_free(local_address.address_list);
err_free_address_buffer:
    ucs_free(address_buffer);
err_cleanup_eps:
    ucp_worker_mem_type_eps_destroy(worker);
    return status;
}

static UCS_F_ALWAYS_INLINE ucp_ep_h ucp_worker_find_stream_ordered_short_lane(
        ucp_worker_h worker, ucs_memory_type_t mem_type,
        uct_ep_operation_t operation, unsigned missing_flags,
        ucp_lane_index_t *lane_p)
{
    ucp_ep_h ep = worker->mem_type_ep[UCS_MEMORY_TYPE_CUDA];
    const ucp_ep_config_key_t *key;
    const uct_md_attr_v2_t *md_attr;
    ucp_lane_index_t lane;
    uint64_t iface_flag;
    unsigned i;

    *lane_p = UCP_NULL_LANE;
    if ((ep == NULL) || ((unsigned)mem_type >= UCS_MEMORY_TYPE_LAST) ||
        ((operation != UCT_EP_OP_GET_SHORT) &&
         (operation != UCT_EP_OP_PUT_SHORT))) {
        return NULL;
    }

    iface_flag = (operation == UCT_EP_OP_GET_SHORT) ? UCT_IFACE_FLAG_GET_SHORT :
                                                      UCT_IFACE_FLAG_PUT_SHORT;
    key        = &ucp_ep_config(ep)->key;
    for (i = 0; key->rma_lanes[i] != UCP_NULL_LANE; ++i) {
        lane    = key->rma_lanes[i];
        md_attr = ucp_ep_md_attr(ep, lane);
        if ((md_attr->stream_ordered_mem_types & UCS_BIT(mem_type)) &&
            (ucp_ep_get_iface_attr(ep, lane)->cap.flags & iface_flag) &&
            !(md_attr->required_mem_flags & missing_flags)) {
            *lane_p = lane;
            return ep;
        }
    }

    return NULL;
}

ucp_ep_h ucp_worker_probe_stream_ordered_short(ucp_worker_h worker,
                                               ucs_memory_type_t mem_type,
                                               uct_ep_operation_t operation,
                                               ucp_lane_index_t *lane_p)
{
    return ucp_worker_find_stream_ordered_short_lane(worker, mem_type,
                                                     operation, 0, lane_p);
}

ucp_ep_h
ucp_worker_stream_ordered_ep_for_short(ucp_worker_h worker,
                                       const ucp_memory_info_t *mem_info,
                                       uct_ep_operation_t operation,
                                       ucp_lane_index_t *lane_p)
{
    if (!(mem_info->flags & UCS_MEM_FLAG_STREAM_ORDERED)) {
        *lane_p = UCP_NULL_LANE;
        return NULL;
    }

    return ucp_worker_find_stream_ordered_short_lane(
            worker, mem_info->type, operation,
            ucp_stream_ordered_missing_mem_flags(mem_info->flags), lane_p);
}

void ucp_worker_mem_type_eps_destroy(ucp_worker_h worker)
{
    ucs_memory_type_t mem_type;
    ucp_ep_h ep;

    /* Destroy memtype UCP EPs after blocking async context, because cleanup
     * lanes set FAILED flag (setting EP flags is expected to be guarded) */
    UCS_ASYNC_BLOCK(&worker->async);

    ucs_memory_type_for_each(mem_type) {
        ep = worker->mem_type_ep[mem_type];
        if (ep == NULL) {
            continue;
        }

        ucs_debug("memtype ep %p: destroy", ep);
        ucs_assert(ep->flags & UCP_EP_FLAG_INTERNAL);

        ucp_ep_destroy_internal(ep);
        worker->mem_type_ep[mem_type] = NULL;
    }

    UCS_ASYNC_UNBLOCK(&worker->async);
}

static ucs_status_t ucp_ep_init_create_wireup(ucp_ep_h ep,
                                              unsigned ep_init_flags,
                                              ucp_wireup_ep_t **wireup_ep)
{
    ucp_ep_config_key_t key;
    uct_ep_h uct_ep;
    ucs_status_t status;
    ucp_worker_cfg_index_t cfg_index;

    ucs_assert(ep_init_flags & UCP_EP_INIT_CM_WIREUP_CLIENT);
    ucs_assert(ucp_worker_num_cm_cmpts(ep->worker) != 0);

    ucp_ep_config_key_reset(&key);
    ucp_ep_config_key_set_err_mode(&key, ep_init_flags);
    ucp_ep_config_key_init_flags(&key, ep_init_flags);

    key.num_lanes = 1;
    /* all operations will use the first lane, which is a stub endpoint before
     * reconfiguration */
    key.am_lane = 0;
    if (ucp_ep_init_flags_has_cm(ep_init_flags)) {
        key.cm_lane = 0;
        /* Send keepalive on wireup_ep (which will send on aux_ep) */
        if (ep_init_flags & UCP_EP_INIT_ERR_MODE_FAILOVER_MASK) {
            key.keepalive_lane = 0;
        }
    } else {
        key.wireup_msg_lane = 0;
    }

    status = ucp_worker_get_ep_config(ep->worker, &key, ep_init_flags,
                                      &cfg_index);
    if (status != UCS_OK) {
        return status;
    }

    ucp_ep_set_cfg_index(ep, cfg_index, 1);
    if (!ucp_ep_has_cm_lane(ep)) {
        ucp_ep_update_flags(ep, UCP_EP_FLAG_CONNECT_REQ_QUEUED, 0);
    }

    status = ucp_wireup_ep_create(ep, 1, &uct_ep);
    if (status != UCS_OK) {
        return status;
    }

    ucp_ep_set_lane(ep, 0, uct_ep);
    *wireup_ep = ucs_derived_of(ucp_ep_get_lane(ep, 0), ucp_wireup_ep_t);
    return UCS_OK;
}

ucs_status_t
ucp_ep_create_to_worker_addr(ucp_worker_h worker,
                             const ucp_tl_bitmap_t *local_tl_bitmap,
                             const ucp_unpacked_address_t *remote_address,
                             unsigned ep_init_flags, const char *message,
                             unsigned *addr_indices, ucp_ep_h *ep_p)
{
    ucp_tl_bitmap_t ep_tl_bitmap;
    ucs_status_t status;
    ucp_ep_h ep;
    int am_need_flush;

    /* allocate endpoint */
    status = ucp_ep_create_base(worker, ep_init_flags, remote_address->name,
                                message, &ep);
    if (status != UCS_OK) {
        goto err;
    }

    /* initialize transport endpoints */
    status = ucp_wireup_init_lanes(ep, ep_init_flags, local_tl_bitmap,
                                   remote_address, addr_indices,
                                   &am_need_flush);
    if (status != UCS_OK) {
        goto err_delete;
    }

    ucp_ep_get_tl_bitmap(&ucp_ep_config(ep)->key, &ep_tl_bitmap);
    ucp_tl_bitmap_validate(&ep_tl_bitmap, local_tl_bitmap);

    *ep_p = ep;
    return UCS_OK;

err_delete:
    ucp_ep_cleanup_lanes(ep);
    ucp_ep_delete(ep);
err:
    return status;
}

static ucs_status_t ucp_ep_create_to_sock_addr(ucp_worker_h worker,
                                               const ucp_ep_params_t *params,
                                               ucp_ep_h *ep_p)
{
    char peer_name[UCS_SOCKADDR_STRING_LEN];
    ucp_wireup_ep_t *wireup_ep;
    ucs_status_t status;
    ucp_ep_h ep;
    unsigned ep_init_flags;

    if (!(params->field_mask & UCP_EP_PARAM_FIELD_SOCK_ADDR)) {
        ucs_error("destination socket address is missing");
        status = UCS_ERR_INVALID_PARAM;
        goto err;
    }

    UCP_CHECK_PARAM_NON_NULL(params->sockaddr.addr, status, goto err);

    /* allocate endpoint */
    ucs_sockaddr_str(params->sockaddr.addr, peer_name, sizeof(peer_name));
    ep_init_flags = ucp_ep_init_flags(worker, params);

    status = ucp_ep_create_base(worker, ep_init_flags, peer_name,
                                "from api call", &ep);
    if (status != UCS_OK) {
        goto err;
    }

    status = ucp_ep_init_create_wireup(ep, ep_init_flags, &wireup_ep);
    if (status != UCS_OK) {
        goto err_delete;
    }

    if (UCP_PARAM_VALUE(EP, params, flags, FLAGS, 0) &
        UCP_EP_PARAMS_FLAGS_SEND_CLIENT_ID) {
        wireup_ep->flags |= UCP_WIREUP_EP_FLAG_SEND_CLIENT_ID;
    }

    status = ucp_ep_adjust_params(ep, params);
    if (status != UCS_OK) {
        goto err_cleanup_lanes;
    }

    status = ucp_ep_client_cm_connect_start(ep, params);
    if (status != UCS_OK) {
        goto err_cleanup_lanes;
    }

    *ep_p = ep;
    return UCS_OK;

err_cleanup_lanes:
    ucp_ep_cleanup_lanes(ep);
err_delete:
    ucp_ep_delete(ep);
err:
    return status;
}

static ucs_status_t
ucp_sa_data_v1_unpack(const ucp_wireup_sockaddr_data_base_t *sa_data,
                      unsigned *ep_init_flags_p,
                      const void** worker_addr_p)
{
    const ucp_wireup_sockaddr_data_v1_t *sa_data_v1 =
            ucs_derived_of(sa_data, ucp_wireup_sockaddr_data_v1_t);

    if (sa_data_v1->addr_mode != UCP_WIREUP_SA_DATA_CM_ADDR) {
        ucs_error("sa_data_v1 contains unsupported address mode %u",
                  sa_data_v1->addr_mode);
        return UCS_ERR_UNSUPPORTED;
    }

    *ep_init_flags_p = ucp_ep_err_mode_init_flags(sa_data->header);
    *worker_addr_p   = sa_data_v1 + 1;
    return UCS_OK;
}

static ucs_status_t
ucp_sa_data_v2_unpack(const ucp_wireup_sockaddr_data_base_t *sa_data,
                      unsigned *ep_init_flags_p,
                      const void** worker_addr_p)
{
    if (sa_data->header & UCP_SA_DATA_FLAG_ERR_MODE_FAILOVER) {
        ucs_assert(sa_data->header & UCP_SA_DATA_FLAG_ERR_MODE_PEER);
        *ep_init_flags_p = UCP_EP_INIT_ERR_MODE_FAILOVER_MASK;
    } else if (sa_data->header & UCP_SA_DATA_FLAG_ERR_MODE_PEER) {
        *ep_init_flags_p = UCP_EP_INIT_ERR_MODE_PEER_FAILURE;
    } else {
        *ep_init_flags_p = 0;
    }

    *worker_addr_p   = sa_data + 1;
    return UCS_OK;
}

static ucs_status_t
ucp_conn_request_unpack_sa_data(const ucp_conn_request_h conn_request,
                                unsigned *ep_init_flags_p,
                                const void** worker_addr_p)
{
    const ucp_wireup_sockaddr_data_base_t *sa_data =
            UCS_PTR_TYPE_OFFSET(conn_request, *conn_request);
    uint8_t sa_data_version                        =
            sa_data->header >> UCP_SA_DATA_HEADER_VERSION_SHIFT;

    switch (sa_data_version) {
    case UCP_OBJECT_VERSION_V1:
        return ucp_sa_data_v1_unpack(sa_data, ep_init_flags_p, worker_addr_p);
    case UCP_OBJECT_VERSION_V2:
        return ucp_sa_data_v2_unpack(sa_data, ep_init_flags_p, worker_addr_p);
    default:
        ucs_error("conn_request %p: unsupported sa_data version: %u",
                  conn_request, sa_data_version);
        return UCS_ERR_UNSUPPORTED;
    }
}

/**
 * Create an endpoint on the server side connected to the client endpoint.
 */
ucs_status_t ucp_ep_create_server_accept(ucp_worker_h worker,
                                         const ucp_conn_request_h conn_request,
                                         ucp_ep_h *ep_p)
{
    unsigned addr_flags = ucp_cm_address_pack_flags(worker);
    ucp_unpacked_address_t remote_addr;
    unsigned ep_init_flags;
    ucs_status_t status;
    const void *worker_addr;
    unsigned i;

    status = ucp_conn_request_unpack_sa_data(conn_request, &ep_init_flags,
                                             &worker_addr);
    if (status != UCS_OK) {
        UCS_ASYNC_BLOCK(&worker->async);
        conn_request->listener->conn_reqs--;
        UCS_ASYNC_UNBLOCK(&worker->async);
        return status;
    }

    if (ucp_address_is_am_only(worker_addr)) {
        ep_init_flags |= UCP_EP_INIT_CREATE_AM_LANE_ONLY;
    }

    /* coverity[overrun-local] */
    status = ucp_address_unpack(worker, worker_addr, addr_flags, &remote_addr);
    if (status != UCS_OK) {
        ucp_listener_reject(conn_request->listener, conn_request);
        return status;
    }

    for (i = 0; i < remote_addr.address_count; ++i) {
        remote_addr.address_list[i].dev_addr  = conn_request->remote_dev_addr;
        remote_addr.address_list[i].dev_index = 0; /* CM addr contains only 1
                                                      device */
    }

    status = ucp_ep_cm_server_create_connected(worker, ep_init_flags,
                                               &remote_addr, conn_request,
                                               ep_p);
    ucs_free(remote_addr.address_list);
    return status;
}

static ucs_status_t
ucp_ep_create_api_conn_request(ucp_worker_h worker,
                               const ucp_ep_params_t *params, ucp_ep_h *ep_p)
{
    ucp_conn_request_h conn_request = params->conn_request;
    ucp_ep_h           ep;
    ucs_status_t       status;

    status = ucp_ep_create_server_accept(worker, conn_request, &ep);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_ep_adjust_params(ep, params);
    if (status == UCS_OK) {
        *ep_p = ep;
    } else {
        ucp_ep_destroy_internal(ep);
    }

    return status;
}

static ucs_status_t
ucp_ep_create_api_to_worker_addr(ucp_worker_h worker,
                                 const ucp_ep_params_t *params, ucp_ep_h *ep_p)
{
    ucp_context_h context  = worker->context;
    unsigned ep_init_flags = ucp_ep_init_flags(worker, params);
    unsigned addr_indices[UCP_MAX_LANES];
    ucp_unpacked_address_t remote_address;
    ucp_ep_match_conn_sn_t conn_sn;
    ucs_status_t status;
    unsigned flags;
    ucp_ep_h ep;

    if (!(params->field_mask & UCP_EP_PARAM_FIELD_REMOTE_ADDRESS)) {
        status = UCS_ERR_INVALID_PARAM;
        ucs_error("remote worker address is missing");
        goto out;
    }

    UCP_CHECK_PARAM_NON_NULL(params->address, status, goto out);

    status = ucp_address_unpack(worker, params->address,
                                ucp_worker_default_address_pack_flags(worker),
                                &remote_address);
    if (status != UCS_OK) {
        goto out;
    }

    /* Check if there is already an unconnected internal endpoint to the same
     * destination address.
     * In case of loopback connection, search the hash table for an endpoint with
     * even/odd matching, so that every 2 endpoints connected to the local worker
     * with be paired to each other.
     * Note that if a loopback endpoint had the UCP_EP_PARAMS_FLAGS_NO_LOOPBACK
     * flag set, it will not be added to ep_match as an unexpected ep. Because
     * dest_ep_ptr will be initialized, a WIREUP_REQUEST (if sent) will have
     * dst_ep != 0. So, ucp_wireup_request() will not create an unexpected ep
     * in ep_match.
     */
    conn_sn = ucp_ep_match_get_sn(worker, remote_address.uuid);
    ep      = ucp_ep_match_retrieve(worker, remote_address.uuid,
                                    conn_sn ^
                                    (remote_address.uuid == worker->uuid),
                                    UCS_CONN_MATCH_QUEUE_UNEXP);
    if (ep != NULL) {
        status = ucp_ep_adjust_params(ep, params);
        if (status != UCS_OK) {
            goto err_destroy_ep;
        }

        ucp_stream_ep_activate(ep);
        goto out_resolve_remote_id;
    }

    status = ucp_ep_create_to_worker_addr(worker, &ucp_tl_bitmap_max,
                                          &remote_address, ep_init_flags,
                                          "from api call", addr_indices, &ep);
    if (status != UCS_OK) {
        goto out_free_address;
    }

    status = ucp_ep_adjust_params(ep, params);
    if (status != UCS_OK) {
        goto err_destroy_ep;
    }

    ep->conn_sn = conn_sn;

    /*
     * If we are connecting to our own worker, and loopback is allowed, connect
     * the endpoint to itself by updating dest_ep_ptr.
     * Otherwise, add the new ep to the matching context as an expected endpoint,
     * waiting for connection request from the peer endpoint
     */
    flags = UCP_PARAM_VALUE(EP, params, flags, FLAGS, 0);
    if ((remote_address.uuid == worker->uuid) &&
        !(flags & UCP_EP_PARAMS_FLAGS_NO_LOOPBACK)) {
        ucp_ep_update_remote_id(ep, ucp_ep_local_id(ep));
    } else if (!ucp_ep_match_insert(worker, ep, remote_address.uuid, conn_sn,
                                    UCS_CONN_MATCH_QUEUE_EXP)) {
        if (context->config.features & UCP_FEATURE_STREAM) {
            status = UCS_ERR_EXCEEDS_LIMIT;
            ucs_error("worker %p: failed to create the endpoint without"
                      "connection matching and Stream API support", worker);
            goto err_destroy_ep;
        }
    }

    /* if needed, send initial wireup message */
    if (!(ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED)) {
        ucs_assert(!(ep->flags & UCP_EP_FLAG_CONNECT_REQ_QUEUED));
        status = ucp_wireup_send_request(ep);
        if (status != UCS_OK) {
            goto out_free_address;
        }
    }

    status = UCS_OK;

out_resolve_remote_id:
    if ((context->config.ext.resolve_remote_ep_id == UCS_CONFIG_ON) ||
        ((context->config.ext.resolve_remote_ep_id == UCS_CONFIG_AUTO) &&
         (ep_init_flags & UCP_EP_INIT_ERR_MODE_FAILOVER_MASK) &&
         ucp_worker_keepalive_is_enabled(worker))) {
        /* If resolving remote ID forced by configuration or PEER_FAILURE
         * and keepalive were requested, resolve remote endpoint ID prior to
         * communicating with a peer to make sure that remote peer's endpoint
         * won't be changed during runtime */
        status = ucp_ep_resolve_remote_id(ep, ep->am_lane);
        if (ucs_unlikely(status != UCS_OK)) {
            goto out_free_address;
        }
    }
out_free_address:
    ucs_free(remote_address.address_list);
out:
    if (status == UCS_OK) {
        *ep_p = ep;
    }
    return status;

err_destroy_ep:
    ucp_ep_destroy_internal(ep);
    goto out_free_address;
}

static void ucp_ep_params_check_err_handling(ucp_ep_h ep,
                                             const ucp_ep_params_t *params)
{
    if (ucp_ep_params_err_handling_mode(params) == UCP_ERR_HANDLING_MODE_NONE) {
        return;
    }

    if (ucp_worker_keepalive_is_enabled(ep->worker) &&
        ucp_ep_use_indirect_id(ep)) {
        return;
    }

    ucs_diag("ep %p: creating endpoint with error handling but without "
             "keepalive and indirect id", ep);
}

ucs_status_t ucp_ep_create(ucp_worker_h worker, const ucp_ep_params_t *params,
                           ucp_ep_h *ep_p)
{
    ucp_ep_h ep    = NULL;
    unsigned flags = UCP_PARAM_VALUE(EP, params, flags, FLAGS, 0);
    ucs_status_t status;

    UCS_ASYNC_BLOCK(&worker->async);

    if ((ucp_ep_params_err_handling_mode(params) ==
         UCP_ERR_HANDLING_MODE_FAILOVER) &&
        !worker->context->config.ext.proto_enable) {
        ucs_error("UCP_ERR_HANDLING_MODE_FAILOVER requires "
                  "UCX_PROTO_ENABLE=y");
        status = UCS_ERR_INVALID_PARAM;
    } else if (flags & UCP_EP_PARAMS_FLAGS_CLIENT_SERVER) {
        status = ucp_ep_create_to_sock_addr(worker, params, &ep);
    } else if (params->field_mask & UCP_EP_PARAM_FIELD_CONN_REQUEST) {
        status = ucp_ep_create_api_conn_request(worker, params, &ep);
    } else if (params->field_mask & UCP_EP_PARAM_FIELD_REMOTE_ADDRESS) {
        status = ucp_ep_create_api_to_worker_addr(worker, params, &ep);
    } else {
        status = UCS_ERR_INVALID_PARAM;
    }

    if (status == UCS_OK) {
#if ENABLE_DEBUG_DATA
        if ((params->field_mask & UCP_EP_PARAM_FIELD_NAME) &&
            (params->name != NULL)) {
            ucs_snprintf_zero(ep->name, UCP_ENTITY_NAME_MAX, "%s",
                              params->name);
        } else {
            ucs_snprintf_zero(ep->name, UCP_ENTITY_NAME_MAX, "%p", ep);
        }
#endif

        ucp_ep_params_check_err_handling(ep, params);
        ucp_ep_update_flags(ep, UCP_EP_FLAG_USED, 0);
        *ep_p = ep;
    } else {
        ++worker->counters.ep_creation_failures;
    }
    ++worker->counters.ep_creations;

    UCS_ASYNC_UNBLOCK(&worker->async);
    return status;
}

ucs_status_ptr_t ucp_ep_modify_nb(ucp_ep_h ep, const ucp_ep_params_t *params)
{
    ucp_worker_h worker = ep->worker;
    ucs_status_t status;

    if (params->field_mask & (UCP_EP_PARAM_FIELD_REMOTE_ADDRESS |
                              UCP_EP_PARAM_FIELD_SOCK_ADDR      |
                              UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE)) {
        return UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
    }

    UCS_ASYNC_BLOCK(&worker->async);

    status = ucp_ep_adjust_params(ep, params);

    UCS_ASYNC_UNBLOCK(&worker->async);

    return UCS_STATUS_PTR(status);
}

void ucp_ep_err_pending_purge(uct_pending_req_t *self, void *arg)
{
    ucp_request_t *req   = ucs_container_of(self, ucp_request_t, send.uct);
    ucs_status_t  status = UCS_PTR_STATUS(arg);

    /* TODO: check for context->config.ext.proto_enable when all protocols are
     *       implemented, such as flush, AM/RNDV, etc */
    if (req->flags & UCP_REQUEST_FLAG_PROTO_SEND) {
        ucp_proto_request_abort(req, status);
    } else {
        ucp_request_send_state_ff(req, status);
    }
}

void ucp_destroyed_ep_pending_purge(uct_pending_req_t *self, void *arg)
{
    ucs_bug("pending request %p (%s) on ep %p should have been flushed",
            self, ucs_debug_get_symbol_name(self->func), arg);
}

void
ucp_ep_purge_lanes(ucp_ep_h ep, uct_pending_purge_callback_t purge_cb,
                   void *purge_arg)
{
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;

    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        uct_ep = ucp_ep_get_lane(ep, lane);
        if ((lane == ucp_ep_get_cm_lane(ep)) || (uct_ep == NULL)) {
            continue;
        }

        ucs_debug("ep %p: purge uct_ep[%d]=%p", ep, lane, uct_ep);
        uct_ep_pending_purge(uct_ep, purge_cb, purge_arg);
    }
}

void ucp_ep_destroy_internal(ucp_ep_h ep)
{
    ucs_debug("ep %p: destroy", ep);
    ucp_ep_cleanup_lanes(ep);
    ucp_ep_delete(ep);
}

static void ucp_ep_check_lanes(ucp_ep_h ep)
{
#if UCS_ENABLE_ASSERT
    uint8_t num_inprog       = ep->refcounts.discard + ep->refcounts.flush +
                               ep->refcounts.create + ep->refcounts.probe;
    uint8_t num_failed_tl_ep = 0;
    ucp_lane_index_t lane;

    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (ucp_ep_is_lane_failed_stub(ep, lane)) {
            num_failed_tl_ep++;
        }
    }

    ucs_assert(ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) ||
               (num_failed_tl_ep == 0) ||
               (ucp_ep_num_lanes(ep) == num_failed_tl_ep));
    ucp_ep_refcount_field_assert(ep, refcount, ==, num_inprog);
#endif
}

static void
ucp_ep_extract_failed_lanes(ucp_ep_h ep, ucp_lane_map_t lanes, uct_ep_h stub_ep,
                            uct_ep_h *uct_eps)
{
    const ucp_lane_map_t all_failed_lanes = ucp_ep_get_failed_lanes(ep) | lanes;
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;

    if (all_failed_lanes == UCS_MASK(ucp_ep_num_lanes(ep))) {
        ucp_ep_check_lanes(ep);
        ucp_ep_release_id(ep);
        ucp_ep_update_flags(ep, UCP_EP_FLAG_FAILED,
                            UCP_EP_FLAG_LOCAL_CONNECTED);
    }

    ucs_for_each_bit(lane, lanes) {
        uct_ep        = ucp_ep_get_lane(ep, lane);
        uct_eps[lane] = uct_ep;

        /* Set UCT EP to failed UCT EP to make sure if UCP EP won't be destroyed
         * due to some UCT EP discarding procedures are in-progress and UCP EP
         * may get some operation completions which could try to dereference its
         * lanes */
        ucp_ep_set_lane(ep, lane, stub_ep);
    }

    /* Both force close and terminal failure must cancel detached lanes
     * before discard can synchronously purge requests waiting on them. */
    if (ep->flags & UCP_EP_FLAG_FAILED) {
        ucp_ep_tf_cleanup(ep);
    }
}

void ucp_ep_unprogress_uct_ep(ucp_ep_h ep, uct_ep_h uct_ep,
                              ucp_rsc_index_t rsc_index)
{
    ucp_worker_h worker                 = ep->worker;
    ucp_context_h context               = worker->context;
    const ucp_context_config_t *ctx_cfg = &context->config.ext;
    ucp_worker_iface_t *wiface;

    if ((rsc_index == UCP_NULL_RESOURCE) || !ctx_cfg->adaptive_progress ||
        /* Do not unprogress an already failed lane */
        ucp_is_uct_ep_failed(uct_ep) || ucp_wireup_ep_test(uct_ep) ||
        ctx_cfg->proto_enable) {
        return;
    }

    wiface = ucp_worker_iface(worker, rsc_index);
    ucs_debug("ep %p: unprogress iface %p " UCT_TL_RESOURCE_DESC_FMT, ep,
              wiface->iface,
              UCT_TL_RESOURCE_DESC_ARG(&(context->tl_rscs[rsc_index].tl_rsc)));
    ucp_worker_iface_unprogress_ep(wiface);
}

static void ucp_ep_release_discard_arg(ucp_ep_discard_lanes_arg_t *arg)
{
    if ((arg->discard_counter == 0) && (arg->destroy_counter == 0)) {
        ucs_free(arg);
    }
}

static void
ucp_ep_config_activate_worker_ifaces(ucp_worker_h worker,
                                     ucp_worker_cfg_index_t cfg_index)
{
    ucp_ep_config_t *ep_config = ucp_worker_ep_config(worker, cfg_index);

    ucs_debug("activate wifaces worker %p ep config %u ep count %u", worker,
              cfg_index, ep_config->ep_count);
    if (ep_config->ep_count++ == 0) {
        ucp_wiface_process_for_each_lane(worker, ep_config,
                                         ep_config->active_lane_map,
                                         ucp_worker_iface_progress_ep);
    }
}

static void
ucp_ep_config_deactivate_worker_ifaces(ucp_worker_h worker,
                                       ucp_worker_cfg_index_t cfg_index)
{
    ucp_ep_config_t *ep_config;

    if (cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
        return;
    }

    ep_config = ucp_worker_ep_config(worker, cfg_index);
    ucs_debug("deactivate wifaces worker %p ep config %u ep count %u", worker,
              cfg_index, ep_config->ep_count);
    ucs_assertv(ep_config->ep_count > 0, "worker %p ep config %u", worker,
                cfg_index);

    if (--ep_config->ep_count == 0) {
        ucp_wiface_process_for_each_lane(worker, ep_config,
                                         ep_config->active_lane_map,
                                         ucp_worker_iface_unprogress_ep);
    }
}

static void
ucp_ep_config_reactivate_worker_ifaces(ucp_worker_h worker,
                                       ucp_worker_cfg_index_t old_cfg_index,
                                       ucp_worker_cfg_index_t new_cfg_index)
{
    ucs_debug("worker %p: reactivating interfaces deactivate cfg_index %u "
              "activate cfg_index %u", worker, old_cfg_index, new_cfg_index);

    if (old_cfg_index == new_cfg_index) {
        return;
    }

    ucp_ep_config_deactivate_worker_ifaces(worker, old_cfg_index);
    ucp_ep_config_activate_worker_ifaces(worker, new_cfg_index);
}

static void ucp_ep_discard_lanes_callback(void *request, ucs_status_t status,
                                          void *user_data)
{
    ucp_ep_discard_lanes_arg_t *arg = (ucp_ep_discard_lanes_arg_t*)user_data;

    ucs_assert(arg != NULL);
    ucs_assert(arg->discard_counter > 0);

    if (--arg->discard_counter > 0) {
        return;
    }

    ucs_trace("ep %p: discard lanes completed", arg->ucp_ep);
    ucp_ep_reqs_purge(arg->ucp_ep, arg->status);
    ucp_ep_config_deactivate_worker_ifaces(arg->ucp_ep->worker,
                                           arg->deactivate_cfg_index);
    ucp_ep_release_discard_arg(arg);
}

static ucs_status_t ucp_ep_failed_op(uct_ep_h ep)
{
    return ucs_container_of(ep, ucp_ep_discard_lanes_arg_t, failed_ep)->status;
}

static ssize_t ucp_ep_failed_bc_op(uct_ep_h ep)
{
    return ucs_container_of(ep, ucp_ep_discard_lanes_arg_t, failed_ep)->status;
}

static void ucp_ep_failed_destroy(uct_ep_h ep)
{
    ucp_ep_discard_lanes_arg_t *arg =
            ucs_container_of(ep, ucp_ep_discard_lanes_arg_t, failed_ep);

    if (arg == &ucp_failed_tl_ep_discard_arg) {
        return;
    }

    --arg->destroy_counter;
    ucp_ep_release_discard_arg(arg);
}

static void ucp_ep_discard_lanes(ucp_ep_h ep, ucp_lane_map_t lanes,
                                 ucs_status_t discard_status,
                                 ucp_worker_cfg_index_t old_cfg_index)
{
    unsigned ep_flush_flags         = ucp_ep_config_err_handling_enabled(ep) ?
                                      UCT_FLUSH_FLAG_CANCEL :
                                      UCT_FLUSH_FLAG_LOCAL;
    uct_ep_h uct_eps[UCP_MAX_LANES] = { NULL };
    ucp_ep_discard_lanes_arg_t *discard_arg;
    ucs_status_t status;
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;

    if (ep->flags & UCP_EP_FLAG_FAILED) {
        /* Avoid calling ucp_ep_discard_lanes_callback() that will purge UCP
         * endpoint's requests, if we already started discard and purge process
         * this endpoint. Doing so could complete send requests before UCT lanes
         * using them are flushed and destroyed. */
        ucp_ep_config_reactivate_worker_ifaces(ep->worker, old_cfg_index,
                                               ep->cfg_index);
        return;
    }

    discard_arg = ucs_malloc(sizeof(*discard_arg), "discard_lanes_arg");
    if (discard_arg == NULL) {
        ucs_error("ep %p: failed to allocate memory for discarding lanes"
                  " argument", ep);
        ucp_ep_cleanup_lanes(ep); /* Just close all UCT endpoints */
        ucp_ep_reqs_purge(ep, discard_status);
        return;
    }

    discard_arg->failed_ep.iface      = ucp_failed_tl_iface_get();
    discard_arg->ucp_ep               = ep;
    discard_arg->discard_counter      = 1;
    discard_arg->destroy_counter      = ucs_popcount(lanes);
    discard_arg->status               = discard_status;

    /* Activate ifaces for the new configuration upfront before discard callback
     * completion to avoid race condition which leads to negative EP reference
     * counter when discard callbacks run out of order */
    if (old_cfg_index != ep->cfg_index) {
        ucp_ep_config_activate_worker_ifaces(ep->worker, ep->cfg_index);
        discard_arg->deactivate_cfg_index = old_cfg_index;
    } else {
        discard_arg->deactivate_cfg_index = UCP_WORKER_CFG_INDEX_NULL;
    }

    ucs_debug("ep %p: discarding lanes", ep);
    ucp_ep_extract_failed_lanes(ep, lanes, &discard_arg->failed_ep, uct_eps);
    ucs_for_each_bit(lane, lanes) {
        uct_ep = uct_eps[lane];
        if (uct_ep == NULL) {
            continue;
        }

        ucs_debug("ep %p: discard uct_ep[%d]=%p", ep, lane, uct_ep);
        /* The callback may be called before ucp_worker_discard_uct_ep()
         * returns, so count it in advance */
        ++discard_arg->discard_counter;
        status = ucp_worker_discard_uct_ep(ep, uct_ep,
                                           ucp_ep_get_rsc_index(ep, lane),
                                           ep_flush_flags,
                                           ucp_ep_err_pending_purge,
                                           UCS_STATUS_PTR(discard_status),
                                           ucp_ep_discard_lanes_callback,
                                           discard_arg);
        if (status != UCS_INPROGRESS) {
            --discard_arg->discard_counter;
        }
    }

    ucp_ep_discard_lanes_callback(NULL, UCS_OK, discard_arg);
}

int ucp_ep_failover_in_wireup(ucp_ep_h ucp_ep, ucp_lane_index_t lane)
{
    /* Sockaddr keeps its CM path. REMOTE_CONNECTED is the p2p handshake;
     * CONNECT_TO_IFACE is one-sided and can recover without it. */
    return ucp_ep_err_mode_eq(ucp_ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
           !(ucp_ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED) &&
           (ucp_ep_config(ucp_ep)->p2p_lanes != 0) &&
           (ucp_ep_get_cm_lane(ucp_ep) == UCP_NULL_LANE) &&
           (ucp_wireup_ep(ucp_ep_get_lane(ucp_ep, lane)) != NULL);
}

ucs_status_t
ucp_ep_set_failed(ucp_ep_h ucp_ep, ucp_lane_index_t lane, ucs_status_t status)
{
    UCS_STRING_BUFFER_ONSTACK(lane_info_strb, 64);
    ucp_ep_ext_t *ep_ext = ucp_ep->ext;
    ucs_log_level_t log_level;
    ucp_request_t *close_req;

    UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED(ucp_ep->worker);
    ucs_assert(UCS_STATUS_IS_ERR(status));
    ucs_assert(!ucs_async_is_from_async(&ucp_ep->worker->async));

    ucs_debug("ep %p: set_ep_failed status %s on lane[%d]=%p", ucp_ep,
              ucs_status_string(status), lane,
              (lane != UCP_NULL_LANE) ? ucp_ep_get_lane(ucp_ep, lane) : NULL);

    /* In case if this is a local failure we need to notify remote side */
    if (ucp_ep_is_cm_local_connected(ucp_ep)) {
        ucp_ep_cm_disconnect_cm_lane(ucp_ep);
    }

    /* set endpoint to failed to prevent wireup_ep switch */
    if (ucp_ep->flags & UCP_EP_FLAG_FAILED) {
        return UCS_OK;
    }

    ++ucp_ep->worker->counters.ep_failures;

    /* The EP is unrecoverable - discard ALL lanes, including those already
     * marked UCP_LANE_TYPE_FAILED. A held lane has no RX token here, so
     * cancel it instead of purging outstanding work. */
    ucp_ep_discard_lanes(ucp_ep, UCS_MASK(ucp_ep_num_lanes(ucp_ep)), status,
                         ucp_ep->cfg_index);
    ucp_stream_ep_cleanup(ucp_ep, status);

    if (ucp_ep->flags & UCP_EP_FLAG_USED) {
        if (ucp_ep->flags & UCP_EP_FLAG_CLOSED) {
            if (ucp_ep_close_req(ucp_ep) != NULL) {
                /* Promote close operation to CANCEL in case of transport error,
                 * since the disconnect event may never arrive. */
                close_req                        = ucp_ep_close_req(ucp_ep);
                close_req->send.flush.uct_flags |= UCT_FLUSH_FLAG_CANCEL;
                ucp_ep_local_disconnect_progress(close_req);
            }
            return UCS_OK;
        } else if (ep_ext->err_cb == NULL) {
            /* Print error if user requested error handling support but did not
               install a valid error handling callback */
            log_level = ucp_ep_config_err_handling_enabled(ucp_ep) ?
                    UCS_LOG_LEVEL_ERROR : UCS_LOG_LEVEL_DIAG;

            ucs_log(log_level,
                    UCP_EP_LANE_FMT ": error '%s' will not be handled"
                    " since no error callback is installed",
                    UCP_EP_LANE_ARG(ucp_ep, lane, &lane_info_strb),
                    ucs_status_string(status));
            return UCS_ERR_UNSUPPORTED;
        } else {
            ucp_ep_invoke_err_cb(ucp_ep, status);
            return UCS_OK;
        }
    } else if (ucp_ep->flags & (UCP_EP_FLAG_INTERNAL | UCP_EP_FLAG_CLOSED)) {
        /* No additional actions are required, this is already closed EP or
         * an internal one for sending WIREUP/EP_REMOVED message to a peer.
         * So, close operation was already scheduled, this EP will be deleted
         * after all lanes will be discarded successfully */
        ucs_debug("ep %p: detected peer failure on internal endpoint", ucp_ep);
        return UCS_OK;
    } else {
        ucs_debug("ep %p: destroy endpoint which is not exposed to a user due"
                  " to peer failure", ucp_ep);
        ucp_ep_disconnected(ucp_ep, 1);
        return UCS_OK;
    }
}

/* Return the first non-failed AM_BW lane in @a key, or UCP_NULL_LANE if
 * no such lane exists. Used after lane reconfiguration to (re-)promote
 * am_lane to the earliest available AM_BW lane, in case the currently
 * selected one was a post-failover fallback.
 * TODO: maybe we can reevaluate am_lane promotion logic better here. */
static ucp_lane_index_t
ucp_ep_config_key_find_am_lane(const ucp_ep_config_key_t *key)
{
    const ucp_lane_type_mask_t mask = UCS_BIT(UCP_LANE_TYPE_AM) |
                                      UCS_BIT(UCP_LANE_TYPE_FAILED);
    const ucp_ep_config_key_lane_t *lane;

    /* TODO: do not reconfigure am_lane if it is not failed but there is a room
     *       for optimization if faster lane has been recovered */
    if ((key->am_lane != UCP_NULL_LANE) &&
        !(key->lanes[key->am_lane].lane_types &
          UCS_BIT(UCP_LANE_TYPE_FAILED))) {
        return key->am_lane;
    }

    ucs_carray_for_each(lane, key->lanes, key->num_lanes) {
        if ((lane->lane_types & mask) == UCS_BIT(UCP_LANE_TYPE_AM)) {
            return lane - key->lanes;
        }
    }

    return UCP_NULL_LANE;
}

static ucs_status_t
ucp_ep_reconfig_internal(ucp_ep_h ep, ucp_lane_map_t failed_lanes)
{
    ucp_worker_h worker          = ep->worker;
    ucp_ep_config_key_t cfg_key  = ucp_ep_config(ep)->key;
    const unsigned ep_init_flags = (ep->flags & UCP_EP_FLAG_INTERNAL) ?
                                    UCP_EP_INIT_FLAG_INTERNAL : 0;
    int port_speed_changed       = 0;
    ucp_lane_index_t lane;
    ucp_worker_iface_t *wiface;
    ucp_worker_cfg_index_t new_cfg_index;
    ucs_status_t status;

    /* A posted operation may need replay after its lane is removed. */
    if (failed_lanes != 0) {
        ucp_ep_pending_rma_reqs_block_flush(ep, NULL);
    }

    for (lane = 0; lane < cfg_key.num_lanes; lane++) {
        if (failed_lanes & UCS_BIT(lane)) {
            ucs_assert(lane != UCP_NULL_LANE);
            cfg_key.lanes[lane].lane_types |= UCS_BIT(UCP_LANE_TYPE_FAILED);
            if (cfg_key.am_lane == lane) {
                cfg_key.am_lane = UCP_NULL_LANE;
            }
        }

        wiface = ucp_worker_iface(worker, cfg_key.lanes[lane].rsc_index);
        port_speed_changed |= (cfg_key.lanes[lane].port_speed !=
                               wiface->port_speed);
        cfg_key.lanes[lane].port_speed = wiface->port_speed;
    }

    if (cfg_key.am_lane == UCP_NULL_LANE) {
        cfg_key.am_lane = ucp_ep_config_key_find_am_lane(&cfg_key);
    }

    if ((cfg_key.am_lane == UCP_NULL_LANE) &&
        (ep->worker->context->config.features & UCP_FEATURE_AM)) {
        ucs_diag("ep %p: AM lane not found after reconfiguration with "
                 "failed lanes 0x%lx", ep, failed_lanes);
        return UCS_ERR_UNREACHABLE;
    }

    if (port_speed_changed) {
        ucs_assertv(!ucp_ep_config_is_equal(&cfg_key, &ucp_ep_config(ep)->key),
                    "ep %p: config is not updated on port speed change", ep);
        ucp_ep_config(ep)->proto_select.worker_epoch = worker->epoch;
    } else if (ucp_ep_config_is_equal(&cfg_key, &ucp_ep_config(ep)->key)) {
        goto out;
    }

    status = ucp_worker_get_ep_config(worker, &cfg_key, ep_init_flags,
                                      &new_cfg_index);
    if (status != UCS_OK) {
        return status;
    }

    ucp_ep_set_cfg_index(ep, new_cfg_index, 0);
out:
    return UCS_OK;
}

ucs_status_t
ucp_ep_lane_activate(ucp_ep_h ep, ucp_lane_index_t lane, uct_ep_h uct_ep)
{
    ucs_status_t status;

    if ((uct_ep == NULL) ||
        (ep->flags & (UCP_EP_FLAG_FAILED | UCP_EP_FLAG_CLOSED)) ||
        ucp_wireup_ep_test(uct_ep) || ucp_is_uct_ep_failed(uct_ep)) {
        return UCS_OK;
    }

    /* Legacy failover has no message confirming the peer's replacement QP.
     * Keep providers detached rather than probing an unconfirmed path. */
    if (ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
        (ucp_ep_config(ep)->key.dst_version <
         UCP_MIN_DST_VERSION_WIREUP_ADDR_TOKEN)) {
        return UCS_OK;
    }

    status = uct_ep_activate(uct_ep);
    if (status != UCS_OK) {
        ucs_diag("ep %p: lane %d activation failed: %s", ep, lane,
                 ucs_status_string(status));
    }

    return status;
}

ucs_status_t ucp_ep_reconfig_clear_failed_lanes(ucp_ep_h ep,
                                                ucp_lane_map_t lanes)
{
    ucp_worker_h worker             = ep->worker;
    ucp_ep_config_key_t cfg_key     = ucp_ep_config(ep)->key;
    const unsigned ep_init_flags    = (ep->flags & UCP_EP_FLAG_INTERNAL) ?
                                      UCP_EP_INIT_FLAG_INTERNAL : 0;
    const ucs_log_level_t log_level = UCS_LOG_LEVEL_DEBUG;
    ucp_worker_cfg_index_t old_cfg_index;
    ucp_worker_cfg_index_t new_cfg_index;
    ucp_lane_index_t lane;
    ucs_status_t status;
    ucs_string_buffer_t strb;

    ucs_debug("ep %p: recovery clearing FAILED states for lanes 0x%" PRIx64, ep,
              lanes);

    if (lanes == 0) {
        return UCS_OK;
    }

    ucs_assertv(ucs_test_all_flags(ucp_ep_get_failed_lanes(ep), lanes),
                "ep %p: lanes 0x%" PRIx64 " contains non-failed bits"
                " (failed=0x%" PRIx64 ")",
                ep, lanes, ucp_ep_get_failed_lanes(ep));
    ucs_for_each_bit(lane, lanes) {
        ucs_assert(lane < cfg_key.num_lanes);
        cfg_key.lanes[lane].lane_types &= ~UCS_BIT(UCP_LANE_TYPE_FAILED);
    }

    cfg_key.am_lane = ucp_ep_config_key_find_am_lane(&cfg_key);

    if (ucp_ep_config_is_equal(&cfg_key, &ucp_ep_config(ep)->key)) {
        return UCS_OK;
    }

    old_cfg_index = ep->cfg_index;
    status        = ucp_worker_get_ep_config(worker, &cfg_key, ep_init_flags,
                                             &new_cfg_index);
    if (status != UCS_OK) {
        return status;
    }

    /* Keep lanes FAILED until their transports have activated successfully. */
    ucs_for_each_bit(lane, lanes) {
        status = ucp_ep_lane_activate(ep, lane, ucp_ep_get_lane(ep, lane));
        if (status != UCS_OK) {
            return status;
        }
    }

    ucp_ep_set_cfg_index(ep, new_cfg_index, 1);

    ucs_debug("ep %p: cleared FAILED states for lanes 0x%" PRIx64
              " (cfg_index %u -> %u, am_lane=%d)",
              ep, (uint64_t)lanes, old_cfg_index, ep->cfg_index, ep->am_lane);
    if (ucs_log_is_enabled(log_level)) {
        ucs_string_buffer_init(&strb);
        ucp_proto_select_info(ep->worker, ep->cfg_index, UCP_WORKER_CFG_INDEX_NULL,
                              &ucp_ep_config(ep)->proto_select, 1, &strb);
        ucs_log(log_level, "%s", ucs_string_buffer_cstr(&strb));
        ucs_string_buffer_cleanup(&strb);
    }

    return UCS_OK;
}

/* Install an empty wireup proxy on the lane, replacing any failed-stub UCT
 * EP left by a preceding ucp_ep_failover_reconfig(). The inner UCT EP is
 * attached separately by ucp_ep_recovery_set_next_ep(). Returns
 * UCS_INPROGRESS when the previous proxy probe is still owned by UCT: the
 * lane keeps its failed stub and the install is retried by a later recovery
 * round or address exchange. */
static ucs_status_t
ucp_ep_recovery_install_wireup_ep(ucp_ep_h ep, ucp_lane_index_t lane)
{
    uct_ep_h old_uct_ep = ucp_ep_get_lane(ep, lane);
    uct_ep_h wireup_ep_uct;
    ucp_ep_recovery_probe_t *probe;
    ucs_status_t status;

    ucs_assert(old_uct_ep != NULL);
    if (ucp_wireup_ep_test(old_uct_ep)) {
        return UCS_OK;
    }

    if (!ucp_is_uct_ep_failed(old_uct_ep)) {
        /* The lane has been already recovered */
        return UCS_ERR_NO_PROGRESS;
    }

    if (ucp_ep_recovery_arg(ep) != NULL) {
        probe                  = &ucp_ep_recovery_arg(ep)->probe[lane];
        /* The new proxy must not accept a delayed REPLY/ACK for the
         * previous QP. The request ids are plain integers, so invalidate
         * them even while UCT still owns an in-flight probe completion. */
        probe->request_id      = 0;
        probe->peer_request_id = 0;
        if (probe->comp.count != 0) {
            return UCS_INPROGRESS;
        }
    }

    /* The stub wireup endpoint which is vailing for recovery should not block
     * worker flush. */
    status = ucp_wireup_ep_create(ep, 0, &wireup_ep_uct);
    if (status != UCS_OK) {
        return status;
    }

    ucs_trace("ep %p: recovery lane[%d] %p -> wireup_ep %p", ep, lane,
              old_uct_ep, wireup_ep_uct);
    ucp_ep_set_lane(ep, lane, wireup_ep_uct);
    uct_ep_destroy(old_uct_ep);
    if (ucp_ep_recovery_arg(ep) != NULL) {
        ucp_ep_recovery_reset_probe(&ucp_ep_recovery_arg(ep)->probe[lane]);
    }

    return UCS_OK;
}

/* Idempotently ensure the lane's wireup proxy has an inner transport EP. */
static ucs_status_t
ucp_ep_recovery_set_next_ep(ucp_ep_h ep, ucp_lane_index_t lane,
                            const ucp_address_entry_t *ae)
{
    const ucp_ep_config_key_t *cfg_key = &ucp_ep_config(ep)->key;
    const ucp_rsc_index_t rsc_index    = cfg_key->lanes[lane].rsc_index;
    const unsigned path_index          = cfg_key->lanes[lane].path_index;
    uct_ep_h proxy                     = ucp_ep_get_lane(ep, lane);
    ucp_wireup_ep_t *wireup_ep         = ucp_wireup_ep(proxy);
    uct_ep_h next_ep;
    ucs_status_t status;

    ucs_assertv(wireup_ep != NULL, "ep %p lane %d: expected wireup proxy",
                ep, lane);

    if (wireup_ep->super.uct_ep != NULL) {
        return UCS_OK;
    }

    if (ae == NULL) {
        ucs_assert(ucp_ep_is_lane_p2p(ep, lane));
        return ucp_wireup_ep_connect(proxy, 0, rsc_index, path_index, 0, NULL);
    }

    status = ucp_wireup_iface_ep_create(ucp_worker_iface(ep->worker, rsc_index),
                                        ae, path_index, &next_ep);
    if (status != UCS_OK) {
        return status;
    }

    ucp_wireup_ep_set_next_ep(proxy, next_ep, rsc_index);
    return UCS_OK;
}

/**
 * @brief Find a CONNECT_TO_IFACE address entry for the specified lane.
 *
 * Returns the reachable entry whose memory domain index and system device
 * match the lane's recorded destination, to keep the rebuilt lane bound to
 * the same peer device. Returns NULL if no such entry exists.
 */
static const ucp_address_entry_t *
ucp_ep_recovery_find_iface_addr(ucp_ep_h ep, ucp_lane_index_t lane,
                                const ucp_unpacked_address_t *remote_address)
{
    const ucp_ep_config_key_lane_t *cfg_lane =
            &ucp_ep_config(ep)->key.lanes[lane];
    const ucp_rsc_index_t rsc_index          = cfg_lane->rsc_index;
    const ucp_address_entry_t *ae;

    ucp_unpacked_address_for_each(ae, remote_address) {
        if ((ae->iface_addr != NULL) &&
            (ae->md_index == cfg_lane->dst_md_index) &&
            (ae->sys_dev  == cfg_lane->dst_sys_dev) &&
            ucp_wireup_is_reachable(ep, 0, rsc_index, ae, NULL, 0)) {
            return ae;
        }
    }

    return NULL;
}

/* Rebuild one CONNECT_TO_IFACE lane: find peer iface addr -> install empty
 * wireup proxy -> create fully-connected inner UCT EP and attach it -> mark
 * ready. */
static ucs_status_t
ucp_ep_recovery_rebuild_iface_lane(
        ucp_ep_h ep, ucp_lane_index_t lane,
        const ucp_unpacked_address_t *remote_address)
{
    const ucp_address_entry_t *ae;
    ucs_status_t status;

    if (ucp_ep_recovery_is_lane_connected(ep, lane)) {
        return UCS_OK;
    }

    ae = ucp_ep_recovery_find_iface_addr(ep, lane, remote_address);
    if (ae == NULL) {
        ucs_debug("ep %p: no remote iface address for lane %d", ep, lane);
        return UCS_ERR_UNREACHABLE;
    }

    status = ucp_ep_recovery_install_wireup_ep(ep, lane);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_ep_recovery_set_next_ep(ep, lane, ae);
    if (status != UCS_OK) {
        ucs_diag("ep %p: set_next_ep failed for recovery iface lane %d: %s",
                 ep, lane, ucs_status_string(status));
        return status;
    }

    ucp_wireup_update_flags(ep, UCS_BIT(lane),
                            UCP_WIREUP_EP_FLAG_READY |
                            UCP_WIREUP_EP_FLAG_REMOTE_CONNECTED);
    ucs_debug("ep %p: recovered iface-lane[%d] via rsc[%d]", ep, lane,
              ucp_ep_get_rsc_index(ep, lane));
    return UCS_OK;
}

static ucs_status_t
ucp_ep_recovery_create_aux(ucp_ep_h ep, ucp_lane_index_t lane,
                           const ucp_unpacked_address_t *remote_address,
                           uint64_t remote_dev_bitmap, uct_ep_h *aux_ep_p,
                           ucp_rsc_index_t *aux_rsc_index_p)
{
    ucp_worker_h worker      = ep->worker;
    ucp_context_h context    = worker->context;
    ucp_rsc_index_t lane_rsc = ucp_ep_get_rsc_index(ep, lane);
    unsigned ep_init_flags   =
            ucp_ep_err_mode_init_flags(ucp_ep_config(ep)->key.err_mode) |
            UCP_EP_INIT_RECOVERY;
    ucp_wireup_select_info_t select_info;
    const ucp_address_entry_t *peer_ae;
    ucp_worker_iface_t *wiface;
    uint64_t local_dev_bitmap;
    uct_ep_params_t uct_ep_params;
    ucs_status_t status;

    if (lane_rsc == UCP_NULL_RESOURCE) {
        return UCS_ERR_NO_RESOURCE;
    }

    local_dev_bitmap = UCS_BIT(context->tl_rscs[lane_rsc].dev_index);
    status = ucp_wireup_select_aux_transport(ep, ep_init_flags,
                                             ucp_tl_bitmap_max, remote_address,
                                             local_dev_bitmap, remote_dev_bitmap,
                                             &select_info);
    if (status != UCS_OK) {
        ucs_debug("ep %p lane %d: no aux transport for recovery: %s", ep, lane,
                  ucs_status_string(status));
        return status;
    }

    peer_ae = &remote_address->address_list[select_info.addr_index];
    wiface  = ucp_worker_iface(worker, select_info.rsc_index);

    uct_ep_params.field_mask        = UCT_EP_PARAM_FIELD_IFACE |
                                      UCT_EP_PARAM_FIELD_DEV_ADDR |
                                      UCT_EP_PARAM_FIELD_IFACE_ADDR |
                                      UCT_EP_PARAM_FIELD_IFACE_ADDR_LENGTH;
    uct_ep_params.iface             = wiface->iface;
    uct_ep_params.dev_addr          = peer_ae->dev_addr;
    uct_ep_params.iface_addr        = peer_ae->iface_addr;
    uct_ep_params.iface_addr_length = peer_ae->iface_addr_len;
    status = uct_ep_create(&uct_ep_params, aux_ep_p);
    if (status != UCS_OK) {
        ucs_debug("ep %p lane %d: aux ep_create rsc=%d failed: %s", ep, lane,
                  select_info.rsc_index, ucs_status_string(status));
        return status;
    }

    *aux_rsc_index_p = select_info.rsc_index;
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_ep_recovery_probe_status(const ucp_ep_recovery_probe_t *probe)
{
    if (ucs_unlikely(probe->comp.func == NULL)) {
        return UCS_ERR_UNREACHABLE;
    }

    if (probe->comp.count != 0) {
        ucs_assert(probe->comp.count == 1);
        return UCS_INPROGRESS;
    }

    return probe->comp.status;
}

static void ucp_ep_recovery_reset_probe(ucp_ep_recovery_probe_t *probe)
{
    ucs_assert(probe->comp.count == 0);
    probe->comp.func   = NULL;
    probe->comp.status = UCS_OK;
}

/* Low bit set: the ext slot holds a peer request id, not a pointer. */
#define UCP_EP_SLOT_PEER_ID_BIT ((uintptr_t)1)


static int ucp_ep_ext_recovery_is_peer_id(ucp_ep_recovery_arg_t *recovery_arg)
{
    return !!(((uintptr_t)recovery_arg) & UCP_EP_SLOT_PEER_ID_BIT);
}

ucp_ep_recovery_arg_t *ucp_ep_recovery_arg(ucp_ep_h ep)
{
    if (ucp_ep_has_cm_lane(ep) ||
        ucp_ep_ext_recovery_is_peer_id(ep->ext->recovery_arg)) {
        return NULL;
    }

    return ep->ext->recovery_arg;
}

ucp_request_t *ucp_ep_close_req(ucp_ep_h ep)
{
    return ucp_ep_has_cm_lane(ep) ? ep->ext->close_req : NULL;
}

static uint16_t ucp_ep_tf_seen_peer_id(ucp_ep_h ep)
{
    ucs_assert(!ucp_ep_has_cm_lane(ep));

    if (ep->ext->recovery_arg == NULL) {
        return 0;
    }

    if (ucp_ep_ext_recovery_is_peer_id(ep->ext->recovery_arg)) {
        return (uint16_t)(((uintptr_t)ep->ext->recovery_arg) >> 1);
    }

    return ep->ext->recovery_arg->seen_peer_id;
}

static void ucp_ep_tf_seen_peer_id_set(ucp_ep_h ep, uint16_t peer_id)
{
    ucp_ep_recovery_arg_t *arg;

    ucs_assert(!ucp_ep_has_cm_lane(ep));

    arg = ucp_ep_recovery_arg(ep);
    if (arg != NULL) {
        arg->seen_peer_id = peer_id;
        return;
    }

    if (peer_id == 0) {
        ep->ext->recovery_arg = NULL;
        return;
    }

    /* A bare id can share a pointer's alignment, so the low bit marks it. */
    ep->ext->recovery_arg = (ucp_ep_recovery_arg_t*)(((uintptr_t)peer_id << 1) |
                                                     UCP_EP_SLOT_PEER_ID_BIT);
}

static void ucp_ep_recovery_arg_free(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);
    uint16_t seen_peer_id;

    ucs_assert(arg != NULL);

    seen_peer_id = arg->seen_peer_id;
    ucp_ep_refcount_assert(ep, probe, ==, 0);
    ucp_wireup_tf_reply_discard(ep);
    ucp_ep_tf_cleanup(ep);
    ucs_free(arg);
    ep->ext->recovery_arg = NULL;
    ucp_ep_tf_seen_peer_id_set(ep, seen_peer_id);
}

static void ucp_ep_recovery_probe_complete(ucp_ep_h ep, ucs_status_t status)
{
    if ((status == UCS_OK) && (ucp_ep_recovery_arg(ep) != NULL)) {
        ucp_ep_recovery_arg(ep)->state = UCP_EP_RECOVERY_STATE_PROBE_OK;
    }
}

static void ucp_ep_recovery_probe_comp(uct_completion_t *self)
{
    ucp_ep_recovery_probe_t *probe = ucs_container_of(self,
                                                      ucp_ep_recovery_probe_t,
                                                      comp);
    ucp_ep_h ep = probe->ep;

    ucs_debug("ep %p: recovery probe lane %d done: %s", ep, probe->lane,
              ucs_status_string(self->status));
    ucp_ep_recovery_probe_complete(ep, self->status);
    ucp_ep_refcount_remove(ep, probe); /* may destroy the EP */
}

static ucs_status_t
ucp_ep_recovery_arm_probe(ucp_ep_h ep, ucp_lane_index_t lane, uct_ep_h aux_ep)
{
    ucp_ep_recovery_probe_t *probe = &ucp_ep_recovery_arg(ep)->probe[lane];
    ucs_status_t status;

    ucs_assert(aux_ep != NULL);
    ucs_assert(probe->comp.count == 0);

    probe->ep          = ep;
    probe->lane        = lane;
    probe->comp.func   = ucp_ep_recovery_probe_comp;
    probe->comp.count  = 1;
    probe->comp.status = UCS_OK;

    ucp_ep_refcount_add(ep, probe);
    status = uct_ep_check(aux_ep, 0, &probe->comp);
    if (status != UCS_INPROGRESS) {
        probe->comp.status = status;
        probe->comp.count  = 0;
        ucp_ep_recovery_probe_complete(ep, status);
        ucp_ep_refcount_remove(ep, probe);
    }

    return status;
}

void ucp_ep_recovery_lane_ready(ucp_ep_h ep, ucp_lane_index_t lane)
{
    ucp_wireup_ep_t *wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ep, lane));
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);

    if ((arg == NULL) ||
        (ucp_ep_recovery_probe_status(&arg->probe[lane]) != UCS_OK)) {
        return;
    }

    /* Keep the successful probe until the peer confirms its connection. */
    if ((wireup_ep != NULL) &&
        (wireup_ep->flags & UCP_WIREUP_EP_FLAG_LOCAL_CONNECTED) &&
        !(wireup_ep->flags & UCP_WIREUP_EP_FLAG_REMOTE_CONNECTED) &&
        (ucp_ep_config(ep)->key.dst_version >=
         UCP_MIN_DST_VERSION_WIREUP_ADDR_TOKEN)) {
        return;
    }

    /* Consumed here, including when this lane cannot become ready yet.
     * A stale success would skip arming the next probe. */
    ucp_ep_recovery_reset_probe(&arg->probe[lane]);

    /* A probe can finish after connect failed. That lane stays failed. */
    if ((wireup_ep == NULL) ||
        (wireup_ep->flags & UCP_WIREUP_EP_FLAG_READY)) {
        return;
    }

    if (!(wireup_ep->flags & UCP_WIREUP_EP_FLAG_LOCAL_CONNECTED)) {
        /* Not connected, so this success must not end the round. */
        if (arg->state == UCP_EP_RECOVERY_STATE_PROBE_OK) {
            arg->state = UCP_EP_RECOVERY_STATE_PROBING;
        }

        return;
    }

    ucp_wireup_ep_destroy_aux_ep(wireup_ep);

    ucp_wireup_update_flags(ep, UCS_BIT(lane),
                            UCP_WIREUP_EP_FLAG_READY |
                            UCP_WIREUP_EP_FLAG_REMOTE_CONNECTED);
    ucs_debug("ep %p: recovered p2p-lane[%d] via rsc[%d]", ep, lane,
              ucp_ep_get_rsc_index(ep, lane));
    /* Rebuild schedules this only when the probe already finished. An
     * asynchronous probe has to switch the proxy on after it completes. */
    ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                              ucp_wireup_eps_progress, ep);
    ucp_worker_signal_internal(ep->worker);
}

static ucs_status_t
ucp_ep_recovery_rebuild_p2p_lane(
        ucp_ep_h ep, ucp_lane_index_t lane,
        const ucp_unpacked_address_t *remote_address)
{
    const ucp_address_entry_t *address_entry;
    const ucp_address_entry_ep_addr_t *ep_entry;
    ucp_wireup_ep_t *wireup_ep;
    ucp_ep_recovery_probe_t *probe;
    ucp_ep_recovery_arg_t *arg;
    uct_ep_h aux_ep;
    ucp_rsc_index_t aux_rsc_index;
    ucp_lane_index_t remote_lane;
    unsigned retries_left;
    ucs_status_t status;

    if (ucp_ep_recovery_is_lane_connected(ep, lane)) {
        return UCS_OK;
    }

    if (ucp_ep_recovery_arg(ep) == NULL) {
        ucs_debug("ep %p: skip rebuild of p2p lane %d, recovery not active", ep,
                  lane);
        return UCS_ERR_CANCELED;
    }

    /* Symmetric assumption: the peer's lane index mirrors ours.
     * ucp_address_pack() with lanes2remote==NULL stamps the sender-side local
     * lane as the remote_lane tag in the ep_addr, so we look up by our own
     * lane index. */
    remote_lane = lane;
    status = ucp_wireup_find_remote_p2p_addr(ep, remote_lane, remote_address,
                                             &address_entry, &ep_entry);
    if (status != UCS_OK) {
        ucs_debug("ep %p: no remote ep_addr for p2p lane %d", ep, lane);
        return status;
    }

    wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ep, lane));
    if ((wireup_ep != NULL) &&
        (wireup_ep->flags & UCP_WIREUP_EP_FLAG_LOCAL_CONNECTED) &&
        !ucp_wireup_is_lane_connected(ep, lane, address_entry)) {
        /* The peer replaced its QP and this endpoint is connected to the
         * previous one; ucp_wireup_ep_connect_to_ep_v2() would skip
         * reconnecting it. Tear the lane down and let a later exchange
         * rebuild it against the new peer QP. */
        arg = ucp_ep_recovery_arg(ep);
        if (ucp_ep_recovery_probe_status(&arg->probe[lane]) != UCS_INPROGRESS) {
            ucp_wireup_ep_destroy_aux_ep(wireup_ep);
        }

        retries_left = arg->retries_left;
        status       = ucp_ep_failover_reconfig(ep, UCS_BIT(lane),
                                                UCS_ERR_CONNECTION_RESET);
        if (status == UCS_OK) {
            arg->retries_left = retries_left;
            arg->sent_lanes  &= ~UCS_BIT(lane);
            status            = ucp_ep_recovery_install_wireup_ep(ep, lane);
        }

        if ((status != UCS_OK) && (status != UCS_INPROGRESS)) {
            ucp_ep_set_lanes_failed_schedule(ep, 0, status);
            return status;
        }

        return UCS_INPROGRESS;
    }

    status = ucp_ep_recovery_install_wireup_ep(ep, lane);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_ep_recovery_set_next_ep(ep, lane, NULL);
    if (status != UCS_OK) {
        return status;
    }

    wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ep, lane));
    ucs_assert(wireup_ep != NULL);
    probe = &ucp_ep_recovery_arg(ep)->probe[lane];

    /* Connect with the address in hand. FAILED stays set until the probe
     * succeeds, including when that success is already known here. */
    status = ucp_ep_recovery_probe_status(probe);
    if (status != UCS_INPROGRESS) {
        if ((status == UCS_ERR_NO_RESOURCE) && (wireup_ep->aux_ep != NULL)) {
            ucp_ep_recovery_arm_probe(ep, lane, wireup_ep->aux_ep);
        } else if (status != UCS_OK) {
            ucp_wireup_ep_destroy_aux_ep(wireup_ep);
            status = ucp_ep_recovery_create_aux(
                    ep, lane, remote_address,
                    UCS_BIT(address_entry->dev_index), &aux_ep,
                    &aux_rsc_index);
            if (status != UCS_OK) {
                ucs_debug("ep %p: cannot create aux for p2p lane %d: %s", ep,
                          lane, ucs_status_string(status));
                return UCS_INPROGRESS;
            }

            ucp_wireup_ep_set_aux(wireup_ep, aux_ep, aux_rsc_index, 1);
            ucp_ep_recovery_arm_probe(ep, lane, aux_ep);
        }
    }

    status = ucp_wireup_ep_connect_to_ep_v2(ucp_ep_get_lane(ep, lane),
                                            address_entry, ep_entry);
    if (status != UCS_OK) {
        ucs_diag("ep %p: connect_to_ep_v2 failed for recovery p2p lane %d: %s",
                 ep, lane, ucs_status_string(status));
        /* The transport owns an in-flight completion. A finished probe is
         * dropped, and progress counts the round from PROBING. */
        if (ucp_ep_recovery_probe_status(probe) != UCS_INPROGRESS) {
            arg = ucp_ep_recovery_arg(ep);
            ucp_ep_recovery_reset_probe(probe);
            if ((arg->state == UCP_EP_RECOVERY_STATE_IDLE) ||
                (arg->state == UCP_EP_RECOVERY_STATE_PROBE_OK)) {
                arg->state = UCP_EP_RECOVERY_STATE_PROBING;
            }
        }

        return status;
    }

    if (ucp_ep_recovery_probe_status(probe) == UCS_OK) {
        ucp_ep_recovery_lane_ready(ep, lane);
        return UCS_OK;
    }

    return UCS_INPROGRESS;
}

/* For each lane in `lanes_to_rebuild`, bring its UCT resources back online.
 * Dispatches to the iface-connect or p2p helper based on lane type. Returns
 * the bitmap of lanes successfully rebuilt; lanes not in the returned bitmap
 * stay UCP_LANE_TYPE_FAILED and will be retried on a future recovery round. */
ucp_lane_map_t
ucp_ep_recovery_rebuild_lanes(ucp_ep_h ep, ucp_lane_map_t lanes_to_rebuild,
                              const ucp_unpacked_address_t *remote_address)
{
    ucp_lane_map_t rebuilt = 0;
    ucp_lane_index_t lane;
    ucs_status_t status;

    ucs_for_each_bit(lane, lanes_to_rebuild) {
        if (ucp_ep_is_lane_p2p(ep, lane)) {
            status = ucp_ep_recovery_rebuild_p2p_lane(ep, lane,
                                                      remote_address);
        } else {
            status = ucp_ep_recovery_rebuild_iface_lane(ep, lane,
                                                        remote_address);
        }

        if (status == UCS_OK) {
            rebuilt |= UCS_BIT(lane);
        }
    }

    return rebuilt;
}

/* Replace failed UCT stubs with wireup proxies for the given lane set and,
 * for p2p lanes, create their iface-only inner transport EP so that the
 * local ep_addr is available to ucp_address_pack() at REQUEST-send time.
 * Returns the bitmap of lanes that ended up with the full proxy state
 * required to appear in LANES_ADDR_REQUEST. Lanes that failed to reach
 * that state are excluded so they don't get packed (which would try to
 * read addresses from a half-built proxy). */
static ucp_lane_map_t
ucp_ep_recovery_prepare_lanes(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    ucp_lane_map_t lane_map            = 0;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lanes) {
        if (ucp_ep_recovery_install_wireup_ep(ep, lane) != UCS_OK) {
            continue;
        }

        /* For p2p lanes the ep_addr has to exist before we pack the
         * REQUEST (ucp_address_pack iterates p2p_lanes and calls
         * uct_ep_get_address on each). On failure the lane stays with an
         * empty proxy and is skipped from this round; the next recovery
         * round will retry. */
        if (ucp_ep_is_lane_p2p(ep, lane) &&
            (ucp_ep_recovery_set_next_ep(ep, lane, NULL) != UCS_OK)) {
            continue;
        }

        lane_map |= UCS_BIT(lane);
    }

    return lane_map;
}

/* Send a LANES_ADDR_REQUEST for @a lanes. Those lanes are recorded so a
 * later failure does not publish them again before recovery retries. */
static int ucp_ep_recovery_send_request(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    ucp_lane_map_t recovery_lanes;
    ucp_lane_index_t lane;
    ucp_ep_recovery_probe_t *probe;

    ucs_assert(ucp_ep_config(ep)->key.am_lane != UCP_NULL_LANE);

    recovery_lanes = ucp_ep_recovery_prepare_lanes(ep, lanes);
    if (recovery_lanes == 0) {
        ucs_diag("ep %p: no lanes to recover", ep);
        return 0;
    }

    ucp_ep_recovery_arg(ep)->sent_lanes |= recovery_lanes;
    ucs_debug("ep %p: sending recovery request, lanes=0x%" PRIx64
              " recovery=0x%" PRIx64,
              ep, (uint64_t)lanes, recovery_lanes);

    /* A request answers no other message, so requested_lane_map is empty.
     * 0 is the no-trailer sentinel on the wire. */
    if (++ep->ext->tf_request_id == 0) {
        ep->ext->tf_request_id = 1;
    }

    ucs_for_each_bit(lane, recovery_lanes) {
        probe               = &ucp_ep_recovery_arg(ep)->probe[lane];
        probe->request_id   = ep->ext->tf_request_id;
    }
    ucp_ep_tf_set_request_id(ep, recovery_lanes, ep->ext->tf_request_id);
    ucp_wireup_send_lanes_addr_msg(ep, UCP_WIREUP_MSG_LANES_ADDR_REQUEST, 0,
                                   recovery_lanes, 0, ep->ext->tf_request_id,
                                   NULL);
    return 1;
}

/* A failed lane is recovered once its UCT EP is a real transport EP or a
 * READY wireup proxy; then its FAILED bit can be cleared. */
static int ucp_ep_recovery_lane_is_ready(ucp_ep_h ep, ucp_lane_index_t lane)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);
    ucp_wireup_ep_t *wireup_ep;

    if (ucp_is_uct_ep_failed(uct_ep)) {
        return 0;
    }

    wireup_ep = ucp_wireup_ep(uct_ep);
    /* proxy already swapped for the real transport EP or it's ready for for that */
    return (wireup_ep == NULL) ||
           !!(wireup_ep->flags & UCP_WIREUP_EP_FLAG_READY);
}

static ucp_lane_map_t
ucp_ep_recovery_get_ready_lanes(ucp_ep_h ep, ucp_lane_map_t failed_lanes)
{
    ucp_lane_map_t ready_lanes = 0;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, failed_lanes) {
        if (ucp_ep_recovery_lane_is_ready(ep, lane)) {
            ready_lanes |= UCS_BIT(lane);
        }
    }

    return ready_lanes;
}

static ucp_lane_map_t
ucp_ep_recovery_get_ack_waiting_lanes(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);
    ucp_lane_map_t waiting     = 0;
    ucp_wireup_ep_t *wireup_ep;
    ucp_lane_index_t lane;

    if (arg == NULL) {
        return 0;
    }

    ucs_for_each_bit(lane, lanes) {
        wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ep, lane));
        if ((wireup_ep != NULL) &&
            (ucp_ep_recovery_probe_status(&arg->probe[lane]) == UCS_OK) &&
            (wireup_ep->flags & UCP_WIREUP_EP_FLAG_LOCAL_CONNECTED) &&
            !(wireup_ep->flags & UCP_WIREUP_EP_FLAG_REMOTE_CONNECTED)) {
            waiting |= UCS_BIT(lane);
        }
    }

    return waiting;
}

ucs_status_t ucp_ep_recovery_arm(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);
    ucp_worker_h worker        = ep->worker;
    ucp_context_h context      = worker->context;
    ucp_lane_index_t lane;
    uint16_t seen_peer_id;
    uct_ep_h uct_ep;

    ucs_assert(!(ep->flags & UCP_EP_FLAG_FAILED));

    if (ucp_ep_config(ep)->key.dst_version < UCP_MIN_DST_VERSION_EP_RECOVERY) {
        ucs_diag("ep: %p: recovery support requires UCX 1.%d or later, "
                 "remote peer version %u is not supported",
                 ep, UCP_MIN_DST_VERSION_EP_RECOVERY,
                 ucp_ep_config(ep)->key.dst_version);
        return UCS_OK;
    }

    if (arg == NULL) {
        /* Read the stashed peer id before this pointer replaces it. */
        seen_peer_id = ucp_ep_tf_seen_peer_id(ep);

        arg = ucs_calloc(1, sizeof(*arg), "ucp_ep_recovery_arg");
        if (arg == NULL) {
            ucs_error("ep %p: failed to allocate recovery argument", ep);
            return UCS_ERR_NO_MEMORY;
        }

        arg->seen_peer_id     = seen_peer_id;
        ep->ext->recovery_arg = arg;
        ucp_ep_tf_arg_init(arg);
    }

    ucs_for_each_bit(lane, ucp_ep_get_failed_lanes(ep)) {
        uct_ep = ucp_ep_get_lane(ep, lane);
        if ((uct_ep != NULL) && ucp_is_uct_ep_failed(uct_ep)) {
            arg->probe[lane].request_id      = 0;
            arg->probe[lane].peer_request_id = 0;
        }
    }

    /* A new failure publishes only the lanes that just failed. Lanes already
     * sent stay out of this round until recovery retries. */
    arg->retries_left = context->config.ext.recovery_retries;
    arg->state        = UCP_EP_RECOVERY_STATE_IDLE;
    arg->resend       = 0;
    return UCS_OK;
}

void ucp_ep_recovery_on_reply_received(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);

    if (arg == NULL) {
        return;
    }

    if (arg->state == UCP_EP_RECOVERY_STATE_WAIT_REPLY) {
        arg->state = UCP_EP_RECOVERY_STATE_PROBING;
    }
}

static ucp_lane_map_t ucp_ep_tf_held_lanes(ucp_ep_h ep)
{
    ucp_lane_map_t held = 0;
    ucp_lane_index_t lane;
    ucp_ep_lane_tf_t *tf;

    for (lane = 0; lane < UCP_MAX_LANES; ++lane) {
        tf = ucp_ep_tf_get(ep, lane);
        if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_HELD) ||
            (tf->uct_ep == NULL)) {
            continue;
        }

        held |= UCS_BIT(lane);
    }

    return held;
}

/* Caller fails the endpoint. One status and message for every such path. */
static ucs_status_t ucp_ep_report_no_alternative_path(ucp_ep_h ep)
{
    ucs_error("ep %p: no alternative path for recovery", ep);
    return UCS_ERR_ENDPOINT_TIMEOUT;
}

int ucp_ep_recovery_progress(ucp_ep_h ep)
{
    ucp_worker_h worker = ep->worker;
    int ret             = 0;
    int resend;
    ucp_lane_map_t failed, ready, held, recovered, lanes, waiting_ack;
    ucp_lane_index_t lane;
    ucp_wireup_ep_t *wireup_ep;
    ucp_ep_recovery_arg_t *arg;
    ucs_status_t status;

    UCS_ASYNC_BLOCK(&worker->async);

    if (ucp_ep_has_cm_lane(ep)) {
        goto done;
    }

    if (ep->flags & UCP_EP_FLAG_FAILED) {
        /* No RX token is coming. Cancel held lanes. Destroy completes
         * their outstanding operations. */
        ucp_ep_tf_cleanup(ep);
        ret = 1;
        goto done;
    }

    failed = ucp_ep_get_failed_lanes(ep);
    if ((failed != 0) && (ucp_ep_get_live_lanes(ep) == 0)) {
        /* Includes UCX_RECOVERY_RETRIES=inf. Keepalive can observe this
         * before the deferred failure runs. set_lanes_failed() cannot run
         * under the async lock held by this progress call. */
        status = ucp_ep_report_no_alternative_path(ep);
        ucp_ep_set_lanes_failed_schedule(ep, 0, status);
        ret = 1;
        goto done;
    }

    ucs_assert(ucp_ep_config(ep)->key.am_lane != UCP_NULL_LANE);

    if (failed == 0) {
        /* A peer request moves the transport endpoint to error and waits
         * for that completion before this lane is failed. Recovery stays
         * idle until the completion holds it. */
        arg = ucp_ep_recovery_arg(ep);
        ucs_assert((arg == NULL) || (arg->tf_reply != NULL));
        goto done;
    }

    /* TODO: recovery in the middle of p2p wireup is not recoverable,
     *       need to store address for that and implement re-try logic.
     *       LOCAL_CONNECTED is set after connect_local; REMOTE_CONNECTED
     *       is the completed p2p handshake. */
    if ((ucp_ep_config(ep)->p2p_lanes != 0) &&
        !(ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED)) {
        ucs_diag("ep %p: recovery in the middle of p2p wireup is not "
                 "recoverable, setting lanes failed", ep);
        ucp_ep_set_lanes_failed_schedule(ep, 0, UCS_ERR_ENDPOINT_TIMEOUT);
        ret = 1;
        goto done;
    }

    arg = ucp_ep_recovery_arg(ep);
    if (arg == NULL) {
        goto done;
    }

    ucs_assert(arg->retries_left > 0);

    /* The probe finished after connect. This lane can leave FAILED. */
    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        if (ucp_ep_recovery_probe_status(&arg->probe[lane]) == UCS_OK) {
            ucp_ep_recovery_lane_ready(ep, lane);
        }
    }

    /* A held transport endpoint is purged by the ACK. Clearing the lane now
     * would drop it with the recovery state. */
    ready     = ucp_ep_recovery_get_ready_lanes(ep, failed);
    held      = ucp_ep_tf_held_lanes(ep);
    recovered = ready & ~held;
    ucs_debug("ep %p: recovery failed=0x%" PRIx64 " ready=0x%" PRIx64
              " held=0x%" PRIx64,
              ep, (uint64_t)failed, (uint64_t)ready, (uint64_t)held);
    status    = ucp_ep_reconfig_clear_failed_lanes(ep, recovered);
    if (status != UCS_OK) {
        ucs_error("ep %p: failed to clear FAILED states for lanes 0x%" PRIx64,
                  ep, recovered);
        ucp_ep_set_lanes_failed_schedule(ep, 0, status);
        ret = 1;
        goto done;
    }

    failed &= ~recovered;
    arg->sent_lanes &= failed;
    if (failed == 0) {
        /* All failed lanes recovered - drop the retry state so a later
         * round (failed == 0) does not trip the recovery_arg == NULL
         * assertion. */
        ucp_ep_recovery_arg_free(ep);
        goto done;
    }

    if (arg->state == UCP_EP_RECOVERY_STATE_WAIT_REPLY) {
        /* No reply within a keepalive interval - count as a failed round.
         * The next idle round republishes the lanes already sent. */
        arg->state  = UCP_EP_RECOVERY_STATE_IDLE;
        arg->resend = 1;
        if (--arg->retries_left == 0) {
            goto exhausted;
        }

        ret = 1;
        goto done;
    }

    if ((arg->state == UCP_EP_RECOVERY_STATE_PROBING) ||
        (arg->state == UCP_EP_RECOVERY_STATE_PROBE_OK)) {
        for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
            status = ucp_ep_recovery_probe_status(&arg->probe[lane]);
            if (status == UCS_INPROGRESS) {
                ret = 1;
                goto done;
            }

            if (status != UCS_ERR_NO_RESOURCE) {
                continue;
            }

            wireup_ep = ucp_wireup_ep(ucp_ep_get_lane(ep, lane));
            if ((wireup_ep == NULL) || (wireup_ep->aux_ep == NULL)) {
                /* The lane failed again with this probe result pending; its
                 * replacement arms a new probe when it is rebuilt. */
                continue;
            }

            status = ucp_ep_recovery_arm_probe(ep, lane, wireup_ep->aux_ep);
            if ((status == UCS_INPROGRESS) || (status == UCS_ERR_NO_RESOURCE)) {
                ret = 1;
                goto done;
            }
        }

        if (arg->state == UCP_EP_RECOVERY_STATE_PROBE_OK) {
            /* Already connected. Another request would repeat the handshake
             * after the token was released. */
            arg->state = UCP_EP_RECOVERY_STATE_IDLE;
            ret        = 1;
            goto done;
        }

        arg->state  = UCP_EP_RECOVERY_STATE_IDLE;
        arg->resend = 1;
        if (--arg->retries_left == 0) {
            goto exhausted;
        }

        ret = 1;
        goto done;
    }

    /* Every remaining lane is rebuilt and is only waiting for the ACK.
     * Another request would republish it. */
    waiting_ack = ucp_ep_recovery_get_ack_waiting_lanes(ep, failed);
    if ((ucp_ep_recovery_get_ready_lanes(ep, failed) | waiting_ack) == failed) {
        if (--arg->retries_left == 0) {
            goto exhausted;
        }

        ret = 1;
        goto done;
    }

    ucs_assert(arg->state == UCP_EP_RECOVERY_STATE_IDLE);
    resend      = arg->resend;
    arg->resend = 0;
    /* A lane that never went out stays eligible. A resend also republishes
     * lanes whose previous request is still outstanding. */
    lanes       = failed & ~arg->sent_lanes;
    if (resend) {
        lanes |= failed & arg->sent_lanes;
    }

    /* A lane whose probe is in flight has the peer address already, and
     * recovers once the probe succeeds. Another request would make the
     * peer, which may already use the lane, replace its endpoint. */
    ucs_for_each_bit(lane, failed) {
        if (ucp_ep_recovery_probe_status(&arg->probe[lane]) == UCS_INPROGRESS) {
            lanes &= ~UCS_BIT(lane);
        }
    }

    lanes &= ~waiting_ack;

    if (lanes == 0) {
        /* Nothing new. The next round retries the lanes already sent. */
        arg->resend = 1;
        ret         = 1;
        goto done;
    }

    ucs_debug("ep %p: recovery round (retries_left=%u, failed=0x%" PRIx64
              " lanes=0x%" PRIx64 ")",
              ep, arg->retries_left, (uint64_t)failed, (uint64_t)lanes);

    arg->state = UCP_EP_RECOVERY_STATE_WAIT_REPLY;
    if (ucp_ep_recovery_send_request(ep, lanes)) {
        ret = 1;
    } else {
        /* Nothing was published. Let this keepalive round continue. */
        arg->state  = UCP_EP_RECOVERY_STATE_IDLE;
        arg->resend = resend;
        ret         = 0;
    }

    goto done;

exhausted:
    /* A fully failed endpoint is rejected above, before a retry is
     * counted. */
    ucs_assertv(ucp_ep_get_live_lanes(ep) != 0, "ep %p", ep);
    ucs_diag("ep %p: recovery retries exhausted, giving up on "
             "failed lanes 0x%" PRIx64,
             ep, (uint64_t)failed);
    ucp_ep_discard_lanes(ep, failed, UCS_ERR_ENDPOINT_TIMEOUT,
                         ep->cfg_index);
    ucp_ep_recovery_arg_free(ep);
    ret = 1;

done:
    UCS_ASYNC_UNBLOCK(&worker->async);
    return ret;
}

static ucp_ep_lane_tf_t *ucp_ep_tf_get(ucp_ep_h ep, ucp_lane_index_t lane)
{
    if (!ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) ||
        (ucp_ep_get_cm_lane(ep) != UCP_NULL_LANE) ||
        (ucp_ep_recovery_arg(ep) == NULL) || (lane >= UCP_MAX_LANES)) {
        return NULL;
    }

    return &ucp_ep_recovery_arg(ep)->tf[lane];
}

static int
ucp_ep_tf_tx_published(const ucp_ep_lane_tf_t *tf, uint32_t request_id)
{
    return (request_id != 0) &&
           ((tf->request_id == request_id) || (tf->peer_id == request_id));
}

static void ucp_ep_tf_set_request_id(ucp_ep_h ep, ucp_lane_map_t lanes,
                                     uint32_t request_id)
{
    ucp_ep_lane_tf_t *tf;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lanes) {
        tf = ucp_ep_tf_get(ep, lane);
        if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_HELD)) {
            continue;
        }

        tf->request_id = request_id;
    }
}

static int ucp_ep_tf_exchange_open(ucp_ep_h ep, ucp_lane_index_t lane)
{
    ucp_ep_lane_tf_t *tf = ucp_ep_tf_get(ep, lane);

    return (tf != NULL) &&
           ((tf->state == UCP_EP_TF_LANE_HELD) ||
            (tf->state == UCP_EP_TF_LANE_INVALIDATED));
}

static void ucp_ep_tf_note_ids(ucp_ep_lane_tf_t *tf, uint32_t request_id,
                                uint32_t peer_id)
{
    if ((tf->request_id == 0) && (request_id != 0)) {
        tf->request_id = request_id;
    }

    if (peer_id != 0) {
        tf->peer_id = peer_id;
    }
}

/* A lane can enter the token path only when a later hold would accept it.
 * Anything else stays on the software discard path. */
static int
ucp_ep_tf_lane_supported(ucp_ep_h ep, ucp_lane_index_t lane, uct_ep_h uct_ep)
{
    ucp_worker_iface_t *wiface;
    size_t tx_len;

    if (!ucp_context_is_token_failover(ep->worker->context) ||
        (ep->flags & UCP_EP_FLAG_FAILED) ||
        !ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) ||
        ucp_ep_has_cm_lane(ep) ||
        (ucp_ep_config(ep)->key.dst_version <
         UCP_MIN_DST_VERSION_WIREUP_ADDR_TOKEN) ||
        (ucp_ep_get_lane(ep, lane) != uct_ep)) {
        return 0;
    }

    wiface = ucp_worker_iface(ep->worker, ucp_ep_get_rsc_index(ep, lane));
    if ((wiface == NULL) ||
        !(wiface->attr_v2.field_mask & UCT_IFACE_ATTR_FIELD_TX_TOKEN_LENGTH) ||
        !(wiface->attr_v2.cap.flags & UCT_IFACE_FLAG_V2_QUERY_TOKEN)) {
        return 0;
    }

    /* The trailer stores one uint8_t length per lane. */
    tx_len = wiface->attr_v2.tx_token_length;
    return (tx_len > 0) && (tx_len <= UINT8_MAX);
}

/* 0 is unseen. A wrapped id stays newer until half the counter space. */
int ucp_ep_tf_peer_req_is_newer(uint16_t seen, uint16_t request_id)
{
    if (seen == 0) {
        return 1;
    }

    return (int16_t)(request_id - seen) > 0;
}

int ucp_ep_tf_accept_peer_req(ucp_ep_h ep, ucp_lane_map_t lanes,
                              uint32_t request_id)
{
    ucs_assert(!ucp_ep_has_cm_lane(ep));

    if ((request_id == 0) || (lanes == 0) ||
        !ucp_ep_tf_peer_req_is_newer(ucp_ep_tf_seen_peer_id(ep),
                                      (uint16_t)request_id)) {
        return 0;
    }

    ucp_ep_tf_seen_peer_id_set(ep, (uint16_t)request_id);
    return 1;
}

ucp_lane_map_t
ucp_ep_tf_invalidate_lanes(ucp_ep_h ep, ucp_lane_map_t lanes,
                           uint32_t request_id, uint32_t peer_id)
{
    int have_arg               = (ucp_ep_recovery_arg(ep) != NULL);
    ucp_lane_map_t invalidated = 0;
    ucp_lane_index_t lane;
    ucp_ep_lane_tf_t *tf;
    uct_ep_h uct_ep;
    ucs_status_t status;

    ucs_for_each_bit(lane, lanes) {
        tf = ucp_ep_tf_get(ep, lane);
        if ((tf != NULL) && (tf->state == UCP_EP_TF_LANE_HELD)) {
            if (peer_id != 0) {
                tf->peer_id = peer_id;
            }
            continue;
        }

        if ((tf != NULL) && (tf->state == UCP_EP_TF_LANE_INVALIDATED)) {
            ucp_ep_tf_note_ids(tf, request_id, peer_id);
            invalidated |= UCS_BIT(lane);
            continue;
        }

        uct_ep = ucp_ep_get_lane(ep, lane);
        if ((uct_ep == NULL) || ucp_is_uct_ep_failed(uct_ep) ||
            ucp_wireup_ep_test(uct_ep) ||
            !ucp_ep_tf_lane_supported(ep, lane, uct_ep)) {
            continue;
        }

        if (!have_arg) {
            status = ucp_ep_recovery_arm(ep);
            if ((status != UCS_OK) || (ucp_ep_recovery_arg(ep) == NULL)) {
                continue;
            }

            have_arg = 1;
        }

        tf = ucp_ep_tf_get(ep, lane);
        if (tf == NULL) {
            continue;
        }

        tf->state = UCP_EP_TF_LANE_INVALIDATED;
        ucp_ep_tf_note_ids(tf, request_id, peer_id);
        invalidated |= UCS_BIT(lane);
        ucs_debug("ep %p: invalidated lane %d uct_ep %p req 0x%x peer 0x%x", ep,
                  lane, uct_ep, tf->request_id, tf->peer_id);
    }

    return invalidated;
}

static int ucp_ep_tf_lane_can_invalidate(ucp_ep_h ep, ucp_lane_index_t lane)
{
    ucp_ep_lane_tf_t *tf = ucp_ep_tf_get(ep, lane);
    uct_ep_h uct_ep;

    if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_INVALIDATED) ||
        (tf->uct_ep != NULL)) {
        return 0;
    }

    uct_ep = ucp_ep_get_lane(ep, lane);
    return (uct_ep != NULL) && !ucp_is_uct_ep_failed(uct_ep) &&
           !ucp_wireup_ep_test(uct_ep);
}

/* Invalidated lanes whose transport endpoint can still move to error. */
ucp_lane_map_t ucp_ep_tf_lanes_to_invalidate(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    ucp_lane_map_t pending = 0;
    ucp_lane_index_t lane;

    ucs_for_each_bit(lane, lanes) {
        if (ucp_ep_tf_lane_can_invalidate(ep, lane)) {
            pending |= UCS_BIT(lane);
        }
    }

    return pending;
}

/* Move those transport endpoints to error. The completion records the range. */
ucp_lane_map_t ucp_ep_tf_invalidate_uct_eps(ucp_ep_h ep, ucp_lane_map_t lanes)
{
    uct_ep_invalidate_params_t params;
    ucp_lane_map_t armed = 0;
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;
    ucs_status_t status;

    params.field_mask = 0;
    ucs_for_each_bit(lane, lanes) {
        if (!ucp_ep_tf_lane_can_invalidate(ep, lane)) {
            continue;
        }

        uct_ep = ucp_ep_get_lane(ep, lane);
        status = uct_ep_invalidate(uct_ep, &params);
        ucs_debug("ep %p: lane %d invalidate uct_ep %p: %s", ep, lane, uct_ep,
                  ucs_status_string(status));
        if (status == UCS_OK) {
            armed |= UCS_BIT(lane);
        }
    }

    return armed;
}

uint8_t ucp_ep_tf_tx_len(ucp_ep_h ep, ucp_lane_index_t lane,
                         uint32_t request_id, const void **token_p)
{
    ucp_ep_lane_tf_t *tf = ucp_ep_tf_get(ep, lane);

    if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_HELD) ||
        (tf->tx_token == NULL) || (tf->tx_len == 0) ||
        !ucp_ep_tf_tx_published(tf, request_id)) {
        *token_p = NULL;
        return 0;
    }

    *token_p = tf->tx_token;
    return tf->tx_len;
}

ucs_status_t ucp_ep_tf_derive_rx(ucp_ep_h ep, ucp_lane_index_t lane,
                                 const void *tx_token, uint8_t tx_len,
                                 int require_open, void **rx_token_p,
                                 uint8_t *rx_len_p)
{
    ucp_worker_iface_t *wiface;
    uct_iface_attr_v2_t attr;
    ucs_status_t status;
    size_t rx_len;
    void *buf;

    *rx_token_p = NULL;
    *rx_len_p   = 0;

    /* The request path derives only while the lane is held or invalidated.
     * A reply resolves the transport endpoint from the TX token after that
     * record is released. */
    if (require_open && !ucp_ep_tf_exchange_open(ep, lane)) {
        return UCS_ERR_UNSUPPORTED;
    }

    wiface = ucp_worker_iface(ep->worker, ucp_ep_get_rsc_index(ep, lane));
    if ((tx_token == NULL) || (tx_len == 0) || (wiface == NULL) ||
        !(wiface->attr_v2.field_mask & UCT_IFACE_ATTR_FIELD_TX_TOKEN_LENGTH) ||
        !(wiface->attr_v2.field_mask & UCT_IFACE_ATTR_FIELD_RX_TOKEN_LENGTH) ||
        !(wiface->attr_v2.cap.flags & UCT_IFACE_FLAG_V2_QUERY_TOKEN) ||
        (wiface->attr_v2.tx_token_length != tx_len) ||
        (wiface->attr_v2.rx_token_length == 0) ||
        (wiface->attr_v2.rx_token_length > UINT8_MAX)) {
        return UCS_ERR_UNSUPPORTED;
    }

    rx_len = wiface->attr_v2.rx_token_length;
    buf    = ucs_malloc(rx_len, "ucp_tf_derived_rx");
    if (buf == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    memset(&attr, 0, sizeof(attr));
    attr.field_mask = UCT_IFACE_ATTR_FIELD_TX_TOKEN |
                      UCT_IFACE_ATTR_FIELD_RX_TOKEN;
    attr.tx_token   = tx_token;
    attr.rx_token   = buf;
    status          = uct_iface_query_v2(wiface->iface, &attr);
    if (status != UCS_OK) {
        ucs_free(buf);
        return status;
    }

    *rx_token_p = buf;
    *rx_len_p   = (uint8_t)rx_len;
    return UCS_OK;
}

void ucp_ep_tf_save_rx(ucp_ep_h ep, ucp_lane_index_t lane, uint32_t request_id,
                       int from_ack, const void *token, uint8_t len)
{
    ucp_ep_lane_tf_t *tf = ucp_ep_tf_get(ep, lane);
    ucp_worker_iface_t *wiface;
    uint32_t expect;
    void *buf;

    if ((tf == NULL) || !ucp_ep_tf_exchange_open(ep, lane) || (token == NULL) ||
        (len == 0)) {
        return;
    }

    expect = from_ack ? tf->peer_id : tf->request_id;
    if ((request_id == 0) || (request_id != expect)) {
        ucs_debug("ep %p: lane %d: rx token id 0x%x does not match 0x%x", ep,
                  lane, request_id, expect);
        return;
    }

    wiface = ucp_worker_iface(ep->worker, ucp_ep_get_rsc_index(ep, lane));
    if ((wiface == NULL) ||
        !(wiface->attr_v2.field_mask & UCT_IFACE_ATTR_FIELD_RX_TOKEN_LENGTH) ||
        (wiface->attr_v2.rx_token_length != len)) {
        ucs_debug("ep %p: lane %d: drop rx token of length %u", ep, lane, len);
        return;
    }

    buf = ucs_malloc(len, "ucp_tf_rx_token");
    if (buf == NULL) {
        ucs_error("ep %p: lane %d: failed to store rx token", ep, lane);
        return;
    }

    memcpy(buf, token, len);
    ucs_free(tf->rx_token);
    tf->rx_token = buf;
    tf->rx_len   = len;
    ucs_debug("ep %p: lane %d: stored rx token length %u request_id 0x%x", ep,
              lane, len, request_id);
}

static void ucp_ep_tf_arg_init(ucp_ep_recovery_arg_t *arg)
{
    ucp_lane_index_t lane;

    ucs_queue_head_init(&arg->tf_pending_q);
    for (lane = 0; lane < UCP_MAX_LANES; ++lane) {
        arg->tf[lane].deactivate_cfg_index = UCP_WORKER_CFG_INDEX_NULL;
        arg->tf[lane].state                = UCP_EP_TF_LANE_EMPTY;
    }
}

static void ucp_ep_tf_free_tokens(ucp_ep_lane_tf_t *tf)
{
    ucs_free(tf->tx_token);
    ucs_free(tf->rx_token);
    tf->tx_token = NULL;
    tf->rx_token = NULL;
    tf->tx_len   = 0;
    tf->rx_len   = 0;
}

static void ucp_ep_tf_lane_release(ucp_ep_h ep, ucp_ep_lane_tf_t *tf)
{
    if ((tf->uct_ep != NULL) || (tf->state != UCP_EP_TF_LANE_EMPTY)) {
        ucs_debug("ep %p: release uct_ep %p state %u req 0x%x peer 0x%x", ep,
                  tf->uct_ep, (unsigned)tf->state, tf->request_id, tf->peer_id);
    }

    tf->uct_ep     = NULL;
    tf->state      = UCP_EP_TF_LANE_EMPTY;
    tf->purged     = 0;
    tf->request_id = 0;
    tf->peer_id    = 0;
    ucp_ep_tf_free_tokens(tf);
    if (tf->deactivate_cfg_index != UCP_WORKER_CFG_INDEX_NULL) {
        ucp_ep_config_deactivate_worker_ifaces(ep->worker,
                                               tf->deactivate_cfg_index);
        tf->deactivate_cfg_index = UCP_WORKER_CFG_INDEX_NULL;
    }
}

static void
ucp_ep_tf_abort_pending(ucs_queue_head_t *pending_q, ucs_status_t status)
{
    uct_pending_req_t *uct_req;

    while (!ucs_queue_is_empty(pending_q)) {
        uct_req = ucs_queue_pull_elem_non_empty(pending_q, uct_pending_req_t,
                                                priv);
        ucp_ep_err_pending_purge(uct_req, UCS_STATUS_PTR(status));
    }
}

/* Nonzero if operations of a partly sent request are in flight. On a failover
 * endpoint, the protocols of several fragments count them in the completion of
 * the request, and the protocols of one fragment are never partly sent. */
static int ucp_ep_tf_req_in_flight(const ucp_request_t *req)
{
    return ucs_test_all_flags(req->flags,
                              UCP_REQUEST_FLAG_PROTO_SEND |
                              UCP_REQUEST_FLAG_PROTO_INITIALIZED) &&
           !ucp_datatype_iter_is_begin(&req->send.state.dt_iter) &&
           (req->send.state.uct_comp.count > 1);
}

/*
 * Send the requests from the pending queues of held lanes once no held lane has
 * outstanding operations left to purge, so they follow the operations which
 * the purge reposted on the live lanes: the failed lanes can take long to
 * recover, or never recover. A closed endpoint sends them too, since they were
 * issued before the close, and a failed endpoint cancels them.
 */
static void ucp_ep_tf_resume(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);
    ucs_queue_head_t replay_q;
    uct_pending_req_t *self;
    ucp_lane_index_t lane;
    ucp_request_t *req;

    if ((arg == NULL) || ucs_queue_is_empty(&arg->tf_pending_q)) {
        return;
    }

    ucs_for_each_bit(lane, ucp_ep_tf_held_lanes(ep)) {
        if (!arg->tf[lane].purged) {
            return;
        }
    }

    /* A request of several fragments counts its operations in flight in
     * uct_comp, plus one reference until it sends all of its data. A restart
     * would reset that count to 1 while operations are in flight, and their
     * completions would complete the restarted request too early. Instead,
     * the request drops its reference with an error: when its last operation
     * completes, the error restarts the request, or completes it on a failed
     * endpoint, as after a failed operation. */
    ucs_queue_head_init(&replay_q);
    ucs_queue_for_each_extract(self, &arg->tf_pending_q, priv, 1) {
        req = ucs_container_of(self, ucp_request_t, send.uct);
        if (ucp_ep_tf_req_in_flight(req)) {
            ucp_trace_req(req, "restarts after its operations in flight");
            ucp_invoke_uct_completion(&req->send.state.uct_comp,
                                      UCS_ERR_CANCELED);
        } else {
            ucs_queue_push(&replay_q, (ucs_queue_elem_t*)self->priv);
        }
    }

    if ((ep->flags & UCP_EP_FLAG_FAILED) ||
        !ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER)) {
        ucp_ep_tf_abort_pending(&replay_q, UCS_ERR_CANCELED);
    } else {
        ucp_wireup_replay_pending_requests(ep, &replay_q);
    }
}

static unsigned ucp_ep_tf_resume_progress(void *arg)
{
    ucp_ep_h ep         = arg;
    ucp_worker_h worker = ep->worker;

    UCS_ASYNC_BLOCK(&worker->async);
    ucp_ep_tf_resume(ep);
    UCS_ASYNC_UNBLOCK(&worker->async);
    return 1;
}

/* Complete an outstanding operation. Teardown must not allocate a repost. */
static void
ucp_ep_tf_outstanding_cancel_cb(const uct_ep_op_info_t *op_info, void *arg)
{
    ucs_status_t status = UCS_PTR_STATUS(arg);

    if ((status != UCS_OK) &&
        (op_info->field_mask & UCT_EP_OP_INFO_FIELD_COMP)) {
        ucp_invoke_uct_completion(op_info->comp, status);
    }
}

/* Repost owns the completion after a successful submit. */
static void
ucp_ep_tf_outstanding_purge_cb(const uct_ep_op_info_t *op_info, void *arg)
{
    ucs_status_t status;

    status = ucp_proto_repost_submit(arg, op_info);
    ucp_ep_tf_outstanding_cancel_cb(op_info, UCS_STATUS_PTR(status));
}

/* Resolve this lane's outstanding operations. Pending requests are appended
 * to the shared queue and drained after every held lane. Outstanding
 * operations are canceled. */
static void
ucp_ep_tf_purge_cancel(ucp_ep_h ep, ucp_lane_index_t lane, ucp_ep_lane_tf_t *tf)
{
    uct_ep_outstanding_purge_params_t params;
    ucs_status_t status;

    if (tf->uct_ep == NULL) {
        return;
    }

    ucs_debug("ep %p: lane %d: purging cancel on uct_ep %p", ep, lane,
              tf->uct_ep);
    uct_ep_pending_purge(tf->uct_ep, ucp_request_purge_enqueue_cb,
                         &ucp_ep_recovery_arg(ep)->tf_pending_q);
    /* The token purge already walked these outstanding operations. Another
     * walk is empty and the transport rejects it. */
    if (!tf->purged) {
        params.field_mask = UCT_EP_OUTSTANDING_FIELD_CB |
                            UCT_EP_OUTSTANDING_FIELD_ARG;
        params.cb         = ucp_ep_tf_outstanding_cancel_cb;
        params.arg        = UCS_STATUS_PTR(UCS_ERR_CANCELED);
        status            = uct_ep_outstanding_purge(tf->uct_ep, &params);
        if (status != UCS_OK) {
            ucs_error("ep %p: outstanding purge on lane %d failed: %s", ep,
                      lane, ucs_status_string(status));
        }
    }

    uct_ep_destroy(tf->uct_ep);
    tf->uct_ep = NULL;
}

static ucs_status_t
ucp_ep_tf_purge_lane(ucp_ep_h ep, ucp_lane_index_t lane, ucp_ep_lane_tf_t *tf)
{
    uct_ep_outstanding_purge_params_t params;
    ucs_status_t status;

    ucs_assert(tf->rx_token != NULL);

    params.field_mask = UCT_EP_OUTSTANDING_FIELD_CB |
                        UCT_EP_OUTSTANDING_FIELD_ARG |
                        UCT_EP_OUTSTANDING_FIELD_RX_TOKEN;
    params.cb         = ucp_ep_tf_outstanding_purge_cb;
    params.arg        = ep;
    params.rx_token   = tf->rx_token;

    status = uct_ep_outstanding_purge(tf->uct_ep, &params);
    if (status != UCS_OK) {
        ucs_error("ep %p: outstanding purge on lane %d failed: %s", ep, lane,
                  ucs_status_string(status));
    }

    return status;
}

void ucp_ep_tf_lanes_purge_outstanding(ucp_ep_h ep, ucp_lane_map_t lanes,
                                       uint32_t request_id, int from_ack,
                                       ucp_lane_map_t release_lanes)
{
    ucp_ep_recovery_arg_t *arg;
    ucp_ep_lane_tf_t *tf;
    ucp_lane_index_t lane;
    ucs_status_t status;
    uint32_t expect;

    ucs_for_each_bit(lane, lanes) {
        tf = ucp_ep_tf_get(ep, lane);
        if (tf == NULL) {
            ucs_trace("ep %p: lane %d skip purge, no tf", ep, lane);
            continue;
        }

        if ((tf->state != UCP_EP_TF_LANE_HELD) || (tf->uct_ep == NULL)) {
            ucs_trace("ep %p: lane %d skip purge state %u uct_ep %p rx %p", ep,
                      lane, (unsigned)tf->state, tf->uct_ep, tf->rx_token);
            continue;
        }

        expect = from_ack ? tf->peer_id : tf->request_id;
        if ((request_id == 0) || (request_id != expect)) {
            ucs_trace("ep %p: lane %d skip purge id 0x%x expect 0x%x"
                      " from_ack %d",
                      ep, lane, request_id, expect, from_ack);
            continue;
        }

        if (tf->purged) {
            ucs_trace("ep %p: lane %d already purged uct_ep %p", ep, lane,
                      tf->uct_ep);
        } else {
            /* A missing token can mean the query failed, not that the
             * transport endpoint is gone. Replaying every send would
             * duplicate operations the peer already completed. */
            if (tf->rx_token == NULL) {
                ucs_debug("ep %p: lane %d: no rx token, skip purge", ep, lane);
                continue;
            }

            ucs_debug("ep %p: lane %d: purging outstanding on uct_ep %p"
                      " rx token %p",
                      ep, lane, tf->uct_ep, tf->rx_token);
            status = ucp_ep_tf_purge_lane(ep, lane, tf);
            if (status != UCS_OK) {
                continue;
            }

            tf->purged = 1;
        }

        /* The ACK token is the transport endpoint's receive position.
         * Destroying the endpoint before that token is sent leaves the peer
         * held forever. */
        if (!(release_lanes & UCS_BIT(lane))) {
            ucs_debug("ep %p: lane %d keep uct_ep %p until the ACK token", ep,
                      lane, tf->uct_ep);
            continue;
        }

        uct_ep_destroy(tf->uct_ep);
        ucp_ep_tf_lane_release(ep, tf);
    }

    /* The wireup message handler can run on the async thread, which must not
     * send the requests of the user */
    arg = ucp_ep_recovery_arg(ep);
    if ((arg != NULL) && !ucs_queue_is_empty(&arg->tf_pending_q)) {
        ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                                  ucp_ep_tf_resume_progress, ep);
        ucp_worker_signal_internal(ep->worker);
    }
}

static void ucp_ep_tf_cleanup(ucp_ep_h ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ep);
    ucp_ep_lane_tf_t *tf;
    ucp_lane_index_t lane;

    if ((arg == NULL) || ucp_ep_has_cm_lane(ep)) {
        return;
    }

    for (lane = 0; lane < UCP_MAX_LANES; ++lane) {
        tf = &arg->tf[lane];
        if ((tf->uct_ep == NULL) && (tf->state == UCP_EP_TF_LANE_EMPTY)) {
            continue;
        }

        ucp_ep_tf_purge_cancel(ep, lane, tf);
        ucp_ep_tf_lane_release(ep, tf);
    }

    /* Every held lane is done, so pending requests can follow outstanding. */
    ucp_ep_tf_resume(ep);
}

static ucs_status_t
ucp_ep_tf_claim(ucp_ep_h ep, ucp_lane_index_t lane, uct_ep_h uct_ep)
{
    ucp_worker_iface_t *wiface;
    ucp_ep_lane_tf_t *tf;
    uct_ep_attr_t ep_attr;
    ucs_status_t status;
    size_t tx_len;
    void *buf;

    if (!ucp_ep_tf_lane_supported(ep, lane, uct_ep)) {
        return UCS_ERR_UNSUPPORTED;
    }

    wiface = ucp_worker_iface(ep->worker, ucp_ep_get_rsc_index(ep, lane));
    ucs_assert(wiface != NULL);
    tx_len = wiface->attr_v2.tx_token_length;

    buf = ucs_malloc(tx_len, "ucp_tf_tx_token");
    if (buf == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    memset(&ep_attr, 0, sizeof(ep_attr));
    ep_attr.field_mask = UCT_EP_ATTR_FIELD_TX_TOKEN;
    ep_attr.tx_token   = buf;
    status             = uct_ep_query(uct_ep, &ep_attr);
    if (status != UCS_OK) {
        ucs_free(buf);
        return status;
    }

    status = ucp_ep_recovery_arm(ep);
    if ((status != UCS_OK) || (ucp_ep_recovery_arg(ep) == NULL)) {
        ucs_free(buf);
        return (status != UCS_OK) ? status : UCS_ERR_UNSUPPORTED;
    }

    tf = &ucp_ep_recovery_arg(ep)->tf[lane];
    ucs_assert((tf->state == UCP_EP_TF_LANE_EMPTY) ||
               (tf->state == UCP_EP_TF_LANE_INVALIDATED));

    tf->uct_ep   = uct_ep;
    tf->tx_token = buf;
    tf->tx_len   = (uint8_t)tx_len;
    tf->state    = UCP_EP_TF_LANE_HELD;
    tf->purged   = 0;
    ucs_debug("ep %p: hold lane %d uct_ep %p tx_token_len %zu", ep, lane,
              uct_ep, tx_len);
    return UCS_OK;
}

static ucs_status_t ucp_ep_tf_detach(ucp_ep_h ep, ucp_lane_index_t lane)
{
    ucp_worker_cfg_index_t old_cfg_index = ep->cfg_index;
    ucp_ep_lane_tf_t *tf                 = ucp_ep_tf_get(ep, lane);
    ucs_status_t status;

    if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_HELD) ||
        (tf->uct_ep != ucp_ep_get_lane(ep, lane))) {
        return UCS_ERR_UNSUPPORTED;
    }

    status = ucp_ep_reconfig_internal(ep, UCS_BIT(lane));
    if (status != UCS_OK) {
        /* Last AM lane, or the new endpoint config could not be created.
         * Leave the UCT ep on the lane for software discard. */
        tf->uct_ep     = NULL;
        tf->state      = UCP_EP_TF_LANE_EMPTY;
        tf->purged     = 0;
        tf->request_id = 0;
        tf->peer_id    = 0;
        ucp_ep_tf_free_tokens(tf);
        return status;
    }

    if (old_cfg_index != ep->cfg_index) {
        ucp_ep_config_activate_worker_ifaces(ep->worker, ep->cfg_index);
        tf->deactivate_cfg_index = old_cfg_index;
    } else {
        tf->deactivate_cfg_index = UCP_WORKER_CFG_INDEX_NULL;
    }

    /* Keep pending requests off this endpoint. They are replayed after
     * outstanding operations of every held lane are resolved. */
    uct_ep_pending_purge(tf->uct_ep, ucp_request_purge_enqueue_cb,
                         &ucp_ep_recovery_arg(ep)->tf_pending_q);
    ucp_failed_tl_iface_get();
    ucp_ep_set_lane(ep, lane, &ucp_failed_tl_ep_discard_arg.failed_ep);
    ucs_debug("ep %p: detached lane %d uct_ep %p", ep, lane, tf->uct_ep);
    return UCS_OK;
}

ucs_status_t ucp_ep_tf_hold(ucp_ep_h ep, ucp_lane_index_t lane, uct_ep_h uct_ep)
{
    ucs_status_t status;

    status = ucp_ep_tf_claim(ep, lane, uct_ep);
    if (status != UCS_OK) {
        return status;
    }

    return ucp_ep_tf_detach(ep, lane);
}

int ucp_ep_tf_is_held(ucp_ep_h ep, ucp_lane_index_t lane, uct_ep_h uct_ep)
{
    ucp_ep_lane_tf_t *tf = ucp_ep_tf_get(ep, lane);

    return (tf != NULL) && (tf->state == UCP_EP_TF_LANE_HELD) &&
           (tf->uct_ep == uct_ep);
}

ucs_status_t
ucp_ep_failover_reconfig(ucp_ep_h ucp_ep, ucp_lane_map_t failed_lanes,
                         ucs_status_t discard_status)
{
    ucp_worker_cfg_index_t old_cfg_index = ucp_ep->cfg_index;
    ucs_status_t status;

    if (ucp_ep->flags & UCP_EP_FLAG_FAILED) {
        /* Already fully failed: do not reconfigure or re-arm recovery. */
        return UCS_ERR_ENDPOINT_TIMEOUT;
    }

    ucs_diag("ep %p: failover reconfig, failed_lanes 0x%lx", ucp_ep,
             failed_lanes);

    status = ucp_ep_reconfig_internal(ucp_ep, failed_lanes);
    if (status != UCS_OK) {
        ucs_assertv(ucp_ep->cfg_index == old_cfg_index,
                    "ep %p: cfg_index %u -> %u after reconfiguration error %s",
                    ucp_ep, old_cfg_index, ucp_ep->cfg_index,
                    ucs_status_string(status));
        /* No AM lane (or other reconfig failure): fail the whole EP so all
         * lanes are discarded and flush can complete. Do not arm recovery. */
        return status;
    }

    if (ucp_ep_get_live_lanes(ucp_ep) == 0) {
        /* Reconfig moved cfg_index and left the old configuration
         * referenced. Discard would set UCP_EP_FLAG_FAILED and skip the
         * user error callback. */
        ucp_ep_config_reactivate_worker_ifaces(ucp_ep->worker, old_cfg_index,
                                               ucp_ep->cfg_index);
        return ucp_ep_report_no_alternative_path(ucp_ep);
    }

    ucp_ep_discard_lanes(ucp_ep, failed_lanes, discard_status, old_cfg_index);
    return ucp_ep_recovery_arm(ucp_ep);
}

void ucp_ep_set_lanes_failed(ucp_ep_h ucp_ep, ucp_lane_map_t lanes,
                                     ucs_status_t status)
{
    const ucp_lane_index_t cm_lane = ucp_ep_get_cm_lane(ucp_ep);
    ucs_status_t reconfig_status;

    UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED(ucp_ep->worker);
    ucs_assert(UCS_STATUS_IS_ERR(status));
    ucs_assert(!ucs_async_is_from_async(&ucp_ep->worker->async));

    if (ucp_ep->flags & UCP_EP_FLAG_FAILED) {
        return;
    }

    if (ucp_ep_err_mode_eq(ucp_ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
        /* TODO refactor this to mark all lanes as failed */
        (lanes != 0) &&
         /* sockaddr is not supported for failover mode */
        cm_lane == UCP_NULL_LANE) {
        reconfig_status = ucp_ep_failover_reconfig(ucp_ep, lanes, status);
        if (reconfig_status == UCS_OK) {
            /* These lanes produce no error completion, so the parked
             * reply must not keep waiting for one. */
            ucp_wireup_tf_reply_lanes_failed(ucp_ep, lanes);
            return;
        }
    }

    /* Unrecoverable. A failed endpoint cannot send the parked reply. */
    ucp_wireup_tf_reply_discard(ucp_ep);
    ucp_ep_set_failed(ucp_ep,
                      ((cm_lane != UCP_NULL_LANE) &&
                       (lanes == UCS_BIT(cm_lane)) ?
                      cm_lane : UCP_NULL_LANE), status);
}

void ucp_ep_set_lanes_failed_schedule(ucp_ep_h ucp_ep, ucp_lane_map_t lanes,
                                      ucs_status_t status)
{
    ucp_worker_h worker = ucp_ep->worker;
    ucp_ep_set_lanes_failed_arg_t *set_ep_failed_arg;

    set_ep_failed_arg = ucs_malloc(sizeof(*set_ep_failed_arg),
                                   "set_ep_failed_arg");
    if (set_ep_failed_arg == NULL) {
        ucs_error("failed to allocate set_ep_failed argument");
        return;
    }

    set_ep_failed_arg->ucp_ep = ucp_ep;
    set_ep_failed_arg->lanes  = lanes;
    set_ep_failed_arg->status = status;

    UCS_ASYNC_BLOCK(&worker->async);
    ucs_callbackq_add_oneshot(&worker->uct->progress_q, ucp_ep,
                              ucp_ep_set_lanes_failed_progress, set_ep_failed_arg);
    UCS_ASYNC_UNBLOCK(&worker->async);

    /* If the worker supports the UCP_FEATURE_WAKEUP feature, signal the user so
     * that he can wake-up on this event */
    ucp_worker_signal_internal(worker);
}

typedef struct {
    ucp_ep_h         ep;
    ucp_lane_index_t lane;
} ucp_ep_tf_purge_arg_t;

static unsigned ucp_ep_tf_purge_held_progress(void *arg)
{
    ucp_ep_tf_purge_arg_t *purge_arg = arg;
    ucp_ep_h ep                      = purge_arg->ep;
    ucp_lane_index_t lane            = purge_arg->lane;
    ucp_worker_h worker              = ep->worker;
    ucp_ep_lane_tf_t *tf;
    ucs_status_t status;

    ucs_free(purge_arg);

    UCS_ASYNC_BLOCK(&worker->async);

    tf = ucp_ep_tf_get(ep, lane);
    if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_HELD) ||
        (tf->uct_ep == NULL) || (tf->rx_token == NULL) || tf->purged) {
        goto out;
    }

    status = ucp_ep_tf_purge_lane(ep, lane, tf);
    if (status != UCS_OK) {
        goto out;
    }

    uct_ep_destroy(tf->uct_ep);
    ucp_ep_tf_lane_release(ep, tf);
    ucp_ep_tf_resume(ep);

out:
    UCS_ASYNC_UNBLOCK(&worker->async);
    return 1;
}

static int
ucp_ep_tf_purge_remove_filter(const ucs_callbackq_elem_t *elem, void *arg)
{
    ucp_ep_tf_purge_arg_t *purge_arg = elem->arg;

    if (elem->cb == ucp_ep_tf_resume_progress) {
        return elem->arg == arg;
    }

    if ((elem->cb == ucp_ep_tf_purge_held_progress) && (purge_arg->ep == arg)) {
        ucs_free(purge_arg);
        return 1;
    }

    return 0;
}

void ucp_ep_tf_schedule_token_purge(ucp_ep_h ep, ucp_lane_index_t lane)
{
    ucp_ep_lane_tf_t *tf = ucp_ep_tf_get(ep, lane);
    ucp_ep_tf_purge_arg_t *purge_arg;

    if ((tf == NULL) || (tf->state != UCP_EP_TF_LANE_HELD) ||
        (tf->uct_ep == NULL) || (tf->rx_token == NULL) || tf->purged) {
        return;
    }

    purge_arg = ucs_malloc(sizeof(*purge_arg), "ucp_tf_purge_arg");
    if (purge_arg == NULL) {
        ucs_error("ep %p: failed to allocate token purge argument", ep);
        return;
    }

    purge_arg->ep   = ep;
    purge_arg->lane = lane;
    ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                              ucp_ep_tf_purge_held_progress, purge_arg);
    /* A worker in wait() does not run this callback until it is signaled. */
    ucp_worker_signal_internal(ep->worker);
}

void ucp_ep_cleanup_lanes(ucp_ep_h ep)
{
    uct_ep_h uct_eps[UCP_MAX_LANES] = { NULL };
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;

    if (ep->cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
        return;
    }

    ucs_debug("ep %p: cleanup lanes", ep);

    ucp_failed_tl_iface_init();

    ucp_ep_extract_failed_lanes(ep, UCS_MASK(ucp_ep_num_lanes(ep)),
                                &ucp_failed_tl_ep_discard_arg.failed_ep,
                                uct_eps);

    for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
        uct_ep = uct_eps[lane];
        if (uct_ep == NULL) {
            continue;
        }

        ucs_debug("ep %p: pending & destroy uct_ep[%d]=%p", ep, lane, uct_ep);
        uct_ep_pending_purge(uct_ep, ucp_destroyed_ep_pending_purge, ep);
        ucp_ep_unprogress_uct_ep(ep, uct_ep, ucp_ep_get_rsc_index(ep, lane));
        uct_ep_destroy(uct_ep);
    }

    ucp_ep_config_deactivate_worker_ifaces(ep->worker, ep->cfg_index);
}

void ucp_ep_disconnected(ucp_ep_h ep, int force)
{
    ucp_worker_h worker = ep->worker;

    UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED(worker);

    ucp_ep_cm_slow_cbq_cleanup(ep);

    ucp_stream_ep_cleanup(ep, UCS_ERR_CANCELED);
    ucp_am_ep_cleanup(ep);

    ucp_ep_update_flags(ep, 0, UCP_EP_FLAG_USED);

    if ((ep->flags & (UCP_EP_FLAG_CONNECT_REQ_QUEUED |
                      UCP_EP_FLAG_REMOTE_CONNECTED)) && !force) {
        /* Endpoints which have remote connection are destroyed only when the
         * worker is destroyed, to enable remote endpoints keep sending
         * TODO negotiate disconnect.
         */
        ucs_trace("not destroying ep %p because of connection from remote", ep);
        return;
    }

    ucp_ep_match_remove_ep(worker, ep);
    ucp_ep_destroy_internal(ep);
}

unsigned ucp_ep_local_disconnect_progress(void *arg)
{
    ucp_request_t *req         = arg;
    ucp_ep_h ep                = req->send.ep;
    ucs_async_context_t *async = &ep->worker->async; /* ep becomes invalid */

    ucs_assert(!(req->flags & UCP_REQUEST_FLAG_COMPLETED));

    UCS_ASYNC_BLOCK(async);
    ucs_debug("ep %p: disconnected with request %p, %s", ep, req,
              ucs_status_string(req->status));
    ucp_ep_disconnected(ep, req->send.flush.uct_flags & UCT_FLUSH_FLAG_CANCEL);
    UCS_ASYNC_UNBLOCK(async);

    /* Complete send request from here, to avoid releasing the request while
     * slow-path element is still pending */
    ucp_request_complete_send(req, req->status);

    return 0;
}

static void ucp_ep_set_close_request(ucp_ep_h ep, ucp_request_t *request,
                                     const char *debug_msg)
{
    ucs_assertv(ep->ext->close_req == NULL, "ep=%p: close_req=%p", ep,
                ep->ext->close_req);
    ucs_trace("ep %p: setting close request %p, %s", ep, request, debug_msg);
    ep->ext->close_req = request;
}

void ucp_ep_register_disconnect_progress(ucp_request_t *req)
{
    ucp_ep_h ep = req->send.ep;

    /* If a flush is completed from a pending/completion callback, we need to
     * schedule slow-path callback to release the endpoint later, since a UCT
     * endpoint cannot be released from pending/completion callback context.
     */
    ucs_trace("adding slow-path callback to destroy ep %p", ep);
    ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                              ucp_ep_local_disconnect_progress, req);
}

static void ucp_ep_close_flushed_callback(ucp_request_t *req)
{
    ucp_ep_h ep                = req->send.ep;
    ucs_async_context_t *async = &ep->worker->async;

    /* in case of force close, schedule ucp_ep_local_disconnect_progress to
     * destroy the ep and all its lanes */
    if (req->send.flush.uct_flags & UCT_FLUSH_FLAG_CANCEL) {
        goto out;
    }

    UCS_ASYNC_BLOCK(async);

    ucs_debug("ep %p: flags 0x%x close flushed callback for request %p", ep,
              ep->flags, req);

    if (ucp_ep_is_cm_local_connected(ep)) {
        /* Now, when close flush is completed and we are still locally connected,
         * we have to notify remote side */
        ucp_ep_cm_disconnect_cm_lane(ep);
        if (ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED) {
            /* Wait disconnect notification from remote side to complete this
             * request */
            ucp_ep_set_close_request(ep, req, "close flushed callback");
            UCS_ASYNC_UNBLOCK(async);
            return;
        }
    }
    UCS_ASYNC_UNBLOCK(async);

out:
    ucp_ep_register_disconnect_progress(req);
}

ucs_status_ptr_t ucp_ep_close_nb(ucp_ep_h ep, unsigned mode)
{
    const ucp_request_param_t param = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS,
        .flags        = (mode == UCP_EP_CLOSE_MODE_FORCE) ?
                        UCP_EP_CLOSE_FLAG_FORCE : 0
    };

    return ucp_ep_close_nbx(ep, &param);
}

void ucp_ep_close_force(ucp_ep_h ep)
{
    /* Discard all lanes before destroying the endpoint: the lanes become
     * failed, so the requests canceled from their pending queues are completed
     * and not restarted on a failover endpoint */
    ucp_ep_discard_lanes(ep, UCS_MASK(ucp_ep_num_lanes(ep)), UCS_ERR_CANCELED,
                         ep->cfg_index);
    ucp_ep_disconnected(ep, 1);
}

ucs_status_ptr_t ucp_ep_close_nbx(ucp_ep_h ep, const ucp_request_param_t *param)
{
    ucp_worker_h  worker = ep->worker;
    void          *request = NULL;
    ucp_request_t *close_req;

    if ((ucp_request_param_flags(param) & UCP_EP_CLOSE_FLAG_FORCE) &&
        !ucp_ep_config_err_handling_enabled(ep)) {
        return UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
    }

    UCS_ASYNC_BLOCK(&worker->async);

    ucs_debug("ep %p flags 0x%x cfg_index %d: close_nbx(flags=0x%x)", ep,
              ep->flags, ep->cfg_index, ucp_request_param_flags(param));

    if (ep->flags & UCP_EP_FLAG_CLOSED) {
        ucs_error("ep %p has already been closed", ep);
        request = UCS_STATUS_PTR(UCS_ERR_NOT_CONNECTED);
        goto out;
    }

    ucp_ep_update_flags(ep, UCP_EP_FLAG_CLOSED, 0);

    if (ucp_request_param_flags(param) & UCP_EP_CLOSE_FLAG_FORCE) {
        ucp_ep_close_force(ep);
    } else {
        /* Drain even a flush that is waiting for its resume callback. */
        ucp_ep_pending_rma_reqs_block_flush(ep, NULL);
        request = ucp_ep_flush_internal(ep, 0, param, NULL,
                                        ucp_ep_close_flushed_callback, "close",
                                        UCT_FLUSH_FLAG_LOCAL);
        if (!UCS_PTR_IS_PTR(request)) {
            if (ucp_ep_is_cm_local_connected(ep)) {
                /* lanes already flushed, start disconnect on CM lane */
                ucp_ep_cm_disconnect_cm_lane(ep);
                close_req = ucp_ep_cm_close_request_get(ep, param);
                if (close_req != NULL) {
                    request = close_req + 1;
                    ucp_ep_set_close_request(ep, close_req, "close");
                } else {
                    request = UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
                }
            } else {
                ucp_ep_disconnected(ep, 0);
            }
        }
    }

    ++worker->counters.ep_closures;

out:
    UCS_ASYNC_UNBLOCK(&worker->async);
    return request;
}

ucs_status_ptr_t ucp_disconnect_nb(ucp_ep_h ep)
{
    return ucp_ep_close_nb(ep, UCP_EP_CLOSE_MODE_FLUSH);
}

void ucp_ep_destroy(ucp_ep_h ep)
{
    ucp_worker_h worker = ep->worker;
    ucs_status_ptr_t *request;
    ucs_status_t status;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);
    request = ucp_disconnect_nb(ep);
    if (request == NULL) {
        goto out;
    } else if (UCS_PTR_IS_ERR(request)) {
        ucs_warn("disconnect failed: %s",
                 ucs_status_string(UCS_PTR_STATUS(request)));
        goto out;
    } else {
        do {
            ucp_worker_progress(worker);
            status = ucp_request_check_status(request);
        } while (status == UCS_INPROGRESS);
        ucs_debug("ep_close request %p completed with status %s", request,
                  ucs_status_string(status));
        ucp_request_release(request);
    }

out:
    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);
    return;
}

ucp_lane_index_t ucp_ep_lookup_lane(ucp_ep_h ucp_ep, uct_ep_h uct_ep)
{
    ucp_ep_recovery_arg_t *arg = ucp_ep_recovery_arg(ucp_ep);
    ucp_lane_index_t lane;

    for (lane = 0; lane < ucp_ep_num_lanes(ucp_ep); ++lane) {
        if ((uct_ep == ucp_ep_get_lane(ucp_ep, lane)) ||
            ucp_wireup_ep_is_owner(ucp_ep_get_lane(ucp_ep, lane), uct_ep)) {
            return lane;
        }

        if ((ucp_ep_config(ucp_ep)->key.lanes[lane].lane_types &
             UCS_BIT(UCP_LANE_TYPE_FAILED)) &&
            (arg != NULL) && (arg->tf[lane].uct_ep == uct_ep)) {
            ucs_debug("ep %p: lookup held lane %d for uct_ep %p", ucp_ep, lane,
                      uct_ep);
            return lane;
        }
    }

    return UCP_NULL_LANE;
}

static int ucp_ep_lane_is_dst_index_match(ucp_rsc_index_t dst_index1,
                                          ucp_rsc_index_t dst_index2)
{
    return (dst_index1 == UCP_NULL_RESOURCE) ||
           (dst_index2 == UCP_NULL_RESOURCE) || (dst_index1 == dst_index2);
}

int ucp_ep_config_lane_is_peer_match(const ucp_ep_config_key_t *key1,
                                     ucp_lane_index_t lane1,
                                     const ucp_ep_config_key_t *key2,
                                     ucp_lane_index_t lane2)
{
    const ucp_ep_config_key_lane_t *config_lane1 = &key1->lanes[lane1];
    const ucp_ep_config_key_lane_t *config_lane2 = &key2->lanes[lane2];

    return (config_lane1->rsc_index == config_lane2->rsc_index) &&
           (config_lane1->path_index == config_lane2->path_index) &&
           ucp_ep_lane_is_dst_index_match(config_lane1->dst_md_index,
                                          config_lane2->dst_md_index);
}

ucp_lane_index_t
ucp_ep_config_find_match_lane(const ucp_ep_config_key_t *old_key,
                              ucp_lane_index_t old_lane,
                              const ucp_ep_config_key_t *new_key)
{
    ucp_lane_index_t new_lane;

    for (new_lane = 0; new_lane < new_key->num_lanes; ++new_lane) {
        if (ucp_ep_config_lane_is_peer_match(old_key, old_lane, new_key,
                                             new_lane)) {
            return new_lane;
        }
    }

    return UCP_NULL_LANE;
}

static ucp_lane_index_t ucp_ep_config_find_reusable_lane(
        const ucp_ep_config_key_t *old_key, const ucp_ep_config_key_t *new_key,
        ucp_ep_h ep, const ucp_unpacked_address_t *remote_address,
        const unsigned *addr_indices, ucp_lane_index_t old_lane)
{
    ucp_context_h context     = ep->worker->context;
    ucp_rsc_index_t rsc_index = old_key->lanes[old_lane].rsc_index;
    ucp_lane_index_t new_lane;
    unsigned addr_index;
    const ucp_address_entry_t *ae;

    if (old_lane == old_key->cm_lane) {
        return new_key->cm_lane;
    }

    new_lane = ucp_ep_config_find_match_lane(old_key, old_lane, new_key);
    if (new_lane == UCP_NULL_LANE) {
        /* No matching lane was found */
        return UCP_NULL_LANE;
    }

    /* Return matching lane in case it is not connected yet */
    if (!ucp_ep_is_local_connected(ep)) {
        return new_lane;
    }

    addr_index = addr_indices[new_lane];
    ae         = &remote_address->address_list[addr_index];

    /* Verify both lane and address have the same transport */
    ucs_assertv_always(context->tl_rscs[rsc_index].tl_name_csum ==
                               ae->tl_name_csum,
                       "lane=%u address=%u",
                       context->tl_rscs[rsc_index].tl_name_csum,
                       ae->tl_name_csum);

    return ucp_wireup_is_lane_connected(ep, old_lane, ae) ? new_lane :
                                                            UCP_NULL_LANE;
}

/* Go through the first configuration and check if the lanes selected
 * for this configuration could be used for the second configuration */
void ucp_ep_config_lanes_intersect(const ucp_ep_config_key_t *old_key,
                                   const ucp_ep_config_key_t *new_key,
                                   const ucp_ep_h ep,
                                   const ucp_unpacked_address_t *remote_address,
                                   const unsigned *addr_indices,
                                   ucp_lane_index_t *lane_map)
{
    ucp_lane_index_t old_lane;

    for (old_lane = 0; old_lane < old_key->num_lanes; ++old_lane) {
        lane_map[old_lane] = ucp_ep_config_find_reusable_lane(
                old_key, new_key, ep, remote_address, addr_indices, old_lane);
    }
}

int ucp_ep_config_lane_is_equal(const ucp_ep_config_key_t *key1,
                                const ucp_ep_config_key_t *key2,
                                ucp_lane_index_t lane)
{
    const ucp_ep_config_key_lane_t *config_lane1 = &key1->lanes[lane];
    const ucp_ep_config_key_lane_t *config_lane2 = &key2->lanes[lane];

    return (config_lane1->rsc_index == config_lane2->rsc_index) &&
           (config_lane1->path_index == config_lane2->path_index) &&
           (config_lane1->dst_md_index == config_lane2->dst_md_index) &&
           (config_lane1->dst_sys_dev == config_lane2->dst_sys_dev) &&
           (config_lane1->lane_types == config_lane2->lane_types) &&
           (config_lane1->port_speed == config_lane2->port_speed) &&
           (config_lane1->seg_size == config_lane2->seg_size);
}

static int ucp_ep_config_lanes_layout_is_equal(const ucp_ep_config_key_t *key1,
                                               const ucp_ep_config_key_t *key2)
{
    ucp_lane_index_t lane;

    if ((key1->num_lanes != key2->num_lanes) ||
        memcmp(key1->rma_lanes, key2->rma_lanes, sizeof(key1->rma_lanes)) ||
        memcmp(key1->am_bw_lanes, key2->am_bw_lanes,
               sizeof(key1->am_bw_lanes)) ||
        memcmp(key1->rma_bw_lanes, key2->rma_bw_lanes,
               sizeof(key1->rma_bw_lanes)) ||
        memcmp(key1->amo_lanes, key2->amo_lanes, sizeof(key1->amo_lanes)) ||
        (key1->am_lane != key2->am_lane) ||
        (key1->tag_lane != key2->tag_lane) ||
        (key1->wireup_msg_lane != key2->wireup_msg_lane) ||
        (key1->cm_lane != key2->cm_lane) ||
        (key1->keepalive_lane != key2->keepalive_lane) ||
        (key1->rkey_ptr_lane != key2->rkey_ptr_lane)) {
        return 0;
    }

    for (lane = 0; lane < key1->num_lanes; ++lane) {
        if (!ucp_ep_config_lane_is_equal(key1, key2, lane)) {
            return 0;
        }
    }

    return 1;
}

int ucp_ep_config_is_equal(const ucp_ep_config_key_t *key1,
                           const ucp_ep_config_key_t *key2)
{
    int i;

    if (!ucp_ep_config_lanes_layout_is_equal(key1, key2)) {
        return 0;
    }

    if ((key1->rma_bw_md_map != key2->rma_bw_md_map) ||
        (key1->rma_md_map != key2->rma_md_map) ||
        (key1->reachable_md_map != key2->reachable_md_map) ||
        (key1->err_mode != key2->err_mode) ||
        (key1->flags != key2->flags) ||
        (key1->dst_version != key2->dst_version)) {
        return 0;
    }

    for (i = 0; i < ucs_popcount(key1->reachable_md_map); ++i) {
        if (key1->dst_md_cmpts[i] != key2->dst_md_cmpts[i]) {
            return 0;
        }
    }

    return 1;
}

void ucp_ep_config_name(ucp_worker_h worker, ucp_worker_cfg_index_t cfg_index,
                        ucs_string_buffer_t *strb)
{
    ucp_context_h context          = worker->context;
    const ucp_ep_config_key_t *key = &ucs_array_elem(&worker->ep_config,
                                                     cfg_index).key;

    if (!ucs_string_is_empty(context->name)) {
        ucs_string_buffer_appendf(strb, "%s ", context->name);
    }

    if (key->flags & UCP_EP_CONFIG_KEY_FLAG_SELF) {
        ucs_string_buffer_appendf(strb, "self ");
    } else if (key->flags & UCP_EP_CONFIG_KEY_FLAG_INTRA_NODE) {
        ucs_string_buffer_appendf(strb, "intra-node ");
    } else {
        ucs_string_buffer_appendf(strb, "inter-node ");
    }

    ucs_string_buffer_appendf(strb, "cfg#%d", cfg_index);
}

static ucs_status_t ucp_ep_config_calc_params(ucp_worker_h worker,
                                              const ucp_ep_config_t *config,
                                              const ucp_lane_index_t *lanes,
                                              ucp_ep_thresh_params_t *params,
                                              int eager)
{
    ucp_context_h context                = worker->context;
    uint8_t num_paths[UCP_MAX_RESOURCES] = {};
    ucp_md_map_t md_map                  = 0;
    ucp_lane_index_t lane;
    ucp_rsc_index_t rsc_index;
    ucp_md_index_t md_index;
    uct_md_attr_v2_t *md_attr;
    uct_iface_attr_t *iface_attr;
    ucp_worker_iface_t *wiface;
    uct_perf_attr_t perf_attr;
    ucs_status_t status;
    double bw;
    int i;

    memset(params, 0, sizeof(*params));

    for (i = 0; (i < UCP_MAX_LANES) && (lanes[i] != UCP_NULL_LANE); i++) {
        rsc_index = config->key.lanes[lanes[i]].rsc_index;
        ++num_paths[rsc_index];
    }

    for (i = 0; (i < UCP_MAX_LANES) && (lanes[i] != UCP_NULL_LANE); i++) {
        lane      = lanes[i];
        rsc_index = config->key.lanes[lane].rsc_index;
        if (rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        md_index   = config->md_index[lane];
        iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);

        if (!(md_map & UCS_BIT(md_index))) {
            md_map |= UCS_BIT(md_index);
            md_attr = &context->tl_mds[md_index].attr;
            if (md_attr->flags & UCT_MD_FLAG_REG) {
                if (context->rcache == NULL) {
                    params->reg_growth   += md_attr->reg_cost.m;
                    params->reg_overhead += md_attr->reg_cost.c;
                }
                params->overhead     += iface_attr->overhead;
                params->latency      += ucp_tl_iface_latency(context,
                                                             &iface_attr->latency);
            }
        }

        bw = ucp_tl_iface_bandwidth(context, &iface_attr->bandwidth) /
             num_paths[rsc_index];

        if (eager && (iface_attr->cap.am.max_bcopy > 0)) {
            /* Eager protocol has overhead for each fragment */
            perf_attr.field_mask = UCT_PERF_ATTR_FIELD_OPERATION |
                                   UCT_PERF_ATTR_FIELD_SEND_PRE_OVERHEAD |
                                   UCT_PERF_ATTR_FIELD_SEND_POST_OVERHEAD;
            perf_attr.operation  = UCT_EP_OP_AM_ZCOPY;

            wiface = ucp_worker_iface(worker, rsc_index);
            status = ucp_worker_iface_estimate_perf(wiface, &perf_attr);
            if (status != UCS_OK) {
                return status;
            }

            params->bw += 1.0 / ((1.0 / bw) + ((perf_attr.send_pre_overhead +
                                                perf_attr.send_post_overhead) /
                                               iface_attr->cap.am.max_bcopy));
        } else {
            params->bw += bw;
        }
    }

    if (context->rcache != NULL) {
        params->reg_overhead += 50.0e-9;
    }

    return UCS_OK;
}

static ucs_status_t
ucp_ep_config_calc_rndv_thresh(ucp_worker_t *worker,
                               const ucp_ep_config_t *config,
                               const ucp_lane_index_t *eager_lanes,
                               const ucp_lane_index_t *rndv_lanes,
                               int recv_reg_cost, size_t *thresh_p)
{
    ucp_context_h context = worker->context;
    double diff_percent   = 1.0 - context->config.ext.rndv_perf_diff / 100.0;
    ucp_ep_thresh_params_t eager_zcopy;
    ucp_ep_thresh_params_t rndv;
    double numerator, denominator;
    ucp_rsc_index_t eager_rsc_index;
    uct_iface_attr_t *eager_iface_attr;
    ucs_status_t status;
    double rts_latency;

    /* All formulas and descriptions are listed at
     * https://github.com/openucx/ucx/wiki/Rendezvous-Protocol-threshold-for-multilane-mode */

    status = ucp_ep_config_calc_params(worker, config, eager_lanes,
                                       &eager_zcopy, 1);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_ep_config_calc_params(worker, config, rndv_lanes, &rndv, 0);
    if (status != UCS_OK) {
        return status;
    }

    if ((eager_zcopy.bw == 0) || (rndv.bw == 0)) {
        goto fallback;
    }

    eager_rsc_index  = config->key.lanes[eager_lanes[0]].rsc_index;
    eager_iface_attr = ucp_worker_iface_get_attr(worker, eager_rsc_index);

    /* RTS/RTR latency is used from lanes[0] */
    rts_latency      = ucp_tl_iface_latency(context, &eager_iface_attr->latency);

    numerator = diff_percent * (rndv.reg_overhead * (1 + recv_reg_cost) +
                                (2 * rts_latency) + (2 * rndv.latency) +
                                (2 * eager_zcopy.overhead) + rndv.overhead) -
                eager_zcopy.reg_overhead - eager_zcopy.overhead;

    denominator = eager_zcopy.reg_growth +
                  1.0 / ucs_min(eager_zcopy.bw, context->config.ext.bcopy_bw) -
                  diff_percent *
                  (rndv.reg_growth * (1 + recv_reg_cost) + 1.0 / rndv.bw);

    if ((numerator <= 0) || (denominator <= 0)) {
        goto fallback;
    }

    *thresh_p = ucs_max(numerator / denominator,
                        eager_iface_attr->cap.am.max_bcopy);
    return UCS_OK;

fallback:
    *thresh_p = context->config.ext.rndv_thresh_fallback;
    return UCS_OK;

}

static size_t ucp_ep_thresh(size_t thresh_value, size_t min_value,
                            size_t max_value)
{
    size_t thresh;

    ucs_assert(min_value <= max_value);

    thresh = ucs_max(min_value, thresh_value);
    thresh = ucs_min(max_value, thresh);

    return thresh;
}

static void ucp_ep_config_adjust_max_short(ssize_t *max_short,
                                           size_t thresh)
{
    *max_short = ucs_min((size_t)(*max_short + 1), thresh) - 1;
    ucs_assert(*max_short >= -1);
}

/* With tag offload, SW RNDV requests are temporarily stored in the receiver
 * user buffer when matched. Thus, minimum message size allowed to be sent with
 * RNDV protocol should be bigger than maximal possible SW RNDV request
 * (i.e. header plus packed keys size). */
size_t ucp_ep_tag_offload_min_rndv_thresh(ucp_context_h context,
                                          const ucp_ep_config_key_t *key)
{
    return sizeof(ucp_rndv_rts_hdr_t) +
           ucp_rkey_packed_size(context, key->rma_bw_md_map,
                                UCS_SYS_DEVICE_ID_UNKNOWN, 0, 0);
}

static void ucp_ep_config_init_short_thresh(ucp_memtype_thresh_t *thresh)
{
    thresh->memtype_on  = -1;
    thresh->memtype_off = -1;
}

static ucs_status_t
ucp_ep_config_set_am_rndv_thresh(ucp_worker_h worker,
                                 uct_iface_attr_t *iface_attr,
                                 uct_md_attr_v2_t *md_attr,
                                 ucp_ep_config_t *config,
                                 size_t min_rndv_thresh, size_t max_rndv_thresh,
                                 ucp_rndv_thresh_t *thresh)
{
    ucp_context_h context = worker->context;
    size_t rndv_thresh, rndv_local_thresh, min_thresh;
    ucs_status_t status;

    ucs_assert(config->key.am_lane != UCP_NULL_LANE);
    ucs_assert(config->key.lanes[config->key.am_lane].rsc_index != UCP_NULL_RESOURCE);

    if (context->config.ext.rndv_inter_thresh == UCS_MEMUNITS_AUTO) {
        /* auto - Make UCX calculate the AM rndv threshold on its own.*/
        status = ucp_ep_config_calc_rndv_thresh(worker, config,
                                                config->key.am_bw_lanes,
                                                config->key.am_bw_lanes,
                                                0, &rndv_thresh);
        if (status != UCS_OK) {
            return status;
        }

        rndv_local_thresh = context->config.ext.rndv_send_nbr_thresh;
        ucs_trace("active message rendezvous threshold is %zu", rndv_thresh);
    } else {
        rndv_thresh       = context->config.ext.rndv_inter_thresh;
        rndv_local_thresh = context->config.ext.rndv_inter_thresh;
    }

    min_thresh     = ucs_max(iface_attr->cap.am.min_zcopy, min_rndv_thresh);
    thresh->remote = ucp_ep_thresh(rndv_thresh, min_thresh, max_rndv_thresh);
    thresh->local  = ucp_ep_thresh(rndv_local_thresh, min_thresh, max_rndv_thresh);

    ucs_trace("Active Message rndv threshold is %zu (fast local compl: %zu)",
              thresh->remote, thresh->local);

    return UCS_OK;
}

static void
ucp_ep_config_set_rndv_thresh(ucp_worker_t *worker, ucp_ep_config_t *config,
                              ucp_lane_index_t *lanes, size_t min_rndv_thresh,
                              size_t max_rndv_thresh, ucp_rndv_thresh_t *thresh)
{
    ucp_context_t *context = worker->context;
    ucp_lane_index_t lane  = lanes[0];
    ucp_rsc_index_t rsc_index;
    size_t rndv_thresh, rndv_local_thresh, min_thresh;
    uct_iface_attr_t *iface_attr;
    ucs_status_t status;

    if (lane == UCP_NULL_LANE) {
        goto out_not_supported;
    }

    rsc_index = config->key.lanes[lane].rsc_index;
    if (rsc_index == UCP_NULL_RESOURCE) {
        goto out_not_supported;
    }

    iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);

    if (context->config.ext.rndv_inter_thresh == UCS_MEMUNITS_AUTO) {
        /* auto - Make UCX calculate the RMA (get_zcopy) rndv threshold on its own.*/
        status = ucp_ep_config_calc_rndv_thresh(worker, config,
                                                config->key.am_bw_lanes,
                                                lanes, 1, &rndv_thresh);
        if (status != UCS_OK) {
            goto out_not_supported;
        }

        rndv_local_thresh = context->config.ext.rndv_send_nbr_thresh;
    } else {
        rndv_thresh       = context->config.ext.rndv_inter_thresh;
        rndv_local_thresh = context->config.ext.rndv_inter_thresh;
    }

    min_thresh = ucs_max(iface_attr->cap.get.min_zcopy, min_rndv_thresh);

    /* TODO: need to check minimal PUT Zcopy */
    thresh->remote = ucp_ep_thresh(rndv_thresh, min_thresh, max_rndv_thresh);
    thresh->local  = ucp_ep_thresh(rndv_local_thresh, min_thresh, max_rndv_thresh);

    ucs_trace("rndv threshold is %zu (fast local compl: %zu)",
              thresh->remote, thresh->local);

    return;

out_not_supported:
    ucs_trace("rendezvous (get_zcopy) protocol is not supported");
}

static void ucp_ep_config_set_memtype_thresh(ucp_memtype_thresh_t *max_eager_short,
                                             ssize_t max_short, int num_mem_type_mds)
{
    if (!num_mem_type_mds) {
        max_eager_short->memtype_off = max_short;
    }

    max_eager_short->memtype_on = max_short;
}

/* Coverity assumes that mem_type_index could have value >= UCS_MEMORY_TYPE_LAST,
 * a caller of this function should suppress this false-positive warning */
static void
ucp_ep_config_rndv_zcopy_max_bw_update(ucp_context_t *context,
                                       const uct_md_attr_v2_t *md_attr,
                                       const uct_iface_attr_t *iface_attr,
                                       uint64_t cap_flag,
                                       double max_bw[UCS_MEMORY_TYPE_LAST])
{
    uint8_t mem_type_index;
    double bw;

    if (!(iface_attr->cap.flags & cap_flag)) {
        return;
    }

    bw = ucp_tl_iface_bandwidth(context, &iface_attr->bandwidth);
    ucs_for_each_bit(mem_type_index, md_attr->reg_mem_types) {
        ucs_assert(mem_type_index < UCS_MEMORY_TYPE_LAST);
        max_bw[mem_type_index] = ucs_max(max_bw[mem_type_index], bw);
    }
}

static void ucp_ep_config_rndv_zcopy_set(
        ucp_context_t *context, uint64_t cap_flag, ucp_lane_index_t lane,
        const uct_md_attr_v2_t *md_attr, const uct_iface_attr_t *iface_attr,
        double max_bw[UCS_MEMORY_TYPE_LAST],
        ucp_ep_rndv_zcopy_config_t *rndv_zcopy, ucp_lane_index_t *lanes_count_p)
{
    const double min_scale = 1. / context->config.ext.multi_lane_max_ratio;
    uint8_t mem_type_index;
    double scale;
    size_t min, max;

    if (!(iface_attr->cap.flags & cap_flag)) {
        return;
    }

    if (cap_flag == UCT_IFACE_FLAG_GET_ZCOPY) {
        min = iface_attr->cap.get.min_zcopy;
        max = iface_attr->cap.get.max_zcopy;
    } else {
        ucs_assert(cap_flag == UCT_IFACE_FLAG_PUT_ZCOPY);
        min = iface_attr->cap.put.min_zcopy;
        max = iface_attr->cap.put.max_zcopy;
    }

    ucs_for_each_bit(mem_type_index, md_attr->reg_mem_types) {
        ucs_assert(mem_type_index < UCS_MEMORY_TYPE_LAST);
        scale = ucp_tl_iface_bandwidth(context, &iface_attr->bandwidth) /
                max_bw[mem_type_index];
        if ((scale - min_scale) < -ucs_fp_compare_thresh(scale, min_scale)) {
            continue;
        }

        rndv_zcopy->min = ucs_max(rndv_zcopy->min, min);
        rndv_zcopy->max = ucs_min(rndv_zcopy->max, max);
        ucs_assert(*lanes_count_p < UCP_MAX_LANES);
        rndv_zcopy->lanes[(*lanes_count_p)++] = lane;
        rndv_zcopy->scale[lane]               = scale;
        break;
    }
}

void ucp_ep_config_rndv_zcopy_commit(ucp_lane_index_t lanes_count,
                                     ucp_ep_rndv_zcopy_config_t *rndv_zcopy)
{
    if (lanes_count == 0) {
        /* if there are no RNDV RMA BW lanes that support Zcopy operation, reset
         * min/max values to show that the scheme is unsupported */
        rndv_zcopy->min   = SIZE_MAX;
        rndv_zcopy->max   = 0;
        rndv_zcopy->split = 0;
    } else {
        rndv_zcopy->split = rndv_zcopy->min <= (rndv_zcopy->max / 2);
    }
}

static ssize_t
ucp_ep_config_max_short(ucp_context_t *context, uct_iface_attr_t *iface_attr,
                        uint64_t short_flag, size_t max_short, unsigned hdr_len,
                        size_t zcopy_thresh,
                        const ucp_rndv_thresh_t *rndv_thresh)
{
    ssize_t cfg_max_short;

    if (!(iface_attr->cap.flags & short_flag) ||
        ucp_context_usage_tracker_enabled(context)) {
        return -1;
    }

    cfg_max_short = max_short - hdr_len;

    if (context->config.ext.zcopy_thresh != UCS_MEMUNITS_AUTO) {
        /* Adjust max_short if zcopy_thresh is set externally */
        ucp_ep_config_adjust_max_short(&cfg_max_short, zcopy_thresh);
    }

    if ((rndv_thresh != NULL) &&
        (context->config.ext.rndv_inter_thresh != UCS_MEMUNITS_AUTO)) {
        /* Adjust max_short if rndv_inter_thresh is set externally. Note local and
         * remote threshold values are the same if set externally, so can
         * compare with just one of them. */
        ucs_assert(rndv_thresh->remote == rndv_thresh->local);
        ucp_ep_config_adjust_max_short(&cfg_max_short, rndv_thresh->remote);
    }

    return cfg_max_short;
}

static void
ucp_ep_config_init_attrs(ucp_worker_t *worker, ucp_rsc_index_t rsc_index,
                         ucp_ep_msg_config_t *config, size_t max_bcopy,
                         size_t max_zcopy, size_t max_iov, size_t max_hdr,
                         uint64_t bcopy_flag, uint64_t zcopy_flag,
                         size_t adjust_min_val, size_t max_seg_size)
{
    ucp_context_t *context = worker->context;
    const uct_md_attr_v2_t *md_attr;
    uct_iface_attr_t *iface_attr;
    size_t it;
    size_t zcopy_thresh;
    size_t mem_type_zcopy_thresh;
    int mem_type;

    iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);

    if (iface_attr->cap.flags & bcopy_flag) {
        config->max_bcopy = ucs_min(max_bcopy, max_seg_size);
    } else {
        config->max_bcopy = SIZE_MAX;
    }

    md_attr = &context->tl_mds[context->tl_rscs[rsc_index].md_index].attr;
    if (!(iface_attr->cap.flags & zcopy_flag) ||
        ((md_attr->flags & UCT_MD_FLAG_NEED_MEMH) &&
         !(md_attr->flags & UCT_MD_FLAG_REG))) {
        return;
    }

    config->max_zcopy = ucs_min(max_zcopy, max_seg_size);
    config->max_hdr   = max_hdr;
    config->max_iov   = ucs_min(UCP_MAX_IOV, max_iov);

    if (context->config.ext.zcopy_thresh == UCS_MEMUNITS_AUTO) {
        config->zcopy_auto_thresh = 1;
        mem_type_zcopy_thresh     = 1;
        for (it = 0; it < UCP_MAX_IOV; ++it) {
            zcopy_thresh = ucp_ep_config_get_zcopy_auto_thresh(
                               it + 1, &md_attr->reg_cost, context,
                               ucp_tl_iface_bandwidth(context,
                                                      &iface_attr->bandwidth));
            zcopy_thresh = ucs_min(zcopy_thresh, adjust_min_val);
            config->sync_zcopy_thresh[it] = zcopy_thresh;
            config->zcopy_thresh[it]      = zcopy_thresh;
        }
    } else {
        config->zcopy_auto_thresh    = 0;
        config->sync_zcopy_thresh[0] = config->zcopy_thresh[0] =
                ucs_min(context->config.ext.zcopy_thresh, adjust_min_val);
        mem_type_zcopy_thresh        = config->zcopy_thresh[0];
    }

    ucs_memory_type_for_each(mem_type) {
        if (UCP_MEM_IS_HOST(mem_type)) {
            config->mem_type_zcopy_thresh[mem_type] = config->zcopy_thresh[0];
        } else if (md_attr->reg_mem_types & UCS_BIT(mem_type)) {
            config->mem_type_zcopy_thresh[mem_type] = mem_type_zcopy_thresh;
        }
    }
}

static ucs_status_t ucp_ep_config_key_copy(ucp_ep_config_key_t *dst,
                                           const ucp_ep_config_key_t *src)
{
    int num_md_cmpts;
    ucp_rsc_index_t *md_cmpts;

    num_md_cmpts = ucs_popcount(src->reachable_md_map);
    if (num_md_cmpts == 0) {
        md_cmpts = NULL;
        goto out;
    }

    md_cmpts = ucs_calloc(num_md_cmpts, sizeof(*dst->dst_md_cmpts),
                          "ucp_dst_md_cmpts");
    if (md_cmpts == NULL) {
        ucs_error("failed to allocate ucp ep dest component list");
        return UCS_ERR_NO_MEMORY;
    }

    memcpy(md_cmpts, src->dst_md_cmpts,
           num_md_cmpts * sizeof(*dst->dst_md_cmpts));
out:
    *dst              = *src;
    dst->dst_md_cmpts = md_cmpts;
    return UCS_OK;
}

ucs_status_t ucp_ep_config_init(ucp_worker_h worker, ucp_ep_config_t *config,
                                const ucp_ep_config_key_t *key)
{
    ucp_context_h context              = worker->context;
    ucp_lane_index_t tag_lanes[2]      = {UCP_NULL_LANE, UCP_NULL_LANE};
    ucp_lane_index_t rkey_ptr_lanes[2] = {UCP_NULL_LANE, UCP_NULL_LANE};
    ucp_lane_index_t get_zcopy_lane_count;
    ucp_lane_index_t put_zcopy_lane_count;
    uct_iface_attr_t *iface_attr;
    uct_md_attr_v2_t *md_attr;
    const uct_component_attr_t *cmpt_attr;
    ucs_memory_type_t mem_type;
    ucp_rsc_index_t rsc_index;
    ucp_lane_index_t lane, i;
    size_t max_rndv_thresh, max_am_rndv_thresh;
    size_t min_rndv_thresh, min_am_rndv_thresh;
    size_t am_max_eager_short;
    uint64_t short_am_cap_flag, short_tag_cap_flag;
    double get_zcopy_max_bw[UCS_MEMORY_TYPE_LAST];
    double put_zcopy_max_bw[UCS_MEMORY_TYPE_LAST];
    ucs_status_t status;
    ucp_md_index_t dst_md_index;
    size_t it;

    memset(config, 0, sizeof(*config));

    status = ucp_ep_config_key_copy(&config->key, key);
    if (status != UCS_OK) {
        goto err;
    }

    if (config->key.flags & UCP_EP_CONFIG_KEY_FLAG_INTERMEDIATE) {
        short_am_cap_flag  = 0;
        short_tag_cap_flag = 0;
    } else {
        short_am_cap_flag  = UCT_IFACE_FLAG_AM_SHORT;
        short_tag_cap_flag = UCT_IFACE_FLAG_TAG_EAGER_SHORT;
    }

    /* Default settings */
    for (it = 0; it < UCP_MAX_IOV; ++it) {
        config->am.zcopy_thresh[it]              = SIZE_MAX;
        config->am.sync_zcopy_thresh[it]         = SIZE_MAX;
        config->tag.eager.zcopy_thresh[it]       = SIZE_MAX;
        config->tag.eager.sync_zcopy_thresh[it]  = SIZE_MAX;
    }

    ucs_memory_type_for_each(mem_type) {
        config->am.mem_type_zcopy_thresh[mem_type]        = SIZE_MAX;
        config->tag.eager.mem_type_zcopy_thresh[mem_type] = SIZE_MAX;
    }

    config->tag.eager.zcopy_auto_thresh = 0;
    config->am.zcopy_auto_thresh        = 0;
    config->p2p_lanes                   = 0;
    config->uct_rkey_pack_flags         = 0;
    config->tag.lane                    = UCP_NULL_LANE;
    config->tag.proto                   = &ucp_tag_eager_proto;
    config->tag.sync_proto              = &ucp_tag_eager_sync_proto;
    config->tag.rndv.rma_thresh.remote  = SIZE_MAX;
    config->tag.rndv.rma_thresh.local   = SIZE_MAX;
    config->tag.rndv.am_thresh          = config->tag.rndv.rma_thresh;
    config->rndv.rma_thresh             = config->tag.rndv.rma_thresh;
    config->rndv.am_thresh              = config->tag.rndv.am_thresh;
    /* use 1 instead of 0, since messages passed to RNDV PUT/GET Zcopy are always > 0
     * and make sure that multi-rail chunks are adjusted to not be 0-length */
    config->rndv.get_zcopy.min          = 1;
    config->rndv.get_zcopy.max          = SIZE_MAX;
    config->rndv.put_zcopy.min          = 1;
    config->rndv.put_zcopy.max          = SIZE_MAX;
    config->rndv.rkey_size              = ucp_rkey_packed_size(context,
                                                               config->key.rma_bw_md_map,
                                                               UCS_SYS_DEVICE_ID_UNKNOWN, 0,
                                                               0);
    for (lane = 0; lane < UCP_MAX_LANES; ++lane) {
        config->rndv.get_zcopy.lanes[lane] =
                config->rndv.put_zcopy.lanes[lane] = UCP_NULL_LANE;
    }

    config->rndv.proto_rndv_rkey_skip_mds = 0;
    config->rndv.rkey_ptr_lane_dst_mds    = 0;
    config->stream.proto                  = &ucp_stream_am_proto;
    config->am_u.proto                    = &ucp_am_proto;
    config->am_u.reply_proto              = &ucp_am_reply_proto;

    ucp_ep_config_init_short_thresh(&config->tag.offload.max_eager_short);
    ucp_ep_config_init_short_thresh(&config->tag.max_eager_short);
    ucp_ep_config_init_short_thresh(&config->am_u.max_eager_short);
    ucp_ep_config_init_short_thresh(&config->am_u.max_reply_eager_short);

    for (lane = 0; lane < config->key.num_lanes; ++lane) {
        rsc_index = config->key.lanes[lane].rsc_index;
        if (rsc_index == UCP_NULL_RESOURCE) {
            config->md_index[lane] = UCP_NULL_RESOURCE;
            continue;
        }

        config->md_index[lane] = context->tl_rscs[rsc_index].md_index;
        if (ucp_ep_config_connect_p2p(worker, &config->key, rsc_index)) {
            config->p2p_lanes |= UCS_BIT(lane);
        } else if ((config->key.err_mode == UCP_ERR_HANDLING_MODE_PEER) ||
                   (config->key.err_mode == UCP_ERR_HANDLING_MODE_FAILOVER)) {
            config->uct_rkey_pack_flags |= UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA;
        }

        cmpt_attr = ucp_cmpt_attr_by_md_index(context, config->md_index[lane]);
        if (cmpt_attr->flags & UCT_COMPONENT_FLAG_RKEY_PTR) {
            dst_md_index = config->key.lanes[lane].dst_md_index;
            if (lane == key->rkey_ptr_lane) {
                config->rndv.rkey_ptr_lane_dst_mds     = UCS_BIT(dst_md_index);
            } else {
                config->rndv.proto_rndv_rkey_skip_mds |= UCS_BIT(dst_md_index);
            }
        }
    }

    /* Memory domains of lanes that require registration and support AM_ZCOPY */
    for (i = 0; (i < config->key.num_lanes) &&
                (config->key.am_bw_lanes[i] != UCP_NULL_LANE);
         ++i) {
        lane = config->key.am_bw_lanes[i];
        if (config->md_index[lane] == UCP_NULL_RESOURCE) {
            continue;
        }

        md_attr = &context->tl_mds[config->md_index[lane]].attr;
        if (!ucs_test_all_flags(md_attr->flags,
                                UCT_MD_FLAG_REG | UCT_MD_FLAG_NEED_MEMH)) {
            continue;
        }

        rsc_index  = config->key.lanes[lane].rsc_index;
        iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);
        if (iface_attr->cap.flags & UCT_IFACE_FLAG_AM_ZCOPY) {
            config->am_bw_prereg_md_map |= UCS_BIT(config->md_index[lane]);
        }
    }

    /* configuration for rndv */
    get_zcopy_lane_count = put_zcopy_lane_count = 0;

    ucs_memory_type_for_each(i) {
        get_zcopy_max_bw[i] = put_zcopy_max_bw[i] = 0;
    }

    for (i = 0; (i < config->key.num_lanes) &&
                (config->key.rma_bw_lanes[i] != UCP_NULL_LANE); ++i) {
        lane      = config->key.rma_bw_lanes[i];
        rsc_index = config->key.lanes[lane].rsc_index;
        if (rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        md_attr    = &context->tl_mds[config->md_index[lane]].attr;
        iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);

        /* GET Zcopy */
        /* coverity[overrun-buffer-val] */
        ucp_ep_config_rndv_zcopy_max_bw_update(context, md_attr, iface_attr,
                                               UCT_IFACE_FLAG_GET_ZCOPY,
                                               get_zcopy_max_bw);

        /* PUT Zcopy */
        /* coverity[overrun-buffer-val] */
        ucp_ep_config_rndv_zcopy_max_bw_update(context, md_attr, iface_attr,
                                               UCT_IFACE_FLAG_PUT_ZCOPY,
                                               put_zcopy_max_bw);
    }

    for (i = 0; (i < config->key.num_lanes) &&
                (config->key.rma_bw_lanes[i] != UCP_NULL_LANE); ++i) {
        lane      = config->key.rma_bw_lanes[i];
        rsc_index = config->key.lanes[lane].rsc_index;

        if (rsc_index != UCP_NULL_RESOURCE) {
            iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);
            md_attr    = &context->tl_mds[config->md_index[lane]].attr;

            /* GET Zcopy */
            ucp_ep_config_rndv_zcopy_set(context, UCT_IFACE_FLAG_GET_ZCOPY,
                                         lane, md_attr, iface_attr,
                                         get_zcopy_max_bw,
                                         &config->rndv.get_zcopy,
                                         &get_zcopy_lane_count);

            /* PUT Zcopy */
            ucp_ep_config_rndv_zcopy_set(context, UCT_IFACE_FLAG_PUT_ZCOPY,
                                         lane, md_attr, iface_attr,
                                         put_zcopy_max_bw,
                                         &config->rndv.put_zcopy,
                                         &put_zcopy_lane_count);
        }
    }

    /* GET Zcopy */
    ucp_ep_config_rndv_zcopy_commit(get_zcopy_lane_count,
                                    &config->rndv.get_zcopy);

    /* PUT Zcopy */
    ucp_ep_config_rndv_zcopy_commit(put_zcopy_lane_count,
                                    &config->rndv.put_zcopy);

    /* Configuration for tag offload */
    if (config->key.tag_lane != UCP_NULL_LANE) {
        lane      = config->key.tag_lane;
        rsc_index = config->key.lanes[lane].rsc_index;
        if (rsc_index != UCP_NULL_RESOURCE) {
            iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);
            ucp_ep_config_init_attrs(worker, rsc_index, &config->tag.eager,
                                     iface_attr->cap.tag.eager.max_bcopy,
                                     iface_attr->cap.tag.eager.max_zcopy,
                                     iface_attr->cap.tag.eager.max_iov, 0,
                                     UCT_IFACE_FLAG_TAG_EAGER_BCOPY,
                                     UCT_IFACE_FLAG_TAG_EAGER_ZCOPY,
                                     iface_attr->cap.tag.eager.max_bcopy,
                                     UINT_MAX);

            config->tag.offload.max_rndv_iov   = iface_attr->cap.tag.rndv.max_iov;
            config->tag.offload.max_rndv_zcopy = iface_attr->cap.tag.rndv.max_zcopy;
            config->tag.sync_proto             = &ucp_tag_offload_sync_proto;
            config->tag.proto                  = &ucp_tag_offload_proto;
            config->tag.lane                   = lane;
            max_rndv_thresh                    = iface_attr->cap.tag.eager.max_zcopy;
            max_am_rndv_thresh                 = iface_attr->cap.tag.eager.max_bcopy;
            min_rndv_thresh                    = ucp_ep_tag_offload_min_rndv_thresh(
                                                     context, &config->key);
            min_am_rndv_thresh                 = min_rndv_thresh;

            ucs_assertv_always(iface_attr->cap.tag.rndv.max_hdr >=
                               sizeof(ucp_tag_offload_unexp_rndv_hdr_t),
                               "rndv.max_hdr %zu, offload_unexp_rndv_hdr %zu",
                               iface_attr->cap.tag.rndv.max_hdr,
                               sizeof(ucp_tag_offload_unexp_rndv_hdr_t));

            /* Must have active messages for using rendezvous */
            if (config->key.am_lane != UCP_NULL_LANE) {
                tag_lanes[0] = lane;
                ucp_ep_config_set_rndv_thresh(worker, config, tag_lanes,
                                              min_rndv_thresh, max_rndv_thresh,
                                              &config->tag.rndv.rma_thresh);

                md_attr = &context->tl_mds[config->md_index[lane]].attr;
                status = ucp_ep_config_set_am_rndv_thresh(worker, iface_attr,
                        md_attr, config, min_am_rndv_thresh,
                        max_am_rndv_thresh, &config->tag.rndv.am_thresh);
                if (status != UCS_OK) {
                    goto err_free_dst_mds;
                }
            }

            config->tag.eager.max_short = ucp_ep_config_max_short(
                    worker->context, iface_attr, short_tag_cap_flag,
                    iface_attr->cap.tag.eager.max_short, 0,
                    config->tag.eager.zcopy_thresh[0],
                    &config->tag.rndv.am_thresh);

            /* Max Eager short has to be set after Zcopy and RNDV thresholds */
            if (!context->config.ext.proto_enable) {
                ucp_ep_config_set_memtype_thresh(
                        &config->tag.offload.max_eager_short,
                        config->tag.eager.max_short,
                        context->num_mem_type_detect_mds);
            }
        }
    }

    /* Configuration for active messages */
    if (config->key.am_lane != UCP_NULL_LANE) {
        lane        = config->key.am_lane;
        rsc_index   = config->key.lanes[lane].rsc_index;
        if (rsc_index != UCP_NULL_RESOURCE) {
            /* The wireup ACK is sent on the AM lane before any protocol selects
             * that lane, so its iface has to be progressed already during
             * wireup. Account for it like a lane selected by the protocols, so
             * that it is activated while at least one endpoint uses this
             * configuration. */
            if (context->config.ext.proto_enable) {
                config->active_lane_map |= UCS_BIT(lane);
            }

            iface_attr = ucp_worker_iface_get_attr(worker, rsc_index);
            md_attr    = &context->tl_mds[config->md_index[lane]].attr;
            ucp_ep_config_init_attrs(worker, rsc_index, &config->am,
                                     iface_attr->cap.am.max_bcopy,
                                     iface_attr->cap.am.max_zcopy,
                                     iface_attr->cap.am.max_iov,
                                     iface_attr->cap.am.max_hdr,
                                     UCT_IFACE_FLAG_AM_BCOPY,
                                     UCT_IFACE_FLAG_AM_ZCOPY, SIZE_MAX,
                                     config->key.lanes[lane].seg_size);

            /* Configuration stored in config->am is used by TAG, UCP AM and
             * STREAM protocol implementations, do not adjust max_short value by
             * zcopy and rndv thresholds. */
            config->am.max_short = ucp_ep_config_max_short(
                    worker->context, iface_attr, short_am_cap_flag,
                    iface_attr->cap.am.max_short, sizeof(ucp_eager_hdr_t),
                    SIZE_MAX, NULL);

            /* Calculate rendezvous thresholds which may be used by UCP AM
             * protocol. */
            if (config->key.rkey_ptr_lane != UCP_NULL_LANE) {
                rkey_ptr_lanes[0] = config->key.rkey_ptr_lane;
                ucp_ep_config_set_rndv_thresh(worker, config, rkey_ptr_lanes,
                                              iface_attr->cap.get.min_zcopy,
                                              SIZE_MAX,
                                              &config->rndv.rma_thresh);
            } else {
                ucp_ep_config_set_rndv_thresh(worker, config,
                                              config->key.rma_bw_lanes,
                                              iface_attr->cap.get.min_zcopy,
                                              SIZE_MAX,
                                              &config->rndv.rma_thresh);
            }

            status = ucp_ep_config_set_am_rndv_thresh(worker, iface_attr,
                    md_attr, config, iface_attr->cap.am.min_zcopy, SIZE_MAX,
                    &config->rndv.am_thresh);
            if (status != UCS_OK) {
                goto err_free_dst_mds;
            }

            am_max_eager_short = ucp_ep_config_max_short(
                    worker->context, iface_attr, short_am_cap_flag,
                    iface_attr->cap.am.max_short, sizeof(ucp_am_hdr_t),
                    config->am.zcopy_thresh[0], &config->rndv.am_thresh);

            if (!context->config.ext.proto_enable &&
                (iface_attr->cap.am.max_iov >= UCP_AM_SEND_SHORT_MIN_IOV)) {
                ucp_ep_config_set_memtype_thresh(
                        &config->am_u.max_eager_short, am_max_eager_short,
                        context->num_mem_type_detect_mds);
            }

            /* All keys must fit in RNDV packet.
             * TODO remove some MDs if they don't
             */
            ucs_assertv_always(config->rndv.rkey_size <= config->am.max_bcopy,
                               "rkey_size %zu, am.max_bcopy %zu",
                               config->rndv.rkey_size, config->am.max_bcopy);

            if (!ucp_ep_config_key_has_tag_lane(&config->key)) {
                /* Tag offload is disabled, AM will be used for all
                 * tag-matching protocols */
                /* TODO: set threshold level based on all available lanes */

                config->tag.eager           = config->am;
                config->tag.eager.max_short = am_max_eager_short;
                config->tag.lane            = lane;
                config->tag.rndv.am_thresh  = config->rndv.am_thresh;
                config->tag.rndv.rma_thresh = config->rndv.rma_thresh;

                /* Max Eager short has to be set after Zcopy and RNDV thresholds */
                if (!context->config.ext.proto_enable) {
                    ucp_ep_config_set_memtype_thresh(
                            &config->tag.max_eager_short,
                            config->tag.eager.max_short,
                            context->num_mem_type_detect_mds);
                }
            }

            /* Calculate max short threshold for UCP AM short reply protocol */
            am_max_eager_short = ucp_ep_config_max_short(
                    worker->context, iface_attr, short_am_cap_flag,
                    iface_attr->cap.am.max_short,
                    sizeof(ucp_am_hdr_t) + sizeof(ucp_am_reply_ftr_t),
                    config->am.zcopy_thresh[0], &config->rndv.am_thresh);

            if (!context->config.ext.proto_enable &&
                (iface_attr->cap.am.max_iov >= UCP_AM_SEND_SHORT_MIN_IOV)) {
                ucp_ep_config_set_memtype_thresh(
                        &config->am_u.max_reply_eager_short, am_max_eager_short,
                        context->num_mem_type_detect_mds);
            }
        } else {
            /* Stub endpoint */
            config->am.max_bcopy        = UCP_MIN_BCOPY;
            config->tag.eager.max_bcopy = UCP_MIN_BCOPY;
            config->tag.lane            = lane;
       }
    }

    status = ucp_proto_select_init(&config->proto_select, worker->epoch);
    if (status != UCS_OK) {
        goto err_free_dst_mds;
    }

    return UCS_OK;

err_free_dst_mds:
    ucs_free(config->key.dst_md_cmpts);
err:
    return status;
}

void ucp_ep_config_cleanup(ucp_worker_h worker, ucp_ep_config_t *config)
{
    ucp_proto_select_cleanup(&config->proto_select);
    ucs_free(config->key.dst_md_cmpts);
}

static int ucp_ep_is_short_lower_thresh(ssize_t max_short,
                                        size_t thresh)
{
    return ((max_short < 0) ||
            (((size_t)max_short + 1) < thresh));
}

static void ucp_ep_config_print_short(FILE *stream, const char *proto_name,
                                      ssize_t max_config_short)
{
    size_t max_short;

    if (max_config_short > 0) {
        max_short = max_config_short;
        ucs_assert(max_short <= SSIZE_MAX);
        fprintf(stream, "..<%s>..%zu", proto_name, max_short + 1);
    } else if (max_config_short == 0) {
        fprintf(stream, "..<%s>..0", proto_name);
    }
}

static void ucp_ep_config_print_proto_middle(FILE *stream,
                                             const char *proto_name,
                                             ssize_t max_config_short,
                                             size_t min_current_proto,
                                             size_t min_next_proto)
{
    if (ucp_ep_is_short_lower_thresh(max_config_short, min_next_proto) &&
        (min_current_proto < min_next_proto)) {
        fprintf(stream, "..<%s>..", proto_name);
        if (min_next_proto < SIZE_MAX) {
            fprintf(stream, "%zu", min_next_proto);
        }
    }
}

static void ucp_ep_config_print_proto_last(FILE *stream, const char *name,
                                           size_t min_proto)
{
    if (min_proto < SIZE_MAX) {
        fprintf(stream, "..<%s>..", name);
    }

    fprintf(stream, "(inf)\n");
}

static void
ucp_ep_config_print_proto(FILE *stream, const char *name,
                          ssize_t max_eager_short, size_t zcopy_thresh,
                          size_t rndv_rma_thresh, size_t rndv_am_thresh)
{
    size_t min_zcopy, min_rndv;

    min_rndv  = ucs_min(rndv_rma_thresh, rndv_am_thresh);
    min_zcopy = ucs_min(zcopy_thresh, min_rndv);

    fprintf(stream, "# %23s: 0", name);

    /* print eager short */
    ucp_ep_config_print_short(stream, "egr/short", max_eager_short);

    /* print eager bcopy */
    ucp_ep_config_print_proto_middle(stream, "egr/bcopy", max_eager_short, 0,
                                     min_zcopy);

    /* print eager zcopy */
    ucp_ep_config_print_proto_middle(stream, "egr/zcopy", max_eager_short,
                                     min_zcopy, min_rndv);

    /* print rendezvous */
    ucp_ep_config_print_proto_last(stream, "rndv", min_rndv);
}

int ucp_ep_config_get_multi_lane_prio(const ucp_lane_index_t *lanes,
                                      ucp_lane_index_t lane)
{
    int prio;
    for (prio = 0; prio < UCP_MAX_LANES; ++prio) {
        if (lane == lanes[prio]) {
            return prio;
        }
    }
    return -1;
}

void ucp_ep_config_cm_lane_info_str(ucp_worker_h worker,
                                    const ucp_ep_config_key_t *key,
                                    ucp_lane_index_t lane,
                                    ucp_rsc_index_t cm_index,
                                    ucs_string_buffer_t *strbuf)
{
    ucs_string_buffer_appendf(strbuf, "lane[%d]: cm %s", lane,
                              (cm_index != UCP_NULL_RESOURCE) ?
                              ucp_context_cm_name(worker->context, cm_index) :
                              "<unknown>");
}

void ucp_ep_config_lane_info_str(ucp_worker_h worker,
                                 const ucp_ep_config_key_t *key,
                                 const unsigned *addr_indices,
                                 ucp_lane_index_t lane,
                                 ucp_rsc_index_t aux_rsc_index,
                                 ucs_string_buffer_t *strbuf)
{
    ucp_context_h context = worker->context;
    uct_tl_resource_desc_t *rsc;
    ucp_rsc_index_t rsc_index;
    ucp_md_index_t dst_md_index;
    ucp_md_index_t md_index;
    ucp_rsc_index_t cmpt_index;
    unsigned path_index;
    int prio;

    rsc_index  = key->lanes[lane].rsc_index;
    rsc        = &context->tl_rscs[rsc_index].tl_rsc;
    md_index   = context->tl_rscs[rsc_index].md_index;
    path_index = key->lanes[lane].path_index;

    ucs_string_buffer_appendf(strbuf,
       "lane[%d]: %2d:" UCT_TL_RESOURCE_DESC_FMT ".%u md[%d] %-*c-> ",
       lane, rsc_index, UCT_TL_RESOURCE_DESC_ARG(rsc), path_index, md_index,
       20 - (int)(strlen(rsc->dev_name) + strlen(rsc->tl_name) +
                       !!(md_index > 9)),
       ' ');

    if (addr_indices != NULL) {
        ucs_string_buffer_appendf(strbuf, "addr[%d].", addr_indices[lane]);
    }

    dst_md_index = key->lanes[lane].dst_md_index;
    cmpt_index   = ucp_ep_config_get_dst_md_cmpt(key, dst_md_index);
    ucs_string_buffer_appendf(
         strbuf, "md[%d]/%s/sysdev[%d] seg %zu", dst_md_index,
         context->tl_cmpts[cmpt_index].attr.name, key->lanes[lane].dst_sys_dev,
         key->lanes[lane].seg_size);

    prio = ucp_ep_config_get_multi_lane_prio(key->rma_bw_lanes, lane);
    if (prio != -1) {
        ucs_string_buffer_appendf(strbuf, " rma_bw#%d", prio);
    }

    if (key->lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_DEVICE)) {
        ucs_string_buffer_appendf(strbuf, " device");
    }

    prio = ucp_ep_config_get_multi_lane_prio(key->amo_lanes, lane);
    if (prio != -1) {
        ucs_string_buffer_appendf(strbuf, " amo#%d", prio);
    }

    if (key->am_lane == lane) {
        ucs_string_buffer_appendf(strbuf, " am");
    }

    if (key->rkey_ptr_lane == lane) {
        ucs_string_buffer_appendf(strbuf, " rkey_ptr");
    }

    prio = ucp_ep_config_get_multi_lane_prio(key->am_bw_lanes, lane);
    if (prio != -1) {
        ucs_string_buffer_appendf(strbuf, " am_bw#%d", prio);
    }

    if (lane == key->tag_lane) {
        ucs_string_buffer_appendf(strbuf, " tag_offload");
    }

    if (key->keepalive_lane == lane) {
        ucs_string_buffer_appendf(strbuf, " keepalive");
    }

    if (key->wireup_msg_lane == lane) {
        ucs_string_buffer_appendf(strbuf, " wireup");
        if (aux_rsc_index != UCP_NULL_RESOURCE) {
            ucs_string_buffer_appendf(strbuf, "{" UCT_TL_RESOURCE_DESC_FMT "}",
                     UCT_TL_RESOURCE_DESC_ARG(&context->tl_rscs[aux_rsc_index].tl_rsc));
        }
    }
}

static void ucp_ep_config_print(FILE *stream, ucp_worker_h worker,
                                const ucp_ep_h ep, const unsigned *addr_indices,
                                ucp_rsc_index_t aux_rsc_index)
{
    ucp_context_h context   = worker->context;
    ucp_ep_config_t *config = ucp_ep_config(ep);
    ucp_md_index_t md_index;
    ucp_lane_index_t lane;
    ucp_rsc_index_t cm_idx;

    for (lane = 0; lane < config->key.num_lanes; ++lane) {
        UCS_STRING_BUFFER_ONSTACK(strb, 128);
        if (lane == config->key.cm_lane) {
            cm_idx = ep->ext->cm_idx;
            ucp_ep_config_cm_lane_info_str(worker, &config->key, lane, cm_idx,
                                           &strb);
        } else {
            ucp_ep_config_lane_info_str(worker, &config->key, addr_indices,
                                        lane, aux_rsc_index, &strb);
        }
        fprintf(stream, "#                 %s\n", ucs_string_buffer_cstr(&strb));
    }

    if (worker->context->config.ext.proto_enable) {
        return;
    }

    fprintf(stream, "#\n");

    if (context->config.features & UCP_FEATURE_TAG) {
        ucp_ep_config_print_proto(stream, "tag_send",
                                  config->tag.eager.max_short,
                                  config->tag.eager.zcopy_thresh[0],
                                  config->tag.rndv.rma_thresh.remote,
                                  config->tag.rndv.am_thresh.remote);
        ucp_ep_config_print_proto(stream, "tag_send_nbr",
                                  config->tag.eager.max_short,
                                  /* disable zcopy */
                                  ucs_min(config->tag.rndv.rma_thresh.local,
                                          config->tag.rndv.am_thresh.local),
                                  config->tag.rndv.rma_thresh.local,
                                  config->tag.rndv.am_thresh.local);
        ucp_ep_config_print_proto(stream, "tag_send_sync",
                                  config->tag.eager.max_short,
                                  config->tag.eager.sync_zcopy_thresh[0],
                                  config->tag.rndv.rma_thresh.remote,
                                  config->tag.rndv.am_thresh.remote);
    }

    if (context->config.features & UCP_FEATURE_STREAM) {
        ucp_ep_config_print_proto(stream, "stream_send",
                                  config->am.max_short,
                                  config->am.zcopy_thresh[0],
                                  /* disable rndv */
                                  SIZE_MAX, SIZE_MAX);
    }

    if (context->config.features & UCP_FEATURE_AM) {
        ucp_ep_config_print_proto(stream, "am_send",
                                  config->am_u.max_eager_short.memtype_on,
                                  config->am.zcopy_thresh[0],
                                  config->rndv.rma_thresh.remote,
                                  config->rndv.am_thresh.remote);
    }

    if (context->config.features & (UCP_FEATURE_TAG | UCP_FEATURE_AM)) {
        fprintf(stream, "#\n");
        fprintf(stream, "# %23s: mds ", "rma_bw");
        ucs_for_each_bit(md_index, config->key.rma_bw_md_map) {
            fprintf(stream, "[%d] ", md_index);
        }

        fprintf(stream, "#\n");
        fprintf(stream, "# %23s: mds ", "rma");
        ucs_for_each_bit(md_index, config->key.rma_md_map) {
            fprintf(stream, "[%d] ", md_index);
        }
    }

    if (context->config.features & (UCP_FEATURE_TAG | UCP_FEATURE_AM)) {
        fprintf(stream, "rndv_rkey_size %zu\n", config->rndv.rkey_size);
    }
}

static void ucp_ep_print_info_internal(ucp_ep_h ep, const char *name,
                                       FILE *stream)
{
    ucp_worker_h worker     = ep->worker;
    ucp_ep_config_t *config = ucp_ep_config(ep);
    ucp_rsc_index_t aux_rsc_index;
    ucp_lane_index_t wireup_msg_lane;
    ucs_string_buffer_t strb;
    uct_ep_h wireup_ep;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);

    fprintf(stream, "#\n");
    fprintf(stream, "# UCP endpoint %s\n", name);
    fprintf(stream, "#\n");
    fprintf(stream, "#               peer: %s\n", ucp_ep_peer_name(ep));

    /* if there is a wireup lane, set aux_rsc_index to the stub ep resource */
    aux_rsc_index   = UCP_NULL_RESOURCE;
    wireup_msg_lane = config->key.wireup_msg_lane;
    if (wireup_msg_lane != UCP_NULL_LANE) {
        wireup_ep = ucp_ep_get_lane(ep, wireup_msg_lane);
        if (ucp_wireup_ep_test(wireup_ep)) {
            aux_rsc_index = ucp_wireup_ep_get_aux_rsc_index(wireup_ep);
        }
    }

    ucp_ep_config_print(stream, worker, ep, NULL, aux_rsc_index);
    fprintf(stream, "#\n");

    if (worker->context->config.ext.proto_enable) {
        ucs_string_buffer_init(&strb);
        ucp_proto_select_info(worker, ep->cfg_index, UCP_WORKER_CFG_INDEX_NULL,
                              &config->proto_select, 1, &strb);
        ucs_string_buffer_dump(&strb, "# ", stream);
        ucs_string_buffer_cleanup(&strb);
    }

    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);
}

void ucp_ep_print_info(ucp_ep_h ep, FILE *stream)
{
    return ucp_ep_print_info_internal(ep, "", stream);
}

void ucp_worker_mem_type_eps_print_info(ucp_worker_h worker, FILE *stream)
{
    ucs_memory_type_t mem_type;
    ucp_ep_h ep;

    ucs_memory_type_for_each(mem_type) {
        UCS_STRING_BUFFER_ONSTACK(strb, 128);

        ep = worker->mem_type_ep[mem_type];
        if (ep == NULL) {
            continue;
        }

        ucs_string_buffer_appendf(&strb, "for %s",
                                  ucs_memory_type_descs[mem_type]);
        ucp_ep_print_info_internal(ep, ucs_string_buffer_cstr(&strb), stream);
    }
}

size_t ucp_ep_config_get_zcopy_auto_thresh(size_t iovcnt,
                                           const ucs_linear_func_t *reg_cost,
                                           const ucp_context_h context,
                                           double bandwidth)
{
    double zcopy_thresh;
    double bcopy_bw = context->config.ext.bcopy_bw;

    zcopy_thresh = (iovcnt * reg_cost->c) /
                   ((1.0 / bcopy_bw) - (1.0 / bandwidth) - (iovcnt * reg_cost->m));

    if (zcopy_thresh < 0.0) {
        return SIZE_MAX;
    }

    return zcopy_thresh;
}

ucp_wireup_ep_t* ucp_ep_get_cm_wireup_ep(ucp_ep_h ep)
{
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;

    if (ep->cfg_index == UCP_WORKER_CFG_INDEX_NULL) {
        return NULL;
    }

    lane = ucp_ep_get_cm_lane(ep);
    if (lane == UCP_NULL_LANE) {
        return NULL;
    }

    uct_ep = ucp_ep_get_lane(ep, lane);
    return (uct_ep != NULL) ? ucp_wireup_ep(uct_ep) : NULL;
}

uct_ep_h ucp_ep_get_cm_uct_ep(ucp_ep_h ep)
{
    ucp_lane_index_t lane;
    ucp_wireup_ep_t *wireup_ep;

    lane = ucp_ep_get_cm_lane(ep);
    if (lane == UCP_NULL_LANE) {
        return NULL;
    }

    if (ucp_ep_get_lane(ep, lane) == NULL) {
        return NULL;
    }

    wireup_ep = ucp_ep_get_cm_wireup_ep(ep);
    return (wireup_ep == NULL) ? ucp_ep_get_lane(ep, lane) :
                                 wireup_ep->super.uct_ep;
}

int ucp_ep_is_cm_local_connected(ucp_ep_h ep)
{
    return (ucp_ep_get_cm_uct_ep(ep) != NULL) &&
           (ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED);
}

int ucp_ep_is_local_connected(ucp_ep_h ep)
{
    int is_local_connected = !!(ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED);
    ucp_wireup_ep_t *wireup_ep;
    ucp_lane_index_t i;

    if (ucp_ep_has_cm_lane(ep)) {
        /* For CM case need to check all wireup lanes because transport lanes
         * can be not connected yet. */
        for (i = 0; is_local_connected && (i < ucp_ep_num_lanes(ep)); ++i) {
            wireup_ep          = ucp_wireup_ep(ucp_ep_get_lane(ep, i));
            is_local_connected = (wireup_ep == NULL) ||
                                 (wireup_ep->flags &
                                  UCP_WIREUP_EP_FLAG_LOCAL_CONNECTED);
        }
    }

    return is_local_connected;
}

void ucp_ep_get_tl_bitmap(const ucp_ep_config_key_t *key,
                          ucp_tl_bitmap_t *tl_bitmap)
{
    ucp_lane_index_t lane;
    ucp_rsc_index_t rsc_idx;

    UCS_STATIC_BITMAP_RESET_ALL(tl_bitmap);
    for (lane = 0; lane < key->num_lanes; ++lane) {
        if (lane == key->cm_lane) {
            continue;
        }

        rsc_idx = key->lanes[lane].rsc_index;
        if (rsc_idx == UCP_NULL_RESOURCE) {
            continue;
        }

        UCS_STATIC_BITMAP_SET(tl_bitmap, rsc_idx);
    }
}

const char *ucp_ep_get_lane_info_str(ucp_ep_h ucp_ep, ucp_lane_index_t lane,
                                     ucs_string_buffer_t *lane_info_strb)
{
    ucs_string_buffer_reset(lane_info_strb);

    if (lane == UCP_NULL_LANE) {
        ucs_string_buffer_appendf(lane_info_strb, "no lane");
    } else if (lane == ucp_ep_get_cm_lane(ucp_ep)) {
        ucs_string_buffer_appendf(lane_info_strb, "lane[%d] cm", lane);
    } else {
        ucs_string_buffer_appendf(lane_info_strb,
                                  "lane[%d] " UCT_TL_RESOURCE_DESC_FMT ".%d",
                                  lane,
                                  UCT_TL_RESOURCE_DESC_ARG(
                                          ucp_ep_get_tl_rsc(ucp_ep, lane)),
                                  ucp_ep_get_path_index(ucp_ep, lane));
    }

    return ucs_string_buffer_cstr(lane_info_strb);
}

void ucp_ep_invoke_err_cb(ucp_ep_h ep, ucs_status_t status)
{
    ucs_assert(ep->ext->err_cb != NULL);

    /* Do not invoke error handler if the EP has been closed by user, or error
     * callback already called */
    if ((ep->flags & (UCP_EP_FLAG_CLOSED | UCP_EP_FLAG_ERR_HANDLER_INVOKED))) {
        return;
    }

    ucs_assert(ep->flags & UCP_EP_FLAG_USED);
    ucs_debug("ep %p: calling user error callback %p with arg %p and status %s",
              ep, ep->ext->err_cb, ep->ext->user_data,
              ucs_status_string(status));
    ucp_ep_update_flags(ep, UCP_EP_FLAG_ERR_HANDLER_INVOKED, 0);
    ep->ext->err_cb(ep->ext->user_data, ep, status);
}

int ucp_ep_is_am_keepalive(ucp_ep_h ep, ucp_rsc_index_t rsc_index, int is_p2p)
{
    return /* Not a CM lane */
            (rsc_index != UCP_NULL_RESOURCE) &&
            /* Have a remote endpoint ID to send in the keepalive active message */
            (ep->flags & UCP_EP_FLAG_REMOTE_ID) &&
            /* Transport is not connected as point-to-point */
            !is_p2p &&
            /* Transport supports active messages */
            (ucp_worker_iface(ep->worker, rsc_index)->attr.cap.flags &
             UCT_IFACE_FLAG_AM_BCOPY);
}

ucs_status_t ucp_ep_do_uct_ep_am_keepalive(ucp_ep_h ucp_ep, uct_ep_h uct_ep,
                                           ucp_rsc_index_t rsc_idx)
{
    ucp_tl_bitmap_t tl_bitmap = UCS_STATIC_BITMAP_ZERO_INITIALIZER;
    ucs_status_t status;
    ssize_t packed_len;
    struct iovec wireup_msg_iov[2];
    ucp_wireup_msg_t wireup_msg;

    ucs_assert(!(ucp_ep->flags & UCP_EP_FLAG_FAILED));

    UCS_STATIC_BITMAP_SET(&tl_bitmap, rsc_idx);

    status = ucp_wireup_msg_prepare(ucp_ep, UCP_WIREUP_MSG_EP_CHECK, &tl_bitmap,
                                    NULL, 0, 0, 0, &wireup_msg,
                                    &wireup_msg_iov[1].iov_base,
                                    &wireup_msg_iov[1].iov_len);
    if (status != UCS_OK) {
        return status;
    }

    wireup_msg_iov[0].iov_base = &wireup_msg;
    wireup_msg_iov[0].iov_len  = sizeof(wireup_msg);

    packed_len = uct_ep_am_bcopy(uct_ep, UCP_AM_ID_WIREUP,
                                 ucp_wireup_msg_pack, wireup_msg_iov,
                                 UCT_SEND_FLAG_PEER_CHECK);
    ucs_free(wireup_msg_iov[1].iov_base);
    return (packed_len > 0) ? UCS_OK : (ucs_status_t)packed_len;
}

static void ucp_ep_req_purge_send(ucp_request_t *req, ucs_status_t status)
{
    ucs_assertv(UCS_STATUS_IS_ERR(status), "req %p: status %s", req,
                ucs_status_string(status));

    if (ucp_request_memh_invalidate(req, status)) {
        return;
    }

    ucp_request_complete_and_dereg_send(req, status);
}

void ucp_ep_req_purge(ucp_ep_h ucp_ep, ucp_request_t *req,
                      ucs_status_t status, int recursive)
{
    ucp_trace_req(req, "purged with status %s (%d) on ep %p",
                  ucs_status_string(status), status, ucp_ep);

    /* RNDV GET/PUT Zcopy operations shouldn't be handled here, because they
     * don't allocate local request ID, so they are not added on a list of
     * tracked operations */
    ucs_assert((req->send.uct.func != ucp_rndv_progress_rma_get_zcopy) &&
               (req->send.uct.func != ucp_rndv_progress_rma_put_zcopy));

    /* Only send operations could have request ID allocated */
    if (!(req->flags &
          (UCP_REQUEST_FLAG_RECV_AM | UCP_REQUEST_FLAG_RECV_TAG |
           UCP_REQUEST_FLAG_RNDV_FRAG))) {
        ucp_send_request_id_release(req);
    }

    if (req->flags & (UCP_REQUEST_FLAG_SEND_AM | UCP_REQUEST_FLAG_SEND_TAG)) {
        ucs_assert(!(req->flags & UCP_REQUEST_FLAG_SUPER_VALID));
        ucs_assert(req->send.ep == ucp_ep);
        ucp_ep_req_purge_send(req, status);
    } else if (req->flags & UCP_REQUEST_FLAG_RECV_AM) {
        ucs_assert(!(req->flags & UCP_REQUEST_FLAG_SUPER_VALID));
        ucs_assert(recursive); /* Mustn't be directly contained in an EP list
                                * of tracking requests */
        ucp_datatype_iter_cleanup(&req->recv.dt_iter, 1, UCP_DT_MASK_ALL);
        ucp_request_complete_am_recv(req, status);
    } else if (req->flags & UCP_REQUEST_FLAG_RECV_TAG) {
        ucs_assert(!(req->flags & UCP_REQUEST_FLAG_SUPER_VALID));
        ucs_assert(recursive); /* Mustn't be directly contained in an EP list
                                * of tracking requests */
        ucp_datatype_iter_cleanup(&req->recv.dt_iter, 1, UCP_DT_MASK_ALL);
        ucp_request_complete_tag_recv(req, status);
    } else if (req->flags & UCP_REQUEST_FLAG_RNDV_FRAG) {
        ucs_assert(req->flags & UCP_REQUEST_FLAG_SUPER_VALID);
        ucs_assert(recursive); /* Mustn't be directly contained in an EP list
                                * of tracking requests */

        /* It means that purging started from a request responsible for sending
         * RTR, so a request is responsible for copying data from staging buffer
         * and it uses a receive part of a request */
        req->super_req->recv.remaining -= req->recv.dt_iter.length;
        if (req->super_req->recv.remaining == 0) {
            ucp_ep_req_purge(ucp_ep, ucp_request_get_super(req), status, 1);
        }

        ucp_request_put(req);
    } else if (req->flags & UCP_REQUEST_FLAG_RNDV_SEND_INTERNAL) {
        ucs_assert(req->send.ep == ucp_ep);

        ucp_proto_request_abort(req, status);
    } else if (req->send.uct.func == ucp_amo_sw_proto.progress_fetch) {
        /* Currently we don't support UCP EP request purging for proto mode */
        ucs_assert(!ucp_ep->worker->context->config.ext.proto_enable);
        ucs_assert(req->send.ep == ucp_ep);

        ucp_request_send_buffer_dereg(req);
        ucp_request_complete_send(req, status);
        ucp_ep_rma_remote_request_completed(ucp_ep);
    } else {
        ucs_assert(req->send.ep == ucp_ep);

        if (req->send.uct.func == ucp_proto_progress_rndv_rtr) {
            if (req->send.rndv.mdesc != NULL) {
                ucs_mpool_put_inline(req->send.rndv.mdesc);
            }
        } else {
            /* SW AMO/Post operations don't allocate local request ID and don't
             * need to be tracked, since they complete UCP request upon sending
             * all data to a peer. Receiving AMO/REP packets complete flush
             * requests */
            ucs_assert(req->send.uct.func != ucp_amo_sw_proto.progress_post);
        }

        ucp_ep_req_purge(ucp_ep, ucp_request_get_super(req), status, 1);
        ucp_request_put(req);
    }
}

void ucp_ep_reqs_purge(ucp_ep_h ucp_ep, ucs_status_t status)
{
    ucs_hlist_head_t *proto_reqs = &ucp_ep->ext->proto_reqs;
    ucp_ep_flush_state_t *flush_state;
    ucp_request_t *req;

    if (ucp_ep->flags & UCP_EP_FLAG_FAILED) {
        ucp_proto_request_restart_purge(ucp_ep, status);
    }

    ucp_proto_rndv_mtype_fc_ep_purge(ucp_ep, status);

    while (!ucs_hlist_is_empty(proto_reqs)) {
        req = ucs_hlist_head_elem(proto_reqs, ucp_request_t, send.list);
        if (ucp_ep->worker->context->config.ext.proto_enable) {
            ucp_proto_request_abort(req, status);
        } else {
            ucp_ep_req_purge(ucp_ep, req, status, 0);
        }
    }

    if (/* Flush state is already valid (i.e. EP doesn't exist on matching
         * context) and not invalidated yet */
        !(ucp_ep->flags & UCP_EP_FLAG_ON_MATCH_CTX)) {
        flush_state = ucp_ep_flush_state(ucp_ep);

        /* Adjust 'comp_sn' value to a value stored in 'send_sn' by emulating
         * remote completion of RMA operations because those uncompleted
         * uncompleted operations won't be completed anymore. This could be only
         * SW RMA/PUT or AMO/Post operations, because SW RMA/GET or AMO/Fetch
         * operations should already complete flush operations which are waiting
         * for completion packets */
        while (UCS_CIRCULAR_COMPARE32(flush_state->cmpl_sn, <,
                                      flush_state->send_sn)) {
            ucp_ep_rma_remote_request_completed(ucp_ep);
        }
    }

    ucp_ep_pending_rma_reqs_purge(ucp_ep, status);
}

static ucs_status_t ucp_ep_query_transport(ucp_ep_h ep, ucp_ep_attr_t *attr)
{
    ucp_worker_h worker     = ep->worker;
    ucp_ep_config_t *config = ucp_ep_config(ep);
    const uct_tl_resource_desc_t *rsc;
    ucp_transport_entry_t *transport_entry;
    size_t device_limit;
    size_t transport_limit;
    ucp_lane_index_t lane_index;
    ucp_rsc_index_t cm_idx;
    ucp_rsc_index_t rsc_index;

    /* Compute field end offsets for each field in the ucp_transport_entry_t
     * structure. */
    transport_limit = ucs_offsetof(ucp_transport_entry_t, transport_name) +
                      sizeof(transport_entry->transport_name);
    device_limit    = ucs_offsetof(ucp_transport_entry_t, device_name) +
                      sizeof(transport_entry->device_name);

    for (lane_index = 0; lane_index < ucs_min(attr->transports.num_entries,
                                              config->key.num_lanes);
         lane_index++) {
        /* Since the caller may be using a different size ucp_transport_entry_t
         * structure definition than this code, array indexing cannot be used
         * when accessing array elements. The array element's offset must be computed
         * as 'lane_index' * attr->transports.entry_size and that offset added to the
         * array's base address. */
        transport_entry =
                UCS_PTR_BYTE_OFFSET(attr->transports.entries,
                                    lane_index * attr->transports.entry_size);

        /* Each field updated in the following block must have its ending offset
         * compared to attr->transports.entry_size before the field is 
         * updated. If the field's ending offset is greater than the 
         * attr->transports.entry_size value, the field cannot be updated because
         * that will cause a storage overlay.
         */
        if (lane_index == config->key.cm_lane) {
            cm_idx = ep->ext->cm_idx;
            if (transport_limit <= attr->transports.entry_size) {
                if (cm_idx == UCP_NULL_RESOURCE) {
                    transport_entry->transport_name = "<unknown>";
                } else {
                    transport_entry->transport_name =
                            ucp_context_cm_name(worker->context, cm_idx);
                }
            }
            if (device_limit <= attr->transports.entry_size) {
                transport_entry->device_name = "";
            }
        } else {
            rsc_index = config->key.lanes[lane_index].rsc_index;
            rsc       = &worker->context->tl_rscs[rsc_index].tl_rsc;
            if (transport_limit <= attr->transports.entry_size) {
                transport_entry->transport_name = rsc->tl_name;
            }
            if (device_limit <= attr->transports.entry_size) {
                transport_entry->device_name = rsc->dev_name;
            }
        }
    }

    /* Set the number of transport/device name pairs that actually exist */
    attr->transports.num_entries = lane_index;
    return UCS_OK;
}

ucs_status_t ucp_ep_query_sockaddr(ucp_ep_h ep, ucp_ep_attr_t *attr)
{
    uct_ep_h uct_cm_ep = ucp_ep_get_cm_uct_ep(ep);
    uct_ep_attr_t uct_cm_ep_attr;
    ucs_status_t status;

    if ((uct_cm_ep == NULL) || ucp_is_uct_ep_failed(uct_cm_ep)) {
        ucs_debug("ep %p: no cm", ep);
        return UCS_ERR_NOT_CONNECTED;
    }

    memset(&uct_cm_ep_attr, 0, sizeof(uct_ep_attr_t));

    if (attr->field_mask & UCP_EP_ATTR_FIELD_LOCAL_SOCKADDR) {
        uct_cm_ep_attr.field_mask |= UCT_EP_ATTR_FIELD_LOCAL_SOCKADDR;
    }

    if (attr->field_mask & UCP_EP_ATTR_FIELD_REMOTE_SOCKADDR) {
        uct_cm_ep_attr.field_mask |= UCT_EP_ATTR_FIELD_REMOTE_SOCKADDR;
    }

    status = uct_ep_query(uct_cm_ep, &uct_cm_ep_attr);
    if (status != UCS_OK) {
        return status;
    }

    if (attr->field_mask & UCP_EP_ATTR_FIELD_LOCAL_SOCKADDR) {
        status = ucs_sockaddr_copy((struct sockaddr*)&attr->local_sockaddr,
                                   (struct sockaddr*)&uct_cm_ep_attr.local_address);
        if (status != UCS_OK) {
            return status;
        }
    }

    if (attr->field_mask & UCP_EP_ATTR_FIELD_REMOTE_SOCKADDR) {
        status = ucs_sockaddr_copy((struct sockaddr*)&attr->remote_sockaddr,
                                   (struct sockaddr*)&uct_cm_ep_attr.remote_address);
        if (status != UCS_OK) {
            return status;
        }
    }

    return UCS_OK;
}

ucs_status_t ucp_ep_query(ucp_ep_h ep, ucp_ep_attr_t *attr)
{
    ucs_status_t status;

    if (attr->field_mask & UCP_EP_ATTR_FIELD_NAME) {
#if ENABLE_DEBUG_DATA
        ucs_strncpy_safe(attr->name, ep->name, UCP_ENTITY_NAME_MAX);
#else
        ucs_snprintf_zero(attr->name, UCP_ENTITY_NAME_MAX, "%p", ep);
#endif
    }

    if (attr->field_mask &
        (UCP_EP_ATTR_FIELD_LOCAL_SOCKADDR | UCP_EP_ATTR_FIELD_REMOTE_SOCKADDR)) {
        status = ucp_ep_query_sockaddr(ep, attr);
        if (status != UCS_OK) {
            return status;
        }
    }

    if (attr->field_mask & UCP_EP_ATTR_FIELD_TRANSPORTS) {
        status = ucp_ep_query_transport(ep, attr);
        if (status != UCS_OK) {
            return status;
        }
    }

    if (attr->field_mask & UCP_EP_ATTR_FIELD_USER_DATA) {
        attr->user_data = ep->flags & UCP_EP_FLAG_USER_DATA_PARAM ? ep->ext->user_data : NULL;
    }

    return UCS_OK;
}

ucs_status_t ucp_ep_realloc_lanes(ucp_ep_h ep, unsigned new_num_lanes)
{
    int num_slow_lanes   = new_num_lanes - UCP_MAX_FAST_PATH_LANES;
    ucp_ep_ext_t *ep_ext = ep->ext;
    ucp_lane_index_t lane;
    unsigned old_num_lanes;
    uct_ep_h *tmp;

    if (num_slow_lanes <= 0) {
        ucs_free(ep_ext->uct_eps);
        ep_ext->uct_eps = NULL;
        return UCS_OK;
    }

    tmp = ucs_realloc(ep_ext->uct_eps,
                      num_slow_lanes * sizeof(*ep_ext->uct_eps),
                      "ucp_slow_lanes");
    if (tmp == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    ep_ext->uct_eps = tmp;

    old_num_lanes = (ep->cfg_index != UCP_WORKER_CFG_INDEX_NULL) ?
                            ucp_ep_num_lanes(ep) :
                            0;

    for (lane = old_num_lanes; lane < new_num_lanes; ++lane) {
        if (lane < UCP_MAX_FAST_PATH_LANES) {
            ucp_ep_set_lane(ep, lane, NULL);
        } else {
            /* Slow-lane storage was just reallocated and is not initialized,
             * so avoid reading it in ucp_ep_set_lane(). */
            ep_ext->uct_eps[lane - UCP_MAX_FAST_PATH_LANES] = NULL;
        }
    }

    return UCS_OK;
}

static void
ucp_ep_select_short_init(ucp_worker_h worker, ucp_worker_cfg_index_t cfg_index,
                         unsigned feature_flag, ucp_operation_id_t op_id,
                         unsigned proto_flags, ucp_lane_index_t exp_lane,
                         ucp_memtype_thresh_t *max_eager_short)
{
    ucp_ep_config_t *ep_config = ucp_worker_ep_config(worker, cfg_index);
    ucp_proto_select_short_t proto_short;

    if (worker->context->config.features & feature_flag) {
        ucp_proto_select_short_init(worker, &ep_config->proto_select,
                                    cfg_index, UCP_WORKER_CFG_INDEX_NULL,
                                    op_id, proto_flags, &proto_short);

        /* Short protocol should be either disabled, or use expected lane */
        ucs_assertv((proto_short.max_length_host_mem < 0) ||
                    (proto_short.lane == exp_lane),
                    "max_length_host_mem %ld, lane %d",
                    proto_short.max_length_host_mem, proto_short.lane);
    } else {
        ucp_proto_select_short_disable(&proto_short);
    }

    max_eager_short->memtype_off = proto_short.max_length_unknown_mem;
    max_eager_short->memtype_on  = proto_short.max_length_host_mem;
}

void ucp_ep_config_proto_short_lazy_init(ucp_worker_h worker,
                                         ucp_worker_cfg_index_t cfg_index)
{
    ucp_ep_config_t *ep_config = ucp_worker_ep_config(worker, cfg_index);
    ucp_ep_config_key_t *key   = &ep_config->key;
    ucp_memtype_thresh_t *tag_max_short;
    ucp_lane_index_t tag_exp_lane;
    unsigned tag_proto_flags;

    if (ep_config->proto_init_flags & UCP_EP_PROTO_SHORT_INITIALIZED) {
        return;
    }

    ep_config->proto_init_flags |= UCP_EP_PROTO_SHORT_INITIALIZED;

    if (ucp_ep_config_key_has_tag_lane(key)) {
        tag_proto_flags = UCP_PROTO_FLAG_TAG_SHORT;
        tag_max_short   = &ep_config->tag.offload.max_eager_short;
        tag_exp_lane    = key->tag_lane;
    } else {
        tag_proto_flags = UCP_PROTO_FLAG_AM_SHORT;
        tag_max_short   = &ep_config->tag.max_eager_short;
        tag_exp_lane    = key->am_lane;
    }

    ucp_ep_select_short_init(worker, cfg_index,
                             UCP_FEATURE_TAG, UCP_OP_ID_TAG_SEND,
                             tag_proto_flags, tag_exp_lane, tag_max_short);

    ucp_ep_select_short_init(worker, cfg_index,
                             UCP_FEATURE_AM, UCP_OP_ID_AM_SEND,
                             UCP_PROTO_FLAG_AM_SHORT, key->am_lane,
                             &ep_config->am_u.max_eager_short);

    ucp_ep_select_short_init(worker, cfg_index,
                             UCP_FEATURE_AM, UCP_OP_ID_AM_SEND_REPLY,
                             UCP_PROTO_FLAG_AM_SHORT, key->am_lane,
                             &ep_config->am_u.max_reply_eager_short);
}

void ucp_ep_set_cfg_index(ucp_ep_h ep, ucp_worker_cfg_index_t cfg_index,
                          int reactivate)
{
    if (reactivate) {
        ucp_ep_config_reactivate_worker_ifaces(ep->worker, ep->cfg_index,
                                               cfg_index);
    }

    ucs_trace("ep %p: set cfg_index %u -> %u", ep, ep->cfg_index, cfg_index);
    ep->cfg_index = cfg_index;
    ep->am_lane   = ucp_ep_config(ep)->key.am_lane;
}

unsigned ucp_ep_err_mode_init_flags(ucp_err_handling_mode_t err_mode)
{
    switch (err_mode) {
    case UCP_ERR_HANDLING_MODE_NONE:
        return 0;
    case UCP_ERR_HANDLING_MODE_PEER:
        return UCP_EP_INIT_ERR_MODE_PEER_FAILURE;
    case UCP_ERR_HANDLING_MODE_FAILOVER:
        return UCP_EP_INIT_ERR_MODE_FAILOVER_MASK;
    default:
        ucs_fatal("invalid error handling mode: %d", err_mode);
    }
}

ucp_lane_map_t ucp_ep_config_get_failed_lanes(const ucp_ep_config_key_t *key)
{
    ucp_lane_map_t failed_lanes = 0;
    ucp_lane_index_t lane;

    for (lane = 0; lane < key->num_lanes; ++lane) {
        if (key->lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_FAILED)) {
            failed_lanes |= UCS_BIT(lane);
        }
    }

    return failed_lanes;
}

static ucs_status_t ucp_rkey_update_config(ucp_rkey_h rkey, ucp_ep_h ep)
{
    ucp_worker_h worker = ep->worker;
    ucp_rkey_config_t *rkey_cfg;
    ucs_status_t status;

    status = ucp_worker_rkey_resolve_ep_config(worker, rkey->cfg_index,
                                               ep->cfg_index, &rkey->cfg_index);
    if (status != UCS_OK) {
        return status;
    }

    rkey_cfg                            = ucp_rkey_config(worker, rkey);
    rkey_cfg->proto_select.worker_epoch = worker->epoch;
    return UCS_OK;
}

ucs_status_t ucp_ep_update_rkey_config(ucp_ep_h ep, ucp_rkey_h rkey)
{
    ucp_worker_cfg_index_t old_cfg_index = ep->cfg_index;
    ucs_status_t status;

    status = ucp_ep_reconfig_internal(ep, 0);
    if (status != UCS_OK) {
        return status;
    }

    ucp_ep_config_reactivate_worker_ifaces(ep->worker, old_cfg_index,
                                           ep->cfg_index);
    return ucp_rkey_update_config(rkey, ep);
}
