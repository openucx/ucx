/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_WIREUP_H_
#define UCP_WIREUP_H_

#include <ucp/api/ucp.h>
#include <ucp/core/ucp_context.h>
#include <ucp/core/ucp_ep.h>
#include <ucp/wireup/address.h>
#include <uct/api/uct.h>
#include <ucs/arch/bitops.h>


/**
 * Flags for wireup select criteria, that include mandatory and optional flags
 */
typedef struct {
    /* All flags specified by this field must be set. */
    uint64_t mandatory;

    /* In addition to all mandatory flags, at least one of the flags
       defined by it must be present. */
    uint64_t optional;
} ucp_wireup_select_flags_t;


/* Peer name to show when we don't have debug information, or the name was not
 * packed in the worker address */
#define UCP_WIREUP_EMPTY_PEER_NAME  "<no debug data>"

#define UCP_WIREUP_UCT_EVENT_CAP_FLAGS \
    (UCT_IFACE_FLAG_EVENT_SEND_COMP | UCT_IFACE_FLAG_EVENT_RECV)

#define UCP_WIREUP_UCT_INFO_SIZE 256


/**
 * Wireup message types
 */
enum {
    UCP_WIREUP_MSG_PRE_REQUEST,
    UCP_WIREUP_MSG_REQUEST,
    UCP_WIREUP_MSG_REPLY,
    UCP_WIREUP_MSG_ACK,
    UCP_WIREUP_MSG_EP_CHECK,
    UCP_WIREUP_MSG_EP_REMOVED,
    UCP_WIREUP_MSG_REPLY_RECONFIG,
    UCP_WIREUP_MSG_LANES_ADDR_REQUEST,
    UCP_WIREUP_MSG_LANES_ADDR_REPLY,
    UCP_WIREUP_MSG_LANES_ADDR_ACK,
    UCP_WIREUP_MSG_LANES_READY,

    UCP_WIREUP_MSG_LAST
};


/**
 * Calculates a score of a potential transport. Used both for the primary
 * selection score and for the tiebreak score.
 *
 * @param [in]  wiface            UCP worker iface.
 * @param [in]  md_attr           Local MD attributes.
 * @param [in]  unpacked_addr     The whole remote address unpacked.
 * @param [in]  remote_addr       Remote transport address info and attributes.
 * @param [in]  is_prioritized_ep Endpoint is prioritized.
 * @param [in]  arg               Custom argument.
 *
 * @return Transport score, the higher the better.
 */
typedef double (*ucp_wireup_calc_score_func_t)(
        const ucp_worker_iface_t *wiface, const uct_md_attr_v2_t *md_attr,
        const ucp_unpacked_address_t *unpacked_addr,
        const ucp_address_entry_t *remote_addr, int is_prioritized_ep,
        void *arg);


/**
 * Criteria for transport selection.
 */
typedef struct {
    /* Name of the criteria for debugging */
    const char                   *title;

    /* Required local MD flags */
    uint64_t                     local_md_flags;

    /* Required local component flags */
    uint64_t                     local_cmpt_flags;

    /* Required local interface flags */
    ucp_wireup_select_flags_t    local_iface_flags;

    /* Required remote interface flags */
    ucp_wireup_select_flags_t    remote_iface_flags;

    /* Required local event flags */
    uint64_t                     local_event_flags;

    /* Required remote event flags */
    uint64_t                     remote_event_flags;

    /* Mandatory memory types for allocation */
    uint64_t                     alloc_mem_types;

    /* Required support of keepalive mechanism */
    int                          is_keepalive;

    /* Calculates the primary selection score of a potential transport. */
    ucp_wireup_calc_score_func_t calc_score;

    /* Calculates the tiebreak score, used to choose between candidates whose
     * @ref calc_score values are close. May be NULL, which disables
     * tiebreaking (single-score selection). */
    ucp_wireup_calc_score_func_t calc_tiebreak;

    /* Custom argument of @a calc_score function */
    void                         *arg;

    /* Custom argument of @a calc_tiebreak function */
    void                         *tiebreak_arg;

    /* Maximum relative primary-score difference for tiebreak candidates.
     * Zero allows only scores equal according to ucs_fp_compare(). */
    double                       score_tolerance;

    /* Minimal lane bandwidth: candidates whose local or remote interface
     * bandwidth is lower are not selected. Zero disables the check. */
    double                       min_lane_bw;

    /* Flags that describe TL specifics */
    uint8_t                      tl_rsc_flags;

    ucp_tl_iface_atomic_flags_t  local_atomic_flags;

    ucp_tl_iface_atomic_flags_t  remote_atomic_flags;
    ucp_lane_type_t              lane_type;
} ucp_wireup_criteria_t;


/**
 * Packet structure for wireup requests.
 */
typedef struct ucp_wireup_msg {
    uint8_t                type; /* Message type */
    uint8_t                err_mode; /* Peer error handling mode defined in
                                        @ucp_err_handling_mode_t */
    ucp_ep_match_conn_sn_t conn_sn; /* Connection sequence number */
    uint64_t               src_ep_id; /* Endpoint ID of source */
    uint64_t               dst_ep_id; /* Endpoint ID of destination, can be
                                         UCS_PTR_MAP_KEY_INVALID */
    /* packed addresses or @ref ucp_wireup_msg_lanes_addrs_t follow */
} UCS_S_PACKED ucp_wireup_msg_t;


typedef struct ucp_wireup_msg_lanes_info_t {
    /* Lanes the sender asked about. Empty in a REQUEST, which answers nothing.
     * When the token trailer is present, these are also the RX-token lanes. */
    ucp_lane_map_t         requested_lane_map;
    /* Lanes whose addresses are carried here. When the token trailer is
     * present, these are also the TX-token lanes. */
    ucp_lane_map_t         provided_lane_map;
    /* @ref ucp_wireup_msg_tokens_info_t (only towards peers of release version
     * UCP_MIN_DST_VERSION_WIREUP_ADDR_TOKEN and above), then packed addresses
     * follow */
} UCS_S_PACKED ucp_wireup_msg_lanes_info_t;


/*
 * Token trailer of a LANES_ADDR message. Both peers decide whether it is part
 * of the message by the release version of the remote peer, kept in
 * ucp_ep_config_key_t::dst_version, so no flag is needed on the wire.
 */
typedef struct ucp_wireup_msg_tokens_info_t {
    /* Exchange generation, echoed by the peer in its answers, to be matched
     * against the tokens once they are carried. Starts from 1, so that 0 tells
     * the receiver the message came without a trailer at all. */
    uint32_t request_id;
    /* uint8_t tx_lengths[popcount(provided_lane_map)] followed by the TX
     * tokens, then uint8_t rx_lengths[popcount(requested_lane_map)] followed by
     * the RX tokens, then the packed addresses. A zero length means that lane
     * has no token. TX tokens belong to provided lanes and RX tokens to
     * requested lanes. */
} UCS_S_PACKED ucp_wireup_msg_tokens_info_t;


/* Entries follow the lane bitmap in increasing lane order. Each echoes the
 * latest address requests associated with the connected endpoints. */
typedef struct {
    uint32_t src_request_id;
    uint32_t dst_request_id;
} UCS_S_PACKED ucp_wireup_lane_ready_t;


typedef struct {
    ucp_lane_map_t          lanes;
    ucp_wireup_lane_ready_t eps[];
} UCS_S_PACKED ucp_wireup_msg_lanes_ready_t;


/* Notify peer of lanes whose local connection and auxiliary probe succeeded. */
ucs_status_t ucp_wireup_send_lanes_ready(ucp_ep_h ep, ucp_lane_map_t lanes);


typedef struct {
    double          score;
    double          tiebreak;
    double          bandwidth;
    unsigned        addr_index;
    unsigned        path_index;
    ucp_rsc_index_t rsc_index;
    uint8_t         priority;
} ucp_wireup_select_info_t;


ucs_status_t ucp_wireup_send_request(ucp_ep_h ep);

ucs_status_t ucp_wireup_send_pre_request(ucp_ep_h ep);

ucs_status_t ucp_wireup_connect_remote(ucp_ep_h ep, ucp_lane_index_t lane);

ucs_status_t
ucp_wireup_select_aux_transport(ucp_ep_h ep, unsigned ep_init_flags,
                                ucp_tl_bitmap_t tl_bitmap,
                                const ucp_unpacked_address_t *remote_address,
                                uint64_t local_dev_bitmap,
                                uint64_t remote_dev_bitmap,
                                ucp_wireup_select_info_t *select_info);

double ucp_wireup_amo_score_func(const ucp_worker_iface_t *wiface,
                                 const uct_md_attr_v2_t *md_attr,
                                 const ucp_unpacked_address_t *unpacked_address,
                                 const ucp_address_entry_t *remote_addr,
                                 int is_prioritized_ep, void *arg);

size_t ucp_wireup_msg_pack(void *dest, void *arg);

const char* ucp_wireup_msg_str(uint8_t msg_type);

/**
 * Progress function of a wireup message request.
 *
 * @return UCS_OK if the request is completed, including when sending failed
 *         and the lanes were failed, or UCS_ERR_NO_RESOURCE if it should stay
 *         pending. Other statuses are not returned, since a failed send may
 *         destroy the wireup EP holding the request in its pending queue.
 */
ucs_status_t ucp_wireup_msg_progress(uct_pending_req_t *self);

ucs_status_t
ucp_wireup_msg_prepare(ucp_ep_h ep, uint8_t type,
                       const ucp_tl_bitmap_t *tl_bitmap,
                       const ucp_lane_index_t *lanes2remote,
                       ucp_lane_map_t requested_lane_map,
                       ucp_lane_map_t provided_lane_map,
                       ucp_wireup_msg_t *msg_hdr, void **address_p,
                       size_t *address_length_p);

int ucp_wireup_msg_ack_cb_pred(const ucs_callbackq_elem_t *elem, void *arg);

int ucp_wireup_is_reachable(ucp_ep_h ep, unsigned ep_init_flags,
                            ucp_rsc_index_t rsc_index,
                            const ucp_address_entry_t *ae,
                            char *info_str, size_t info_str_size);

ucs_status_t ucp_wireup_init_lanes(ucp_ep_h ep, unsigned ep_init_flags,
                                   const ucp_tl_bitmap_t *local_tl_bitmap,
                                   const ucp_unpacked_address_t *remote_address,
                                   unsigned *addr_indices,
                                   int *am_need_flush_p);

ucs_status_t
ucp_wireup_select_lanes(ucp_ep_h ep, unsigned ep_init_flags,
                        ucp_tl_bitmap_t tl_bitmap,
                        const ucp_unpacked_address_t *remote_address,
                        unsigned *addr_indices, ucp_ep_config_key_t *key,
                        int show_error);

void ucp_wireup_replay_pending_requests(ucp_ep_h ucp_ep,
                                        ucs_queue_head_t *tmp_pending_queue);

/* add flags to all wireup_ep->flags */
void ucp_wireup_update_flags(ucp_ep_h ep, ucp_lane_map_t lanes,
                             uint32_t new_flags);

/* Advance recovery lanes after local and peer readiness changes. */
void ucp_wireup_recovery_progress(ucp_ep_h ep);

void ucp_wireup_remote_connected(ucp_ep_h ep);

unsigned ucp_ep_init_flags(const ucp_worker_h worker,
                           const ucp_ep_params_t *params);


/**
 * @brief Convert error handling mode to endpoint initialization flags.
 *
 * @param [in] err_mode Error handling mode.
 *
 * @return Endpoint initialization flags.
 */
 unsigned ucp_ep_err_mode_init_flags(ucp_err_handling_mode_t err_mode);


int ucp_wireup_connect_p2p(ucp_worker_h worker, ucp_rsc_index_t rsc_index,
                           int has_cm_lane);

ucs_status_t
ucp_wireup_connect_local(ucp_ep_h ep,
                         const ucp_unpacked_address_t *remote_address,
                         const ucp_lane_index_t *lanes2remote);

uct_ep_h ucp_wireup_extract_lane(ucp_ep_h ep, ucp_lane_index_t lane);

unsigned ucp_wireup_eps_progress(void *arg);


/* One lane's token in a LANES_ADDR trailer. Indexed by lane, not by the
 * position in the length array. A zero length means the lane has no token. */
typedef struct ucp_wireup_lane_token {
    const void *token;
    uint8_t     len;
} ucp_wireup_lane_token_t;


/**
 * Send a LANES_ADDR_REQUEST/REPLY/ACK wireup message over the AM lane, packing
 * addresses for the lanes in @a provided_lane_map. @a request_id identifies the
 * exchange and is echoed by the peer. @a rx_tokens supplies the RX section,
 * indexed by lane; NULL sends an empty one. The TX section is the snapshotted
 * token of each provided lane that was published for @a request_id.
 */
void ucp_wireup_send_lanes_addr_msg(
        ucp_ep_h ep, uint8_t msg_type, ucp_lane_map_t requested_lane_map,
        ucp_lane_map_t provided_lane_map, uint32_t request_id,
        const ucp_wireup_lane_token_t *rx_tokens);


/* Drop @a lanes from a parked LANES_ADDR reply. The reply is sent once
 * nothing is waiting. */
void ucp_wireup_tf_reply_lanes_failed(ucp_ep_h ep, ucp_lane_map_t lanes);


/* Drop a LANES_ADDR reply that is still waiting for error completions. */
void ucp_wireup_tf_reply_discard(ucp_ep_h ep);


/* Parse one token section into per-lane slots. @a slots may be NULL to only
 * measure the section, which is what @ref ucp_wireup_skip_token_section does.
 * gtest feeds both helpers crafted buffers. */
ucs_status_t
ucp_wireup_read_token_section(ucp_lane_map_t lane_map, const void *section,
                              size_t avail, size_t *consumed_p,
                              ucp_wireup_lane_token_t *slots);

ucs_status_t
ucp_wireup_skip_token_section(ucp_lane_map_t lane_map, const void *section,
                              size_t avail, size_t *consumed_p);


/**
 * Find the remote p2p address entry for @a remote_lane (used by lane recovery).
 */
ucs_status_t
ucp_wireup_find_remote_p2p_addr(ucp_ep_h ep, ucp_lane_index_t remote_lane,
                                const ucp_unpacked_address_t *remote_address,
                                const ucp_address_entry_t **address_entry_p,
                                const ucp_address_entry_ep_addr_t **ep_entry_p);


/**
 * Create a fully-connected CONNECT_TO_IFACE UCT endpoint from @a address.
 */
ucs_status_t ucp_wireup_iface_ep_create(ucp_worker_iface_t *wiface,
                                        const ucp_address_entry_t *address,
                                        unsigned path_index,
                                        uct_ep_h *uct_ep_p);


double ucp_wireup_iface_lat_distance_v1(const ucp_worker_iface_t *wiface);

double ucp_wireup_iface_lat_distance_v2(const ucp_worker_iface_t *wiface,
                                        int is_prioritized_ep);

double ucp_wireup_iface_bw_distance(const ucp_worker_iface_t *wiface);

int ucp_wireup_is_lane_connected(ucp_ep_h ep, ucp_lane_index_t lane,
                                 const ucp_address_entry_t *addr_entry);

static inline int ucp_wireup_lane_types_has_fast_path(ucp_lane_map_t lane_types)
{
    return lane_types &
           (UCS_BIT(UCP_LANE_TYPE_AM) | UCS_BIT(UCP_LANE_TYPE_RMA) |
            UCS_BIT(UCP_LANE_TYPE_AMO) | UCS_BIT(UCP_LANE_TYPE_CM) |
            UCS_BIT(UCP_LANE_TYPE_TAG));
}

static inline int ucp_wireup_lane_type_is_fast_path(ucp_lane_type_t lane_type)
{
    return ucp_wireup_lane_types_has_fast_path(UCS_BIT(lane_type));
}

static inline double ucp_wireup_fp8_pack_unpack_latency(double latency)
{
    return UCS_FP8_PACK_UNPACK(LATENCY, latency * UCS_NSEC_PER_SEC) /
           UCS_NSEC_PER_SEC;
}

#endif
