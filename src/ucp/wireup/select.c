/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Los Alamos National Security, LLC. 2019 ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "wireup.h"
#include "wireup_cm.h"
#include "address.h"

#include <ucs/algorithm/qsort_r.h>
#include <ucs/datastruct/array.h>
#include <ucs/datastruct/queue.h>
#include <ucs/sys/sock.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucp/core/ucp_ep.inl>
#include <string.h>
#include <inttypes.h>
#include <math.h>

#define UCP_WIREUP_RMA_BW_TEST_MSG_SIZE    262144
#define UCP_WIREUP_MAX_FLAGS_STRING_SIZE   50
#define UCP_WIREUP_PATH_INDEX_UNDEFINED    UINT_MAX
#define UCP_WIREUP_KA_SCORE_TOLERANCE      0.02
#define UCP_WIREUP_NO_SCORE_TIEBREAK       (-1.0)

/* Factor applied to the RMA_BW score of a same-device loopback lane when its
 * device's peer-to-peer traffic goes through the root complex. It is small
 * enough to outweigh any bandwidth difference from device distances (e.g. to
 * the GPU of the process), so the RMA_BW selection pairs different devices
 * first. ucp_wireup_add_rma_bw_same_device_lanes() then adds the loopback
 * lanes for host memory. Scaling the score rather than the bandwidth keeps
 * the gaps between the transports of a device above the tolerance of
 * ucs_fp_compare(), so a tie does not select the first one. */
#define UCP_WIREUP_P2P_REDIRECT_SCORE_RATIO     1e-3

/* 6 for the string format constant length */
#define UCP_WIREUP_TLS_INFO_SIZE       (UCP_WIREUP_UCT_INFO_SIZE + \
                                        UCT_TL_NAME_MAX + UCT_DEVICE_NAME_MAX + 6)

#define UCP_WIREUP_CHECK_AMO_FLAGS(_ae, _criteria, _context, _addr_index, _op, _size)      \
    if (!ucs_test_all_flags((_ae)->iface_attr.atomic.atomic##_size._op##_flags,            \
                            (_criteria)->remote_atomic_flags.atomic##_size._op##_flags)) { \
        char desc[256];                                                                    \
        ucs_trace("addr[%d] %s: no %s", (_addr_index),                                     \
                  ucp_find_tl_name_by_csum((_context), (_ae)->tl_name_csum),               \
                  ucp_wireup_get_missing_amo_flag_desc_##_op(                              \
                      (_ae)->iface_attr.atomic.atomic##_size._op##_flags,                  \
                      (_criteria)->remote_atomic_flags.atomic##_size._op##_flags,          \
                      (_size), desc, sizeof(desc)));                                       \
        continue;                                                                          \
    }

typedef struct ucp_wireup_atomic_flag {
    const char *name;
    const char *fetch;
} ucp_wireup_atomic_flag_t;


typedef struct {
    ucp_rsc_index_t      rsc_index;
    unsigned             addr_index;
    unsigned             path_index;
    ucp_md_index_t       dst_md_index;
    ucs_sys_device_t     dst_sys_dev;
    ucp_lane_type_mask_t lane_types;
    uint8_t              port_speed;
    size_t               seg_size;
    double               score[UCP_LANE_TYPE_LAST];
} ucp_wireup_lane_desc_t;


typedef struct {
    ucp_wireup_criteria_t criteria;
    uint64_t              local_dev_bitmap;
    uint64_t              remote_dev_bitmap;
    unsigned              max_lanes;
} ucp_wireup_select_bw_info_t;


/* Lanes per device, at most UCP_MAX_LANES + 1, as asserted in
 * ucp_wireup_add_bw_lanes_pairwise() */
typedef struct {
    uint8_t local[UCP_MAX_RESOURCES];
    uint8_t remote[UCP_MAX_RESOURCES];
    uint8_t local_skip[UCP_MAX_RESOURCES];
    uint8_t remote_skip[UCP_MAX_RESOURCES];
} ucp_wireup_dev_usage_count;


/* Device of a same-host endpoint which gets lanes looping back through it */
typedef struct {
    ucs_sys_device_t sys_dev;          /* Local system device */
    ucp_rsc_index_t  dev_index;        /* Local device index */
    ucp_rsc_index_t  remote_dev_index; /* Same device in the remote address */
} ucp_wireup_same_device_t;


/**
 * Global parameters for lanes selection during UCP wireup procedure
 */
typedef struct {
    ucp_ep_h                      ep;               /* UCP Endpoint */
    unsigned                      ep_init_flags;    /* Endpoint init flags */
    ucp_tl_bitmap_t               tl_bitmap;        /* TLs bitmap which can be selected */
    const ucp_unpacked_address_t  *address;         /* Remote addresses */
    int                           allow_am;         /* Shows whether emulation over AM
                                                     * is allowed or not for RMA/AMO */
    int                           show_error;       /* Global flag that controls showing
                                                     * errors from a selecting transport
                                                     * procedure */
} ucp_wireup_select_params_t;

/**
 * Context for lanes selection during UCP wireup procedure
 */
typedef struct {
    ucp_wireup_lane_desc_t    lane_descs[UCP_MAX_LANES]; /* Array of active lanes that are
                                                          * found during selection */
    ucp_lane_index_t          num_lanes;                 /* Number of active lanes */
    unsigned                  ucp_ep_init_flags;         /* Endpoint init extra flags */
    ucp_tl_bitmap_t           tl_bitmap;                 /* TL bitmap of selected resources */
} ucp_wireup_select_context_t;

UCS_ARRAY_DECLARE_TYPE(ucp_proto_select_info_array_t, unsigned,
                       ucp_wireup_select_info_t);

static const char *ucp_wireup_cmpt_flags[] = {
    [ucs_ilog2(UCT_COMPONENT_FLAG_RKEY_PTR)]     = "obtain remote memory pointer",
};

static const char *ucp_wireup_md_flags[] = {
    [ucs_ilog2(UCT_MD_FLAG_ALLOC)]               = "memory allocation",
    [ucs_ilog2(UCT_MD_FLAG_REG)]                 = "memory registration",
    [ucs_ilog2(UCT_MD_FLAG_INVALIDATE)]          = "memory invalidation",
    [ucs_ilog2(UCT_MD_FLAG_INVALIDATE_RMA)]      = "RMA memory invalidation"
};

static const char *ucp_wireup_iface_flags[] = {
    [ucs_ilog2(UCT_IFACE_FLAG_AM_SHORT)]         = "am short",
    [ucs_ilog2(UCT_IFACE_FLAG_AM_BCOPY)]         = "am bcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_AM_ZCOPY)]         = "am zcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_PUT_SHORT)]        = "put short",
    [ucs_ilog2(UCT_IFACE_FLAG_PUT_BCOPY)]        = "put bcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_PUT_ZCOPY)]        = "put zcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_GET_SHORT)]        = "get short",
    [ucs_ilog2(UCT_IFACE_FLAG_GET_BCOPY)]        = "get bcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_GET_ZCOPY)]        = "get zcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE)] = "peer failure handler",
    [ucs_ilog2(UCT_IFACE_FLAG_CONNECT_TO_IFACE)] = "connect to iface",
    [ucs_ilog2(UCT_IFACE_FLAG_CONNECT_TO_EP)]    = "connect to ep",
    [ucs_ilog2(UCT_IFACE_FLAG_AM_DUP)]           = "full reliability",
    [ucs_ilog2(UCT_IFACE_FLAG_CB_SYNC)]          = "sync callback",
    [ucs_ilog2(UCT_IFACE_FLAG_CB_ASYNC)]         = "async callback",
    [ucs_ilog2(UCT_IFACE_FLAG_PENDING)]          = "pending",
    [ucs_ilog2(UCT_IFACE_FLAG_TAG_EAGER_SHORT)]  = "tag eager short",
    [ucs_ilog2(UCT_IFACE_FLAG_TAG_EAGER_BCOPY)]  = "tag eager bcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_TAG_EAGER_ZCOPY)]  = "tag eager zcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_TAG_RNDV_ZCOPY)]   = "tag rndv zcopy",
    [ucs_ilog2(UCT_IFACE_FLAG_EP_CHECK)]         = "ep check",
    [ucs_ilog2(UCT_IFACE_FLAG_EP_KEEPALIVE)]     = "ep keepalive",
    [ucs_ilog2(UCT_IFACE_FLAG_DEVICE_EP)]        = "device ep",
    [ucs_ilog2(UCT_IFACE_FLAG_ATOMIC_DEVICE)]    = "device atomic"
};

static const char *ucp_wireup_event_flags[] = {
    [ucs_ilog2(UCT_IFACE_FLAG_EVENT_SEND_COMP)] = "send completion event",
    [ucs_ilog2(UCT_IFACE_FLAG_EVENT_RECV)]      = "tag or active message event",
    [ucs_ilog2(UCT_IFACE_FLAG_EVENT_RECV_SIG)]  = "signaled message event"
};

static const char *ucp_wireup_peer_flags[] = {
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_CONNECT_TO_IFACE)] = "connect to iface",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_AM_SYNC)]          = "am sync callback",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_CB_ASYNC)]         = "async callback",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_PUT)]              = "put",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_GET)]              = "get",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_TAG_EAGER)]        = "tag_eager",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_TAG_RNDV)]         = "tag_rndv",
    [ucs_ilog2(UCP_ADDR_IFACE_FLAG_EVENT_RECV)]       = "tag_am_recv_event"
};

static ucp_wireup_atomic_flag_t ucp_wireup_atomic_desc[] = {
     [UCT_ATOMIC_OP_ADD]   = {.name = "add",   .fetch = "fetch-"},
     [UCT_ATOMIC_OP_AND]   = {.name = "and",   .fetch = "fetch-"},
     [UCT_ATOMIC_OP_OR]    = {.name = "or",    .fetch = "fetch-"},
     [UCT_ATOMIC_OP_XOR]   = {.name = "xor",   .fetch = "fetch-"},
     [UCT_ATOMIC_OP_SWAP]  = {.name = "swap",  .fetch = ""},
     [UCT_ATOMIC_OP_CSWAP] = {.name = "cswap", .fetch = ""}
};


static const char *
ucp_wireup_get_missing_flag_desc(uint64_t flags, uint64_t required_flags,
                                 const char ** flag_descs)
{
    ucs_assert((required_flags & (~flags)) != 0);
    return flag_descs[ucs_ffs64(required_flags & (~flags))];
}

static const char *
ucp_wireup_get_missing_amo_flag_desc(uint64_t flags, uint64_t required_flags,
                                     int op_size, int fetch, char *buf, size_t len)
{
    int idx;

    ucs_assert((required_flags & (~flags)) != 0);

    idx = ucs_ffs64(required_flags & (~flags));

    snprintf(buf, len, "%d-bit atomic %s%s", op_size,
             fetch ? ucp_wireup_atomic_desc[idx].fetch : "",
             ucp_wireup_atomic_desc[idx].name);

    return buf;
}

static const char *
ucp_wireup_get_missing_amo_flag_desc_op(uint64_t flags, uint64_t required_flags,
                                        int op_size, char *buf, size_t len)
{
    return ucp_wireup_get_missing_amo_flag_desc(flags, required_flags, op_size, 0, buf, len);
}

static const char *
ucp_wireup_get_missing_amo_flag_desc_fop(uint64_t flags, uint64_t required_flags,
                                         int op_size, char *buf, size_t len)
{
    return ucp_wireup_get_missing_amo_flag_desc(flags, required_flags, op_size, 1, buf, len);
}

static void ucp_wireup_init_select_flags(ucp_wireup_select_flags_t *flags,
                                         uint64_t mandatory, uint64_t optional)
{
    flags->mandatory = mandatory;
    flags->optional  = optional;
}

static int
ucp_wireup_test_select_flags(const ucp_wireup_select_flags_t *select_flags,
                             uint64_t flags, const char **flag_descs,
                             ucs_string_buffer_t *missing_flags_str)
{
    /* Check all mandatory flags are set */
    if (!ucs_test_all_flags(flags, select_flags->mandatory)) {
        const char *desc = ucp_wireup_get_missing_flag_desc(
                flags, select_flags->mandatory, flag_descs);

        /* Format message with the first missing flag */
        ucs_string_buffer_appendf(missing_flags_str, "no %s", desc);
        return 0;
    }

    /* Check if any optional flags are set */
    if (select_flags->optional && !(select_flags->optional & flags)) {
        /* Format message with a list of missing flags */
        ucs_string_buffer_appendf(missing_flags_str, "no ");
        ucs_string_buffer_append_flags(missing_flags_str,
                                       select_flags->optional, flag_descs);
        return 0;
    }

    return 1;
}

static int
ucp_wireup_check_select_flags(const uct_tl_resource_desc_t *resource,
                              uint64_t flags,
                              const ucp_wireup_select_flags_t *select_flags,
                              const char *title, const char **flag_descs,
                              char *reason, size_t max)
{
    UCS_STRING_BUFFER_ONSTACK(missing_flags_str,
                              UCP_WIREUP_MAX_FLAGS_STRING_SIZE);

    if (!ucp_wireup_test_select_flags(select_flags, flags, flag_descs,
                                      &missing_flags_str)) {
        ucs_trace(UCT_TL_RESOURCE_DESC_FMT " : not suitable for %s, %s",
                  UCT_TL_RESOURCE_DESC_ARG(resource), title,
                  ucs_string_buffer_cstr(&missing_flags_str));

        ucs_snprintf_safe(reason, max, UCT_TL_RESOURCE_DESC_FMT " - %s",
                          UCT_TL_RESOURCE_DESC_ARG(resource),
                          ucs_string_buffer_cstr(&missing_flags_str));
        return 0;
    }

    return 1;
}

static int ucp_wireup_check_flags(const uct_tl_resource_desc_t *resource,
                                  uint64_t flags, uint64_t select_flags,
                                  const char *title, const char **flag_descs,
                                  char *reason, size_t max)
{
    ucp_wireup_select_flags_t req;

    ucp_wireup_init_select_flags(&req, select_flags, 0);
    return ucp_wireup_check_select_flags(resource, flags, &req, title,
                                         flag_descs, reason, max);
}

static int ucp_wireup_check_amo_flags(const uct_tl_resource_desc_t *resource,
                                      uint64_t flags, uint64_t required_flags,
                                      int op_size, int fetch,
                                      const char *title, char *reason,
                                      size_t max)
{
    char missing_flag_desc[256];

    if (ucs_test_all_flags(flags, required_flags)) {
        return 1;
    }

    if (required_flags) {
        ucp_wireup_get_missing_amo_flag_desc(flags, required_flags,
                                             op_size, fetch, missing_flag_desc,
                                             sizeof(missing_flag_desc));
        ucs_trace(UCT_TL_RESOURCE_DESC_FMT " : not suitable for %s, no %s",
                  UCT_TL_RESOURCE_DESC_ARG(resource), title,
                  missing_flag_desc);
        snprintf(reason, max, UCT_TL_RESOURCE_DESC_FMT" - no %s",
                 UCT_TL_RESOURCE_DESC_ARG(resource), missing_flag_desc);
    }
    return 0;
}

static int
ucp_wireup_check_keepalive(const ucp_wireup_select_params_t *select_params,
                           ucp_rsc_index_t rsc_index, uint64_t flags,
                           const char *title, int is_keepalive,
                           const char **flag_descs, char *reason, size_t max)
{
    ucp_worker_h worker                    = select_params->ep->worker;
    ucp_context_h context                  = worker->context;
    const uct_tl_resource_desc_t *resource = &context->tl_rscs[rsc_index].tl_rsc;
    char title_keepalive[128];
    char title_ep_check[128];
    char title_am_based[128];

    if (!is_keepalive) {
        /* Keepalive is not needed */
        return 1;
    }

    ucs_snprintf_safe(title_keepalive, sizeof(title_keepalive),
                      "%s with keepalive", title);
    ucs_snprintf_safe(title_ep_check, sizeof(title_ep_check),
                      "%s with ep_check", title);
    ucs_snprintf_safe(title_am_based, sizeof(title_am_based),
                      "%s with am-based keepalive", title);

    return /* Either built-in keepalive (i.e. UCT_IFACE_FLAG_EP_KEEPALIVE) or
            * EP checking (i.e. UCT_IFACE_FLAG_EP_CHECK) with CONNECT_TO_EP or
            * CONNECT_TO_IFACE and AM_BCOPY for AM-based keepalive */
            ucp_wireup_check_flags(resource, flags,
                                   UCT_IFACE_FLAG_EP_KEEPALIVE |
                                   UCT_IFACE_FLAG_CONNECT_TO_EP,
                                   title_keepalive, ucp_wireup_iface_flags,
                                   reason, max) ||
            ucp_wireup_check_flags(resource, flags,
                                   UCT_IFACE_FLAG_EP_CHECK |
                                   UCT_IFACE_FLAG_CONNECT_TO_EP,
                                   title_ep_check, ucp_wireup_iface_flags,
                                   reason, max) ||
            ucp_wireup_check_flags(resource, flags,
                                   UCT_IFACE_FLAG_CONNECT_TO_IFACE |
                                   UCT_IFACE_FLAG_AM_BCOPY,
                                   title_am_based, ucp_wireup_iface_flags,
                                   reason, max);
}

static void
ucp_wireup_init_select_info(double score, double tiebreak, double bandwidth,
                            unsigned addr_index, ucp_rsc_index_t rsc_index,
                            uint8_t priority,
                            ucp_wireup_select_info_t *select_info)
{
    /* score == 0.0 could be specified only when initializing a selection info
     * to add CM lane (rsc_index == UCP_NULL_RESOURCE in this case) */
    ucs_assert((score >= 0.0) || (rsc_index == UCP_NULL_RESOURCE));

    select_info->score      = score;
    select_info->tiebreak   = tiebreak;
    select_info->bandwidth  = bandwidth;
    select_info->addr_index = addr_index;
    select_info->path_index = UCP_WIREUP_PATH_INDEX_UNDEFINED;
    select_info->rsc_index  = rsc_index;
    select_info->priority   = priority;
}

/*
 * Select by tiebreak only among candidates whose score is close to the best
 * primary score. Keep the reference score fixed so later updates to *sinfo
 * cannot change the tiebreak window and make the result depend on iteration
 * order.
 */
static void ucp_wireup_select_transport_tiebreak(
        const ucp_proto_select_info_array_t *candidates_array,
        double score_tolerance, ucp_wireup_select_info_t *sinfo)
{
    const double ref_score = sinfo->score;
    int found              = 0;
    const ucp_wireup_select_info_t *candidate;

    ucs_array_for_each(candidate, candidates_array) {
        if ((ucs_fp_compare(candidate->score, ref_score) != 0) &&
            (fabs(candidate->score - ref_score) >
             (score_tolerance * ref_score))) {
            continue;
        }

        if (!found ||
            (ucp_score_prio_cmp(candidate->tiebreak, candidate->priority,
                                sinfo->tiebreak, sinfo->priority) > 0)) {
            *sinfo = *candidate;
            found  = 1;
        }
    }

    ucs_assertv(found, "score=%f tiebreak=%f addr_index=%u path_index=%u "
                "rsc_index=%d priority=%u", sinfo->score, sinfo->tiebreak,
                sinfo->addr_index, sinfo->path_index, sinfo->rsc_index,
                sinfo->priority);
}

static size_t
ucp_wireup_bw_max_lanes(const ucp_wireup_select_params_t *select_params)
{
    return (select_params->address->dst_version <
            UCP_MIN_DST_VERSION_WIREUP_MAX_LANES) ?
                   UCP_MAX_LANES_LEGACY :
                   UCP_MAX_LANES;
}

static size_t
ucp_wireup_max_lanes(const ucp_wireup_select_params_t *select_params,
                     ucp_lane_type_t lane_type)
{
    return ucp_wireup_lane_type_is_fast_path(lane_type) ?
                   UCP_MAX_FAST_PATH_LANES :
                   ucp_wireup_bw_max_lanes(select_params);
}

static double
ucp_wireup_iface_score_bandwidth(const ucp_worker_iface_t *wiface,
                                 const ucp_unpacked_address_t *unpacked_addr,
                                 const ucp_address_entry_t *remote_addr)
{
    double local_bw;

    if (unpacked_addr->dst_version < UCP_MIN_DST_VERSION_WIREUP_BW_DISTANCE) {
        local_bw = ucp_tl_iface_bandwidth(wiface->worker->context,
                                          &wiface->attr.bandwidth);
    } else {
        /* Compare BW including local distance to prevent EP reconfiguration
         * since remote distance is included to remote_addr */
        local_bw = ucp_wireup_iface_bw_distance(wiface);
    }

    if (unpacked_addr->addr_version == UCP_OBJECT_VERSION_V2) {
        /* FP8 is a lossy compression method, so in order to create a symmetric
         * calculation we pack/unpack the local bandwidth as well */
        local_bw = UCS_FP8_PACK_UNPACK(BANDWIDTH, local_bw);
    }

    return ucs_min(local_bw, remote_addr->iface_attr.bandwidth);
}

/**
 * Select a local and remote transport
 */
static UCS_F_NOINLINE ucs_status_t ucp_wireup_select_transport(
        const ucp_wireup_select_context_t *select_ctx,
        const ucp_wireup_select_params_t *select_params,
        const ucp_wireup_criteria_t *criteria, ucp_tl_bitmap_t tl_bitmap,
        uint64_t remote_md_map, uint64_t local_dev_bitmap,
        uint64_t remote_dev_bitmap, int show_error,
        ucp_wireup_select_info_t *select_info)
{
    UCS_STRING_BUFFER_ONSTACK(missing_flags_str,
                              UCP_WIREUP_MAX_FLAGS_STRING_SIZE);
    const ucp_unpacked_address_t *address          = select_params->address;
    ucp_ep_h ep                                    = select_params->ep;
    ucp_worker_h worker                            = ep->worker;
    ucp_context_h context                          = worker->context;
    const int has_tiebreak                         =
            (criteria->calc_tiebreak != NULL);
    ucp_proto_select_info_array_t candidates_array =
            UCS_ARRAY_DYNAMIC_INITIALIZER;
    ucp_wireup_select_info_t candidate_info        = {0};
    ucp_wireup_select_info_t sinfo                 = {0};
    int found                                      = 0;
    ucp_wireup_select_flags_t local_iface_flags    =
            criteria->local_iface_flags;
    ucp_wireup_select_info_t *candidate_slot;
    int has_cm;
    uint64_t local_md_flags;
    ucp_tl_addr_bitmap_t addr_index_map, rsc_addr_index_map;
    const ucp_wireup_lane_desc_t *lane_desc;
    unsigned addr_index;
    uct_tl_resource_desc_t *resource;
    const ucp_address_entry_t *ae;
    ucp_worker_iface_t *wiface;
    ucp_rsc_index_t rsc_index;
    ucp_rsc_index_t dev_index;
    ucp_lane_index_t lane;
    char tls_info[UCP_WIREUP_TLS_INFO_SIZE];
    char uct_info[UCP_WIREUP_UCT_INFO_SIZE];
    char *p, *endp;
    uct_iface_attr_t *iface_attr;
    uct_md_attr_v2_t *md_attr;
    const uct_component_attr_t *cmpt_attr;
    ucs_status_t status;
    int is_reachable;
    double score, tiebreak, lane_bw;
    uint8_t priority;
    int score_cmp;
    ucp_md_index_t md_index;

    p            = tls_info;
    endp         = tls_info + sizeof(tls_info) - 1;
    tls_info[0]  = '\0';
    UCS_STATIC_BITMAP_AND_INPLACE(&tl_bitmap, select_params->tl_bitmap);
    UCS_STATIC_BITMAP_AND_INPLACE(&tl_bitmap, context->tl_bitmap);
    show_error   = (select_params->show_error && show_error);

    /* Check which remote addresses satisfy the criteria */
    UCS_STATIC_BITMAP_RESET_ALL(&addr_index_map);
    ucp_unpacked_address_for_each(ae, address) {
        addr_index = ucp_unpacked_address_index(address, ae);
        if (!(remote_dev_bitmap & UCS_BIT(ae->dev_index))) {
            ucs_trace("addr[%d]: not in use, because on device[%d]",
                      addr_index, ae->dev_index);
            continue;
        } else if ((ae->md_index != UCP_NULL_RESOURCE) &&
                   !(remote_md_map & UCS_BIT(ae->md_index))) {
            ucs_trace("addr[%d]: not in use, because on md[%d]", addr_index,
                      ae->md_index);
            continue;
        }

        /* Make sure we are indeed passing all flags required by the criteria in
         * ucp packed address */
        ucs_assert(ucs_test_all_flags(UCP_ADDRESS_IFACE_EVENT_FLAGS,
                                      criteria->remote_event_flags));

        ucs_string_buffer_reset(&missing_flags_str);
        if (!ucp_wireup_test_select_flags(&criteria->remote_iface_flags,
                                          ae->iface_attr.flags,
                                          ucp_wireup_peer_flags,
                                          &missing_flags_str)) {
            ucs_trace("addr[%d] %s: %s", addr_index,
                      ucp_find_tl_name_by_csum(context, ae->tl_name_csum),
                      ucs_string_buffer_cstr(&missing_flags_str));
            continue;
        }

        if (!ucs_test_all_flags(ae->iface_attr.flags, criteria->remote_event_flags)) {
            ucs_trace("addr[%d] %s: no %s", addr_index,
                      ucp_find_tl_name_by_csum(context, ae->tl_name_csum),
                      ucp_wireup_get_missing_flag_desc(ae->iface_attr.flags,
                                                       criteria->remote_event_flags,
                                                       ucp_wireup_peer_flags));
            continue;
        }

        UCP_WIREUP_CHECK_AMO_FLAGS(ae, criteria, context, addr_index, op, 32);
        UCP_WIREUP_CHECK_AMO_FLAGS(ae, criteria, context, addr_index, op, 64);
        UCP_WIREUP_CHECK_AMO_FLAGS(ae, criteria, context, addr_index, fop, 32);
        UCP_WIREUP_CHECK_AMO_FLAGS(ae, criteria, context, addr_index, fop, 64);

        UCS_STATIC_BITMAP_SET(&addr_index_map, addr_index);
    }

    if (UCS_STATIC_BITMAP_IS_ZERO(addr_index_map)) {
        snprintf(p, endp - p, "%s  ", ucs_status_string(UCS_ERR_UNSUPPORTED));
        p += strlen(p);
        goto out;
    }

    /* For each local resource try to find the best remote address to connect to.
     * Pick the best local resource to satisfy the criteria.
     * best one has the highest score (from the dedicated score_func) and
     * has a reachable tl on the remote peer */
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &tl_bitmap) {
        local_md_flags = criteria->local_md_flags;
        resource       = &context->tl_rscs[rsc_index].tl_rsc;
        dev_index      = context->tl_rscs[rsc_index].dev_index;
        wiface         = ucp_worker_iface(worker, rsc_index);
        iface_attr     = ucp_worker_iface_get_attr(worker, rsc_index);
        md_index       = context->tl_rscs[rsc_index].md_index;
        md_attr        = &context->tl_mds[md_index].attr;
        cmpt_attr      = ucp_cmpt_attr_by_md_index(context, md_index);

        if ((context->tl_rscs[rsc_index].flags & UCP_TL_RSC_FLAG_AUX) &&
            !(criteria->tl_rsc_flags & UCP_TL_RSC_FLAG_AUX)) {
            continue;
        }

        if (!context->config.ext.memtype_copy_enable &&
            (md_attr->flags & UCT_MD_FLAG_IPC_MEMTYPE_COPY) &&
            (md_attr->access_mem_types & ~UCS_BIT(UCS_MEMORY_TYPE_HOST))) {
            ucs_trace(UCT_TL_RESOURCE_DESC_FMT
                      " : disabled to avoid memory type copies",
                      UCT_TL_RESOURCE_DESC_ARG(resource));
            continue;
        }

        has_cm = ucp_ep_init_flags_has_cm(select_params->ep_init_flags);
        if (select_params->ep_init_flags & UCP_EP_INIT_CONNECT_TO_IFACE_ONLY) {
            local_iface_flags.mandatory |= UCT_IFACE_FLAG_CONNECT_TO_IFACE;
        } else if (ucp_wireup_connect_p2p(worker, rsc_index, has_cm)) {
            /* We should not need MD invalidate support for p2p lanes, since
             * both sides close the connection in case of error */
            local_md_flags &= ~(UCT_MD_FLAG_INVALIDATE     |
                                UCT_MD_FLAG_INVALIDATE_RMA |
                                UCT_MD_FLAG_INVALIDATE_AMO);
        }

        /* Check that local md and interface satisfy the criteria */
        if (!ucp_wireup_check_flags(resource, md_attr->flags, local_md_flags,
                                    criteria->title, ucp_wireup_md_flags, p,
                                    endp - p) ||
            !ucp_wireup_check_flags(resource, cmpt_attr->flags,
                                    criteria->local_cmpt_flags, criteria->title,
                                    ucp_wireup_cmpt_flags, p, endp - p) ||
            !ucp_wireup_check_flags(resource, md_attr->alloc_mem_types,
                                    criteria->alloc_mem_types, criteria->title,
                                    ucs_memory_type_names, p, endp - p) ||
            !ucp_wireup_check_select_flags(resource, iface_attr->cap.flags,
                                           &local_iface_flags, criteria->title,
                                           ucp_wireup_iface_flags, p,
                                           endp - p) ||
            !ucp_wireup_check_keepalive(select_params, rsc_index,
                                        iface_attr->cap.flags,
                                        criteria->title,
                                        criteria->is_keepalive,
                                        ucp_wireup_iface_flags, p,
                                        endp - p) ||
            !ucp_wireup_check_flags(resource, iface_attr->cap.event_flags,
                                    criteria->local_event_flags, criteria->title,
                                    ucp_wireup_event_flags, p, endp - p) ||
            !ucp_wireup_check_amo_flags(resource, iface_attr->cap.atomic32.op_flags,
                                        criteria->local_atomic_flags.atomic32.op_flags,
                                        32, 0, criteria->title, p, endp - p) ||
            !ucp_wireup_check_amo_flags(resource, iface_attr->cap.atomic64.op_flags,
                                        criteria->local_atomic_flags.atomic64.op_flags,
                                        64, 0, criteria->title, p, endp - p) ||
            !ucp_wireup_check_amo_flags(resource, iface_attr->cap.atomic32.fop_flags,
                                        criteria->local_atomic_flags.atomic32.fop_flags,
                                        32, 1, criteria->title, p, endp - p) ||
            !ucp_wireup_check_amo_flags(resource, iface_attr->cap.atomic64.fop_flags,
                                        criteria->local_atomic_flags.atomic64.fop_flags,
                                        64, 1, criteria->title, p, endp - p))
        {
            p += strlen(p);
            snprintf(p, endp - p, ", ");
            p += strlen(p);
            continue;
        }

        /* Check supplied tl & device bitmap */
        if (!UCS_STATIC_BITMAP_GET(tl_bitmap, rsc_index)) {
            ucs_trace(UCT_TL_RESOURCE_DESC_FMT " : disabled by tl_bitmap",
                      UCT_TL_RESOURCE_DESC_ARG(resource));
            snprintf(p, endp - p, UCT_TL_RESOURCE_DESC_FMT" - disabled for %s, ",
                     UCT_TL_RESOURCE_DESC_ARG(resource), criteria->title);
            p += strlen(p);
            continue;
        } else if (!(local_dev_bitmap & UCS_BIT(dev_index))) {
            ucs_trace(UCT_TL_RESOURCE_DESC_FMT " : disabled by device bitmap",
                      UCT_TL_RESOURCE_DESC_ARG(resource));
            snprintf(p, endp - p, UCT_TL_RESOURCE_DESC_FMT" - disabled for %s, ",
                     UCT_TL_RESOURCE_DESC_ARG(resource), criteria->title);
            p += strlen(p);
            continue;
        }

        if (select_ctx->num_lanes <
            ucp_wireup_max_lanes(select_params, criteria->lane_type)) {
            /* If we have not reached the lanes limit, we can select any
               combination of rsc_index/addr_index */
            rsc_addr_index_map = addr_index_map;
        } else {
            /* If we reached the lanes limit, select only existing combinations
             * of rsc_index/addr_index, to make sure lane selection result will
             * be the same when connecting to worker address and when connecting
             * to a remote ep by wireup protocol.
             */
            UCS_STATIC_BITMAP_RESET_ALL(&rsc_addr_index_map);
            for (lane = 0; lane < select_ctx->num_lanes; ++lane) {
                lane_desc = &select_ctx->lane_descs[lane];
                if (lane_desc->rsc_index == rsc_index) {
                    UCS_STATIC_BITMAP_SET(&rsc_addr_index_map,
                                          lane_desc->addr_index);
                }
            }
            UCS_STATIC_BITMAP_AND_INPLACE(&rsc_addr_index_map, addr_index_map);
        }

        /* ucp_wireup_is_reachable() can fail without filling uct_info string if
         * none of the remote transports match the local one */
        snprintf(uct_info, sizeof(uct_info), "not available");
        is_reachable = 0;
        UCS_STATIC_BITMAP_FOR_EACH_BIT(addr_index, &rsc_addr_index_map) {
            ae = &address->address_list[addr_index];
            if (!ucp_wireup_is_reachable(ep, select_params->ep_init_flags,
                                         rsc_index, ae, uct_info,
                                         sizeof(uct_info))) {
                /* Must be reachable device address, on same transport */
                continue;
            }

            score        = criteria->calc_score(wiface, md_attr, address, ae,
                                                   0, criteria->arg);
            tiebreak     = has_tiebreak ?
                             criteria->calc_tiebreak(wiface, md_attr, address,
                                                     ae, 0,
                                                     criteria->tiebreak_arg) :
                             UCP_WIREUP_NO_SCORE_TIEBREAK;
            priority     = iface_attr->priority + ae->iface_attr.priority;
            score_cmp    = found ?
                           ucp_score_prio_cmp(score, priority, sinfo.score,
                                              sinfo.priority) : 1;
            is_reachable = 1;

            lane_bw = ucp_wireup_iface_score_bandwidth(wiface, address, ae);
            if (lane_bw < criteria->min_lane_bw) {
                ucs_trace(UCT_TL_RESOURCE_DESC_FMT
                          "->addr[%u] : %s bandwidth %.2f MB/s is lower than"
                          " %.2f MB/s",
                          UCT_TL_RESOURCE_DESC_ARG(resource), addr_index,
                          criteria->title, lane_bw / UCS_MBYTE,
                          criteria->min_lane_bw / UCS_MBYTE);
                continue;
            }

            ucs_trace(UCT_TL_RESOURCE_DESC_FMT
                      "->addr[%u] : %s score %.2f tiebreak %.2f priority %d",
                      UCT_TL_RESOURCE_DESC_ARG(resource), addr_index,
                      criteria->title, score, tiebreak, priority);

            ucp_wireup_init_select_info(score, tiebreak, lane_bw, addr_index,
                                        rsc_index, priority, &candidate_info);
            if (has_tiebreak) {
                /* Save every reachable candidate so the tiebreak pass can
                 * compare them after the best primary score is known. */
                candidate_slot  = ucs_array_append(&candidates_array,
                                                   status = UCS_ERR_NO_MEMORY;
                                                   goto out_cleanup);
                *candidate_slot = candidate_info;
            }

            if (!found || (score_cmp > 0)) {
                sinfo = candidate_info;
                found = 1;
            }
        }

        /* If a local resource cannot reach any of the remote addresses,
         * generate debug message. */
        if (!is_reachable) {
            snprintf(p, endp - p, UCT_TL_RESOURCE_DESC_FMT " - %s, ",
                     UCT_TL_RESOURCE_DESC_ARG(resource), uct_info);
            p += strlen(p);
        }
    }

out:
    if (p >= tls_info + 2) {
        *(p - 2) = '\0'; /* trim last "," */
    }

    if (!found) {
        if (show_error) {
            ucs_error("no %s transport to %s: %s", criteria->title,
                      address->name, tls_info);
        }

        status = UCS_ERR_UNREACHABLE;
        goto out_cleanup;
    }

    if (has_tiebreak) {
        ucp_wireup_select_transport_tiebreak(
                &candidates_array, criteria->score_tolerance, &sinfo);
    }

    ucs_trace("ep %p: selected for %s: " UCT_TL_RESOURCE_DESC_FMT " md[%d]"
              " -> '%s' address[%d],md[%d] score %.2f tiebreak %.2f",
              ep, criteria->title,
              UCT_TL_RESOURCE_DESC_ARG(
                      &context->tl_rscs[sinfo.rsc_index].tl_rsc),
              context->tl_rscs[sinfo.rsc_index].md_index, ucp_ep_peer_name(ep),
              sinfo.addr_index,
              address->address_list[sinfo.addr_index].md_index, sinfo.score,
              sinfo.tiebreak);

    *select_info = sinfo;
    status       = UCS_OK;

out_cleanup:
    ucs_array_cleanup_dynamic(&candidates_array);
    return status;
}

static inline double
ucp_wireup_tl_iface_latency(const ucp_worker_iface_t *wiface,
                            const ucp_unpacked_address_t *unpacked_addr,
                            const ucp_address_iface_attr_t *remote_iface_attr,
                            int is_prioritized_ep)
{
    ucp_context_h context    = wiface->worker->context;
    ucs_linear_func_t lat_v1 = {0, wiface->attr.latency.m};
    double local_lat, lat_lossy;

    if (unpacked_addr->addr_version == UCP_OBJECT_VERSION_V1) {
        local_lat = ucp_wireup_iface_lat_distance_v1(wiface);
        /* Address v1 contains just latency overhead */
        lat_v1.c  = (local_lat + remote_iface_attr->lat_ovh) / 2;
        return ucp_tl_iface_latency_with_priority(context, &lat_v1,
                                                  is_prioritized_ep);
    } else {
        local_lat = ucp_wireup_iface_lat_distance_v2(wiface, is_prioritized_ep);
        /* FP8 is a lossy compression method, so in order to create a symmetric
         * calculation we pack/unpack the local latency as well */
        lat_lossy = ucp_wireup_fp8_pack_unpack_latency(local_lat);

        return (remote_iface_attr->lat_ovh + lat_lossy) / 2;
    }
}

static int ucp_wireup_has_slow_lanes(ucp_wireup_select_context_t *select_ctx)
{
    ucp_wireup_lane_desc_t *lane_desc;

    ucs_carray_for_each(lane_desc, select_ctx->lane_descs,
                        select_ctx->num_lanes) {
        if (!ucp_wireup_lane_types_has_fast_path(lane_desc->lane_types)) {
            return 1;
        }
    }

    return 0;
}

static int
ucp_wireup_path_index_is_equal(unsigned path_index1, unsigned path_index2)
{
    return (path_index1 == UCP_WIREUP_PATH_INDEX_UNDEFINED) ||
           (path_index2 == UCP_WIREUP_PATH_INDEX_UNDEFINED) ||
           (path_index1 == path_index2);
}

static UCS_F_NOINLINE ucs_status_t ucp_wireup_add_lane_desc(
        const ucp_wireup_select_params_t *select_params,
        const ucp_wireup_select_info_t *select_info,
        ucp_md_index_t dst_md_index, ucs_sys_device_t dst_sys_dev,
        ucp_lane_type_t lane_type, unsigned seg_size,
        ucp_wireup_select_context_t *select_ctx, int show_error)
{
    ucp_worker_h worker = select_params->ep->worker;
    ucp_worker_iface_t *wiface;
    ucp_wireup_lane_desc_t *lane_desc;
    ucp_lane_type_t lane_type_iter;
    ucp_lane_index_t lane;
    ucs_log_level_t log_level;

    /* Add a new lane, but try to reuse already added lanes which are selected
     * on the same transport resources.
     */
    for (lane_desc = select_ctx->lane_descs;
         lane_desc < select_ctx->lane_descs + select_ctx->num_lanes; ++lane_desc) {
        if ((lane_desc->rsc_index == select_info->rsc_index) &&
            (lane_desc->addr_index == select_info->addr_index) &&
            ucp_wireup_path_index_is_equal(lane_desc->path_index,
                                           select_info->path_index)) {

            lane = lane_desc - select_ctx->lane_descs;
            ucs_assertv_always(dst_md_index == lane_desc->dst_md_index,
                               "lane[%d].dst_md_index=%d, dst_md_index=%d",
                               lane, lane_desc->dst_md_index, dst_md_index);

            /* The same pair of local/remote resource is already selected but
             * with a different usage - update the score and path (if needed)
             * and exit
             */
            if (!(lane_desc->lane_types & UCS_BIT(lane_type))) {
                goto out_update;
            }

            /* If adding same lane type and usage, expect same score */
            ucs_assertv_always(
                    ucs_fp_compare(lane_desc->score[lane_type],
                                   select_info->score) == 0,
                    "usage=%s lane_desc->score=%.2f select->score=%.2f",
                    ucp_lane_type_info[lane_type].short_name,
                    lane_desc->score[lane_type], select_info->score);
            goto out;
        }
    }

    /* We rely on 'ucp_wireup_search_lanes' to add fast lanes before slow
     * lanes, so that all fast lanes are inserted to the cached ucp_ep
     * structure */
    if (ucp_wireup_lane_type_is_fast_path(lane_type)) {
        /* assert we don't have slow lanes until we finished with fast lanes */
        ucs_assert_always(!ucp_wireup_has_slow_lanes(select_ctx));
    }

    if (select_ctx->num_lanes >=
        ucp_wireup_max_lanes(select_params, lane_type)) {
        log_level = show_error ? UCS_LOG_LEVEL_ERROR : UCS_LOG_LEVEL_DEBUG;
        ucs_log(log_level, "cannot add %s lane - reached limit (%d)",
                ucp_lane_type_info[lane_type].short_name,
                select_ctx->num_lanes);
        return UCS_ERR_EXCEEDS_LIMIT;
    }

    lane_desc = &select_ctx->lane_descs[select_ctx->num_lanes];
    ++select_ctx->num_lanes;

    lane_desc->rsc_index    = select_info->rsc_index;
    lane_desc->addr_index   = select_info->addr_index;
    lane_desc->path_index   = select_info->path_index;
    lane_desc->dst_md_index = dst_md_index;
    lane_desc->dst_sys_dev  = dst_sys_dev;
    lane_desc->lane_types   = UCS_BIT(lane_type);
    wiface                  = ucp_worker_iface(worker, select_info->rsc_index);
    lane_desc->port_speed   = (wiface != NULL) ? wiface->port_speed : 0;
    lane_desc->seg_size     = seg_size;
    for (lane_type_iter = UCP_LANE_TYPE_FIRST;
         lane_type_iter < UCP_LANE_TYPE_LAST;
         ++lane_type_iter) {
        lane_desc->score[lane_type_iter] = 0.0;
    }

    if (select_info->rsc_index != UCP_NULL_RESOURCE) {
        UCS_STATIC_BITMAP_SET(&select_ctx->tl_bitmap, select_info->rsc_index);
    }

out_update:
    if (lane_desc->path_index == UCP_WIREUP_PATH_INDEX_UNDEFINED) {
        lane_desc->path_index = select_info->path_index;
    }

    lane_desc->score[lane_type] = select_info->score;
    lane_desc->lane_types      |= UCS_BIT(lane_type);
out:
    return UCS_OK;
}

static UCS_F_NOINLINE ucs_status_t
ucp_wireup_add_lane(const ucp_wireup_select_params_t *select_params,
                    const ucp_wireup_select_info_t *select_info,
                    ucp_lane_type_t lane_type, int show_error,
                    ucp_wireup_select_context_t *select_ctx)
{
    ucp_address_entry_t *addr_list = select_params->address->address_list;
    unsigned addr_index            = select_info->addr_index;

    return ucp_wireup_add_lane_desc(select_params, select_info,
                                    addr_list[addr_index].md_index,
                                    addr_list[addr_index].sys_dev, lane_type,
                                    addr_list[addr_index].iface_attr.seg_size,
                                    select_ctx,
                                    select_params->show_error && show_error);
}

static int ucp_wireup_compare_score(const void *elem1, const void *elem2,
                                    void *arg, ucp_lane_type_t lane_type)
{
    const ucp_lane_index_t *lane1       = elem1;
    const ucp_lane_index_t *lane2       = elem2;
    const ucp_wireup_lane_desc_t *lanes = arg;
    double score1, score2;

    score1 = (*lane1 == UCP_NULL_LANE) ? 0.0 : lanes[*lane1].score[lane_type];
    score2 = (*lane2 == UCP_NULL_LANE) ? 0.0 : lanes[*lane2].score[lane_type];

    /* reverse the value of ucs_fp_compare to sort scores in descending order */
    return -ucs_fp_compare(score1, score2);
}

static int ucp_wireup_compare_lane_am_bw_score(const void *elem1, const void *elem2,
                                               void *arg)
{
    return ucp_wireup_compare_score(elem1, elem2, arg, UCP_LANE_TYPE_AM_BW);
}

static int ucp_wireup_compare_lane_rma_score(const void *elem1, const void *elem2,
                                             void *arg)
{
    return ucp_wireup_compare_score(elem1, elem2, arg, UCP_LANE_TYPE_RMA);
}

static int ucp_wireup_compare_lane_rma_bw_score(const void *elem1, const void *elem2,
                                                void *arg)
{
    return ucp_wireup_compare_score(elem1, elem2, arg, UCP_LANE_TYPE_RMA_BW);
}

static int ucp_wireup_compare_lane_amo_score(const void *elem1, const void *elem2,
                                             void *arg)
{
    return ucp_wireup_compare_score(elem1, elem2, arg, UCP_LANE_TYPE_AMO);
}

static void ucp_wireup_unset_tl_by_md(const ucp_wireup_select_params_t *sparams,
                                      const ucp_wireup_select_info_t *sinfo,
                                      ucp_tl_bitmap_t *tl_bitmap,
                                      uint64_t *remote_md_map)
{
    ucp_context_h context         = sparams->ep->worker->context;
    const ucp_address_entry_t *ae = &sparams->address->
                                        address_list[sinfo->addr_index];
    ucp_md_index_t md_index       = context->tl_rscs[sinfo->rsc_index].md_index;
    ucp_md_index_t dst_md_index   = ae->md_index;
    ucp_rsc_index_t i;

    *remote_md_map &= ~UCS_BIT(dst_md_index);

    UCP_TL_BITMAP_FOR_EACH_BIT(i, &context->tl_bitmap) {
        if (context->tl_rscs[i].md_index == md_index) {
            UCS_STATIC_BITMAP_RESET(tl_bitmap, i);
        }
    }
}

static void ucp_wireup_memaccess_bitmap(ucp_context_h context,
                                        uint64_t mem_type_bitmap,
                                        ucp_tl_bitmap_t *tl_bitmap)
{
    const uint64_t md_reg_flags = UCT_MD_FLAG_NEED_MEMH | UCT_MD_FLAG_NEED_RKEY;

    /* If a local or a remote key is needed, the memory domain has to be able
       to register. Otherwise, it must be able to access. */
    ucp_context_memaccess_tl_bitmap(context, mem_type_bitmap, md_reg_flags,
                                    tl_bitmap);
}

static UCS_F_NOINLINE ucs_status_t ucp_wireup_add_memaccess_lanes(
        const ucp_wireup_select_params_t *select_params, unsigned ep_init_flags,
        const ucp_wireup_criteria_t *criteria, ucs_memory_type_t mem_type,
        ucp_tl_bitmap_t tl_bitmap, ucp_lane_type_t lane_type,
        ucp_wireup_select_context_t *select_ctx)
{
    ucp_context_h context                = select_params->ep->worker->context;
    ucp_wireup_criteria_t mem_criteria   = *criteria;
    ucp_wireup_select_info_t select_info = {0};
    double reg_score                     = 0;
    ucp_tl_bitmap_t mem_type_tl_bitmap;
    int allow_am;
    uint64_t remote_md_map;
    ucs_status_t status;
    char title[64];

    allow_am      = select_params->allow_am &&
                    !((lane_type == UCP_LANE_TYPE_RMA) &&
                      (context->config.features & UCP_FEATURE_EXPORTED_MEMH));
    remote_md_map = UINT64_MAX;

    /* Select best transport which can reach registered memory */
    snprintf(title, sizeof(title), criteria->title, "registered");
    mem_criteria.title           = title;
    mem_criteria.alloc_mem_types = 0;
    mem_criteria.lane_type       = lane_type;

    ucp_wireup_memaccess_bitmap(context, UCS_BIT(mem_type),
                                &mem_type_tl_bitmap);
    UCS_STATIC_BITMAP_AND_INPLACE(&mem_type_tl_bitmap, tl_bitmap);

    status = ucp_wireup_select_transport(select_ctx, select_params,
                                         &mem_criteria, mem_type_tl_bitmap,
                                         remote_md_map, UINT64_MAX, UINT64_MAX,
                                         !allow_am, &select_info);
    if (status == UCS_OK) {
        /* Add to the list of lanes */
        status = ucp_wireup_add_lane(select_params, &select_info, lane_type,
                                     !allow_am, select_ctx);
        if (status == UCS_OK) {
            /* Remove all occurrences of the remote md from the address list,
             * to avoid selecting the same remote md again. */
            ucp_wireup_unset_tl_by_md(select_params, &select_info, &tl_bitmap,
                                      &remote_md_map);
            reg_score = select_info.score;
        }
    }

    /* If could not find registered memory access lane, try to use emulation */
    if (status != UCS_OK) {
        if (!allow_am) {
            return status;
        }

        select_ctx->ucp_ep_init_flags |= UCP_EP_INIT_CREATE_AM_LANE;
    }

    if (!(ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE) &&
        (mem_type != UCS_MEMORY_TYPE_HOST)) {
        /* Select transports for allocated memory only for host mem, to keep
           wire compatibility of lane selection */
        return UCS_OK;
    }

    /* Select additional transports which can access allocated memory, but
     * only if their scores are better. We need this because a remote memory
     * block can be potentially allocated using one of them, and we might get
     * better performance than the transports which support only registered
     * remote memory. */
    snprintf(title, sizeof(title), criteria->title, "allocated");
    mem_criteria.title           = title;
    mem_criteria.local_md_flags  = UCT_MD_FLAG_ALLOC | UCT_MD_FLAG_NEED_RKEY |
                                   criteria->local_md_flags;
    mem_criteria.alloc_mem_types = UCS_BIT(mem_type);
    mem_criteria.lane_type       = lane_type;

    for (;;) {
        status = ucp_wireup_select_transport(select_ctx, select_params,
                                             &mem_criteria, tl_bitmap,
                                             remote_md_map, UINT64_MAX,
                                             UINT64_MAX, 0, &select_info);
        /* Break if: */
        /* - transport selection wasn't OK */
        if ((status != UCS_OK) ||
            /* - the selected transport is worse than
             *   the transport selected above */
            (ucs_fp_compare(select_info.score, reg_score) <= 0)) {
            break;
        }

        /* Add lane description and remove all occurrences of the remote md. */
        status = ucp_wireup_add_lane(select_params, &select_info, lane_type,
                                    /* do not show error */ 0, select_ctx);
        if (status != UCS_OK) {
            break;
        }

        ucp_wireup_unset_tl_by_md(select_params, &select_info, &tl_bitmap,
                                  &remote_md_map);
    }

    return UCS_OK;
}

static uint64_t ucp_ep_get_context_features(const ucp_ep_h ep)
{
    return ep->worker->context->config.features;
}

static double
ucp_wireup_rma_score_func(const ucp_worker_iface_t *wiface,
                          const uct_md_attr_v2_t *md_attr,
                          const ucp_unpacked_address_t *unpacked_addr,
                          const ucp_address_entry_t *remote_addr,
                          int is_prioritized_ep, void *arg)
{
    /* best for 4k messages */
    return 1e-3 /
           (ucp_wireup_tl_iface_latency(
                wiface, unpacked_addr, &remote_addr->iface_attr,
                is_prioritized_ep) +
            wiface->attr.overhead +
            (4096.0 / ucp_wireup_iface_score_bandwidth(wiface, unpacked_addr,
                                                       remote_addr)));
}

static void ucp_wireup_fill_peer_err_criteria(ucp_wireup_criteria_t *criteria,
                                              unsigned ep_init_flags)
{
    if (ep_init_flags & UCP_EP_INIT_ERR_MODE_PEER_FAILURE) {
        criteria->local_iface_flags.mandatory |=
                UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE;
        /* transport selection procedure will check additionally for KA or EP check
         * support */
    }
}

static size_t
ucp_wireup_aux_seg_size(const uct_iface_attr_t *local_iface_attr,
                        const ucp_address_entry_t *remote_addr)
{
    return ucs_min(ucp_address_iface_seg_size(local_iface_attr),
                   remote_addr->iface_attr.seg_size);
}

static double
ucp_wireup_aux_seg_size_score_func(const ucp_worker_iface_t *wiface,
                                   const uct_md_attr_v2_t *md_attr,
                                   const ucp_unpacked_address_t *unpacked_addr,
                                   const ucp_address_entry_t *remote_addr,
                                   int is_prioritized_ep, void *arg)
{
    return ucp_wireup_aux_seg_size(&wiface->attr, remote_addr);
}

static uint64_t
ucp_wireup_aux_local_mandatory_flags(unsigned ep_init_flags)
{
    uint64_t flags = 0;

    if (!ucp_ep_init_flags_has_cm(ep_init_flags)) {
        flags |= UCT_IFACE_FLAG_CONNECT_TO_IFACE;
    }

    if (ep_init_flags & UCP_EP_INIT_RECOVERY) {
        flags |= UCT_IFACE_FLAG_EP_CHECK;
    }

    return flags;
}

static void ucp_wireup_fill_aux_criteria(ucp_wireup_criteria_t *criteria,
                                         unsigned ep_init_flags,
                                         uint64_t mandatory_flags)
{
    criteria->title          = "auxiliary";
    criteria->local_md_flags = 0;
    ucp_wireup_init_select_flags(&criteria->local_iface_flags,
                                 UCT_IFACE_FLAG_AM_BCOPY |
                                 UCT_IFACE_FLAG_PENDING, 0);
    ucp_wireup_init_select_flags(&criteria->remote_iface_flags,
                                 UCP_ADDR_IFACE_FLAG_AM_SYNC, 0);

    criteria->local_iface_flags.mandatory |=
        ucp_wireup_aux_local_mandatory_flags(ep_init_flags);

    /* CM lane doesn't require to use CONNECT_TO_IFACE for auxiliary lane */
    if (!ucp_ep_init_flags_has_cm(ep_init_flags)) {
        criteria->remote_iface_flags.mandatory |=
                UCP_ADDR_IFACE_FLAG_CONNECT_TO_IFACE | mandatory_flags;
    }

    criteria->local_cmpt_flags   = 0;
    criteria->local_event_flags  = 0;
    criteria->remote_event_flags = 0;
    criteria->calc_score         = ucp_wireup_aux_seg_size_score_func;
    criteria->tl_rsc_flags       = UCP_TL_RSC_FLAG_AUX; /* Can use aux transports */
    criteria->lane_type          = UCP_LANE_TYPE_LAST;

    ucp_wireup_fill_peer_err_criteria(criteria, ep_init_flags);
}

static void ucp_wireup_criteria_init(ucp_wireup_criteria_t *criteria)
{
    criteria->title              = "";
    criteria->local_md_flags     = 0;
    criteria->local_cmpt_flags   = 0;
    criteria->local_event_flags  = 0;
    criteria->remote_event_flags = 0;
    criteria->alloc_mem_types    = 0;
    criteria->is_keepalive       = 0;
    criteria->calc_score         = NULL;
    criteria->calc_tiebreak      = NULL;
    criteria->tiebreak_arg       = NULL;
    criteria->score_tolerance    = 0.0;
    criteria->min_lane_bw        = 0.0;
    criteria->tl_rsc_flags       = 0;
    ucp_wireup_init_select_flags(&criteria->local_iface_flags, 0, 0);
    ucp_wireup_init_select_flags(&criteria->remote_iface_flags, 0, 0);
    memset(&criteria->remote_atomic_flags, 0,
           sizeof(criteria->remote_atomic_flags));
    memset(&criteria->local_atomic_flags, 0,
           sizeof(criteria->local_atomic_flags));
}

/**
 * Check whether emulation over AM is allowed for RMA/AMO lanes
 */
static int ucp_wireup_allow_am_emulation_layer(unsigned ep_init_flags)
{
    return !(ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE);
}

static unsigned
ucp_wireup_ep_init_flags(const ucp_wireup_select_params_t *select_params,
                         const ucp_wireup_select_context_t *select_ctx)
{
    return select_params->ep_init_flags | select_ctx->ucp_ep_init_flags;
}

static ucs_status_t
ucp_wireup_add_cm_lane(const ucp_wireup_select_params_t *select_params,
                       ucp_wireup_select_context_t *select_ctx)
{
    ucp_wireup_select_info_t select_info;

    if (!ucp_ep_init_flags_has_cm(select_params->ep_init_flags)) {
        return UCS_OK;
    }

    ucp_wireup_init_select_info(0., 0., 0., UINT_MAX, UCP_NULL_RESOURCE, 0,
                                &select_info);

    /* server is not a proxy because it can create all lanes connected */
    return ucp_wireup_add_lane_desc(select_params, &select_info,
                                    UCP_NULL_RESOURCE,
                                    UCS_SYS_DEVICE_ID_UNKNOWN, UCP_LANE_TYPE_CM,
                                    UINT_MAX, select_ctx, 1);
}

static ucs_status_t
ucp_wireup_add_rma_lanes(const ucp_wireup_select_params_t *select_params,
                         ucp_wireup_select_context_t *select_ctx)
{
    unsigned ep_init_flags         = ucp_wireup_ep_init_flags(select_params,
                                                              select_ctx);
    ucp_wireup_criteria_t criteria = {};
    ucp_tl_bitmap_t tl_bitmap;
    ucs_memory_type_t mem_type;
    ucs_status_t status;

    if ((!(ucp_ep_get_context_features(select_params->ep) & UCP_FEATURE_RMA) &&
         !(ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE)) ||
        (ep_init_flags & UCP_EP_INIT_CREATE_AM_LANE_ONLY)) {
        return UCS_OK;
    }

    ucp_wireup_criteria_init(&criteria);
    if (ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE) {
        criteria.title              = "copy across memory types";
        ucp_wireup_init_select_flags(&criteria.local_iface_flags,
                                     UCT_IFACE_FLAG_PUT_SHORT, 0);
        ucp_wireup_init_select_flags(&criteria.remote_iface_flags,
                                     UCP_ADDR_IFACE_FLAG_PUT, 0);
    } else {
        criteria.title              = "remote %s memory access";
        ucp_wireup_init_select_flags(&criteria.remote_iface_flags,
                                     UCP_ADDR_IFACE_FLAG_PUT |
                                     UCP_ADDR_IFACE_FLAG_GET, 0);
        ucp_wireup_init_select_flags(&criteria.local_iface_flags,
                                     UCT_IFACE_FLAG_PUT_SHORT |
                                     UCT_IFACE_FLAG_PUT_BCOPY |
                                     UCT_IFACE_FLAG_GET_BCOPY |
                                     UCT_IFACE_FLAG_PENDING, 0);
    }
    criteria.calc_score             = ucp_wireup_rma_score_func;
    ucp_wireup_fill_peer_err_criteria(&criteria, ep_init_flags);

    tl_bitmap = ucp_tl_bitmap_max;
    ucs_memory_type_for_each(mem_type) {
        status = ucp_wireup_add_memaccess_lanes(select_params, ep_init_flags,
                                                &criteria, mem_type, tl_bitmap,
                                                UCP_LANE_TYPE_RMA, select_ctx);
        if ((status != UCS_OK) && (mem_type == UCS_MEMORY_TYPE_HOST)) {
            return status;
        }
    }

    return UCS_OK;
}

double ucp_wireup_amo_score_func(const ucp_worker_iface_t *wiface,
                                 const uct_md_attr_v2_t *md_attr,
                                 const ucp_unpacked_address_t *unpacked_addr,
                                 const ucp_address_entry_t *remote_addr,
                                 int is_prioritized_ep, void *arg)
{
    /* best one-sided latency */
    return 1e-3 /
           (ucp_wireup_tl_iface_latency(
                wiface, unpacked_addr, &remote_addr->iface_attr,
                is_prioritized_ep) +
            wiface->attr.overhead);
}

/* Failover has no replay path for NIC hardware atomics. */
static void
ucp_wireup_exclude_device_amo_tls(ucp_worker_h worker,
                                  ucp_tl_bitmap_t *tl_bitmap)
{
    ucp_rsc_index_t rsc_index;

    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, tl_bitmap) {
        if (!(ucp_worker_iface_get_attr(worker, rsc_index)->cap.flags &
              UCT_IFACE_FLAG_ATOMIC_DEVICE)) {
            continue;
        }

        ucs_trace(UCT_TL_RESOURCE_DESC_FMT
                  " : disabled, failover does not use device atomics",
                  UCT_TL_RESOURCE_DESC_ARG(
                          &worker->context->tl_rscs[rsc_index].tl_rsc));
        UCS_STATIC_BITMAP_RESET(tl_bitmap, rsc_index);
    }
}

static ucs_status_t
ucp_wireup_add_amo_lanes(const ucp_wireup_select_params_t *select_params,
                         ucp_wireup_select_context_t *select_ctx)
{
    ucp_worker_h worker            = select_params->ep->worker;
    ucp_context_h context          = worker->context;
    unsigned ep_init_flags         = ucp_wireup_ep_init_flags(select_params,
                                                              select_ctx);
    ucp_wireup_criteria_t criteria = {};
    ucp_rsc_index_t rsc_index;
    ucp_tl_bitmap_t tl_bitmap;

    if (!ucs_test_flags(context->config.features, UCP_FEATURE_AMO32,
                        UCP_FEATURE_AMO64) ||
        (ep_init_flags & (UCP_EP_INIT_FLAG_MEM_TYPE |
                          UCP_EP_INIT_CREATE_AM_LANE_ONLY))) {
        return UCS_OK;
    }

    ucp_wireup_criteria_init(&criteria);
    criteria.title              = "atomic operations on %s memory";
    criteria.local_atomic_flags = criteria.remote_atomic_flags;
    criteria.calc_score         = ucp_wireup_amo_score_func;
    ucp_wireup_init_select_flags(&criteria.local_iface_flags,
                                 UCT_IFACE_FLAG_PENDING, 0);
    ucp_wireup_fill_peer_err_criteria(&criteria, ep_init_flags);
    ucp_context_uct_atomic_iface_flags(context, &criteria.remote_atomic_flags);

    /* We can use only non-p2p resources or resources which are explicitly
     * selected for atomics. Otherwise, the remote peer would not be able to
     * connect back on p2p transport.
     */
    tl_bitmap = worker->atomic_tls;
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        if (ucp_worker_is_tl_2iface(worker, rsc_index)) {
            UCS_STATIC_BITMAP_SET(&tl_bitmap, rsc_index);
        }
    }

    if (ep_init_flags & UCP_EP_INIT_ERR_MODE_FAILOVER) {
        ucp_wireup_exclude_device_amo_tls(worker, &tl_bitmap);
    }

    return ucp_wireup_add_memaccess_lanes(select_params, ep_init_flags,
                                          &criteria, UCS_MEMORY_TYPE_HOST,
                                          tl_bitmap, UCP_LANE_TYPE_AMO,
                                          select_ctx);
}

static double
ucp_wireup_am_score_func(const ucp_worker_iface_t *wiface,
                         const uct_md_attr_v2_t *md_attr,
                         const ucp_unpacked_address_t *unpacked_addr,
                         const ucp_address_entry_t *remote_addr,
                         int is_prioritized_ep, void *arg)
{
    return 1e-3 /
           (ucp_wireup_tl_iface_latency(
                wiface, unpacked_addr, &remote_addr->iface_attr,
                is_prioritized_ep) +
            wiface->attr.overhead + remote_addr->iface_attr.overhead);
}

/*
 * AM-lane tiebreak: rank transports by bandwidth (scaled to MiB/s for a smaller,
 * more readable value) to break ties between candidates with close scores.
 */
static double
ucp_wireup_tiebreak_func(const ucp_worker_iface_t *wiface,
                         const uct_md_attr_v2_t *md_attr,
                         const ucp_unpacked_address_t *unpacked_addr,
                         const ucp_address_entry_t *remote_addr,
                         int is_prioritized_ep, void *arg)
{
    return ucp_wireup_iface_score_bandwidth(wiface, unpacked_addr,
                                            remote_addr) / UCS_MBYTE;
}

static double ucp_tl_iface_bandwidth_ratio(ucp_context_h context,
                                           unsigned path_index,
                                           unsigned num_paths)
{
    double ratio;

    if (UCS_CONFIG_DBL_IS_AUTO(context->config.ext.multi_path_ratio)) {
        ratio = path_index / (double)num_paths;
    } else {
        ratio = context->config.ext.multi_path_ratio * path_index;
    }

    return ucs_max(1e-5, 1.0 - ratio);
}

static int
ucp_wireup_is_connect_all_to_all(const ucp_worker_h worker,
                                 const ucp_unpacked_address_t *unpacked_addr)
{
    return worker->context->config.ext.connect_all_to_all &&
           !(worker->uuid == unpacked_addr->uuid) && /* Not on self */
           (unpacked_addr->dst_version >=
            UCP_MIN_DST_VERSION_WIREUP_CONNECT_ALL_TO_ALL);
}

/* Check whether the remote address is of the same transport on the same
 * device as the local iface */
static int ucp_wireup_is_same_device(const ucp_worker_iface_t *wiface,
                                     const ucp_address_entry_t *ae)
{
    ucp_context_h context                  = wiface->worker->context;
    uct_iface_is_reachable_params_t params = {
        .field_mask         = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                              UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR |
                              UCT_IFACE_IS_REACHABLE_FIELD_SCOPE |
                              UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR_LENGTH |
                              UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR_LENGTH,
        .device_addr        = ae->dev_addr,
        .iface_addr         = ae->iface_addr,
        .device_addr_length = ae->dev_addr_len,
        .iface_addr_length  = ae->iface_addr_len,
        .scope              = UCT_IFACE_REACHABILITY_SCOPE_DEVICE
    };

    return (context->tl_rscs[wiface->rsc_index].tl_name_csum ==
            ae->tl_name_csum) &&
           (wiface->attr.device_addr_len != 0) &&
           uct_iface_is_reachable_v2(wiface->iface, &params);
}

/*
 * Whether a remote address entry of a same-host peer is on the device of a
 * local iface. Different devices can have the same device address, e.g. IB
 * ports of different fabrics with the same subnet prefix and LID, so the system
 * devices must be the same as well. The processes of a host number its system
 * devices alike when they find them in the same order; otherwise the lanes of
 * the devices are selected as without redirected peer-to-peer traffic.
 */
static int ucp_wireup_is_same_host_device(const ucp_worker_iface_t *wiface,
                                          const ucp_address_entry_t *ae)
{
    ucp_context_h context = wiface->worker->context;

    return (ae->sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) &&
           (ae->sys_dev ==
            context->tl_rscs[wiface->rsc_index].tl_rsc.sys_device) &&
           ucp_wireup_is_same_device(wiface, ae);
}

/* Find a local resource on the device of a remote address on the same host */
static ucp_rsc_index_t
ucp_wireup_find_same_device_rsc(ucp_worker_h worker,
                                const ucp_address_entry_t *ae)
{
    ucp_context_h context = worker->context;
    ucp_rsc_index_t rsc_index;

    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        if (ucp_wireup_is_same_host_device(ucp_worker_iface(worker, rsc_index),
                                           ae)) {
            return rsc_index;
        }
    }

    return UCP_NULL_RESOURCE;
}

/*
 * Whether a local resource is a network device which accesses registered
 * memory and whose peer-to-peer traffic goes through the root complex. A system
 * device shared by several such network devices of a transport (see
 * ucp_context_t::shared_net_sys_dev_map) is left out: the lane selection pairs
 * these devices as one device, while their loopback lanes are told apart by the
 * network device.
 */
static int ucp_wireup_is_p2p_redirected(ucp_context_h context,
                                        ucp_rsc_index_t rsc_index)
{
    const ucp_tl_resource_desc_t *rsc = &context->tl_rscs[rsc_index];
    ucs_sys_device_t sys_dev          = rsc->tl_rsc.sys_device;

    return (rsc->tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) &&
           (context->tl_mds[rsc->md_index].attr.flags & UCT_MD_FLAG_REG) &&
           (sys_dev < UCP_MAX_SYS_DEVICES) &&
           !(context->shared_net_sys_dev_map & UCS_BIT(sys_dev)) &&
           ucs_topo_sys_device_is_p2p_redirected(sys_dev);
}

/*
 * When the peer-to-peer traffic between a network device and another PCI
 * device (e.g. GPU) under its root port goes through the root complex, a lane
 * looping back through the network device between host memory and the memory
 * of that device moves the data over the root port link twice. Lowering the
 * score of such lanes pairs different devices on same-host endpoints. Both
 * ends of a loopback lane are the same device, so both peers lower the score
 * of the same lanes.
 */
static double
ucp_wireup_get_p2p_redirect_ratio(const ucp_worker_iface_t *wiface,
                                  const ucp_unpacked_address_t *unpacked_addr,
                                  const ucp_address_entry_t *remote_addr)
{
    ucp_context_h context = wiface->worker->context;

    if (!ucp_wireup_is_p2p_redirected(context, wiface->rsc_index) ||
        !ucp_wireup_is_same_host_device(wiface, remote_addr)) {
        return 1.0;
    }

    ucs_trace(UCT_TL_RESOURCE_DESC_FMT "->addr[%d] : loopback with "
              "redirected peer-to-peer traffic, scaling score by %g",
              UCT_TL_RESOURCE_DESC_ARG(
                      &context->tl_rscs[wiface->rsc_index].tl_rsc),
              ucp_unpacked_address_index(unpacked_addr, remote_addr),
              UCP_WIREUP_P2P_REDIRECT_SCORE_RATIO);
    return UCP_WIREUP_P2P_REDIRECT_SCORE_RATIO;
}

static double
ucp_wireup_iface_avail_bandwidth(const ucp_worker_iface_t *wiface,
                                 const ucp_unpacked_address_t *unpacked_addr,
                                 const ucp_address_entry_t *remote_addr,
                                 const ucp_wireup_dev_usage_count *dev_count)
{
    ucp_context_h context     = wiface->worker->context;
    ucp_rsc_index_t dev_index = context->tl_rscs[wiface->rsc_index].dev_index;
    double eps                = 1e-3;
    unsigned path_index;
    double local_bw, remote_bw;

    local_bw = ucp_wireup_iface_bw_distance(wiface);

    if (unpacked_addr->addr_version == UCP_OBJECT_VERSION_V2) {
        /* FP8 is a lossy compression method, so in order to create a symmetric
         * calculation we pack/unpack the local bandwidth as well */
        local_bw = UCS_FP8_PACK_UNPACK(BANDWIDTH, local_bw);
    }

    /* Apply dev num paths ratio after fp8 pack/unpack to make sure it is not
     * neglected because of fp8 inaccuracy */
    if (ucp_wireup_is_connect_all_to_all(wiface->worker, unpacked_addr)) {
        /* Assume fully connected device-to-device paths but ignore paths
         * connected to/from other devices */
        local_bw  *= ucp_tl_iface_bandwidth_ratio(context, 0,
                                                  wiface->attr.dev_num_paths);
        remote_bw  = remote_addr->iface_attr.bandwidth *
                    ucp_tl_iface_bandwidth_ratio(context, 0,
                                                 remote_addr->dev_num_paths);
    } else {
        /* keep old selection logic for compatibility reason */
        ucs_assertv(dev_count->local[dev_index] >= dev_count->local_skip[dev_index],
                    "dev_count->local[%u]=%u dev_count->local_skip[%u]=%u",
                    dev_index, dev_count->local[dev_index], dev_index,
                    dev_count->local_skip[dev_index]);
        ucs_assertv(dev_count->remote[remote_addr->dev_index] >=
                    dev_count->remote_skip[remote_addr->dev_index],
                    "dev_count->remote[%u]=%u dev_count->remote_skip[%u]=%u",
                    remote_addr->dev_index,
                    dev_count->remote[remote_addr->dev_index],
                    remote_addr->dev_index,
                    dev_count->remote_skip[remote_addr->dev_index]);

        path_index = dev_count->local[dev_index] - dev_count->local_skip[dev_index];
        local_bw  *= ucp_tl_iface_bandwidth_ratio(context, path_index,
                                                  wiface->attr.dev_num_paths);

        path_index = dev_count->remote[remote_addr->dev_index] -
                     dev_count->remote_skip[remote_addr->dev_index];
        remote_bw  = remote_addr->iface_attr.bandwidth *
                     ucp_tl_iface_bandwidth_ratio(context, path_index,
                                                  remote_addr->dev_num_paths);
    }

    return ucs_min(local_bw, remote_bw) + (eps * (local_bw + remote_bw));
}

static ucs_linear_func_t
ucp_wireup_mem_reg_cost(ucp_context_t *context,
                        const ucp_unpacked_address_t *remote_addr,
                        const uct_md_attr_v2_t *md_attr)
{
    if (context->rcache == NULL) {
        return md_attr->reg_cost;
    }

    if (remote_addr->dst_version > UCP_VERSION_LEGACY) {
        return ucs_linear_func_make(UCP_RCACHE_OVERHEAD_DEFAULT, 0);
    }

    /* This is needed to preserve wire-compatibility support with
     * pre UCX v1.16 versions, where rcache was used by UCT IB and KNEM MDs.
     * The cost of rcache lookup was set to 180ns there (and reported as
     * md_attr->reg_cost).
     * TODO: remove when wire compatibility is not longer supported with
     * those versions.
     */
    return ucs_linear_func_make(180e-9, 0);
}

static double
ucp_wireup_rma_bw_score_func(const ucp_worker_iface_t *wiface,
                             const uct_md_attr_v2_t *md_attr,
                             const ucp_unpacked_address_t *unpacked_addr,
                             const ucp_address_entry_t *remote_addr,
                             int is_prioritized_ep, void *arg)
{
    ucp_wireup_dev_usage_count *dev_count = arg;
    ucp_context_t *context                = wiface->worker->context;
    ucs_linear_func_t mem_reg_cost;

    mem_reg_cost = ucp_wireup_mem_reg_cost(context, unpacked_addr, md_attr);

    /* highest bandwidth with lowest overhead - test a message size of 256KB,
     * a size which is likely to be used for high-bw memory access protocol, for
     * how long it would take to transfer it with a certain transport. */
    return 1 / ((UCP_WIREUP_RMA_BW_TEST_MSG_SIZE /
                 ucp_wireup_iface_avail_bandwidth(wiface, unpacked_addr,
                                                  remote_addr, dev_count)) +
                ucp_wireup_tl_iface_latency(wiface, unpacked_addr,
                                            &remote_addr->iface_attr,
                                            is_prioritized_ep) +
                wiface->attr.overhead +
                ucs_linear_func_apply(mem_reg_cost,
                                      UCP_WIREUP_RMA_BW_TEST_MSG_SIZE));
}

static double ucp_wireup_rma_bw_p2p_redirect_score_func(
        const ucp_worker_iface_t *wiface, const uct_md_attr_v2_t *md_attr,
        const ucp_unpacked_address_t *unpacked_addr,
        const ucp_address_entry_t *remote_addr, int is_prioritized_ep,
        void *arg)
{
    return ucp_wireup_get_p2p_redirect_ratio(wiface, unpacked_addr,
                                             remote_addr) *
           ucp_wireup_rma_bw_score_func(wiface, md_attr, unpacked_addr,
                                        remote_addr, is_prioritized_ep, arg);
}

static inline int
ucp_wireup_is_am_required(const ucp_wireup_select_params_t *select_params,
                          const ucp_wireup_select_context_t *select_ctx)
{
    ucp_ep_h ep            = select_params->ep;
    ucp_context_h context  = ep->worker->context;
    unsigned ep_init_flags = ucp_wireup_ep_init_flags(select_params,
                                                      select_ctx);
    ucp_lane_index_t lane;

    /* Check if we need active messages from the configurations, for wireup.
     * If not, check if am is required due to p2p transports */

    if (ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE) {
        /* Memtype ep needs only RMA lanes */
        return 0;
    }

    if (ep_init_flags & UCP_EP_INIT_CREATE_AM_LANE) {
        return 1;
    }

    if (ucp_ep_get_context_features(ep) & (UCP_FEATURE_TAG |
                                           UCP_FEATURE_STREAM |
                                           UCP_FEATURE_AM)) {
        return 1;
    }

    /* For new protocols, we need to have active message lane to handle data
     * transfers by emulation protocol, for memory types which are not supported
     * natively.
     * TODO Try to select RMA lanes for all combinations of memory types, and if
     * some are not available, require AM lane.
     */
    if (context->config.ext.proto_enable &&
        (context->num_mem_type_detect_mds > 0) &&
        (ucp_ep_get_context_features(ep) & UCP_FEATURE_RMA)) {
        return 1;
    }

    for (lane = 0; lane < select_ctx->num_lanes; ++lane) {
        if (!ucp_worker_is_tl_2iface(ep->worker,
                                     select_ctx->lane_descs[lane].rsc_index)) {
            return 1;
        }
    }

    return 0;
}

static ucs_status_t
ucp_wireup_add_am_lane(const ucp_wireup_select_params_t *select_params,
                       ucp_wireup_select_info_t *am_info,
                       ucp_wireup_select_context_t *select_ctx)
{
    ucp_worker_h worker            = select_params->ep->worker;
    ucp_tl_bitmap_t tl_bitmap      = select_params->tl_bitmap;
    unsigned ep_init_flags         = ucp_wireup_ep_init_flags(select_params,
                                                              select_ctx);
    ucp_wireup_criteria_t criteria = {};
    const uct_iface_attr_t *iface_attr;
    ucs_status_t status;

    if (!ucp_wireup_is_am_required(select_params, select_ctx)) {
        memset(am_info, 0, sizeof(*am_info));
        return UCS_OK;
    }

    /* Select one lane for active messages */
    for (;;) {
        ucp_wireup_criteria_init(&criteria);
        criteria.title              = "active messages";
        criteria.calc_score         = ucp_wireup_am_score_func;
        criteria.calc_tiebreak      = ucp_wireup_tiebreak_func;
        criteria.lane_type          = UCP_LANE_TYPE_AM;
        criteria.tl_rsc_flags       =
                (ep_init_flags & UCP_EP_INIT_ALLOW_AM_AUX_TL) ?
                UCP_TL_RSC_FLAG_AUX : 0;
        ucp_wireup_init_select_flags(&criteria.local_iface_flags,
                                     UCT_IFACE_FLAG_AM_BCOPY, 0);
        ucp_wireup_init_select_flags(&criteria.remote_iface_flags,
                                     UCP_ADDR_IFACE_FLAG_AM_SYNC, 0);
        ucp_wireup_fill_peer_err_criteria(&criteria,
                                          ucp_wireup_ep_init_flags(select_params,
                                                                   select_ctx));

        if (ucs_test_all_flags(ucp_ep_get_context_features(select_params->ep),
                               UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP)) {
            criteria.local_event_flags = UCP_WIREUP_UCT_EVENT_CAP_FLAGS;
        }

        status = ucp_wireup_select_transport(select_ctx, select_params,
                                             &criteria, tl_bitmap, UINT64_MAX,
                                             UINT64_MAX, UINT64_MAX, 1,
                                             am_info);
        if (status != UCS_OK) {
            return status;
        }

        /* If max_bcopy is too small, try again */
        iface_attr = ucp_worker_iface_get_attr(worker, am_info->rsc_index);
        if (iface_attr->cap.am.max_bcopy < UCP_MIN_BCOPY) {
            ucs_debug("ep %p: rsc_index[%d] am.max_bcopy is too small: %zu, "
                      "expected: >= %d", select_params->ep, am_info->rsc_index,
                      iface_attr->cap.am.max_bcopy, UCP_MIN_BCOPY);
            UCS_STATIC_BITMAP_RESET(&tl_bitmap, am_info->rsc_index);
            continue;
        }

        return ucp_wireup_add_lane(select_params, am_info, UCP_LANE_TYPE_AM,
                                   /* show error */ 1, select_ctx);
    }
}

static double
ucp_wireup_am_bw_score_func(const ucp_worker_iface_t *wiface,
                            const uct_md_attr_v2_t *md_attr,
                            const ucp_unpacked_address_t *unpacked_addr,
                            const ucp_address_entry_t *remote_addr,
                            int is_prioritized_ep, void *arg)
{
    ucp_wireup_dev_usage_count *dev_count = arg;

    /* Best single MTU bandwidth, take into account remote segment size, which
     * can be smaller than the local value (supported with worker address v2)
     */
    double size = ucs_min(wiface->attr.cap.am.max_bcopy,
                          remote_addr->iface_attr.seg_size);
    double t    = (size / ucp_wireup_iface_avail_bandwidth(
                            wiface, unpacked_addr, remote_addr, dev_count)) +
                  wiface->attr.overhead + remote_addr->iface_attr.overhead +
                  ucp_wireup_tl_iface_latency(wiface, unpacked_addr,
                                              &remote_addr->iface_attr,
                                              is_prioritized_ep);

    return size / t * 1e-5;
}

static int
ucp_proto_select_info_score_compare(const void *e1, const void *e2,
                                    void *is_local)
{
    const ucp_wireup_select_info_t *info1 = e1;
    const ucp_wireup_select_info_t *info2 = e2;
    int score_cmp, key_cmp1, key_cmp2;

    score_cmp = ucs_fp_compare(info1->score, info2->score);
    if (score_cmp != 0) {
        return -score_cmp;
    }

    if (*(int*)is_local) {
        key_cmp1 = info1->rsc_index - info2->rsc_index;
        key_cmp2 = info1->addr_index - info2->addr_index;
    } else {
        key_cmp1 = info1->addr_index - info2->addr_index;
        key_cmp2 = info1->rsc_index - info2->rsc_index;
    }

    if (key_cmp1 != 0) {
        return key_cmp1;
    }

    if (key_cmp2 != 0) {
        return key_cmp2;
    }

    /* TODO: support multi-path for a2a lanes */
    return info1->path_index - info2->path_index;
}

static int
ucp_wireup_add_fast_lanes_a2a(const ucp_wireup_select_params_t *select_params,
                              ucp_lane_type_t lane_type, unsigned max_lanes,
                              ucp_proto_select_info_array_t *sinfo_array,
                              ucp_wireup_select_context_t *select_ctx)
{
    int found_lane         = 0;
    double max_bw          = 0;
    ucp_worker_h worker    = select_params->ep->worker;
    ucp_context_h context  = worker->context;
    const double max_ratio = 1. / context->config.ext.multi_lane_max_ratio;
    int is_local           = worker->uuid < select_params->address->uuid;
    ucs_status_t status;
    const ucp_wireup_select_info_t *sinfo;

    if (ucs_array_is_empty(sinfo_array)) {
        return 0;
    }

    /*
     * Ensure deterministic and symmetric lane lists on both sides:
     * - Local side: sort by score, then rsc_index.   local[i] = md[X] -> md[Y]
     * - Remote side: sort by score, then addr_index. remote[i] = md[Y] -> md[X]
     *
     * The asymmetry in sorting reflects the direction of the connection
     * and guarantees that local[i] matches remote[i].
     */
    ucs_qsort_r(sinfo_array->buffer, sinfo_array->length,
                sizeof(ucp_wireup_select_info_t),
                ucp_proto_select_info_score_compare, &is_local);

    /* The fastest lane by score must have (close to) maximal BW */
    max_bw = ucs_array_begin(sinfo_array)->bandwidth;

    ucs_array_set_length(sinfo_array,
                         ucs_min(max_lanes, ucs_array_length(sinfo_array)));

    /* Compare each element to max BW and filter only fast lanes */
    ucs_array_for_each(sinfo, sinfo_array) {
        if (sinfo->bandwidth < (max_bw * max_ratio)) {
            ucs_trace(UCT_TL_RESOURCE_DESC_FMT
                      " : bandwidth %.2f lower than %.2f x %.2f, dropping lane",
                      UCT_TL_RESOURCE_DESC_ARG(
                            &context->tl_rscs[sinfo->rsc_index].tl_rsc),
                      sinfo->bandwidth, max_ratio, max_bw);
            break;

            /* The rest won't be added, loop continues for logging */
        } else {
            status = ucp_wireup_add_lane(select_params, sinfo, lane_type,
                                         !found_lane, select_ctx);
            if (status != UCS_OK) {
                break;
            }

            found_lane = 1;
        }
    }

    return found_lane;
}

static int
ucp_wireup_add_bw_lanes_a2a(const ucp_wireup_select_params_t *select_params,
                            const ucp_wireup_select_bw_info_t *bw_info,
                            ucp_tl_bitmap_t tl_bitmap,
                            ucp_lane_index_t excl_lane,
                            ucp_wireup_select_context_t *select_ctx)
{
    ucp_proto_select_info_array_t sinfo_array = UCS_ARRAY_DYNAMIC_INITIALIZER;
    const uint64_t local_dev_bitmap           = bw_info->local_dev_bitmap;
    const uint64_t remote_dev_bitmap          = bw_info->remote_dev_bitmap;
    const ucp_wireup_lane_desc_t *excl_desc;
    ucp_wireup_select_info_t *sinfo;
    int found_lane;
    ucs_status_t status;
    ucp_rsc_index_t local_dev_index, remote_dev_index;

    /* TODO: support multi-path for a2a lanes */

    ucs_for_each_bit(local_dev_index, local_dev_bitmap) {
        ucs_for_each_bit(remote_dev_index, remote_dev_bitmap) {
            sinfo  = ucs_array_append(&sinfo_array, break);
            status = ucp_wireup_select_transport(select_ctx, select_params,
                                                 &bw_info->criteria, tl_bitmap,
                                                 UINT64_MAX,
                                                 UCS_BIT(local_dev_index),
                                                 UCS_BIT(remote_dev_index), 0,
                                                 sinfo);
            if (status != UCS_OK) {
                ucs_array_pop_back(&sinfo_array);
                continue;
            }

            if (excl_lane == UCP_NULL_LANE) {
                continue;
            }

            /* Use the extra path of the excluded lane, as the pairwise
             * selection does, so that the lane is not merged into it */
            excl_desc = &select_ctx->lane_descs[excl_lane];
            if ((sinfo->rsc_index == excl_desc->rsc_index) &&
                (sinfo->addr_index == excl_desc->addr_index)) {
                sinfo->path_index = excl_desc->path_index + 1;
            }
        }
    }

    found_lane = ucp_wireup_add_fast_lanes_a2a(select_params,
                                               bw_info->criteria.lane_type,
                                               bw_info->max_lanes, &sinfo_array,
                                               select_ctx);
    ucs_array_cleanup_dynamic(&sinfo_array);
    return found_lane;
}

static int ucp_wireup_add_fast_lanes_pairwise(
        ucp_worker_h worker, const ucp_wireup_select_params_t *select_params,
        const ucp_proto_select_info_array_t *sinfo_array,
        ucp_lane_type_t lane_type, double min_lane_bw,
        ucp_wireup_select_context_t *select_ctx)
{
    int found_lane                     = 0;
    ucp_context_h UCS_V_UNUSED context = worker->context;
    ucs_status_t status;
    const ucp_wireup_select_info_t *sinfo;

    /* Compare each element to min_lane_bw and filter only fast lanes */
    ucs_array_for_each(sinfo, sinfo_array) {
        if (sinfo->bandwidth < min_lane_bw) {
            ucs_trace(UCT_TL_RESOURCE_DESC_FMT
                      " : bandwidth %.2f MB/s lower than %.2f MB/s,"
                      " dropping lane",
                      UCT_TL_RESOURCE_DESC_ARG(
                              &context->tl_rscs[sinfo->rsc_index].tl_rsc),
                      sinfo->bandwidth / UCS_MBYTE, min_lane_bw / UCS_MBYTE);
            continue;
        }

        status = ucp_wireup_add_lane(select_params, sinfo, lane_type,
                                     !found_lane, select_ctx);
        if (status != UCS_OK) {
            break;
        }

        found_lane = 1;
    }

    return found_lane;
}

/* Select up to max_lanes BW lanes into sinfo_array, skipping the candidates
 * slower than min_lane_bw, and return the bandwidth of the fastest one */
static double ucp_wireup_select_bw_lanes_pairwise(
        const ucp_wireup_select_params_t *select_params,
        ucp_wireup_select_bw_info_t *bw_info, ucp_tl_bitmap_t tl_bitmap,
        ucp_lane_index_t excl_lane, ucp_wireup_select_context_t *select_ctx,
        unsigned allow_extra_path, double min_lane_bw,
        ucp_proto_select_info_array_t *sinfo_array)
{
    ucp_rsc_index_t skip_dev_index       = UCP_NULL_RESOURCE;
    ucp_ep_h ep                          = select_params->ep;
    ucp_context_h context                = ep->worker->context;
    ucp_wireup_dev_usage_count dev_count = {};
    double max_bw                        = 0;
    const uct_iface_attr_t *iface_attr;
    const ucp_address_entry_t *ae;
    ucs_status_t status;
    uint64_t local_dev_bitmap;
    uint64_t remote_dev_bitmap;
    ucp_rsc_index_t dev_index;
    ucp_rsc_index_t rsc_index;
    unsigned addr_index;
    ucp_wireup_select_info_t *sinfo;
    unsigned local_num_paths, remote_num_paths;

    local_dev_bitmap              = bw_info->local_dev_bitmap;
    remote_dev_bitmap             = bw_info->remote_dev_bitmap;
    bw_info->criteria.arg         = &dev_count;
    bw_info->criteria.min_lane_bw = min_lane_bw;
    ucs_array_clear(sinfo_array);

    /* Each dev_count entry counts at most the selected lanes plus excl_lane,
     * so it can reach UCP_MAX_LANES + 1 */
    UCS_STATIC_ASSERT(UCP_MAX_LANES + 1 <= UINT8_MAX);
    ucs_assertv(bw_info->max_lanes <= UCP_MAX_LANES,
                "max_lanes=%u exceeds UCP_MAX_LANES=%d", bw_info->max_lanes,
                UCP_MAX_LANES);

    /* lookup for requested number of lanes or limit of MD map
     * (we have to limit MD's number to avoid malloc in
     * memory registration) */
    while (ucs_array_length(sinfo_array) < bw_info->max_lanes) {
        if (excl_lane == UCP_NULL_LANE) {
            sinfo  = ucs_array_append(sinfo_array, break);
            status = ucp_wireup_select_transport(select_ctx, select_params,
                                                 &bw_info->criteria, tl_bitmap,
                                                 UINT64_MAX, local_dev_bitmap,
                                                 remote_dev_bitmap, 0, sinfo);
            if (status != UCS_OK) {
                ucs_array_pop_back(sinfo_array);
                break;
            }

            rsc_index         = sinfo->rsc_index;
            addr_index        = sinfo->addr_index;
            dev_index         = context->tl_rscs[rsc_index].dev_index;
            sinfo->path_index = dev_count.local[dev_index];
            max_bw            = ucs_max(max_bw, sinfo->bandwidth);
        } else {
            /* disqualify/count lane_desc_idx */
            addr_index      = select_ctx->lane_descs[excl_lane].addr_index;
            rsc_index       = select_ctx->lane_descs[excl_lane].rsc_index;
            dev_index       = context->tl_rscs[rsc_index].dev_index;
            excl_lane       = UCP_NULL_LANE;
            skip_dev_index  = dev_index;
        }

        /* Count how many times the LOCAL device is used */
        iface_attr = ucp_worker_iface_get_attr(ep->worker, rsc_index);
        ++dev_count.local[dev_index];

        /* Count how many times the REMOTE device is used */
        ae = &select_params->address->address_list[addr_index];
        ++dev_count.remote[ae->dev_index];

        /* Account for possible path override */
        local_num_paths  = iface_attr->dev_num_paths;

        if (bw_info->criteria.lane_type == UCP_LANE_TYPE_DEVICE) {
            remote_num_paths = 1;
        } else {
            remote_num_paths = ae->dev_num_paths;
        }

        if (allow_extra_path &&
            ((skip_dev_index != UCP_NULL_RESOURCE) && /* clang sanitizer */
             (skip_dev_index == dev_index))) {
            /* Allow path since we skipped one */
            local_num_paths++;
            remote_num_paths++;

            /* Remove that skipped path from score computation */
            dev_count.local_skip[dev_index]      = 1;
            dev_count.remote_skip[ae->dev_index] = 1;
        }

        if (dev_count.local[dev_index] >= local_num_paths) {
            /* exclude local device if reached max concurrency level */
            local_dev_bitmap &= ~UCS_BIT(dev_index);
        }

        /* Assume symmetric num_paths */
        if (dev_count.remote[ae->dev_index] >= remote_num_paths) {
            /* exclude remote device if reached max concurrency level */
            remote_dev_bitmap &= ~UCS_BIT(ae->dev_index);
        }
    }

    bw_info->criteria.arg         = NULL; /* To suppress compiler warning */
    bw_info->criteria.min_lane_bw = 0;
    return max_bw;
}

static int
ucp_wireup_has_low_bw_lane(const ucp_proto_select_info_array_t *sinfo_array,
                           double min_lane_bw)
{
    const ucp_wireup_select_info_t *sinfo;

    ucs_array_for_each(sinfo, sinfo_array) {
        if (sinfo->bandwidth < min_lane_bw) {
            return 1;
        }
    }

    return 0;
}

static int ucp_wireup_add_bw_lanes_pairwise(
        const ucp_wireup_select_params_t *select_params,
        ucp_wireup_select_bw_info_t *bw_info, ucp_tl_bitmap_t tl_bitmap,
        ucp_lane_index_t excl_lane, ucp_wireup_select_context_t *select_ctx,
        unsigned allow_extra_path)
{
    ucp_ep_h ep           = select_params->ep;
    ucp_context_h context = ep->worker->context;
    double min_lane_bw    = 0;
    ucp_wireup_select_info_t sinfo_buffer[UCP_MAX_LANES];
    ucp_proto_select_info_array_t sinfo_array;
    double max_ratio, max_bw;
    int skip_slow_lanes, found_lane;

    /* At most max_lanes, which does not exceed UCP_MAX_LANES, are selected */
    ucs_array_init_fixed(&sinfo_array, sinfo_buffer,
                         ucs_static_array_size(sinfo_buffer));
    max_ratio       = 1. / context->config.ext.multi_lane_max_ratio;
    skip_slow_lanes = (select_params->address->dst_version >=
                       UCP_MIN_DST_VERSION_WIREUP_SKIP_SLOW_LANES);

    /* With an older peer, drop the slow lanes after the selection. Otherwise,
     * select again without them, so they take no lane slots or paths. */
    for (;;) {
        max_bw = ucp_wireup_select_bw_lanes_pairwise(select_params, bw_info,
                                                     tl_bitmap, excl_lane,
                                                     select_ctx,
                                                     allow_extra_path,
                                                     min_lane_bw, &sinfo_array);
        min_lane_bw = ucs_max(min_lane_bw, max_bw * max_ratio);
        if (!skip_slow_lanes ||
            !ucp_wireup_has_low_bw_lane(&sinfo_array, min_lane_bw)) {
            break;
        }

        ucs_trace("ep %p: selecting %s lanes again without the lanes slower"
                  " than %.2f MB/s",
                  ep, bw_info->criteria.title, min_lane_bw / UCS_MBYTE);
    }

    found_lane = ucp_wireup_add_fast_lanes_pairwise(ep->worker, select_params,
                                                    &sinfo_array,
                                                    bw_info->criteria.lane_type,
                                                    min_lane_bw, select_ctx);
    return found_lane;
}

static int
ucp_wireup_add_bw_lanes(const ucp_wireup_select_params_t *select_params,
                        ucp_wireup_select_bw_info_t *bw_info,
                        ucp_tl_bitmap_t tl_bitmap, ucp_lane_index_t excl_lane,
                        ucp_wireup_select_context_t *select_ctx,
                        unsigned allow_extra_path)
{
    ucp_worker_h worker = select_params->ep->worker;
    int found_lane;
    ucs_memory_type_t mem_type;
    ucp_tl_bitmap_t mem_type_tl_bitmap;

    found_lane = ucp_wireup_add_bw_lanes_pairwise(select_params, bw_info,
                                                  tl_bitmap, excl_lane,
                                                  select_ctx, allow_extra_path);

    if (ucp_wireup_is_connect_all_to_all(worker, select_params->address)) {
        ucs_memory_type_for_each(mem_type) {
            if (mem_type == UCS_MEMORY_TYPE_HOST) {
                continue;
            }

            ucp_wireup_memaccess_bitmap(worker->context, UCS_BIT(mem_type),
                                        &mem_type_tl_bitmap);
            UCS_STATIC_BITMAP_AND_INPLACE(&mem_type_tl_bitmap, tl_bitmap);

            if (!UCS_STATIC_BITMAP_IS_ZERO(mem_type_tl_bitmap)) {
                found_lane |= ucp_wireup_add_bw_lanes_a2a(select_params,
                                                          bw_info,
                                                          mem_type_tl_bitmap,
                                                          excl_lane,
                                                          select_ctx);
            }
        }
    }

    return found_lane;
}

static ucs_status_t
ucp_wireup_add_am_bw_lanes(const ucp_wireup_select_params_t *select_params,
                           ucp_wireup_select_context_t *select_ctx)
{
    ucp_ep_h ep            = select_params->ep;
    ucp_context_h context  = ep->worker->context;
    unsigned ep_init_flags = ucp_wireup_ep_init_flags(select_params,
                                                      select_ctx);
    ucp_lane_index_t lane_desc_idx, excluded_am_lane;
    ucp_wireup_select_bw_info_t bw_info;

    /* Check if we need active message BW lanes */
    if (!(ucp_ep_get_context_features(ep) &
          (UCP_FEATURE_TAG | UCP_FEATURE_AM)) ||
        (ep_init_flags & (UCP_EP_INIT_FLAG_MEM_TYPE |
                          UCP_EP_INIT_CREATE_AM_LANE_ONLY)) ||
        /* TODO: Check MAX_RNDV_LANES here for rndv/am case */
        (context->config.ext.max_eager_lanes < 2)) {
        return UCS_OK;
    }

    /* Select one lane for active messages */
    ucp_wireup_criteria_init(&bw_info.criteria);
    bw_info.criteria.title              = "high-bw active messages";
    bw_info.criteria.calc_score         = ucp_wireup_am_bw_score_func;
    bw_info.criteria.lane_type          = UCP_LANE_TYPE_AM_BW;
    ucp_wireup_init_select_flags(&bw_info.criteria.remote_iface_flags,
                                 UCP_ADDR_IFACE_FLAG_AM_SYNC, 0);
    ucp_wireup_init_select_flags(&bw_info.criteria.local_iface_flags,
                                 UCT_IFACE_FLAG_AM_BCOPY, 0);
    ucp_wireup_fill_peer_err_criteria(&bw_info.criteria, ep_init_flags);

    if (ucs_test_all_flags(ucp_ep_get_context_features(ep),
                           UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP)) {
        bw_info.criteria.local_event_flags = UCP_WIREUP_UCT_EVENT_CAP_FLAGS;
    }

    bw_info.local_dev_bitmap  = UINT64_MAX;
    bw_info.remote_dev_bitmap = UINT64_MAX;
    excluded_am_lane          = UCP_NULL_LANE;

    if (context->config.ext.proto_enable) {
        /* rndv/am/zcopy proto should take the rndv rails limit into account */
        bw_info.max_lanes =
                ucs_max(context->config.ext.max_eager_lanes,
                        context->config.ext.max_rndv_rails.max_lanes);
    } else {
        bw_info.max_lanes = context->config.ext.max_eager_lanes - 1;

        /* With protocols v1, am_bw_lane[0] is am_lane, so don't re-select it.
           With protocols v2 it's not needed, since proto_multi handles it
           properly and doesn't reselect same lane twice, by passing exclude_map
           when selecting secondary lanes. */
        for (lane_desc_idx = 0; lane_desc_idx < select_ctx->num_lanes;
             ++lane_desc_idx) {
            if (select_ctx->lane_descs[lane_desc_idx].lane_types &
                UCS_BIT(UCP_LANE_TYPE_AM)) {
                /* Do not continue searching since we found AM lane (and there
                 * is only one AM lane) */
                excluded_am_lane = lane_desc_idx;
                break;
            }
        }

        /* If we got to this point, we must have an active message lane */
        ucs_assert(excluded_am_lane != UCP_NULL_LANE);
    }

    ucp_wireup_add_bw_lanes_pairwise(select_params, &bw_info, ucp_tl_bitmap_max,
                                     excluded_am_lane, select_ctx, 0);
    return UCS_OK;
}

static void
ucp_wireup_init_rma_bw_criteria_iface_flags(ucp_rndv_mode_t rndv_mode,
                                            ucp_wireup_select_flags_t *local,
                                            ucp_wireup_select_flags_t *remote)
{
    switch (rndv_mode) {
    case UCP_RNDV_MODE_AUTO:
        local->optional  = UCT_IFACE_FLAG_GET_ZCOPY | UCT_IFACE_FLAG_PUT_ZCOPY;
        remote->optional = UCP_ADDR_IFACE_FLAG_GET  | UCP_ADDR_IFACE_FLAG_PUT;
        return;
    case UCP_RNDV_MODE_GET_ZCOPY:
        local->mandatory  = UCT_IFACE_FLAG_GET_ZCOPY;
        remote->mandatory = UCP_ADDR_IFACE_FLAG_GET;
        return;
    case UCP_RNDV_MODE_PUT_ZCOPY:
        local->mandatory  = UCT_IFACE_FLAG_PUT_ZCOPY;
        remote->mandatory = UCP_ADDR_IFACE_FLAG_PUT;
        return;
    default:
        return;
    }
}

static void ucp_wireup_criteria_iface_flags_add(
        ucp_wireup_criteria_t *criteria,
        const ucp_wireup_select_flags_t *local_iface_flags,
        const ucp_wireup_select_flags_t *remote_iface_flags)
{
    criteria->local_iface_flags.mandatory  |= local_iface_flags->mandatory;
    criteria->local_iface_flags.optional   |= local_iface_flags->optional;
    criteria->remote_iface_flags.mandatory |= remote_iface_flags->mandatory;
    criteria->remote_iface_flags.optional  |= remote_iface_flags->optional;
}

static void
ucp_wireup_iface_flags_unset(ucp_wireup_criteria_t *criteria,
                             const ucp_wireup_select_flags_t *local_iface_flags,
                             const ucp_wireup_select_flags_t *remote_iface_flags)
{
    criteria->local_iface_flags.mandatory  &= ~local_iface_flags->mandatory;
    criteria->local_iface_flags.optional   &= ~local_iface_flags->optional;
    criteria->remote_iface_flags.mandatory &= ~remote_iface_flags->mandatory;
    criteria->remote_iface_flags.optional  &= ~remote_iface_flags->optional;
}

static uint64_t
ucp_wireup_iface_get_perf_attr_flags(const ucp_worker_iface_t *wiface)
{
    uct_perf_attr_t perf_attr;
    ucs_status_t status;

    perf_attr.field_mask = UCT_PERF_ATTR_FIELD_FLAGS;
    status               = uct_iface_estimate_perf(wiface->iface, &perf_attr);
    if (status != UCS_OK) {
        return 0;
    }

    return perf_attr.flags;
}

static int
ucp_wireup_is_rma_bw_needed(ucp_context_h context, unsigned ep_init_flags)
{
    /* Always needed for memtype copy endpoints */
    if (ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE) {
        return 1;
    }

    /* RMA API is used and RMA bandwidth lanes are enabled */
    if ((context->config.features & UCP_FEATURE_RMA) &&
        (context->config.ext.max_rma_rails.max_lanes > 0)) {
        return 1;
    }

    /* AM/tag API is used and put/get based rendezvous is enabled */
    if ((context->config.features & (UCP_FEATURE_TAG | UCP_FEATURE_AM)) &&
        (context->config.ext.max_rndv_rails.max_lanes > 0) &&
        (context->config.ext.rndv_mode != UCP_RNDV_MODE_AM) &&
        (context->config.ext.rndv_mode != UCP_RNDV_MODE_RKEY_PTR)) {
        return 1;
    }

    return 0;
}

static int ucp_wireup_same_device_cmp(const void *elem1, const void *elem2,
                                      void *UCS_V_UNUSED arg)
{
    const ucp_wireup_same_device_t *device1 = elem1;
    const ucp_wireup_same_device_t *device2 = elem2;

    return ucs_topo_sys_device_cmp(device1->sys_dev, device2->sys_dev);
}

/*
 * The score of ucp_wireup_get_p2p_redirect_ratio() leaves out the same-device
 * lanes of network devices with redirected peer-to-peer traffic, because they
 * move the data twice over the root port link when the memory on one side is
 * under that root port. Host memory is not, and then a same-device lane does
 * not go through the network, so add these lanes as well: the protocols select
 * them or the lanes between different devices according to the memory of a
 * request. A device is added when an RMA_BW lane starts from it and another one
 * ends at it, in any transport, so both peers add the same devices. They add
 * them in the order of the bus IDs, so they also stop at the same device if the
 * lanes run out.
 */
static void ucp_wireup_add_rma_bw_same_device_lanes(
        const ucp_wireup_select_params_t *select_params,
        const ucp_wireup_select_bw_info_t *bw_info, ucp_lane_index_t am_lane,
        unsigned allow_extra_path, ucp_wireup_select_context_t *select_ctx)
{
    ucp_worker_h worker                     = select_params->ep->worker;
    ucp_context_h context                   = worker->context;
    ucp_lane_index_t num_lanes              = select_ctx->num_lanes;
    ucp_wireup_select_bw_info_t dev_bw_info = *bw_info;
    uint64_t start_dev_map                  = 0;
    uint64_t loop_dev_map                   = 0;
    uint64_t end_dev_map                    = 0;
    unsigned num_devices                    = 0;
    ucp_wireup_same_device_t devices[UCP_MAX_LANES];
    const ucp_wireup_lane_desc_t *lane_desc;
    ucp_rsc_index_t rsc_index, dev_index;
    ucp_wireup_same_device_t *device;
    ucp_tl_bitmap_t tl_bitmap;

    ucs_carray_for_each(lane_desc, select_ctx->lane_descs, num_lanes) {
        if ((lane_desc->lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW)) &&
            ucp_wireup_is_p2p_redirected(context, lane_desc->rsc_index)) {
            start_dev_map |=
                    UCS_BIT(context->tl_rscs[lane_desc->rsc_index].dev_index);
        }
    }

    if (start_dev_map == 0) {
        return;
    }

    /* The local device of the remote end of each lane */
    ucs_carray_for_each(lane_desc, select_ctx->lane_descs, num_lanes) {
        if (!(lane_desc->lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW))) {
            continue;
        }

        rsc_index = ucp_wireup_find_same_device_rsc(
                worker,
                &select_params->address->address_list[lane_desc->addr_index]);
        if (rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        dev_index = context->tl_rscs[rsc_index].dev_index;
        if (!(start_dev_map & UCS_BIT(dev_index))) {
            continue;
        }

        if (context->tl_rscs[lane_desc->rsc_index].dev_index == dev_index) {
            /* Already loops back, e.g. when there is no other device */
            loop_dev_map |= UCS_BIT(dev_index);
        } else if (!(end_dev_map & UCS_BIT(dev_index))) {
            end_dev_map             |= UCS_BIT(dev_index);
            device                   = &devices[num_devices++];
            device->sys_dev          = context->tl_rscs[rsc_index]
                                               .tl_rsc.sys_device;
            device->dev_index        = dev_index;
            device->remote_dev_index = select_params->address->address_list
                                               [lane_desc->addr_index]
                                               .dev_index;
        }
    }

    ucs_qsort_r(devices, num_devices, sizeof(*devices),
                ucp_wireup_same_device_cmp, NULL);

    ucp_wireup_memaccess_bitmap(context, UCS_BIT(UCS_MEMORY_TYPE_HOST),
                                &tl_bitmap);
    ucs_carray_for_each(device, devices, num_devices) {
        if (loop_dev_map & UCS_BIT(device->dev_index)) {
            continue;
        }

        dev_bw_info.local_dev_bitmap  = UCS_BIT(device->dev_index);
        dev_bw_info.remote_dev_bitmap = UCS_BIT(device->remote_dev_index);
        ucp_wireup_add_bw_lanes_pairwise(select_params, &dev_bw_info,
                                         tl_bitmap, am_lane, select_ctx,
                                         allow_extra_path);
    }
}

/*
 * Whether to select the RMA_BW lanes aware of redirected peer-to-peer traffic:
 * with protocols v2, which select the lanes for the memory of each request
 * from all the RMA_BW lanes, with peers which select lanes the same way, and
 * not in the CM phase, whose remote address entries do not have the addresses
 * of their own devices.
 */
static int ucp_wireup_is_p2p_redirect_aware(
        const ucp_wireup_select_params_t *select_params, unsigned ep_init_flags)
{
    return select_params->ep->worker->context->config.ext.proto_enable &&
           (select_params->address->dst_version >=
            UCP_MIN_DST_VERSION_WIREUP_P2P_REDIRECT) &&
           !(ep_init_flags & UCP_EP_INIT_CM_PHASE);
}

static ucs_status_t
ucp_wireup_add_rma_bw_lanes(const ucp_wireup_select_params_t *select_params,
                            ucp_wireup_select_context_t *select_ctx)
{
    unsigned allow_extra_path           = 0;
    ucp_lane_index_t am_lane            = UCP_NULL_LANE;
    ucp_ep_h ep                         = select_params->ep;
    ucp_context_h context               = ep->worker->context;
    unsigned ep_init_flags              = ucp_wireup_ep_init_flags(
                                              select_params, select_ctx);
    ucp_wireup_select_bw_info_t bw_info = {{0}};
    const ucp_rndv_mode_t rndv_modes[]  = {
        context->config.ext.rndv_mode,
        UCP_RNDV_MODE_GET_ZCOPY,
        UCP_RNDV_MODE_PUT_ZCOPY
    };
    ucp_wireup_select_bw_info_t rkey_ptr_info;
    ucs_memory_type_t mem_type;
    int found_lane, p2p_redirect;
    ucp_tl_bitmap_t tl_bitmap, mem_type_tl_bitmap;
    uint8_t i;
    ucp_wireup_select_flags_t iface_rma_flags, peer_rma_flags;
    ucp_wireup_lane_desc_t *lane_desc;
    uint64_t flags;
    const ucp_worker_iface_t *wiface;

    ucp_wireup_init_select_flags(&iface_rma_flags, 0, 0);
    ucp_wireup_init_select_flags(&peer_rma_flags, 0, 0);

    if ((ep_init_flags & UCP_EP_INIT_CREATE_AM_LANE_ONLY) ||
        !ucp_wireup_is_rma_bw_needed(context, ep_init_flags)) {
        return UCS_OK;
    }

    ucp_wireup_criteria_init(&bw_info.criteria);
    bw_info.criteria.calc_score = ucp_wireup_rma_bw_score_func;
    ucp_wireup_init_select_flags(&bw_info.criteria.local_iface_flags,
                                 UCT_IFACE_FLAG_PENDING, 0);
    ucp_wireup_fill_peer_err_criteria(&bw_info.criteria, ep_init_flags);

    if (ucs_test_all_flags(ucp_ep_get_context_features(ep),
                           UCP_FEATURE_TAG | UCP_FEATURE_WAKEUP)) {
        bw_info.criteria.local_event_flags = UCP_WIREUP_UCT_EVENT_CAP_FLAGS;
    }

    bw_info.local_dev_bitmap  = UINT64_MAX;
    bw_info.remote_dev_bitmap = UINT64_MAX;

    /* check rkey_ptr */
    if (!(ep_init_flags & UCP_EP_INIT_FLAG_MEM_TYPE) &&
         (context->config.ext.rndv_mode == UCP_RNDV_MODE_AUTO)) {

        /* We require remote memory registration and local ability to obtain
         * a pointer to the remote key. Only one is needed since we are doing
         * memory copy on the CPU.
         * Allow selecting additional lanes in case the remote memory will not be
         * registered with this memory domain, i.e with GPU memory.
         */
        rkey_ptr_info                            = bw_info;
        rkey_ptr_info.criteria.title             = "obtain remote memory "
                                                   "pointer";
        rkey_ptr_info.criteria.local_cmpt_flags |= UCT_COMPONENT_FLAG_RKEY_PTR;
        rkey_ptr_info.criteria.lane_type         = UCP_LANE_TYPE_RKEY_PTR;
        rkey_ptr_info.max_lanes                  = 1;
        rkey_ptr_info.criteria.local_md_flags    = UCT_MD_FLAG_REG;

        ucp_context_memaccess_tl_bitmap(context, UCS_BIT(UCS_MEMORY_TYPE_HOST),
                                        0, &tl_bitmap);
        ucp_wireup_add_bw_lanes_pairwise(select_params, &rkey_ptr_info,
                                         tl_bitmap, UCP_NULL_LANE, select_ctx,
                                         0);
    }

    bw_info.criteria.title            = "high-bw remote memory access";
    bw_info.criteria.lane_type        = UCP_LANE_TYPE_RMA_BW;
    bw_info.criteria.local_cmpt_flags = 0;

    p2p_redirect = ucp_wireup_is_p2p_redirect_aware(select_params,
                                                    ep_init_flags);
    if (p2p_redirect) {
        bw_info.criteria.calc_score = ucp_wireup_rma_bw_p2p_redirect_score_func;
    }

    if (context->config.ext.proto_enable &&
        (select_params->address->dst_version > UCP_VERSION_LEGACY)) {
        bw_info.max_lanes = ucp_wireup_max_lanes(select_params,
                                                 bw_info.criteria.lane_type);
    } else {
        bw_info.max_lanes = context->config.ext.max_rndv_rails.max_lanes;
    }

    /* If error handling is requested and we have RNDV, we require memory
     * invalidation support to provide correct data integrity in case of error.
     */
    if ((ep_init_flags & UCP_EP_INIT_ERR_MODE_PEER_FAILURE) &&
        ucp_context_rndv_is_enabled(context)) {
        bw_info.criteria.local_md_flags |= UCT_MD_FLAG_INVALIDATE_RMA;
    }

    /* Find if an AM lane needs to be separated from high-bandwidth RMA
     * operations. More lanes can cause fence calls to last longer at scale.
     * Applications making heavy use of fence operations usually don't request
     * the TAG feature, hence the check. The dedicated mode must be set on all
     * peers, since both peers must select the same lanes.
     */
    if ((select_params->address->dst_version >=
         UCP_MIN_DST_VERSION_WIREUP_SEPARATE_AM_LANE) &&
        (context->config.features & (UCP_FEATURE_TAG | UCP_FEATURE_AM))) {
        ucs_carray_for_each(lane_desc, select_ctx->lane_descs,
                            select_ctx->num_lanes) {
            if (!(lane_desc->lane_types & UCS_BIT(UCP_LANE_TYPE_AM))) {
                continue;
            }

            wiface = ucp_worker_iface(ep->worker, lane_desc->rsc_index);
            flags  = ucp_wireup_iface_get_perf_attr_flags(wiface);
            if ((context->config.ext.am_lane_mode !=
                 UCP_AM_LANE_MODE_DEDICATED) &&
                !(flags & UCT_PERF_ATTR_FLAGS_TX_RX_SHARED)) {
                continue;
            }

            am_lane = lane_desc - select_ctx->lane_descs;

            /* Map AM lane to specific path_index */
            ucs_assertv((lane_desc->path_index == 0) ||
                                (lane_desc->path_index ==
                                 UCP_WIREUP_PATH_INDEX_UNDEFINED),
                        "rsc_index=%u am_lane=%u path_index=%u",
                        lane_desc->rsc_index, am_lane, lane_desc->path_index);

            lane_desc->path_index = 0;
            allow_extra_path      = 1;
            break;
        }
    }

    /* RNDV protocol can't mix different schemes, i.e. wireup has to
     * select lanes with the same iface flags depends on a requested
     * RNDV scheme.
     * First of all, try to select lanes with RNDV scheme requested
     * by user. If no lanes were selected and RNDV scheme in the
     * configuration is AUTO, try other schemes. */
    UCS_STATIC_ASSERT(UCS_MEMORY_TYPE_HOST == 0);
    for (i = 0; i < ucs_static_array_size(rndv_modes); i++) {
        /* Remove the previous iface RMA flags */
        ucp_wireup_iface_flags_unset(&bw_info.criteria, &iface_rma_flags,
                                     &peer_rma_flags);

        ucp_wireup_init_rma_bw_criteria_iface_flags(rndv_modes[i],
                                                    &iface_rma_flags,
                                                    &peer_rma_flags);

        /* Set the new iface RMA flags */
        ucp_wireup_criteria_iface_flags_add(&bw_info.criteria, &iface_rma_flags,
                                            &peer_rma_flags);

        /* Add lanes that can access the memory by short operations */
        found_lane = 0;
        UCS_STATIC_BITMAP_RESET_ALL(&tl_bitmap);

        ucs_memory_type_for_each(mem_type) {
            ucp_wireup_memaccess_bitmap(context, UCS_BIT(mem_type),
                                        &mem_type_tl_bitmap);

            found_lane |= ucp_wireup_add_bw_lanes(
                    select_params, &bw_info,
                    UCP_TL_BITMAP_AND_NOT(mem_type_tl_bitmap, tl_bitmap),
                    am_lane, select_ctx, allow_extra_path);

            UCS_STATIC_BITMAP_OR_INPLACE(&tl_bitmap, mem_type_tl_bitmap);
        }

        if (found_lane /* A lane was found with this RNDV scheme */ ||
            /* No lanes were found, but the user requested this exact RNDV
             * scheme, so there is no other choice */
            (context->config.ext.rndv_mode != UCP_RNDV_MODE_AUTO)) {
            break;
        }
    }

    if (found_lane && p2p_redirect) {
        ucp_wireup_add_rma_bw_same_device_lanes(select_params, &bw_info,
                                                am_lane, allow_extra_path,
                                                select_ctx);
    }

    return UCS_OK;
}

/* Lane for transport offloaded tag interface */
static ucs_status_t
ucp_wireup_add_tag_lane(const ucp_wireup_select_params_t *select_params,
                        const ucp_wireup_select_info_t *am_info,
                        ucp_err_handling_mode_t err_mode,
                        ucp_wireup_select_context_t *select_ctx)
{
    ucp_ep_h ep                          = select_params->ep;
    ucp_wireup_select_info_t select_info = {0};
    unsigned ep_init_flags               = ucp_wireup_ep_init_flags(
                                                   select_params, select_ctx);
    ucp_wireup_criteria_t criteria       = {};
    ucs_status_t status;

    if (!(ucp_ep_get_context_features(ep) & UCP_FEATURE_TAG) ||
        (ep_init_flags & (UCP_EP_INIT_FLAG_MEM_TYPE |
                          UCP_EP_INIT_CREATE_AM_LANE_ONLY)) ||
        /* TODO: remove check below when UCP_ERR_HANDLING_MODE_PEER supports
         *       RNDV-protocol or HW TM supports fragmented protocols
         */
        (err_mode != UCP_ERR_HANDLING_MODE_NONE)) {
        return UCS_OK;
    }

    ucp_wireup_criteria_init(&criteria);
    criteria.title          = "tag_offload";
    criteria.calc_score     = ucp_wireup_am_score_func;
    criteria.lane_type      = UCP_LANE_TYPE_TAG;
    ucp_wireup_init_select_flags(&criteria.remote_iface_flags,
                                 UCP_ADDR_IFACE_FLAG_TAG_EAGER |
                                 UCP_ADDR_IFACE_FLAG_TAG_RNDV  |
                                 UCP_ADDR_IFACE_FLAG_GET, 0);
    ucp_wireup_init_select_flags(&criteria.local_iface_flags,
                                 UCT_IFACE_FLAG_TAG_EAGER_BCOPY |
                                 UCT_IFACE_FLAG_TAG_RNDV_ZCOPY  |
                                 UCT_IFACE_FLAG_GET_ZCOPY       |
                                 UCT_IFACE_FLAG_PENDING, 0);

    if (ucs_test_all_flags(ucp_ep_get_context_features(ep),
                           UCP_FEATURE_WAKEUP)) {
        criteria.local_event_flags = UCP_WIREUP_UCT_EVENT_CAP_FLAGS;
    }

    /* Do not add tag offload lane, if selected tag lane score is lower
     * than AM score. In this case AM will be used for tag matching. */
    status = ucp_wireup_select_transport(select_ctx, select_params, &criteria,
                                         ucp_tl_bitmap_max, UINT64_MAX,
                                         UINT64_MAX, UINT64_MAX, 0,
                                         &select_info);
    if ((status == UCS_OK) &&
        (ucs_fp_compare(select_info.score, am_info->score) >= 0)) {
        return ucp_wireup_add_lane(select_params, &select_info,
                                   UCP_LANE_TYPE_TAG, /* show error */ 1,
                                   select_ctx);
    }

    return UCS_OK;
}

static ucp_lane_index_t
ucp_wireup_select_wireup_msg_lane(ucp_worker_h worker,
                                  unsigned ep_init_flags,
                                  const ucp_address_entry_t *address_list,
                                  const ucp_wireup_lane_desc_t *lane_descs,
                                  ucp_lane_index_t num_lanes,
                                  ucp_lane_index_t am_lane)
{
    ucp_context_h context          = worker->context;
    ucp_lane_index_t p2p_lane      = UCP_NULL_LANE;
    ucp_lane_index_t aux_lane      = UCP_NULL_LANE;
    ucp_wireup_criteria_t criteria = {0};
    size_t max_seg_size            = 0;
    uct_tl_resource_desc_t *resource;
    ucp_rsc_index_t rsc_index;
    uct_iface_attr_t *attrs;
    ucp_lane_index_t lane;
    unsigned addr_index;
    size_t seg_size;

    if (context->config.ext.wireup_via_am_lane) {
        ucs_assert(am_lane != UCP_NULL_LANE);
        return am_lane;
    }

    ucp_wireup_fill_aux_criteria(&criteria, ep_init_flags,
                                 UCP_ADDR_IFACE_FLAG_CB_ASYNC);
    for (lane = 0; lane < num_lanes; ++lane) {
        if (lane_descs[lane].rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        rsc_index  = lane_descs[lane].rsc_index;
        addr_index = lane_descs[lane].addr_index;
        resource   = &context->tl_rscs[rsc_index].tl_rsc;
        attrs      = ucp_worker_iface_get_attr(worker, rsc_index);
        seg_size   = ucp_wireup_aux_seg_size(attrs, &address_list[addr_index]);

        /* Select a lane which satisfies the wireup criteria and with the
         * highest effective seg_size and use it for wireup.
         * If none found, use p2p transport */
        if ((ucp_wireup_check_select_flags(resource, attrs->cap.flags,
                                          &criteria.local_iface_flags,
                                          criteria.title,
                                          ucp_wireup_iface_flags, NULL, 0) &&
            ucp_wireup_check_flags(resource, attrs->cap.event_flags,
                                   criteria.local_event_flags, criteria.title,
                                   ucp_wireup_event_flags, NULL, 0) &&
            ucp_wireup_check_select_flags(
                    resource, address_list[addr_index].iface_attr.flags,
                    &criteria.remote_iface_flags, criteria.title,
                    ucp_wireup_peer_flags, NULL, 0) &&
            ucp_wireup_check_flags(resource,
                                   address_list[addr_index].iface_attr.flags,
                                   criteria.remote_event_flags, criteria.title,
                                   ucp_wireup_peer_flags, NULL, 0))) {
            if (seg_size > max_seg_size) {
                max_seg_size  = seg_size;
                aux_lane      = lane;
            }
        } else if (ucp_worker_is_tl_p2p(worker, rsc_index) &&
                   !ucp_worker_is_tl_device(worker, rsc_index)) {
            p2p_lane = lane;
        }
    }

    if (aux_lane != UCP_NULL_LANE) {
        return aux_lane;
    }

    return p2p_lane;
}

static UCS_F_NOINLINE void
ucp_wireup_select_params_init(ucp_wireup_select_params_t *select_params,
                              ucp_ep_h ep, unsigned ep_init_flags,
                              const ucp_unpacked_address_t *remote_address,
                              ucp_tl_bitmap_t tl_bitmap, int show_error)
{
    select_params->ep            = ep;
    select_params->ep_init_flags = ep_init_flags;
    select_params->tl_bitmap     = tl_bitmap;
    select_params->address       = remote_address;
    select_params->allow_am      =
            ucp_wireup_allow_am_emulation_layer(ep_init_flags);
    select_params->show_error    = show_error;
}

static double
ucp_wireup_keepalive_score_func(const ucp_worker_iface_t *wiface,
                                const uct_md_attr_v2_t *md_attr,
                                const ucp_unpacked_address_t *unpacked_addr,
                                const ucp_address_entry_t *remote_addr,
                                int is_prioritized_ep, void *arg)
{
    uct_perf_attr_t perf_attr;
    ucs_status_t status;

    perf_attr.field_mask = UCT_PERF_ATTR_FIELD_MAX_INFLIGHT_EPS;
    status               = ucp_worker_iface_estimate_perf(wiface, &perf_attr);
    if (status != UCS_OK) {
        ucs_warn(UCT_TL_RESOURCE_DESC_FMT
                 ": getting perf estimations failed: %s",
                 UCT_TL_RESOURCE_DESC_ARG(&wiface->worker->context->tl_rscs[
                                                  wiface->rsc_index].tl_rsc),
                 ucs_status_string(status));
        return 0;
    }

    return ucp_wireup_am_score_func(wiface, md_attr, unpacked_addr, remote_addr,
                                    is_prioritized_ep, arg) *
           ((double)perf_attr.max_inflight_eps / (double)SIZE_MAX);
}

static ucs_status_t
ucp_wireup_add_keepalive_lane(const ucp_wireup_select_params_t *select_params,
                              ucp_err_handling_mode_t err_mode,
                              ucp_wireup_select_context_t *select_ctx)
{
    ucp_ep_h ep                          = select_params->ep;
    ucp_worker_h worker                  = ep->worker;
    ucp_wireup_select_info_t select_info = {0};
    unsigned ep_init_flags               = ucp_wireup_ep_init_flags(
                                                   select_params, select_ctx);
    ucp_wireup_criteria_t criteria       = {};
    const ucp_tl_bitmap_t *tl_bitmap;
    ucs_status_t status;

    if ((err_mode == UCP_ERR_HANDLING_MODE_NONE) ||
        !ucp_worker_keepalive_is_enabled(worker) ||
        (ep_init_flags & UCP_EP_INIT_FLAG_INTERNAL)) {
        return UCS_OK;
    }

    if (ep_init_flags & (UCP_EP_INIT_CREATE_AM_LANE_ONLY |
                         UCP_EP_INIT_KA_FROM_EXIST_LANES)) {
        tl_bitmap = &select_ctx->tl_bitmap;
    } else {
        tl_bitmap = &select_params->tl_bitmap;
    }

    ucp_wireup_criteria_init(&criteria);
    criteria.title              = "keepalive";
    criteria.local_md_flags     = 0;
    criteria.is_keepalive       = 1;
    criteria.calc_score         = ucp_wireup_keepalive_score_func;
    criteria.calc_tiebreak      = ucp_wireup_tiebreak_func;
    criteria.score_tolerance    = UCP_WIREUP_KA_SCORE_TOLERANCE;
    /* Keepalive can also use auxiliary transports */
    criteria.tl_rsc_flags       = UCP_TL_RSC_FLAG_AUX;
    criteria.lane_type          = UCP_LANE_TYPE_KEEPALIVE;
    ucp_wireup_fill_peer_err_criteria(&criteria, ep_init_flags);

    status = ucp_wireup_select_transport(select_ctx, select_params, &criteria,
                                         *tl_bitmap, UINT64_MAX, UINT64_MAX,
                                         UINT64_MAX, 0, &select_info);
    if (status == UCS_OK) {
        return ucp_wireup_add_lane(select_params, &select_info,
                                   UCP_LANE_TYPE_KEEPALIVE, /* show error */ 1,
                                   select_ctx);
    }

    return status;
}

static void
ucp_wireup_select_context_init(ucp_wireup_select_context_t *select_ctx)
{
    memset(&select_ctx->lane_descs, 0, sizeof(select_ctx->lane_descs));
    select_ctx->num_lanes         = 0;
    select_ctx->ucp_ep_init_flags = 0;
    UCS_STATIC_BITMAP_RESET_ALL(&select_ctx->tl_bitmap);
}

static double ucp_wireup_device_score_func(const ucp_worker_iface_t *wiface,
                                           const uct_md_attr_v2_t *md_attr,
                                           const ucp_unpacked_address_t *unpacked_addr,
                                           const ucp_address_entry_t *remote_addr,
                                           int is_prioritized_ep, void *arg)
{
    ucp_wireup_dev_usage_count *dev_count = arg;

    return ucp_wireup_iface_avail_bandwidth(wiface, unpacked_addr, remote_addr,
                                            dev_count) / UCS_MBYTE;
}

/* Also ignore error mode when set to peer failure */
static ucs_status_t
ucp_wireup_add_device_lanes(const ucp_wireup_select_params_t *select_params,
                            ucp_wireup_select_context_t *select_ctx)
{
    ucp_context_h context        = select_params->ep->worker->context;
    const unsigned ep_init_flags = ucp_wireup_ep_init_flags(select_params,
                                                            select_ctx);
    ucp_wireup_select_bw_info_t bw_info = {};
    const uint64_t mem_type_bitmaps[]   = {UCS_BIT(UCS_MEMORY_TYPE_CUDA),
                                           UCS_BIT(UCS_MEMORY_TYPE_CUDA) |
                                                   UCS_BIT(UCS_MEMORY_TYPE_HOST),
                                           UCS_BIT(UCS_MEMORY_TYPE_ROCM)};
    int found_lane                      = 0;
    size_t i;
    ucp_tl_bitmap_t mem_type_tl_bitmap;

    if (!context->config.ext.proto_enable ||
        (ep_init_flags &
         (UCP_EP_INIT_FLAG_MEM_TYPE | UCP_EP_INIT_CREATE_AM_LANE_ONLY))) {
        return UCS_OK;
    }

    if (!ucs_test_flags(context->config.features, UCP_FEATURE_DEVICE)) {
        return UCS_OK;
    }

    ucp_wireup_criteria_init(&bw_info.criteria);

    bw_info.criteria.calc_score = ucp_wireup_device_score_func;
    ucp_wireup_init_select_flags(&bw_info.criteria.local_iface_flags,
                                 UCT_IFACE_FLAG_DEVICE_EP, 0);

    bw_info.local_dev_bitmap          = UINT64_MAX;
    bw_info.remote_dev_bitmap         = UINT64_MAX;
    bw_info.criteria.title            = "device remote memory access";
    bw_info.criteria.lane_type        = UCP_LANE_TYPE_DEVICE;
    bw_info.criteria.local_cmpt_flags = 0;

    /*
     * Device operated lanes are not fastpath, they need proto selection and
     * memory list creation.
     */
    bw_info.max_lanes = ucp_wireup_bw_max_lanes(select_params);

    for (i = 0; i < ucs_static_array_size(mem_type_bitmaps); ++i) {
        /* Lanes which can also access host memory are guaranteed only if
         * explicitly specified */
        if (!context->config.ext.host_mem_device_lanes &&
            (mem_type_bitmaps[i] & UCS_BIT(UCS_MEMORY_TYPE_HOST))) {
            continue;
        }

        ucp_wireup_memaccess_bitmap(context, mem_type_bitmaps[i],
                                    &mem_type_tl_bitmap);
        found_lane |= ucp_wireup_add_bw_lanes(select_params, &bw_info,
                                              mem_type_tl_bitmap, UCP_NULL_LANE,
                                              select_ctx, 0);
    }

    if (!found_lane) {
        ucs_debug("ep %p: could not find device lanes", select_params->ep);
    }

    return UCS_OK;
}

static UCS_F_NOINLINE ucs_status_t
ucp_wireup_search_lanes(const ucp_wireup_select_params_t *select_params,
                        ucp_err_handling_mode_t err_mode,
                        ucp_wireup_select_context_t *select_ctx)
{
    ucp_wireup_select_info_t am_info;
    ucs_status_t status;

    ucp_wireup_select_context_init(select_ctx);

    status = ucp_wireup_add_cm_lane(select_params, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    /* Add fast protocols first (so they'll fit in the cached-in part of
     * ucp_ep. Fast protocols are: RMA/AM/AMO/TAG */
    status = ucp_wireup_add_rma_lanes(select_params, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_wireup_add_amo_lanes(select_params, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    /* Add AM lane only after RMA/AMO was selected to be aware
     * about whether they need emulation over AM or not */
    status = ucp_wireup_add_am_lane(select_params, &am_info, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_wireup_add_tag_lane(select_params, &am_info, err_mode,
                                     select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    /* Add slow protocols on the remaining lanes */
    status = ucp_wireup_add_rma_bw_lanes(select_params, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    /* call ucp_wireup_add_am_bw_lanes after ucp_wireup_add_am_lane to
     * allow exclude AM lane from AM_BW list */
    status = ucp_wireup_add_am_bw_lanes(select_params, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_wireup_add_keepalive_lane(select_params, err_mode,
                                           select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    /* Add lanes that run operations on device */
    status = ucp_wireup_add_device_lanes(select_params, select_ctx);
    if (status != UCS_OK) {
        return status;
    }

    /* User should not create endpoints unless requested communication features */
    if (select_params->show_error && (select_ctx->num_lanes == 0)) {
        ucs_error("No transports selected to %s (features: 0x%"PRIx64")",
                  select_params->address->name,
                  ucp_ep_get_context_features(select_params->ep));
        return UCS_ERR_UNREACHABLE;
    }

    return UCS_OK;
}

static int
ucp_wireup_is_built_in_keepalive(
        const ucp_worker_h worker, ucp_lane_index_t lane,
        const ucp_wireup_select_params_t *select_params,
        const ucp_ep_config_key_t *key)
{
    ucp_rsc_index_t rsc_index = key->lanes[lane].rsc_index;
    return (ucp_worker_iface_get_attr(worker, rsc_index)->cap.flags &
                    UCT_IFACE_FLAG_EP_KEEPALIVE) &&
            ucp_wireup_connect_p2p(worker, rsc_index,
                                   ucp_ep_init_flags_has_cm(
                                           select_params->ep_init_flags));
}

static unsigned ucp_wireup_default_path_index(unsigned path_index)
{
    return (path_index == UCP_WIREUP_PATH_INDEX_UNDEFINED) ? 0 : path_index;
}

static ucs_status_t ucp_wireup_select_set_locality_flags(
        const ucp_wireup_select_params_t *select_params,
        unsigned *addr_indices, ucp_ep_config_key_t *key)
{
    ucp_worker_h worker = select_params->ep->worker;
    ucp_rsc_index_t rsc_index;
    ucp_address_entry_t *ae;
    ucp_lane_index_t lane;
    unsigned addr_index;

    if (select_params->address->uuid == worker->uuid) {
        key->flags |= UCP_EP_CONFIG_KEY_FLAG_SELF;
        return UCS_OK;
    }

    /* If selected at least one shared-memory transport, it's intra-node */
    for (lane = 0; lane < key->num_lanes; ++lane) {
        rsc_index = key->lanes[lane].rsc_index;
        if ((rsc_index != UCP_NULL_RESOURCE) &&
            !(ucp_worker_iface_get_attr(worker, rsc_index)->cap.flags &
              UCT_IFACE_FLAG_INTER_NODE)) {
            key->flags |= UCP_EP_CONFIG_KEY_FLAG_INTRA_NODE;
            return UCS_OK;
        }
    }

    /* If the local context matching the corresponding remote device address,
     * it's intra-node. Only selected lanes are compared to verify reachability.
     */
    for (lane = 0; lane < key->num_lanes; ++lane) {
        rsc_index = key->lanes[lane].rsc_index;
        if (rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        if (key->cm_lane == lane) {
            continue;
        }

        addr_index = addr_indices[lane];
        ae         = &select_params->address->address_list[addr_index];

        if (ucp_wireup_is_same_device(ucp_worker_iface(worker, rsc_index),
                                      ae)) {
            key->flags |= UCP_EP_CONFIG_KEY_FLAG_INTRA_NODE;
            return UCS_OK;
        }
    }

    return UCS_OK;
}

/*
 * On a same-host endpoint with lanes selected aware of redirected peer-to-peer
 * traffic, find the local system devices of the remote network devices of the
 * lanes, so the protocols can tell their PCIe topology. Without redirected
 * devices, the protocols need none of them.
 */
static void ucp_wireup_set_dst_local_sys_devs(
        const ucp_wireup_select_params_t *select_params,
        const ucp_wireup_select_context_t *select_ctx,
        const unsigned *addr_indices, ucp_ep_config_key_t *key)
{
    ucp_worker_h worker   = select_params->ep->worker;
    ucp_context_h context = worker->context;
    int has_redirect      = 0;
    ucs_sys_device_t dst_local_sys_devs[UCP_MAX_LANES];
    const ucp_address_entry_t *ae;
    ucp_rsc_index_t rsc_index;
    ucp_lane_index_t lane;

    if (!(key->flags & (UCP_EP_CONFIG_KEY_FLAG_INTRA_NODE |
                        UCP_EP_CONFIG_KEY_FLAG_SELF)) ||
        !ucp_wireup_is_p2p_redirect_aware(
                select_params,
                ucp_wireup_ep_init_flags(select_params, select_ctx))) {
        return;
    }

    for (lane = 0; lane < key->num_lanes; ++lane) {
        dst_local_sys_devs[lane] = UCS_SYS_DEVICE_ID_UNKNOWN;
        rsc_index                = key->lanes[lane].rsc_index;
        if ((rsc_index == UCP_NULL_RESOURCE) || (key->cm_lane == lane) ||
            (context->tl_rscs[rsc_index].tl_rsc.dev_type !=
             UCT_DEVICE_TYPE_NET)) {
            continue;
        }

        has_redirect |= ucp_wireup_is_p2p_redirected(context, rsc_index);
        ae            = &select_params->address->address_list[
                                addr_indices[lane]];
        rsc_index     = ucp_wireup_find_same_device_rsc(worker, ae);
        if (rsc_index != UCP_NULL_RESOURCE) {
            dst_local_sys_devs[lane] =
                    context->tl_rscs[rsc_index].tl_rsc.sys_device;
            has_redirect |= ucp_wireup_is_p2p_redirected(context, rsc_index);
        }
    }

    if (!has_redirect) {
        return;
    }

    for (lane = 0; lane < key->num_lanes; ++lane) {
        key->lanes[lane].dst_local_sys_dev = dst_local_sys_devs[lane];
    }
}

static UCS_F_NOINLINE ucs_status_t
ucp_wireup_construct_lanes(const ucp_wireup_select_params_t *select_params,
                           ucp_wireup_select_context_t *select_ctx,
                           unsigned *addr_indices, ucp_ep_config_key_t *key)
{
    ucp_ep_h ep           = select_params->ep;
    ucp_worker_h worker   = ep->worker;
    ucp_context_h context = worker->context;
    ucp_lane_index_t lane, first_am_bw_lane;
    ucp_rsc_index_t rsc_index;
    ucp_md_index_t md_index;
    ucp_lane_index_t i;
    ucp_wireup_lane_desc_t *lane_desc;
    ucp_worker_iface_t *wiface;
    ucs_status_t status;

    key->num_lanes   = select_ctx->num_lanes;
    first_am_bw_lane = context->config.ext.proto_enable ? 0 : 1;

    /* Failover mode: promote each user-data lane that supports AM to AM_BW,
     * so recovery always has a backup am_lane. Infrastructure lanes are not
     * promoted. Promotion happens before constructing the key to keep
     * lane_types consistent. */
    if (key->err_mode == UCP_ERR_HANDLING_MODE_FAILOVER) {
        const uint64_t am_caps                = UCT_IFACE_FLAG_AM_BCOPY |
                                                UCT_IFACE_FLAG_AM_SHORT |
                                                UCT_IFACE_FLAG_AM_ZCOPY;
        const ucp_lane_type_mask_t data_types = UCS_BIT(UCP_LANE_TYPE_RMA_BW) |
                                                UCS_BIT(UCP_LANE_TYPE_RMA)    |
                                                UCS_BIT(UCP_LANE_TYPE_AMO)    |
                                                UCS_BIT(UCP_LANE_TYPE_AM_BW);

        ucs_carray_for_each(lane_desc, select_ctx->lane_descs,
                            key->num_lanes) {
            wiface = ucp_worker_iface(ep->worker, lane_desc->rsc_index);
            if ((lane_desc->lane_types & data_types) &&
                (wiface->attr.cap.flags & am_caps)) {
                lane_desc->lane_types |= UCS_BIT(UCP_LANE_TYPE_AM_BW);
            }
        }
    }

    /* Construct the endpoint configuration key:
     * - arrange lane description in the EP configuration
     * - create remote MD bitmap
     * - if AM lane exists and fits for wireup messages, select it for this purpose.
     */
    for (lane = 0; lane < key->num_lanes; ++lane) {
        ucs_assert(select_ctx->lane_descs[lane].lane_types != 0);
        addr_indices[lane]            = select_ctx->lane_descs[lane].addr_index;
        key->lanes[lane].rsc_index    = select_ctx->lane_descs[lane].rsc_index;
        key->lanes[lane].dst_md_index = select_ctx->lane_descs[lane].dst_md_index;
        key->lanes[lane].dst_sys_dev  = select_ctx->lane_descs[lane].dst_sys_dev;
        key->lanes[lane].lane_types   = select_ctx->lane_descs[lane].lane_types;
        key->lanes[lane].port_speed   = select_ctx->lane_descs[lane].port_speed;
        key->lanes[lane].seg_size     = select_ctx->lane_descs[lane].seg_size;
        key->lanes[lane].path_index   = ucp_wireup_default_path_index(
                                       select_ctx->lane_descs[lane].path_index);

        rsc_index = select_ctx->lane_descs[lane].rsc_index;
        if (rsc_index == UCP_NULL_RESOURCE) {
            ucs_trace("ep %p: construct lane %d cm", ep, lane);
        } else {
            ucs_trace("ep %p: construct lane %d " UCT_TL_RESOURCE_DESC_FMT
                      ".%d to addr_index %d", ep, lane,
                      UCT_TL_RESOURCE_DESC_ARG(
                              &context->tl_rscs[rsc_index].tl_rsc),
                      key->lanes[lane].path_index,
                      select_ctx->lane_descs[lane].addr_index);
        }

        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_CM)) {
            ucs_assert(key->cm_lane == UCP_NULL_LANE);
            key->cm_lane = lane;
            /* CM lane can't be shared with TL lane types */
            ucs_assert(ucs_popcount(select_ctx->lane_descs[lane].lane_types) == 1);
            continue;
        }
        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_AM)) {
            ucs_assert(key->am_lane == UCP_NULL_LANE);
            key->am_lane = lane;
        }
        if ((select_ctx->lane_descs[lane].lane_types &
             UCS_BIT(UCP_LANE_TYPE_AM_BW)) &&
            ((lane + first_am_bw_lane) < UCP_MAX_LANES)) {
            key->am_bw_lanes[lane + first_am_bw_lane] = lane;
        }
        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA)) {
            key->rma_lanes[lane] = lane;
        }
        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW)) {
            key->rma_bw_lanes[lane] = lane;
        }
        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RKEY_PTR)) {
            ucs_assert(key->rkey_ptr_lane == UCP_NULL_LANE);
            key->rkey_ptr_lane = lane;
        }
        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_AMO)) {
            key->amo_lanes[lane] = lane;
        }
        if (select_ctx->lane_descs[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_TAG)) {
            ucs_assert(key->tag_lane == UCP_NULL_LANE);
            key->tag_lane = lane;
        }
        if (select_ctx->lane_descs[lane].lane_types &
                    UCS_BIT(UCP_LANE_TYPE_KEEPALIVE) &&
            !ucp_wireup_is_built_in_keepalive(ep->worker, lane, select_params, key)) {
            ucs_assert(key->keepalive_lane == UCP_NULL_LANE);
            key->keepalive_lane = lane;
        }
    }

    /* Failover mode: add AM type to all am_bw lanes so any can serve as
     * fallback AM lane on lane failure (protocol selection requires
     * UCP_LANE_TYPE_AM).
     */
    if (key->err_mode == UCP_ERR_HANDLING_MODE_FAILOVER) {
        for (lane = 0; lane < key->num_lanes; ++lane) {
            if (key->lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_AM_BW)) {
                key->lanes[lane].lane_types |= UCS_BIT(UCP_LANE_TYPE_AM);
            }
        }
    }

    /* Sort AM, RMA and AMO lanes according to score */
    ucs_qsort_r(key->am_bw_lanes + first_am_bw_lane,
                UCP_MAX_LANES - first_am_bw_lane, sizeof(ucp_lane_index_t),
                ucp_wireup_compare_lane_am_bw_score, select_ctx->lane_descs);
    ucs_qsort_r(key->rma_lanes, UCP_MAX_LANES, sizeof(ucp_lane_index_t),
                ucp_wireup_compare_lane_rma_score, select_ctx->lane_descs);
    ucs_qsort_r(key->rma_bw_lanes, UCP_MAX_LANES, sizeof(ucp_lane_index_t),
                ucp_wireup_compare_lane_rma_bw_score, select_ctx->lane_descs);
    ucs_qsort_r(key->amo_lanes, UCP_MAX_LANES, sizeof(ucp_lane_index_t),
                ucp_wireup_compare_lane_amo_score, select_ctx->lane_descs);

    /* Select lane for wireup messages, if: */
    if (/* - no CM support was requested */
        !ucp_ep_init_flags_has_cm(select_params->ep_init_flags) ||
        /* - CM support was requested, but not locally connected yet */
        !(ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED)) {
        key->wireup_msg_lane =
        ucp_wireup_select_wireup_msg_lane(worker,
                                          ucp_wireup_ep_init_flags(select_params,
                                                                   select_ctx),
                                          select_params->address->address_list,
                                          select_ctx->lane_descs,
                                          key->num_lanes, key->am_lane);
    }

    for (i = 0; key->rma_bw_lanes[i] != UCP_NULL_LANE; i++) {
        lane                = key->rma_bw_lanes[i];
        rsc_index           = select_ctx->lane_descs[lane].rsc_index;
        md_index            = context->tl_rscs[rsc_index].md_index;
        key->rma_bw_md_map |= UCS_BIT(md_index);
    }

    if (key->rkey_ptr_lane != UCP_NULL_LANE) {
        rsc_index            = select_ctx->lane_descs[key->rkey_ptr_lane].rsc_index;
        md_index             = context->tl_rscs[rsc_index].md_index;
        key->rma_bw_md_map  |= UCS_BIT(md_index);
    }

    for (i = 0; key->rma_lanes[i] != UCP_NULL_LANE; i++) {
        lane             = key->rma_lanes[i];
        rsc_index        = select_ctx->lane_descs[lane].rsc_index;
        md_index         = context->tl_rscs[rsc_index].md_index;
        key->rma_md_map |= UCS_BIT(md_index);
    }

    if (!context->config.ext.proto_enable) {
        /* Use AM lane first for eager AM transport to simplify processing
           single/middle msg packets. */
        key->am_bw_lanes[0] = key->am_lane;
    }

    status = ucp_wireup_select_set_locality_flags(select_params, addr_indices,
                                                  key);
    if (status != UCS_OK) {
        return status;
    }

    ucp_wireup_set_dst_local_sys_devs(select_params, select_ctx, addr_indices,
                                      key);
    return UCS_OK;
}

static void ucp_wireup_filter_token_tls(ucp_worker_h worker,
                                        const ucp_tl_bitmap_t *tl_bitmap_in,
                                        ucp_tl_bitmap_t *tl_bitmap_out)
{
    ucp_rsc_index_t rsc_index;

    memset(tl_bitmap_out, 0, sizeof(*tl_bitmap_out));
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, tl_bitmap_in) {
        if (ucp_worker_iface_get_attr_v2(worker, rsc_index)->cap.flags &
            UCT_IFACE_FLAG_V2_QUERY_TOKEN) {
            UCS_STATIC_BITMAP_SET(tl_bitmap_out, rsc_index);
            continue;
        }

        ucs_trace(UCT_TL_RESOURCE_DESC_FMT " : disabled, no token query",
                  UCT_TL_RESOURCE_DESC_ARG(
                          &worker->context->tl_rscs[rsc_index].tl_rsc));
    }
}

ucs_status_t
ucp_wireup_select_lanes(ucp_ep_h ep, unsigned ep_init_flags,
                        ucp_tl_bitmap_t tl_bitmap,
                        const ucp_unpacked_address_t *remote_address,
                        unsigned *addr_indices, ucp_ep_config_key_t *key,
                        int show_error)
{
    ucp_worker_h worker                = ep->worker;
    ucp_tl_bitmap_t scalable_tl_bitmap = worker->scalable_tl_bitmap;
    ucp_tl_bitmap_t tl_bitmap_filtered;
    /* TODO: remove initialization after all ucp_wireup_add_X_lanes functions
       will support specifying a reason */
    ucp_wireup_select_context_t select_ctx;
    ucp_wireup_select_params_t select_params;
    ucs_status_t status;

    if ((key->err_mode == UCP_ERR_HANDLING_MODE_FAILOVER) &&
        (worker->context->config.ext.failover_mode ==
         UCP_FAILOVER_MODE_TOKEN)) {
        ucp_wireup_filter_token_tls(worker, &tl_bitmap, &tl_bitmap_filtered);
    } else {
        tl_bitmap_filtered = tl_bitmap;
    }

    UCS_STATIC_BITMAP_AND_INPLACE(&scalable_tl_bitmap, tl_bitmap_filtered);

    if (!UCS_STATIC_BITMAP_IS_ZERO(scalable_tl_bitmap)) {
        ucp_wireup_select_params_init(&select_params, ep, ep_init_flags,
                                      remote_address, scalable_tl_bitmap, 0);
        status = ucp_wireup_search_lanes(&select_params, key->err_mode,
                                         &select_ctx);
        if (status == UCS_OK) {
            goto out;
        }

        /* If the transport selection based on the scalable TL bitmap wasn't
         * successful, repeat the selection procedure with full TL bitmap in
         * order to select best transports based on their scores only */
    }

    ucp_wireup_select_params_init(&select_params, ep, ep_init_flags,
                                  remote_address, tl_bitmap_filtered,
                                  show_error);
    status = ucp_wireup_search_lanes(&select_params, key->err_mode,
                                     &select_ctx);
    if (status != UCS_OK) {
        return status;
    }

out:
    status = ucp_wireup_construct_lanes(&select_params, &select_ctx,
                                        addr_indices, key);
    if (status != UCS_OK) {
        return status;
    }

    /* Only two lanes must be created during CM phase (CM lane and TL lane) of
     * connection setup between two peers, if an AM lane only requested */
    ucs_assert(!ucs_test_all_flags(ep_init_flags,
                                   UCP_EP_INIT_CREATE_AM_LANE_ONLY |
                                   UCP_EP_INIT_CM_PHASE) ||
               (key->num_lanes == 2));

    return UCS_OK;
}

static ucs_status_t
ucp_wireup_select_aux_transport_by_seg_size(
        const ucp_wireup_select_context_t *select_ctx,
        const ucp_wireup_select_params_t *select_params,
        const ucp_wireup_criteria_t *criteria, uint64_t local_dev_bitmap,
        uint64_t remote_dev_bitmap, int show_error,
        ucp_wireup_select_info_t *select_info)
{
    ucs_status_t status;

    status = ucp_wireup_select_transport(select_ctx, select_params, criteria,
                                         ucp_tl_bitmap_max, UINT64_MAX,
                                         local_dev_bitmap, remote_dev_bitmap,
                                         show_error, select_info);
    if (status != UCS_OK) {
        return status;
    }

    if (ucs_fp_compare(select_info->score, 0.0) > 0) {
        return UCS_OK;
    }

    ucs_trace("ep %p: no %s transport to %s with non-zero seg_size",
              select_params->ep, criteria->title, select_params->address->name);

    return UCS_ERR_UNREACHABLE;
}

ucs_status_t
ucp_wireup_select_aux_transport(ucp_ep_h ep, unsigned ep_init_flags,
                                ucp_tl_bitmap_t tl_bitmap,
                                const ucp_unpacked_address_t *remote_address,
                                uint64_t local_dev_bitmap,
                                uint64_t remote_dev_bitmap,
                                ucp_wireup_select_info_t *select_info)
{
    ucp_wireup_select_context_t select_ctx = {};
    ucp_wireup_criteria_t criteria         = {};
    ucp_wireup_select_params_t select_params;
    ucs_status_t status;

    ucp_wireup_select_params_init(&select_params, ep, ep_init_flags,
                                  remote_address, tl_bitmap, 1);

    /* Select auxiliary transport that supports async active message callback */
    ucp_wireup_fill_aux_criteria(&criteria, ep_init_flags,
                                 UCP_ADDR_IFACE_FLAG_CB_ASYNC);
    status = ucp_wireup_select_aux_transport_by_seg_size(&select_ctx,
                                                         &select_params,
                                                         &criteria,
                                                         local_dev_bitmap,
                                                         remote_dev_bitmap, 0,
                                                         select_info);
    if (status == UCS_OK) {
        return UCS_OK;
    }

    /* Fallback to an auxiliary transport without async active message callback
     * requirement */
    ucp_wireup_fill_aux_criteria(&criteria, ep_init_flags, 0);
    return ucp_wireup_select_aux_transport_by_seg_size(&select_ctx,
                                                       &select_params,
                                                       &criteria,
                                                       local_dev_bitmap,
                                                       remote_dev_bitmap, 1,
                                                       select_info);
}
