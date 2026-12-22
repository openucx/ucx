/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <float.h>

#include "proto_init.h"
#include "proto_debug.h"
#include "proto_common.inl"
#include "proto_debug.h"
#include "proto_multi.inl"

#include <ucp/core/ucp_rkey.inl>
#include <ucs/algorithm/qsort_r.h>
#include <ucs/debug/assert.h>
#include <ucs/debug/log.h>
#include <ucs/sys/topo/base/topo.h>


/* Maximal bandwidth-to-fragment-size ratio, which is used to adjust fragment
 * sizes so they are proportional to bandwidth ratio and also do not exceed
 * maximal supported size */
static UCS_F_ALWAYS_INLINE double
ucp_proto_multi_max_frag_ratio(double max_frag_ratio, double bandwidth,
                               size_t max_frag)
{
    return ucs_max(max_frag_ratio, bandwidth / max_frag);
}

/* Maximal fragment size according to lane relative bandwidth. Due to
 * floating-point accuracy, it may be too large, so it is limited by the
 * maximal supported size */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_multi_lane_max_frag(double bandwidth, double max_frag_ratio,
                              size_t max_frag)
{
    size_t lane_max_frag = ucs_double_to_sizet(bandwidth / max_frag_ratio,
                                               max_frag);

    ucs_assertv(lane_max_frag > 0,
                "bandwidth=%f max_frag_ratio=%f max_frag=%zu", bandwidth,
                max_frag_ratio, max_frag);
    return lane_max_frag;
}

/* Static share of the lane, scaled down by the ratio of the sample of its path
 * to the path estimate */
static UCS_F_ALWAYS_INLINE double
ucp_proto_rma_lane_share(const ucp_ep_path_bw_t *state, ucp_ep_path_bw_op_t op,
                         const ucp_proto_multi_lane_priv_t *lpriv)
{
    ucp_lane_index_t lane = lpriv->super.lane;

    if (state->bandwidth[lane][op] == UCP_EP_PATH_BW_INVALID) {
        return lpriv->weight;
    }

    return lpriv->weight *
           ucs_min(state->bandwidth[lane][op] / lpriv->bandwidth, 1.0);
}

/* Split the message by the static shares of the lanes, scaled by the samples;
 * the fragment helpers need only shares proportional to the bandwidth */
static const ucp_proto_multi_lane_priv_t *
ucp_proto_rma_split_lane(const ucp_proto_multi_priv_t *mpriv,
                         const ucp_ep_path_bw_t *state, ucp_ep_path_bw_op_t op,
                         size_t length,
                         const ucp_proto_multi_lane_priv_t *lpriv,
                         ucp_proto_multi_lane_priv_t *adjusted)
{
    size_t min_frag       = ucs_max(mpriv->min_frag, UCP_MIN_BCOPY);
    double total          = 0;
    double kept           = 0;
    double max_frag_ratio = 0;
    int degraded          = 0;
    const ucp_proto_multi_lane_priv_t *candidate;
    double share, selected, min_share;
    ucp_lane_index_t i;

    for (i = 0; i < mpriv->num_lanes; ++i) {
        candidate      = &mpriv->lanes[i];
        share          = ucp_proto_rma_lane_share(state, op, candidate);
        degraded      |= share < candidate->weight;
        total         += share;
        max_frag_ratio = ucp_proto_multi_max_frag_ratio(max_frag_ratio, share,
                                                        candidate->max_frag);
    }

    if (!degraded || (total == 0)) {
        return lpriv;
    }

    /* Skip a lane whose share of the message or fragment per round is smaller
     * than the minimal fragment, since a fragment on a nearly stalled path
     * would delay the completion of every request */
    min_share = ucs_max((total * min_frag) / length, min_frag * max_frag_ratio);
    for (i = 0; i < mpriv->num_lanes; ++i) {
        share = ucp_proto_rma_lane_share(state, op, &mpriv->lanes[i]);
        if (share >= min_share) {
            kept += share;
        }
    }

    /* At least one lane must carry the data */
    if (kept == 0) {
        return lpriv;
    }

    selected = ucp_proto_rma_lane_share(state, op, lpriv);
    if (selected < min_share) {
        return NULL;
    }

    /* RMA advances the iterator only after a successful post. A local copy can
     * change the next fragment while posted descriptors stay intact. */
    *adjusted          = *lpriv;
    adjusted->max_frag = ucp_proto_multi_lane_max_frag(selected, max_frag_ratio,
                                                       lpriv->max_frag);
    /* Shares of nearly stalled paths are far below one, so give the weight
     * helper the fraction of the lane in units of the weight range */
    adjusted->weight   = ucs_proto_multi_calc_weight(
            (selected / kept) * UCP_PROTO_MULTI_WEIGHT_MAX,
            UCP_PROTO_MULTI_WEIGHT_MAX);
    return adjusted;
}

const ucp_proto_multi_lane_priv_t *ucp_proto_rma_adjust_lane(
        ucp_request_t *req, const ucp_proto_multi_priv_t *mpriv,
        const ucp_proto_multi_lane_priv_t *lpriv, ucp_ep_path_bw_op_t op,
        ucp_proto_multi_lane_priv_t *adjusted)
{
    ucp_ep_h ep                          = req->send.ep;
    khash_t(ucp_worker_ep_path_bw) *hash = &ep->worker->ep_path_bw;
    const ucp_ep_path_bw_t *state;
    size_t length;
    khiter_t it;

    if (mpriv->num_lanes < 2) {
        return lpriv;
    }

    it = kh_get(ucp_worker_ep_path_bw, hash, ep);
    if ((it == kh_end(hash)) ||
        !ucp_worker_ep_path_bw_is_current(ep, kh_value(hash, it))) {
        /* No samples of the current lanes: use the static split, and do not
         * look up the samples until path events bring new ones. The send of
         * a single-thread worker does not hold the async lock. */
        UCS_ASYNC_BLOCK(&ep->worker->async);
        ucp_ep_update_flags(ep, 0, UCP_EP_FLAG_PATH_DEGRADED);
        UCS_ASYNC_UNBLOCK(&ep->worker->async);
        return lpriv;
    }

    state  = kh_value(hash, it);
    length = (req->send.state.dt_iter.dt_class == UCP_DATATYPE_SGL) ?
             req->send.rma.sgl.length : req->send.state.dt_iter.length;
    if ((state->cfg_index != req->send.proto_config->ep_cfg_index) ||
        (length == 0)) {
        return lpriv;
    }

    return ucp_proto_rma_split_lane(mpriv, state, op, length, lpriv,
                                    adjusted);
}


/* The assignment covers the bandwidth lanes, which wireup selects per NIC */
static int ucp_proto_multi_lane_type_is_assignable(ucp_lane_type_t lane_type)
{
    return (lane_type == UCP_LANE_TYPE_RMA_BW) ||
           (lane_type == UCP_LANE_TYPE_AM_BW);
}

ucs_sys_device_t
ucp_proto_multi_get_owner_sys_dev(const ucp_proto_multi_init_params_t *params)
{
    ucs_sys_device_t reg_sys_dev = params->super.reg_mem_info.sys_dev;

    /* The device of the registered buffer is the staging buffer if any,
     * otherwise it is the application buffer.
     * Host staging and unregistered buffers have no device, so fall back to
     * the application buffer's device. */
    return (reg_sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) ?
                   reg_sys_dev :
                   params->super.super.select_param->sys_dev;
}

static ucs_memory_type_t
ucp_proto_multi_get_owner_mem_type(const ucp_proto_multi_init_params_t *params)
{
    ucs_memory_type_t reg_mem_type = params->super.reg_mem_info.type;

    /* The memory type of the registered buffer is the staging buffer's if any,
     * otherwise the application buffer's.
     * Only unregistered buffers have no memory type, so fall back to the
     * application buffer's memory type. */
    return (reg_mem_type != UCS_MEMORY_TYPE_UNKNOWN) ?
                   reg_mem_type :
                   (ucs_memory_type_t)params->super.super.select_param->mem_type;
}

const ucs_sys_device_bitmap_t *ucp_proto_multi_get_assigned_nic_bitmap(
        const ucp_proto_multi_init_params_t *params,
        ucs_sys_device_t owner_sys_dev)
{
    const ucp_proto_init_params_t *init_params = &params->super.super;
    ucp_context_h context                      = init_params->worker->context;
    const ucs_sys_device_bitmap_t *bitmap      = NULL;
    const char *UCS_V_UNUSED owner_desc;

    if (context->gpu_nic_assignment == NULL) {
        /* No assignment configured. */
        return NULL;
    }

    if (!ucp_proto_multi_lane_type_is_assignable(params->middle.lane_type)) {
        owner_desc = "no RMA_BW or AM_BW lanes";
        goto out;
    }

    if (owner_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
        /* E.g. host memory, or managed memory without a preferred location */
        owner_desc = "unknown device";
        goto out;
    }

    bitmap     = ucp_gpu_nic_assignment_lookup(context->gpu_nic_assignment,
                                               owner_sys_dev);
    owner_desc = (bitmap != NULL) ? "assigned" : "device has no assignment";

out:
    ucs_trace("gpu-nic owner: proto %s sys_dev %d (%s): %s",
              ucp_proto_id_field(init_params->proto_id, name), owner_sys_dev,
              ucs_topo_sys_device_get_name(owner_sys_dev), owner_desc);
    return bitmap;
}

/* Whether a same-host lane loops back through one network device */
static int ucp_proto_multi_is_same_device_lane(
        const ucp_proto_init_params_t *params, ucp_lane_index_t lane)
{
    ucs_sys_device_t dst_local_sys_dev =
            params->ep_config_key->lanes[lane].dst_local_sys_dev;

    return (dst_local_sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) &&
           (dst_local_sys_dev == ucp_proto_common_get_sys_dev(params, lane));
}

static ucp_lane_index_t
ucp_proto_multi_find_same_device_index(const ucp_proto_init_params_t *params,
                                       const ucp_lane_index_t *lanes,
                                       ucp_lane_map_t index_map)
{
    ucp_lane_index_t index;

    ucs_for_each_bit(index, index_map) {
        if (ucp_proto_multi_is_same_device_lane(params, lanes[index])) {
            return index;
        }
    }

    return UCP_NULL_LANE;
}

static UCS_F_ALWAYS_INLINE double
ucp_proto_multi_get_avail_bw(const ucp_proto_init_params_t *params,
                             ucp_lane_index_t lane,
                             const ucp_proto_common_tl_perf_t *lane_perf,
                             const ucp_proto_lane_selection_t *selection)
{
    /* Minimal path ratio */
    static const double MIN_RATIO = 0.01;
    ucp_context_h context         = params->worker->context;
    double multi_path_ratio       = context->config.ext.multi_path_ratio;
    ucp_rsc_index_t dev_index     = ucp_proto_common_get_dev_index(params, lane);
    uint8_t path_index            = selection->dev_count[dev_index];
    double ratio;

    if (UCS_CONFIG_DBL_IS_AUTO(multi_path_ratio)) {
        ratio = ucs_min(1.0 - (lane_perf->path_ratio * path_index),
                        lane_perf->path_ratio);
    } else {
        ratio = 1.0 - (multi_path_ratio * path_index);
    }

    if (ratio < MIN_RATIO) {
        /* The iface BW is entirely consumed by the selected paths. But we still
         * need to assign some minimal BW to the these extra paths in order to
         * select them. We divide min ratio of the iface BW by path_index so
         * that each additional path on the same device has lower bandwidth. */
        ratio = MIN_RATIO / path_index;
    }

    ucs_trace("ratio=%0.3f path_index=%u" UCP_PROTO_BW_FMT(avail_bw)
              " " UCP_PROTO_LANE_FMT, ratio, path_index,
              UCP_PROTO_BW_ARG(lane_perf->bandwidth * ratio),
              UCP_PROTO_LANE_ARG(params, lane, lane_perf));
    return lane_perf->bandwidth * ratio;
}

static int ucp_proto_multi_sys_dev_cmp(const void *pa, const void *pb,
                                       void *UCS_V_UNUSED arg)
{
    ucs_sys_device_t sys_dev1 = *(const ucs_sys_device_t*)pa;
    ucs_sys_device_t sys_dev2 = *(const ucs_sys_device_t*)pb;

    return ucs_topo_sys_device_cmp(sys_dev1, sys_dev2);
}

static ucp_lane_index_t ucp_proto_multi_find_max_avail_bw_lane(
        const ucp_proto_init_params_t *params, const ucp_lane_index_t *lanes,
        const ucp_proto_common_tl_perf_t *lanes_perf,
        const ucp_proto_lane_selection_t *selection, ucp_lane_map_t index_map,
        unsigned owner_sys_dev_ord)
{
    /* Initial value is 1Bps, so we don't consider lanes with lower available
     * bandwidth. */
    double max_avail_bw              = 1.0;
    ucp_lane_map_t lane_map          = 0;
    ucp_lane_index_t num_max_bw_devs = 0;
    ucs_sys_device_t sys_devs[UCP_PROTO_MAX_LANES];
    ucp_lane_index_t i, index, selected_index, first_max_bw_lane;
    const ucp_proto_common_tl_perf_t *lane_perf;
    ucs_sys_device_t sys_dev, selected_sys_dev;
    const char *UCS_V_UNUSED tie_break;
    unsigned seed;
    double avail_bw;
    int cmp;

    ucs_assert(index_map != 0);

    ucs_log_indent(1);

    /* Pass 1: find max avail_bw and the set of lanes with that bandwidth. */
    ucs_for_each_bit(index, index_map) {
        lane_perf = &lanes_perf[lanes[index]];
        avail_bw = ucp_proto_multi_get_avail_bw(params, lanes[index], lane_perf,
                                                selection);
        cmp      = ucs_fp_compare(avail_bw, max_avail_bw);
        if (cmp > 0) {
            max_avail_bw = avail_bw;
            lane_map     = UCS_BIT(index);
        } else if (cmp == 0) {
            lane_map |= UCS_BIT(index);
        }
    }

    ucs_log_indent(-1);

    if (lane_map == 0) {
        return UCP_NULL_LANE;
    }

    first_max_bw_lane = ucs_ffs64(lane_map);

    if (ucs_popcount(lane_map) == 1) {
        selected_index = first_max_bw_lane;
        tie_break      = "unique";
        goto out;
    }

    if (owner_sys_dev_ord == UCS_SYS_DEVICE_ORDINAL_INVALID) {
        /* Without a device ordinal, e.g. host memory */
        tie_break = "first-max";
        goto out_select_same_device;
    }

    /* Pass 2: collect unique sys_devs among the tied lanes. */
    ucs_for_each_bit(index, lane_map) {
        sys_dev = ucp_proto_common_get_sys_dev(params, lanes[index]);
        if (sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
            /* PCI ordering requires a known system device for every lane. */
            selected_index = first_max_bw_lane;
            tie_break      = "first-max";
            goto out;
        }

        for (i = 0; i < num_max_bw_devs; ++i) {
            if (sys_dev == sys_devs[i]) {
                break;
            }
        }

        if (i == num_max_bw_devs) {
            sys_devs[num_max_bw_devs++] = sys_dev;
        }
    }

    ucs_assert_always(num_max_bw_devs > 0);

    /* Sort sys_devs by PCI bus id so every rank on the node observes the same
     * ordering, regardless of local device discovery order. */
    ucs_qsort_r(sys_devs, num_max_bw_devs, sizeof(sys_devs[0]),
                ucp_proto_multi_sys_dev_cmp, NULL);

    /* Use the device's BDF ordinal as seed: it is the device's rank among all
     * devices of the same class ordered by bus id, so seeds for neighboring
     * devices are consecutive as the algorithm requires (e.g GPU0 and GPU1). */
    seed             = owner_sys_dev_ord % num_max_bw_devs;
    selected_sys_dev = sys_devs[seed];

    /* Pass 3: keep the tied indices whose lanes are on selected_sys_dev. */
    ucs_for_each_bit(index, lane_map) {
        if (ucp_proto_common_get_sys_dev(params, lanes[index]) !=
            selected_sys_dev) {
            lane_map &= ~UCS_BIT(index);
        }
    }

    ucs_assertv(lane_map != 0, "selected_sys_dev=%d num_max_bw_devs=%u seed=%u",
                selected_sys_dev, num_max_bw_devs, seed);

    ucs_trace("device-ordinal tie-break: bdf_ord %u num_max_bw_devs %u "
              "seed %u -> sys_dev %d",
              owner_sys_dev_ord, num_max_bw_devs, seed, selected_sys_dev);

    tie_break = "device-ordinal";

out_select_same_device:
    /* Prefer a lane which loops back through one device, so the data does not
     * go through the network, and the lanes do not cross between the devices
     * of the host. A same-device lane which moves the memory twice over a root
     * port link was dropped by ucp_proto_multi_filter_p2p_hairpin_lanes(). */
    selected_index = ucp_proto_multi_find_same_device_index(params, lanes,
                                                            lane_map);
    if (selected_index != UCP_NULL_LANE) {
        tie_break = "same-device";
    } else {
        selected_index = ucs_ffs64(lane_map);
    }

out:
    ucs_trace("max avail bw lane: proto %s num_selected %u tie-break %s "
              "index %u " UCP_PROTO_LANE_FMT,
              ucp_proto_id_field(params->proto_id, name), selection->num_lanes,
              tie_break, selected_index,
              UCP_PROTO_LANE_ARG(params, lanes[selected_index],
                                 &lanes_perf[lanes[selected_index]]));
    return selected_index;
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_select_add_lane(ucp_proto_lane_selection_t *selection,
                          const ucp_proto_init_params_t *params,
                          ucp_lane_index_t lane)
{
    ucp_rsc_index_t dev_index = ucp_proto_common_get_dev_index(params, lane);

    ucs_assertv(selection->num_lanes < UCP_PROTO_MAX_LANES,
                "selection num_lanes=%u max_lanes=%u", selection->num_lanes,
                UCP_PROTO_MAX_LANES);
    selection->lanes[selection->num_lanes++] = lane;
    selection->lane_map                     |= UCS_BIT(lane);
    selection->dev_count[dev_index]++;
}

static void ucp_proto_multi_select_bw_lanes(
        const ucp_proto_init_params_t *params, const ucp_lane_index_t *lanes,
        ucp_lane_index_t num_lanes, ucp_lane_index_t max_lanes,
        const ucp_proto_common_tl_perf_t *lanes_perf, int fixed_first_lane,
        unsigned owner_sys_dev_ord, ucp_proto_lane_selection_t *selection)
{
    ucp_lane_index_t i, lane_index;
    ucp_lane_map_t index_map;

    memset(selection, 0, sizeof(*selection));

    /* Select all available indexes */
    index_map = UCS_MASK(num_lanes);

    if (fixed_first_lane) {
        ucp_proto_select_add_lane(selection, params, lanes[0]);
        index_map &= ~UCS_BIT(0);
    }

    for (i = fixed_first_lane ? 1 : 0; i < ucs_min(max_lanes, num_lanes); ++i) {
        /* Greedy algorithm: find the best option at every step */
        lane_index = ucp_proto_multi_find_max_avail_bw_lane(params, lanes,
                                                            lanes_perf,
                                                            selection,
                                                            index_map,
                                                            owner_sys_dev_ord);
        if (lane_index == UCP_NULL_LANE) {
            break;
        }

        ucp_proto_select_add_lane(selection, params, lanes[lane_index]);
        index_map &= ~UCS_BIT(lane_index);
    }

    /* TODO: Aggregate performance:
     * Split full iface bandwidth between selected paths, according to the total
     * path ratio */
}

static ucp_sys_dev_map_t ucp_proto_multi_init_flush_sys_dev_mask(
        const ucp_proto_multi_init_params_t *params, ucp_lane_index_t lane)
{
    const ucp_rkey_config_key_t *key = params->super.super.rkey_config_key;
    ucs_sys_device_t dst_sys_dev     =
        params->super.super.ep_config_key->lanes[lane].dst_sys_dev;

    /* Flush needed when remote lane sys_dev is not the final memory sys_dev */
    if ((key == NULL) || !ucp_rkey_need_remote_flush(key) ||
        (dst_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) ||
        (dst_sys_dev == key->sys_dev)) {
        return 0;
    }

    return UCS_BIT(key->sys_dev);
}

static UCS_F_ALWAYS_INLINE ucs_sys_dev_distance_t
ucp_proto_multi_lane_distance(const ucp_proto_common_tl_perf_t *tl_perf)
{
    ucs_sys_dev_distance_t d;

    d.latency   = tl_perf->sys_latency;
    d.bandwidth = tl_perf->bandwidth;
    return d;
}

/*
 * Resolve the id used to pick one device among the closest network devices when
 * UCX_SINGLE_NET_DEVICE is enabled. When node_local_id is 'auto', the requesting
 * device's BDF class ordinal is used, so the network device is chosen according
 * to the local accelerator (e.g. GPU) without the user having to assign an id
 * per process. Devices with no ordinal (e.g. host memory) fall back to 0.
 */
static unsigned long
ucp_proto_multi_single_net_dev_id(const ucp_context_t *context,
                                  unsigned owner_sys_dev_ord)
{
    if (context->config.node_local_id != UCS_ULUNITS_AUTO) {
        return context->config.node_local_id;
    }

    return (owner_sys_dev_ord == UCS_SYS_DEVICE_ORDINAL_INVALID) ?
                   0 :
                   owner_sys_dev_ord;
}

static ucp_lane_index_t ucp_proto_multi_filter_single_net_device(
        ucp_lane_index_t num_lanes, const ucp_proto_init_params_t *params,
        const ucp_proto_common_tl_perf_t *tl_perfs, int fixed_first_lane,
        unsigned owner_sys_dev_ord, ucp_lane_index_t *lanes)
{
    ucp_context_h context                   = params->worker->context;
    ucp_lane_index_t num_min_dist_devs      = 0;
    ucs_sys_dev_distance_t min_distance     = ucs_topo_max_distance;
    char UCS_V_UNUSED node_local_id_str[24] = "";
    ucs_sys_dev_distance_t lane_dist;
    ucs_sys_device_t sys_devs[UCP_PROTO_MAX_LANES];
    ucp_lane_index_t i, lane, seed, num_filtered_lanes;
    ucp_lane_map_t lane_map;
    ucs_sys_device_t sys_dev, selected_sys_dev;
    const uct_tl_resource_desc_t *tl_rsc;
    unsigned long selection_id;
    int cmp;

    if (ucs_log_is_enabled(UCS_LOG_LEVEL_TRACE)) {
        ucs_config_sprintf_ulunits(node_local_id_str, sizeof(node_local_id_str),
                                   &context->config.node_local_id, NULL);
    }

    ucs_trace("single net dev: proto=%s node_local_id=%s owner_sys_dev_ord=%u "
              "num_lanes=%u fixed_first_lane=%d",
              ucp_proto_id_field(params->proto_id, name), node_local_id_str,
              owner_sys_dev_ord, num_lanes, fixed_first_lane);

    /* Pass 1: collect net lanes at the min distance (min latency, max BW). */
    lane_map = 0;
    for (i = 0; i < num_lanes; ++i) {
        lane = lanes[i];
        if (!ucp_proto_common_is_net_dev(params, lane)) {
            continue;
        }

        lane_dist = ucp_proto_multi_lane_distance(&tl_perfs[lane]);
        cmp       = ucs_topo_distance_cmp(&lane_dist, &min_distance);
        if (cmp < 0) {
            min_distance = lane_dist;
            lane_map     = UCS_BIT(lane);
        } else if (cmp == 0) {
            lane_map |= UCS_BIT(lane);
        }
    }

    /* Pass 2: collect unique sys_devices for lanes at min distance. */
    ucs_for_each_bit(lane, lane_map) {
        sys_dev = ucp_proto_common_get_sys_dev(params, lane);
        for (i = 0; i < num_min_dist_devs; ++i) {
            if (sys_dev == sys_devs[i]) {
                break;
            }
        }

        if (i == num_min_dist_devs) {
            sys_devs[num_min_dist_devs++] = sys_dev;
        }
    }

    if (num_min_dist_devs == 0) {
        return num_lanes;
    }

    /* Sort sys_devs by PCI bus id so every rank on the node observes the same
     * ordering, regardless of local device discovery order. */
    ucs_qsort_r(sys_devs, num_min_dist_devs, sizeof(sys_devs[0]),
                ucp_proto_multi_sys_dev_cmp, NULL);

    /* Select a single device based on the resolved selection id.
     * This calculation assumes that there is symmetry in the topology, 
     * and also that local ids are consecutive between ranks that see 
     * the same devices with the same minimum distance. */
    selection_id     = ucp_proto_multi_single_net_dev_id(context,
                                                         owner_sys_dev_ord);
    seed             = selection_id % num_min_dist_devs;
    selected_sys_dev = sys_devs[seed];

    ucs_trace("single net dev: pick selection_id %lu %% num_min_dist_devs %u "
              "-> seed %u sys_dev %d",
              selection_id, num_min_dist_devs, seed, selected_sys_dev);

    /* Pass 3: drop net lanes not on sys_devs[seed].
     *         Non-net lanes and a required fixed first lane are kept. */
    for (i = !!fixed_first_lane, num_filtered_lanes = i; i < num_lanes; ++i) {
        lane   = lanes[i];
        tl_rsc = ucp_proto_common_get_tl_rsc(params, lane);
        if ((tl_rsc->dev_type == UCT_DEVICE_TYPE_NET) &&
            (tl_rsc->sys_device != selected_sys_dev)) {
            ucs_trace("single net dev: filtered out " UCP_PROTO_LANE_FMT,
                      UCP_PROTO_LANE_ARG(params, lane, &tl_perfs[lane]));
            continue;
        }

        lanes[num_filtered_lanes++] = lane;
    }

    ucs_trace("single net dev: kept %u/%u lanes", num_filtered_lanes,
              num_lanes);

    return num_filtered_lanes;
}

/* Check whether the multi-lane protocol is applicable. */
static ucs_status_t
ucp_proto_multi_check_params(const ucp_proto_multi_init_params_t *params)
{
    ucs_assertv(params->max_rails.max_lanes <= UCP_PROTO_MAX_LANES,
                "proto %s: max_lanes=%u exceeds UCP_PROTO_MAX_LANES=%d",
                ucp_proto_id_field(params->super.super.proto_id, name),
                params->max_rails.max_lanes, UCP_PROTO_MAX_LANES);
    ucs_assertv(params->max_rails.max_assigned_lanes <= UCP_PROTO_MAX_LANES,
                "proto %s: max_assigned_lanes=%u exceeds "
                "UCP_PROTO_MAX_LANES=%d",
                ucp_proto_id_field(params->super.super.proto_id, name),
                params->max_rails.max_assigned_lanes, UCP_PROTO_MAX_LANES);

    if ((ucp_proto_select_op_flags(params->super.super.select_param) &
         UCP_PROTO_SELECT_OP_FLAG_RESUME) &&
        !(params->super.flags & UCP_PROTO_COMMON_INIT_FLAG_RESUME)) {
        return UCS_ERR_UNSUPPORTED;
    }

    if (!ucp_proto_common_init_check_err_handling(&params->super) ||
        (params->max_rails.max_lanes == 0)) {
        return UCS_ERR_UNSUPPORTED;
    }

    ucs_assertv(params->max_rails.max_assigned_lanes > 0,
                "proto %s: max_assigned_lanes is 0 while max_lanes=%u",
                ucp_proto_id_field(params->super.super.proto_id, name),
                params->max_rails.max_lanes);

    if (!ucp_proto_common_check_memtype_copy(&params->super)) {
        return UCS_ERR_UNSUPPORTED;
    }

    return UCS_OK;
}

/* Find the first lane and the remaining candidate lanes. */
static ucs_status_t
ucp_proto_multi_find_lanes(const ucp_proto_multi_init_params_t *params,
                           ucp_lane_index_t *lanes,
                           ucp_lane_index_t *num_lanes_p)
{
    ucp_lane_index_t num_lanes;

    /* Find first lane */
    num_lanes = ucp_proto_common_find_lanes(
            &params->super.super, params->super.flags, params->first.lane_type,
            params->first.tl_cap_flags, params->first.tl_v2_cap_flags,
            1, 0, ucp_proto_common_filter_min_frag, lanes);
    if (num_lanes == 0) {
        ucs_trace("no lanes for %s",
                  ucp_proto_id_field(params->super.super.proto_id, name));
        return UCS_ERR_NO_ELEM;
    }

    /* Find rest of the lanes */
    num_lanes += ucp_proto_common_find_lanes(
            &params->super.super, params->super.flags, params->middle.lane_type,
            params->middle.tl_cap_flags, params->middle.tl_v2_cap_flags,
            UCP_PROTO_MAX_LANES - 1, UCS_BIT(lanes[0]),
            ucp_proto_common_filter_min_frag, lanes + 1);

    *num_lanes_p = num_lanes;
    return UCS_OK;
}

/* Relax the assignment after a lane on an assigned NIC has failed. The
 * endpoint and any remote key already constrain the live candidates. */
static UCS_F_NOINLINE ucp_md_map_t ucp_proto_multi_failover_reg_md_map(
        const ucp_proto_init_params_t *params,
        const ucs_sys_device_bitmap_t *assigned_nics, ucs_sys_device_t gpu,
        ucs_memory_type_t mem_type)
{
    const ucp_ep_config_key_t *key = params->ep_config_key;
    ucp_context_h context          = params->worker->context;
    ucp_lane_map_t failed_lanes    = ucp_ep_config_get_failed_lanes(key);
    ucp_lane_index_t lane;
    ucs_sys_device_t sys_dev;
    ucp_md_map_t reg_md_map;

    ucs_for_each_bit(lane, failed_lanes) {
        if (!ucp_proto_common_is_net_dev(params, lane)) {
            continue;
        }

        sys_dev = ucp_proto_common_get_sys_dev(params, lane);
        if (!ucp_gpu_nic_bitmap_get(assigned_nics, sys_dev)) {
            continue;
        }

        reg_md_map = context->reg_md_map[mem_type] &
                     ucp_context_get_net_md_map(context);
        if (UCP_MEM_IS_GPU(mem_type)) {
            reg_md_map = ucp_context_select_reg_mds(context, reg_md_map, gpu);
        }

        return reg_md_map;
    }

    return 0;
}

/* Resolve the owner GPU's assignment and apply it to the assignable lanes.
 * Set *max_lanes_p to the maximal number of lanes to select. */
static ucs_status_t ucp_proto_multi_filter_gpu_nic_lanes(
        const ucp_proto_multi_init_params_t *params,
        ucs_sys_device_t gpu_sys_dev, ucp_lane_index_t *lanes,
        ucp_lane_index_t *num_lanes_p, ucp_lane_index_t *max_lanes_p)
{
    const ucp_proto_init_params_t *init_params = &params->super.super;
    ucp_context_h context                      = init_params->worker->context;
    ucp_lane_index_t num_lanes                 = *num_lanes_p;
    ucp_lane_index_t num_filtered_lanes        = 0;
    ucp_lane_index_t num_bulk_lanes_kept       = 0;
    ucp_lane_index_t num_gpu_lanes_kept        = 0;
    const ucs_sys_device_bitmap_t *assigned_nic_bitmap;
    ucp_md_map_t failover_md_map;
    ucp_lane_index_t i, lane, num_removed_lanes;
    ucs_memory_type_t mem_type;
    ucp_lane_type_t lane_type;
    ucs_sys_device_t lane_sys_dev;
    ucp_rsc_index_t rsc_index;
    ucp_md_index_t md_index;

    assigned_nic_bitmap = ucp_proto_multi_get_assigned_nic_bitmap(params,
                                                                  gpu_sys_dev);
    if (assigned_nic_bitmap == NULL) {
        *max_lanes_p = params->max_rails.max_lanes;
        return UCS_OK;
    }

    mem_type        = ucp_proto_multi_get_owner_mem_type(params);
    failover_md_map = ucp_proto_multi_failover_reg_md_map(
            init_params, assigned_nic_bitmap, gpu_sys_dev, mem_type);

    /* Classify before compaction because index zero has the first-lane role. */
    for (i = 0; i < num_lanes; ++i) {
        lane      = lanes[i];
        lane_type = (i == 0) ? params->first.lane_type :
                               params->middle.lane_type;
        if (!ucp_proto_multi_lane_type_is_assignable(lane_type)) {
            /* In practice this is the first AM lane, selected by wireup per
             * endpoint regardless of the buffer's GPU, which carries its
             * share of the data on a possibly unassigned NIC. Only the
             * AM-first protocols are affected: tag and AM eager multi, and
             * rndv/am. RMA_BW protocols declare no AM lane type, so all their
             * lanes are checked and no traffic can leak.
             * TODO: restrict the AM lane as well. */
            lanes[num_filtered_lanes++] = lane;
            continue;
        }

        /* The assignment covers only NICs, e.g. cuda_ipc lanes are kept */
        if (!ucp_proto_common_is_net_dev(init_params, lane)) {
            lanes[num_filtered_lanes++] = lane;
            ++num_bulk_lanes_kept;
            continue;
        }

        /* The assignment covers only NICs that can register the buffer
         * (e.g. tcp lanes are kept). */
        rsc_index = ucp_proto_common_get_rsc_index(init_params, lane);
        md_index  = context->tl_rscs[rsc_index].md_index;
        if (!UCS_BIT_GET(context->reg_md_map[mem_type], md_index)) {
            ucs_trace("assignment keeps lane %d: md %s cannot register %s "
                      "memory",
                      lane, context->tl_mds[md_index].rsc.md_name,
                      ucs_memory_type_names[mem_type]);
            lanes[num_filtered_lanes++] = lane;
            ++num_bulk_lanes_kept;
            continue;
        }

        lane_sys_dev = ucp_proto_common_get_sys_dev(init_params, lane);

        if (!ucp_gpu_nic_bitmap_get(assigned_nic_bitmap, lane_sys_dev) &&
            !UCS_BIT_GET(failover_md_map, md_index)) {
            ucs_trace("assignment removes lane %d on network sys_dev %d", lane,
                      lane_sys_dev);
            continue;
        }

        ucs_trace("assignment keeps lane %d on network sys_dev %d", lane,
                  lane_sys_dev);
        lanes[num_filtered_lanes++] = lane;
        ++num_bulk_lanes_kept;
        ++num_gpu_lanes_kept;
    }

    num_removed_lanes = num_lanes - num_filtered_lanes;

    /* Drop the protocol if the assignment removed all its bulk lanes */
    if ((num_removed_lanes > 0) && (num_bulk_lanes_kept == 0)) {
        ucs_debug("proto %s: no lane matches the assignment of gpu %s "
                  "(sys_dev %d), dropping %u lanes",
                  ucp_proto_id_field(init_params->proto_id, name),
                  ucs_topo_sys_device_get_name(gpu_sys_dev), gpu_sys_dev,
                  num_lanes);
        return UCS_ERR_NO_ELEM;
    }

    *num_lanes_p = num_filtered_lanes;
    *max_lanes_p = (num_gpu_lanes_kept > 0) ?
                           params->max_rails.max_assigned_lanes :
                           params->max_rails.max_lanes;
    ucs_trace("assignment retained %u/%u lanes, max_lanes %u",
              num_filtered_lanes, num_lanes, *max_lanes_p);
    return UCS_OK;
}

/*
 * Find a local network device under the PCIe root port of the remote memory.
 * The remote key has the distances from the memory to the remote devices of
 * the lanes, and a device under the root port of the memory has the distance
 * of the same device. A same-device lane with this distance has such a device
 * on both sides. The remote key configuration, and so its distances, is shared
 * by the remote keys which compare equal, e.g. of other same-host peers whose
 * memory has the same system device index in their numbering.
 */
static ucs_sys_device_t ucp_proto_multi_find_remote_mem_root_port_dev(
        const ucp_proto_common_init_params_t *params)
{
    const ucp_proto_init_params_t *init_params   = &params->super;
    const ucp_rkey_config_key_t *rkey_config_key = init_params->rkey_config_key;
    ucs_sys_device_t sys_dev                     = UCS_SYS_DEVICE_ID_UNKNOWN;
    int has_far_lane                             = 0;
    const ucp_rkey_config_t *rkey_config;
    double near_bandwidth;
    ucp_lane_index_t lane;

    if (!(params->flags & UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS) ||
        (rkey_config_key == NULL) ||
        (rkey_config_key->sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN)) {
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    near_bandwidth = UCS_FP8_PACK_UNPACK(BANDWIDTH,
                                         ucs_topo_default_distance.bandwidth);
    rkey_config    = ucp_worker_rkey_config(init_params->worker,
                                            init_params->rkey_cfg_index);
    for (lane = 0; lane < init_params->ep_config_key->num_lanes; ++lane) {
        if (ucs_fp_compare(rkey_config->lanes_distance[lane].bandwidth,
                           near_bandwidth) != 0) {
            has_far_lane = 1;
        } else if (ucp_proto_multi_is_same_device_lane(init_params, lane)) {
            sys_dev = ucp_proto_common_get_sys_dev(init_params, lane);
        }
    }

    /* If all devices are near, the distances do not show the root port */
    return has_far_lane ? sys_dev : UCS_SYS_DEVICE_ID_UNKNOWN;
}

/*
 * Whether a same-host lane moves the data twice over the link of a PCIe root
 * port with redirected peer-to-peer traffic: one end of the lane moves the data
 * of device memory under the root port, and the other end is under the root
 * port as well, so its traffic to the memory on its side shares the link.
 */
static int ucp_proto_multi_is_p2p_hairpin_lane(
        const ucp_proto_common_init_params_t *params,
        ucs_sys_device_t remote_mem_port_dev, ucp_lane_index_t lane)
{
    const ucp_proto_init_params_t *init_params = &params->super;
    ucs_sys_device_t dst_local_sys_dev         =
            init_params->ep_config_key->lanes[lane].dst_local_sys_dev;
    ucs_sys_device_t sys_dev;

    if (dst_local_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
        /* Not a same-host lane */
        return 0;
    }

    /* The remote memory is known only by a local device under its root port */
    sys_dev = ucp_proto_common_get_sys_dev(init_params, lane);
    return ((params->reg_mem_info.type != UCS_MEMORY_TYPE_UNKNOWN) &&
            ucs_topo_is_p2p_redirected(dst_local_sys_dev,
                                       params->reg_mem_info.sys_dev)) ||
           ucs_topo_is_p2p_redirected(sys_dev, remote_mem_port_dev);
}

/*
 * Drop the lanes which move the data twice over the link of a PCIe root port,
 * unless all the lanes which are not too slow do. Such a lane shares the link
 * with the other lanes, so any part of the data on it slows down the whole
 * transfer.
 */
static ucp_lane_index_t ucp_proto_multi_filter_p2p_hairpin_lanes(
        const ucp_proto_multi_init_params_t *params,
        const ucp_proto_common_tl_perf_t *lanes_perf, int fixed_first_lane,
        ucp_lane_index_t num_lanes, ucp_lane_index_t *lanes)
{
    const ucp_lane_index_t first         = fixed_first_lane ? 1 : 0;
    ucs_sys_device_t remote_mem_port_dev =
            ucp_proto_multi_find_remote_mem_root_port_dev(&params->super);
    ucp_lane_map_t hairpin_lane_map      = 0;
    ucp_lane_index_t i, lane, num_kept_lanes;

    for (i = num_kept_lanes = first; i < num_lanes; ++i) {
        lane = lanes[i];
        if (ucp_proto_multi_is_p2p_hairpin_lane(&params->super,
                                                remote_mem_port_dev, lane)) {
            hairpin_lane_map |= UCS_BIT(lane);
        } else {
            lanes[num_kept_lanes++] = lane;
        }
    }

    if (num_kept_lanes == first) {
        /* None was moved */
        if (hairpin_lane_map != 0) {
            ucs_trace("all %u lanes move the data twice over a root port "
                      "link, keeping them", num_lanes - first);
        }

        return num_lanes;
    }

    ucs_for_each_bit(lane, hairpin_lane_map) {
        ucs_trace("drop " UCP_PROTO_LANE_FMT " local-sysdev %d: moves the "
                  "data twice over a root port link",
                  UCP_PROTO_LANE_ARG(&params->super.super, lane,
                                     &lanes_perf[lane]),
                  params->super.super.ep_config_key->lanes[lane]
                          .dst_local_sys_dev);
    }

    return num_kept_lanes;
}

/* Get the performance and maximal bandwidth of all candidate lanes. */
static ucs_status_t
ucp_proto_multi_query_lanes(const ucp_proto_multi_init_params_t *params,
                            const ucp_lane_index_t *lanes,
                            ucp_lane_index_t num_lanes,
                            ucp_proto_common_tl_perf_t *lanes_perf,
                            ucp_lane_map_t *queried_lane_map_p,
                            double *max_bandwidth_p)
{
    double max_bandwidth = 0;
    ucp_proto_common_tl_perf_t *lane_perf;
    ucp_lane_index_t i, lane;
    ucs_status_t status;

    /* Get bandwidth of all lanes and max_bandwidth */
    for (i = 0; i < num_lanes; ++i) {
        lane      = lanes[i];
        lane_perf = &lanes_perf[lane];

        status = ucp_proto_common_get_lane_perf(&params->super, lane, lane_perf);
        if (status != UCS_OK) {
            return status;
        }

        *queried_lane_map_p |= UCS_BIT(lane);

        /* Calculate maximal bandwidth of all lanes, to skip slow lanes */
        max_bandwidth = ucs_max(max_bandwidth, lane_perf->bandwidth);
    }

    *max_bandwidth_p = max_bandwidth;
    return UCS_OK;
}

/* Filter out lanes that are too slow relative to the fastest lane. */
static ucp_lane_index_t
ucp_proto_multi_filter_slow_lanes(const ucp_proto_multi_init_params_t *params,
                                  const ucp_proto_common_tl_perf_t *lanes_perf,
                                  double max_bandwidth, int fixed_first_lane,
                                  ucp_lane_index_t num_lanes,
                                  ucp_lane_index_t *lanes)
{
    const double max_bw_ratio =
            params->super.super.worker->context->config.ext.multi_lane_max_ratio;
    const ucp_proto_common_tl_perf_t *lane_perf;
    ucp_lane_index_t i, lane, num_fast_lanes;

    /* Filter out slow lanes */
    for (i = fixed_first_lane ? 1 : 0, num_fast_lanes = i; i < num_lanes; ++i) {
        lane      = lanes[i];
        lane_perf = &lanes_perf[lane];
        if ((lane_perf->bandwidth * max_bw_ratio) < max_bandwidth) {
            /* Bandwidth on this lane is too low compared to the fastest
               available lane, so it's not worth using it */
            ucs_trace("drop " UCP_PROTO_LANE_FMT,
                      UCP_PROTO_LANE_ARG(&params->super.super, lane, lane_perf));
        } else {
            lanes[num_fast_lanes++] = lane;
            ucs_trace("avail " UCP_PROTO_LANE_FMT,
                      UCP_PROTO_LANE_ARG(&params->super.super, lane, lane_perf));
        }
    }

    return num_fast_lanes;
}

/* Select the lanes to use from the filtered candidates. */
static void
ucp_proto_multi_select_lanes(const ucp_proto_multi_init_params_t *params,
                             const ucp_lane_index_t *lanes,
                             ucp_lane_index_t num_lanes,
                             ucp_lane_index_t max_lanes,
                             const ucp_proto_common_tl_perf_t *lanes_perf,
                             int fixed_first_lane, unsigned owner_sys_dev_ord,
                             ucp_proto_lane_selection_t *selection)
{
    ucs_log_indent(1);

    ucp_proto_multi_select_bw_lanes(&params->super.super, lanes, num_lanes,
                                    max_lanes, lanes_perf, fixed_first_lane,
                                    owner_sys_dev_ord, selection);

    ucs_assertv(ucs_ilog2(selection->lane_map) < UCP_MAX_LANES,
                "lane_map exceeds max number of lanes: lane_map=0x%" PRIx64,
                (uint64_t)selection->lane_map);

    ucs_log_indent(-1);

    ucs_trace("selected %u lanes for %s", selection->num_lanes,
              ucp_proto_id_field(params->super.super.proto_id, name));
}

/* Calculate the aggregate performance of the selected lanes. */
static void
ucp_proto_multi_aggregate_perf(const ucp_proto_multi_init_params_t *params,
                               const ucp_proto_lane_selection_t *selection,
                               const ucp_proto_common_tl_perf_t *lanes_perf,
                               ucp_proto_common_tl_perf_t *perf,
                               double *max_frag_ratio_p,
                               double *min_bandwidth_p)
{
    double max_frag_ratio = 0;
    double min_bandwidth  = DBL_MAX;
    const ucp_proto_common_tl_perf_t *lane_perf;
    ucp_lane_index_t lane;

    ucs_log_indent(1);

    perf->bandwidth          = 0;
    perf->send_pre_overhead  = 0;
    perf->send_post_overhead = 0;
    perf->recv_overhead      = 0;
    perf->latency            = 0;
    perf->sys_latency        = 0;
    perf->min_length         = 0;

    ucs_for_each_bit(lane, selection->lane_map) {
        lane_perf = &lanes_perf[lane];
        ucs_trace(UCP_PROTO_LANE_FMT UCP_PROTO_TIME_FMT(send_pre_overhead)
                  UCP_PROTO_TIME_FMT(send_post_overhead)
                  UCP_PROTO_TIME_FMT(recv_overhead),
                  UCP_PROTO_LANE_ARG(&params->super.super, lane, lane_perf),
                  UCP_PROTO_TIME_ARG(lane_perf->send_pre_overhead),
                  UCP_PROTO_TIME_ARG(lane_perf->send_post_overhead),
                  UCP_PROTO_TIME_ARG(lane_perf->recv_overhead));

        max_frag_ratio = ucp_proto_multi_max_frag_ratio(max_frag_ratio,
                                                        lane_perf->bandwidth,
                                                        lane_perf->max_frag);

        min_bandwidth = ucs_min(min_bandwidth, lane_perf->bandwidth);

        /* Update aggregated performance metric */
        perf->bandwidth          += lane_perf->bandwidth;
        perf->send_pre_overhead  += lane_perf->send_pre_overhead;
        perf->send_post_overhead += lane_perf->send_post_overhead;
        perf->recv_overhead      += lane_perf->recv_overhead;
        perf->latency             = ucs_max(perf->latency, lane_perf->latency);
        perf->sys_latency         = ucs_max(perf->sys_latency,
                                            lane_perf->sys_latency);
    }

    ucs_log_indent(-1);

    *max_frag_ratio_p = max_frag_ratio;
    *min_bandwidth_p  = min_bandwidth;
}

/* Initialize multi-lane private data and relative weights */
static ucs_status_t
ucp_proto_multi_init_priv(const ucp_proto_multi_init_params_t *params,
                          const ucp_proto_lane_selection_t *selection,
                          const ucp_proto_common_tl_perf_t *lanes_perf,
                          double max_frag_ratio, double min_bandwidth,
                          ucp_proto_common_tl_perf_t *perf,
                          ucp_proto_multi_priv_t *mpriv,
                          ucp_md_map_t *reg_md_map_p)
{
    const ucp_proto_common_tl_perf_t *lane_perf;
    ucp_proto_multi_lane_priv_t *lpriv;
    const uct_iface_attr_v2_t *attr_v2;
    uint64_t v2_cap_flags;
    int sgl_is_put;
    size_t min_length;
    size_t max_frag, min_end_offset, min_chunk;
    uint32_t weight_sum;
    ucp_rsc_index_t rsc_index;
    ucp_lane_index_t lane;
    ucp_md_map_t reg_md_map;

    v2_cap_flags        = params->first.tl_v2_cap_flags |
                          params->middle.tl_v2_cap_flags;
    sgl_is_put          = v2_cap_flags & UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY;
    reg_md_map          = ucp_proto_common_reg_md_map(&params->super,
                                                      selection->lane_map);
    mpriv->reg_md_map   = reg_md_map | params->initial_reg_md_map;
    mpriv->lane_map     = selection->lane_map;
    mpriv->num_lanes    = 0;
    mpriv->min_frag     = 0;
    mpriv->min_get_frag = 0;
    mpriv->max_frag_sum = 0;
    mpriv->align_thresh = 1;
    perf->max_frag      = 0;
    weight_sum          = 0;
    min_end_offset      = 0;

    ucs_for_each_bit(lane, selection->lane_map) {
        lpriv     = &mpriv->lanes[mpriv->num_lanes++];
        lane_perf = &lanes_perf[lane];

        ucp_proto_common_lane_priv_init(&params->super, mpriv->reg_md_map, lane,
                                        &lpriv->super);
        /* Path samples are compared with the bandwidth of one path, which the
         * system distances limit like the bandwidth of the lane */
        lpriv->bandwidth = ucs_min(lane_perf->path_bandwidth,
                                   lane_perf->bandwidth);

        max_frag = ucp_proto_multi_lane_max_frag(lane_perf->bandwidth,
                                                 max_frag_ratio,
                                                 lane_perf->max_frag);

        /* Min chunk is scaled, but must be within HW limits.
           Min chunk cannot be less than UCP_MIN_BCOPY, as it's not worth to
           split tiny messages. */
        min_chunk       = ucs_min(lane_perf->max_frag,
                                  ucs_max(UCP_MIN_BCOPY,
                                          lane_perf->bandwidth *
                                          params->min_chunk / min_bandwidth));
        max_frag        = ucs_max(max_frag, min_chunk);
        lpriv->max_frag = max_frag;
        perf->max_frag += max_frag;

        lpriv->weight = ucs_proto_multi_calc_weight(lane_perf->bandwidth,
                                                    perf->bandwidth);

        /* Calculate minimal message length according to lane's relative weight:
           When the message length is scaled by this lane's weight, it must not
           be lower than 'lane_perf->min_length'. Proof of the below formula:

            Since we calculated min_length by our formula:
                length >= (lane_perf->min_length << SHIFT) / weight

            Let's mark "(lane_perf->min_length << SHIFT)" as "M" for simplicity:
                length >= M / weight

            Since weight <= mask + 1, then weight - (mask + 1) <= 0, so we get:
                length >= (M + weight - (mask + 1)) / weight)

            Changing order:
                length >= ((M - mask) + (weight - 1)) / weight)

            The righthand expression is actually rounding up the result of
            "M - mask" divided by weight. So if we multiplied the righthand
            expression by weight, it would be >= "M - mask".
            We can multiply both sides by weight and get:
                length * weight >= "righthand expression" * weight >= M - mask
            So:
                length * weight >= M - mask

            Changing order:
                length * weight + mask >= M = lane_perf->min_length << SHIFT

            Shifting right, we get the needed inequality, which means the result
            of ucp_proto_multi_scaled_length() will be always greater or equal
            to min_length:
                (length * weight + mask) >> SHIFT >= lane_perf->min_length
        */
        min_length = (lane_perf->min_length << UCP_PROTO_MULTI_WEIGHT_SHIFT) /
                     lpriv->weight;
        ucs_assert(ucp_proto_multi_scaled_length(lpriv->weight, min_length) >=
                   lane_perf->min_length);

        weight_sum           += lpriv->weight;
        perf->min_length      = ucs_max(perf->min_length, min_length);
        min_end_offset       += min_chunk;
        mpriv->min_frag       = ucs_max(mpriv->min_frag, lane_perf->min_length);
        mpriv->max_frag_sum  += lpriv->max_frag;
        lpriv->weight_sum     = weight_sum;
        lpriv->min_end_offset = min_end_offset;
        lpriv->max_frag_sum   = mpriv->max_frag_sum;
        lpriv->opt_align      = ucp_proto_multi_get_lane_opt_align(params, lane);
        mpriv->align_thresh   = ucs_max(mpriv->align_thresh, lpriv->opt_align);
        lpriv->flush_sys_dev_mask =
                ucp_proto_multi_init_flush_sys_dev_mask(params, lane);

        mpriv->min_get_frag = ucs_max(
                mpriv->min_get_frag,
                ucp_proto_common_get_iface_attr(&params->super.super,
                                                lane)->cap.get.min_zcopy);

        if (v2_cap_flags & (UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY |
                            UCT_IFACE_FLAG_V2_GET_SGL_ZCOPY)) {
            rsc_index = ucp_proto_common_get_rsc_index(&params->super.super,
                                                       lane);
            attr_v2 = ucp_worker_iface_get_attr_v2(params->super.super.worker,
                                                   rsc_index);
            lpriv->max_sgl_zcopy_count =
                    sgl_is_put ? attr_v2->max_put_sgl_zcopy_count :
                                 attr_v2->max_get_sgl_zcopy_count;
        } else {
            lpriv->max_sgl_zcopy_count = 0;
        }
    }
    ucs_assert(mpriv->num_lanes == ucs_popcount(selection->lane_map));

    if (params->use_single_lane_min_length) {
        perf->min_length = mpriv->min_frag;
    }
    *reg_md_map_p    = reg_md_map;
    return UCS_OK;
}

/* Build the aggregate performance node and initialize the performance model. */
static ucs_status_t ucp_proto_multi_init_perf(
        const ucp_proto_multi_init_params_t *params, const char *perf_name,
        const ucp_proto_lane_selection_t *selection,
        const ucp_proto_common_tl_perf_t *lanes_perf,
        const ucp_proto_multi_priv_t *mpriv, ucp_md_map_t reg_md_map,
        ucp_proto_common_tl_perf_t *perf, ucp_proto_perf_t **perf_p)
{
    ucp_lane_index_t lane;
    ucs_status_t status;

    if (mpriv->num_lanes == 1) {
        perf->node = lanes_perf[ucs_ffs64(selection->lane_map)].node;
        ucp_proto_perf_node_ref(perf->node);
    } else {
        perf->node = ucp_proto_perf_node_new_data("multi", "%u lanes",
                                                  mpriv->num_lanes);
        ucs_for_each_bit(lane, selection->lane_map) {
            ucp_proto_perf_node_add_child(perf->node, lanes_perf[lane].node);
        }
    }

    status = ucp_proto_init_perf(&params->super, perf, reg_md_map, perf_name,
                                 perf_p);
    ucp_proto_perf_node_deref(&perf->node);
    return status;
}

/* Release all queried lane performance nodes. */
static void
ucp_proto_multi_cleanup_lanes(ucp_proto_common_tl_perf_t *lanes_perf,
                              ucp_lane_map_t queried_lane_map)
{
    ucp_lane_index_t lane;

    /* Deref unused nodes */
    ucs_for_each_bit(lane, queried_lane_map) {
        ucp_proto_perf_node_deref(&lanes_perf[lane].node);
    }
}

ucs_status_t ucp_proto_multi_init(const ucp_proto_multi_init_params_t *params,
                                  const char *perf_name,
                                  ucp_proto_perf_t **perf_p,
                                  ucp_proto_multi_priv_t *mpriv)
{
    const ucp_proto_init_params_t *init_params = &params->super.super;
    ucs_sys_device_t owner_sys_dev = ucp_proto_multi_get_owner_sys_dev(params);
    ucp_lane_map_t queried_lane_map = 0;
    ucp_proto_common_tl_perf_t lanes_perf[UCP_PROTO_MAX_LANES];
    ucp_proto_common_tl_perf_t perf;
    ucp_lane_index_t lanes[UCP_PROTO_MAX_LANES];
    ucp_proto_lane_selection_t selection;
    double max_bandwidth, max_frag_ratio, min_bandwidth;
    ucp_lane_index_t num_lanes, max_lanes;
    ucp_md_map_t reg_md_map;
    ucs_status_t status;
    int fixed_first_lane;
    unsigned owner_sys_dev_ord;

    status = ucp_proto_multi_check_params(params);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_proto_multi_find_lanes(params, lanes, &num_lanes);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_proto_multi_filter_gpu_nic_lanes(params, owner_sys_dev, lanes,
                                                  &num_lanes, &max_lanes);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_proto_multi_query_lanes(params, lanes, num_lanes, lanes_perf,
                                         &queried_lane_map, &max_bandwidth);
    if (status != UCS_OK) {
        goto out_cleanup_lanes;
    }

    fixed_first_lane = params->first.lane_type != params->middle.lane_type;
    num_lanes        = ucp_proto_multi_filter_slow_lanes(params, lanes_perf,
                                                         max_bandwidth,
                                                         fixed_first_lane, num_lanes,
                                                         lanes);

    /* The performance estimation of the peer protocols uses the lanes of this
     * endpoint, whose ends are swapped on the peer */
    if ((init_params->rkey_config_key == NULL) ||
        !(init_params->rkey_config_key->flags &
          UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION)) {
        num_lanes = ucp_proto_multi_filter_p2p_hairpin_lanes(params,
                                                             lanes_perf,
                                                             fixed_first_lane,
                                                             num_lanes, lanes);
    }

    /* Keep the device-ordinal tie-break with an active assignment too: with
     * flip or round_robin each GPU has exclusive NICs, so the tie-break is a
     * no-op, and with shared it spreads the GPUs over their shared NICs */
    owner_sys_dev_ord = ucs_topo_sys_device_get_bdf_class_ordinal(
            owner_sys_dev);

    ucs_trace("select bw lanes: proto %s owner_sys_dev=%d (%s) "
              "owner_sys_dev_ord=%u",
              ucp_proto_id_field(init_params->proto_id, name), owner_sys_dev,
              ucs_topo_sys_device_get_name(owner_sys_dev), owner_sys_dev_ord);

    if (init_params->worker->context->config.ext.proto_use_single_net_device) {
        /* ucp_init() rejects UCX_SINGLE_NET_DEVICE with an active gpu-nic assignment */
        ucs_assert(init_params->worker->context->gpu_nic_assignment == NULL);

        num_lanes = ucp_proto_multi_filter_single_net_device(
                num_lanes, init_params, lanes_perf, fixed_first_lane,
                owner_sys_dev_ord, lanes);
    }

    /* Select the lanes to use, and calculate their aggregate performance */
    ucp_proto_multi_select_lanes(params, lanes, num_lanes, max_lanes,
                                 lanes_perf, fixed_first_lane,
                                 owner_sys_dev_ord, &selection);
    ucp_proto_multi_aggregate_perf(params, &selection, lanes_perf, &perf,
                                   &max_frag_ratio, &min_bandwidth);

    status = ucp_proto_multi_init_priv(params, &selection, lanes_perf,
                                       max_frag_ratio, min_bandwidth, &perf,
                                       mpriv, &reg_md_map);
    if (status != UCS_OK) {
        goto out_cleanup_lanes;
    }

    status = ucp_proto_multi_init_perf(params, perf_name, &selection,
                                       lanes_perf, mpriv, reg_md_map, &perf,
                                       perf_p);
    if (status != UCS_OK) {
        goto out_cleanup_lanes;
    }

out_cleanup_lanes:
    ucp_proto_multi_cleanup_lanes(lanes_perf, queried_lane_map);
    return status;
}

size_t ucp_proto_multi_priv_size(const ucp_proto_multi_priv_t *mpriv)
{
    return ucs_offsetof(ucp_proto_multi_priv_t, lanes) +
           (mpriv->num_lanes *
            ucs_field_sizeof(ucp_proto_multi_priv_t, lanes[0]));
}

void ucp_proto_multi_probe(const ucp_proto_multi_init_params_t *params)
{
    const char *proto_name = ucp_proto_id_field(params->super.super.proto_id,
                                                name);
    ucp_proto_multi_priv_t mpriv;
    ucp_proto_perf_t *perf;
    ucs_status_t status;

    status = ucp_proto_multi_init(params, proto_name, &perf, &mpriv);
    if (status != UCS_OK) {
        return;
    }

    ucp_proto_select_add_proto(&params->super.super, params->super.cfg_thresh,
                               params->super.cfg_priority, perf, &mpriv,
                               ucp_proto_multi_priv_size(&mpriv));
}

static const ucp_ep_config_key_lane_t *
ucp_proto_multi_ep_lane_cfg(const ucp_proto_query_params_t *params,
                            ucp_lane_index_t lane_index)
{
    const ucp_proto_multi_priv_t *mpriv = params->priv;
    const ucp_proto_multi_lane_priv_t *lpriv;

    ucs_assertv(lane_index < mpriv->num_lanes, "proto=%s lane_index=%d",
                params->proto->name, lane_index);
    lpriv = &mpriv->lanes[lane_index];

    ucs_assertv(lpriv->super.lane < UCP_MAX_LANES, "proto=%s lane=%d",
                params->proto->name, lpriv->super.lane);
    return &params->ep_config_key->lanes[lpriv->super.lane];
}

void ucp_proto_multi_query_config(const ucp_proto_query_params_t *params,
                                  ucp_proto_query_attr_t *attr)
{
    UCS_STRING_BUFFER_FIXED(strb, attr->config, sizeof(attr->config));
    const ucp_proto_multi_priv_t *mpriv = params->priv;
    const ucp_ep_config_key_lane_t *cfg_lane, *cfg_lane0;
    const ucp_proto_multi_lane_priv_t *lpriv;
    size_t percent, remaining;
    int same_rsc, same_path;
    ucp_lane_index_t i;

    ucs_assert(mpriv->num_lanes <= UCP_MAX_LANES);
    ucs_assert(mpriv->num_lanes >= 1);

    same_rsc  = 1;
    same_path = 1;
    cfg_lane0 = ucp_proto_multi_ep_lane_cfg(params, 0);
    for (i = 1; i < mpriv->num_lanes; ++i) {
        cfg_lane  = ucp_proto_multi_ep_lane_cfg(params, i);
        same_rsc  = same_rsc && (cfg_lane->rsc_index == cfg_lane0->rsc_index);
        same_path = same_path &&
                    (cfg_lane->path_index == cfg_lane0->path_index);
    }

    if (same_rsc) {
        ucp_proto_common_lane_priv_str(params, &mpriv->lanes[0].super, 1,
                                       same_path, &strb);
        ucs_string_buffer_appendf(&strb, " ");
    }

    remaining = 100;
    for (i = 0; i < mpriv->num_lanes; ++i) {
        lpriv      = &mpriv->lanes[i];
        percent    = ucs_min(remaining,
                             ucp_proto_multi_scaled_length(lpriv->weight, 100));
        remaining -= percent;

        if (percent != 100) {
            ucs_string_buffer_appendf(&strb, "%zu%% on ", percent);
        }

        ucp_proto_common_lane_priv_str(params, &lpriv->super, !same_rsc,
                                       !(same_rsc && same_path), &strb);

        /* Print a string like "30% on A, 40% on B, and 30% on C" */
        if (i != (mpriv->num_lanes - 1)) {
            if (i == (mpriv->num_lanes - 2)) {
                ucs_string_buffer_appendf(&strb, " and ");
            } else {
                ucs_string_buffer_appendf(&strb, ", ");
            }
        }
    }

    ucs_string_buffer_rtrim(&strb, NULL);
    attr->lane_map = mpriv->lane_map;
}

void ucp_proto_multi_query(const ucp_proto_query_params_t *params,
                           ucp_proto_query_attr_t *attr)
{
    ucp_proto_default_query(params, attr);
    ucp_proto_multi_query_config(params, attr);
}
