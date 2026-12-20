/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "proto_rndv.inl"
#include "rndv_mtype.inl"

#include <ucp/proto/proto_debug.h>
#include <ucp/rma/rma_rndv.h>
#include <ucs/algorithm/qsort_r.h>
#include <ucs/sys/topo/base/topo.h>
#include <string.h>


#define UCP_PROTO_RNDV_GET_DESC "read from remote"

static int
ucp_proto_rndv_get_path_cmp(const void *a, const void *b, void *arg)
{
    const ucp_proto_init_params_t *params = arg;
    const ucp_lane_index_t lane1          = *(const ucp_lane_index_t*)a;
    const ucp_lane_index_t lane2          = *(const ucp_lane_index_t*)b;
    const uct_tl_resource_desc_t *rsc1    =
            ucp_proto_common_get_tl_rsc(params, lane1);
    const uct_tl_resource_desc_t *rsc2    =
            ucp_proto_common_get_tl_rsc(params, lane2);
    int cmp;

    if (rsc1->sys_device != rsc2->sys_device) {
        /* Place devices without PCI information after known devices. */
        if ((rsc1->sys_device == UCS_SYS_DEVICE_ID_UNKNOWN) ||
            (rsc2->sys_device == UCS_SYS_DEVICE_ID_UNKNOWN)) {
            return rsc1->sys_device - rsc2->sys_device;
        }

        return ucs_topo_sys_device_cmp(rsc1->sys_device, rsc2->sys_device);
    }

    cmp = strcmp(rsc1->dev_name, rsc2->dev_name);
    if (cmp != 0) {
        return cmp;
    }

    return params->ep_config_key->lanes[lane1].path_index -
           params->ep_config_key->lanes[lane2].path_index;
}

static void
ucp_proto_rndv_get_select_first_net_lane(const ucp_proto_init_params_t *params,
                                         ucp_proto_multi_priv_t *mpriv)
{
    const ucp_context_t *context       = params->worker->context;
    ucp_proto_multi_lane_priv_t *lanes = mpriv->lanes;
    ucp_lane_map_t net_slots           = 0;
    ucp_lane_index_t num_fast_lanes    = 0;
    float max_bandwidth                = 0;
    ucp_lane_index_t fast_lanes[UCP_MAX_LANES], i, first, selected;

    if (context->config.ext.proto_use_single_net_device ||
        (context->config.node_local_id >= UCS_ULUNITS_AUTO)) {
        return;
    }

    for (i = 0; i < mpriv->num_lanes; ++i) {
        if (ucp_proto_common_is_net_dev(params, lanes[i].super.lane)) {
            net_slots    |= UCS_BIT(i);
            max_bandwidth = ucs_max(max_bandwidth, lanes[i].bandwidth);
        }
    }

    if (ucs_popcount(net_slots) < 2) {
        return;
    }

    ucs_for_each_bit(i, net_slots) {
        if (ucs_fp_compare(lanes[i].bandwidth, max_bandwidth) == 0) {
            fast_lanes[num_fast_lanes++] = lanes[i].super.lane;
        }
    }

    ucs_assert(num_fast_lanes > 0);

    /* NUMA affinity can give ranks different lane orders for the same NICs. */
    ucs_qsort_r(fast_lanes, num_fast_lanes, sizeof(fast_lanes[0]),
                ucp_proto_rndv_get_path_cmp, (void*)params);

    /* The original protocol slots follow set bits in the lane map. */
    first    = ucs_ffs64(net_slots);
    i        = context->config.node_local_id % num_fast_lanes;
    selected = ucs_bitmap2idx(mpriv->lane_map, fast_lanes[i]);
    if (first == selected) {
        return;
    }

    /* Convert cumulative boundaries to per-lane contributions for the swap. */
    for (i = selected; i > 0; --i) {
        lanes[i].weight_sum      = lanes[i].weight;
        lanes[i].max_frag_sum    = lanes[i].max_frag;
        lanes[i].min_end_offset -= lanes[i - 1].min_end_offset;
    }
    ucs_swap(&lanes[first], &lanes[selected]);

    /* Fragment offsets after the selected slot already have the correct sum. */
    for (i = 1; i <= selected; ++i) {
        lanes[i].weight_sum     += lanes[i - 1].weight_sum;
        lanes[i].max_frag_sum   += lanes[i - 1].max_frag_sum;
        lanes[i].min_end_offset += lanes[i - 1].min_end_offset;
    }
}

static void
ucp_proto_rndv_get_common_probe(const ucp_proto_init_params_t *init_params,
                                uint64_t rndv_modes, size_t max_length,
                                uct_ep_operation_t memtype_op, unsigned flags,
                                ucp_md_map_t initial_reg_md_map,
                                int support_ppln,
                                const ucp_memory_info_t *reg_mem_info)
{
    ucp_context_t *context               = init_params->worker->context;
    ucp_proto_multi_init_params_t params = {
        .super.super         = *init_params,
        .super.cfg_thresh    = ucp_proto_rndv_cfg_thresh(init_params,
                                                        rndv_modes),
        .super.cfg_priority  = 80,
        .super.overhead      = 0,
        .super.latency       = 0,
        .super.min_length    = 0,
        .super.max_length    = max_length,
        .super.min_iov       = 1,
        .super.min_frag_offs = ucs_offsetof(uct_iface_attr_t,
                                            cap.get.min_zcopy),
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t,
                                            cap.get.max_zcopy),
        .super.max_iov_offs  = ucs_offsetof(uct_iface_attr_t, cap.get.max_iov),
        .super.hdr_size      = 0,
        .super.send_op       = UCT_EP_OP_GET_ZCOPY,
        .super.memtype_op    = memtype_op,
        .super.flags         = flags | UCP_PROTO_COMMON_INIT_FLAG_RECV_ZCOPY |
                               UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS |
                               UCP_PROTO_COMMON_INIT_FLAG_MIN_FRAG,
        .super.exclude_map   = 0,
        .super.reg_mem_info  = *reg_mem_info,
        .max_rails           = context->config.ext.max_rndv_rails,
        .min_chunk           = context->config.ext.min_rndv_chunk_size,
        .initial_reg_md_map  = initial_reg_md_map,
        .first.tl_cap_flags  = UCT_IFACE_FLAG_GET_ZCOPY,
        .first.lane_type     = UCP_LANE_TYPE_RMA_BW,
        .middle.lane_type    = UCP_LANE_TYPE_RMA_BW,
        .middle.tl_cap_flags = UCT_IFACE_FLAG_GET_ZCOPY,
        .opt_align_offs      = ucs_offsetof(uct_iface_attr_t,
                                            cap.get.opt_zcopy_align),
    };
    ucp_proto_rndv_bulk_priv_t rpriv;
    ucp_proto_perf_t *perf;
    ucs_status_t status;

    if (!ucp_proto_rndv_op_check(init_params, UCP_OP_ID_RNDV_RECV,
                                 support_ppln)) {
        return;
    }

    status = ucp_proto_rndv_bulk_init(&params, UCP_PROTO_RNDV_GET_DESC,
                                      UCP_PROTO_RNDV_ATS_NAME, &perf, &rpriv);
    if (status != UCS_OK) {
        return;
    }

    ucp_proto_rndv_get_select_first_net_lane(init_params, &rpriv.mpriv);
    ucp_proto_select_add_proto(&params.super.super, params.super.cfg_thresh,
                               params.super.cfg_priority, perf, &rpriv,
                               UCP_PROTO_MULTI_EXTENDED_PRIV_SIZE(&rpriv,
                                                                  mpriv));
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rndv_get_common_request_init(ucp_request_t *req)
{
    /* coverity[tainted_data_downcast] */
    return ucp_proto_rndv_bulk_request_init(req, req->send.proto_config->priv);
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_proto_rndv_get_common_send(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        const uct_iov_t *iov, size_t offset, uct_completion_t *comp)
{
    ucp_ep_h ep              = req->send.ep;
    uct_ep_h uct_ep          = ucp_ep_get_lane(ep, lpriv->super.lane);
    uct_rkey_t tl_rkey       = ucp_rkey_get_tl_rkey(req->send.rndv.rkey,
                                                    lpriv->super.rkey_index);
    uint64_t remote_address  = req->send.rndv.remote_address + offset;
    ucp_request_t *recv_req;
    ucs_status_t status;

    recv_req = ucp_rma_rndv_flush_open(req);
    status   = uct_ep_get_zcopy(uct_ep, iov, 1, remote_address, tl_rkey,
                                comp);
    ucp_rma_rndv_flush_close(recv_req, ep, status);

    return status;
}

static void
ucp_proto_rndv_get_zcopy_fetch_completion(uct_completion_t *uct_comp)
{
    ucp_request_t *req = ucs_container_of(uct_comp, ucp_request_t,
                                          send.state.uct_comp);

    ucp_datatype_iter_mem_dereg(&req->send.state.dt_iter,
                                UCS_BIT(UCP_DATATYPE_CONTIG));
    if (ucs_unlikely(uct_comp->status != UCS_OK)) {
        ucp_proto_rndv_rkey_destroy(req);
        ucp_proto_rndv_recv_complete_status(req, uct_comp->status);
        return;
    }

    UCP_WORKER_STAT_RNDV(req->send.ep->worker, GET_ZCOPY, +1);
    ucp_proto_rndv_recv_complete_with_ats(req, UCP_PROTO_RNDV_GET_STAGE_ATS);
}

static void
ucp_proto_rndv_get_zcopy_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_memory_info_t reg_mem_info = {
        .type    = init_params->select_param->mem_type,
        .sys_dev = init_params->select_param->sys_dev,
        .flags   = init_params->select_param->op.mem_flags
    };

    ucp_proto_rndv_get_common_probe(
            init_params, UCS_BIT(UCP_RNDV_MODE_GET_ZCOPY), SIZE_MAX,
            UCT_EP_OP_LAST,
            UCP_PROTO_COMMON_INIT_FLAG_SEND_ZCOPY |
            UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING,
            0, 0, &reg_mem_info);
}

static void
ucp_proto_rndv_get_zcopy_query(const ucp_proto_query_params_t *params,
                               ucp_proto_query_attr_t *attr)
{
    ucp_proto_default_query(params, attr);
    ucp_proto_rndv_bulk_query(params, attr);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rndv_get_zcopy_send_func(ucp_request_t *req,
                                   const ucp_proto_multi_lane_priv_t *lpriv,
                                   ucp_datatype_iter_t *next_iter,
                                   ucp_lane_index_t *lane_shift)
{
    /* coverity[tainted_data_downcast] */
    const ucp_proto_rndv_bulk_priv_t *rpriv = req->send.proto_config->priv;
    size_t offset                           = req->send.state.dt_iter.offset;
    size_t max_payload;
    uct_iov_t iov;

    max_payload = ucp_proto_rndv_bulk_max_payload_align(req, rpriv, lpriv,
                                                        lane_shift);
    ucp_datatype_iter_next_iov(&req->send.state.dt_iter, max_payload,
                               lpriv->super.md_index,
                               UCS_BIT(UCP_DATATYPE_CONTIG), next_iter, &iov,
                               1);

    ucs_assert(iov.count == 1);
    ucp_proto_common_zcopy_adjust_min_frag(req, rpriv->mpriv.min_frag,
                                           iov.length, &iov, 1, &offset);
    return ucp_proto_rndv_get_common_send(req, lpriv, &iov, offset,
                                          &req->send.state.uct_comp);
}

static ucs_status_t
ucp_proto_rndv_get_zcopy_fetch_progress(uct_pending_req_t *uct_req)
{
    ucp_request_t *req                      = ucs_container_of(uct_req,
                                                               ucp_request_t,
                                                               send.uct);
    /* coverity[tainted_data_downcast] */
    const ucp_proto_rndv_bulk_priv_t *rpriv = req->send.proto_config->priv;

    return ucp_proto_multi_zcopy_progress(
            req, &rpriv->mpriv, ucp_proto_rndv_get_common_request_init,
            UCT_MD_MEM_ACCESS_LOCAL_WRITE, UCS_BIT(UCP_DATATYPE_CONTIG),
            ucp_proto_rndv_get_zcopy_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_rndv_get_zcopy_fetch_completion);
}

static void ucp_rndv_get_zcopy_proto_abort(ucp_request_t *request,
                                           ucs_status_t status)
{
    switch (request->send.proto_stage) {
    case UCP_PROTO_RNDV_GET_STAGE_FETCH:
        ucp_proto_request_zcopy_abort(request, status);
        break;
    case UCP_PROTO_RNDV_GET_STAGE_ATS:
        /* The data was received locally and not invalidated, so we can complete
         * with UCS_OK
         */
        ucp_proto_rndv_recv_complete(request);
        break;
    default:
        ucs_fatal("req %p: %s has invalid stage %d", request,
                  request->send.proto_config->proto->name,
                  request->send.proto_stage);
    }
}

static ucs_status_t ucp_rndv_get_zcopy_proto_reset(ucp_request_t *req)
{
    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        return UCS_OK;
    }

    req->flags &= ~UCP_REQUEST_FLAG_PROTO_INITIALIZED;

    switch (req->send.proto_stage) {
    case UCP_PROTO_RNDV_GET_STAGE_FETCH:
        ucp_datatype_iter_mem_dereg(&req->send.state.dt_iter, UCP_DT_MASK_ALL);
        /* Fall through */
    case UCP_PROTO_RNDV_GET_STAGE_ATS:
        break;
    default:
        ucp_proto_fatal_invalid_stage(req, "reset");
    }

    return UCS_OK;
}

ucp_proto_t ucp_rndv_get_zcopy_proto = {
    .name     = "rndv/get/zcopy",
    .desc     = UCP_PROTO_ZCOPY_DESC " " UCP_PROTO_RNDV_GET_DESC,
    .flags    = 0,
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_rndv_get_zcopy_probe,
    .query    = ucp_proto_rndv_get_zcopy_query,
    .progress = {
         [UCP_PROTO_RNDV_GET_STAGE_FETCH] = ucp_proto_rndv_get_zcopy_fetch_progress,
         [UCP_PROTO_RNDV_GET_STAGE_ATS]   = ucp_proto_rndv_ats_progress
    },
    .abort    = ucp_rndv_get_zcopy_proto_abort,
    .reset    = ucp_rndv_get_zcopy_proto_reset
};

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_proto_rndv_get_mtype_send_func(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        ucp_datatype_iter_t *next_iter, ucp_lane_index_t *lane_shift)
{
    /* coverity[tainted_data_downcast] */
    const ucp_proto_rndv_bulk_priv_t *rpriv = req->send.proto_config->priv;
    size_t offset                           = req->send.state.dt_iter.offset;
    uct_iov_t iov;

    ucp_proto_rndv_mtype_next_iov(req, rpriv, lpriv, next_iter, &iov);

    ucs_assert(iov.count == 1);
    ucp_proto_common_zcopy_adjust_min_frag(req, rpriv->mpriv.min_frag,
                                           iov.length, &iov, 1, &offset);
    return ucp_proto_rndv_get_common_send(req, lpriv, &iov, offset,
                                          &req->send.state.uct_comp);
}

static void
ucp_proto_rndv_get_mtype_unpack_completion(uct_completion_t *uct_comp)
{
    ucp_request_t *req = ucs_container_of(uct_comp, ucp_request_t,
                                          send.state.uct_comp);

    ucp_proto_rndv_mtype_mdesc_release(req);

    if (ucp_proto_rndv_request_is_ppln_frag(req)) {
        ucp_proto_rndv_ppln_recv_frag_complete(req, 1, 0);
    } else {
        ucp_proto_rndv_recv_complete_with_ats(req,
                                              UCP_PROTO_RNDV_GET_STAGE_ATS);
    }
}

static void
ucp_proto_rndv_get_mtype_fetch_completion(uct_completion_t *uct_comp)
{
    ucp_request_t *req = ucs_container_of(uct_comp, ucp_request_t,
                                          send.state.uct_comp);

    ucp_proto_rndv_mdesc_mtype_copy(req, uct_ep_put_zcopy,
                                    ucp_proto_rndv_get_mtype_unpack_completion,
                                    "out to");
}

static ucs_status_t
ucp_proto_rndv_get_mtype_fetch_progress(uct_pending_req_t *uct_req)
{
    ucp_request_t *req = ucs_container_of(uct_req, ucp_request_t, send.uct);
    const ucp_proto_rndv_bulk_priv_t *rpriv;
    ucs_status_t status;

    /* coverity[tainted_data_downcast] */
    rpriv = req->send.proto_config->priv;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        /* Try to allocate a staging buffer. If the mpool quota is exhausted
         * the request is queued and will be rescheduled later. */
        status = ucp_proto_rndv_mtype_request_init(req, rpriv->frag_mem_type,
                                                   rpriv->frag_sys_dev,
                                                   UCP_WORKER_RNDV_FC_OP_GET);
        if (status == UCS_ERR_NO_RESOURCE) {
            return UCS_OK;
        }

        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        ucp_proto_rndv_get_common_request_init(req);
        ucp_proto_completion_init(&req->send.state.uct_comp,
                                  ucp_proto_rndv_get_mtype_fetch_completion);
        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    return ucp_proto_multi_progress(req, &rpriv->mpriv,
                                    ucp_proto_rndv_get_mtype_send_func,
                                    ucp_request_invoke_uct_completion_success,
                                    UCS_BIT(UCP_DATATYPE_CONTIG));
}

static void
ucp_proto_rndv_get_mtype_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_context_t *context = init_params->worker->context;
    ucs_memory_type_t frag_mem_type;
    ucp_md_map_t mdesc_md_map;
    ucs_status_t status;
    size_t frag_size;
    ucp_md_index_t UCS_V_UNUSED dummy_md_id;
    ucp_memory_info_t frag_mem_info;

    ucs_for_each_bit(frag_mem_type, context->config.ext.rndv_frag_mem_types) {
        status = ucp_proto_rndv_mtype_init(init_params, frag_mem_type,
                                           &mdesc_md_map, &frag_size);
        if (status != UCS_OK) {
            continue;
        }

        status = ucp_mm_get_alloc_md_index(context, frag_mem_type,
                                           init_params->select_param->sys_dev,
                                           &dummy_md_id, &frag_mem_info);
        if (status != UCS_OK) {
            continue;
        }

        ucp_proto_rndv_get_common_probe(init_params,
                                        UCS_BIT(UCP_RNDV_MODE_GET_PIPELINE),
                                        frag_size, UCT_EP_OP_PUT_ZCOPY, 0,
                                        mdesc_md_map, 1, &frag_mem_info);
    }
}

static void
ucp_proto_rndv_get_mtype_query(const ucp_proto_query_params_t *params,
                               ucp_proto_query_attr_t *attr)
{
    const ucp_proto_rndv_bulk_priv_t *rpriv = params->priv;

    ucp_proto_rndv_bulk_query(params, attr);
    ucp_proto_rndv_mtype_query_desc(params, rpriv->frag_mem_type, attr,
                                    UCP_PROTO_RNDV_GET_DESC);
}

static ucs_status_t ucp_proto_rndv_get_mtype_reset(ucp_request_t *req)
{
    ucp_proto_rndv_mtype_fc_cancel(req, UCP_WORKER_RNDV_FC_OP_GET);

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        return UCS_OK;
    }

    ucp_proto_rndv_mtype_mdesc_release(req);
    req->flags &= ~UCP_REQUEST_FLAG_PROTO_INITIALIZED;

    if ((req->send.proto_stage != UCP_PROTO_RNDV_GET_STAGE_FETCH) &&
        (req->send.proto_stage != UCP_PROTO_RNDV_GET_STAGE_ATS)) {
        ucp_proto_fatal_invalid_stage(req, "reset");
    }

    return UCS_OK;
}

static void
ucp_proto_rndv_get_mtype_abort(ucp_request_t *req, ucs_status_t status)
{
    ucp_request_t *super_req;

    if (req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED) {
        ucp_proto_abort_fatal_not_implemented(req, status);
        return;
    }

    ucp_proto_rndv_mtype_fc_cancel(req, UCP_WORKER_RNDV_FC_OP_GET);
    if (ucp_proto_rndv_request_is_ppln_frag(req)) {
        super_req         = ucp_request_get_super(req);
        super_req->status = status;

        /* The pipeline has a top-level receive request that also needs to be
         * completed with the error. */
        ucp_request_get_super(super_req)->status = status;
        ucp_proto_rndv_ppln_recv_frag_complete(req, 0, 1);
    } else {
        if (req->send.rndv.rkey != NULL) {
            ucp_proto_rndv_rkey_destroy(req);
        }

        ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 1,
                                  UCP_DT_MASK_ALL);
        ucp_proto_rndv_recv_complete_status(req, status);
    }
}

ucp_proto_t ucp_rndv_get_mtype_proto = {
    .name     = "rndv/get/mtype",
    .desc     = NULL,
    .flags    = 0,
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_rndv_get_mtype_probe,
    .query    = ucp_proto_rndv_get_mtype_query,
    .progress = {
        [UCP_PROTO_RNDV_GET_STAGE_FETCH] = ucp_proto_rndv_get_mtype_fetch_progress,
        [UCP_PROTO_RNDV_GET_STAGE_ATS]   = ucp_proto_rndv_ats_progress
    },
    .abort    = ucp_proto_rndv_get_mtype_abort,
    .reset    = ucp_proto_rndv_get_mtype_reset
};
