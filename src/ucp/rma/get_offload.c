/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2024. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "rma.h"
#include "rma.inl"

#include <ucp/core/ucp_request.inl>
#include <ucp/dt/datatype_iter.inl>
#include <ucp/proto/proto_init.h>
#include <ucp/proto/proto_multi.inl>
#include <ucp/proto/proto_single.inl>


static void ucp_proto_get_offload_bcopy_unpack(void *arg, const void *data,
                                               size_t length)
{
    void *dest = arg;
    ucs_memcpy_relaxed(dest, data, length, UCS_ARCH_MEMCPY_NT_SOURCE, length);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_get_offload_bcopy_send_func(ucp_request_t *req,
                                      const ucp_proto_multi_lane_priv_t *lpriv,
                                      ucp_datatype_iter_t *next_iter,
                                      ucp_lane_index_t *lane_shift)
{
    uct_rkey_t tl_rkey = ucp_rkey_get_tl_rkey(req->send.rma.rkey,
                                              lpriv->super.rkey_index);
    size_t max_length, length;
    void *dest;

    max_length = ucp_proto_multi_max_payload(req, lpriv, 0);
    length     = ucp_datatype_iter_next_ptr(&req->send.state.dt_iter,
                                            max_length, next_iter, &dest);
    return uct_ep_get_bcopy(ucp_ep_get_lane(req->send.ep, lpriv->super.lane),
                            ucp_proto_get_offload_bcopy_unpack, dest, length,
                            req->send.rma.remote_addr +
                                    req->send.state.dt_iter.offset,
                            tl_rkey, &req->send.state.uct_comp);
}

static void ucp_proto_get_offload_bcopy_completion(uct_completion_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t,
                                          send.state.uct_comp);
    ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 0,
                              UCS_BIT(UCP_DATATYPE_CONTIG));
    ucp_proto_request_restart_or_complete(req, req->send.state.uct_comp.status,
                                          NULL);
}

static ucs_status_t ucp_proto_get_offload_bcopy_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);
    ucs_status_t status;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        ucp_proto_multi_request_init(req);

        status = ucp_proto_multi_rma_init_func(req);
        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        ucp_proto_completion_init(&req->send.state.uct_comp,
                                  ucp_proto_get_offload_bcopy_completion);
        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_progress(req, req->send.proto_config->priv,
                                    ucp_proto_get_offload_bcopy_send_func,
                                    ucp_request_invoke_uct_completion_success,
                                    UCS_BIT(UCP_DATATYPE_CONTIG));
}

static void
ucp_proto_get_offload_bcopy_mtype_unpack(void *arg, const void *data,
                                         size_t length)
{
    ucp_request_t *req           = arg;
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;

    ucs_assertv(length == dt_iter->length, "length=%zu expected=%zu", length,
                dt_iter->length);
    ucp_mem_type_unpack(req->send.ep->worker, dt_iter->type.contig.buffer,
                        data, length, dt_iter->mem_info.type,
                        &dt_iter->mem_info);
}

static ucs_status_t
ucp_proto_get_offload_bcopy_mtype_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);
    const ucp_proto_multi_priv_t *mpriv      = req->send.proto_config->priv;
    const ucp_proto_multi_lane_priv_t *lpriv = &mpriv->lanes[0];
    ucp_datatype_iter_t *dt_iter             = &req->send.state.dt_iter;
    uct_rkey_t tl_rkey;
    ucs_status_t status;

    /* The unpack callback uses the start of the destination buffer. */
    ucs_assertv(mpriv->num_lanes == 1, "num_lanes=%u", mpriv->num_lanes);
    ucs_assertv(dt_iter->offset == 0, "offset=%zu", dt_iter->offset);
    ucs_assertv(dt_iter->length <= lpriv->max_frag,
                "length=%zu max_frag=%zu", dt_iter->length, lpriv->max_frag);

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        ucp_proto_completion_init(&req->send.state.uct_comp,
                                  ucp_proto_get_offload_bcopy_completion);
        status = ucp_proto_multi_rma_init_func(req);
        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    tl_rkey = ucp_rkey_get_tl_rkey(req->send.rma.rkey, lpriv->super.rkey_index);
    status  = uct_ep_get_bcopy(ucp_ep_get_lane(req->send.ep, lpriv->super.lane),
                               ucp_proto_get_offload_bcopy_mtype_unpack, req,
                               dt_iter->length, req->send.rma.remote_addr,
                               tl_rkey, &req->send.state.uct_comp);
    /* Like zcopy, a buffered GET can complete asynchronously. */
    return ucp_proto_single_status_handle(
            req, 1, ucp_request_invoke_uct_completion_success,
            lpriv->super.lane, status);
}

static void ucp_proto_get_offload_bcopy_probe_common(
        const ucp_proto_init_params_t *init_params, int is_mtype)
{
    ucp_context_t *context               = init_params->worker->context;
    ucp_proto_multi_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.overhead      = 0,
        .super.cfg_thresh    = context->config.ext.bcopy_thresh,
        .super.cfg_priority  = 20,
        .super.min_length    = 0,
        .super.max_length    = SIZE_MAX,
        .super.min_iov       = 0,
        .super.min_frag_offs = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t,
                                            cap.get.max_bcopy),
        .super.max_iov_offs  = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.hdr_size      = 0,
        .super.send_op       = UCT_EP_OP_GET_BCOPY,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_RECV_ZCOPY |
                               UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS |
                               UCP_PROTO_COMMON_INIT_FLAG_RESPONSE |
                               UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING |
                               UCP_PROTO_COMMON_INIT_FLAG_FAILOVER,
        .super.exclude_map   = 0,
        .super.reg_mem_info  = ucp_mem_info_unknown,
        .max_rails           = ucp_max_rails_make(
                                       UCP_PROTO_RMA_MAX_BCOPY_LANES),
        .min_chunk           = context->config.ext.min_rma_chunk_size,
        .initial_reg_md_map  = 0,
        .first.tl_cap_flags  = UCT_IFACE_FLAG_GET_BCOPY,
        .first.lane_type     = UCP_LANE_TYPE_RMA_BW,
        .middle.tl_cap_flags = UCT_IFACE_FLAG_GET_BCOPY,
        .middle.lane_type    = UCP_LANE_TYPE_RMA_BW,
        .opt_align_offs      = UCP_PROTO_COMMON_OFFSET_INVALID
    };

    if (!ucp_proto_init_check_op(init_params, UCS_BIT(UCP_OP_ID_GET))) {
        return;
    }

    if (is_mtype) {
        /* Use one buffered reply for device reads below min_zcopy. */
        params.max_rails         = ucp_max_rails_make(1);
        params.super.memtype_op  = UCT_EP_OP_PUT_SHORT;
        params.super.flags      |= UCP_PROTO_COMMON_INIT_FLAG_SINGLE_FRAG;
        params.super.cfg_thresh  = UCS_MEMUNITS_INF;
    }

    ucp_proto_multi_probe(&params);
}

static void
ucp_proto_get_offload_bcopy_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_get_offload_bcopy_probe_common(init_params, 0);
}

static void ucp_proto_get_offload_bcopy_mtype_probe(
        const ucp_proto_init_params_t *init_params)
{
    ucs_memory_type_t mem_type = init_params->select_param->mem_type;

    if ((init_params->ep_config_key->err_mode ==
         UCP_ERR_HANDLING_MODE_FAILOVER) &&
        !UCP_MEM_IS_ACCESSIBLE_FROM_CPU(mem_type) &&
        (init_params->worker->mem_type_ep[mem_type] != NULL)) {
        ucp_proto_get_offload_bcopy_probe_common(init_params, 1);
    }
}

static void ucp_proto_get_offload_reset(ucp_request_t *req)
{
    /* get_am protocol will use this field after reset, so it must be
     * initialized */
    req->send.state.completed_size = 0;
}

static ucs_status_t ucp_proto_get_offload_bcopy_reset(ucp_request_t *req)
{
    ucp_proto_get_offload_reset(req);
    /* GET is idempotent, so a restarted request replays from the beginning
     * instead of resuming from an offset which counts posted rather than
     * completed fragments */
    ucp_datatype_iter_rewind(&req->send.state.dt_iter, UCP_DT_MASK_ALL);
    return ucp_proto_request_bcopy_reset(req);
}

ucp_proto_t ucp_get_offload_bcopy_proto = {
    .name     = "get/bcopy",
    .desc     = UCP_PROTO_COPY_OUT_DESC,
    .flags    = 0,
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_get_offload_bcopy_probe,
    .query    = ucp_proto_multi_query,
    .progress = {ucp_proto_get_offload_bcopy_progress},
    .abort    = ucp_proto_request_bcopy_abort,
    .reset    = ucp_proto_get_offload_bcopy_reset
};

ucp_proto_t ucp_get_offload_bcopy_mtype_proto = {
    .name     = "get/bcopy/mtype",
    .desc     = UCP_PROTO_COPY_OUT_DESC,
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_get_offload_bcopy_mtype_probe,
    .query    = ucp_proto_multi_query,
    .progress = {ucp_proto_get_offload_bcopy_mtype_progress},
    .abort    = ucp_proto_request_zcopy_abort,
    .reset    = ucp_proto_get_offload_bcopy_reset
};

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_get_offload_zcopy_send_func(ucp_request_t *req,
                                      const ucp_proto_multi_lane_priv_t *lpriv,
                                      ucp_datatype_iter_t *next_iter,
                                      ucp_lane_index_t *lane_shift)
{
    uct_rkey_t tl_rkey = ucp_rkey_get_tl_rkey(req->send.rma.rkey,
                                              lpriv->super.rkey_index);
    size_t offset      = req->send.state.dt_iter.offset;
    const ucp_proto_multi_priv_t *mpriv;
    ucp_proto_multi_lane_priv_t adjusted;
    uct_iov_t iov;

    mpriv = req->send.proto_config->priv;
    lpriv = ucp_proto_rma_lane_priv(req, mpriv, lpriv, UCP_EP_PATH_BW_OP_GET,
                                    &adjusted);
    if (ucs_unlikely(lpriv == NULL)) {
        return ucp_proto_rma_skip_lane(req, next_iter);
    }

    ucp_datatype_iter_next_iov(&req->send.state.dt_iter,
                               ucp_proto_multi_max_payload(req, lpriv, 0),
                               lpriv->super.md_index, UCP_DT_MASK_CONTIG_IOV,
                               next_iter, &iov, 1);

    ucp_proto_common_zcopy_adjust_min_frag(req, mpriv->min_frag, iov.length,
                                           &iov, 1, &offset);
    return uct_ep_get_zcopy(ucp_ep_get_lane(req->send.ep, lpriv->super.lane),
                            &iov, 1, req->send.rma.remote_addr + offset,
                            tl_rkey, &req->send.state.uct_comp);
}

static ucs_status_t ucp_proto_get_offload_zcopy_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_zcopy_progress(
            req, req->send.proto_config->priv, ucp_proto_multi_rma_init_func,
            UCT_MD_MEM_ACCESS_LOCAL_WRITE, UCP_DT_MASK_CONTIG_IOV,
            ucp_proto_get_offload_zcopy_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_request_zcopy_completion);
}

static void
ucp_proto_get_offload_zcopy_probe_param(
        const ucp_proto_init_params_t *init_params, unsigned cfg_priority,
        uint64_t extra_flags, uint64_t tl_v2_cap_flags)
{
    ucp_context_t *context               = init_params->worker->context;
    ptrdiff_t min_frag_offs              =
            (extra_flags & UCP_PROTO_COMMON_INIT_FLAG_MIN_FRAG) ?
            ucs_offsetof(uct_iface_attr_t, cap.get.min_zcopy) :
            UCP_PROTO_COMMON_OFFSET_INVALID;
    ucp_proto_multi_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.overhead      = 0,
        .super.cfg_thresh    = context->config.ext.zcopy_thresh,
        .super.cfg_priority  = cfg_priority,
        .super.min_length    = 0,
        .super.max_length    = SIZE_MAX,
        .super.min_iov       = 1,
        .super.min_frag_offs = min_frag_offs,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t,
                                            cap.get.max_zcopy),
        .super.max_iov_offs  = ucs_offsetof(uct_iface_attr_t, cap.get.max_iov),
        .super.hdr_size      = 0,
        .super.send_op       = UCT_EP_OP_GET_ZCOPY,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_SEND_ZCOPY |
                               UCP_PROTO_COMMON_INIT_FLAG_RECV_ZCOPY |
                               UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS |
                               UCP_PROTO_COMMON_INIT_FLAG_RESPONSE |
                               UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING |
                               extra_flags,
        .super.exclude_map   = 0,
        .super.reg_mem_info  = ucp_proto_common_select_param_mem_info(
                                                     init_params->select_param),
        .max_rails                  = context->config.ext.max_rma_rails,
        .min_chunk                  = context->config.ext.min_rma_chunk_size,
        .use_single_lane_min_length = 1,
        .initial_reg_md_map         = 0,
        .first.tl_cap_flags         = UCT_IFACE_FLAG_GET_ZCOPY,
        .first.tl_v2_cap_flags      = tl_v2_cap_flags,
        .first.lane_type            = UCP_LANE_TYPE_RMA_BW,
        .middle.tl_cap_flags        = UCT_IFACE_FLAG_GET_ZCOPY,
        .middle.tl_v2_cap_flags     = tl_v2_cap_flags,
        .middle.lane_type           = UCP_LANE_TYPE_RMA_BW,
        .opt_align_offs             = UCP_PROTO_COMMON_OFFSET_INVALID
    };

    if (!ucp_proto_init_check_op(init_params, UCS_BIT(UCP_OP_ID_GET))) {
        return;
    }

    ucp_proto_multi_probe(&params);
}

static void
ucp_proto_get_offload_zcopy_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_get_offload_zcopy_probe_param(
            init_params, 30,
            UCP_PROTO_COMMON_INIT_FLAG_MIN_FRAG |
                    UCP_PROTO_COMMON_INIT_FLAG_FAILOVER,
            0);
}

static ucs_status_t ucp_proto_get_offload_zcopy_reset(ucp_request_t *req)
{
    ucp_proto_get_offload_reset(req);
    return ucp_proto_offload_zcopy_reset(req);
}

ucp_proto_t ucp_get_offload_zcopy_proto = {
    .name           = "get/zcopy",
    .desc           = UCP_PROTO_ZCOPY_DESC,
    .flags          = 0,
    .fallback_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask        = UCP_DT_MASK_CONTIG_IOV,
    .probe          = ucp_proto_get_offload_zcopy_probe,
    .query          = ucp_proto_multi_query,
    .progress       = {ucp_proto_get_offload_zcopy_progress},
    .abort          = ucp_proto_request_zcopy_abort,
    .reset          = ucp_proto_get_offload_zcopy_reset
};

static void
ucp_proto_get_sgl_offload_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_get_offload_zcopy_probe_param(init_params, 30, 0,
                                            UCT_IFACE_FLAG_V2_GET_SGL_ZCOPY);
}

/* On the first progress call, check whether an element is too short to be read
 * by a lane of the protocol. If so, return the minimal element length which can
 * be read by all lanes, otherwise 0. */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_get_sgl_split_min_length(const ucp_request_t *req)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;

    if ((req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED) ||
        (req->send.rma.sgl.min_elem_length == 0) ||
        (req->send.rma.sgl.min_elem_length >= mpriv->min_get_frag)) {
        return 0;
    }

    return mpriv->min_get_frag;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_get_sgl_offload_post(ucp_request_t *req,
                               const ucp_proto_multi_lane_priv_t *lpriv,
                               void *const *buffers, const size_t *lengths,
                               uct_mem_h const *memhs,
                               const uint64_t *remote_addrs,
                               uct_rkey_t const *rkeys, size_t count)
{
    uct_ep_h uct_ep = ucp_ep_get_lane(req->send.ep, lpriv->super.lane);

    return uct_ep_get_sgl_zcopy(uct_ep, buffers, lengths, memhs, remote_addrs,
                                rkeys, NULL, NULL, count,
                                &req->send.state.uct_comp);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_get_sgl_offload_send_func(ucp_request_t *req,
                                    const ucp_proto_multi_lane_priv_t *lpriv,
                                    ucp_datatype_iter_t *next_iter,
                                    ucp_lane_index_t *lane_shift)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;
    ucp_proto_multi_lane_priv_t adjusted;

    lpriv = ucp_proto_rma_lane_priv(req, mpriv, lpriv, UCP_EP_PATH_BW_OP_GET,
                                    &adjusted);
    if (ucs_unlikely(lpriv == NULL)) {
        return ucp_proto_rma_skip_lane(req, next_iter);
    }

    return ucp_proto_rma_sgl_offload_send_func(req, lpriv, mpriv->min_get_frag,
                                               next_iter,
                                               ucp_proto_get_sgl_offload_post);
}

static ucs_status_t
ucp_proto_get_sgl_offload_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);
    size_t min_length  = ucp_proto_get_sgl_split_min_length(req);

    if (min_length != 0) {
        return ucp_proto_rma_sgl_split_progress(req, min_length);
    }

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_zcopy_progress(
            req, req->send.proto_config->priv, ucp_proto_multi_rma_init_func,
            UCT_MD_MEM_ACCESS_LOCAL_WRITE, UCS_BIT(UCP_DATATYPE_SGL),
            ucp_proto_get_sgl_offload_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_request_zcopy_completion);
}

ucp_proto_t ucp_get_sgl_offload_proto = {
    .name           = "get/sgl/offload",
    .desc           = "sgl",
    .flags          = 0,
    .fallback_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask        = UCS_BIT(UCP_DATATYPE_SGL),
    .probe          = ucp_proto_get_sgl_offload_probe,
    .query          = ucp_proto_multi_query,
    .progress       = {ucp_proto_get_sgl_offload_progress},
    .abort          = ucp_proto_request_zcopy_abort,
    .reset          = ucp_proto_get_offload_zcopy_reset
};

static void
ucp_proto_get_sgl_offload_sw_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_get_offload_zcopy_probe_param(init_params, 20, 0, 0);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_get_sgl_offload_sw_post(ucp_request_t *req,
                                  const ucp_proto_multi_lane_priv_t *lpriv,
                                  void *const *buffers, const size_t *lengths,
                                  uct_mem_h const *memhs,
                                  const uint64_t *remote_addrs,
                                  uct_rkey_t const *rkeys, size_t count)
{
    uct_iov_t iov = {
        .buffer = buffers[0],
        .length = lengths[0],
        .memh   = memhs[0],
        .stride = 0,
        .count  = 1
    };

    ucs_assertv(count == 1, "count=%zu", count);

    return uct_ep_get_zcopy(ucp_ep_get_lane(req->send.ep, lpriv->super.lane),
                            &iov, 1, remote_addrs[0], rkeys[0],
                            &req->send.state.uct_comp);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_get_sgl_offload_sw_send_func(ucp_request_t *req,
                                       const ucp_proto_multi_lane_priv_t *lpriv,
                                       ucp_datatype_iter_t *next_iter,
                                       ucp_lane_index_t *lane_shift)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;
    ucp_proto_multi_lane_priv_t adjusted;

    lpriv = ucp_proto_rma_lane_priv(req, mpriv, lpriv, UCP_EP_PATH_BW_OP_GET,
                                    &adjusted);
    if (ucs_unlikely(lpriv == NULL)) {
        return ucp_proto_rma_skip_lane(req, next_iter);
    }

    return ucp_proto_rma_sgl_offload_send_frags(
            req, lpriv, 1, mpriv->min_get_frag, next_iter,
            ucp_proto_get_sgl_offload_sw_post);
}

static ucs_status_t
ucp_proto_get_sgl_offload_sw_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);
    size_t min_length  = ucp_proto_get_sgl_split_min_length(req);

    if (min_length != 0) {
        return ucp_proto_rma_sgl_split_progress(req, min_length);
    }

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_zcopy_progress(
            req, req->send.proto_config->priv, ucp_proto_multi_rma_init_func,
            UCT_MD_MEM_ACCESS_LOCAL_WRITE, UCS_BIT(UCP_DATATYPE_SGL),
            ucp_proto_get_sgl_offload_sw_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_request_zcopy_completion);
}

ucp_proto_t ucp_get_sgl_offload_sw_proto = {
    .name           = "get/sgl/offload_sw",
    .desc           = "sgl per-element " UCP_PROTO_ZCOPY_DESC,
    .flags          = 0,
    .fallback_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask        = UCS_BIT(UCP_DATATYPE_SGL),
    .probe          = ucp_proto_get_sgl_offload_sw_probe,
    .query          = ucp_proto_multi_query,
    .progress       = {ucp_proto_get_sgl_offload_sw_progress},
    .abort          = ucp_proto_request_zcopy_abort,
    .reset          = ucp_proto_get_offload_zcopy_reset
};

static void
ucp_proto_get_sgl_contig_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_rma_sgl_contig_probe(init_params, UCP_OP_ID_GET, NULL);
}

ucp_proto_t ucp_get_sgl_contig_proto = {
    .name        = "get/sgl/contig",
    .desc        = "sgl per-element get",
    .flags       = 0,
    .proto_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask     = UCS_BIT(UCP_DATATYPE_SGL),
    .probe       = ucp_proto_get_sgl_contig_probe,
    .query       = ucp_proto_default_query,
    .progress    = {ucp_proto_rma_sgl_contig_progress},
    .abort       = ucp_proto_request_zcopy_abort,
    .reset       = (ucp_request_reset_func_t)
                   ucp_proto_reset_fatal_not_implemented
};
