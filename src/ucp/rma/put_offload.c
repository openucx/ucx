/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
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
#include <ucp/dt/dt_sgl.h>
#include <ucp/proto/proto_init.h>
#include <ucp/proto/proto_multi.inl>
#include <ucp/proto/proto_single.inl>
#include <uct/api/v2/uct_v2.h>


extern ucp_proto_t ucp_put_am_bcopy_proto;

static UCS_F_ALWAYS_INLINE void
ucp_proto_put_offload_short_cleanup(ucp_request_t *req)
{
    ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 0,
                              UCS_BIT(UCP_DATATYPE_CONTIG));
}

static void ucp_proto_put_offload_short_completion(uct_completion_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t,
                                          send.state.uct_comp);

    ucp_proto_put_offload_short_cleanup(req);
    ucp_proto_request_restart_or_complete(req, self->status, NULL);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_put_offload_short_progress_common(uct_pending_req_t *self,
                                            int tracked)
{
    ucp_request_t *req                   = ucs_container_of(self, ucp_request_t,
                                                            send.uct);
    ucp_ep_t *ep                         = req->send.ep;
    const ucp_proto_single_priv_t *spriv = req->send.proto_config->priv;
    const void *buffer                   =
            req->send.state.dt_iter.type.contig.buffer;
    size_t length                        = req->send.state.dt_iter.length;
    ucp_lane_index_t lane                = spriv->super.lane;
    ucs_status_t status;
    uct_rkey_t tl_rkey;
    uct_ep_h uct_ep;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        status = ucp_ep_rma_handle_fence(ep, req, UCS_BIT(lane));
        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        if (tracked) {
            ucp_proto_completion_init(&req->send.state.uct_comp,
                                      ucp_proto_put_offload_short_completion);
        }

        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    tl_rkey = ucp_rkey_get_tl_rkey(req->send.rma.rkey, spriv->super.rkey_index);
    uct_ep  = tracked ? ucp_ep_get_lane(ep, lane) :
                        ucp_ep_get_fast_lane(ep, lane);
    if (tracked) {
        status = uct_ep_put_short_v2(uct_ep, buffer, length,
                                     req->send.rma.remote_addr, tl_rkey,
                                     &req->send.state.uct_comp);
    } else {
        status = uct_ep_put_short(uct_ep, buffer, length,
                                  req->send.rma.remote_addr, tl_rkey);
    }

    if (ucs_unlikely(status == UCS_ERR_NO_RESOURCE)) {
        req->send.lane = lane;
        return status;
    }

    if (tracked && (status == UCS_INPROGRESS)) {
        return UCS_OK;
    }

    ucs_assert((status == UCS_OK) || UCS_STATUS_IS_ERR(status));
    ucp_proto_put_offload_short_cleanup(req);
    ucp_request_complete_send(req, status);
    return UCS_OK;
}

static ucs_status_t
ucp_proto_put_offload_short_progress(uct_pending_req_t *self)
{
    return ucp_proto_put_offload_short_progress_common(self, 0);
}

static ucs_status_t
ucp_proto_put_offload_short_token_progress(uct_pending_req_t *self)
{
    return ucp_proto_put_offload_short_progress_common(self, 1);
}

static void ucp_proto_put_offload_short_probe_common(
        const ucp_proto_init_params_t *init_params, unsigned extra_flags,
        ucp_lane_type_t lane_type, uint64_t tl_v2_cap_flags,
        ucp_lane_map_t exclude_map)
{
    ucp_proto_single_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.overhead      = 0,
        .super.cfg_thresh    = UCS_MEMUNITS_AUTO,
        .super.cfg_priority  = 0,
        .super.min_length    = 0,
        .super.max_length    = SIZE_MAX,
        .super.min_iov       = 0,
        .super.min_frag_offs = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t,
                                            cap.put.max_short),
        .super.max_iov_offs  = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.hdr_size      = 0,
        .super.send_op       = UCT_EP_OP_PUT_SHORT,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_RECV_ZCOPY    |
                               UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS |
                               UCP_PROTO_COMMON_INIT_FLAG_SINGLE_FRAG   |
                               UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING |
                               extra_flags,
        .super.exclude_map   = exclude_map,
        .super.reg_mem_info  = ucp_mem_info_unknown,
        .lane_type           = lane_type,
        .tl_cap_flags        = UCT_IFACE_FLAG_PUT_SHORT,
        .tl_v2_cap_flags     = tl_v2_cap_flags
    };

    if (!ucp_proto_init_check_op(init_params, UCS_BIT(UCP_OP_ID_PUT)) ||
        !ucp_proto_is_short_supported(init_params->select_param)) {
        return;
    }

    if ((init_params->rkey_config_key != NULL) &&
        ucp_rkey_need_remote_flush(init_params->rkey_config_key)) {
        return;
    }

    ucp_proto_single_probe(&params);
}

static void
ucp_proto_put_offload_short_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_put_offload_short_probe_common(init_params, 0, UCP_LANE_TYPE_RMA,
                                             0, ~UCP_MAX_FAST_PATH_LANES_MASK);
}

static void ucp_proto_put_offload_short_token_probe(
        const ucp_proto_init_params_t *init_params)
{
    const ucp_ep_config_key_t *key = init_params->ep_config_key;
    ucp_worker_h worker            = init_params->worker;

    if ((key->err_mode != UCP_ERR_HANDLING_MODE_FAILOVER) ||
        (worker->context->config.ext.failover_mode !=
         UCP_FAILOVER_MODE_TOKEN)) {
        return;
    }

    ucp_proto_put_offload_short_probe_common(
            init_params, UCP_PROTO_COMMON_INIT_FLAG_FAILOVER,
            UCP_LANE_TYPE_RMA_BW,
            UCT_IFACE_FLAG_V2_QUERY_TOKEN | UCT_IFACE_FLAG_V2_PUT_SHORT_COMP,
            0);
}

ucp_proto_t ucp_put_offload_short_proto = {
    .name     = "put/offload/short",
    .desc     = UCP_PROTO_SHORT_DESC,
    .flags    = UCP_PROTO_FLAG_PUT_SHORT,
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_put_offload_short_probe,
    .query    = ucp_proto_single_query,
    .progress = {ucp_proto_put_offload_short_progress},
    .abort    = ucp_proto_request_bcopy_abort,
    .reset    = ucp_proto_request_bcopy_reset
};

ucp_proto_t ucp_put_offload_short_token_proto = {
    .name     = "put/offload/short/token",
    .desc     = UCP_PROTO_SHORT_DESC,
    .flags    = 0, /* Route through a request so token purge can restart it. */
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_put_offload_short_token_probe,
    .query    = ucp_proto_single_query,
    .progress = {ucp_proto_put_offload_short_token_progress},
    .abort    = ucp_proto_request_bcopy_abort,
    .reset    = ucp_proto_request_bcopy_reset
};

static size_t ucp_proto_put_offload_bcopy_pack(void *dest, void *arg)
{
    ucp_proto_multi_pack_ctx_t *pack_ctx = arg;

    return ucp_proto_multi_data_pack(pack_ctx, dest);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_put_offload_update_remote_flush(ucp_ep_h ep,
                                          ucp_sys_dev_map_t flush_sys_dev_mask,
                                          uct_rkey_t tl_rkey, uct_ep_h uct_ep,
                                          uint64_t address)
{
    if (ucs_test_all_flags(ep->ext->flush_sys_dev_map, flush_sys_dev_mask)) {
        return;
    }

    ucp_worker_remote_flush_hash_put(&ep->worker->remote_flush_hash, ep,
                                     ucs_ffs64_safe(flush_sys_dev_mask),
                                     tl_rkey, uct_ep, address);
    ep->ext->flush_sys_dev_map |= flush_sys_dev_mask;
}

static UCS_F_INLINE_OPTIMIZED ucs_status_t
ucp_proto_put_offload_bcopy_send_func(ucp_request_t *req,
                                      const ucp_proto_multi_lane_priv_t *lpriv,
                                      ucp_datatype_iter_t *next_iter,
                                      ucp_lane_index_t *lane_shift)
{
    ucp_ep_h ep        = req->send.ep;
    uct_ep_h uct_ep    = ucp_ep_get_lane(ep, lpriv->super.lane);
    uint64_t address   = req->send.rma.remote_addr +
                         req->send.state.dt_iter.offset;
    uct_rkey_t tl_rkey = ucp_rkey_get_tl_rkey(req->send.rma.rkey,
                                              lpriv->super.rkey_index);

    ucp_proto_multi_pack_ctx_t pack_ctx = {
        .req         = req,
        .max_payload = ucp_proto_multi_max_payload(req, lpriv, 0),
        .next_iter   = next_iter
    };
    ssize_t packed_size;
    ucs_status_t status;

    packed_size = uct_ep_put_bcopy(uct_ep, ucp_proto_put_offload_bcopy_pack,
                                   &pack_ctx, address, tl_rkey);
    status      = ucp_proto_bcopy_send_func_status(packed_size);
    if (!UCS_STATUS_IS_ERR(status)) {
        ucp_proto_put_offload_update_remote_flush(ep, lpriv->flush_sys_dev_mask,
                                                  tl_rkey, uct_ep, address);
    }

    return status;
}

static ucs_status_t ucp_proto_put_offload_bcopy_progress(uct_pending_req_t *self)
{
    ucp_request_t *req                  = ucs_container_of(self, ucp_request_t,
                                                           send.uct);
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;
    ucs_status_t status;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        ucp_proto_multi_request_init(req);

        status = ucp_ep_rma_handle_fence(req->send.ep, req, mpriv->lane_map);
        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_progress(req, req->send.proto_config->priv,
                                    ucp_proto_put_offload_bcopy_send_func,
                                    ucp_proto_request_bcopy_complete_success,
                                    UCP_DT_MASK_ALL);
}

static void
ucp_proto_put_offload_bcopy_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_context_t *context               = init_params->worker->context;
    ucp_proto_multi_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.overhead      = context->config.ext.proto_overhead_multi,
        .super.cfg_thresh    = context->config.ext.bcopy_thresh,
        .super.cfg_priority  = 20,
        .super.min_length    = 0,
        .super.max_length    = SIZE_MAX,
        .super.min_iov       = 0,
        .super.min_frag_offs = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t,
                                           cap.put.max_bcopy),
        .super.max_iov_offs  = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.hdr_size      = 0,
        .super.send_op       = UCT_EP_OP_PUT_BCOPY,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_RECV_ZCOPY    |
                               UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS |
                               UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING  |
                               UCP_PROTO_COMMON_INIT_FLAG_RESUME,
        .super.exclude_map   = 0,
        .super.reg_mem_info  = ucp_mem_info_unknown,
        .max_rails           = ucp_max_rails_make(
                                       UCP_PROTO_RMA_MAX_BCOPY_LANES),
        .min_chunk           = context->config.ext.min_rma_chunk_size,
        .initial_reg_md_map  = 0,
        .first.tl_cap_flags  = UCT_IFACE_FLAG_PUT_BCOPY,
        .first.lane_type     = UCP_LANE_TYPE_RMA_BW,
        .middle.tl_cap_flags = UCT_IFACE_FLAG_PUT_BCOPY,
        .middle.lane_type    = UCP_LANE_TYPE_RMA_BW,
        .opt_align_offs      = UCP_PROTO_COMMON_OFFSET_INVALID
    };

    /* TODO: no completion, so repost cannot reach the ucp_rkey a zcopy
     * offload keeps on the origin request. */
    if (init_params->ep_config_key->err_mode ==
        UCP_ERR_HANDLING_MODE_FAILOVER) {
        return;
    }

    if (!ucp_proto_init_check_op(init_params, UCS_BIT(UCP_OP_ID_PUT))) {
        return;
    }

    ucp_proto_multi_probe(&params);
}

ucp_proto_t ucp_put_offload_bcopy_proto = {
    .name     = "put/offload/bcopy",
    .desc     = UCP_PROTO_COPY_IN_DESC,
    .flags    = 0,
    .dt_mask  = UCP_PROTO_DT_MASK_DEFAULT,
    .probe    = ucp_proto_put_offload_bcopy_probe,
    .query    = ucp_proto_multi_query,
    .progress = {ucp_proto_put_offload_bcopy_progress},
    .abort    = ucp_proto_request_bcopy_abort,
    .reset    = ucp_proto_put_bcopy_reset
};

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_put_offload_zcopy_send_func(ucp_request_t *req,
                                      const ucp_proto_multi_lane_priv_t *lpriv,
                                      ucp_datatype_iter_t *next_iter,
                                      ucp_lane_index_t *lane_shift)
{
    ucp_ep_h ep        = req->send.ep;
    uct_ep_h uct_ep    = ucp_ep_get_lane(ep, lpriv->super.lane);
    uint64_t address   = req->send.rma.remote_addr +
                         req->send.state.dt_iter.offset;
    uct_rkey_t tl_rkey = ucp_rkey_get_tl_rkey(req->send.rma.rkey,
                                              lpriv->super.rkey_index);
    ucp_proto_multi_lane_priv_t adjusted;
    uct_iov_t iov;
    ucs_status_t status;

    lpriv = ucp_proto_rma_lane_priv(req, req->send.proto_config->priv, lpriv,
                                    UCP_EP_PATH_BW_OP_PUT, &adjusted);
    if (ucs_unlikely(lpriv == NULL)) {
        return ucp_proto_rma_skip_lane(req, next_iter);
    }

    ucp_datatype_iter_next_iov(&req->send.state.dt_iter,
                               ucp_proto_multi_max_payload(req, lpriv, 0),
                               lpriv->super.md_index, UCP_DT_MASK_CONTIG_IOV,
                               next_iter, &iov, 1);
    status = uct_ep_put_zcopy(uct_ep, &iov, 1, address, tl_rkey,
                              &req->send.state.uct_comp);
    if (!UCS_STATUS_IS_ERR(status)) {
        ucp_proto_put_offload_update_remote_flush(ep, lpriv->flush_sys_dev_mask,
                                                  tl_rkey, uct_ep, address);
    }

    return status;
}

static ucs_status_t
ucp_proto_put_offload_zcopy_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_zcopy_progress(
            req, req->send.proto_config->priv, ucp_proto_multi_rma_init_func,
            UCT_MD_MEM_ACCESS_LOCAL_READ, UCP_DT_MASK_CONTIG_IOV,
            ucp_proto_put_offload_zcopy_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_request_zcopy_completion);
}

static void
ucp_proto_put_offload_zcopy_probe_param(
        const ucp_proto_init_params_t *init_params, unsigned cfg_priority,
        uint64_t extra_flags, uint64_t tl_v2_cap_flags)
{
    ucp_context_t *context               = init_params->worker->context;
    ucp_proto_multi_init_params_t params = {
        .super.super            = *init_params,
        .super.latency          = 0,
        .super.overhead         = context->config.ext.proto_overhead_multi,
        .super.cfg_thresh       = context->config.ext.zcopy_thresh,
        .super.cfg_priority     = cfg_priority,
        .super.min_length       = 0,
        .super.max_length       = SIZE_MAX,
        .super.min_iov          = 1,
        .super.min_frag_offs    = ucs_offsetof(uct_iface_attr_t,
                                               cap.put.min_zcopy),
        .super.max_frag_offs    = ucs_offsetof(uct_iface_attr_t,
                                               cap.put.max_zcopy),
        .super.max_iov_offs     = ucs_offsetof(uct_iface_attr_t,
                                               cap.put.max_iov),
        .super.hdr_size         = 0,
        .super.send_op          = UCT_EP_OP_PUT_ZCOPY,
        .super.memtype_op       = UCT_EP_OP_LAST,
        .super.flags            = UCP_PROTO_COMMON_INIT_FLAG_SEND_ZCOPY    |
                                  UCP_PROTO_COMMON_INIT_FLAG_RECV_ZCOPY    |
                                  UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS |
                                  UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING  |
                                  extra_flags,
        .super.exclude_map      = 0,
        .super.reg_mem_info     = ucp_proto_common_select_param_mem_info(
                                                     init_params->select_param),
        .max_rails              = context->config.ext.max_rma_rails,
        .min_chunk              = context->config.ext.min_rma_chunk_size,
        .initial_reg_md_map     = 0,
        .first.tl_cap_flags     = UCT_IFACE_FLAG_PUT_ZCOPY,
        .first.tl_v2_cap_flags  = tl_v2_cap_flags,
        .first.lane_type        = UCP_LANE_TYPE_RMA_BW,
        .middle.tl_cap_flags    = UCT_IFACE_FLAG_PUT_ZCOPY,
        .middle.tl_v2_cap_flags = tl_v2_cap_flags,
        .middle.lane_type       = UCP_LANE_TYPE_RMA_BW,
        .opt_align_offs         = UCP_PROTO_COMMON_OFFSET_INVALID,
    };

    if (!ucp_proto_init_check_op(init_params, UCS_BIT(UCP_OP_ID_PUT))) {
        return;
    }

    ucp_proto_multi_probe(&params);
}

static void
ucp_proto_put_offload_zcopy_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_put_offload_zcopy_probe_param(
            init_params, 30, UCP_PROTO_COMMON_INIT_FLAG_FAILOVER, 0);
}

ucp_proto_t ucp_put_offload_zcopy_proto = {
    .name           = "put/offload/zcopy",
    .desc           = UCP_PROTO_ZCOPY_DESC,
    .flags          = 0,
    .fallback_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask        = UCP_DT_MASK_CONTIG_IOV,
    .probe          = ucp_proto_put_offload_zcopy_probe,
    .query          = ucp_proto_multi_query,
    .progress       = {ucp_proto_put_offload_zcopy_progress},
    .abort          = ucp_proto_request_zcopy_abort,
    .reset          = ucp_proto_offload_zcopy_reset
};

static void
ucp_proto_put_sgl_offload_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_put_offload_zcopy_probe_param(
            init_params, 30, 0, UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_put_sgl_offload_post(ucp_request_t *req,
                               const ucp_proto_multi_lane_priv_t *lpriv,
                               void *const *buffers, const size_t *lengths,
                               uct_mem_h const *memhs,
                               const uint64_t *remote_addrs,
                               uct_rkey_t const *rkeys, size_t count)
{
    ucp_ep_t *ep    = req->send.ep;
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lpriv->super.lane);
    ucs_status_t status;

    status = uct_ep_put_sgl_zcopy(uct_ep, buffers, lengths, memhs, remote_addrs,
                                  rkeys, NULL, NULL, count,
                                  &req->send.state.uct_comp);
    if (!UCS_STATUS_IS_ERR(status)) {
        ucp_proto_put_offload_update_remote_flush(ep, lpriv->flush_sys_dev_mask,
                                                  rkeys[0], uct_ep,
                                                  remote_addrs[0]);
    }

    return status;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_put_sgl_offload_send_func(ucp_request_t *req,
                                    const ucp_proto_multi_lane_priv_t *lpriv,
                                    ucp_datatype_iter_t *next_iter,
                                    ucp_lane_index_t *lane_shift)
{
    ucp_proto_multi_lane_priv_t adjusted;

    lpriv = ucp_proto_rma_lane_priv(req, req->send.proto_config->priv, lpriv,
                                    UCP_EP_PATH_BW_OP_PUT, &adjusted);
    if (ucs_unlikely(lpriv == NULL)) {
        return ucp_proto_rma_skip_lane(req, next_iter);
    }

    return ucp_proto_rma_sgl_offload_send_func(
            req, lpriv, 0, next_iter, ucp_proto_put_sgl_offload_post);
}

static ucs_status_t
ucp_proto_put_sgl_offload_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_zcopy_progress(
            req, req->send.proto_config->priv, ucp_proto_multi_rma_init_func,
            UCT_MD_MEM_ACCESS_LOCAL_READ, UCS_BIT(UCP_DATATYPE_SGL),
            ucp_proto_put_sgl_offload_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_request_zcopy_completion);
}

ucp_proto_t ucp_put_sgl_offload_proto = {
    .name           = "put/sgl/offload",
    .desc           = "sgl",
    .flags          = 0,
    .fallback_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask        = UCS_BIT(UCP_DATATYPE_SGL),
    .probe          = ucp_proto_put_sgl_offload_probe,
    .query          = ucp_proto_multi_query,
    .progress       = {ucp_proto_put_sgl_offload_progress},
    .abort          = ucp_proto_request_zcopy_abort,
    .reset          = ucp_proto_offload_zcopy_reset
};

static void
ucp_proto_put_sgl_offload_sw_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_put_offload_zcopy_probe_param(init_params, 20, 0, 0);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_put_sgl_offload_sw_post(ucp_request_t *req,
                                  const ucp_proto_multi_lane_priv_t *lpriv,
                                  void *const *buffers, const size_t *lengths,
                                  uct_mem_h const *memhs,
                                  const uint64_t *remote_addrs,
                                  uct_rkey_t const *rkeys, size_t count)
{
    ucp_ep_t *ep    = req->send.ep;
    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lpriv->super.lane);
    uct_iov_t iov   = {
        .buffer = buffers[0],
        .length = lengths[0],
        .memh   = memhs[0],
        .stride = 0,
        .count  = 1
    };
    ucs_status_t status;

    ucs_assertv(count == 1,
                "count=%zu offset=%zu length=%zu frag_offset=%zu", count,
                req->send.state.dt_iter.offset,
                req->send.state.dt_iter.length,
                req->send.state.dt_iter.type.sgl.frag_offset);

    status = uct_ep_put_zcopy(uct_ep, &iov, 1, remote_addrs[0], rkeys[0],
                              &req->send.state.uct_comp);
    if (!UCS_STATUS_IS_ERR(status)) {
        ucp_proto_put_offload_update_remote_flush(ep, lpriv->flush_sys_dev_mask,
                                                  rkeys[0], uct_ep,
                                                  remote_addrs[0]);
    }

    return status;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_put_sgl_offload_sw_send_func(ucp_request_t *req,
                                       const ucp_proto_multi_lane_priv_t *lpriv,
                                       ucp_datatype_iter_t *next_iter,
                                       ucp_lane_index_t *lane_shift)
{
    ucp_proto_multi_lane_priv_t adjusted;

    lpriv = ucp_proto_rma_lane_priv(req, req->send.proto_config->priv, lpriv,
                                    UCP_EP_PATH_BW_OP_PUT, &adjusted);
    if (ucs_unlikely(lpriv == NULL)) {
        return ucp_proto_rma_skip_lane(req, next_iter);
    }

    return ucp_proto_rma_sgl_offload_send_frags(
            req, lpriv, 1, 0, next_iter, ucp_proto_put_sgl_offload_sw_post);
}

static ucs_status_t
ucp_proto_put_sgl_offload_sw_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);

    /* coverity[tainted_data_downcast] */
    return ucp_proto_multi_zcopy_progress(
            req, req->send.proto_config->priv, ucp_proto_multi_rma_init_func,
            UCT_MD_MEM_ACCESS_LOCAL_READ, UCS_BIT(UCP_DATATYPE_SGL),
            ucp_proto_put_sgl_offload_sw_send_func,
            ucp_request_invoke_uct_completion_success,
            ucp_proto_request_zcopy_completion);
}

ucp_proto_t ucp_put_sgl_offload_sw_proto = {
    .name           = "put/sgl/offload_sw",
    .desc           = "sgl per-element " UCP_PROTO_ZCOPY_DESC,
    .flags          = 0,
    .fallback_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask        = UCS_BIT(UCP_DATATYPE_SGL),
    .probe          = ucp_proto_put_sgl_offload_sw_probe,
    .query          = ucp_proto_multi_query,
    .progress       = {ucp_proto_put_sgl_offload_sw_progress},
    .abort          = ucp_proto_request_zcopy_abort,
    .reset          = ucp_proto_offload_zcopy_reset
};

static void ucp_proto_rma_sgl_contig_completion(uct_completion_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t,
                                          send.state.uct_comp);

    ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 0,
                              UCS_BIT(UCP_DATATYPE_SGL));
    ucp_request_complete_send(req, self->status);
}

static void ucp_proto_rma_sgl_contig_elem_complete(void *request,
                                                   ucs_status_t status,
                                                   void *user_data)
{
    ucp_request_t *elem_req = (ucp_request_t*)request - 1;
    ucp_request_t *req      = user_data;

    ucp_request_put(elem_req);
    ucp_invoke_uct_completion(&req->send.state.uct_comp, status);
}

static ucs_status_t
ucp_proto_rma_sgl_contig_send(ucp_request_t *req, size_t index, size_t count,
                              size_t elem_offset, uint32_t fence_flag)
{
    ucp_ep_h ep                  = req->send.ep;
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    ucp_rkey_h rkey              = req->send.rma.sgl.rkeys[index];
    ucp_request_param_t param    = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                        UCP_OP_ATTR_FIELD_USER_DATA |
                        (ucp_proto_select_op_attr_unpack(
                                 req->send.proto_config->select_param.op_attr) &
                         UCP_PROTO_SELECT_OP_ATTR_MASK),
        .cb.send      = ucp_proto_rma_sgl_contig_elem_complete,
        .user_data    = req
    };
    ucp_dt_local_sgl_t local;
    ucp_dt_remote_sgl_t remote;
    ucp_request_t *elem_req;
    ucs_status_ptr_t sptr;
    const void *buffer;
    ucp_datatype_t datatype;
    size_t contig_length;
    size_t send_count;

    elem_req = ucp_request_get(ep->worker);
    if (ucs_unlikely(elem_req == NULL)) {
        return UCS_ERR_NO_MEMORY;
    }

    elem_req->send.rma.rkey             = rkey;
    elem_req->send.state.completed_size = 0;

    if (count == 1) {
        buffer        = UCS_PTR_BYTE_OFFSET(dt_iter->type.sgl.buffers[index],
                                            elem_offset);
        datatype      = ucp_dt_make_contig(1);
        contig_length = dt_iter->type.sgl.lengths[index] - elem_offset;
        send_count    = contig_length;
        elem_req->send.rma.remote_addr =
                req->send.rma.sgl.remote_addrs[index] + elem_offset;

        if (dt_iter->type.sgl.memhs != NULL) {
            param.op_attr_mask |= UCP_OP_ATTR_FIELD_MEMH;
            param.memh          = dt_iter->type.sgl.memhs[index];
        }
    } else {
        ucs_assertv(elem_offset == 0, "elem_offset=%zu", elem_offset);

        local.field_mask = UCP_DT_LOCAL_SGL_FIELD_BUFFERS |
                           UCP_DT_LOCAL_SGL_FIELD_LENGTHS;
        local.buffers    = dt_iter->type.sgl.buffers + index;
        local.lengths    = dt_iter->type.sgl.lengths + index;
        if (dt_iter->type.sgl.memhs != NULL) {
            local.field_mask |= UCP_DT_LOCAL_SGL_FIELD_MEMHS;
            local.memhs       = dt_iter->type.sgl.memhs + index;
        }

        remote.field_mask   = UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
                              UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
                              UCP_DT_REMOTE_SGL_FIELD_RKEYS;
        remote.remote_addrs = req->send.rma.sgl.remote_addrs + index;
        remote.lengths      = dt_iter->type.sgl.lengths + index;
        remote.rkeys        = req->send.rma.sgl.rkeys + index;

        param.op_attr_mask |= UCP_OP_ATTR_FIELD_DATATYPE |
                              UCP_OP_ATTR_FIELD_REMOTE_DATATYPE |
                              UCP_OP_ATTR_FIELD_REMOTE;
        param.datatype        = ucp_dt_make_sgl();
        param.remote_datatype = ucp_dt_make_sgl();
        param.remote          = &remote;

        buffer        = &local;
        datatype      = ucp_dt_make_sgl();
        contig_length = 0;
        send_count    = count;
        elem_req->send.rma.remote_addr         = UCP_REMOTE_ADDR_INVALID;
        elem_req->send.rma.sgl.remote_addrs    = remote.remote_addrs;
        elem_req->send.rma.sgl.rkeys           = remote.rkeys;
        elem_req->send.rma.sgl.length          = ucp_dt_sgl_length(
                local.lengths, count, &elem_req->send.rma.sgl.min_elem_length);
    }

    sptr = ucp_proto_request_send_op_rma(
            ep, rkey, elem_req, fence_flag,
            ucp_proto_select_op_id(&req->send.proto_config->select_param),
            buffer, send_count, datatype, contig_length, &param, 0, 0);
    if (UCS_PTR_IS_PTR(sptr)) {
        ++req->send.state.uct_comp.count;
        return UCS_OK;
    }

    return UCS_PTR_STATUS(sptr);
}

ucs_status_t
ucp_proto_rma_sgl_split_progress(ucp_request_t *req, size_t min_batch_length)
{
    const size_t *lengths = req->send.state.dt_iter.type.sgl.lengths;
    size_t count          = req->send.state.dt_iter.length;
    uint32_t fence_flag   = req->flags & UCP_REQUEST_FLAG_FENCE_REQUIRED;
    size_t elem_offset    = req->send.state.dt_iter.type.sgl.frag_offset;
    ucs_status_t status   = UCS_OK;
    size_t index, run_count;

    ucp_proto_completion_init(&req->send.state.uct_comp,
                              ucp_proto_rma_sgl_contig_completion);

    for (index = req->send.state.dt_iter.offset; index < count;
         index += run_count, elem_offset = 0) {
        run_count = 1;
        if (lengths[index] == 0) {
            continue;
        }

        if ((elem_offset == 0) && (lengths[index] >= min_batch_length)) {
            while (((index + run_count) < count) &&
                   (lengths[index + run_count] >= min_batch_length)) {
                ++run_count;
            }
        }

        status = ucp_proto_rma_sgl_contig_send(req, index, run_count,
                                               elem_offset, fence_flag);
        if (status != UCS_OK) {
            break;
        }

        /* A weak fence leaves the flag set, so the next element is fenced too.
         * A strong fence clears it. */
        if (fence_flag != 0) {
            fence_flag = ucp_ep_rma_get_fence_flag(req->send.ep);
        }
    }

    ucp_invoke_uct_completion(&req->send.state.uct_comp, status);
    return UCS_OK;
}

ucs_status_t ucp_proto_rma_sgl_contig_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);

    return ucp_proto_rma_sgl_split_progress(req, SIZE_MAX);
}

static void
ucp_proto_rma_sgl_contig_add_variant(
        const ucp_proto_init_params_t *init_params,
        ucp_proto_init_elem_t *proto)
{
    UCS_STRING_BUFFER_ONSTACK(perf_name, 128);
    ucp_proto_perf_t *perf;
    ucs_status_t status;

    ucs_string_buffer_appendf(&perf_name, "SGL contig %s",
                              ucp_proto_perf_name(proto->perf));

    status = ucp_proto_perf_aggregate(ucs_string_buffer_cstr(&perf_name),
                                      (const ucp_proto_perf_t**)&proto->perf, 1,
                                      &perf);
    if (status != UCS_OK) {
        return;
    }

    ucp_proto_select_add_proto(init_params,
                               (proto->cfg_thresh == UCS_MEMUNITS_INF) ?
                                       UCS_MEMUNITS_INF : UCS_MEMUNITS_AUTO,
                               0, perf, NULL, 0);
}

static int ucp_proto_rma_sgl_contig_has_native(
        const ucp_proto_init_params_t *init_params)
{
    const ucp_proto_select_init_protocols_t *protos = init_params->ctx;
    const ucp_proto_init_elem_t *elem;

    ucs_array_for_each(elem, &protos->protocols) {
        if (ucp_proto_id_field(elem->proto_id, fallback_class) &
            UCP_PROTO_CLASS_RMA_FALLBACK) {
            return 1;
        }
    }

    return 0;
}

/* Fallback for memory without a direct SGL path: send each element as a
 * contiguous operation, which can use any contig protocol (e.g. rndv). The
 * @a emulation_proto protocol, if not NULL, is excluded, since the SGL
 * operation has its own emulation. */
void ucp_proto_rma_sgl_contig_probe(const ucp_proto_init_params_t *init_params,
                                    ucp_operation_id_t op_id,
                                    const ucp_proto_t *emulation_proto)
{
    const ucp_proto_select_param_t *select_param = init_params->select_param;
    const ucp_proto_select_init_protocols_t *proto_init;
    ucp_proto_select_param_t contig_sel_param;
    ucp_worker_cfg_index_t rkey_cfg_index;
    ucp_proto_init_elem_t *proto;
    ucp_memory_info_t mem_info;

    if (!ucp_proto_init_check_op(init_params, UCS_BIT(op_id)) ||
        (select_param->dt_class != UCP_DATATYPE_SGL) ||
        (init_params->rkey_config_key == NULL) ||
        ucp_proto_rma_sgl_contig_has_native(init_params)) {
        return;
    }

    mem_info = ucp_proto_common_select_param_mem_info(select_param);
    ucp_proto_select_param_init(&contig_sel_param, op_id,
                                ucp_proto_select_op_attr_unpack(
                                        select_param->op_attr),
                                0, UCP_DATATYPE_CONTIG, &mem_info, 1);

    proto_init = ucp_proto_select_lookup_init(init_params, &contig_sel_param,
                                              &rkey_cfg_index);
    if (proto_init == NULL) {
        return;
    }

    /* Elements are selected again at send time, variants only model their
     * perf */
    ucs_array_for_each(proto, &proto_init->protocols) {
        if ((ucp_protocols[proto->proto_id] != emulation_proto) &&
            !(ucp_proto_id_field(proto->proto_id, flags) &
              UCP_PROTO_FLAG_INVALID)) {
            ucp_proto_rma_sgl_contig_add_variant(init_params, proto);
        }
    }
}

static void
ucp_proto_put_sgl_contig_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_proto_rma_sgl_contig_probe(init_params, UCP_OP_ID_PUT,
                                   &ucp_put_am_bcopy_proto);
}

ucp_proto_t ucp_put_sgl_contig_proto = {
    .name        = "put/sgl/contig",
    .desc        = "sgl per-element put",
    .flags       = 0,
    .proto_class = UCP_PROTO_CLASS_RMA_FALLBACK,
    .dt_mask     = UCS_BIT(UCP_DATATYPE_SGL),
    .probe       = ucp_proto_put_sgl_contig_probe,
    .query       = ucp_proto_default_query,
    .progress    = {ucp_proto_rma_sgl_contig_progress},
    .abort       = ucp_proto_request_zcopy_abort,
    .reset       = (ucp_request_reset_func_t)
                   ucp_proto_reset_fatal_not_implemented
};
