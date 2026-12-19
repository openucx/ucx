/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_PROTO_MULTI_INL_
#define UCP_PROTO_MULTI_INL_

#include "proto_multi.h"

#include <ucp/proto/proto_common.inl>
#include <ucp/rma/rma.inl>


static UCS_F_ALWAYS_INLINE size_t
ucp_proto_multi_get_lane_opt_align(const ucp_proto_multi_init_params_t *params,
                                   ucp_lane_index_t lane)
{
    ucp_worker_h worker        = params->super.super.worker;
    ucp_rsc_index_t rsc_index  = ucp_proto_common_get_rsc_index(&params->super.super,
                                                                lane);
    ucp_worker_iface_t *wiface = ucp_worker_iface(worker, rsc_index);

    return ucp_proto_common_get_iface_attr_field(&wiface->attr,
                                                 params->opt_align_offs, 1);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_multi_set_send_lane(ucp_request_t *req)
{
#if ENABLE_ASSERT
    req->send.lane = UCP_NULL_LANE;
#endif
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_multi_request_init(ucp_request_t *req)
{
    req->send.multi_lane_idx = 0;
    ucp_proto_multi_set_send_lane(req);
}

static UCS_F_ALWAYS_INLINE uint32_t
ucs_proto_multi_calc_weight(double lane_weight, double total_weight)
{
    uint32_t weight =
        ucs_div_round_up(lane_weight * UCP_PROTO_MULTI_WEIGHT_MAX,
                         total_weight);

    weight = ucs_min(weight, UCP_PROTO_MULTI_WEIGHT_MAX);
    ucs_assertv(weight > 0, "lane_weight=%f total_weight=%f", lane_weight,
                total_weight);
    return weight;
}

static UCS_F_ALWAYS_INLINE size_t
ucp_proto_multi_scaled_length(uint32_t weight, size_t length)
{
    return ((weight * length) + UCP_PROTO_MULTI_WEIGHT_MAX - 1) >>
           UCP_PROTO_MULTI_WEIGHT_SHIFT;
}

static UCS_F_ALWAYS_INLINE const ucp_proto_multi_lane_priv_t *
ucp_proto_rma_lane_priv(ucp_request_t *req,
                        const ucp_proto_multi_priv_t *mpriv,
                        const ucp_proto_multi_lane_priv_t *lpriv,
                        ucp_ep_path_bw_op_t op,
                        ucp_proto_multi_lane_priv_t *adjusted)
{
    if (ucs_unlikely(req->send.ep->flags & UCP_EP_FLAG_PATH_DEGRADED)) {
        return ucp_proto_rma_adjust_lane(req, mpriv, lpriv, op, adjusted);
    }

    return lpriv;
}

/* Send nothing on this lane and let the next lane continue from here */
static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rma_skip_lane(ucp_request_t *req, ucp_datatype_iter_t *next_iter)
{
    *next_iter = req->send.state.dt_iter;
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE size_t
ucp_proto_multi_lane_payload(const ucp_proto_multi_lane_priv_t *lpriv,
                             size_t length, size_t remaining, size_t max_frag)
{
    /* Do not split very small sends to chunks, it's not worth it, and
       generic datatype may not be able to pack to a smaller buffer */
    if (remaining < lpriv->min_end_offset) {
        return max_frag;
    }

    return ucs_min(ucp_proto_multi_scaled_length(lpriv->weight, length),
                   max_frag);
}

static UCS_F_ALWAYS_INLINE size_t
ucp_proto_multi_max_payload(ucp_request_t *req,
                            const ucp_proto_multi_lane_priv_t *lpriv,
                            size_t hdr_size)
{
    size_t length = req->send.state.dt_iter.length;
    size_t max_payload;

    /* If header is greater than max_frag - that's ok, we allow it, but we send
     * only the header data and empty payload. */
    if (lpriv->max_frag <= hdr_size) {
        return 0;
    }

    max_payload = ucp_proto_multi_lane_payload(
            lpriv, length, length - req->send.state.dt_iter.offset,
            lpriv->max_frag - hdr_size);
    ucs_assertv(max_payload > 0,
                "length=%zu weight=%zu%% lpriv->max_frag=%zu hdr_size=%zu",
                length, ucp_proto_multi_scaled_length(lpriv->weight, 100),
                lpriv->max_frag, hdr_size);
    return max_payload;
}

static size_t UCS_F_ALWAYS_INLINE
ucp_proto_multi_data_pack(ucp_proto_multi_pack_ctx_t *pack_ctx, void *dest)
{
    ucp_request_t *req = pack_ctx->req;

    return ucp_datatype_iter_next_pack(&req->send.state.dt_iter,
                                       req->send.ep->worker,
                                       pack_ctx->max_payload,
                                       pack_ctx->next_iter, dest);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_multi_no_resource(ucp_request_t *req, ucp_lane_index_t lane)
{
    ucs_status_t status;
    uct_ep_h uct_ep;

    if (lane == req->send.lane) {
        /* if we failed to send on same lane, return error */
        return UCS_ERR_NO_RESOURCE;
    }

    /* failed to send on another lane - add to its pending queue */
    uct_ep = ucp_ep_get_lane(req->send.ep, lane);
    status = uct_ep_pending_add(uct_ep, &req->send.uct, 0);
    if (status == UCS_ERR_BUSY) {
        /* try sending again */
        return UCS_INPROGRESS;
    }

    ucs_assert(status == UCS_OK);
    req->send.lane = lane;
    ucp_request_pending_rma_add(req);

    /* Remove the request from current pending queue because it was added to
     * other lane's pending queue.
     */
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_proto_multi_handle_send_error(
        ucp_request_t *req, ucp_lane_index_t lane, ucs_status_t status)
{
    if (ucs_likely(status == UCS_ERR_NO_RESOURCE)) {
        return ucp_proto_multi_no_resource(req, lane);
    }

    /* failed to send - call common error handler */
    ucp_proto_request_abort(req, status);
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_multi_advance_lane_idx(ucp_request_t *req, ucp_lane_index_t num_lanes,
                                 ucp_lane_index_t lane_shift)
{
    ucp_lane_index_t lane_idx;

    ucs_assertv(req->send.multi_lane_idx < num_lanes,
                "req=%p lane_idx=%d num_lanes=%d", req,
                req->send.multi_lane_idx, num_lanes);

    lane_idx = req->send.multi_lane_idx + lane_shift;
    if (lane_idx >= num_lanes) {
        lane_idx = 0;
    }
    req->send.multi_lane_idx = lane_idx;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_multi_progress(ucp_request_t *req,
                         const ucp_proto_multi_priv_t *mpriv,
                         ucp_proto_send_multi_cb_t send_func,
                         ucp_proto_complete_cb_t complete_func,
                         unsigned dt_mask)
{
    ucp_lane_index_t lane_shift = 1;
    const ucp_proto_multi_lane_priv_t *lpriv;
    ucp_datatype_iter_t next_iter;
    ucp_lane_index_t lane_idx;
    ucs_status_t status;

    ucs_assertv(req->send.multi_lane_idx < mpriv->num_lanes,
                "lane_idx=%d num_lanes=%d", req->send.multi_lane_idx,
                mpriv->num_lanes);

    lane_idx = req->send.multi_lane_idx;
    lpriv    = &mpriv->lanes[lane_idx];

    /* send the next fragment */
    status = send_func(req, lpriv, &next_iter, &lane_shift);
    if (ucs_likely(status == UCS_OK)) {
        /* fast path is OK */
    } else if (status == UCS_INPROGRESS) {
        /* operation started and completion will be called later */
        ++req->send.state.uct_comp.count;
    } else {
        return ucp_proto_multi_handle_send_error(req, lpriv->super.lane,
                                                 status);
    }

    /* advance position in send buffer */
    ucp_datatype_iter_copy_position(&req->send.state.dt_iter, &next_iter,
                                    dt_mask);
    if (ucp_datatype_iter_is_end(&req->send.state.dt_iter)) {
        return complete_func(req);
    }

    /* move to the next lane, in a round-robin fashion */
    ucp_proto_multi_advance_lane_idx(req, mpriv->num_lanes, lane_shift);

    return UCS_INPROGRESS;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_multi_bcopy_progress(ucp_request_t *req,
                               const ucp_proto_multi_priv_t *mpriv,
                               ucp_proto_init_cb_t init_func,
                               ucp_proto_send_multi_cb_t send_func,
                               ucp_proto_complete_cb_t comp_func)
{
    ucs_status_t status;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        ucp_proto_multi_request_init(req);
        if (init_func != NULL) {
            status = init_func(req);
            if (status != UCS_OK) {
                /* remove from pending after request is completed */
                ucp_proto_request_abort(req, status);
                return UCS_OK;
            }
        }

        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    return ucp_proto_multi_progress(req, mpriv, send_func, comp_func, UINT_MAX);
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_proto_multi_zcopy_progress(
        ucp_request_t *req, const ucp_proto_multi_priv_t *mpriv,
        ucp_proto_init_cb_t init_func, unsigned uct_mem_flags, unsigned dt_mask,
        ucp_proto_send_multi_cb_t send_func,
        ucp_proto_complete_cb_t complete_func,
        uct_completion_callback_t uct_comp_cb)
{
    ucs_status_t status;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        status = ucp_proto_request_zcopy_init(req, mpriv->reg_md_map,
                                              uct_comp_cb, uct_mem_flags,
                                              dt_mask);
        if (status != UCS_OK) {
            goto out_abort;
        }

        ucp_proto_multi_request_init(req);
        if (init_func != NULL) {
            status = init_func(req);
            if (status != UCS_OK) {
                goto out_abort;
            }
        }

        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    return ucp_proto_multi_progress(req, mpriv, send_func, complete_func,
                                    dt_mask);
out_abort:
    ucp_proto_request_abort(req, status);
    return UCS_OK; /* remove from pending after request is completed */
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_proto_multi_lane_map_progress(
        ucp_request_t *req, ucp_lane_index_t *lane_p, ucp_lane_map_t lane_map,
        ucp_proto_multi_lane_send_func_t send_func)
{
    ucp_lane_map_t remaining_lane_map = lane_map & ~UCS_MASK(*lane_p);
    ucp_lane_index_t lane;
    ucs_status_t status;

    ucs_assertv(remaining_lane_map != 0,
                "req=%p *lane_p=%d lane_map=0x%" PRIx64, req, *lane_p,
                lane_map);
    lane = ucs_ffs64(remaining_lane_map);

    status = send_func(req, lane);
    if (ucs_likely(status == UCS_OK)) {
        /* fast path is OK */
    } else if (status == UCS_INPROGRESS) {
        ++req->send.state.uct_comp.count;
    } else {
        return ucp_proto_multi_handle_send_error(req, lane, status);
    }

    if (ucs_is_pow2_or_zero(remaining_lane_map)) {
        /* This lane was the last one */
        ucp_request_invoke_uct_completion_success(req);
        return UCS_OK;
    }

    /* Not finished yet, so continue from next lane */
    *lane_p = lane + 1;
    return UCS_INPROGRESS;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_am_bcopy_multi_common_send_func(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        ucp_datatype_iter_t *next_iter, ucp_am_id_t am_id_first,
        uct_pack_callback_t pack_cb_first, size_t hdr_size_first,
        ucp_am_id_t am_id_middle, uct_pack_callback_t pack_cb_middle,
        size_t hdr_size_middle)
{
    ucp_ep_t *ep                        = req->send.ep;
    ucp_proto_multi_pack_ctx_t pack_ctx = {
        .req       = req,
        .next_iter = next_iter
    };
    uct_pack_callback_t pack_cb;
    ssize_t packed_size;
    ucp_am_id_t am_id;
    size_t hdr_size;
    uct_ep_h uct_ep;

    if (req->send.state.dt_iter.offset == 0) {
        am_id    = am_id_first;
        pack_cb  = pack_cb_first;
        hdr_size = hdr_size_first;
    } else {
        am_id    = am_id_middle;
        pack_cb  = pack_cb_middle;
        hdr_size = hdr_size_middle;
    }
    pack_ctx.max_payload = ucp_proto_multi_max_payload(req, lpriv, hdr_size);

    uct_ep      = ucp_ep_get_lane(ep, lpriv->super.lane);
    packed_size = uct_ep_am_bcopy(uct_ep, am_id, pack_cb, &pack_ctx, 0);

    return ucp_proto_bcopy_send_func_status(packed_size);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_am_zcopy_multi_common_send_func(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        ucp_datatype_iter_t *next_iter, ucp_am_id_t am_id_first,
        const void *hdr_first, size_t hdr_size_first, ucp_am_id_t am_id_middle,
        const void *hdr_middle, size_t hdr_size_middle)
{
    uct_iov_t iov[UCP_MAX_IOV];
    size_t max_payload;
    ucp_am_id_t am_id;
    size_t hdr_size;
    size_t iov_count;
    const void *hdr;

    if (req->send.state.dt_iter.offset == 0) {
        am_id    = am_id_first;
        hdr      = hdr_first;
        hdr_size = hdr_size_first;
    } else {
        am_id    = am_id_middle;
        hdr      = hdr_middle;
        hdr_size = hdr_size_middle;
    }

    max_payload = ucp_proto_multi_max_payload(req, lpriv, hdr_size);
    iov_count   = ucp_datatype_iter_next_iov(&req->send.state.dt_iter,
                                             max_payload, lpriv->super.md_index,
                                             UCP_DT_MASK_CONTIG_IOV, next_iter,
                                             iov, lpriv->super.max_iov);
    return uct_ep_am_zcopy(ucp_ep_get_lane(req->send.ep, lpriv->super.lane),
                           am_id, hdr, hdr_size, iov, iov_count, 0,
                           &req->send.state.uct_comp);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_multi_rma_init_func(ucp_request_t *req)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;

    return ucp_ep_rma_handle_fence(req->send.ep, req, mpriv->lane_map);
}

/* Split the SGL by its total length, like a multi-lane contiguous message */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_sgl_max_payload(const ucp_request_t *req,
                              const ucp_proto_multi_lane_priv_t *lpriv)
{
    size_t length = req->send.rma.sgl.length;

    return ucp_proto_multi_lane_payload(lpriv, length, length,
                                        lpriv->max_frag);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rma_sgl_elem_uct_keys(const ucp_request_t *req,
                                const ucp_proto_multi_lane_priv_t *lpriv,
                                size_t index, uct_mem_h *uct_memh_p,
                                uct_rkey_t *uct_rkey_p)
{
    ucp_mem_h *sgl_memhs = req->send.state.dt_iter.type.sgl.memhs;

    *uct_memh_p = (sgl_memhs != NULL) ?
                  ucp_datatype_iter_uct_memh(sgl_memhs[index],
                                             lpriv->super.md_index) :
                  UCT_MEM_HANDLE_NULL;
    *uct_rkey_p = ucp_rkey_get_tl_rkey(req->send.rma.sgl.rkeys[index],
                                       lpriv->super.rkey_index);
}

/* Copy up to max_frag_count fragments (splitting elements if needed) to local
 * arrays, and post them */
static UCS_F_INLINE_OPTIMIZED ucs_status_t
ucp_proto_rma_sgl_offload_send_frags(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        size_t max_frag_count, size_t min_frag, ucp_datatype_iter_t *next_iter,
        ucp_proto_rma_sgl_post_func_t post_func)
{
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    void *buffers[UCP_MAX_IOV];
    size_t lengths[UCP_MAX_IOV];
    uint64_t remote_addrs[UCP_MAX_IOV];
    size_t elem_indices[UCP_MAX_IOV];
    uct_mem_h uct_memhs[UCP_MAX_IOV];
    uct_rkey_t uct_rkeys[UCP_MAX_IOV];
    size_t frag_count, frag_index;

    ucs_assert(max_frag_count <= UCP_MAX_IOV);

    if (max_frag_count == 1) {
        /* Silence compiler warning, a single fragment is read by the post
         * function */
        buffers[0]      = NULL;
        lengths[0]      = 0;
        remote_addrs[0] = 0;
        elem_indices[0] = 0;
    }

    frag_count = ucp_datatype_iter_next_sgl_frags(
            dt_iter, req->send.rma.sgl.remote_addrs, &req->send.rma.sgl.blocks,
            max_frag_count, ucp_proto_rma_sgl_max_payload(req, lpriv),
            min_frag, next_iter, buffers, lengths, remote_addrs, elem_indices);
    if (frag_count == 0) {
        return UCS_OK;
    }

    for (frag_index = 0; frag_index < frag_count; frag_index++) {
        ucp_proto_rma_sgl_elem_uct_keys(req, lpriv, elem_indices[frag_index],
                                        &uct_memhs[frag_index],
                                        &uct_rkeys[frag_index]);
    }

    return post_func(req, lpriv, buffers, lengths, uct_memhs, remote_addrs,
                     uct_rkeys, frag_count);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rma_sgl_offload_send_blocks(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        size_t start_index, size_t start_block, size_t block_count,
        uct_mem_h *uct_memhs, uct_rkey_t *uct_rkeys,
        ucp_proto_rma_sgl_post_func_t post_func)
{
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    const size_t *counts         = req->send.rma.sgl.blocks.counts;
    const size_t *strides        = req->send.rma.sgl.blocks.strides;
    size_t buffers_size          = block_count * sizeof(void*);
    size_t lengths_size          = block_count * sizeof(size_t);
    size_t remote_addrs_size     = block_count * sizeof(uint64_t);
    void **buffers               = ucs_alloc_on_stack(buffers_size,
                                                      "sgl_block_buffers");
    size_t *lengths              = ucs_alloc_on_stack(lengths_size,
                                                      "sgl_block_lengths");
    uint64_t *remote_addrs       = ucs_alloc_on_stack(remote_addrs_size,
                                                      "sgl_block_raddrs");
    size_t i, end, index, block, length;
    uct_mem_h uct_memh;
    uct_rkey_t uct_rkey;
    ucs_status_t status;

    if ((buffers == NULL) || (lengths == NULL) || (remote_addrs == NULL)) {
        status = UCS_ERR_NO_MEMORY;
        goto out;
    }

    /* The remote side of an element is contiguous */
    for (i = 0, index = start_index, block = start_block; i < block_count;
         index++, block = 0) {
        length = dt_iter->type.sgl.lengths[index];
        ucp_proto_rma_sgl_elem_uct_keys(req, lpriv, index, &uct_memh,
                                        &uct_rkey);
        for (end = i + ucs_min(counts[index] - block, block_count - i);
             i < end; i++, block++) {
            buffers[i]      = UCS_PTR_BYTE_OFFSET(
                    dt_iter->type.sgl.buffers[index], block * strides[index]);
            lengths[i]      = length;
            remote_addrs[i] = req->send.rma.sgl.remote_addrs[index] +
                              (block * length);
            uct_memhs[i]    = uct_memh;
            uct_rkeys[i]    = uct_rkey;
        }
    }

    status = post_func(req, lpriv, buffers, lengths, uct_memhs, remote_addrs,
                       uct_rkeys, block_count);

out:
    /* coverity[incorrect_free] */
    ucs_free_on_stack(remote_addrs, remote_addrs_size);
    /* coverity[incorrect_free] */
    ucs_free_on_stack(lengths, lengths_size);
    /* coverity[incorrect_free] */
    ucs_free_on_stack(buffers, buffers_size);
    return status;
}

/* Post the user arrays as a batch, or fall back to copying fragments. A strided
 * element is a run of blocks, each counted and posted as a separate element. */
static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rma_sgl_offload_send_func(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        size_t min_frag, ucp_datatype_iter_t *next_iter,
        ucp_proto_rma_sgl_post_func_t post_func)
{
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    size_t max_payload           = ucp_proto_rma_sgl_max_payload(req, lpriv);
    size_t max_frag_count        = ucs_min(lpriv->max_sgl_zcopy_count,
                                           UCP_MAX_IOV);
    void *const *buffers         = dt_iter->type.sgl.buffers;
    const size_t *lengths        = dt_iter->type.sgl.lengths;
    const uint64_t *remote_addrs = req->send.rma.sgl.remote_addrs;
    const size_t *counts         = req->send.rma.sgl.blocks.counts;
    size_t start_index           = dt_iter->offset;
    size_t frag_offset           = dt_iter->type.sgl.frag_offset;
    size_t uct_rkeys_size;
    size_t uct_memhs_size;
    uct_rkey_t *uct_rkeys;
    uct_mem_h *uct_memhs;
    ucs_status_t status;
    size_t elem_count, idx, length, total_length, start_block, block;
    size_t num_blocks, batch_blocks;

    ucs_assert(max_payload > 0);
    ucs_assert(start_index < dt_iter->length);

    /* Silence compiler warning, in case of an early return below */
    next_iter->offset               = start_index;
    next_iter->type.sgl.frag_offset = frag_offset;

    /* The first block must be posted as a whole, otherwise it is fragmented */
    length = lengths[start_index];
    if (ucs_unlikely((length == 0) || (length > max_payload) ||
                     ((counts == NULL) ?
                      (frag_offset != 0) :
                      ((counts[start_index] == 0) ||
                       ((frag_offset % length) != 0))))) {
        return ucp_proto_rma_sgl_offload_send_frags(req, lpriv, max_frag_count,
                                                    min_frag, next_iter,
                                                    post_func);
    }

    /* Stop at the lane payload, so that each lane sends its share of the
     * message. 'elem_count' is the number of posted blocks. */
    start_block = (counts == NULL) ? 0 : (frag_offset / length);
    for (idx = start_index, block = start_block, elem_count = 0,
         total_length = 0;
         (idx < dt_iter->length) && (elem_count < lpriv->max_sgl_zcopy_count);
         idx++, block = 0) {
        length     = lengths[idx];
        num_blocks = (counts == NULL) ? 1 : (counts[idx] - block);
        if ((length == 0) || (num_blocks == 0)) {
            break;
        }

        ucs_assertv(length >= min_frag, "length=%zu min_frag=%zu", length,
                    min_frag);

        batch_blocks = ucs_min(num_blocks,
                               lpriv->max_sgl_zcopy_count - elem_count);
        if ((total_length + (batch_blocks * length)) > max_payload) {
            batch_blocks = (max_payload - total_length) / length;
        }

        elem_count   += batch_blocks;
        total_length += batch_blocks * length;
        if (batch_blocks < num_blocks) {
            block += batch_blocks;
            break;
        }
    }

    /* A long batch is not redirected, to keep posting the user arrays without
     * copying them */
    if (ucs_unlikely((total_length < max_payload) &&
                     (elem_count < max_frag_count) &&
                     (idx < dt_iter->length))) {
        return ucp_proto_rma_sgl_offload_send_frags(req, lpriv, max_frag_count,
                                                    min_frag, next_iter,
                                                    post_func);
    }

    uct_rkeys_size = elem_count * sizeof(uct_rkey_t);
    uct_memhs_size = elem_count * sizeof(uct_mem_h);

    uct_rkeys = ucs_alloc_on_stack(uct_rkeys_size, "uct_sgl_rkeys");
    if (uct_rkeys == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    uct_memhs = ucs_alloc_on_stack(uct_memhs_size, "uct_sgl_memhs");
    if (uct_memhs == NULL) {
        ucs_free_on_stack(uct_rkeys, uct_rkeys_size);
        return UCS_ERR_NO_MEMORY;
    }

    next_iter->offset               = idx;
    next_iter->type.sgl.frag_offset = (block == 0) ? 0 : (block * length);

    if (counts != NULL) {
        status = ucp_proto_rma_sgl_offload_send_blocks(req, lpriv, start_index,
                                                       start_block, elem_count,
                                                       uct_memhs, uct_rkeys,
                                                       post_func);
        goto out;
    }

    for (idx = 0; idx < elem_count; idx++) {
        ucp_proto_rma_sgl_elem_uct_keys(req, lpriv, start_index + idx,
                                        &uct_memhs[idx], &uct_rkeys[idx]);
    }

    status = post_func(req, lpriv, &buffers[start_index], &lengths[start_index],
                       uct_memhs, &remote_addrs[start_index], uct_rkeys,
                       elem_count);

out:

    /* coverity[incorrect_free] */
    ucs_free_on_stack(uct_memhs, uct_memhs_size);
    /* coverity[incorrect_free] */
    ucs_free_on_stack(uct_rkeys, uct_rkeys_size);

    return status;
}

#endif
