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
        if (ucs_unlikely(status != UCS_OK)) {
            ucp_proto_request_zcopy_reg_failed(req, status);
            return UCS_OK;
        }

        ucp_proto_multi_request_init(req);
        if (init_func != NULL) {
            status = init_func(req);
            if (status != UCS_OK) {
                ucp_proto_request_abort(req, status);
                return UCS_OK;
            }
        }

        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    return ucp_proto_multi_progress(req, mpriv, send_func, complete_func,
                                    dt_mask);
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
    ucp_ep_h ep                         = req->send.ep;

    /* A failed lane can leave the flush set before its completions arrive. */
    if (ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
        !(req->flags & UCP_REQUEST_FLAG_PENDING_RMA) &&
        (req->id == UCS_PTR_MAP_KEY_INVALID)) {
        ucp_ep_pending_rma_reqs_add(req);
    }

    return ucp_ep_rma_handle_fence(ep, req, mpriv->lane_map);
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

/* A piece ends at a block boundary of either side. The remote side of an
 * element is a single block, so contiguous local blocks are one piece. */
static UCS_F_ALWAYS_INLINE void
ucp_proto_rma_sgl_elem_pieces(const ucp_request_t *req, size_t index,
                              ucp_proto_rma_sgl_pieces_t *pieces)
{
    const ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    const ucp_dt_sgl_blocks_t *blocks  = &req->send.rma.sgl.blocks;

    if (ucp_datatype_iter_sgl_elem_is_strided(dt_iter, blocks, index)) {
        pieces->length       = dt_iter->type.sgl.lengths[index];
        pieces->count        = blocks->counts[index];
        pieces->local_stride = blocks->strides[index];
    } else {
        pieces->length       = ucp_datatype_iter_sgl_elem_length(dt_iter,
                                                                 blocks,
                                                                 index);
        pieces->count        = 1;
        pieces->local_stride = pieces->length;
    }

    pieces->remote_stride = pieces->length;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rma_sgl_offload_send_pieces(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        size_t start_index, size_t start_piece, size_t piece_count,
        uct_mem_h *uct_memhs, uct_rkey_t *uct_rkeys,
        ucp_proto_rma_sgl_post_func_t post_func)
{
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    size_t buffers_size          = piece_count * sizeof(void*);
    size_t lengths_size          = piece_count * sizeof(size_t);
    size_t remote_addrs_size     = piece_count * sizeof(uint64_t);
    void **buffers               = ucs_alloc_on_stack(buffers_size,
                                                      "sgl_piece_buffers");
    size_t *lengths              = ucs_alloc_on_stack(lengths_size,
                                                      "sgl_piece_lengths");
    uint64_t *remote_addrs       = ucs_alloc_on_stack(remote_addrs_size,
                                                      "sgl_piece_raddrs");
    ucp_proto_rma_sgl_pieces_t pieces;
    size_t i, end, index, piece;
    uct_mem_h uct_memh;
    uct_rkey_t uct_rkey;
    ucs_status_t status;

    if ((buffers == NULL) || (lengths == NULL) || (remote_addrs == NULL)) {
        status = UCS_ERR_NO_MEMORY;
        goto out;
    }

    for (i = 0, index = start_index, piece = start_piece; i < piece_count;
         index++, piece = 0) {
        ucp_proto_rma_sgl_elem_pieces(req, index, &pieces);
        ucp_proto_rma_sgl_elem_uct_keys(req, lpriv, index, &uct_memh,
                                        &uct_rkey);
        for (end = i + ucs_min(pieces.count - piece, piece_count - i);
             i < end; i++, piece++) {
            buffers[i]      = UCS_PTR_BYTE_OFFSET(
                    dt_iter->type.sgl.buffers[index],
                    piece * pieces.local_stride);
            lengths[i]      = pieces.length;
            remote_addrs[i] = req->send.rma.sgl.remote_addrs[index] +
                              (piece * pieces.remote_stride);
            uct_memhs[i]    = uct_memh;
            uct_rkeys[i]    = uct_rkey;
        }
    }

    status = post_func(req, lpriv, buffers, lengths, uct_memhs, remote_addrs,
                       uct_rkeys, piece_count);

out:
    /* coverity[incorrect_free] */
    ucs_free_on_stack(remote_addrs, remote_addrs_size);
    /* coverity[incorrect_free] */
    ucs_free_on_stack(lengths, lengths_size);
    /* coverity[incorrect_free] */
    ucs_free_on_stack(buffers, buffers_size);
    return status;
}

/* Post the user arrays as a batch, or fall back to copying fragments. An
 * element is posted as pieces, see ucp_proto_rma_sgl_elem_pieces(). */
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
    ucp_proto_rma_sgl_pieces_t pieces;
    size_t uct_rkeys_size;
    size_t uct_memhs_size;
    uct_rkey_t *uct_rkeys;
    uct_mem_h *uct_memhs;
    ucs_status_t status;
    size_t elem_count, idx, total_length, start_piece, piece;
    size_t num_pieces, batch_pieces;

    ucs_assert(max_payload > 0);
    ucs_assert(start_index < dt_iter->length);

    /* Silence compiler warning, in case of an early return below */
    next_iter->offset               = start_index;
    next_iter->type.sgl.frag_offset = frag_offset;

    /* The first piece must be posted as a whole, otherwise it is fragmented */
    ucp_proto_rma_sgl_elem_pieces(req, start_index, &pieces);
    if (ucs_unlikely((pieces.length == 0) || (pieces.length > max_payload) ||
                     ((frag_offset % pieces.length) != 0))) {
        return ucp_proto_rma_sgl_offload_send_frags(req, lpriv, max_frag_count,
                                                    min_frag, next_iter,
                                                    post_func);
    }

    /* Stop at the lane payload, so that each lane sends its share of the
     * message. 'elem_count' is the number of posted pieces. */
    start_piece = frag_offset / pieces.length;
    for (idx = start_index, piece = start_piece, elem_count = 0,
         total_length = 0;
         (idx < dt_iter->length) && (elem_count < lpriv->max_sgl_zcopy_count);
         idx++, piece = 0) {
        ucp_proto_rma_sgl_elem_pieces(req, idx, &pieces);
        if (pieces.length == 0) {
            break;
        }

        ucs_assertv(pieces.length >= min_frag, "length=%zu min_frag=%zu",
                    pieces.length, min_frag);

        num_pieces   = pieces.count - piece;
        batch_pieces = ucs_min(num_pieces,
                               lpriv->max_sgl_zcopy_count - elem_count);
        if ((total_length + (batch_pieces * pieces.length)) > max_payload) {
            batch_pieces = (max_payload - total_length) / pieces.length;
        }

        elem_count   += batch_pieces;
        total_length += batch_pieces * pieces.length;
        if (batch_pieces < num_pieces) {
            piece += batch_pieces;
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
    next_iter->type.sgl.frag_offset = piece * pieces.length;

    if (counts != NULL) {
        status = ucp_proto_rma_sgl_offload_send_pieces(req, lpriv, start_index,
                                                       start_piece, elem_count,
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
