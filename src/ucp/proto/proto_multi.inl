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

static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_length(const ucp_request_t *req)
{
    return (req->send.state.dt_iter.dt_class == UCP_DATATYPE_SGL) ?
           req->send.rma.sgl.length : req->send.state.dt_iter.length;
}

/* Without UCP_OP_ATTR_FLAG_MULTI_SEND, an SGL request is not expected to have
 * others in flight to take the other lanes, and it completes with its last
 * element, so if it has many elements, it is split on all lanes rather than
 * kept on one */
static UCS_F_ALWAYS_INLINE int
ucp_proto_rma_sgl_is_spread(const ucp_request_t *req,
                            const ucp_proto_multi_priv_t *mpriv)
{
    return (req->send.state.dt_iter.dt_class == UCP_DATATYPE_SGL) &&
           (req->send.state.dt_iter.length >=
            (UCP_PROTO_RMA_SGL_SPREAD_ELEMS * mpriv->num_lanes)) &&
           !(req->send.proto_config->select_param.op_attr &
             ucp_proto_select_op_attr_pack(UCP_OP_ATTR_FLAG_MULTI_SEND,
                                           UCP_PROTO_SELECT_OP_ATTR_MASK));
}

/* Length of the lane ring, in which every lane owns its minimal chunk */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_ring_length(const ucp_proto_multi_priv_t *mpriv)
{
    return mpriv->lanes[mpriv->num_lanes - 1].min_end_offset;
}

/* Part of the ring which a lane owns: its minimal chunk, scaled by its
 * bandwidth */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_lane_arc(const ucp_proto_multi_priv_t *mpriv,
                       const ucp_proto_multi_lane_priv_t *lpriv)
{
    return lpriv->min_end_offset -
           ((lpriv == mpriv->lanes) ? 0 : (lpriv - 1)->min_end_offset);
}

/* A message shorter than the ring is split into fragments of at least the
 * smallest minimal chunk, on fewer lanes than there are */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_num_frags(const ucp_proto_multi_priv_t *mpriv, size_t length)
{
    return ucs_max(ucs_min((size_t)mpriv->num_lanes - 1,
                           length / mpriv->min_chunk),
                   1);
}

/* Whether a message shorter than the ring is sent in one fragment, as
 * ucp_proto_rma_num_frags() returns, without dividing its length */
static UCS_F_ALWAYS_INLINE int
ucp_proto_rma_is_single_frag(const ucp_proto_multi_priv_t *mpriv,
                             size_t length)
{
    return (length < (2 * mpriv->min_chunk)) || (mpriv->num_lanes <= 2);
}

/* A longer message is split on all lanes by their weights. A message of
 * several fragments is split in proportion to the parts of the ring the lanes
 * own, which gives equal fragments on lanes of the same bandwidth. */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_frag_size(const ucp_proto_multi_priv_t *mpriv,
                        const ucp_proto_multi_lane_priv_t *lpriv, size_t length)
{
    size_t ring_length = ucp_proto_rma_ring_length(mpriv);
    size_t frag_size;

    if (length >= ring_length) {
        frag_size = ucp_proto_multi_scaled_length(lpriv->weight, length);
    } else if (ucp_proto_rma_is_single_frag(mpriv, length)) {
        frag_size = length;
    } else {
        frag_size = ucs_div_round_up(length * mpriv->num_lanes *
                                     ucp_proto_rma_lane_arc(mpriv, lpriv),
                                     ucp_proto_rma_num_frags(mpriv, length) *
                                     ring_length);
    }

    return ucs_min(ucs_max(frag_size, 1), lpriv->max_frag);
}

static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_max_payload(ucp_request_t *req,
                          const ucp_proto_multi_lane_priv_t *lpriv)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;
    size_t remaining, frag_size;

    /* Path samples, and requests which do not rotate their start lane, split
     * the message by the lane positions */
    if (ucs_unlikely(req->send.ep->flags & UCP_EP_FLAG_PATH_DEGRADED) ||
        !mpriv->rma_rotate) {
        return ucp_proto_multi_max_payload(req, lpriv, 0);
    }

    remaining = req->send.state.dt_iter.length -
                req->send.state.dt_iter.offset;
    frag_size = ucp_proto_rma_frag_size(mpriv, lpriv,
                                        req->send.state.dt_iter.length);

    /* Fragments scaled by uneven lanes may not add up to the length, and a
     * short rest is sent with the last of them rather than on its own */
    if (remaining < (frag_size + (mpriv->min_chunk / 2))) {
        return ucs_min(remaining, lpriv->max_frag);
    }

    return frag_size;
}

/* Start on the lane which owns the endpoint's offset in the lane ring, so that
 * the lanes take requests in turn, in proportion to the parts of the ring they
 * own. A single fragment moves the offset by the smallest minimal chunk rather
 * than by its length, since a fragment longer than that chunk still occupies
 * one lane, and moving further would skip the next one. Several fragments
 * move it to the end of their last lane, so that the next request starts on
 * the following lane. A request shorter than UCP_PROTO_RMA_MIN_ROTATE_LENGTH,
 * an SGL request split on all lanes, or a request as long as the ring, which is
 * split over all lanes anyway, starts on the first lane, and keeps the
 * offset. */
static UCS_F_ALWAYS_INLINE void
ucp_proto_rma_start_lane(ucp_request_t *req,
                         const ucp_proto_multi_priv_t *mpriv)
{
    ucp_ep_ext_t *ep_ext      = req->send.ep->ext;
    size_t ring_length        = ucp_proto_rma_ring_length(mpriv);
    size_t offset             = ep_ext->rma_lane_offset;
    size_t length             = ucp_proto_rma_length(req);
    ucp_lane_index_t lane_idx = 0;
    ucp_lane_index_t last_idx;

    if ((length < UCP_PROTO_RMA_MIN_ROTATE_LENGTH) ||
        (length >= ring_length) || ucp_proto_rma_sgl_is_spread(req, mpriv)) {
        req->send.multi_lane_idx = 0;
        return;
    }

    /* The offset starts random, and protocols of other rings move it too */
    if (ucs_unlikely(offset >= ring_length)) {
        offset %= ring_length;
    }

    while (offset >= mpriv->lanes[lane_idx].min_end_offset) {
        ++lane_idx;
    }

    if (!ucp_proto_rma_is_single_frag(mpriv, length)) {
        last_idx = lane_idx + ucp_proto_rma_num_frags(mpriv, length) - 1;
        if (last_idx >= mpriv->num_lanes) {
            last_idx -= mpriv->num_lanes;
        }
        offset = mpriv->lanes[last_idx].min_end_offset;
    } else {
        offset += mpriv->min_chunk;
    }

    /* Every case above leaves the offset below twice the ring length */
    req->send.multi_lane_idx = lane_idx;
    ep_ext->rma_lane_offset  = (offset >= ring_length) ?
                               (offset - ring_length) : offset;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_multi_rma_init_func(ucp_request_t *req)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;

    if ((mpriv->num_lanes > 1) && mpriv->rma_rotate &&
        !(req->send.ep->flags & UCP_EP_FLAG_PATH_DEGRADED)) {
        ucp_proto_rma_start_lane(req, mpriv);
    }

    return ucp_ep_rma_handle_fence(req->send.ep, req, mpriv->lane_map);
}

/* Split the SGL by its total length, like a multi-lane contiguous message, or a
 * single SGL request of many elements on all lanes by their weights. The lanes
 * do not take the remainder below their minimal end offset, which would leave
 * the others idle. */
static UCS_F_ALWAYS_INLINE size_t
ucp_proto_rma_sgl_max_payload(const ucp_request_t *req,
                              const ucp_proto_multi_lane_priv_t *lpriv)
{
    const ucp_proto_multi_priv_t *mpriv = req->send.proto_config->priv;
    size_t length                       = req->send.rma.sgl.length;

    if (ucs_likely(!(req->send.ep->flags & UCP_EP_FLAG_PATH_DEGRADED))) {
        if ((length >= UCP_PROTO_RMA_MIN_ROTATE_LENGTH) &&
            ucp_proto_rma_sgl_is_spread(req, mpriv)) {
            return ucs_min(
                    ucs_max(ucp_proto_multi_scaled_length(lpriv->weight,
                                                          length), 1),
                    lpriv->max_frag);
        }

        if (mpriv->rma_rotate) {
            return ucp_proto_rma_frag_size(mpriv, lpriv, length);
        }
    }

    /* Path samples, and requests which do not rotate their start lane, split
     * the message by the lane positions */
    return ucp_proto_multi_lane_payload(lpriv, length, length,
                                        lpriv->max_frag);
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
    ucp_rsc_index_t md_index     = lpriv->super.md_index;
    ucp_mem_h *sgl_memhs         = dt_iter->type.sgl.memhs;
    ucp_rkey_h const *sgl_rkeys  = req->send.rma.sgl.rkeys;
    void *buffers[UCP_MAX_IOV];
    size_t lengths[UCP_MAX_IOV];
    uint64_t remote_addrs[UCP_MAX_IOV];
    size_t elem_indices[UCP_MAX_IOV];
    uct_mem_h uct_memhs[UCP_MAX_IOV];
    uct_rkey_t uct_rkeys[UCP_MAX_IOV];
    size_t frag_count, frag_index, elem_index;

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
            dt_iter, req->send.rma.sgl.remote_addrs, max_frag_count,
            ucp_proto_rma_sgl_max_payload(req, lpriv), min_frag, next_iter,
            buffers, lengths, remote_addrs, elem_indices);
    if (frag_count == 0) {
        return UCS_OK;
    }

    for (frag_index = 0; frag_index < frag_count; frag_index++) {
        elem_index            = elem_indices[frag_index];
        uct_memhs[frag_index] = (sgl_memhs != NULL) ?
                                ucp_datatype_iter_uct_memh(sgl_memhs[elem_index],
                                                           md_index) :
                                UCT_MEM_HANDLE_NULL;
        uct_rkeys[frag_index] = ucp_rkey_get_tl_rkey(sgl_rkeys[elem_index],
                                                     lpriv->super.rkey_index);
    }

    return post_func(req, lpriv, buffers, lengths, uct_memhs, remote_addrs,
                     uct_rkeys, frag_count);
}

/* Post the user arrays as a batch, or fall back to copying fragments */
static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rma_sgl_offload_send_func(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        size_t min_frag, ucp_datatype_iter_t *next_iter,
        ucp_proto_rma_sgl_post_func_t post_func)
{
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    ucp_rsc_index_t md_index     = lpriv->super.md_index;
    ucp_rsc_index_t rkey_index   = lpriv->super.rkey_index;
    size_t max_payload           = ucp_proto_rma_sgl_max_payload(req, lpriv);
    size_t max_frag_count        = ucs_min(lpriv->max_sgl_zcopy_count,
                                           UCP_MAX_IOV);
    ucp_mem_h *sgl_memhs         = dt_iter->type.sgl.memhs;
    ucp_rkey_h const *sgl_rkeys  = req->send.rma.sgl.rkeys;
    void *const *buffers         = dt_iter->type.sgl.buffers;
    const size_t *lengths        = dt_iter->type.sgl.lengths;
    const uint64_t *remote_addrs = req->send.rma.sgl.remote_addrs;
    size_t start_index           = dt_iter->offset;
    size_t max_elem_count        = ucs_min(lpriv->max_sgl_zcopy_count,
                                           dt_iter->length - start_index);
    size_t uct_rkeys_size;
    size_t uct_memhs_size;
    uct_rkey_t *uct_rkeys;
    uct_mem_h *uct_memhs;
    ucs_status_t status;
    size_t elem_count, idx, length, total_length;

    ucs_assert(max_payload > 0);
    ucs_assert(max_elem_count > 0);

    /* Silence compiler warning, in case of an early return below */
    next_iter->offset               = start_index;
    next_iter->type.sgl.frag_offset = dt_iter->type.sgl.frag_offset;

    /* The first element must be posted as a whole, otherwise it is fragmented */
    if (ucs_unlikely((dt_iter->type.sgl.frag_offset != 0) ||
                     (lengths[start_index] == 0) ||
                     (lengths[start_index] > max_payload))) {
        return ucp_proto_rma_sgl_offload_send_frags(req, lpriv, max_frag_count,
                                                    min_frag, next_iter,
                                                    post_func);
    }

    /* Stop at the lane payload, so that each lane sends its share of the
     * message */
    for (elem_count = 0, total_length = 0; elem_count < max_elem_count;
         elem_count++) {
        length = lengths[start_index + elem_count];
        if ((length == 0) || ((total_length + length) > max_payload)) {
            break;
        }

        ucs_assertv(length >= min_frag, "length=%zu min_frag=%zu", length,
                    min_frag);

        total_length += length;
    }

    /* A long batch is not redirected, to keep posting the user arrays without
     * copying them */
    if (ucs_unlikely((total_length < max_payload) &&
                     (elem_count < max_frag_count) &&
                     ((start_index + elem_count) < dt_iter->length))) {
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

    for (idx = 0; idx < elem_count; idx++) {
        uct_memhs[idx] = (sgl_memhs != NULL) ?
                         ucp_datatype_iter_uct_memh(sgl_memhs[start_index + idx],
                                                    md_index) :
                         UCT_MEM_HANDLE_NULL;
        uct_rkeys[idx] = ucp_rkey_get_tl_rkey(sgl_rkeys[start_index + idx],
                                              rkey_index);
    }

    next_iter->offset               = start_index + elem_count;
    next_iter->type.sgl.frag_offset = 0;

    status = post_func(req, lpriv, &buffers[start_index], &lengths[start_index],
                       uct_memhs, &remote_addrs[start_index], uct_rkeys,
                       elem_count);

    /* coverity[incorrect_free] */
    ucs_free_on_stack(uct_memhs, uct_memhs_size);
    /* coverity[incorrect_free] */
    ucs_free_on_stack(uct_rkeys, uct_rkeys_size);

    return status;
}

#endif
