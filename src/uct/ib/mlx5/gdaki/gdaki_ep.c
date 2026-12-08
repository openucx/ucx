/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gdaki_ep.h"

#include <ucs/async/async.h>
#include <ucs/type/serialize.h>
#include <uct/cuda/base/cuda_util.h>
#include <uct/ib/base/ib_verbs.h>
#include <uct/ib/mlx5/ib_mlx5.inl>
#include <uct/ib/mlx5/rc/rc_mlx5.h>

#include <gpunetio/common/doca_gpunetio_verbs_def.h>

#include <limits.h>

#define UCT_GDAKI_CQ_PAGE_OFFSET_SHIFT 6

void uct_rc_gdaki_calc_dev_ep_layout(size_t num_channels, size_t wq_len,
                                     size_t rx_cq_len, size_t *dev_ep_size_p,
                                     size_t *rx_cq_offset_p,
                                     uint64_t *pgsz_bitmap_p)
{
    uint64_t max_page_size;
    size_t wq_umem_offset;

    UCS_STATIC_ASSERT(sizeof(uct_rc_gdaki_dev_ep_t) == UCT_GDAKI_DEV_EP_SIZE);
    UCS_STATIC_ASSERT(sizeof(uct_rc_gdaki_dev_qp_t) == UCT_GDAKI_DEV_QP_SIZE);
    UCS_STATIC_ASSERT((ucs_offsetof(uct_rc_gdaki_dev_qp_t, rx_cq_dbrec) & 7) ==
                      0);

    wq_umem_offset = UCT_GDAKI_DEV_EP_SIZE +
                     (UCT_GDAKI_DEV_QP_SIZE * num_channels);
    wq_umem_offset  = uct_rc_gdaki_align_if_rx(wq_umem_offset, rx_cq_len);
    *rx_cq_offset_p = wq_umem_offset + wq_len * num_channels;
    *dev_ep_size_p  = uct_rc_gdaki_align_if_rx(*rx_cq_offset_p +
                                                       rx_cq_len * num_channels,
                                               rx_cq_len);
    max_page_size  = ucs_min(UCT_GDAKI_DEV_EP_SIZE, UCT_GDAKI_DEV_QP_SIZE)
                     << UCT_GDAKI_CQ_PAGE_OFFSET_SHIFT;
    *pgsz_bitmap_p = (max_page_size << 1) - 1;
}

static ucs_status_t
uct_rc_gdaki_ep_init_channels_pooled(uct_rc_gdaki_iface_t *iface,
                                     uct_rc_gdaki_ep_t *ep)
{
    ep->channel_block = ucs_mpool_get(&iface->channel_pool);

    if (ep->channel_block == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE void
uct_rc_gdaki_ep_reset_channels(uct_rc_gdaki_ep_t *ep)
{
    ep->mem.umem      = NULL;
    ep->mem.gpu_mem   = NULL;
    ep->channel_block = NULL;
}

static ucs_status_t uct_rc_gdaki_read_rx_cq(void *dst, CUdeviceptr src,
                                            size_t length, CUstream stream)
{
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuMemcpyDtoHAsync(dst, src, length, stream));
    if (status == UCS_OK) {
        status = UCT_CUDADRV_FUNC_LOG_ERR(cuStreamSynchronize(stream));
    }
    return status;
}

static ucs_status_t uct_rc_gdaki_drain_rx_cq(uct_ib_mlx5_cq_t *cq,
                                             uct_rc_gdaki_dev_qp_t *dev_qp,
                                             CUstream stream)
{
    const unsigned depth = cq->cq_length_mask + 1;
    CUdeviceptr cq_dbrec =
            (CUdeviceptr)&dev_qp->rx_cq_dbrec[UCT_IB_MLX5_CQ_SET_CI];
    struct mlx5_cqe64 cqes[16];
    uint32_t dbrec;
    unsigned ci, end, count, batch_index;
    ucs_status_t status;

    status = uct_rc_gdaki_read_rx_cq(&dbrec, cq_dbrec, sizeof(dbrec), stream);
    if (status != UCS_OK) {
        return status;
    }

    /* The QP has stopped. Every software-owned CQE after the last published
     * CI belongs to the old endpoint, including completions it never polled. */
    ci  = ntohl(dbrec);
    end = ci + depth;
    while (ci < end) {
        count  = ucs_min(end - ci, depth - (ci & cq->cq_length_mask));
        count  = ucs_min(count, ucs_static_array_size(cqes));
        status = uct_rc_gdaki_read_rx_cq(cqes,
                                         (CUdeviceptr)uct_ib_mlx5_get_cqe(cq,
                                                                          ci),
                                         count * sizeof(cqes[0]), stream);
        if (status != UCS_OK) {
            return status;
        }
        for (batch_index = 0; batch_index < count; ++batch_index, ++ci) {
            if (uct_ib_mlx5_cqe_is_hw_owned(cq, &cqes[batch_index], ci, 0)) {
                goto out_publish;
            }
        }
    }

out_publish:
    cq->cq_ci = ci & UCS_MASK(24);
    dbrec     = htonl(cq->cq_ci);
    status    = UCT_CUDADRV_FUNC_LOG_ERR(
            cuMemsetD32Async(cq_dbrec, dbrec, 1, stream));
    if (status == UCS_OK) {
        /* The reset RQ starts at WQE zero. Clear its old credits before reuse. */
        status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuMemsetD32Async((CUdeviceptr)&dev_qp->qp_dbrec[MLX5_RCV_DBR],
                                 0, 1, stream));
    }

    return status;
}

static void
uct_rc_gdaki_channel_block_drain_rx_cqs(uct_rc_gdaki_iface_t *iface,
                                        uct_rc_gdaki_channel_block_t *block)
{
    uct_rc_gdaki_dev_ep_t *dev_ep = (uct_rc_gdaki_dev_ep_t*)block->gpu_ptr;
    ucs_status_t status;
    unsigned channel_index;
    CUstream stream;

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(iface->cuda.ctx));
    if (status != UCS_OK) {
        ucs_fatal("failed to enter CUDA context for gdaki RX CQ cleanup");
    }
    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    if (status != UCS_OK) {
        ucs_fatal("failed to create gdaki RX CQ cleanup stream");
    }
    for (channel_index = 0; channel_index < iface->num_channels;
         ++channel_index) {
        status = uct_rc_gdaki_drain_rx_cq(&block->channels[channel_index].rx_cq,
                                          &dev_ep->qps[channel_index], stream);
        if (status != UCS_OK) {
            ucs_fatal("failed to drain gdaki RX CQ on channel %u",
                      channel_index);
        }
    }
    status = UCT_CUDADRV_FUNC_LOG_ERR(cuStreamSynchronize(stream));
    if (status != UCS_OK) {
        ucs_fatal("failed to synchronize gdaki RX doorbells");
    }
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuStreamDestroy(stream));
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
}

static void uct_rc_gdaki_cleanup_channels_pooled(uct_rc_gdaki_iface_t *iface,
                                                 uct_rc_gdaki_ep_t *ep)
{
    if (ep->channel_block == NULL) {
        return;
    }

    uct_rc_gdaki_channel_block_reset_qps(iface, ep->channel_block);
    if (iface->super.super.config.rx_qp_len != 0) {
        uct_rc_gdaki_channel_block_drain_rx_cqs(iface, ep->channel_block);
    }
    ucs_mpool_put(ep->channel_block);
    uct_rc_gdaki_ep_reset_channels(ep);
}

static ucs_status_t
uct_rc_gdaki_ep_init_channels_direct(uct_rc_gdaki_iface_t *iface,
                                     uct_rc_gdaki_ep_t *ep)
{
    uct_ib_mlx5_qp_attr_t qp_attr = {};
    size_t channel_block_size     = sizeof(uct_rc_gdaki_channel_block_t) +
                                    (iface->num_channels *
                                     sizeof(uct_rc_gdaki_channel_t));
    uint64_t pgsz_bitmap;
    size_t dev_ep_size, rx_cq_offset;
    ucs_status_t status;

    uct_rc_iface_fill_attr(&iface->super.super, &qp_attr.super,
                           iface->super.super.config.tx_qp_len,
                           iface->super.super.config.rx_qp_len, NULL);
    uct_ib_mlx5_wq_calc_sizes(&qp_attr);
    uct_rc_gdaki_calc_dev_ep_layout(iface->num_channels, qp_attr.len,
                                    uct_rc_gdaki_rx_cq_size(iface),
                                    &dev_ep_size, &rx_cq_offset, &pgsz_bitmap);

    ep->channel_block = ucs_calloc(1, channel_block_size, "gdaki channels");
    if (ep->channel_block == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    status = uct_rc_gdaki_init_umem(iface, pgsz_bitmap, dev_ep_size,
                                    dev_ep_size, rx_cq_offset, &ep->mem);
    if (status != UCS_OK) {
        goto err_block;
    }

    ep->channel_block->gpu_ptr = (uintptr_t)ep->mem.gpu_mem;

    status = uct_rc_gdaki_init_channel_chunk(iface, &ep->mem, dev_ep_size, NULL,
                                             ep->channel_block, 1,
                                             rx_cq_offset);
    if (status != UCS_OK) {
        goto err_umem;
    }

    return UCS_OK;

err_umem:
    mlx5dv_devx_umem_dereg(ep->mem.umem);
    uct_cuda_mem_free(&ep->mem.gpu_raw);
err_block:
    ucs_free(ep->channel_block);
    uct_rc_gdaki_ep_reset_channels(ep);
    return status;
}

static void uct_rc_gdaki_cleanup_channels_direct(uct_rc_gdaki_iface_t *iface,
                                                 uct_rc_gdaki_ep_t *ep)
{
    if (ep->channel_block == NULL) {
        return;
    }

    uct_rc_gdaki_chunk_channels_destroy(iface, NULL, ep->channel_block, 1, 1,
                                        iface->num_channels - 1);
    mlx5dv_devx_umem_dereg(ep->mem.umem);
    uct_cuda_mem_free(&ep->mem.gpu_raw);
    ucs_free(ep->channel_block);
    uct_rc_gdaki_ep_reset_channels(ep);
}

static ucs_status_t uct_rc_gdaki_ep_init_channels(uct_rc_gdaki_iface_t *iface,
                                                  uct_rc_gdaki_ep_t *ep)
{
    if (iface->ep_alloc_mode == UCT_RC_GDAKI_EP_ALLOC_MODE_POOL) {
        return uct_rc_gdaki_ep_init_channels_pooled(iface, ep);
    }

    return uct_rc_gdaki_ep_init_channels_direct(iface, ep);
}

static void uct_rc_gdaki_ep_cleanup_channels(uct_rc_gdaki_iface_t *iface,
                                             uct_rc_gdaki_ep_t *ep)
{
    if (iface->ep_alloc_mode == UCT_RC_GDAKI_EP_ALLOC_MODE_POOL) {
        uct_rc_gdaki_cleanup_channels_pooled(iface, ep);
        return;
    }

    uct_rc_gdaki_cleanup_channels_direct(iface, ep);
}

static ucs_status_t
uct_rc_gdaki_channel_query_state(uct_rc_gdaki_channel_t *channel,
                                 unsigned *state_p)
{
    char in[UCT_IB_MLX5DV_ST_SZ_BYTES(query_qp_in)]   = {};
    char out[UCT_IB_MLX5DV_ST_SZ_BYTES(query_qp_out)] = {};
    ucs_status_t status;

    status = uct_ib_mlx5_devx_query_qp(&channel->qp.super, in, sizeof(in), out,
                                       sizeof(out));
    if (status != UCS_OK) {
        return status;
    }

    *state_p = UCT_IB_MLX5DV_GET(query_qp_out, out, qpc.state);
    return UCS_OK;
}

/*
 * Status of the error of a failed channel QP. The cause is read from the QP
 * context extension, since in the collapsed CQ the flush completions of the
 * following WQEs replace the error completion.
 */
static ucs_status_t uct_rc_gdaki_channel_err_status(uct_rc_gdaki_iface_t *iface,
                                                    uct_rc_gdaki_ep_t *ep,
                                                    unsigned ch,
                                                    ucs_string_buffer_t *strb)
{
    const uct_ib_mlx5_md_t *md      = uct_ib_mlx5_iface_md(
            &iface->super.super.super);
    uct_rc_gdaki_channel_t *channel = &ep->channel_block->channels[ch];
    char in[UCT_IB_MLX5DV_ST_SZ_BYTES(query_qp_in)]   = {};
    char out[UCT_IB_MLX5DV_ST_SZ_BYTES(query_qp_out)] = {};
    ucs_status_t status;
    uint8_t syndrome;

    ucs_string_buffer_appendf(strb, "channel %u qp 0x%x failed", ch,
                              channel->qp.super.qp_num);

    if (!(md->flags & UCT_IB_MLX5_MD_FLAG_QP_ERROR_SYNDROME)) {
        ucs_string_buffer_appendf(strb, ", the device does not report the "
                                        "error syndrome");
        return UCS_ERR_ENDPOINT_TIMEOUT;
    }

    UCT_IB_MLX5DV_SET(query_qp_in, in, qpc_ext, 1);
    status = uct_ib_mlx5_devx_query_qp(&channel->qp.super, in, sizeof(in), out,
                                       sizeof(out));
    if (status != UCS_OK) {
        return status;
    }

    syndrome = UCT_IB_MLX5DV_GET(query_qp_out, out,
                                 qpc_data_extension.error_syndrome.syndrome);
    ucs_string_buffer_appendf(
            strb,
            ", syndrome 0x%x vendor syndrome 0x%x hw syndrome 0x%x "
            "type %u",
            syndrome,
            UCT_IB_MLX5DV_GET(
                    query_qp_out, out,
                    qpc_data_extension.error_syndrome.vendor_error_syndrome),
            UCT_IB_MLX5DV_GET(
                    query_qp_out, out,
                    qpc_data_extension.error_syndrome.hw_error_syndrome),
            UCT_IB_MLX5DV_GET(
                    query_qp_out, out,
                    qpc_data_extension.error_syndrome.hw_syndrome_type));

    switch (syndrome) {
    case MLX5_CQE_SYNDROME_TRANSPORT_RETRY_EXC_ERR:
    case MLX5_CQE_SYNDROME_RNR_RETRY_EXC_ERR:
        return UCS_ERR_ENDPOINT_TIMEOUT;
    case MLX5_CQE_SYNDROME_WR_FLUSH_ERR:
        return UCS_ERR_CANCELED;
    default:
        return UCS_ERR_IO_ERROR;
    }
}

/* Status of the channels whose CQ had an error event since it was armed */
static ucs_status_t uct_rc_gdaki_ep_err_status(uct_rc_gdaki_iface_t *iface,
                                               uct_rc_gdaki_ep_t *ep,
                                               ucs_string_buffer_t *strb)
{
    const unsigned n = iface->num_channels;
    uct_rc_gdaki_channel_t *channel;
    ucs_status_t status;
    unsigned ch, state;

    for (ch = 0; ch < n; ++ch) {
        channel = &ep->channel_block->channels[ch];
        if (channel->cq_arm_sn == channel->cq.cq_sn) {
            continue;
        }

        status = uct_rc_gdaki_channel_query_state(channel, &state);
        if (status != UCS_OK) {
            return status;
        }

        if (state == UCT_IB_MLX5_QPC_STATE_ERR) {
            return uct_rc_gdaki_channel_err_status(iface, ep, ch, strb);
        }
    }

    return UCS_OK;
}

static void uct_rc_gdaki_channel_arm_cq(uct_rc_gdaki_channel_t *channel)
{
    channel->cq_arm_sn = channel->cq.cq_sn;
    uct_ib_mlx5dv_arm_cq(&channel->cq, 1);
}

static void uct_rc_gdaki_ep_rearm_cqs(const uct_rc_gdaki_iface_t *iface,
                                      uct_rc_gdaki_ep_t *ep)
{
    const unsigned n = iface->num_channels;
    uct_rc_gdaki_channel_t *channel;
    unsigned i;

    for (i = 0; i < n; ++i) {
        channel = &ep->channel_block->channels[i];
        if (channel->cq_arm_sn == channel->cq.cq_sn) {
            continue;
        }

        ucs_debug("ep %p: re-arming cq 0x%x, since an error event of a "
                  "previous endpoint was delivered after the cq was armed",
                  ep, channel->cq.cq_num);
        uct_rc_gdaki_channel_arm_cq(channel);
    }
}

/* Report a device QP error from the progress context, where the iface error
 * handler can be called without UCT_CB_FLAG_ASYNC */
unsigned uct_rc_gdaki_ep_err_progress(void *arg)
{
    uct_rc_gdaki_ep_t *ep           = arg;
    uct_ep_h tl_ep                  = &ep->super.super;
    uct_iface_h tl_iface            = tl_ep->iface;
    uct_rc_gdaki_iface_t *iface     = ucs_derived_of(tl_iface,
                                                     uct_rc_gdaki_iface_t);
    uct_base_iface_t *base_iface    = &iface->super.super.super.super;
    const uct_priv_worker_t *worker = base_iface->worker;
    UCS_STRING_BUFFER_ONSTACK(strb, 128);
    ucs_status_t status, handler_status;
    ucs_log_level_t log_level;

    /* An error event which arrives meanwhile is handled after the reset */
    UCS_ASYNC_BLOCK(worker->async);
    status = uct_rc_gdaki_ep_err_status(iface, ep, &strb);
    if (status == UCS_OK) {
        ucs_debug("ep %p: ignoring an error event of a previous endpoint of "
                  "its channels",
                  ep);
        ep->error_scheduled = 0;
        uct_rc_gdaki_ep_rearm_cqs(iface, ep);
    }
    UCS_ASYNC_UNBLOCK(worker->async);

    if (status == UCS_OK) {
        return 0;
    }

    (void)uct_rc_gdaki_ep_invalidate(tl_ep, NULL);

    handler_status = uct_iface_handle_ep_err(tl_iface, tl_ep, status);
    if ((handler_status == UCS_OK) && (status == UCS_ERR_CANCELED)) {
        /* The endpoint was invalidated by its user */
        log_level = UCS_LOG_LEVEL_DEBUG;
    } else {
        log_level = uct_base_iface_failure_log_level(base_iface, handler_status,
                                                     status);
    }

    ucs_log(log_level, "ep %p on " UCT_IB_IFACE_FMT ": %s: %s", ep,
            UCT_IB_IFACE_ARG(&iface->super.super.super),
            ucs_string_buffer_cstr(&strb), ucs_status_string(status));
    return 1;
}

static UCS_CLASS_INIT_FUNC(uct_rc_gdaki_ep_t, const uct_ep_params_t *params)
{
    uct_rc_gdaki_iface_t *iface  = ucs_derived_of(params->iface,
                                                  uct_rc_gdaki_iface_t);
    uct_base_iface_t *base_iface = &iface->super.super.super.super;
    ucs_status_t status;

    status = uct_rc_gdaki_iface_cuda_ctx_init(iface);
    if (status != UCS_OK) {
        return status;
    }

    UCS_CLASS_CALL_SUPER_INIT(uct_base_ep_t, base_iface);

    self->dev_ep_init     = 0;
    self->error_scheduled = 0;
    uct_rc_gdaki_ep_reset_channels(self);

    status = uct_rc_gdaki_ep_init_channels(iface, self);
    if (status != UCS_OK) {
        return status;
    }

    UCS_ASYNC_BLOCK(base_iface->worker->async);
    self->channel_block->ep = self;
    UCS_ASYNC_UNBLOCK(base_iface->worker->async);
    return UCS_OK;
}

static int
uct_rc_gdaki_ep_err_progress_filter(const ucs_callbackq_elem_t *elem, void *arg)
{
    return (elem->cb == uct_rc_gdaki_ep_err_progress) && (elem->arg == arg);
}

static UCS_CLASS_CLEANUP_FUNC(uct_rc_gdaki_ep_t)
{
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(self->super.super.iface,
                                                 uct_rc_gdaki_iface_t);
    uct_priv_worker_t *worker   = iface->super.super.super.super.worker;

    /* No error event can reach this endpoint anymore */
    UCS_ASYNC_BLOCK(worker->async);
    self->channel_block->ep = NULL;
    ucs_callbackq_remove_oneshot(&worker->super.progress_q, self,
                                 uct_rc_gdaki_ep_err_progress_filter, self);
    UCS_ASYNC_UNBLOCK(worker->async);

    uct_rc_gdaki_ep_cleanup_channels(iface, self);
}

UCS_CLASS_DEFINE(uct_rc_gdaki_ep_t, uct_base_ep_t);
UCS_CLASS_DEFINE_NEW_FUNC(uct_rc_gdaki_ep_t, uct_ep_t, const uct_ep_params_t*);
UCS_CLASS_DEFINE_DELETE_FUNC(uct_rc_gdaki_ep_t, uct_ep_t);

ucs_status_t uct_rc_gdaki_ep_get_address(uct_ep_h tl_ep, uct_ep_addr_t *addr)
{
    uct_rc_gdaki_ep_t *ep       = ucs_derived_of(tl_ep, uct_rc_gdaki_ep_t);
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(tl_ep->iface,
                                                 uct_rc_gdaki_iface_t);
    void *rc_addr               = (void*)addr;
    unsigned i;

    for (i = 0; i < iface->num_channels; i++) {
        uct_ib_pack_uint24(*ucs_serialize_next(&rc_addr, uct_ib_uint24_t),
                           ep->channel_block->channels[i].qp.super.qp_num);
    }
    return UCS_OK;
}

static void uct_rc_gdaki_ep_arm_err_events(uct_rc_gdaki_iface_t *iface,
                                           uct_rc_gdaki_ep_t *ep)
{
    ucs_async_context_t *async = iface->super.super.super.super.worker->async;
    const unsigned n           = iface->num_channels;
    unsigned i;

    UCS_ASYNC_BLOCK(async);
    ucs_debug("ep %p: handling pending error events of a previous endpoint of "
              "the channels, to advance the cq arm sequence numbers",
              ep);
    uct_rc_gdaki_iface_handle_err_events(iface);
    for (i = 0; i < n; ++i) {
        uct_rc_gdaki_channel_arm_cq(&ep->channel_block->channels[i]);
    }
    UCS_ASYNC_UNBLOCK(async);
}

ucs_status_t
uct_rc_gdaki_ep_connect_to_ep_v2(uct_ep_h tl_ep,
                                 const uct_device_addr_t *device_addr,
                                 const uct_ep_addr_t *ep_addr,
                                 const uct_ep_connect_to_ep_params_t *params)
{
    uct_rc_gdaki_ep_t *ep       = ucs_derived_of(tl_ep, uct_rc_gdaki_ep_t);
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(tl_ep->iface,
                                                 uct_rc_gdaki_iface_t);
    uct_rc_gdaki_channel_t *channels = ep->channel_block->channels;
    const uct_ib_address_t *ib_addr  = (void*)device_addr;
    uint8_t path_index               = 0;
    struct ibv_ah_attr ah_attr;
    enum ibv_mtu path_mtu;
    uint32_t dest_qp_num;
    ucs_status_t status;
    unsigned i;

    status = uct_ib_iface_fill_ah_attr_from_addr(&iface->super.super.super,
                                                 ib_addr, path_index, &ah_attr,
                                                 &path_mtu);
    if (status != UCS_OK) {
        return status;
    }

    ucs_assert(path_mtu != UCT_IB_ADDRESS_INVALID_PATH_MTU);

    for (i = 0; i < iface->num_channels; i++) {
        dest_qp_num = uct_ib_unpack_uint24(
                *ucs_serialize_next(&ep_addr, uct_ib_uint24_t));
        status      = uct_rc_mlx5_iface_common_devx_connect_qp(
                &iface->super, &channels[i].qp.super, dest_qp_num, &ah_attr,
                path_mtu, path_index, iface->super.super.config.max_rd_atomic);
        if (status != UCS_OK) {
            return status;
        }
    }

    uct_rc_gdaki_ep_arm_err_events(iface, ep);
    return UCS_OK;
}

/*
 * Move the channel QPs to the error state. The device operations posted after
 * it fail, and their error completions report the endpoint error.
 */
ucs_status_t
uct_rc_gdaki_ep_invalidate(uct_ep_h tl_ep,
                           const uct_ep_invalidate_params_t *params)
{
    uct_rc_gdaki_ep_t *ep       = ucs_derived_of(tl_ep, uct_rc_gdaki_ep_t);
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(tl_ep->iface,
                                                 uct_rc_gdaki_iface_t);
    const unsigned n            = iface->num_channels;
    ucs_status_t status;
    unsigned i;

    ucs_debug("ep %p: moving the qps of %u channels to the error state", ep, n);
    for (i = 0; i < n; ++i) {
        status = uct_ib_mlx5_modify_qp_state(
                &iface->super.super.super,
                &ep->channel_block->channels[i].qp.super, IBV_QPS_ERR);
        if (status != UCS_OK) {
            return status;
        }
    }

    return UCS_OK;
}

int uct_rc_gdaki_ep_is_connected(uct_ep_h tl_ep,
                                 const uct_ep_is_connected_params_t *params)
{
    uct_rc_gdaki_ep_t *ep       = ucs_derived_of(tl_ep, uct_rc_gdaki_ep_t);
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(ep->super.super.iface,
                                                 uct_rc_gdaki_iface_t);
    uint32_t addr_qp            = 0;
    uct_rc_mlx5_base_ep_address_t *rc_addr;
    ucs_status_t status;
    struct ibv_ah_attr ah_attr;
    uint32_t qp_num;
    union ibv_gid *rgid;
    const uct_ib_address_t *ib_addr;

    UCT_EP_IS_CONNECTED_CHECK_DEV_ADDR(params);

    status = uct_ib_mlx5_query_qp_peer_info(
            &iface->super.super.super, &ep->channel_block->channels[0].qp.super,
            &ah_attr, &qp_num);
    if (status != UCS_OK) {
        return 0;
    }

    /* TODO unite code with uct_rc_mlx5_base_ep_is_connected */
    if (params->field_mask & UCT_EP_IS_CONNECTED_FIELD_EP_ADDR) {
        rc_addr = (uct_rc_mlx5_base_ep_address_t*)params->ep_addr;
        addr_qp = uct_ib_unpack_uint24(rc_addr->qp_num);
    }

    if ((addr_qp != 0) && (qp_num != addr_qp)) {
        return 0;
    }

    rgid    = (ah_attr.is_global) ? &ah_attr.grh.dgid : NULL;
    ib_addr = (const uct_ib_address_t*)params->device_addr;
    return uct_ib_iface_is_same_device(ib_addr, ah_attr.dlid, rgid);
}

ucs_status_t
uct_rc_gdaki_ep_get_device_ep(uct_ep_h tl_ep, uct_device_ep_h *device_ep_p)
{
    uct_rc_gdaki_ep_t *ep       = ucs_derived_of(tl_ep, uct_rc_gdaki_ep_t);
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(ep->super.super.iface,
                                                 uct_rc_gdaki_iface_t);
    uct_rc_gdaki_dev_ep_t *dev_ep;
    uct_rc_gdaki_channel_t *channel;
    ucs_status_t status;
    CUdeviceptr sq_db;
    struct mlx5_wqe_data_seg *rq_wqes = NULL;
    unsigned i, j;
    size_t dev_ep_host_size, rq_bytes, rx_cq_bytes;
    uintptr_t wq_base;
    unsigned sq_wqe_num, rq_wqe_num;

    pthread_mutex_lock(&iface->ep_init_lock);

    if (!ep->dev_ep_init) {
        status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(iface->cuda.ctx));
        if (status != UCS_OK) {
            goto out_unlock;
        }

        sq_wqe_num       = uct_ib_mlx5_devx_sq_length(
                iface->super.super.config.tx_qp_len);
        rq_wqe_num       = uct_ib_mlx5_devx_rq_length(
                iface->super.super.config.rx_qp_len);
        dev_ep_host_size = UCT_GDAKI_DEV_EP_SIZE +
                           iface->num_channels * UCT_GDAKI_DEV_QP_SIZE;
        dev_ep           = ucs_calloc(1, dev_ep_host_size, "dev_ep");
        if (dev_ep == NULL) {
            ucs_error("failed to allocate dev_ep on host buffer size=%zu ep=%p "
                      "iface=%p",
                      dev_ep_host_size, ep, iface);
            status = UCS_ERR_NO_MEMORY;
            goto out_ctx;
        }

        rq_bytes    = rq_wqe_num * sizeof(*rq_wqes);
        rx_cq_bytes = uct_rc_gdaki_rx_cq_size(iface);
        if (rq_wqe_num != 0) {
            const uint32_t invalid_lkey = htonl(MLX5_INVALID_LKEY);

            rq_wqes = ucs_calloc(rq_wqe_num, sizeof(*rq_wqes), "gdaki rq");
            if (rq_wqes == NULL) {
                status = UCS_ERR_NO_MEMORY;
                goto out_free;
            }
            /* A zero-SGE receive is represented by the invalid-lkey terminator.
             * RDMA WRITE_WITH_IMM uses the RQ only for notification, not payload. */
            for (j = 0; j < rq_wqe_num; ++j) {
                rq_wqes[j].lkey = invalid_lkey;
            }
        }

        dev_ep->atomic_va    = iface->atomic_buff;
        dev_ep->atomic_lkey  = htonl(iface->atomic_mr->lkey);
        dev_ep->sq_wqe_num   = sq_wqe_num;
        dev_ep->sq_fc_mask   = (dev_ep->sq_wqe_num >> 1) - 1;
        dev_ep->channel_mask = iface->num_channels - 1;
        dev_ep->rq_wqe_num   = rq_wqe_num;
        dev_ep->wq_stride    = sq_wqe_num * MLX5_SEND_WQE_BB + rq_bytes;
        wq_base              = ep->channel_block->gpu_ptr + dev_ep_host_size;
        wq_base              = uct_rc_gdaki_align_if_rx(wq_base, rx_cq_bytes);
        dev_ep->sq_wqe_daddr = (uint8_t*)(wq_base + rq_bytes);

        sq_db = iface->uar_wrap->device_ptr;
        for (i = 0; i < iface->num_channels; ++i) {
            channel = &ep->channel_block->channels[i];
            ucs_assert(channel->qp.reg == &iface->uar_wrap->uar->super);
            if (rq_wqe_num != 0) {
                status = UCT_CUDADRV_FUNC_LOG_ERR(cuMemcpyHtoD(
                        (CUdeviceptr)(wq_base + i * dev_ep->wq_stride), rq_wqes,
                        rq_bytes));
                if (status != UCS_OK) {
                    goto out_free;
                }
                dev_ep->qps[i].rx_cq_daddr    = channel->rx_cq.cq_buf;
                dev_ep->qps[i].cq_reuse_start = channel->rx_cq.cq_ci;
                dev_ep->qps[i].rx_cq_dbrec[UCT_IB_MLX5_CQ_SET_CI] = htonl(
                        channel->rx_cq.cq_ci);
                /* This synchronous copy publishes the initially prepared RQ
                 * entries after QP setup, and works with an already-RTS QP. */
                dev_ep->qps[i].qp_dbrec[MLX5_RCV_DBR] = htonl(rq_wqe_num);
            }

            dev_ep->qps[i].sq_db  = (uint64_t*)sq_db;
            dev_ep->qps[i].sq_num = channel->qp.super.qp_num;
            dev_ep->qps[i].qpn_ds = htonl(channel->qp.super.qp_num
                                          << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT);
            memset(&dev_ep->qps[i].cq_buff, 0xff, 64);
        }

        status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuMemcpyHtoD((CUdeviceptr)ep->channel_block->gpu_ptr, dev_ep,
                             dev_ep_host_size));
        if (status != UCS_OK) {
            goto out_free;
        }

        ucs_free(rq_wqes);
        ucs_free(dev_ep);
        (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));

        ep->dev_ep_init = 1;
    }

    *device_ep_p = &((uct_rc_gdaki_dev_ep_t*)ep->channel_block->gpu_ptr)->super;
    pthread_mutex_unlock(&iface->ep_init_lock);
    return UCS_OK;

out_free:
    ucs_free(rq_wqes);
    ucs_free(dev_ep);
out_ctx:
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
out_unlock:
    pthread_mutex_unlock(&iface->ep_init_lock);
    return status;
}
