/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gdaki_channel.h"

#include "gdaki_cuda.h"

#include <ucs/sys/sys.h>
#include <uct/cuda/base/cuda_ctx.h>
#include <uct/cuda/base/cuda_util.h>
#include <uct/cuda/cuda_copy/cuda_copy_md.h>
#include <uct/ib/base/ib_verbs.h>
#include <uct/ib/mlx5/ib_mlx5.h>

size_t uct_rc_gdaki_rx_cq_size(const uct_rc_gdaki_iface_t *iface)
{
    return uct_ib_mlx5_devx_rq_length(iface->super.super.config.rx_qp_len) *
           sizeof(struct mlx5_cqe64);
}

size_t uct_rc_gdaki_align_if_rx(size_t value, size_t rx_cq_len)
{
    return (rx_cq_len != 0) ? ucs_align_up_pow2(value, ucs_get_page_size()) :
                              value;
}

static ucs_status_t uct_rc_gdaki_alloc(size_t size, size_t align,
                                       size_t *granularity_p,
                                       uct_cuda_mem_t *cuda_mem, void **buf_p)
{
    unsigned int flag = 1;
    ucs_status_t status;
    void *buf;

    status = uct_gdaki_cuda_mem_alloc(size + align - 1, granularity_p,
                                      cuda_mem);
    if (status != UCS_OK) {
        return status;
    }

    buf = (void*)ucs_align_up_pow2_ptr(cuda_mem->ptr, align);

    if (!cuda_mem->is_vmm) {
        status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuPointerSetAttribute(&flag, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                      (CUdeviceptr)buf));
        if (status != UCS_OK) {
            goto err;
        }
    }

    *buf_p = buf;
    return UCS_OK;

err:
    uct_cuda_mem_free(cuda_mem);
    return status;
}

static struct mlx5dv_devx_umem *
uct_rc_gdaki_umem_reg(const uct_ib_md_t *md, struct ibv_context *ibv_context,
                      void *address, size_t length, uint64_t pgsz_bitmap)
{
#if HAVE_DECL_MLX5DV_UMEM_MASK_DMABUF
    struct mlx5dv_devx_umem_in umem_in = {};
    uct_cuda_copy_md_dmabuf_t dmabuf   = {
        .fd     = UCT_DMABUF_FD_INVALID,
        .offset = 0
    };
    struct mlx5dv_devx_umem *umem;

    umem_in.size        = length;
    umem_in.access      = IBV_ACCESS_LOCAL_WRITE;
    umem_in.pgsz_bitmap = pgsz_bitmap;

    if (uct_gdaki_get_driver_features(md) & UCT_GDAKI_DMABUF_UMEM) {
        dmabuf = uct_cuda_copy_md_get_dmabuf(address, length,
                                             UCS_SYS_DEVICE_ID_UNKNOWN);
    }

    if (dmabuf.fd == UCT_DMABUF_FD_INVALID) {
        umem_in.addr = address;
    } else {
        umem_in.comp_mask = MLX5DV_UMEM_MASK_DMABUF;
        umem_in.dmabuf_fd = dmabuf.fd;
        umem_in.addr      = (void*)(uintptr_t)dmabuf.offset;
    }

    umem = mlx5dv_devx_umem_reg_ex(ibv_context, &umem_in);
    if (dmabuf.fd != UCT_DMABUF_FD_INVALID) {
        ucs_close_fd(&dmabuf.fd);
    }

    return umem;
#else
    return mlx5dv_devx_umem_reg(ibv_context, address, length,
                                IBV_ACCESS_LOCAL_WRITE);
#endif
}

ucs_status_t uct_rc_gdaki_init_umem(uct_rc_gdaki_iface_t *iface,
                                    uint64_t pgsz_bitmap, size_t mem_size,
                                    size_t dev_ep_size, size_t rx_cq_offset,
                                    uct_rc_gdaki_channel_block_mem_t *mem)
{
    uct_ib_md_t *md = ucs_derived_of(iface->super.super.super.super.md,
                                     uct_ib_md_t);
    size_t num_elems = mem_size / dev_ep_size;
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(iface->cuda.ctx));
    if (status != UCS_OK) {
        return status;
    }

    status = uct_rc_gdaki_alloc(mem_size, ucs_get_page_size(),
                                &iface->cuda.alloc_granularity, &mem->gpu_raw,
                                &mem->gpu_mem);
    if (status != UCS_OK) {
        goto out_ctx;
    }

    if (iface->super.super.config.rx_qp_len != 0) {
        /* Initialize doorbell records before creating CQs and QPs. */
        status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuMemsetD2D8((CUdeviceptr)mem->gpu_mem, dev_ep_size, 0,
                             UCT_GDAKI_DEV_EP_SIZE +
                                     iface->num_channels *
                                             UCT_GDAKI_DEV_QP_SIZE,
                             num_elems));
        if (status == UCS_OK) {
            /* Mark the fresh RX CQ entries as hardware-owned. */
            status = UCT_CUDADRV_FUNC_LOG_ERR(cuMemsetD2D8(
                    (CUdeviceptr)mem->gpu_mem + rx_cq_offset, dev_ep_size, 0xff,
                    iface->num_channels * uct_rc_gdaki_rx_cq_size(iface),
                    num_elems));
        }
        if (status != UCS_OK) {
            goto err_umem;
        }
    }

    mem->umem = uct_rc_gdaki_umem_reg(md, md->dev.ibv_context, mem->gpu_mem,
                                      mem_size, pgsz_bitmap);
    if (mem->umem == NULL) {
        uct_ib_check_memlock_limit_msg(md->dev.ibv_context, UCS_LOG_LEVEL_ERROR,
                                       "mlx5dv_devx_umem_reg(ptr=%p size=%zu)",
                                       mem->gpu_mem, mem_size);
        status = UCS_ERR_NO_MEMORY;
        goto err_umem;
    }

    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
    return UCS_OK;

err_umem:
    uct_cuda_mem_free(&mem->gpu_raw);
    mem->gpu_mem = NULL;
out_ctx:
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
    return status;
}

static uct_rc_gdaki_channel_block_t *
uct_rc_gdaki_channel_block(uct_rc_gdaki_iface_t *iface, ucs_mpool_t *mp,
                           void *elems, unsigned ep_index)
{
    if (iface->ep_alloc_mode == UCT_RC_GDAKI_EP_ALLOC_MODE_POOL) {
        return ucs_mpool_chunk_obj(mp, elems, ep_index);
    } else {
        return elems;
    }
}

void uct_rc_gdaki_channel_block_reset_qps(uct_rc_gdaki_iface_t *iface,
                                          uct_rc_gdaki_channel_block_t *block)
{
    uct_ib_iface_t *ib_iface = &iface->super.super.super;
    uct_rc_gdaki_channel_t *channel;
    ucs_status_t status;
    unsigned i;

    for (i = 0; i < iface->num_channels; i++) {
        channel = &block->channels[i];

        status = uct_ib_mlx5_modify_qp_state(ib_iface, &channel->qp.super,
                                             IBV_QPS_RESET);
        if (status != UCS_OK) {
            ucs_fatal("failed to reset gdaki qp 0x%x: %s",
                      channel->qp.super.qp_num, ucs_status_string(status));
        }

        status = uct_ib_mlx5_devx_qp_rst2init(ib_iface, &channel->qp.super,
                                              IBV_QPT_RC);
        if (status != UCS_OK) {
            ucs_fatal("failed to move gdaki qp 0x%x to init: %s",
                      channel->qp.super.qp_num, ucs_status_string(status));
        }
    }
}

void uct_rc_gdaki_chunk_channels_destroy(uct_rc_gdaki_iface_t *iface,
                                         ucs_mpool_t *mp, void *elems,
                                         unsigned num_elems, unsigned end_ep,
                                         unsigned end_ch)
{
    uct_rc_gdaki_channel_block_t *channel_block;
    uct_rc_gdaki_channel_t *channel;
    unsigned ep_index, channel_index, num_channels;

    for (ep_index = 0; ep_index < num_elems; ++ep_index) {
        channel_block = uct_rc_gdaki_channel_block(iface, mp, elems, ep_index);
        num_channels  = (ep_index < end_ep) ? end_ch + 1 : end_ch;
        for (channel_index = 0; channel_index < num_channels; ++channel_index) {
            channel = &channel_block->channels[channel_index];
            uct_ib_mlx5_devx_destroy_qp_common(&channel->qp.super);
            uct_ib_mlx5_qp_mmio_cleanup(&channel->qp.super, channel->qp.reg);
            if (iface->super.super.config.rx_qp_len != 0) {
                uct_ib_mlx5_devx_destroy_cq_common(&channel->rx_cq);
            }
            uct_rc_gdaki_iface_remove_cq(iface, &channel->cq);
            uct_ib_mlx5_devx_destroy_cq_common(&channel->cq);
            uct_ib_mlx5_put_dbrec(channel->cq.devx.dbrec);
        }
    }
}

static ucs_status_t
uct_rc_gdaki_init_rqs(uct_rc_gdaki_iface_t *iface, void *gpu_mem,
                      size_t dev_ep_size, unsigned num_elems,
                      size_t ep_wq_offset, const uct_ib_mlx5_qp_attr_t *qp_attr)
{
    const unsigned depth        = qp_attr->max_rx;
    const uint32_t invalid_lkey = htonl(MLX5_INVALID_LKEY);
    struct mlx5_wqe_data_seg *wqes;
    uct_rc_gdaki_dev_ep_t *dev_ep;
    CUdeviceptr wq_base;
    unsigned i, ep_index;
    ucs_status_t status;

    /* WRITE_WITH_IMM only consumes a receive for the notification. The
     * zero-SGE WQEs stay valid across QP resets. */
    wqes = ucs_calloc(depth, sizeof(*wqes), "gdaki rq");
    if (wqes == NULL) {
        return UCS_ERR_NO_MEMORY;
    }
    for (i = 0; i < depth; ++i) {
        wqes[i].lkey = invalid_lkey;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(iface->cuda.ctx));
    if (status != UCS_OK) {
        goto out_free;
    }

    for (ep_index = 0; ep_index < num_elems; ++ep_index) {
        dev_ep  = UCS_PTR_BYTE_OFFSET(gpu_mem, ep_index * dev_ep_size);
        wq_base = (CUdeviceptr)dev_ep + ep_wq_offset;
        for (i = 0; i < iface->num_channels; ++i) {
            status = UCT_CUDADRV_FUNC_LOG_ERR(
                    cuMemcpyHtoD(wq_base + i * qp_attr->len, wqes,
                                 depth * sizeof(*wqes)));
            if (status != UCS_OK) {
                goto out_ctx;
            }
        }

        /* Publish all receive doorbells while the QPs are still in INIT. */
        status = UCT_CUDADRV_FUNC_LOG_ERR(cuMemsetD2D32(
                (CUdeviceptr)&dev_ep->qps[0].qp_dbrec[MLX5_RCV_DBR],
                sizeof(dev_ep->qps[0]), htonl(depth), 1, iface->num_channels));
        if (status != UCS_OK) {
            goto out_ctx;
        }
    }
    status = UCT_CUDADRV_FUNC_LOG_ERR(cuStreamSynchronize(NULL));

out_ctx:
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
out_free:
    ucs_free(wqes);
    return status;
}

ucs_status_t
uct_rc_gdaki_init_channel_chunk(uct_rc_gdaki_iface_t *iface,
                                uct_rc_gdaki_channel_block_mem_t *mem,
                                size_t dev_ep_size, ucs_mpool_t *mp,
                                void *elems, unsigned num_elems,
                                size_t ep_rx_cq_offset)
{
    uct_ib_mlx5_md_t *md = uct_ib_mlx5_iface_md(&iface->super.super.super);
    uct_ib_iface_init_attr_t init_attr = {};
    uct_ib_mlx5_cq_attr_t cq_attr      = {};
    uct_ib_mlx5_cq_attr_t rx_cq_attr   = {};
    uct_ib_mlx5_qp_attr_t qp_attr      = {};
    uct_ib_mlx5_dbrec_t dbrec;
    size_t ep_offset, ep_qp_offset, ep_wq_offset;
    unsigned ep_index, channel_index;
    uct_rc_gdaki_channel_block_t *channel_block;
    uct_rc_gdaki_channel_t *channel;
    ucs_status_t status;

    init_attr.cq_len[UCT_IB_DIR_TX] = 1;
    uct_ib_mlx5_cq_calc_sizes(&iface->super.super.super, UCT_IB_DIR_TX,
                              &init_attr, 0, &cq_attr);
    if (iface->super.super.config.rx_qp_len != 0) {
        init_attr.cq_len[UCT_IB_DIR_RX] = iface->super.super.config.rx_qp_len;
        uct_ib_mlx5_cq_calc_sizes(&iface->super.super.super, UCT_IB_DIR_RX,
                                  &init_attr, 0, &rx_cq_attr);
        /* The device receiver parses ordinary 64-byte, uncompressed CQEs. */
        rx_cq_attr.cqe_size = sizeof(struct mlx5_cqe64);
        rx_cq_attr.umem_len = uct_rc_gdaki_rx_cq_size(iface);
    }
    uct_rc_iface_fill_attr(&iface->super.super, &qp_attr.super,
                           iface->super.super.config.tx_qp_len,
                           iface->super.super.config.rx_qp_len, NULL);

    cq_attr.flags        |= UCT_IB_MLX5_CQ_IGNORE_OVERRUN;
    qp_attr.mmio_mode     = UCT_IB_MLX5_MMIO_MODE_DB;
    qp_attr.bf_copy_mode  = UCT_IB_MLX5_BF_COPY_MODE_GENERIC;
    qp_attr.super.srq_num = 0;
    qp_attr.super.max_inl_cqe[UCT_IB_DIR_TX] = 0;
    uct_ib_mlx5_wq_calc_sizes(&qp_attr);

    ep_qp_offset = UCT_GDAKI_DEV_EP_SIZE;
    ep_wq_offset = ep_qp_offset + iface->num_channels * UCT_GDAKI_DEV_QP_SIZE;
    ep_wq_offset = uct_rc_gdaki_align_if_rx(ep_wq_offset, rx_cq_attr.umem_len);
    dbrec.mem_id = mem->umem->umem_id;

    for (channel_index = 0; channel_index < iface->num_channels;
         ++channel_index) {
        size_t ch_cq_offset = channel_index * UCT_GDAKI_DEV_QP_SIZE;
        size_t ch_wq_offset = channel_index * qp_attr.len;
        for (ep_index = 0; ep_index < num_elems; ++ep_index) {
            ep_offset     = ep_index * dev_ep_size;
            channel_block = uct_rc_gdaki_channel_block(iface, mp, elems,
                                                       ep_index);
            channel       = &channel_block->channels[channel_index];
            if (channel_index == 0) {
                channel_block->gpu_ptr = (uintptr_t)
                        UCS_PTR_BYTE_OFFSET(mem->gpu_mem, ep_offset);
                channel_block->ep      = NULL;
            }

            channel->cq.devx.mem.mem       = mem->umem;
            channel->qp.super.devx.mem.mem = mem->umem;

            channel->cq.devx.dbrec = uct_ib_mlx5_get_dbrec(md);
            if (channel->cq.devx.dbrec == NULL) {
                status = UCS_ERR_NO_MEMORY;
                goto err_cleanup;
            }

            cq_attr.umem_offset = ep_offset + ep_qp_offset + ch_cq_offset;
            status = uct_ib_mlx5_devx_create_cq_common(&iface->super.super.super,
                                                       UCT_IB_DIR_TX, &cq_attr,
                                                       &channel->cq, 0, 0);
            if (status != UCS_OK) {
                goto err_put_cq_dbrec;
            }

            channel->cq_arm_sn = channel->cq.cq_sn;

            status = uct_rc_gdaki_iface_subscribe_cq(iface, channel_block,
                                                     &channel->cq);
            if (status != UCS_OK) {
                goto err_destroy_cq;
            }

            if (qp_attr.max_rx != 0) {
                channel->rx_cq.devx.mem.mem = mem->umem;
                rx_cq_attr.umem_offset      = ep_offset + ep_rx_cq_offset +
                                              channel_index * rx_cq_attr.umem_len;
                channel->rx_cq.devx.cq_buf  = UCS_PTR_BYTE_OFFSET(
                        mem->gpu_mem, rx_cq_attr.umem_offset);
                dbrec.offset = ep_offset + ep_qp_offset + ch_cq_offset +
                               ucs_offsetof(uct_rc_gdaki_dev_qp_t, rx_cq_dbrec);
                channel->rx_cq.devx.dbrec = &dbrec;
                status                    = uct_ib_mlx5_devx_create_cq_common(
                        &iface->super.super.super, UCT_IB_DIR_RX, &rx_cq_attr,
                        &channel->rx_cq, 0, 0);
                if (status != UCS_OK) {
                    goto err_remove_cq;
                }
            }

            qp_attr.umem_offset = ep_offset + ep_wq_offset + ch_wq_offset;
            dbrec.offset        = cq_attr.umem_offset +
                                  ucs_offsetof(uct_rc_gdaki_dev_qp_t, qp_dbrec);
            channel->qp.super.devx.dbrec = &dbrec;
            status                       = uct_ib_mlx5_devx_create_qp_common(
                    &iface->super.super.super, &channel->cq,
                    (qp_attr.max_rx != 0) ? &channel->rx_cq : &channel->cq,
                    &channel->qp.super, &channel->qp, &qp_attr);
            if (status != UCS_OK) {
                goto err_destroy_rx_cq;
            }
        }
    }

    if (qp_attr.max_rx != 0) {
        status = uct_rc_gdaki_init_rqs(iface, mem->gpu_mem, dev_ep_size,
                                       num_elems, ep_wq_offset, &qp_attr);
        if (status != UCS_OK) {
            uct_rc_gdaki_chunk_channels_destroy(iface, mp, elems, num_elems,
                                                num_elems,
                                                iface->num_channels - 1);
            return status;
        }
    }

    return UCS_OK;

err_destroy_rx_cq:
    if (qp_attr.max_rx != 0) {
        uct_ib_mlx5_devx_destroy_cq_common(&channel->rx_cq);
    }
err_remove_cq:
    uct_rc_gdaki_iface_remove_cq(iface, &channel->cq);
err_destroy_cq:
    uct_ib_mlx5_devx_destroy_cq_common(&channel->cq);
err_put_cq_dbrec:
    uct_ib_mlx5_put_dbrec(channel->cq.devx.dbrec);
err_cleanup:
    uct_rc_gdaki_chunk_channels_destroy(iface, mp, elems, num_elems, ep_index,
                                        channel_index);
    ucs_error("gdaki channel chunk init: create_cq/qp failed (ch=%u ep=%u)",
              channel_index, ep_index);
    return status;
}
