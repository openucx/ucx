/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gdaki_cuda.h"

#include <ucs/type/init_once.h>
#include <uct/cuda/base/cuda_ctx.h>
#include <uct/cuda/base/cuda_util.h>
#include <uct/cuda/cuda_copy/cuda_copy_md.h>
#include <uct/ib/base/ib_verbs.h>
#include <uct/ib/mlx5/ib_mlx5.h>

ucs_status_t uct_gdaki_cuda_mem_alloc(size_t size, size_t *granularity_p,
                                      uct_cuda_mem_t *cuda_mem)
{
    CUdevice cu_device;
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxGetDevice(&cu_device));
    if (status != UCS_OK) {
        return status;
    }

    return uct_cuda_mem_alloc(UCS_LOG_LEVEL_ERROR, UCS_MEMORY_TYPE_CUDA,
                              UCS_TRY, cu_device, size, granularity_p,
                              cuda_mem);
}

static int uct_gdaki_check_umem_dmabuf(const uct_ib_md_t *md)
{
    int ret = 0;
#if HAVE_DECL_MLX5DV_UMEM_MASK_DMABUF
    size_t granularity                 = SIZE_MAX;
    struct mlx5dv_devx_umem_in umem_in = {};
    uct_cuda_mem_t cuda_mem;
    ucs_status_t status;
    struct mlx5dv_devx_umem *umem;
    uct_cuda_copy_md_dmabuf_t dmabuf;

    status = uct_gdaki_cuda_mem_alloc(1, &granularity, &cuda_mem);
    if (status != UCS_OK) {
        goto out;
    }

    dmabuf = uct_cuda_copy_md_get_dmabuf((void*)cuda_mem.ptr, 1,
                                         UCS_SYS_DEVICE_ID_UNKNOWN);
    if (dmabuf.fd == UCT_DMABUF_FD_INVALID) {
        goto out_free;
    }

    umem_in.addr        = (void*)(uintptr_t)dmabuf.offset;
    umem_in.size        = 1;
    umem_in.access      = IBV_ACCESS_LOCAL_WRITE;
    umem_in.pgsz_bitmap = UINT64_MAX & ~(ucs_get_page_size() - 1);
    umem_in.comp_mask   = MLX5DV_UMEM_MASK_DMABUF;
    umem_in.dmabuf_fd   = dmabuf.fd;

    umem = mlx5dv_devx_umem_reg_ex(md->dev.ibv_context, &umem_in);
    if (umem == NULL) {
        goto out_close;
    }

    ret = 1;
out_dereg:
    mlx5dv_devx_umem_dereg(umem);
out_close:
    ucs_close_fd(&dmabuf.fd);
out_free:
    uct_cuda_mem_free(&cuda_mem);
out:
#endif
    return ret;
}

static int uct_gdaki_is_dmabuf_supported(const uct_ib_md_t *md)
{
    static int dmabuf_supported = -1;
    int loglevel                = (md->config.gda_dmabuf_enable == UCS_YES) ?
                                                         UCS_LOG_LEVEL_DIAG :
                                                         UCS_LOG_LEVEL_DEBUG;

    if (dmabuf_supported != -1) {
        return dmabuf_supported;
    }

    if (!(md->cap_flags & UCT_MD_FLAG_REG_DMABUF)) {
        dmabuf_supported = 0;
        ucs_log(loglevel, "IB doesn't support DMA-BUF");
    } else if (!uct_cuda_copy_md_is_dmabuf_supported()) {
        dmabuf_supported = 0;
        ucs_log(loglevel, "CUDA doesn't support DMA-BUF");
    } else if (!uct_gdaki_check_umem_dmabuf(md)) {
        dmabuf_supported = 0;
        ucs_log(loglevel, "DEVX UMEM doesn't support DMA-BUF");
    } else {
        dmabuf_supported = 1;
    }

    return dmabuf_supported;
}

static int uct_gdaki_md_check_uar(const uct_ib_md_t *md)
{
    int ret = 0;
    struct mlx5dv_devx_uar *uar;
    ucs_status_t status;

    uar = mlx5dv_devx_alloc_uar(md->dev.ibv_context,
                                UCT_IB_MLX5_UAR_ALLOC_TYPE_WC);
    if (uar == NULL) {
        uar = mlx5dv_devx_alloc_uar(md->dev.ibv_context,
                                    UCT_IB_MLX5_UAR_ALLOC_TYPE_NC);
    }

    if (uar == NULL) {
        return 0;
    }

    status = UCT_CUDADRV_FUNC_LOG_DEBUG(
            cuMemHostRegister(uar->reg_addr, UCT_IB_MLX5_BF_REG_SIZE,
                              UCT_GDAKI_CUDA_REG_FLAGS));
    if (status != UCS_OK) {
        goto out;
    }

    UCT_CUDADRV_FUNC_LOG_WARN(cuMemHostUnregister(uar->reg_addr));
    ret = 1;

out:
    mlx5dv_devx_free_uar(uar);
    return ret;
}

static CUdevice uct_gdaki_push_primary_ctx(int retain_inactive_ctx)
{
    CUdevice cuda_dev;
    ucs_status_t status;

    status = uct_cuda_ctx_primary_push_first_active(&cuda_dev);
    if (status == UCS_OK) {
        return cuda_dev;
    }

    if ((status != UCS_ERR_NO_DEVICE) || !retain_inactive_ctx) {
        if (status == UCS_ERR_NO_DEVICE) {
            ucs_diag("no active primary CUDA context on any device. Please set "
                     "UCX_IB_GDA_RETAIN_INACTIVE_CTX=yes to retain inactive "
                     "context.");
        }
        return CU_DEVICE_INVALID;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGet(&cuda_dev, 0));
    if (status != UCS_OK) {
        return CU_DEVICE_INVALID;
    }

    status = uct_cuda_ctx_primary_push(cuda_dev, 1, UCS_LOG_LEVEL_ERROR);
    if (status != UCS_OK) {
        return CU_DEVICE_INVALID;
    }

    return cuda_dev;
}

static uint32_t
uct_gdaki_check_cuda_ctx_dependent_features(const uct_ib_md_t *md)
{
    uint32_t features = 0;
    CUdevice cuda_dev;

    cuda_dev = uct_gdaki_push_primary_ctx(md->config.gda_retain_inactive_ctx);
    if (cuda_dev == CU_DEVICE_INVALID) {
        return features;
    }

    if (!uct_gdaki_md_check_uar(md)) {
        ucs_diag("GDAKI not supported, please add NVreg_RegistryDwords="
                 "\"PeerMappingOverride=1;\" option for nvidia kernel driver");
        goto out;
    }

    if ((md->config.gda_dmabuf_enable != UCS_NO) &&
        uct_gdaki_is_dmabuf_supported(md)) {
        features |= UCT_GDAKI_DMABUF_UMEM;
        ucs_debug("%s: using dmabuf for gda transport",
                  uct_ib_device_name(&md->dev));
    } else if ((md->config.gda_dmabuf_enable != UCS_YES) &&
               (md->reg_mem_types & UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
        ucs_debug("%s: using peermem for gda transport",
                  uct_ib_device_name(&md->dev));
    } else {
        if (md->config.gda_dmabuf_enable != UCS_YES) {
            ucs_diag("GDAKI not supported, please load Nvidia peermem driver "
                     "by running \"modprobe nvidia_peermem\"");
        }
        goto out;
    }

    features |= UCT_GDAKI_SUPPORTED;

out:
    uct_cuda_ctx_primary_pop_and_release(cuda_dev);
    return features;
}

uint32_t uct_gdaki_get_driver_features(const uct_ib_md_t *md)
{
    static ucs_init_once_t once = UCS_INIT_ONCE_INITIALIZER;
    static uint32_t features;

    UCS_INIT_ONCE(&once) {
        features = uct_gdaki_check_cuda_ctx_dependent_features(md);
    }

    return features;
}
