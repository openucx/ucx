/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gdaki_iface.h"

#include "gdaki_channel.h"
#include "gdaki_cuda.h"
#include "gdaki_ep.h"
#include "gdaki_topo.h"

#include <ucs/datastruct/string_buffer.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/topo/base/topo.h>
#include <uct/cuda/base/cuda_ctx.h>
#include <uct/cuda/base/cuda_util.h>
#include <uct/cuda/cuda_copy/cuda_copy_md.h>
#include <uct/ib/base/ib_verbs.h>
#include <uct/ib/mlx5/rc/rc_mlx5.h>

#include <gpunetio/common/doca_gpunetio_verbs_def.h>

#include <limits.h>
#include <string.h>

typedef struct {
    uct_rc_iface_common_config_t      super;
    uct_rc_mlx5_iface_common_config_t mlx5;
    uct_rc_gdaki_ep_alloc_mode_t      ep_alloc_mode;
    unsigned                          num_channels;
    unsigned                          max_notif_per_channel;
    unsigned                          num_eps;
} uct_rc_gdaki_iface_config_t;

typedef struct {
    uint64_t pgsz_bitmap;
    size_t   dev_ep_size;
    size_t   rx_cq_offset;
} uct_rc_gdaki_pool_priv_t;

static const char *uct_rc_gdaki_ep_alloc_mode_names[] = {
    [UCT_RC_GDAKI_EP_ALLOC_MODE_POOL]   = "pool",
    [UCT_RC_GDAKI_EP_ALLOC_MODE_DIRECT] = "direct",
    [UCT_RC_GDAKI_EP_ALLOC_MODE_LAST]   = NULL
};

ucs_config_field_t uct_rc_gdaki_iface_config_table[] = {
    {UCT_IB_CONFIG_PREFIX, "", NULL,
     ucs_offsetof(uct_rc_gdaki_iface_config_t, super),
     UCS_CONFIG_TYPE_TABLE(uct_rc_iface_common_config_table)},

    {UCT_IB_CONFIG_PREFIX, "", NULL,
     ucs_offsetof(uct_rc_gdaki_iface_config_t, mlx5),
     UCS_CONFIG_TYPE_TABLE(uct_rc_mlx5_common_config_table)},

    {"NUM_CHANNELS", "1",
     "Number of channels. \nRounded up to the next power-of-2 value.\n"
     "Maximum value is 256.",
     ucs_offsetof(uct_rc_gdaki_iface_config_t, num_channels),
     UCS_CONFIG_TYPE_UINT},

    {"MAX_NOTIF_PER_CHANNEL", "0",
     "Maximum number of outstanding notifications per peer and channel.\n"
     "Values from 2 through 16384 are rounded up to a power of two.\n"
     "Zero disables notification reads.",
     ucs_offsetof(uct_rc_gdaki_iface_config_t, max_notif_per_channel),
     UCS_CONFIG_TYPE_UINT},

    {"EP_ALLOC_MODE", "pool",
     "Endpoint channel allocation mode.\n"
     " - pool   : allocate channels from pooled chunks\n"
     " - direct : allocate channels per endpoint directly",
     ucs_offsetof(uct_rc_gdaki_iface_config_t, ep_alloc_mode),
     UCS_CONFIG_TYPE_ENUM(uct_rc_gdaki_ep_alloc_mode_names)},

    {"NUM_PRE_ALLOC_EPS", "32",
     "Expected number of pre-allocated endpoints. The channel pool grows if\n"
     "more are needed.",
     ucs_offsetof(uct_rc_gdaki_iface_config_t, num_eps), UCS_CONFIG_TYPE_UINT},

    {NULL}
};

static int uct_rc_gdaki_devx_uar_cmp(uct_rc_gdaki_devx_uar_t *wrap,
                                     uct_priv_worker_t *worker,
                                     uct_ib_mlx5_md_t *md)
{
    return (wrap->uar->ctx == md->super.dev.ibv_context) &&
           (wrap->uar->super.mode == UCT_IB_MLX5_MMIO_MODE_DB);
}

static void uct_rc_gdaki_devx_uar_cleanup(uct_rc_gdaki_devx_uar_t *wrap)
{
    (void)UCT_CUDADRV_FUNC_LOG_WARN(
            cuMemHostUnregister(wrap->uar->super.addr.ptr));
    uct_worker_tl_data_put(wrap->uar, uct_ib_mlx5_devx_uar_cleanup);
}

static ucs_status_t uct_rc_gdaki_devx_uar_init(uct_rc_gdaki_devx_uar_t *wrap,
                                               uct_priv_worker_t *worker,
                                               uct_ib_mlx5_md_t *md)
{
    ucs_status_t status;

    wrap->uar = uct_worker_tl_data_get(worker, UCT_IB_MLX5_DEVX_UAR_KEY,
                                       uct_ib_mlx5_devx_uar_t,
                                       uct_ib_mlx5_devx_uar_cmp,
                                       uct_ib_mlx5_devx_uar_init, md,
                                       UCT_IB_MLX5_MMIO_MODE_DB);
    if (UCS_PTR_IS_ERR(wrap->uar)) {
        return UCS_PTR_STATUS(wrap->uar);
    }

    (void)UCT_CUDADRV_FUNC_LOG_WARN(
            cuMemHostRegister(wrap->uar->super.addr.ptr,
                              UCT_IB_MLX5_BF_REG_SIZE * 2,
                              UCT_GDAKI_CUDA_REG_FLAGS));
    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuMemHostGetDevicePointer(&wrap->device_ptr,
                                      wrap->uar->super.addr.ptr, 0));
    if (status != UCS_OK) {
        goto out_unreg;
    }

    return UCS_OK;

out_unreg:
    uct_rc_gdaki_devx_uar_cleanup(wrap);
    return status;
}

static ucs_status_t
uct_rc_gdaki_pool_chunk_alloc(ucs_mpool_t *mp, size_t *size_p, void **chunk_p)
{
    uct_rc_gdaki_pool_priv_t *priv = ucs_mpool_priv(mp);
    uct_rc_gdaki_iface_t *iface    = ucs_container_of(mp, uct_rc_gdaki_iface_t,
                                                      channel_pool);
    uct_rc_gdaki_channel_block_mem_t *hdr;
    size_t host_alloc_size, gpu_alloc_size;
    unsigned num_elems;
    ucs_status_t status;

    host_alloc_size = sizeof(*hdr) + *size_p;
    hdr             = ucs_malloc(host_alloc_size, "gdaki pool chunk");
    if (hdr == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    *chunk_p  = hdr + 1;
    num_elems = ucs_mpool_num_elems_per_chunk(mp, *chunk_p, *size_p);
    if (num_elems == 0) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_hdr;
    }

    gpu_alloc_size = num_elems * priv->dev_ep_size;
    status = uct_rc_gdaki_init_umem(iface, priv->pgsz_bitmap, gpu_alloc_size,
                                    priv->dev_ep_size, priv->rx_cq_offset, hdr);
    if (status != UCS_OK) {
        goto err_free_hdr;
    }

    status = uct_rc_gdaki_init_channel_chunk(
            iface, hdr, priv->dev_ep_size, mp,
            ucs_mpool_chunk_elems(mp, (void*)(hdr + 1)), num_elems,
            priv->rx_cq_offset);
    if (status != UCS_OK) {
        goto err_umem;
    }

    return UCS_OK;

err_umem:
    mlx5dv_devx_umem_dereg(hdr->umem);
    uct_cuda_mem_free(&hdr->gpu_raw);
err_free_hdr:
    ucs_free(hdr);
    return status;
}


static void uct_rc_gdaki_pool_chunk_release(ucs_mpool_t *mp, void *chunk)
{
    uct_rc_gdaki_iface_t *iface = ucs_container_of(mp, uct_rc_gdaki_iface_t,
                                                   channel_pool);
    uct_rc_gdaki_channel_block_mem_t *hdr =
            (uct_rc_gdaki_channel_block_mem_t*)chunk - 1;
    ucs_mpool_chunk_t *mp_chunk = chunk;

    uct_rc_gdaki_chunk_channels_destroy(iface, mp, mp_chunk->elems,
                                        mp_chunk->num_elems,
                                        mp_chunk->num_elems,
                                        iface->num_channels - 1);
    mlx5dv_devx_umem_dereg(hdr->umem);
    uct_cuda_mem_free(&hdr->gpu_raw);
    ucs_free(hdr);
}

static ucs_mpool_ops_t uct_rc_gdaki_pool_mpool_ops = {
    .chunk_alloc   = uct_rc_gdaki_pool_chunk_alloc,
    .chunk_release = uct_rc_gdaki_pool_chunk_release,
    .obj_init      = NULL,
    .obj_cleanup   = NULL,
    .obj_str       = NULL,
};

static ucs_status_t
uct_rc_gdaki_iface_init_channel_pool(uct_rc_gdaki_iface_t *iface,
                                     const uct_rc_gdaki_iface_config_t *config)
{
    uct_ib_mlx5_qp_attr_t qp_attr = {};
    ucs_mpool_params_t mp_params;
    uct_rc_gdaki_pool_priv_t *priv;
    ucs_status_t status;

    ucs_mpool_params_reset(&mp_params);
    mp_params.priv_size       = sizeof(uct_rc_gdaki_pool_priv_t);
    mp_params.elem_size       = sizeof(uct_rc_gdaki_channel_block_t) +
                                (sizeof(uct_rc_gdaki_channel_t) *
                                 iface->num_channels);
    mp_params.alignment       = UCS_SYS_CACHE_LINE_SIZE;
    mp_params.elems_per_chunk = config->num_eps;
    mp_params.max_elems       = UINT_MAX;
    mp_params.ops             = &uct_rc_gdaki_pool_mpool_ops;
    mp_params.name            = "gdaki_channel_pool";

    status = ucs_mpool_init(&mp_params, &iface->channel_pool);
    if (status != UCS_OK) {
        return status;
    }

    uct_rc_iface_fill_attr(&iface->super.super, &qp_attr.super,
                           iface->super.super.config.tx_qp_len,
                           iface->rx_qp_len, NULL);
    uct_ib_mlx5_wq_calc_sizes(&qp_attr);

    priv = ucs_mpool_priv(&iface->channel_pool);
    uct_rc_gdaki_calc_dev_ep_layout(iface->num_channels, qp_attr.len,
                                    uct_rc_gdaki_rx_cq_size(iface),
                                    &priv->dev_ep_size, &priv->rx_cq_offset,
                                    &priv->pgsz_bitmap);

    return UCS_OK;
}

static void uct_rc_gdaki_iface_cleanup_channel_pool(uct_rc_gdaki_iface_t *iface)
{
    ucs_mpool_t *mp = &iface->channel_pool;

    if (mp->data == NULL) {
        return;
    }
    ucs_mpool_cleanup(mp, 0);
}

ucs_status_t uct_rc_gdaki_iface_cuda_ctx_init(uct_rc_gdaki_iface_t *iface)
{
    uct_ib_iface_t *ib_iface = &iface->super.super.super;
    CUcontext cuda_ctx;
    ucs_status_t status;

    if (iface->cuda.ctx != NULL) {
        return UCS_OK;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuDevicePrimaryCtxRetain(&cuda_ctx, iface->cuda.dev));
    if (status != UCS_OK) {
        return status;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(cuda_ctx));
    if (status != UCS_OK) {
        goto err_release_ctx;
    }

    /* Register the shared UAR with CUDA under the retained context */
    iface->uar_wrap = uct_worker_tl_data_get(
            ib_iface->super.worker, UCT_RC_GDAKI_DEVX_UAR_KEY,
            uct_rc_gdaki_devx_uar_t, uct_rc_gdaki_devx_uar_cmp,
            uct_rc_gdaki_devx_uar_init, ib_iface->super.worker,
            ucs_derived_of(ib_iface->super.md, uct_ib_mlx5_md_t));
    if (UCS_PTR_IS_ERR(iface->uar_wrap)) {
        status          = UCS_PTR_STATUS(iface->uar_wrap);
        iface->uar_wrap = NULL;
        goto err_pop_ctx;
    }

    (void)uct_cuda_copy_set_ctx_sync_memops(UCS_LOG_LEVEL_WARN);
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
    iface->cuda.ctx = cuda_ctx;
    return UCS_OK;

err_pop_ctx:
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
err_release_ctx:
    (void)UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(iface->cuda.dev));
    return status;
}

static ucs_status_t
uct_rc_gdaki_iface_get_address(uct_iface_h tl_iface, uct_iface_addr_t *addr)
{
    *(uint8_t*)addr = UCT_RC_MLX5_IFACE_ADDR_TYPE_BASIC;
    return UCS_OK;
}

static ucs_status_t
uct_rc_gdaki_iface_query(uct_iface_h tl_iface, uct_iface_attr_t *iface_attr)
{
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(tl_iface,
                                                 uct_rc_gdaki_iface_t);
    ucs_status_t status;

    status = uct_ib_iface_query(&iface->super.super.super, iface_attr);
    if (status != UCS_OK) {
        return status;
    }

    /* TODO:
     *  - add UCT_IFACE_FLAG_PUT_BATCH
     *  - PENDING and PUT_ZCOPY will be needed to establish rma_bw lanes
     *  - As this lane does not really support PUT_ZCOPY and PENDING, this could be
     *    causing issue when trying to send standard PUT. Eventually we must probably
     *    introduce another type of lane (rma_batch#x).
     */
    iface_attr->cap.flags = UCT_IFACE_FLAG_CONNECT_TO_EP |
                            UCT_IFACE_FLAG_INTER_NODE |
                            UCT_IFACE_FLAG_DEVICE_EP |
                            UCT_IFACE_FLAG_DEVICE_LKEY |
                            UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE;

    if (iface->rx_qp_len != 0) {
        iface_attr->cap.flags |= UCT_IFACE_FLAG_DEVICE_RX_NOTIF;
    }

    iface_attr->ep_addr_len    = sizeof(uct_ib_uint24_t) * iface->num_channels;
    iface_attr->iface_addr_len = sizeof(uint8_t);
    iface_attr->overhead       = UCT_RC_MLX5_IFACE_OVERHEAD;

    iface_attr->cap.put.min_zcopy = 0;
    iface_attr->cap.put.max_zcopy =
            uct_ib_iface_port_attr(&iface->super.super.super)->max_msg_sz;
    iface_attr->ctl_device    = uct_cuda_get_sys_dev(iface->cuda.dev);
    iface_attr->dev_num_paths = 1;

    return UCS_OK;
}

ucs_status_t uct_rc_gdaki_create_cq(uct_ib_iface_t *ib_iface, uct_ib_dir_t dir,
                                    const uct_ib_iface_init_attr_t *init_attr,
                                    int preferred_cpu, size_t inl)
{
    uct_rc_gdaki_iface_t *iface = ucs_derived_of(ib_iface,
                                                 uct_rc_gdaki_iface_t);

    iface->super.cq[dir].type = UCT_IB_MLX5_OBJ_TYPE_NULL;
    return UCS_OK;
}

static UCS_CLASS_DECLARE_NEW_FUNC(uct_rc_gdaki_iface_t, uct_iface_t, uct_md_h,
                                  uct_worker_h, const uct_iface_params_t*,
                                  const uct_iface_config_t*);

static UCS_CLASS_DECLARE_DELETE_FUNC(uct_rc_gdaki_iface_t, uct_iface_t);

static uct_rc_iface_ops_t uct_rc_gdaki_internal_ops = {
    .super =
            {
                    .super =
                            {.iface_query_v2      = uct_iface_base_query_v2,
                             .iface_estimate_perf = uct_ib_iface_estimate_perf,
                             .iface_vfs_refresh = (uct_iface_vfs_refresh_func_t)
                                     ucs_empty_function,
                             .ep_query          = (uct_ep_query_func_t)
                                              ucs_empty_function_return_unsupported,
                             .ep_invalidate     = (uct_ep_invalidate_func_t)
                                         ucs_empty_function_return_unsupported,
                             .ep_connect_to_ep_v2 =
                                     uct_rc_gdaki_ep_connect_to_ep_v2,
                             .iface_is_reachable_v2 =
                                     uct_ib_iface_is_reachable_v2,
                             .ep_is_connected  = uct_rc_gdaki_ep_is_connected,
                             .ep_get_device_ep = uct_rc_gdaki_ep_get_device_ep,
                             .ep_outstanding_purge =
                                     (uct_ep_outstanding_purge_func_t)
                                             ucs_empty_function_return_unsupported},
                    .create_cq  = uct_rc_gdaki_create_cq,
                    .destroy_cq = (uct_ib_iface_destroy_cq_func_t)
                            ucs_empty_function_return_success,
            },
    .init_rx = (uct_rc_iface_init_rx_func_t)ucs_empty_function_return_success,
    .cleanup_rx = (uct_rc_iface_cleanup_rx_func_t)
            ucs_empty_function_return_success,
};

static uct_iface_ops_t uct_rc_gdaki_iface_tl_ops = {
    .ep_flush          = uct_base_ep_flush,
    .ep_fence          = uct_base_ep_fence,
    .ep_create         = UCS_CLASS_NEW_FUNC_NAME(uct_rc_gdaki_ep_t),
    .ep_destroy        = UCS_CLASS_DELETE_FUNC_NAME(uct_rc_gdaki_ep_t),
    .ep_get_address    = uct_rc_gdaki_ep_get_address,
    .ep_connect_to_ep  = uct_base_ep_connect_to_ep,
    .ep_pending_purge  = (uct_ep_pending_purge_func_t)ucs_empty_function,
    .iface_close       = UCS_CLASS_DELETE_FUNC_NAME(uct_rc_gdaki_iface_t),
    .iface_query       = uct_rc_gdaki_iface_query,
    .iface_get_address = uct_rc_gdaki_iface_get_address,
    .iface_get_device_address = uct_ib_iface_get_device_address,
    .iface_is_reachable       = uct_base_iface_is_reachable,
    .iface_flush = (uct_iface_flush_func_t)ucs_empty_function_return_success,
    .iface_fence = (uct_iface_fence_func_t)ucs_empty_function_return_unsupported,
    .iface_progress_enable  = (uct_iface_progress_enable_func_t)
            ucs_empty_function_return_unsupported,
    .iface_progress_disable = (uct_iface_progress_disable_func_t)
            ucs_empty_function_return_unsupported,
    .iface_progress         = (uct_iface_progress_func_t)
            ucs_empty_function_return_unsupported,
};

static UCS_CLASS_INIT_FUNC(uct_rc_gdaki_iface_t, uct_md_h tl_md,
                           uct_worker_h worker,
                           const uct_iface_params_t *params,
                           const uct_iface_config_t *tl_config)
{
    uct_rc_gdaki_iface_config_t *config =
            ucs_derived_of(tl_config, uct_rc_gdaki_iface_config_t);
    unsigned max_notif                 = config->max_notif_per_channel;
    uct_ib_mlx5_md_t *md = ucs_derived_of(tl_md, uct_ib_mlx5_md_t);
    uct_ib_iface_init_attr_t init_attr = {};
    uct_md_mem_reg_params_t reg_params = {};
    UCS_STRING_BUFFER_ONSTACK(strb, 64);
    char *gpu_name, *ib_name;
    char pci_addr[UCS_SYS_BDF_NAME_MAX];
    ucs_status_t status;
    int cuda_id;
    int ret;
    CUdevice cuda_dev;

    if (config->num_channels > UINT8_MAX + 1) {
        ucs_error("num_channels exceeds maximum value of 256");
        return UCS_ERR_INVALID_PARAM;
    }

    /* Four 16-byte RQ entries align the SQ. The 4-bit log_rq_size limits
     * the two halves of the RQ to 32768 entries in total. */
    if ((max_notif != 0) && ((max_notif < 2) || (max_notif > 16384))) {
        ucs_error("rc_gda MAX_NOTIF_PER_CHANNEL must be 0 or between 2 and "
                  "16384 (got %u)",
                  max_notif);
        return UCS_ERR_INVALID_PARAM;
    }

    self->num_channels  = ucs_roundup_pow2(config->num_channels);
    self->ep_alloc_mode = config->ep_alloc_mode;

    status = uct_rc_mlx5_dp_ordering_ooo_init(md, &self->super,
                                              md->dp_ordering_cap_devx.rc,
                                              md->ddp_support_dv.rc,
                                              &config->mlx5, "rc_gda");
    if (status != UCS_OK) {
        return status;
    }

    ucs_string_buffer_appendf(&strb, "%s", params->mode.device.dev_name);
    gpu_name = ucs_string_buffer_next_token(&strb, NULL, "-");
    ib_name  = ucs_string_buffer_next_token(&strb, gpu_name, "-");

    init_attr.seg_size      = config->super.super.seg_size;
    init_attr.qp_type       = IBV_QPT_RC;
    init_attr.dev_name      = ib_name;
    init_attr.max_rd_atomic = IBV_DEV_ATTR(&md->super.dev, max_qp_rd_atom);

    UCS_CLASS_CALL_SUPER_INIT(uct_rc_mlx5_iface_common_t,
                              &uct_rc_gdaki_iface_tl_ops,
                              &uct_rc_gdaki_internal_ops, tl_md, worker, params,
                              &config->super, &config->mlx5, &init_attr);

    /* Each half of the RQ and RX CQ must hold a full notification budget. */
    self->rx_qp_len = 2 * max_notif;

    if (memcmp(gpu_name, UCT_DEVICE_CUDA_NAME, UCT_DEVICE_CUDA_NAME_LEN)) {
        ucs_error("wrong device name: %s\n", gpu_name);
        return status;
    }

    cuda_id = atoi(gpu_name + UCT_DEVICE_CUDA_NAME_LEN);
    status  = UCT_CUDADRV_FUNC_LOG_ERR(
            cuDeviceGetPCIBusId(pci_addr, UCS_SYS_BDF_NAME_MAX, cuda_id));
    if (status != UCS_OK) {
        return status;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGet(&cuda_dev, cuda_id));
    if (status != UCS_OK) {
        return status;
    }

    ret = ucs_posix_memalign((void**)&self->atomic_buff,
                             UCS_SYS_CACHE_LINE_SIZE, sizeof(uint64_t),
                             "gdaki_atomic_buf");
    if (ret != 0) {
        ucs_error("failed to allocate AMO buffer");
        return UCS_ERR_NO_MEMORY;
    }

    status = uct_ib_reg_mr(&md->super, self->atomic_buff, sizeof(uint64_t),
                           &reg_params, UCT_IB_MEM_ACCESS_FLAGS, NULL,
                           &self->atomic_mr);
    if (status != UCS_OK) {
        goto err_atomic_buff;
    }

    if (pthread_mutex_init(&self->ep_init_lock, NULL) != 0) {
        status = UCS_ERR_IO_ERROR;
        goto err_lock;
    }

    if (self->ep_alloc_mode == UCT_RC_GDAKI_EP_ALLOC_MODE_POOL) {
        status = uct_rc_gdaki_iface_init_channel_pool(self, config);
        if (status != UCS_OK) {
            goto err_pool;
        }
    }

    self->uar_wrap               = NULL;
    self->cuda.dev               = cuda_dev;
    self->cuda.ctx               = NULL;
    self->cuda.alloc_granularity = SIZE_MAX;

    return UCS_OK;

err_pool:
    pthread_mutex_destroy(&self->ep_init_lock);
err_lock:
    ibv_dereg_mr(self->atomic_mr);
err_atomic_buff:
    ucs_free(self->atomic_buff);
    return status;
}

static UCS_CLASS_CLEANUP_FUNC(uct_rc_gdaki_iface_t)
{
    pthread_mutex_destroy(&self->ep_init_lock);
    ibv_dereg_mr(self->atomic_mr);
    ucs_free(self->atomic_buff);
    if (self->ep_alloc_mode == UCT_RC_GDAKI_EP_ALLOC_MODE_POOL) {
        uct_rc_gdaki_iface_cleanup_channel_pool(self);
    }

    if (self->uar_wrap != NULL) {
        uct_worker_tl_data_put(self->uar_wrap, uct_rc_gdaki_devx_uar_cleanup);
        self->uar_wrap = NULL;
    }

    if (self->cuda.ctx != NULL) {
        (void)UCT_CUDADRV_FUNC_LOG_WARN(
                cuDevicePrimaryCtxRelease(self->cuda.dev));
    }
}

UCS_CLASS_DEFINE(uct_rc_gdaki_iface_t, uct_rc_mlx5_iface_common_t);

static UCS_CLASS_DEFINE_NEW_FUNC(uct_rc_gdaki_iface_t, uct_iface_t, uct_md_h,
                                 uct_worker_h, const uct_iface_params_t*,
                                 const uct_iface_config_t*);

static UCS_CLASS_DEFINE_DELETE_FUNC(uct_rc_gdaki_iface_t, uct_iface_t);

static ucs_status_t
uct_gdaki_query_tl_devices(uct_md_h tl_md,
                           uct_tl_device_resource_t **tl_devices_p,
                           unsigned *num_tl_devices_p)
{
    uct_ib_mlx5_md_t *ib_mlx5_md = ucs_derived_of(tl_md, uct_ib_mlx5_md_t);
    uct_ib_md_t *ib_md           = &ib_mlx5_md->super;

    if (!(uct_gdaki_get_driver_features(ib_md) & UCT_GDAKI_SUPPORTED)) {
        ucs_debug("%s: GDAKI is not supported",
                  uct_ib_device_name(&ib_md->dev));
        return UCS_ERR_NO_DEVICE;
    }

    return uct_gdaki_fill_cuda_tl_devices(ib_md, tl_devices_p,
                                          num_tl_devices_p);
}

UCT_TL_DEFINE_ENTRY(&uct_ib_component, rc_gda, uct_gdaki_query_tl_devices,
                    uct_rc_gdaki_iface_t, "RC_GDA_",
                    uct_rc_gdaki_iface_config_table,
                    uct_rc_gdaki_iface_config_t);

UCT_TL_INIT(&uct_ib_component, rc_gda, ctor, , )
