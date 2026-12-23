/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_IFACE_H
#define UCT_GDAKI_IFACE_H

#include <ucs/datastruct/mpool.h>
#include <uct/base/uct_iface.h>
#include <uct/ib/mlx5/rc/rc_mlx5_common.h>

#include <cuda.h>
#include <pthread.h>

typedef enum {
    UCT_RC_GDAKI_EP_ALLOC_MODE_POOL,
    UCT_RC_GDAKI_EP_ALLOC_MODE_DIRECT,
    UCT_RC_GDAKI_EP_ALLOC_MODE_LAST
} uct_rc_gdaki_ep_alloc_mode_t;


typedef struct {
    uct_worker_tl_data_t   super;
    uct_ib_mlx5_devx_uar_t *uar;
    CUdeviceptr            device_ptr;
} uct_rc_gdaki_devx_uar_t;


typedef struct {
    uct_rc_mlx5_iface_common_t super;
    struct ibv_mr              *atomic_mr;
    uint64_t                   *atomic_buff;
    unsigned                   num_channels;
    unsigned                   rx_qp_len;
    unsigned                   ep_alloc_mode;
    pthread_mutex_t            ep_init_lock;
    ucs_mpool_t                channel_pool;
    uct_rc_gdaki_devx_uar_t    *uar_wrap;
    struct {
        CUdevice  dev;
        CUcontext ctx;
        size_t    alloc_granularity;
    } cuda;
} uct_rc_gdaki_iface_t;


ucs_status_t uct_rc_gdaki_iface_cuda_ctx_init(uct_rc_gdaki_iface_t *iface);

#endif /* UCT_GDAKI_IFACE_H */
