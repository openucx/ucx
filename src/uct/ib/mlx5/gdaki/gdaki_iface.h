/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_IFACE_H
#define UCT_GDAKI_IFACE_H

#include <ucs/datastruct/khash.h>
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


struct uct_rc_gdaki_channel_block;


typedef struct uct_rc_gdaki_cq_entry uct_rc_gdaki_cq_entry_t;


KHASH_TYPE(uct_rc_gdaki_cqs, khint32_t, uct_rc_gdaki_cq_entry_t);


typedef struct {
    uct_rc_mlx5_iface_common_t super;
    struct ibv_mr              *atomic_mr;
    uint64_t                   *atomic_buff;
    unsigned                   num_channels;
    unsigned                   ep_alloc_mode;
    /* How long device operations wait for failover */
    uint64_t                   failover_timeout_ns;
    pthread_mutex_t            ep_init_lock;
    ucs_mpool_t                channel_pool;
    uct_rc_gdaki_devx_uar_t    *uar_wrap;
    struct {
        CUdevice  dev;
        CUcontext ctx;
        size_t    alloc_granularity;
    } cuda;
    /* Delivers an event when a channel CQ receives an error completion */
    struct mlx5dv_devx_event_channel *err_event_channel;
    /* Channel CQs subscribed to the error event channel, by CQ number,
     * protected by the async lock */
    khash_t(uct_rc_gdaki_cqs)        cqs;
    /* Failover accesses device memory while kernels run, so it uses a
     * non-blocking stream and a pinned buffer, created before kernels run */
    struct {
        CUstream stream;
        void     *buf;
        size_t   buf_size;
    } failover;
} uct_rc_gdaki_iface_t;


ucs_status_t uct_rc_gdaki_iface_cuda_ctx_init(uct_rc_gdaki_iface_t *iface);


ucs_status_t uct_rc_gdaki_iface_subscribe_cq(
        uct_rc_gdaki_iface_t *iface,
        struct uct_rc_gdaki_channel_block *channel_block, uct_ib_mlx5_cq_t *cq);


void uct_rc_gdaki_iface_remove_cq(uct_rc_gdaki_iface_t *iface,
                                  const uct_ib_mlx5_cq_t *cq);


void uct_rc_gdaki_iface_handle_err_events(uct_rc_gdaki_iface_t *iface);

#endif /* UCT_GDAKI_IFACE_H */
