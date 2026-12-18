/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_CHANNEL_H
#define UCT_GDAKI_CHANNEL_H

#include "gdaki_dev.h"
#include "gdaki_iface.h"

#include <uct/cuda/base/cuda_mem.h>

#define UCT_GDAKI_DEV_EP_SIZE 64
#define UCT_GDAKI_DEV_QP_SIZE 128


typedef struct {
    uct_ib_mlx5_cq_t   cq;
    uct_ib_mlx5_txwq_t qp;
    unsigned           cq_arm_sn;
    /* With failover, the ready WQE index when the channel was moved to
     * another endpoint, and the WQE index on that endpoint after the moved
     * WQEs, UINT64_MAX if none */
    uint64_t           moved_ready;
    uint64_t           moved_end;
} uct_rc_gdaki_channel_t;


typedef struct uct_rc_gdaki_channel_block {
    uintptr_t              gpu_ptr;
    /* Endpoint which uses the channels, protected by the async lock */
    struct uct_rc_gdaki_ep *ep;
    uct_rc_gdaki_channel_t channels[0];
} uct_rc_gdaki_channel_block_t;


typedef struct {
    void                    *gpu_mem;
    uct_cuda_mem_t          gpu_raw;
    struct mlx5dv_devx_umem *umem;
} uct_rc_gdaki_channel_block_mem_t;


ucs_status_t uct_rc_gdaki_init_umem(uct_rc_gdaki_iface_t *iface,
                                    uint64_t pgsz_bitmap, size_t mem_size,
                                    uct_rc_gdaki_channel_block_mem_t *mem);

void uct_rc_gdaki_channel_block_reset_qps(uct_rc_gdaki_iface_t *iface,
                                          uct_rc_gdaki_channel_block_t *block);

void uct_rc_gdaki_chunk_channels_destroy(uct_rc_gdaki_iface_t *iface,
                                         ucs_mpool_t *mp, void *elems,
                                         unsigned num_elems, unsigned end_ep,
                                         unsigned end_ch);

ucs_status_t
uct_rc_gdaki_init_channel_chunk(uct_rc_gdaki_iface_t *iface,
                                uct_rc_gdaki_channel_block_mem_t *mem,
                                size_t dev_ep_size, ucs_mpool_t *mp,
                                void *elems, unsigned num_elems);

#endif /* UCT_GDAKI_CHANNEL_H */
