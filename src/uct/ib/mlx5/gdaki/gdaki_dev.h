/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_DEV_H
#define UCT_GDAKI_DEV_H

#include <uct/api/device/uct_device_types.h>

typedef struct {
    uint8_t                      cq_buff[64];

    uint8_t                      reserved[8];
    uint32_t                     qp_dbrec[2];

    uint64_t                     sq_rsvd_index;
    uint64_t                     sq_ready_index;
    int                          sq_lock;
    uint32_t                     sq_num;

    uint64_t                     *sq_db;
    uint32_t                     qpn_ds;
    uint32_t                     cq_reuse_start;

    uint32_t                     rx_cq_dbrec[2];
    uint8_t                      *rx_cq_daddr;
    uint64_t                     sq_gpu_completed_index;
    uint64_t                     sq_sys_completed_index;
    uint8_t                      pad[104];
} uct_rc_gdaki_dev_qp_t;


typedef struct {
    uct_device_ep_t              super;
    void                         *atomic_va;
    uint8_t                      *sq_wqe_daddr;

    uint32_t                     atomic_lkey;
    uint16_t                     sq_wqe_num;
    uint16_t                     sq_fc_mask;
    uint32_t                     wq_stride;
    uint16_t                     rq_wqe_num;
    uint8_t                      channel_mask;
    uint8_t                      remote_rx_notif;

    uint8_t                      pad[24];

    uct_rc_gdaki_dev_qp_t        qps[0];
} uct_rc_gdaki_dev_ep_t;


typedef struct {
    uint64_t wqe_idx;
    unsigned channel_id;
    uint8_t  is_read; /* RDMA read: acquire the data on completion */
} uct_rc_gda_completion_t;

#endif /* UCT_GDAKI_DEV_H */
