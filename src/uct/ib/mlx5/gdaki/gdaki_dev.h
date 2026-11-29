/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_DEV_H
#define UCT_GDAKI_DEV_H

#include <uct/api/device/uct_device_types.h>

typedef struct {
    uint8_t                      cq_buff[64];

    uint32_t                     cq_dbrec[2];
    uint32_t                     qp_dbrec[2];

    uint64_t                     sq_rsvd_index;
    uint64_t                     sq_ready_index;
    int                          sq_lock;
    uint32_t                     sq_num;

    uint64_t                     *sq_db;
    uint32_t                     qpn_ds;
    uint8_t                      pad[4];

    /* Index + 1 of the last GET not yet fenced by a flush, 0 if none */
    uint64_t                     get_wqe_end;
} uct_rc_gdaki_dev_qp_t;


typedef struct {
    uct_device_ep_t              super;
    void                         *atomic_va;
    uint8_t                      *sq_wqe_daddr;

    uint32_t                     atomic_lkey;
    uint16_t                     sq_wqe_num;
    uint16_t                     sq_fc_mask;
    uint8_t                      channel_mask;

    uint8_t                      pad[31];

    uct_rc_gdaki_dev_qp_t        qps[0];
} uct_rc_gdaki_dev_ep_t;


typedef struct {
    uint64_t wqe_idx;
    unsigned channel_id;
    uint8_t  is_read; /* RDMA read: acquire the data on completion */
} uct_rc_gda_completion_t;

#endif /* UCT_GDAKI_DEV_H */
