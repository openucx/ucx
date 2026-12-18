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
    /* With failover, number of packets of the ready WQEs, which is the PSN
     * that follows the last ready WQE */
    uint32_t                     sq_ready_psn;
    uint8_t                      pad[8];
} uct_rc_gdaki_dev_qp_t;


typedef struct {
    uct_device_ep_t              super;
    void                         *atomic_va;
    uint8_t                      *sq_wqe_daddr;
    /* How long device operations wait for failover of a failed QP */
    uint64_t                     failover_timeout_ns;

    uint32_t                     atomic_lkey;
    uint16_t                     sq_wqe_num;
    uint16_t                     sq_fc_mask;
    uint8_t                      channel_mask;
    /* The host fails over failed QPs, see
     * UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER */
    uint8_t                      failover;
    uint8_t                      log_path_mtu;
    /* Set by the host while it fails over, see uct_ep_failover_pause() */
    uint8_t                      paused;
    /* Set by the host when a QP failed with an error that failover does not
     * handle, so the device reports it instead of waiting */
    uint8_t                      error;

    uint8_t                      pad[19];

    uct_rc_gdaki_dev_qp_t        qps[0];
} uct_rc_gdaki_dev_ep_t;


typedef struct {
    uint64_t wqe_idx;
    unsigned channel_id;
} uct_rc_gda_completion_t;

#endif /* UCT_GDAKI_DEV_H */
