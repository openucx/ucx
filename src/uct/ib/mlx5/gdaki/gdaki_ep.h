/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_EP_H
#define UCT_GDAKI_EP_H

#include "gdaki_channel.h"
#include "gdaki_iface.h"

/* Progress of uct_ep_failover_move() */
enum {
    UCT_RC_GDAKI_MOVE_STATE_NONE,
    UCT_RC_GDAKI_MOVE_STATE_PAUSING, /* Waiting for the device on to_ep */
    UCT_RC_GDAKI_MOVE_STATE_POSTED,  /* Waiting for the moved WQEs */
    UCT_RC_GDAKI_MOVE_STATE_DONE
};


typedef struct uct_rc_gdaki_ep {
    uct_base_ep_t                    super;
    uint8_t                          dev_ep_init;
    /* An error event was received, and reporting it was scheduled */
    uint8_t                          error_scheduled;
    /* The device endpoint was obtained with
     * UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER */
    uint8_t                          failover;
    /* Log2 of the path MTU in bytes, set when connected */
    uint8_t                          log_path_mtu;
    /* Paused by uct_ep_failover_pause(), until moved or failed */
    uint8_t                          paused;
    /* Progress of uct_ep_failover_move() */
    uint8_t                          move_state;
    uct_rc_gdaki_channel_block_mem_t mem;
    uct_rc_gdaki_channel_block_t     *channel_block;
} uct_rc_gdaki_ep_t;


void uct_rc_gdaki_calc_dev_ep_layout(size_t num_channels, size_t wq_len,
                                     size_t *dev_ep_size_p,
                                     uint64_t *pgsz_bitmap_p);


UCS_CLASS_DECLARE_NEW_FUNC(uct_rc_gdaki_ep_t, uct_ep_t, const uct_ep_params_t*);


UCS_CLASS_DECLARE_DELETE_FUNC(uct_rc_gdaki_ep_t, uct_ep_t);


ucs_status_t uct_rc_gdaki_ep_get_address(uct_ep_h tl_ep, uct_ep_addr_t *addr);


ucs_status_t
uct_rc_gdaki_ep_connect_to_ep_v2(uct_ep_h tl_ep,
                                 const uct_device_addr_t *device_addr,
                                 const uct_ep_addr_t *ep_addr,
                                 const uct_ep_connect_to_ep_params_t *params);


int uct_rc_gdaki_ep_is_connected(uct_ep_h tl_ep,
                                 const uct_ep_is_connected_params_t *params);


ucs_status_t
uct_rc_gdaki_ep_invalidate(uct_ep_h tl_ep,
                           const uct_ep_invalidate_params_t *params);


unsigned uct_rc_gdaki_ep_err_progress(void *arg);


ucs_status_t
uct_rc_gdaki_ep_get_device_ep(uct_ep_h tl_ep,
                              const uct_ep_get_device_ep_params_t *params,
                              uct_device_ep_h *device_ep_p);

#endif /* UCT_GDAKI_EP_H */
