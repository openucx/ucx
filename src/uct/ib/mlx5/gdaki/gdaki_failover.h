/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_FAILOVER_H
#define UCT_GDAKI_FAILOVER_H

#include "gdaki_ep.h"


ucs_status_t uct_rc_gdaki_iface_failover_init(uct_rc_gdaki_iface_t *iface);


void uct_rc_gdaki_iface_failover_cleanup(uct_rc_gdaki_iface_t *iface);


ucs_status_t uct_rc_gdaki_ep_failover_set_error(uct_rc_gdaki_iface_t *iface,
                                                uct_rc_gdaki_ep_t *ep);


ucs_status_t uct_rc_gdaki_ep_failover_pause(uct_ep_h tl_ep, void *rx_token,
                                            size_t *rx_token_length_p);


ucs_status_t
uct_rc_gdaki_ep_failover_move(uct_ep_h tl_ep, uct_ep_h tl_to_ep,
                              const void *peer_rx_token,
                              size_t peer_rx_token_length,
                              uct_ep_failover_key_cb_t key_cb, void *arg);


ucs_status_t uct_rc_gdaki_ep_failover_fail(uct_ep_h tl_ep);

#endif /* UCT_GDAKI_FAILOVER_H */
