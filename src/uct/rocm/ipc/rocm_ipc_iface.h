/*
 * Copyright (C) Advanced Micro Devices, Inc. 2019-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */


#ifndef ROCM_IPC_IFACE_H
#define ROCM_IPC_IFACE_H

#include <uct/base/uct_iface.h>

#include <hsa.h>

#define UCT_ROCM_IPC_TL_NAME "rocm_ipc"

typedef struct uct_rocm_ipc_iface_config_params {
    size_t   min_zcopy;
    double   latency;
    int      enable_ipc_handle_cache;
    unsigned sigpool_max_elems;
    int      signal_invalidate;
} uct_rocm_ipc_iface_config_params_t;

typedef struct uct_rocm_ipc_iface {
    uct_base_iface_t                   super;
    ucs_mpool_t                        signal_pool;
    ucs_queue_head_t                   signal_queue;
    uct_rocm_ipc_iface_config_params_t config;
} uct_rocm_ipc_iface_t;

typedef struct uct_rocm_ipc_iface_config {
    uct_iface_config_t                 super;
    uct_rocm_ipc_iface_config_params_t params;
} uct_rocm_ipc_iface_config_t;

/* Initialize the component settings from the environment configuration. */
void uct_rocm_ipc_component_init_config(void);

#endif
