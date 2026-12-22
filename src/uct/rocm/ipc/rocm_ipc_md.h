/*
 * Copyright (C) Advanced Micro Devices, Inc. 2019-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef ROCM_IPC_MD_H
#define ROCM_IPC_MD_H

#include <uct/base/uct_md.h>
#include <ucs/sys/sys.h>
#include <hsa_ext_amd.h>
#include <pthread.h>


typedef struct uct_rocm_ipc_component {
    uct_component_t super;
    /* Effective CACHE_IPC_HANDLES and SIGNAL_INVALIDATE settings of the
     * transport. They are kept here because memory registration and rkey
     * unpack have no interface: initialized from the environment when the
     * memory domain is opened, and updated when an interface is opened. */
    int             enable_ipc_handle_cache;
    int             signal_invalidate;
} uct_rocm_ipc_component_t;

extern uct_rocm_ipc_component_t uct_rocm_ipc_component;

typedef struct uct_rocm_ipc_md {
    struct uct_md super;
} uct_rocm_ipc_md_t;

typedef struct uct_rocm_ipc_md_config {
    uct_md_config_t super;
} uct_rocm_ipc_md_config_t;

typedef struct uct_rocm_ipc_key {
    union {
        hsa_amd_ipc_memory_t ipc; /* pool-allocated memory IPC handle */
        struct {
            int      fd;     /* VMM memory: shareable dmabuf fd (sender) */
            uint64_t reg_id; /* unique per registration; survives fd reuse */
        } vmm;
    };
    /* Owner sets this signal to 0 when the allocation is released.
     * Unused when invalidation is disabled or unavailable. */
    hsa_amd_ipc_signal_t ipc_signal;
    uintptr_t            address;
    size_t               length;
    int                  dev_num;
    pid_t                pid;    /* PID of the process that owns the memory */
    ucs_sys_ns_t         pid_ns; /* PID namespace of the owner process */
    uint8_t              is_vmm; /* 1 = VMM memory, 0 = pool-allocated */
} uct_rocm_ipc_key_t;

/* Wire-compat: legacy senders packed this key without is_vmm, so a peer cannot
 * trust the field. New senders mark a VMM key in the high (sign) bit of pid,
 * which a real PID never sets, and the receiver derives is_vmm from it. */
#define UCT_ROCM_IPC_RKEY_FLAG_VMM UCS_BIT(31)

#endif
