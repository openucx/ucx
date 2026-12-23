/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2019-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_ROCM_IPC_CACHE_H_
#define UCT_ROCM_IPC_CACHE_H_

#include <ucs/datastruct/pgtable.h>
#include <ucs/datastruct/list.h>
#include "rocm_ipc_md.h"


typedef struct uct_rocm_ipc_cache {
    ucs_pgtable_t         pgtable;    /**< Page table to hold the regions */
    char                  *name;      /**< Name */
} uct_rocm_ipc_cache_t;

typedef struct {
    ucs_pgt_region_t        super;        /**< Base class - page table region */
    ucs_list_link_t         list;         /**< List element */
    uct_rocm_ipc_key_t      key;          /**< Remote memory key */
    void                    *mapped_addr; /**< Local mapped address */
    uct_rocm_ipc_cache_t    *cache;       /**< Cache that owns the region */
    hsa_signal_t            signal;       /**< Attached IPC signal */
    hsa_signal_t            retired_signal; /**< Signal owned by claim winner */
    uint32_t                refcount;     /**< Pgtable, handler, watcher */
    uint32_t                deactivate;   /**< 1 after unmap is claimed */
    uint32_t                handler_done; /**< Async handler entered once */
    int                     handler_armed; /**< Async handler owns signal */
    int                     in_pgtable;   /**< Region is linked in @a cache */
} uct_rocm_ipc_cache_region_t;

typedef struct {
    uct_rocm_ipc_key_t super;
    void               *mapped_addr; /**< Cached mapping, or NULL if not mapped */
} uct_rocm_ipc_unpacked_rkey_t;

/* Mapping of a remote buffer that is not shared through the cache */
typedef struct {
    uct_rocm_ipc_key_t key;          /**< Remote memory key */
    void               *mapped_addr; /**< Local mapped address */
} uct_rocm_ipc_mapping_t;

ucs_status_t uct_rocm_ipc_create_cache(uct_rocm_ipc_cache_t **cache,
                                       const char *name);

void uct_rocm_ipc_destroy_cache(uct_rocm_ipc_cache_t *cache);

/**
 * Map @a key through the cache. The mapping is owned by the cache and is
 * detached when the owner releases the memory or the region becomes stale, so
 * @a mapped_addr must not be used after the owner freed the buffer.
 */
ucs_status_t
uct_rocm_ipc_cache_map_memhandle(uct_rocm_ipc_key_t *key, void **mapped_addr);

/**
 * Check, without mapping the memory, whether the handle of @a key can be
 * obtained from the peer. For VMM keys this catches a build without VMM
 * support, a peer in another PID namespace and a denied or unsupported
 * pidfd_getfd().
 */
ucs_status_t uct_rocm_ipc_key_check_access(const uct_rocm_ipc_key_t *key);

/**
 * Create a private mapping of @a key, which bypasses the cache and is owned by
 * the caller until @ref uct_rocm_ipc_mapping_destroy.
 */
ucs_status_t uct_rocm_ipc_mapping_create(const uct_rocm_ipc_key_t *key,
                                         uct_rocm_ipc_mapping_t **mapping_p);

void uct_rocm_ipc_mapping_destroy(uct_rocm_ipc_mapping_t *mapping);

/* Cached mapping of an unpacked rkey; mapped on first use if needed. */
static UCS_F_ALWAYS_INLINE ucs_status_t
uct_rocm_ipc_rkey_get_mapped_addr(uct_rocm_ipc_unpacked_rkey_t *unpacked,
                                  void **mapped_addr_p)
{
    ucs_status_t status;

    if (ucs_unlikely(unpacked->mapped_addr == NULL)) {
        status = uct_rocm_ipc_cache_map_memhandle(&unpacked->super,
                                                  &unpacked->mapped_addr);
        if (status != UCS_OK) {
            return status;
        }
    }

    *mapped_addr_p = unpacked->mapped_addr;
    return UCS_OK;
}

/**
 * Create or reuse an IPC signal for an exported buffer and remember it until
 * free. Returns an empty signal when invalidation is disabled.
 * The packed @a ipc_signal is the same for every peer that imports this key.
 */
ucs_status_t uct_rocm_ipc_export_add(uintptr_t address, size_t length,
                                     hsa_amd_ipc_signal_t *ipc_signal_p);

#endif
