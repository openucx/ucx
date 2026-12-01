/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2019. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_ROCM_IPC_CACHE_H_
#define UCT_ROCM_IPC_CACHE_H_

#include <ucs/datastruct/pgtable.h>
#include <ucs/datastruct/list.h>
#include <ucs/time/time.h>
#include "rocm_ipc_md.h"


typedef struct uct_rocm_ipc_cache {
    ucs_pgtable_t         pgtable;     /**< Page table to hold the regions */
    ucs_list_link_t       detach_list; /**< Freed by owner, still mapped */
    ucs_list_link_t       detach_seq_list; /**< detach_list entries with a
                                                known owner_free_seq */
    char                  *name;       /**< Name */
} uct_rocm_ipc_cache_t;

typedef struct {
    ucs_pgt_region_t        super;        /**< Base class - page table region */
    ucs_list_link_t         list;         /**< List element */
    ucs_list_link_t         detach_link;  /**< Element of cache detach_list */
    ucs_list_link_t         detach_seq_link; /**< Element of detach_seq_list */
    uct_rocm_ipc_key_t      key;          /**< Remote memory key */
    void                    *mapped_addr; /**< Local mapped address */
    uct_rocm_ipc_cache_t    *cache;       /**< Cache that owns the region */
    hsa_signal_t            signal;       /**< Attached IPC signal */
    hsa_signal_t            retired_signal; /**< Signal owned by claim winner */
    uint32_t                refcount;     /**< Pgtable, handler, watcher, pin */
    uint32_t                deactivate;   /**< 1 after unmap is claimed */
    uint32_t                handler_done; /**< Async handler entered once */
    int                     handler_armed; /**< Async handler owns signal */
    uint64_t                owner_free_seq; /**< Owner export_seq at free,
                                                 0 while live */
    ucs_time_t              detach_time;  /**< When the detach was deferred */
    unsigned                pin_count;    /**< Consumers holding mapped_addr */
    int                     in_pgtable;   /**< Region is linked in @a cache */
} uct_rocm_ipc_cache_region_t;

typedef struct {
    uct_rocm_ipc_key_t          super;
    uct_rocm_ipc_cache_region_t *region;      /**< Pinned by rkey_ptr */
    void                        *mapped_addr; /**< Mapping of @a region */
} uct_rocm_ipc_unpacked_rkey_t;

ucs_status_t uct_rocm_ipc_create_cache(uct_rocm_ipc_cache_t **cache,
                                       const char *name);

void uct_rocm_ipc_destroy_cache(uct_rocm_ipc_cache_t *cache);

/**
 * Map @a key. A non-NULL @a region_p pins the mapping until
 * @ref uct_rocm_ipc_cache_unpin, even if the cache invalidates the region.
 * Known limitation: a pin does not keep the owner allocation alive remotely.
 */
ucs_status_t
uct_rocm_ipc_cache_map_memhandle(uct_rocm_ipc_key_t *key, void **mapped_addr,
                                 uct_rocm_ipc_cache_region_t **region_p);

void uct_rocm_ipc_cache_unpin(uct_rocm_ipc_cache_region_t *region);

void uct_rocm_ipc_export_init(void);

/**
 * Return the next owner-wide export sequence number. A key that carries a
 * sequence above the one stored on free was exported after that free.
 */
uint64_t uct_rocm_ipc_export_next_seq(void);

/**
 * Create or reuse an IPC signal for an exported buffer and remember it until
 * free. Returns an empty signal when invalidation is disabled.
 * The packed @a ipc_signal is the same for every peer that imports this key.
 */
ucs_status_t uct_rocm_ipc_export_add(uintptr_t address, size_t length,
                                     hsa_amd_ipc_signal_t *ipc_signal_p);

#endif
