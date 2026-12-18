/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCS_MEMTYPE_CACHE_H_
#define UCS_MEMTYPE_CACHE_H_

#include "memory_type.h"

#include <ucs/datastruct/pgtable.h>
#include <ucs/datastruct/list.h>
#include <ucs/stats/stats_fwd.h>
#include <ucs/sys/compiler_def.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucs/type/spinlock.h>
#include <pthread.h>
#include <stdint.h>


BEGIN_C_DECLS

typedef struct ucs_memtype_cache         ucs_memtype_cache_t;
typedef struct ucs_memtype_cache_region  ucs_memtype_cache_region_t;


/* The single global instance of memory type cache */
extern ucs_memtype_cache_t *ucs_memtype_cache_global_instance;


/* The global instance can be published or disabled while other threads read
 * it, so it must be read with an acquire load */
static UCS_F_ALWAYS_INLINE ucs_memtype_cache_t *
ucs_memtype_cache_global_load(void)
{
    return __atomic_load_n(&ucs_memtype_cache_global_instance,
                           __ATOMIC_ACQUIRE);
}


/* Memory information record */
typedef struct ucs_memory_info {
    ucs_memory_type_t type;          /**< Memory type */
    ucs_sys_device_t  sys_dev;       /**< System device index */
    void              *base_address; /**< Base address of the underlying allocation */
    size_t            alloc_length;  /**< Whole length of the underlying allocation */
    uint8_t           mem_flags;     /**< UCS memory flags */
} ucs_memory_info_t;


struct ucs_memtype_cache {
    ucs_spinlock_t        lock;       /**< protests the page table */
    ucs_pgtable_t         pgtable;    /**< Page table to hold the regions */
};


void ucs_memtype_cache_global_init(void);


/**
 * Create the global memory type cache and install its event handlers.
 */
void ucs_memtype_cache_global_create(void);


/**
 * Create the global memory type cache if UCM reports the events of all given
 * memory types, otherwise disable it for the whole process. Without the events,
 * a lookup miss does not mean host memory, and a detected type could remain in
 * the cache after the memory is released.
 *
 * @param [in]  mem_types       Bitmap of non-host memory types in use.
 */
void ucs_memtype_cache_require_events(uint64_t mem_types);


/**
 * Make @ref ucs_memtype_cache_require_events only create the cache, when it is
 * called by the current thread, until @ref ucs_memtype_cache_defer_events_end.
 * A caller which opens memory domains and then closes some of them uses it to
 * check the events only for the memory domains it keeps.
 */
void ucs_memtype_cache_defer_events_start(void);


/**
 * Stop deferring, see @ref ucs_memtype_cache_defer_events_start.
 */
void ucs_memtype_cache_defer_events_end(void);


void ucs_memtype_cache_cleanup(void);


/**
 * Find if address range is in memtype cache.
 *
 * @param [in]  address         Address to lookup.
 * @param [in]  size            Length of the memory.
 * @param [out] mem_info        Set to the memory info of the address range.
 *                              UCS_MEMORY_TYPE_UNKNOWN is a special value which
 *                              means the memory type is an unknown non-host
 *                              memory, and should be detected in another way.
 *
 * @return UCS_OK              - an element was found and the memory info is valid.
 * @return UCS_ERR_NO_ELEM     - an element was not found.
 * @return UCS_ERR_UNSUPPORTED - the memory type cache is disabled.
 */
ucs_status_t ucs_memtype_cache_lookup(const void *address, size_t size,
                                      ucs_memory_info_t *mem_info);


/**
 * Find the memory type of an address range, in the memtype map if it is
 * enabled, otherwise in the memtype cache.
 *
 * @param [in]  address         Address to lookup.
 * @param [in]  size            Length of the memory.
 * @param [out] mem_info        Set to the memory info of the address range, see
 *                              @ref ucs_memtype_cache_lookup.
 *
 * @return UCS_OK              - the range was found and the memory info is
 *                               valid.
 * @return UCS_ERR_NO_ELEM     - the range was not found in the memtype cache.
 * @return UCS_ERR_UNSUPPORTED - the memory type is not known, and must be
 *                               detected in another way.
 */
ucs_status_t ucs_memtype_lookup(const void *address, size_t size,
                                ucs_memory_info_t *mem_info);


/**
 * Update the memory type of an address range.
 * Can be used after @ucs_memtype_cache_lookup returns UCM_MEM_TYPE_LAST, to
 * set the memory type after it was detected.
 *
 * @param [in]  address         Start address to update.
 * @param [in]  size            Size of the memory to update.
 * @param [in]  mem_type        Set the memory type of the address range to this
 *                              value.
 * @param [in]  sys_dev         Set the system device of the address range to
 *                              this value.
 * @param [in]  mem_flags       UCS memory flags to store for the address
 *                              range. The cache stores and compares them as
 *                              part of the region key.
 */
void ucs_memtype_cache_update(const void *address, size_t size,
                              ucs_memory_type_t mem_type,
                              ucs_sys_device_t sys_dev, uint8_t mem_flags);


/**
 * Remove the address range from a memtype cache.
 *
 * @param [in]  address         Start address to remove.
 * @param [in]  size            Size of the memory to remove.
 */
void ucs_memtype_cache_remove(const void *address, size_t size);


/**
 * Check if the memtype map is used instead of the event-driven memtype cache.
 * This is the case when memtype caching is enabled with UCX_MEMTYPE_CACHE=y
 * while UCM events are disabled (UCX_MEM_EVENTS=n). The map holds only memory
 * which was registered explicitly.
 *
 * @return 1 if memory must be registered explicitly, 0 otherwise.
 */
int ucs_memtype_map_is_enabled(void);


/**
 * Register memory with a known lifetime in the memtype map. Must be called only
 * if @ref ucs_memtype_map_is_enabled returns 1.
 *
 * Every call adds a separate entry, so a range may be registered more than once
 * and ranges may overlap. Overlapping registrations must describe the same
 * memory. The caller must call @ref ucs_memtype_map_unregister with the same
 * range once per registration, before the memory is released, since without
 * UCM events the cache cannot detect that it became invalid.
 *
 * @param [in]  address         Start address of the memory.
 * @param [in]  size            Size of the memory.
 * @param [in]  mem_type        Memory type of the range.
 * @param [in]  sys_dev         System device of the range.
 * @param [in]  mem_flags       UCS memory flags of the range.
 */
void ucs_memtype_map_register(const void *address, size_t size,
                              ucs_memory_type_t mem_type,
                              ucs_sys_device_t sys_dev, uint8_t mem_flags);


/**
 * Remove one registration of exactly this range, which was added by
 * @ref ucs_memtype_map_register. Ranges that are not registered are ignored.
 * Does not depend on the current configuration, so it must be called for every
 * range which was registered, even if the configuration has changed.
 *
 * @param [in]  address         Start address passed to register.
 * @param [in]  size            Size passed to register.
 */
void ucs_memtype_map_unregister(const void *address, size_t size);


/**
 * Find if global memtype_cache is empty. Without a cache instance (the cache is
 * disabled, or the memtype map is used) it returns 0, since the
 * memory may not be host.
 *
 * @return 1 if empty 0 if otherwise.
 */
static UCS_F_ALWAYS_INLINE int ucs_memtype_cache_is_empty(void)
{
    const ucs_memtype_cache_t *cache = ucs_memtype_cache_global_load();

    return (cache != NULL) && (cache->pgtable.num_regions == 0);
}


/**
 * Helper function to set memory info structure to host memory type.
 *
 * @param [out] mem_info        Pointer to memory info structure.
 */
static UCS_F_ALWAYS_INLINE void
ucs_memory_info_set_host(ucs_memory_info_t *mem_info)
{
    mem_info->type         = UCS_MEMORY_TYPE_HOST;
    mem_info->sys_dev      = UCS_SYS_DEVICE_ID_UNKNOWN;
    mem_info->base_address = NULL;
    mem_info->alloc_length = -1;
    mem_info->mem_flags    = UCS_MEM_FLAG_REGISTRABLE;
}

END_C_DECLS

#endif
