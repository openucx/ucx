/**
 * Copyright (C) 2022-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCS_RCACHE_INL_
#define UCS_RCACHE_INL_

#include "rcache_int.h"
#include <ucs/profile/profile.h>

static UCS_F_ALWAYS_INLINE int
ucs_rcache_region_test(ucs_rcache_region_t *region, int prot, size_t alignment)
{
    return (region->flags & UCS_RCACHE_REGION_FLAG_REGISTERED) &&
           ucs_test_all_flags(region->prot, prot) &&
           ((alignment == 1) || (region->alignment >= alignment));
}

static UCS_F_ALWAYS_INLINE void
ucs_rcache_region_lru_get_impl(ucs_rcache_t *rcache, ucs_rcache_region_t *region)
{
    /* Another thread may have removed it before the LRU lock was taken */
    if (!(region->lru_flags & UCS_RCACHE_LRU_FLAG_IN_LRU)) {
        return;
    }

    ucs_rcache_region_trace(rcache, region, "lru remove");
    ucs_list_del(&region->lru_list);
    region->lru_flags &= ~UCS_RCACHE_LRU_FLAG_IN_LRU;
}

static UCS_F_ALWAYS_INLINE void
ucs_rcache_region_lru_get(ucs_rcache_t *rcache, ucs_rcache_region_t *region)
{
    if (rcache->lru.mode == UCS_RCACHE_LRU_DISABLED) {
        return;
    }
    if (!(region->lru_flags & UCS_RCACHE_LRU_FLAG_IN_LRU)) {
        return;
    }
    /* A used region cannot be evicted */
    if (rcache->lru.mode == UCS_RCACHE_LRU_LOCKED) {
        ucs_spin_lock(&rcache->lru.lock);
        ucs_rcache_region_lru_get_impl(rcache, region);
        ucs_spin_unlock(&rcache->lru.lock);
    } else {
        ucs_rcache_region_lru_get_impl(rcache, region);
    }
}

static UCS_F_ALWAYS_INLINE void
ucs_rcache_region_lru_put_impl(ucs_rcache_t *rcache, ucs_rcache_region_t *region)
{
    /* Another thread may have added it before the LRU lock was taken */
    if (region->lru_flags & UCS_RCACHE_LRU_FLAG_IN_LRU) {
        return;
    }

    ucs_rcache_region_trace(rcache, region, "lru add");
    ucs_list_add_tail(&rcache->lru.list, &region->lru_list);
    region->lru_flags |= UCS_RCACHE_LRU_FLAG_IN_LRU;
}

static UCS_F_ALWAYS_INLINE void
ucs_rcache_region_lru_put(ucs_rcache_t *rcache, ucs_rcache_region_t *region)
{
    if (rcache->lru.mode == UCS_RCACHE_LRU_DISABLED) {
        return;
    }
    if (region->lru_flags & UCS_RCACHE_LRU_FLAG_IN_LRU) {
        return;
    }
    /* When we finish using a region, it's a candidate for LRU eviction */
    if (rcache->lru.mode == UCS_RCACHE_LRU_LOCKED) {
        ucs_spin_lock(&rcache->lru.lock);
        ucs_rcache_region_lru_put_impl(rcache, region);
        ucs_spin_unlock(&rcache->lru.lock);
    } else {
        ucs_rcache_region_lru_put_impl(rcache, region);
    }
}

/* Find a region for use. The caller must protect the page table, and takes
   the reference */
static UCS_F_ALWAYS_INLINE ucs_rcache_region_t *
ucs_rcache_lookup_noref(ucs_rcache_t *rcache, void *address, size_t length,
                        size_t alignment, int prot)
{
    ucs_pgt_addr_t start = (uintptr_t)address;
    ucs_pgt_region_t *pgt_region;
    ucs_rcache_region_t *region;

    ucs_trace_func("rcache=%s, address=%p, length=%zu", rcache->name, address,
                   length);

    UCS_STATS_UPDATE_COUNTER(rcache->stats, UCS_RCACHE_GETS, 1);
    if (ucs_unlikely(!ucs_interval_tree_is_empty(&rcache->inv_tree))) {
        return NULL;
    }

    pgt_region = UCS_PROFILE_CALL(ucs_pgtable_lookup, &rcache->pgtable, start);
    if (ucs_unlikely(pgt_region == NULL)) {
        return NULL;
    }

    region = ucs_derived_of(pgt_region, ucs_rcache_region_t);
    if (((start + length) > region->super.end) ||
        !ucs_rcache_region_test(region, prot, alignment))
    {
        return NULL;
    }

    ucs_rcache_region_lru_get(rcache, region);
    UCS_STATS_UPDATE_COUNTER(rcache->stats, UCS_RCACHE_HITS_FAST, 1);
    return region;
}

static UCS_F_ALWAYS_INLINE ucs_rcache_region_t *
ucs_rcache_lookup_unsafe(ucs_rcache_t *rcache, void *address, size_t length,
                         size_t alignment, int prot)
{
    ucs_rcache_region_t *region;

    region = ucs_rcache_lookup_noref(rcache, address, length, alignment, prot);
    if (region != NULL) {
        region->refcount++;
    }

    return region;
}

static UCS_F_ALWAYS_INLINE ucs_rcache_region_t *
ucs_rcache_lookup(ucs_rcache_t *rcache, void *address, size_t length,
                  size_t alignment, int prot)
{
    ucs_rcache_region_t *region;

    ucs_rw_spinlock_read_lock(&rcache->pgt_lock);
    region = ucs_rcache_lookup_noref(rcache, address, length, alignment, prot);
    if (region != NULL) {
        /* Other readers may take a reference on the same region */
        ucs_rcache_region_hold(rcache, region);
    }

    ucs_rw_spinlock_read_unlock(&rcache->pgt_lock);
    return region;
}

static UCS_F_ALWAYS_INLINE void
ucs_rcache_region_put_unsafe(ucs_rcache_t *rcache, ucs_rcache_region_t *region)
{
    ucs_rcache_region_lru_put(rcache, region);

    ucs_assert(region->refcount > 0);
    if (ucs_unlikely(--region->refcount == 0)) {
        ucs_mem_region_destroy_internal(rcache, region, 0);
    }

    UCS_STATS_UPDATE_COUNTER(rcache->stats, UCS_RCACHE_PUTS, 1);
}

#endif
