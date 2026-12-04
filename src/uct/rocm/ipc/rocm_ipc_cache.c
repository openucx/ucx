/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2019. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "rocm_ipc_cache.h"
#include "rocm_ipc_iface.h"

#include <ucm/api/ucm.h>
#include <ucs/arch/atomic.h>
#include <ucs/async/async.h>
#include <ucs/datastruct/khash.h>
#include <ucs/debug/assert.h>
#include <ucs/debug/log.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/profile/profile.h>
#include <ucs/sys/ptr_arith.h>
#include <ucs/sys/string.h>
#include <ucs/sys/sys.h>
#include <ucs/type/init_once.h>
#include <ucs/type/rwlock.h>
#include <ucs/type/spinlock.h>

#include <stdbool.h>


typedef struct uct_rocm_ipc_cache_hash_key {
    pid_t        pid; /* PID of the process that owns the memory */
    ucs_sys_ns_t pid_ns; /* PID namespace of the owner process */
    int          dev_num; /* Device number the memory was allocated on */
} uct_rocm_ipc_cache_hash_key_t;

static UCS_F_ALWAYS_INLINE int
uct_rocm_ipc_cache_hash_equal(uct_rocm_ipc_cache_hash_key_t key1,
                              uct_rocm_ipc_cache_hash_key_t key2)
{
    return (key1.pid == key2.pid) && (key1.pid_ns == key2.pid_ns) &&
           (key1.dev_num == key2.dev_num);
}

static UCS_F_ALWAYS_INLINE khint32_t
uct_rocm_ipc_cache_hash_func(uct_rocm_ipc_cache_hash_key_t key)
{
    uint64_t value = key.pid ^ ((uint64_t)key.pid_ns << 32) ^
                     ((uint32_t)key.dev_num << 24);
    return kh_int64_hash_func(value);
}

KHASH_INIT(rocm_ipc_rem_cache, uct_rocm_ipc_cache_hash_key_t,
           uct_rocm_ipc_cache_t*, 1, uct_rocm_ipc_cache_hash_func,
           uct_rocm_ipc_cache_hash_equal);

/* Per-peer IPC handle caches. Caches are kept per (pid, pid_ns, dev_num). */
typedef struct uct_rocm_ipc_remote_cache {
    khash_t(rocm_ipc_rem_cache) hash;
    ucs_rw_spinlock_t           lock;
} uct_rocm_ipc_remote_cache_t;

static uct_rocm_ipc_remote_cache_t uct_rocm_ipc_remote_cache;

/* Runs before the registration cache (priority 1000). */
#define UCT_ROCM_IPC_MEM_EVENT_PRIO 100

/* Detach timer states, all below any valid handler ID */
#define UCT_ROCM_IPC_DETACH_TIMER_NONE -1 /* Deferral is disabled */
#define UCT_ROCM_IPC_DETACH_TIMER_INIT -2 /* Not started yet */

typedef struct uct_rocm_ipc_export {
    ucs_list_link_t list;
    uintptr_t       address;
    size_t          length;
    hsa_signal_t    signal;
    hsa_amd_ipc_signal_t ipc_signal;
} uct_rocm_ipc_export_t;


KHASH_MAP_INIT_INT64(rocm_ipc_exports, uct_rocm_ipc_export_t*);

static khash_t(rocm_ipc_exports) uct_rocm_ipc_exports;
static ucs_list_link_t   uct_rocm_ipc_export_retired;
static ucs_spinlock_t    uct_rocm_ipc_export_lock;
static ucs_init_once_t   uct_rocm_ipc_export_handler_once =
        UCS_INIT_ONCE_INITIALIZER;
static uint64_t          uct_rocm_ipc_export_seq;

/* Importer state for mappings whose owner freed the memory */
static ucs_init_once_t   uct_rocm_ipc_detach_timer_once =
        UCS_INIT_ONCE_INITIALIZER;
/* Detach timer handler ID, or one of the states below */
static int               uct_rocm_ipc_detach_timer_id =
        UCT_ROCM_IPC_DETACH_TIMER_INIT;
static ucs_time_t        uct_rocm_ipc_detach_delay;
static uint32_t          uct_rocm_ipc_detach_pending;


/* The state is published after the timer is set up, so a thread that observes
 * a started state also observes the timer configuration. */
static UCS_F_ALWAYS_INLINE int uct_rocm_ipc_detach_timer_get(void)
{
    return __atomic_load_n(&uct_rocm_ipc_detach_timer_id, __ATOMIC_ACQUIRE);
}

static void uct_rocm_ipc_detach_timer_set(int timer_id)
{
    __atomic_store_n(&uct_rocm_ipc_detach_timer_id, timer_id,
                     __ATOMIC_RELEASE);
}


uint64_t uct_rocm_ipc_export_next_seq(void)
{
    return ucs_atomic_fadd64(&uct_rocm_ipc_export_seq, 1) + 1;
}

/* Value the owner stores in the IPC signal of a released allocation. Keys
 * exported earlier carry a sequence that is not above it. */
static hsa_signal_value_t uct_rocm_ipc_export_free_value(void)
{
    return -(hsa_signal_value_t)ucs_atomic_fadd64(&uct_rocm_ipc_export_seq, 0);
}


static int
uct_rocm_ipc_signal_is_empty(const hsa_amd_ipc_signal_t *ipc_signal)
{
    size_t i;

    for (i = 0; i < ucs_static_array_size(ipc_signal->handle); ++i) {
        if (ipc_signal->handle[i] != 0) {
            return 0;
        }
    }

    return 1;
}

static void uct_rocm_ipc_export_destroy(uct_rocm_ipc_export_t *exp)
{
    if (exp->signal.handle != 0) {
        if (hsa_signal_destroy(exp->signal) != HSA_STATUS_SUCCESS) {
            ucs_warn("failed to destroy rocm ipc export signal for %p",
                     (void*)exp->address);
        }
    }

    ucs_free(exp);
}

/* An importer attaches the IPC signal before it maps memory. Therefore, after
 * the free event has been dispatched, every mapping that can delay hipFree
 * already holds its own signal reference and any thread may reap the export. */
static void uct_rocm_ipc_export_reap(void)
{
    uct_rocm_ipc_export_t *exp, *tmp;
    ucs_list_link_t destroy_list;

    ucs_list_head_init(&destroy_list);

    ucs_spin_lock(&uct_rocm_ipc_export_lock);
    ucs_list_for_each_safe(exp, tmp, &uct_rocm_ipc_export_retired, list) {
        ucs_list_del(&exp->list);
        ucs_list_add_tail(&destroy_list, &exp->list);
    }
    ucs_spin_unlock(&uct_rocm_ipc_export_lock);

    ucs_list_for_each_safe(exp, tmp, &destroy_list, list) {
        uct_rocm_ipc_export_destroy(exp);
    }
}

static void uct_rocm_ipc_export_mem_free_cb(ucm_event_type_t event_type,
                                            ucm_event_t *event, void *arg)
{
    uct_rocm_ipc_export_t *exp;
    khiter_t iter;
    uintptr_t address;
    int reaped = 0;

    if ((event_type != UCM_EVENT_MEM_TYPE_FREE) ||
        (event->mem_type.mem_type != UCS_MEMORY_TYPE_ROCM)) {
        return;
    }

    address = (uintptr_t)event->mem_type.address;

    /* Importers acquire a signal reference before mapping memory, so the
     * exported signal can be destroyed after this callback on any thread. */
    ucs_spin_lock(&uct_rocm_ipc_export_lock);
    iter = kh_get(rocm_ipc_exports, &uct_rocm_ipc_exports, address);
    if (iter != kh_end(&uct_rocm_ipc_exports)) {
        exp = kh_val(&uct_rocm_ipc_exports, iter);
        kh_del(rocm_ipc_exports, &uct_rocm_ipc_exports, iter);
        hsa_signal_store_screlease(exp->signal,
                                   uct_rocm_ipc_export_free_value());
        ucs_list_add_tail(&uct_rocm_ipc_export_retired, &exp->list);
        reaped = 1;
        ucs_debug("rocm ipc signal export %p length %zu", (void*)exp->address,
                  exp->length);
    }
    ucs_spin_unlock(&uct_rocm_ipc_export_lock);

    if (reaped) {
        uct_rocm_ipc_export_reap();
    }
}

static void uct_rocm_ipc_export_install_handler(void)
{
    ucs_status_t status;

    status = ucm_set_event_handler(UCM_EVENT_MEM_TYPE_FREE,
                                   UCT_ROCM_IPC_MEM_EVENT_PRIO,
                                   uct_rocm_ipc_export_mem_free_cb, NULL);
    if (status != UCS_OK) {
        ucs_diag("rocm ipc free handler not installed: %s",
                 ucs_status_string(status));
    }
}

void uct_rocm_ipc_export_init(void)
{
    if (!uct_rocm_ipc_signal_invalidate_enabled()) {
        return;
    }

    UCS_INIT_ONCE(&uct_rocm_ipc_export_handler_once) {
        uct_rocm_ipc_export_install_handler();
    }
}

ucs_status_t uct_rocm_ipc_export_add(uintptr_t address, size_t length,
                                     hsa_amd_ipc_signal_t *ipc_signal_p)
{
    uct_rocm_ipc_export_t *exp, *existing;
    hsa_status_t hsa_status;
    khiter_t iter;
    int ret;

    if (!uct_rocm_ipc_signal_invalidate_enabled()) {
        memset(ipc_signal_p, 0, sizeof(*ipc_signal_p));
        return UCS_OK;
    }

    uct_rocm_ipc_export_reap();

    ucs_spin_lock(&uct_rocm_ipc_export_lock);
    iter = kh_get(rocm_ipc_exports, &uct_rocm_ipc_exports, address);
    if (iter != kh_end(&uct_rocm_ipc_exports)) {
        *ipc_signal_p = kh_val(&uct_rocm_ipc_exports, iter)->ipc_signal;
        ucs_spin_unlock(&uct_rocm_ipc_export_lock);
        return UCS_OK;
    }
    ucs_spin_unlock(&uct_rocm_ipc_export_lock);

    exp = ucs_malloc(sizeof(*exp), "uct_rocm_ipc_export_t");
    if (exp == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    hsa_status = hsa_amd_signal_create(1, 0, NULL, HSA_AMD_SIGNAL_IPC,
                                       &exp->signal);
    if (hsa_status != HSA_STATUS_SUCCESS) {
        ucs_debug("failed to create rocm ipc signal for %p length %zu: %d",
                  (void*)address, length, hsa_status);
        ucs_free(exp);
        return UCS_ERR_IO_ERROR;
    }

    hsa_status = hsa_amd_ipc_signal_create(exp->signal, &exp->ipc_signal);
    if (hsa_status != HSA_STATUS_SUCCESS) {
        ucs_debug("failed to export rocm ipc signal for %p length %zu: %d",
                  (void*)address, length, hsa_status);
        hsa_signal_destroy(exp->signal);
        ucs_free(exp);
        return UCS_ERR_IO_ERROR;
    }

    exp->address     = address;
    exp->length      = length;

    ucs_spin_lock(&uct_rocm_ipc_export_lock);
    iter = kh_put(rocm_ipc_exports, &uct_rocm_ipc_exports, address, &ret);
    if (ret == UCS_KH_PUT_FAILED) {
        ucs_spin_unlock(&uct_rocm_ipc_export_lock);
        uct_rocm_ipc_export_destroy(exp);
        return UCS_ERR_NO_MEMORY;
    }

    if (ret != UCS_KH_PUT_KEY_PRESENT) {
        kh_val(&uct_rocm_ipc_exports, iter) = exp;
        *ipc_signal_p = exp->ipc_signal;
    } else {
        existing = kh_val(&uct_rocm_ipc_exports, iter);
        *ipc_signal_p = existing->ipc_signal;
    }
    ucs_spin_unlock(&uct_rocm_ipc_export_lock);

    if (ret == UCS_KH_PUT_KEY_PRESENT) {
        uct_rocm_ipc_export_destroy(exp);
    }

    return UCS_OK;
}

static void uct_rocm_ipc_export_cleanup(void)
{
    uct_rocm_ipc_export_t *exp, *tmp;
    ucs_list_link_t destroy_list;

    UCS_CLEANUP_ONCE(&uct_rocm_ipc_export_handler_once) {
        ucm_unset_event_handler(UCM_EVENT_MEM_TYPE_FREE,
                                uct_rocm_ipc_export_mem_free_cb, NULL);
    }

    ucs_list_head_init(&destroy_list);
    ucs_spin_lock(&uct_rocm_ipc_export_lock);
    kh_foreach_value(&uct_rocm_ipc_exports, exp, {
        hsa_signal_store_screlease(exp->signal,
                                   uct_rocm_ipc_export_free_value());
        ucs_list_add_tail(&destroy_list, &exp->list);
    })
    kh_clear(rocm_ipc_exports, &uct_rocm_ipc_exports);
    ucs_list_for_each_safe(exp, tmp, &uct_rocm_ipc_export_retired, list) {
        ucs_list_del(&exp->list);
        ucs_list_add_tail(&destroy_list, &exp->list);
    }
    ucs_spin_unlock(&uct_rocm_ipc_export_lock);

    ucs_list_for_each_safe(exp, tmp, &destroy_list, list) {
        uct_rocm_ipc_export_destroy(exp);
    }
}

static ucs_pgt_dir_t *uct_rocm_ipc_cache_pgt_dir_alloc(const ucs_pgtable_t *pgtable)
{
    void *ptr;
    int ret;

    ret =  ucs_posix_memalign(&ptr,
                              ucs_max(sizeof(void *), UCS_PGT_ENTRY_MIN_ALIGN),
                              sizeof(ucs_pgt_dir_t), "rocm_ipc_cache_pgdir");
    return (ret == 0) ? ptr : NULL;
}

static void uct_rocm_ipc_cache_pgt_dir_release(const ucs_pgtable_t *pgtable,
                                               ucs_pgt_dir_t *dir)
{
    ucs_free(dir);
}

static void
uct_rocm_ipc_cache_region_collect_callback(const ucs_pgtable_t *pgtable,
                                           ucs_pgt_region_t *pgt_region,
                                           void *arg)
{
    ucs_list_link_t *list = arg;
    uct_rocm_ipc_cache_region_t *region;

    region = ucs_derived_of(pgt_region, uct_rocm_ipc_cache_region_t);
    ucs_list_add_tail(list, &region->list);
}

static void
uct_rocm_ipc_cache_region_unref(uct_rocm_ipc_cache_region_t *region)
{
    if (ucs_atomic_fsub32(&region->refcount, 1) == 1) {
        ucs_free(region);
    }
}

static void uct_rocm_ipc_cache_detach(void *mapped_addr)
{
    if (hsa_amd_ipc_memory_detach(mapped_addr) != HSA_STATUS_SUCCESS) {
        ucs_warn("failed to unmap addr:%p", mapped_addr);
    }
}

/* Caller holds the remote-cache write lock. @a value is a nonpositive value
 * of the region's IPC signal. 0 carries no export sequence, for example when
 * another importer replaced the mapping. */
static void
uct_rocm_ipc_cache_region_set_owner_freed(uct_rocm_ipc_cache_region_t *region,
                                          hsa_signal_value_t value)
{
    ucs_assert(value <= 0);
    if (region->owner_free_seq == 0) {
        region->owner_free_seq = (value < 0) ? (uint64_t)-value : UINT64_MAX;
    }
}

/* Caller holds the remote-cache write lock. A pinned mapping is released by
 * the last unpin.
 * The KFD dma-buf import shares the exporter's GEM handle, so a detach deletes
 * that handle number again. If the owner freed the memory, the number may
 * already belong to its next allocation, whose first IPC export then fails.
 * Such mappings are detached once a key exported after the free is mapped, or
 * by the detach timer after the configured delay. The timer is not started in
 * legacy IPC mode, which does not share the handle. */
static void
uct_rocm_ipc_cache_region_release_mapping_locked(
        uct_rocm_ipc_cache_region_t *region)
{
    uct_rocm_ipc_cache_t *cache = region->cache;

    if ((region->pin_count > 0) || (region->mapped_addr == NULL)) {
        return;
    }

    /* Without the detach timer, nothing bounds the deferral. */
    if ((region->owner_free_seq != 0) &&
        (uct_rocm_ipc_detach_timer_get() >= 0)) {
        ucs_atomic_add32(&region->refcount, 1);
        region->detach_time = ucs_get_time();
        ucs_list_add_tail(&cache->detach_list, &region->detach_link);
        if (region->owner_free_seq != UINT64_MAX) {
            ucs_list_add_tail(&cache->detach_seq_list,
                              &region->detach_seq_link);
        }
        ucs_atomic_add32(&uct_rocm_ipc_detach_pending, 1);
        ucs_trace("%s: rocm ipc cache defer detach addr:%p mapped:%p seq:%lu",
                  cache->name, (void*)region->key.address, region->mapped_addr,
                  region->owner_free_seq);
        return;
    }

    uct_rocm_ipc_cache_detach(region->mapped_addr);
    region->mapped_addr = NULL;
}

/* Caller holds the remote-cache write lock. */
static void
uct_rocm_ipc_cache_detach_deferred_locked(uct_rocm_ipc_cache_region_t *region)
{
    ucs_list_del(&region->detach_link);
    if (region->owner_free_seq != UINT64_MAX) {
        ucs_list_del(&region->detach_seq_link);
    }
    ucs_atomic_sub32(&uct_rocm_ipc_detach_pending, 1);
    ucs_trace("%s: rocm ipc cache detach addr:%p mapped:%p seq:%lu",
              region->cache->name, (void*)region->key.address,
              region->mapped_addr, region->owner_free_seq);
    uct_rocm_ipc_cache_detach(region->mapped_addr);
    region->mapped_addr = NULL;
    uct_rocm_ipc_cache_region_unref(region);
}

/* Caller holds the remote-cache write lock. Detaches queued mappings freed
 * before the owner exported @a export_seq. The queue is in deferral order, so
 * a mapping behind a later free waits for a later key or for the timer. */
static void
uct_rocm_ipc_cache_detach_exported_locked(uct_rocm_ipc_cache_t *cache,
                                          uint64_t export_seq)
{
    uct_rocm_ipc_cache_region_t *region;

    while (!ucs_list_is_empty(&cache->detach_seq_list)) {
        region = ucs_list_head(&cache->detach_seq_list,
                               uct_rocm_ipc_cache_region_t, detach_seq_link);
        if (region->owner_free_seq >= export_seq) {
            break;
        }

        uct_rocm_ipc_cache_detach_deferred_locked(region);
    }
}

/* Caller holds the remote-cache write lock. Detaches queued mappings deferred
 * before @a queued_before. */
static void
uct_rocm_ipc_cache_detach_expired_locked(uct_rocm_ipc_cache_t *cache,
                                         ucs_time_t queued_before)
{
    uct_rocm_ipc_cache_region_t *region;

    while (!ucs_list_is_empty(&cache->detach_list)) {
        region = ucs_list_head(&cache->detach_list,
                               uct_rocm_ipc_cache_region_t, detach_link);
        if (region->detach_time >= queued_before) {
            break;
        }

        uct_rocm_ipc_cache_detach_deferred_locked(region);
    }
}

static void uct_rocm_ipc_cache_detach_timer_cb(int id,
                                               ucs_event_set_types_t events,
                                               void *arg)
{
    uct_rocm_ipc_cache_t *cache;
    ucs_time_t queued_before;

    if (ucs_atomic_cswap32(&uct_rocm_ipc_detach_pending, 0, 0) == 0) {
        return;
    }

    queued_before = ucs_get_time() - uct_rocm_ipc_detach_delay;
    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    kh_foreach_value(&uct_rocm_ipc_remote_cache.hash, cache, {
        uct_rocm_ipc_cache_detach_expired_locked(cache, queued_before);
    })
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
}

/* ROCr selects the IPC mode from this variable once per process. Exporter and
 * importer must use the same mode. A legacy import does not share the GEM
 * handle of the exporter, so its detach cannot delete a reused handle. */
static int uct_rocm_ipc_legacy_mode(void)
{
    const char *value = getenv("HSA_ENABLE_IPC_MODE_LEGACY");

    return (value != NULL) && !strcmp(value, "1");
}

/* Must not be called with the remote-cache lock held. */
static void uct_rocm_ipc_cache_detach_timer_start(void)
{
    ucs_time_t interval;
    ucs_status_t status;
    int timer_id;

    UCS_INIT_ONCE(&uct_rocm_ipc_detach_timer_once) {
        timer_id = UCT_ROCM_IPC_DETACH_TIMER_NONE;
        if (!uct_rocm_ipc_signal_invalidate_enabled()) {
            /* No owner release is observed */
        } else if (uct_rocm_ipc_legacy_mode()) {
            ucs_debug("rocm ipc legacy mode, freed mappings are detached "
                      "immediately");
        } else {
            uct_rocm_ipc_detach_delay =
                    ucs_time_from_sec(uct_rocm_ipc_signal_detach_delay());
            interval = ucs_max(uct_rocm_ipc_detach_delay / 2,
                               ucs_time_from_msec(1));
            status   = ucs_async_add_timer(UCS_ASYNC_MODE_THREAD_SPINLOCK,
                                           interval,
                                           uct_rocm_ipc_cache_detach_timer_cb,
                                           NULL, NULL, &timer_id);
            if (status != UCS_OK) {
                ucs_diag("rocm ipc detach timer not started, freed mappings "
                         "are detached immediately: %s",
                         ucs_status_string(status));
                timer_id = UCT_ROCM_IPC_DETACH_TIMER_NONE;
            }
        }
        uct_rocm_ipc_detach_timer_set(timer_id);
    }
}

static void uct_rocm_ipc_cache_detach_timer_stop(void)
{
    int timer_id;

    UCS_CLEANUP_ONCE(&uct_rocm_ipc_detach_timer_once) {
        timer_id = uct_rocm_ipc_detach_timer_get();
        uct_rocm_ipc_detach_timer_set(UCT_ROCM_IPC_DETACH_TIMER_NONE);
        if (timer_id >= 0) {
            ucs_async_remove_handler(timer_id, 1);
        }
    }
}

/* Caller holds the remote-cache write lock. On a successful claim the caller
 * must release the mapping. The claim winner destroys the IPC signal only when
 * no handler has taken ownership of it. */
static int
uct_rocm_ipc_cache_region_drop_locked(uct_rocm_ipc_cache_region_t *region,
                                      ucs_list_link_t *deferred)
{
    ucs_status_t status;

    if (ucs_atomic_cswap32(&region->deactivate, 0, 1) != 0) {
        return 0;
    }

    /* A registered handler owns the signal and destroys it when it runs. */
    if (!region->handler_armed) {
        region->retired_signal = region->signal;
        region->signal.handle = 0;
    }

    if (region->in_pgtable) {
        status = ucs_pgtable_remove(&region->cache->pgtable, &region->super);
        if (status != UCS_OK) {
            ucs_fatal("%s: failed to remove address:%p from cache (%s)",
                      region->cache->name, (void*)region->key.address,
                      ucs_status_string(status));
        }
        region->in_pgtable = 0;
    }

    ucs_trace("rocm ipc cache drop addr:%p mapped:%p",
              (void*)region->key.address, region->mapped_addr);
    ucs_list_add_tail(deferred, &region->list);
    return 1;
}

/* Caller holds the remote-cache write lock. A released signal, or a different
 * or overlapping IPC handle, proves that this mapping is stale. The owner may
 * have released the memory before its handler has run, so the release is
 * recorded here. Otherwise the handler is woken to release the reference it
 * holds on the region and its signal. */
static void
uct_rocm_ipc_cache_region_stale_drop_locked(uct_rocm_ipc_cache_region_t *region,
                                            ucs_list_link_t *deferred)
{
    hsa_signal_value_t value;

    if (region->signal.handle != 0) {
        value = hsa_signal_load_scacquire(region->signal);
        if ((value > 0) && region->handler_armed) {
            /* Wake the handler before the region is deactivated, so that it
             * takes the locked path. A failed exchange returns the release
             * stored by the owner meanwhile. */
            value = hsa_signal_cas_scacq_screl(region->signal, value, 0);
        }
        if (value <= 0) {
            uct_rocm_ipc_cache_region_set_owner_freed(region, value);
        }
    }

    if (uct_rocm_ipc_cache_region_drop_locked(region, deferred)) {
        uct_rocm_ipc_cache_region_release_mapping_locked(region);
    }
}

static void
uct_rocm_ipc_cache_region_signal_destroy(uct_rocm_ipc_cache_region_t *region,
                                         hsa_signal_t signal)
{
    if (signal.handle == 0) {
        return;
    }

    if (hsa_signal_destroy(signal) != HSA_STATUS_SUCCESS) {
        ucs_warn("failed to destroy rocm ipc cache signal for %p",
                 (void*)region->key.address);
    }
}

static void uct_rocm_ipc_cache_region_finalize(ucs_list_link_t *deferred)
{
    uct_rocm_ipc_cache_region_t *region, *tmp;

    ucs_list_for_each_safe(region, tmp, deferred, list) {
        ucs_list_del(&region->list);
        uct_rocm_ipc_cache_region_signal_destroy(region,
                                                 region->retired_signal);
        region->retired_signal.handle = 0;
        uct_rocm_ipc_cache_region_unref(region);
    }
}

static bool uct_rocm_ipc_cache_signal_cb(hsa_signal_value_t value, void *arg)
{
    uct_rocm_ipc_cache_region_t *region = arg;
    ucs_list_link_t deferred;
    hsa_signal_t signal = {.handle = 0};
    int claimed;

    if (ucs_atomic_cswap32(&region->handler_done, 0, 1) != 0) {
        return false;
    }

    ucs_list_head_init(&deferred);
    if (ucs_atomic_cswap32(&region->deactivate, 0, 0) != 0) {
        /* A stale or teardown drop already unlinked the region. */
        signal                = region->signal;
        region->signal.handle = 0;
        claimed               = 0;
    } else {
        ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
        claimed = uct_rocm_ipc_cache_region_drop_locked(region, &deferred);
        if (claimed) {
            uct_rocm_ipc_cache_region_set_owner_freed(region,
                                                      ucs_min(value, 0));
            uct_rocm_ipc_cache_region_release_mapping_locked(region);
        }
        if (region->signal.handle != 0) {
            signal                = region->signal;
            region->signal.handle = 0;
        }
        ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
    }

    uct_rocm_ipc_cache_region_signal_destroy(region, signal);
    if (claimed) {
        uct_rocm_ipc_cache_region_finalize(&deferred);
    }
    uct_rocm_ipc_cache_region_unref(region);
    return false;
}

static void
uct_rocm_ipc_cache_purge_collect_cb(const ucs_pgtable_t *pgtable,
                                    ucs_pgt_region_t *pgt_region, void *arg)
{
    ucs_list_link_t *list = arg;
    uct_rocm_ipc_cache_region_t *region;

    /* pgtable_purge has already unlinked the region. */
    region = ucs_derived_of(pgt_region, uct_rocm_ipc_cache_region_t);
    region->in_pgtable = 0;
    ucs_list_add_tail(list, &region->list);
}

static void uct_rocm_ipc_cache_purge(uct_rocm_ipc_cache_t *cache)
{
    uct_rocm_ipc_cache_region_t *region, *tmp;
    ucs_list_link_t region_list, deferred;

    ucs_list_head_init(&region_list);
    ucs_list_head_init(&deferred);

    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    ucs_pgtable_purge(&cache->pgtable, uct_rocm_ipc_cache_purge_collect_cb,
                      &region_list);
    ucs_list_for_each_safe(region, tmp, &region_list, list) {
        ucs_list_del(&region->list);
        uct_rocm_ipc_cache_region_stale_drop_locked(region, &deferred);
    }
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);

    uct_rocm_ipc_cache_region_finalize(&deferred);
    ucs_trace("%s: rocm ipc cache purged", cache->name);
}

static void
uct_rocm_ipc_cache_invalidate_regions(uct_rocm_ipc_cache_t *cache, void *from,
                                      void *to, ucs_list_link_t *deferred)
{
    ucs_list_link_t region_list;
    uct_rocm_ipc_cache_region_t *region, *tmp;

    ucs_list_head_init(&region_list);
    ucs_pgtable_search_range(&cache->pgtable, (ucs_pgt_addr_t)from,
                             (ucs_pgt_addr_t)to - 1,
                             uct_rocm_ipc_cache_region_collect_callback,
                             &region_list);
    ucs_list_for_each_safe(region, tmp, &region_list, list) {
        ucs_list_del(&region->list);
        uct_rocm_ipc_cache_region_stale_drop_locked(region, deferred);
    }
    ucs_trace("%s: closed memhandles in the range [%p..%p]", cache->name, from,
              to);
}

/* Caller holds the remote-cache write lock. The mapped region is returned
 * through @a region_p. A new region is also returned through
 * @a watch_region_p so the caller can arm its IPC signal after releasing the
 * lock. @a deferred receives regions whose signals must be destroyed. */
static ucs_status_t
uct_rocm_ipc_cache_map_region(uct_rocm_ipc_cache_t *cache,
                              uct_rocm_ipc_key_t *key,
                              uct_rocm_ipc_cache_region_t **region_p,
                              uct_rocm_ipc_cache_region_t **watch_region_p,
                              ucs_list_link_t *deferred)
{
    hsa_signal_t local_signal = {.handle = 0};
    ucs_status_t status;
    ucs_pgt_region_t *pgt_region;
    uct_rocm_ipc_cache_region_t *region;
    hsa_status_t hsa_status;
    void *mapped_addr;
    int ret;

    *watch_region_p = NULL;

    /* A per-cache lock would be needed only if the caller holds no lock or
     * just a read lock on the global remote-cache lock, allowing concurrent
     * access to this page table. */
    pgt_region = UCS_PROFILE_CALL(ucs_pgtable_lookup, &cache->pgtable,
                                  key->address);
    if (ucs_likely(pgt_region != NULL)) {
        region = ucs_derived_of(pgt_region, uct_rocm_ipc_cache_region_t);
        if (memcmp(&key->ipc, &region->key.ipc, sizeof(key->ipc)) == 0) {
            if ((region->signal.handle == 0) ||
                (hsa_signal_load_scacquire(region->signal) > 0)) {
                ucs_trace("%s: rocm_ipc cache hit addr:%p size:%lu region:"
                          UCS_PGT_REGION_FMT,
                          cache->name, (void*)key->address, key->length,
                          UCS_PGT_REGION_ARG(&region->super));

                *region_p = region;
                return UCS_OK;
            }

            ucs_trace("%s: rocm_ipc cache remove invalidated region:"
                      UCS_PGT_REGION_FMT,
                      cache->name, UCS_PGT_REGION_ARG(&region->super));
        } else {
            ucs_trace("%s: rocm_ipc cache remove stale region:"
                      UCS_PGT_REGION_FMT " new_addr:%p new_size:%lu",
                      cache->name, UCS_PGT_REGION_ARG(&region->super),
                      (void*)key->address, key->length);
        }

        uct_rocm_ipc_cache_region_stale_drop_locked(region, deferred);
    }

    if (uct_rocm_ipc_signal_invalidate_enabled() &&
        !uct_rocm_ipc_signal_is_empty(&key->ipc_signal)) {
        /* Acquire the signal reference before mapping memory. Once the
         * mapping exists, the exporter may be blocked in hipFree and may
         * destroy its signal reference after dispatching the free event. */
        hsa_status = hsa_amd_ipc_signal_attach(&key->ipc_signal,
                                               &local_signal);
        if (hsa_status != HSA_STATUS_SUCCESS) {
            if (hsa_status == HSA_STATUS_ERROR_INVALID_ARGUMENT) {
                ucs_debug("%s: rocm ipc buffer %p already released by the owner",
                          cache->name, (void*)key->address);
                status = UCS_ERR_INVALID_ADDR;
            } else {
                ucs_error("%s: failed to attach rocm ipc signal for %p: %d",
                          cache->name, (void*)key->address, hsa_status);
                status = UCS_ERR_IO_ERROR;
            }
            goto err;
        }

        if (hsa_signal_load_scacquire(local_signal) <= 0) {
            ucs_debug("%s: rocm ipc buffer %p already released by the owner",
                      cache->name, (void*)key->address);
            status = UCS_ERR_INVALID_ADDR;
            goto err_destroy_signal;
        }
    }

    hsa_status = hsa_amd_ipc_memory_attach(&key->ipc, key->length, 0, NULL,
                                           &mapped_addr);
    if (ucs_unlikely(hsa_status != HSA_STATUS_SUCCESS)) {
        ucs_error("%s: failed to open ipc mem handle. addr:%p len:%lu hsa_status:%d",
                  cache->name, (void*)key->address, key->length, hsa_status);
        status = UCS_ERR_INVALID_ADDR;
        goto err_destroy_signal;
    }

    ret = ucs_posix_memalign((void**)&region,
                             ucs_max(sizeof(void*), UCS_PGT_ENTRY_MIN_ALIGN),
                             sizeof(uct_rocm_ipc_cache_region_t),
                             "uct_rocm_ipc_cache_region");
    if (ret != 0) {
        ucs_warn("failed to allocate uct_rocm_ipc_cache region");
        if (hsa_amd_ipc_memory_detach(mapped_addr) != HSA_STATUS_SUCCESS) {
            ucs_fatal("failed to unmap addr:%p", mapped_addr);
        }
        status = UCS_ERR_NO_MEMORY;
        goto err_destroy_signal;
    }

    region->super.start           =
            ucs_align_down_pow2(key->address, UCS_PGT_ADDR_ALIGN);
    region->super.end             =
            ucs_align_up_pow2(key->address + key->length, UCS_PGT_ADDR_ALIGN);
    region->key                   = *key;
    region->mapped_addr           = mapped_addr;
    region->cache                 = cache;
    region->signal                = local_signal;
    region->retired_signal.handle = 0;
    region->refcount              = 1;
    region->deactivate            = 0;
    region->handler_done          = 0;
    region->handler_armed         = 0;
    region->owner_free_seq        = 0;
    region->detach_time           = 0;
    region->pin_count             = 0;
    region->in_pgtable            = 0;

    status = UCS_PROFILE_CALL(ucs_pgtable_insert, &cache->pgtable,
                              &region->super);
    if (status == UCS_ERR_ALREADY_EXISTS) {
        /* Overlap means the source freed the memory. Drop it and retry. */
        uct_rocm_ipc_cache_invalidate_regions(cache, (void*)region->super.start,
                                              (void*)region->super.end,
                                              deferred);
        status = UCS_PROFILE_CALL(ucs_pgtable_insert, &cache->pgtable,
                                  &region->super);
    }
    if (status != UCS_OK) {
        ucs_error("%s: failed to insert region:" UCS_PGT_REGION_FMT
                  " size:%lu :%s",
                  cache->name, UCS_PGT_REGION_ARG(&region->super), key->length,
                  ucs_status_string(status));
        if (hsa_amd_ipc_memory_detach(mapped_addr) != HSA_STATUS_SUCCESS) {
            ucs_fatal("failed to unmap addr:%p", mapped_addr);
        }
        ucs_free(region);
        goto err_destroy_signal;
    }

    region->in_pgtable = 1;
    *region_p          = region;
    if (local_signal.handle != 0) {
        *watch_region_p = region;
    }
    ucs_trace("%s: rocm_ipc cache new region:" UCS_PGT_REGION_FMT " size:%lu",
              cache->name, UCS_PGT_REGION_ARG(&region->super), key->length);
    return UCS_OK;

err_destroy_signal:
    if ((local_signal.handle != 0) &&
        (hsa_signal_destroy(local_signal) != HSA_STATUS_SUCCESS)) {
        ucs_warn("%s: failed to destroy rocm ipc signal for %p", cache->name,
                 (void*)key->address);
    }
err:
    return status;
}

ucs_status_t uct_rocm_ipc_create_cache(uct_rocm_ipc_cache_t **cache,
                                       const char *name)
{
    ucs_status_t status;
    uct_rocm_ipc_cache_t *cache_desc;

    cache_desc = ucs_malloc(sizeof(uct_rocm_ipc_cache_t), "uct_rocm_ipc_cache_t");
    if (cache_desc == NULL) {
        ucs_error("failed to allocate memory for rocm_ipc cache");
        return UCS_ERR_NO_MEMORY;
    }

    status = ucs_pgtable_init(&cache_desc->pgtable,
                              uct_rocm_ipc_cache_pgt_dir_alloc,
                              uct_rocm_ipc_cache_pgt_dir_release);
    if (status != UCS_OK) {
        goto err;
    }

    cache_desc->name = ucs_strdup(name, "rocm_ipc_cache_name");
    if (cache_desc->name == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_cleanup_pgtable;
    }

    ucs_list_head_init(&cache_desc->detach_list);
    ucs_list_head_init(&cache_desc->detach_seq_list);
    *cache = cache_desc;
    return UCS_OK;

err_cleanup_pgtable:
    ucs_pgtable_cleanup(&cache_desc->pgtable);
err:
    ucs_free(cache_desc);
    return status;
}

/* Look up the per-peer cache for the given hash key, creating it on first use.
 * Caller must hold the remote cache write lock. */
static ucs_status_t
uct_rocm_ipc_remote_cache_get(uct_rocm_ipc_cache_hash_key_t key,
                              uct_rocm_ipc_cache_t **cache_p)
{
    khash_t(rocm_ipc_rem_cache) *hash = &uct_rocm_ipc_remote_cache.hash;
    uct_rocm_ipc_cache_t *cache;
    char target_name[64];
    ucs_status_t status;
    khint_t it;
    int ret;

    it = kh_get(rocm_ipc_rem_cache, hash, key);
    if (ucs_likely(it != kh_end(hash))) {
        *cache_p = kh_val(hash, it);
        return UCS_OK;
    }

    it = kh_put(rocm_ipc_rem_cache, hash, key, &ret);
    if (ret == UCS_KH_PUT_FAILED) {
        ucs_error("failed to allocate rocm_ipc remote_cache hash entry");
        return UCS_ERR_NO_MEMORY;
    }

    ucs_snprintf_safe(target_name, sizeof(target_name), "dest:%d:%u:%d",
                      (int)key.pid, key.pid_ns, key.dev_num);
    status = uct_rocm_ipc_create_cache(&cache, target_name);
    if (status != UCS_OK) {
        kh_del(rocm_ipc_rem_cache, hash, it);
        ucs_error("failed to create rocm ipc cache: %s",
                  ucs_status_string(status));
        return status;
    }

    kh_val(hash, it) = cache;
    *cache_p         = cache;
    return UCS_OK;
}

static ucs_status_t
uct_rocm_ipc_cache_region_watch(uct_rocm_ipc_cache_region_t *region)
{
    hsa_signal_t signal = {.handle = 0};
    hsa_signal_value_t value;
    hsa_status_t hsa_status;
    ucs_list_link_t deferred;
    ucs_status_t status;

    ucs_list_head_init(&deferred);
    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    if ((ucs_atomic_cswap32(&region->deactivate, 0, 0) != 0) ||
        (region->signal.handle == 0) ||
        region->handler_armed) {
        /* The mapping was claimed before the handler existed. */
        ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
        status = UCS_ERR_INVALID_ADDR;
        goto out_unref;
    }
    region->handler_armed = 1;
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);

    ucs_atomic_add32(&region->refcount, 1);
    hsa_status = hsa_amd_signal_async_handler(region->signal,
                                              HSA_SIGNAL_CONDITION_LT, 1,
                                              uct_rocm_ipc_cache_signal_cb,
                                              region);
    if (hsa_status != HSA_STATUS_SUCCESS) {
        ucs_error("%s: failed to arm rocm ipc signal for %p: %d",
                  region->cache->name, (void*)region->key.address, hsa_status);
        ucs_atomic_fadd32(&region->refcount, (uint32_t)-1);
        status = UCS_ERR_IO_ERROR;
        goto drop_mapping;
    }

    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    if (ucs_atomic_cswap32(&region->deactivate, 0, 0) != 0) {
        /* The handler owns both its region reference and the signal. */
        ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
        status = UCS_ERR_INVALID_ADDR;
        goto out_unref;
    }

    value = hsa_signal_load_scacquire(region->signal);
    if (value <= 0) {
        if (uct_rocm_ipc_cache_region_drop_locked(region, &deferred)) {
            uct_rocm_ipc_cache_region_set_owner_freed(region, value);
            uct_rocm_ipc_cache_region_release_mapping_locked(region);
        }
        status = UCS_ERR_INVALID_ADDR;
    } else {
        status = UCS_OK;
    }
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
    uct_rocm_ipc_cache_region_finalize(&deferred);
    goto out_unref;

drop_mapping:
    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    signal                = region->signal;
    region->signal.handle = 0;
    if (uct_rocm_ipc_cache_region_drop_locked(region, &deferred)) {
        uct_rocm_ipc_cache_region_release_mapping_locked(region);
    }
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
    uct_rocm_ipc_cache_region_signal_destroy(region, signal);
    uct_rocm_ipc_cache_region_finalize(&deferred);
out_unref:
    /* Drops the reference taken before the watcher was called. The handler
     * reference, once arming succeeds, belongs to the signal callback. */
    uct_rocm_ipc_cache_region_unref(region);
    return status;
}

ucs_status_t
uct_rocm_ipc_cache_map_memhandle(uct_rocm_ipc_key_t *key, void **mapped_addr,
                                 uct_rocm_ipc_cache_region_t **region_p)
{
    uct_rocm_ipc_cache_hash_key_t hash_key = {key->pid, key->pid_ns,
                                              key->dev_num};
    uct_rocm_ipc_cache_region_t *watch_region = NULL;
    uct_rocm_ipc_cache_region_t *pinned       = NULL;
    uct_rocm_ipc_cache_region_t *region;
    uct_rocm_ipc_cache_t *cache;
    ucs_list_link_t deferred;
    ucs_status_t status;
    void *mapped;

    /* The timer must exist before any region can be deferred. */
    if (ucs_unlikely(uct_rocm_ipc_detach_timer_get() ==
                     UCT_ROCM_IPC_DETACH_TIMER_INIT)) {
        uct_rocm_ipc_cache_detach_timer_start();
    }

    ucs_list_head_init(&deferred);
    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    status = uct_rocm_ipc_remote_cache_get(hash_key, &cache);
    if (status == UCS_OK) {
        if (ucs_unlikely(!ucs_list_is_empty(&cache->detach_seq_list))) {
            uct_rocm_ipc_cache_detach_exported_locked(cache, key->export_seq);
        }
        status = uct_rocm_ipc_cache_map_region(cache, key, &region,
                                               &watch_region, &deferred);
    }
    if (status == UCS_OK) {
        mapped = region->mapped_addr;
        if (watch_region != NULL) {
            /* Keep the region alive until its IPC signal is armed. */
            ucs_atomic_add32(&watch_region->refcount, 1);
        }
        if (region_p != NULL) {
            ++region->pin_count;
            ucs_atomic_add32(&region->refcount, 1);
            pinned = region;
        }
    }
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);

    uct_rocm_ipc_cache_region_finalize(&deferred);
    if ((status == UCS_OK) && (watch_region != NULL)) {
        status = uct_rocm_ipc_cache_region_watch(watch_region);
    }
    if (status != UCS_OK) {
        if (pinned != NULL) {
            uct_rocm_ipc_cache_unpin(pinned);
        }
        return status;
    }

    *mapped_addr = mapped;
    if (region_p != NULL) {
        *region_p = pinned;
    }
    return UCS_OK;
}

void uct_rocm_ipc_cache_unpin(uct_rocm_ipc_cache_region_t *region)
{
    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    ucs_assert(region->pin_count > 0);
    if ((--region->pin_count == 0) &&
        (ucs_atomic_cswap32(&region->deactivate, 0, 0) != 0)) {
        uct_rocm_ipc_cache_region_release_mapping_locked(region);
    }
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);

    uct_rocm_ipc_cache_region_unref(region);
}

void uct_rocm_ipc_destroy_cache(uct_rocm_ipc_cache_t *cache)
{
    uct_rocm_ipc_cache_purge(cache);
    ucs_rw_spinlock_write_lock(&uct_rocm_ipc_remote_cache.lock);
    uct_rocm_ipc_cache_detach_expired_locked(cache, UCS_TIME_INFINITY);
    ucs_rw_spinlock_write_unlock(&uct_rocm_ipc_remote_cache.lock);
    ucs_pgtable_cleanup(&cache->pgtable);
    ucs_free(cache->name);
    ucs_free(cache);
}

UCS_STATIC_INIT
{
    ucs_status_t status;

    ucs_rw_spinlock_init(&uct_rocm_ipc_remote_cache.lock);
    kh_init_inplace(rocm_ipc_rem_cache, &uct_rocm_ipc_remote_cache.hash);

    status = ucs_spinlock_init(&uct_rocm_ipc_export_lock, 0);
    if (status != UCS_OK) {
        ucs_fatal("failed to initialize rocm ipc export lock");
    }
    kh_init_inplace(rocm_ipc_exports, &uct_rocm_ipc_exports);
    ucs_list_head_init(&uct_rocm_ipc_export_retired);
}

UCS_STATIC_CLEANUP
{
    uct_rocm_ipc_cache_t *cache;

    uct_rocm_ipc_cache_detach_timer_stop();
    uct_rocm_ipc_export_cleanup();
    kh_foreach_value(&uct_rocm_ipc_remote_cache.hash, cache,
                     { uct_rocm_ipc_destroy_cache(cache); })
    kh_destroy_inplace(rocm_ipc_rem_cache, &uct_rocm_ipc_remote_cache.hash);
    kh_destroy_inplace(rocm_ipc_exports, &uct_rocm_ipc_exports);
    ucs_rw_spinlock_cleanup(&uct_rocm_ipc_remote_cache.lock);
    ucs_spinlock_destroy(&uct_rocm_ipc_export_lock);
}
