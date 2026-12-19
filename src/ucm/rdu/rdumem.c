/**
 * Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "rdumem.h"

#include <ucm/event/event.h>
#include <ucm/util/log.h>
#include <ucm/util/reloc.h>
#include <ucm/util/replace.h>
#include <ucm/util/khash_safe.h>
#include <ucs/sys/compiler.h>
#include <ucs/sys/math.h>
#include <ucs/sys/preprocessor.h>

#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>


static const char *ucm_rdu_devmem_libs[] = UCX_RDU_DEVMEM_LIBS;


typedef void *(*ucm_rdu_malloc_func_t)(uint32_t rdu_id, size_t size,
                                       int mem_type);
typedef void (*ucm_rdu_free_func_t)(uint32_t rdu_id, void *ptr);
typedef void (*ucm_rdu_foreach_cb_t)(const void *va, size_t size,
                                     uint32_t rdu_id, void *arg);
typedef void (*ucm_rdu_foreach_func_t)(ucm_rdu_foreach_cb_t cb, void *arg);
typedef void (*ucm_rdu_mapping_cb_t)(const void *bar2_va, size_t size,
                                     uint32_t rdu_id, bool mapped, void *arg);
typedef int (*ucm_rdu_add_mapping_hook_func_t)(ucm_rdu_mapping_cb_t cb,
                                               void *arg);
typedef void (*ucm_rdu_foreach_mapping_func_t)(ucm_rdu_mapping_cb_t cb,
                                               void *arg);

typedef struct {
    const void *ptr;
    size_t     size;
} ucm_rdu_find_alloc_ctx_t;


#define ucm_rdu_ptr_hash(_ptr) kh_int64_hash_func((uintptr_t)(_ptr))
KHASH_INIT(ucm_rdu_ptr_size, const void*, size_t, 1, ucm_rdu_ptr_hash,
           kh_int64_hash_equal)


/* Sizes of the allocations made through the hook, so releasing a buffer does
 * not walk all the allocations of the runtime */
static pthread_mutex_t ucm_rdu_ptrs_lock = PTHREAD_MUTEX_INITIALIZER;
static khash_t(ucm_rdu_ptr_size) ucm_rdu_ptrs;


/* Cached value of a function which the loaded runtime library does not
 * provide */
#define UCM_RDU_FUNC_NOT_FOUND ((void*)-1)


/*
 * Look up a symbol of the runtime library.  The library may have been loaded
 * with RTLD_LOCAL, so its symbols are not necessarily in the global scope; open
 * it by name without loading it, and fall back to the global scope.  Set
 * *lib_loaded_p if the runtime library is loaded.
 */
static void *ucm_rdu_dlsym(const char *symbol, int *lib_loaded_p)
{
    void *func_ptr = NULL;
    size_t i;
    void *dl;

    *lib_loaded_p = 0;
    for (i = 0;
         (i < ucs_static_array_size(ucm_rdu_devmem_libs)) && (func_ptr == NULL);
         ++i) {
        dl = dlopen(ucm_rdu_devmem_libs[i],
                    RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
        if (dl != NULL) {
            *lib_loaded_p = 1;
            func_ptr      = dlsym(dl, symbol);
            dlclose(dl);
        }
    }

    if (func_ptr == NULL) {
        func_ptr = dlsym(RTLD_DEFAULT, symbol);
    }

    return func_ptr;
}

/*
 * Return a function of the runtime library, looking it up on first use, or
 * NULL if the library does not provide it.  The result is cached once the
 * function is found, or once the library is loaded without it, so a missing
 * optional function is not looked up again on every call.
 */
static void *ucm_rdu_get_func(const char *symbol, void **func_ptr_p)
{
    void *func_ptr = *func_ptr_p;
    int lib_loaded;

    if (ucs_unlikely(func_ptr == NULL)) {
        pthread_mutex_lock(&ucm_reloc_get_orig_lock);
        ucm_reloc_get_orig_thread = pthread_self();
        func_ptr                  = *func_ptr_p;
        if (func_ptr == NULL) {
            func_ptr = ucm_rdu_dlsym(symbol, &lib_loaded);
            if (func_ptr != NULL) {
                *func_ptr_p = func_ptr;
            } else if (lib_loaded) {
                *func_ptr_p = UCM_RDU_FUNC_NOT_FOUND;
            }
        }
        ucm_reloc_get_orig_thread = (pthread_t)-1;
        pthread_mutex_unlock(&ucm_reloc_get_orig_lock);
    }

    return (func_ptr == UCM_RDU_FUNC_NOT_FOUND) ? NULL : func_ptr;
}

/*
 * Return the original function, looking it up on first use.
 */
static void *ucm_rdu_get_orig(const char *symbol, void **func_ptr_p)
{
    void *func_ptr = ucm_rdu_get_func(symbol, func_ptr_p);

    if (func_ptr == NULL) {
        ucm_fatal("could not find address of original %s()", symbol);
    }

    return func_ptr;
}

/*
 * Return rdu_foreach_alloc(), or NULL if the runtime library does not provide
 * it.  Without it the RDU memory domain is not available, so these events are
 * not used.
 */
static ucm_rdu_foreach_func_t ucm_rdu_get_foreach_alloc(void)
{
    static void *func_ptr = NULL;

    return (ucm_rdu_foreach_func_t)ucm_rdu_get_func("rdu_foreach_alloc",
                                                    &func_ptr);
}

static void
ucm_rdu_find_alloc_cb(const void *va, size_t size, uint32_t rdu_id, void *arg)
{
    ucm_rdu_find_alloc_ctx_t *ctx = arg;

    if (va == ctx->ptr) {
        ctx->size = size;
    }
}

static void ucm_rdu_add_alloc(const void *ptr, size_t size)
{
    khiter_t iter;
    int ret;

    pthread_mutex_lock(&ucm_rdu_ptrs_lock);
    iter = kh_put(ucm_rdu_ptr_size, &ucm_rdu_ptrs, ptr, &ret);
    if (ret != UCS_KH_PUT_FAILED) {
        kh_value(&ucm_rdu_ptrs, iter) = size;
    } else {
        ucm_debug("failed to record the size of RDU buffer %p", ptr);
    }
    pthread_mutex_unlock(&ucm_rdu_ptrs_lock);
}

static int ucm_rdu_remove_alloc(const void *ptr, size_t *size_p)
{
    khiter_t iter;
    int found;

    pthread_mutex_lock(&ucm_rdu_ptrs_lock);
    iter  = kh_get(ucm_rdu_ptr_size, &ucm_rdu_ptrs, ptr);
    found = (iter != kh_end(&ucm_rdu_ptrs));
    if (found) {
        *size_p = kh_value(&ucm_rdu_ptrs, iter);
        kh_del(ucm_rdu_ptr_size, &ucm_rdu_ptrs, iter);
    }
    pthread_mutex_unlock(&ucm_rdu_ptrs_lock);

    return found;
}

static size_t ucm_rdu_get_alloc_size(const void *ptr)
{
    ucm_rdu_find_alloc_ctx_t ctx = {ptr, 1}; /* minimal size by default */
    ucm_rdu_foreach_func_t foreach_alloc;

    /* Buffers allocated before the hook was installed are not recorded, so
     * ask the runtime for their size */
    if (ucm_rdu_remove_alloc(ptr, &ctx.size)) {
        return ctx.size;
    }

    foreach_alloc = ucm_rdu_get_foreach_alloc();
    if (foreach_alloc != NULL) {
        foreach_alloc(ucm_rdu_find_alloc_cb, &ctx);
    } else {
        ucm_debug("rdu_foreach_alloc is not found, assuming size %zu for %p",
                  ctx.size, ptr);
    }

    return ctx.size;
}

void *ucm_rdu_malloc(uint32_t rdu_id, size_t size, int mem_type)
{
    static void *orig_func_ptr = NULL;
    ucm_rdu_malloc_func_t orig_func;
    void *ptr;

    orig_func = (ucm_rdu_malloc_func_t)ucm_rdu_get_orig("rdu_malloc",
                                                        &orig_func_ptr);

    ucm_event_enter();

    ptr = orig_func(rdu_id, size, mem_type);
    if (ptr != NULL) {
        ucm_trace("ucm_rdu_malloc(rdu_id=%u size=%zu)=%p", rdu_id, size, ptr);
        /* Report the type as unknown, so the memory type cache asks the RDU
         * memory domain for the type and the device of the buffer */
        ucm_rdu_add_alloc(ptr, size);
        ucm_dispatch_mem_type_alloc(ptr, size, UCS_MEMORY_TYPE_UNKNOWN,
                                    UCS_MEM_FLAG_REGISTRABLE);
    }

    ucm_event_leave();
    return ptr;
}

void ucm_rdu_free(uint32_t rdu_id, void *ptr)
{
    static void *orig_func_ptr = NULL;
    ucm_rdu_free_func_t orig_func;
    size_t size;

    orig_func = (ucm_rdu_free_func_t)ucm_rdu_get_orig("rdu_free",
                                                      &orig_func_ptr);

    ucm_event_enter();

    ucm_trace("ucm_rdu_free(rdu_id=%u ptr=%p)", rdu_id, ptr);

    /* The runtime keeps the address range mapped and later reuses it, so
     * invalidate cached information before releasing it. The range stays in
     * the RDU device mapping, and may stay mapped to RDU memory and be reused
     * without another event (e.g. for a tensor mapped by the runtime), so
     * report it again as memory of unknown type, as it was reported when the
     * device mapping was found. Unmapping its ATR slot, if this releases the
     * last mapping in it, removes it. */
    if (ptr != NULL) {
        size = ucm_rdu_get_alloc_size(ptr);
        ucm_dispatch_mem_type_free(ptr, size, UCS_MEMORY_TYPE_UNKNOWN);
        ucm_dispatch_mem_type_alloc(ptr, size, UCS_MEMORY_TYPE_UNKNOWN,
                                    UCS_MEM_FLAG_REGISTRABLE);
    }

    orig_func(rdu_id, ptr);

    ucm_event_leave();
}

void *ucm_override_rdu_malloc(uint32_t rdu_id, size_t size, int mem_type)
{
    if (ucs_unlikely(ucm_reloc_get_orig_thread == pthread_self())) {
        return NULL;
    }

    return ucm_rdu_malloc(rdu_id, size, mem_type);
}

void ucm_override_rdu_free(uint32_t rdu_id, void *ptr)
{
    if (ucs_unlikely(ucm_reloc_get_orig_thread == pthread_self())) {
        return;
    }

    ucm_rdu_free(rdu_id, ptr);
}

/*
 * Called by the runtime when an ATR slot of an RDU's BAR2 aperture takes its
 * first mapping (mapped) or drops its last one. The VA of a slot stays mapped
 * in the process, so this is how a VA starts or stops reaching RDU memory, as
 * cuMemMap() and cuMemUnmap() do for CUDA virtual memory: report it the same
 * way, with an unknown memory type, so the memory type cache asks the RDU
 * memory domain for the type and the device of the memory.
 *
 * The runtime calls it with its ATR table lock held, and the handlers do not
 * call the runtime. The event lock is held while the handlers run, so a
 * handler removed by another thread is not released under them.
 */
static void ucm_rdu_mapping_changed(const void *bar2_va, size_t size,
                                    uint32_t rdu_id, bool mapped, void *arg)
{
    ucm_trace("rdu%u BAR2 slot %p..%p %s", rdu_id, bar2_va,
              UCS_PTR_BYTE_OFFSET(bar2_va, size),
              mapped ? "mapped" : "unmapped");

    ucm_event_enter();
    if (mapped) {
        ucm_dispatch_mem_type_alloc((void*)bar2_va, size,
                                    UCS_MEMORY_TYPE_UNKNOWN,
                                    UCS_MEM_FLAG_REGISTRABLE);
    } else {
        ucm_dispatch_mem_type_free((void*)bar2_va, size,
                                   UCS_MEMORY_TYPE_UNKNOWN);
    }
    ucm_event_leave();
}

/*
 * Ask the runtime to report the mappings of BAR2 ATR slots. This is done once
 * the runtime library is loaded, so it is retried by every installation, and
 * after every dlopen() once the events are installed, until then. Runtimes
 * without this function report only allocations and releases of rdu_malloc(),
 * through the relocation hooks.
 *
 * The hook is never removed: the runtime may call it until the process exits,
 * and this module and libucm are not unloaded (they are loaded with
 * RTLD_NODELETE).
 */
static void ucm_rdu_add_mapping_hook(void)
{
    static void *add_func_ptr     = NULL;
    static void *foreach_func_ptr = NULL;
    static int hook_added         = 0;
    ucm_rdu_add_mapping_hook_func_t add_func;
    ucm_rdu_foreach_mapping_func_t foreach_func;
    int ret;

    if (hook_added) {
        return;
    }

    add_func     = (ucm_rdu_add_mapping_hook_func_t)
            ucm_rdu_get_func("rdu_add_bar2_mapping_hook", &add_func_ptr);
    foreach_func = (ucm_rdu_foreach_mapping_func_t)
            ucm_rdu_get_func("rdu_foreach_bar2_mapping", &foreach_func_ptr);
    if ((add_func == NULL) || (foreach_func == NULL)) {
        ucm_debug("BAR2 mapping hooks are not available");
        return;
    }

    ret = add_func(ucm_rdu_mapping_changed, NULL);
    if (ret != 0) {
        ucm_diag("failed to add BAR2 mapping hook: %d", ret);
        return;
    }

    /* Report the slots mapped before the hook was added; a slot mapped in
     * between may be reported twice, which is harmless */
    foreach_func(ucm_rdu_mapping_changed, NULL);

    ucm_debug("BAR2 mapping hook is ready");
    hook_added = 1;
}

static ucm_reloc_patch_t patches[] = {{UCS_PP_MAKE_STRING(rdu_malloc),
                                       ucm_override_rdu_malloc},
                                      {UCS_PP_MAKE_STRING(rdu_free),
                                       ucm_override_rdu_free},
                                      {NULL, NULL}};

/* Taken after ucm_reloc_get_orig_lock: looking up a runtime function takes that
 * lock, and another thread may call dlopen() with it held, which calls
 * ucm_rdumem_dlopen_cb() */
static pthread_mutex_t ucm_rdumem_install_mutex = PTHREAD_MUTEX_INITIALIZER;

/* Next relocation patch to install: a patch is added to the list of the
 * relocation patches when it is installed, so it must not be installed again */
static ucm_reloc_patch_t *ucm_rdumem_next_patch = patches;

/* Whether the memory type events were installed */
static int ucm_rdumem_events_installed = 0;

/* Set while this thread adds the BAR2 mapping hook: looking up the runtime
 * functions calls dlopen(), which must not add it again */
static __thread int ucm_rdumem_in_add_hook = 0;

static void ucm_rdumem_lock(void)
{
    pthread_mutex_lock(&ucm_reloc_get_orig_lock);
    pthread_mutex_lock(&ucm_rdumem_install_mutex);
}

static void ucm_rdumem_unlock(void)
{
    pthread_mutex_unlock(&ucm_rdumem_install_mutex);
    pthread_mutex_unlock(&ucm_reloc_get_orig_lock);
}

/* Called with ucm_rdumem_lock() held */
static void ucm_rdumem_add_mapping_hook(void)
{
    ucm_rdumem_in_add_hook = 1;
    ucm_rdu_add_mapping_hook();
    ucm_rdumem_in_add_hook = 0;
}

static ucs_status_t ucm_rdumem_install(int events)
{
    ucs_status_t status = UCS_OK;

    if (!(events & (UCM_EVENT_MEM_TYPE_ALLOC | UCM_EVENT_MEM_TYPE_FREE))) {
        return UCS_OK;
    }

    ucm_rdumem_lock();

    ucm_rdumem_add_mapping_hook();

    for (; ucm_rdumem_next_patch->symbol != NULL; ++ucm_rdumem_next_patch) {
        status = ucm_reloc_modify(ucm_rdumem_next_patch);
        if (status != UCS_OK) {
            ucm_warn("failed to install relocation table entry for '%s'",
                     ucm_rdumem_next_patch->symbol);
            goto out_unlock;
        }
    }

    if (!ucm_rdumem_events_installed) {
        ucm_debug("rdu hooks are ready");
        ucm_rdumem_events_installed = 1;
    }

out_unlock:
    ucm_rdumem_unlock();
    return status;
}

/* The runtime library may be loaded after the events are installed, e.g. by
 * the RDU memory domain, so add the BAR2 mapping hook once it is loaded */
static void ucm_rdumem_dlopen_cb(void)
{
    if (ucm_rdumem_in_add_hook) {
        return;
    }

    ucm_rdumem_lock();
    if (ucm_rdumem_events_installed) {
        ucm_rdumem_add_mapping_hook();
    }
    ucm_rdumem_unlock();
}

/* RDU memory is allocated from a mapping of the RDU device, so existing
 * allocations are reported as part of that mapping */
static ucm_event_installer_t ucm_rdu_initializer = {
    .install      = ucm_rdumem_install,
    .path_pattern = "/dev/rdu",
    .dlopen_cb    = ucm_rdumem_dlopen_cb
};

UCS_STATIC_INIT
{
    ucs_list_add_tail(&ucm_event_installer_list, &ucm_rdu_initializer.list);
}

UCS_STATIC_CLEANUP
{
    ucs_list_del(&ucm_rdu_initializer.list);
}
