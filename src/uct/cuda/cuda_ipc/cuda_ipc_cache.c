/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "cuda_ipc_cache.h"
#include "cuda_ipc_iface.h"
#include "cuda_ipc_vmm_multi.h"
#include "cuda_ipc.inl"

#include <ucs/datastruct/khash.h>
#include <ucs/debug/log.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/profile/profile.h>
#include <ucs/sys/fd_exchange.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/string.h>
#include <ucs/sys/ptr_arith.h>
#include <ucs/sys/sock.h>
#include <ucs/sys/uid.h>
#include <ucs/type/rwlock.h>
#include <uct/cuda/base/cuda_ctx.inl>


typedef struct uct_cuda_ipc_cache_hash_key {
    pid_t        pid;
    ucs_sys_ns_t pid_ns;
    CUdevice     cu_device;
} uct_cuda_ipc_cache_hash_key_t;

static UCS_F_ALWAYS_INLINE int
uct_cuda_ipc_cache_hash_equal(uct_cuda_ipc_cache_hash_key_t key1,
                              uct_cuda_ipc_cache_hash_key_t key2)
{
    return (key1.pid == key2.pid) && (key1.cu_device == key2.cu_device) &&
           (key1.pid_ns == key2.pid_ns);
}

static UCS_F_ALWAYS_INLINE khint32_t
uct_cuda_ipc_cache_hash_func(uct_cuda_ipc_cache_hash_key_t key)
{
    uint64_t value = key.pid ^ ((uint64_t)key.pid_ns << 32) ^
                     ((uint32_t)key.cu_device << 24);
    return kh_int64_hash_func(value);
}

KHASH_INIT(cuda_ipc_rem_cache, uct_cuda_ipc_cache_hash_key_t,
           uct_cuda_ipc_cache_t*, 1, uct_cuda_ipc_cache_hash_func,
           uct_cuda_ipc_cache_hash_equal);

/*
 * Cache limit propagation:
 *
 * The cache limits (max_regions, max_size) are configured via MD config
 * (uct_cuda_ipc_md_config_t), which is transient and not accessible after
 * md_open returns. Per-peer caches are created on-demand in
 * uct_cuda_ipc_get_remote_cache(), which has no access to the MD. Therefore
 * the limits are stored here as globals and read directly by the eviction loop.
 * Each md_open tightens the limits to min(current, configured), so the most
 * restrictive value across all MDs is always in effect.
 */
typedef struct uct_cuda_ipc_remote_cache {
    khash_t(cuda_ipc_rem_cache) hash;
    ucs_rw_spinlock_t           lock;
    unsigned long               max_regions; /**< Global max regions limit */
    size_t                      max_size;    /**< Global max total size limit */
} uct_cuda_ipc_remote_cache_t;

uct_cuda_ipc_remote_cache_t uct_cuda_ipc_remote_cache;

#if HAVE_CUDA_FABRIC
static UCS_F_ALWAYS_INLINE int
uct_cuda_ipc_rem_mpool_cache_hash_equal(CUmemFabricHandle key1,
                                        CUmemFabricHandle key2)
{
    return !memcmp(&key1, &key2, sizeof(key1));
}

/* djb2 hash function */
static UCS_F_ALWAYS_INLINE khint_t
uct_cuda_ipc_rem_mpool_cache_hash_func(CUmemFabricHandle key)
{
    khint_t hash = 5381;
    int i;

    for (i = 0; i < sizeof(key.data); i++) {
        hash = ((hash << 5) + hash) + key.data[i];
    }

    return hash;
}

KHASH_INIT(cuda_ipc_rem_mpool_cache, CUmemFabricHandle, CUmemoryPool, 1,
           uct_cuda_ipc_rem_mpool_cache_hash_func,
           uct_cuda_ipc_rem_mpool_cache_hash_equal)

typedef struct {
    khash_t(cuda_ipc_rem_mpool_cache) hash;
    pthread_rwlock_t                  lock;
} uct_cuda_ipc_rem_mpool_cache_t;

static uct_cuda_ipc_rem_mpool_cache_t uct_cuda_ipc_rem_mpool_cache;
#endif

static ucs_pgt_dir_t *uct_cuda_ipc_cache_pgt_dir_alloc(const ucs_pgtable_t *pgtable)
{
    void *ptr;
    int ret;

    ret = ucs_posix_memalign(&ptr,
                             ucs_max(sizeof(void *), UCS_PGT_ENTRY_MIN_ALIGN),
                             sizeof(ucs_pgt_dir_t), "cuda_ipc_cache_pgdir");
    return (ret == 0) ? ptr : NULL;
}

static void uct_cuda_ipc_cache_pgt_dir_release(const ucs_pgtable_t *pgtable,
                                               ucs_pgt_dir_t *dir)
{
    ucs_free(dir);
}

static void
uct_cuda_ipc_cache_region_collect_callback(const ucs_pgtable_t *pgtable,
                                           ucs_pgt_region_t *pgt_region,
                                           void *arg)
{
    ucs_list_link_t *list = arg;
    uct_cuda_ipc_cache_region_t *region;

    region = ucs_derived_of(pgt_region, uct_cuda_ipc_cache_region_t);
    ucs_list_add_tail(list, &region->list);
}

static ucs_status_t
uct_cuda_ipc_primary_ctx_retain_and_push(CUdevice cuda_device)
{
    CUcontext cuda_ctx;
    ucs_status_t status;

    status = uct_cuda_ctx_primary_retain(cuda_device, 0, &cuda_ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(cuda_ctx));
    if (status != UCS_OK) {
        UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(cuda_device));
    }

    return status;
}

static void uct_cuda_ipc_primary_ctx_pop_and_release(CUdevice cuda_device)
{
    UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
    UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(cuda_device));
}

static ucs_status_t
uct_cuda_ipc_close_memhandle_legacy(uct_cuda_ipc_cache_region_t *region)
{
    ucs_status_t status;

    status = uct_cuda_ipc_primary_ctx_retain_and_push(region->cu_dev);
    if (status != UCS_OK) {
        return status;
    }

    status = UCT_CUDADRV_FUNC_LOG_WARN(
            cuIpcCloseMemHandle((CUdeviceptr)region->mapped_addr));
    uct_cuda_ipc_primary_ctx_pop_and_release(region->cu_dev);
    return status;
}

static ucs_status_t uct_cuda_ipc_close_memhandle(uct_cuda_ipc_cache_region_t *region)
{
    ucs_status_t status;

    if ((region->key.ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM) ||
        (region->key.ph.handle_type ==
         UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI) ||
        (region->key.ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD)) {
        status = UCT_CUDADRV_FUNC_LOG_WARN(cuMemUnmap(
                    (CUdeviceptr)region->mapped_addr, region->key.b_len));
        if (status != UCS_OK) {
            return status;
        }

        return UCT_CUDADRV_FUNC_LOG_WARN(cuMemAddressFree(
                (CUdeviceptr)region->mapped_addr, region->key.b_len));
    }
#if HAVE_CUDA_FABRIC
    if (region->key.ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_MEMPOOL) {
        return UCT_CUDADRV_FUNC_LOG_WARN(
                cuMemFree((CUdeviceptr)region->mapped_addr));
    }
#endif
    return uct_cuda_ipc_close_memhandle_legacy(region);
}

static void uct_cuda_ipc_cache_lru_add(uct_cuda_ipc_cache_t *cache,
                                       uct_cuda_ipc_cache_region_t *region)
{
    cache->num_regions++;
    cache->total_size += region->key.b_len;
    ucs_list_add_tail(&cache->lru_list, &region->lru_list);
}

static void uct_cuda_ipc_cache_lru_remove(uct_cuda_ipc_cache_t *cache,
                                          uct_cuda_ipc_cache_region_t *region)
{
    ucs_list_del(&region->lru_list);

    ucs_assertv(cache->num_regions > 0, "%s: num_regions=%lu", cache->name,
                cache->num_regions);
    ucs_assertv(cache->total_size >= region->key.b_len,
                "%s: total_size=%zu b_len=%zu", cache->name, cache->total_size,
                region->key.b_len);
    cache->num_regions--;
    cache->total_size -= region->key.b_len;
}

static void
uct_cuda_ipc_cache_region_remove(uct_cuda_ipc_cache_t *cache,
                                 uct_cuda_ipc_cache_region_t *region)
{
    ucs_status_t status;

    status = ucs_pgtable_remove(&cache->pgtable, &region->super);
    if (status != UCS_OK) {
        ucs_warn("failed to remove address:%p from cache (%s)",
                  (void *)region->key.d_bptr, ucs_status_string(status));
    }

    uct_cuda_ipc_cache_lru_remove(cache, region);
}

#if HAVE_CUDA_FABRIC
static UCS_F_ALWAYS_INLINE int
uct_cuda_ipc_multi_view_serves(const uct_cuda_ipc_cache_view_t *view,
                               const uct_cuda_ipc_rkey_t *key)
{
    const uct_cuda_ipc_rkey_t *view_key = &view->super.key;

    return (view_key->ph.buffer_id == key->ph.buffer_id) &&
           (view_key->d_bptr <= key->d_bptr) &&
           ((key->d_bptr + key->b_len) <=
            (view_key->d_bptr + view_key->b_len));
}

static void uct_cuda_ipc_multi_view_collect(ucs_interval_map_node_t *node,
                                            void *arg)
{
    uct_cuda_ipc_cache_view_t *view =
            ucs_container_of(node, uct_cuda_ipc_cache_view_t, node);

    ucs_list_add_tail((ucs_list_link_t*)arg, &view->super.list);
}

static void uct_cuda_ipc_multi_view_overlapping(uct_cuda_ipc_cache_t *cache,
                                                const uct_cuda_ipc_rkey_t *key,
                                                ucs_list_link_t *list)
{
    ucs_list_head_init(list);
    ucs_interval_map_foreach_overlapping(&cache->views, key->d_bptr,
                                         key->d_bptr + key->b_len,
                                         uct_cuda_ipc_multi_view_collect, list);
}

static uct_cuda_ipc_cache_view_t *
uct_cuda_ipc_multi_view_find(uct_cuda_ipc_cache_t *cache,
                             const uct_cuda_ipc_rkey_t *key)
{
    ucs_interval_map_node_t *node;
    uct_cuda_ipc_cache_view_t *view;

    node = ucs_interval_map_find_containing(&cache->views, key->d_bptr,
                                            key->d_bptr + key->b_len);
    if (node == NULL) {
        return NULL;
    }

    view = ucs_container_of(node, uct_cuda_ipc_cache_view_t, node);
    return (view->super.key.ph.buffer_id == key->ph.buffer_id) ? view : NULL;
}

static void uct_cuda_ipc_multi_view_retire(uct_cuda_ipc_cache_t *cache,
                                           uct_cuda_ipc_cache_view_t *view)
{
    uct_cuda_ipc_cache_region_t *region = &view->super;

    if (view->in_map) {
        ucs_interval_map_remove(&cache->views, &view->node);
        view->in_map = 0;
    }

    if (region->refcount == 0) {
        ucs_trace("%s: destroy multi-chunk view addr:%p size:%lu",
                  cache->name, (void*)region->key.d_bptr, region->key.b_len);
        uct_cuda_ipc_cache_lru_remove(cache, region);
        uct_cuda_ipc_close_memhandle(region);
        ucs_free(view);
    }
}
#endif

static void
uct_cuda_ipc_cache_region_destroy(uct_cuda_ipc_cache_t *cache,
                                  uct_cuda_ipc_cache_region_t *region)
{
#if HAVE_CUDA_FABRIC
    if (region->key.ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI) {
        uct_cuda_ipc_multi_view_retire(
                cache, ucs_derived_of(region, uct_cuda_ipc_cache_view_t));
        return;
    }
#endif

    uct_cuda_ipc_cache_region_remove(cache, region);

    ucs_trace("%s: destroy region " UCS_PGT_REGION_FMT " size:%lu",
              cache->name, UCS_PGT_REGION_ARG(&region->super),
              region->key.b_len);

    uct_cuda_ipc_close_memhandle(region);
    ucs_free(region);
}

static void uct_cuda_ipc_cache_evict_lru(uct_cuda_ipc_cache_t *cache)
{
    unsigned long max_regions = uct_cuda_ipc_remote_cache.max_regions;
    size_t max_size           = uct_cuda_ipc_remote_cache.max_size;
    uct_cuda_ipc_cache_region_t *region, *tmp;

    ucs_list_for_each_safe(region, tmp, &cache->lru_list, lru_list) {
        if ((cache->num_regions <= max_regions) &&
            (cache->total_size  <= max_size)) {
            break;
        }

        if (region->refcount > 0) {
            /* In-use region -- keep on LRU, revisit on next eviction pass */
            continue;
        }

        uct_cuda_ipc_cache_region_destroy(cache, region);
    }
}

static void uct_cuda_ipc_cache_purge(uct_cuda_ipc_cache_t *cache,
                                     int close_handles)
{
    uct_cuda_ipc_cache_region_t *region, *tmp;
    ucs_list_link_t region_list;

    ucs_list_head_init(&region_list);
    ucs_pgtable_purge(&cache->pgtable, uct_cuda_ipc_cache_region_collect_callback,
                      &region_list);
    ucs_list_for_each_safe(region, tmp, &region_list, list) {
        uct_cuda_ipc_cache_lru_remove(cache, region);

        if (close_handles) {
            uct_cuda_ipc_close_memhandle(region);
        }

        ucs_free(region);
    }

    ucs_trace("%s: cuda ipc cache purged", cache->name);
}

static ucs_status_t
uct_cuda_ipc_open_memhandle_legacy(CUipcMemHandle memh, CUdevice cu_dev,
                                   CUdeviceptr *mapped_addr,
                                   ucs_log_level_t log_level)
{
    CUresult cuerr;
    ucs_status_t status;

    status = uct_cuda_ipc_primary_ctx_retain_and_push(cu_dev);
    if (status != UCS_OK) {
        return status;
    }

    cuerr = cuIpcOpenMemHandle(mapped_addr, memh,
                               CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
    if (cuerr != CUDA_SUCCESS) {
        ucs_log(log_level, "cuIpcOpenMemHandle() failed: %s",
                uct_cuda_cu_get_error_string(cuerr));
        status = (cuerr == CUDA_ERROR_ALREADY_MAPPED) ?
            UCS_ERR_ALREADY_EXISTS : UCS_ERR_INVALID_PARAM;
    }

    uct_cuda_ipc_primary_ctx_pop_and_release(cu_dev);
    return status;
}

#if HAVE_CUDA_FABRIC || HAVE_DECL_SYS_PIDFD_GETFD
static ucs_status_t uct_cuda_ipc_set_memaccess(CUdeviceptr dptr, size_t size,
                                               CUdevice cu_dev,
                                               ucs_log_level_t log_level)
{
    CUmemAccessDesc access_desc = {};

    uct_cuda_ipc_init_access_desc(&access_desc, cu_dev);
    return UCT_CUDADRV_FUNC(cuMemSetAccess(dptr, size, &access_desc, 1),
                            log_level);
}

ucs_status_t
uct_cuda_ipc_open_memhandle_vmm(size_t length, CUdevice cu_dev,
                                CUdeviceptr *mapped_addr,
                                void *shareable_handle,
                                CUmemAllocationHandleType handle_type,
                                ucs_log_level_t log_level)
{
    ucs_status_t status;
    CUdeviceptr dptr;
    CUmemGenericAllocationHandle handle;

    status = UCT_CUDADRV_FUNC(cuMemImportFromShareableHandle(&handle,
                                                             shareable_handle,
                                                             handle_type),
                              log_level);
    if (status != UCS_OK) {
        goto out;
    }

    status = UCT_CUDADRV_FUNC(cuMemAddressReserve(&dptr, length, 0, 0, 0),
                              log_level);
    if (status != UCS_OK) {
        goto release_handle;
    }

    status = UCT_CUDADRV_FUNC(cuMemMap(dptr, length, 0, handle, 0), log_level);
    if (status != UCS_OK) {
        goto release_va_range;
    }

    status = uct_cuda_ipc_set_memaccess(dptr, length, cu_dev, log_level);
    if (status != UCS_OK) {
        goto unmap_range;
    }

    *mapped_addr = dptr;
    goto release_handle;

unmap_range:
    UCT_CUDADRV_FUNC_LOG_WARN(cuMemUnmap(dptr, length));
release_va_range:
    UCT_CUDADRV_FUNC_LOG_WARN(cuMemAddressFree(dptr, length));
release_handle:
    UCT_CUDADRV_FUNC_LOG_WARN(cuMemRelease(handle));
out:
    return status;
}

#endif /* HAVE_CUDA_FABRIC || HAVE_DECL_SYS_PIDFD_GETFD */
#if HAVE_CUDA_FABRIC
static ucs_status_t cuda_ipc_rem_mpool_cache_create(uct_cuda_ipc_rkey_t *key,
                                                    CUdevice cu_dev,
                                                    CUmemoryPool *mpool,
                                                    CUdeviceptr *mapped_addr)
{
    CUmemAccessDesc access_desc = {};
    CUdeviceptr dptr;
    ucs_status_t status;

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuMemPoolImportFromShareableHandle(
                mpool, (void *)&key->ph.handle.fabric_handle,
                CU_MEM_HANDLE_TYPE_FABRIC, 0));
    if (status != UCS_OK) {
        goto err;
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuMemPoolImportPointer(&dptr, *mpool,
                (CUmemPoolPtrExportData*)&key->ph.ptr));
    if (status != UCS_OK) {
        goto err_free_mpool;
    }

    uct_cuda_ipc_init_access_desc(&access_desc, cu_dev);

    status = UCT_CUDADRV_FUNC_LOG_ERR(
                cuMemPoolSetAccess(*mpool, &access_desc, 1));
    if (status != UCS_OK) {
        goto err_free_ptr;
    }

    *mapped_addr = dptr;
    return UCS_OK;

err_free_ptr:
    cuMemFree(dptr);
err_free_mpool:
    cuMemPoolDestroy(*mpool);
err:
    return status;
}

static ucs_status_t
uct_cuda_ipc_open_memhandle_mempool(uct_cuda_ipc_rkey_t *key, CUdevice cu_dev,
                                    CUdeviceptr *mapped_addr,
                                    ucs_log_level_t log_level)
{
    khash_t(cuda_ipc_rem_mpool_cache) *hash = &uct_cuda_ipc_rem_mpool_cache.hash;
    const CUmemFabricHandle *hkey           = &key->ph.handle.fabric_handle;
    ucs_status_t status                     = UCS_OK;
    CUmemoryPool mpool;
    khiter_t khiter;
    int khret;

    pthread_rwlock_rdlock(&uct_cuda_ipc_rem_mpool_cache.lock);
    khiter = kh_get(cuda_ipc_rem_mpool_cache, hash, *hkey);
    if (ucs_likely(khiter != kh_end(hash))) {
        key->ph.pool = kh_val(hash, khiter);
        ucs_assert(key->ph.pool != NULL);
        goto out_import_pointer;
    }

    /* acquire writer lock as we did not find cached mpool in hashmap */
    pthread_rwlock_unlock(&uct_cuda_ipc_rem_mpool_cache.lock);
    pthread_rwlock_wrlock(&uct_cuda_ipc_rem_mpool_cache.lock);

    khiter = kh_put(cuda_ipc_rem_mpool_cache, hash, *hkey, &khret);
    if ((khret == UCS_KH_PUT_BUCKET_EMPTY) ||
        (khret == UCS_KH_PUT_BUCKET_CLEAR)) {
        status = cuda_ipc_rem_mpool_cache_create(key, cu_dev, &mpool,
                                                 mapped_addr);
        if (status != UCS_OK) {
            /* Remove stale key from the hash if failed to construct new value.
             * Otherwise next lookup will return NULL value. */
            kh_del(cuda_ipc_rem_mpool_cache, hash, khiter);
            goto err;
        }

        kh_val(hash, khiter) = mpool;
        key->ph.pool         = mpool;
    } else if (khret == UCS_KH_PUT_KEY_PRESENT) {
        key->ph.pool = kh_val(hash, khiter);
    } else {
        ucs_error("unable to use cuda_ipc remote_cache hash: %d", khret);
        status = UCS_ERR_NO_RESOURCE;
        goto err;
    }

out_import_pointer:
    status = UCT_CUDADRV_FUNC(cuMemPoolImportPointer(mapped_addr, key->ph.pool,
            (CUmemPoolPtrExportData*)&key->ph.ptr), log_level);

err:
    pthread_rwlock_unlock(&uct_cuda_ipc_rem_mpool_cache.lock);
    return status;
}

ucs_status_t
uct_cuda_ipc_open_memhandle_vmm_multi(const uct_cuda_ipc_rkey_t *key,
                                      CUdevice cu_dev, CUdeviceptr *mapped_addr,
                                      ucs_log_level_t log_level)
{
    uct_cuda_ipc_vmm_chunk_desc_t *chunks;
    CUmemGenericAllocationHandle handle;
    ptrdiff_t chunk_offset;
    uint16_t i, mapped;
    ucs_status_t status;
    CUdeviceptr dptr;

    status = uct_cuda_ipc_vmm_multi_fetch_chunks(key, cu_dev, &chunks,
                                                 log_level);
    if (status != UCS_OK) {
        return status;
    }

    status = UCT_CUDADRV_FUNC(cuMemAddressReserve(&dptr, key->b_len, 0, 0, 0),
                              log_level);
    if (status != UCS_OK) {
        goto out_free_chunks;
    }

    for (mapped = 0; mapped < key->ph.vmm_multi.num_chunks; mapped++) {
        status = UCT_CUDADRV_FUNC(cuMemImportFromShareableHandle(
                                          &handle,
                                          (void*)&chunks[mapped].fabric_handle,
                                          CU_MEM_HANDLE_TYPE_FABRIC),
                                  log_level);
        if (status != UCS_OK) {
            goto err_unmap;
        }

        chunk_offset = chunks[mapped].d_bptr - key->d_bptr;
        status       = UCT_CUDADRV_FUNC(cuMemMap(dptr + chunk_offset,
                                                 chunks[mapped].b_len, 0, handle, 0),
                                        log_level);
        UCT_CUDADRV_FUNC_LOG_WARN(cuMemRelease(handle));
        if (status != UCS_OK) {
            goto err_unmap;
        }
    }

    status = uct_cuda_ipc_set_memaccess(dptr, key->b_len, cu_dev, log_level);
    if (status != UCS_OK) {
        goto err_unmap;
    }

    *mapped_addr = dptr;
    goto out_free_chunks;

err_unmap:
    for (i = 0; i < mapped; i++) {
        UCT_CUDADRV_FUNC_LOG_WARN(
                cuMemUnmap(dptr + (chunks[i].d_bptr - key->d_bptr),
                           chunks[i].b_len));
    }
    UCT_CUDADRV_FUNC_LOG_WARN(cuMemAddressFree(dptr, key->b_len));
out_free_chunks:
    ucs_free(chunks);
    return status;
}
#endif /* HAVE_CUDA_FABRIC */

#if HAVE_DECL_SYS_PIDFD_GETFD
/* Whether a path, which starts with '/', has a ".." component */
static int uct_cuda_ipc_path_has_parent_dir(const char *path)
{
    const char *p = path;

    while ((p = strstr(p, "/..")) != NULL) {
        if ((p[3] == '/') || (p[3] == '\0')) {
            return 1;
        }

        p += 3;
    }

    return 0;
}

/* Whether the socket path of a key is in the FD exchange directory of this
 * process: the path comes from the peer, and the reply socket is created next
 * to it, so only the directory which was configured locally is trusted, and a
 * ".." component would lead out of it */
static int uct_cuda_ipc_posix_fd_sock_path_is_local(const char *sock_path,
                                                    const char *dir)
{
    size_t dir_len = strlen(dir);

    return (dir_len != 0) && (strncmp(sock_path, dir, dir_len) == 0) &&
           (sock_path[dir_len] == '/') &&
           !uct_cuda_ipc_path_has_parent_dir(sock_path + dir_len);
}

/* Get a local copy of the POSIX FD handle of the owner process */
static ucs_status_t
uct_cuda_ipc_posix_fd_import(const uct_cuda_ipc_extended_rkey_t *ext_key,
                             ucs_log_level_t log_level, int *local_fd_p)
{
    const uct_cuda_ipc_rkey_t *key = &ext_key->super;
    const char *sock_path          = key->ph.handle.posix_fd.sock_path;
    int has_socket                 = (memchr(sock_path, '\0',
                                             UCT_CUDA_IPC_FD_SOCK_PATH_MAX) !=
                                      NULL) &&
                                     (sock_path[0] != '\0');
    char dir[UCT_CUDA_IPC_FD_SOCK_PATH_MAX];
    ucs_time_t timeout;
    ucs_status_t status;

    /* The memory domains set and clear the directory and the timeout under the
     * component lock */
    pthread_mutex_lock(&uct_cuda_ipc_component.lock);
    ucs_strncpy_zero(dir, uct_cuda_ipc_component.fd_exchange_dir, sizeof(dir));
    timeout = uct_cuda_ipc_component.fd_exchange_timeout;
    pthread_mutex_unlock(&uct_cuda_ipc_component.lock);

    if (has_socket &&
        !uct_cuda_ipc_posix_fd_sock_path_is_local(sock_path, dir)) {
        ucs_debug("posix_fd import: socket %s is not in the local FD exchange "
                  "directory", sock_path);
        has_socket = 0;
    }

    if (key->ph.handle.posix_fd.system_id != ucs_get_system_id()) {
        ucs_debug("posix_fd import: different machine "
                  "(remote system_id=0x%" PRIx64
                  " local system_id=0x%" PRIx64 ")",
                  key->ph.handle.posix_fd.system_id,
                  ucs_get_system_id());
        return UCS_ERR_UNREACHABLE;
    }

    if (ext_key->pid_ns == ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID)) {
        /* A pidfd failure is not an error if the socket can be used instead */
        status = ucs_sys_pidfd_getfd(
                key->pid, key->ph.handle.posix_fd.fd,
                has_socket ? UCS_LOG_LEVEL_DEBUG : log_level, local_fd_p);
        if ((status == UCS_OK) || !has_socket) {
            return status;
        }
    } else if (!has_socket) {
        ucs_debug("posix_fd import: peer pid=%d is in a different pid "
                  "namespace (remote=%u local=%u)", (int)key->pid,
                  ext_key->pid_ns, ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID));
        return UCS_ERR_UNREACHABLE;
    }

    status = ucs_fd_exchange_import(sock_path, key->ph.handle.posix_fd.fd,
                                    timeout, local_fd_p);
    if (status != UCS_OK) {
        ucs_log(log_level, "posix_fd import from pid=%d through %s failed: %s",
                (int)key->pid, sock_path, ucs_status_string(status));
    }

    return (status == UCS_ERR_NO_RESOURCE) ? UCS_ERR_IO_ERROR : status;
}

/* Map the handle with the descriptor which uct_cuda_ipc_map_memhandle took
 * before the cache locks */
static ucs_status_t
uct_cuda_ipc_open_memhandle_posix_fd(uct_cuda_ipc_extended_rkey_t *ext_key,
                                     CUdevice cu_dev, int local_fd,
                                     CUdeviceptr *mapped_addr,
                                     ucs_log_level_t log_level)
{
    uct_cuda_ipc_rkey_t *key = &ext_key->super;
    ucs_status_t status;

    ucs_assert(local_fd >= 0);
    status = uct_cuda_ipc_open_memhandle_vmm(
            key->b_len, cu_dev, mapped_addr, (void*)(uintptr_t)local_fd,
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, log_level);
    ucs_trace("posix_fd import from pid=%d: %s", (int)key->pid,
              ucs_status_string(status));
    return status;
}
#endif /* HAVE_DECL_SYS_PIDFD_GETFD */

static ucs_status_t
uct_cuda_ipc_open_memhandle(uct_cuda_ipc_extended_rkey_t *ext_key,
                            CUdevice cu_dev, int local_fd,
                            CUdeviceptr *mapped_addr,
                            ucs_log_level_t log_level)
{
    uct_cuda_ipc_rkey_t *key = &ext_key->super;
    ucs_log_level_t level;

    ucs_trace("key handle type %u", key->ph.handle_type);

    switch(key->ph.handle_type) {
    case UCT_CUDA_IPC_KEY_HANDLE_TYPE_LEGACY:
        return uct_cuda_ipc_open_memhandle_legacy(key->ph.handle.legacy, cu_dev,
                                                  mapped_addr, log_level);
#if HAVE_CUDA_FABRIC
    case UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM:
        return uct_cuda_ipc_open_memhandle_vmm(
                key->b_len, cu_dev, mapped_addr,
                (void*)&key->ph.handle.fabric_handle, CU_MEM_HANDLE_TYPE_FABRIC,
                log_level);
    case UCT_CUDA_IPC_KEY_HANDLE_TYPE_MEMPOOL:
        return uct_cuda_ipc_open_memhandle_mempool(key, cu_dev, mapped_addr,
                                                   log_level);
#endif
#if HAVE_DECL_SYS_PIDFD_GETFD
    case UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD:
        return uct_cuda_ipc_open_memhandle_posix_fd(ext_key, cu_dev, local_fd,
                                                    mapped_addr, log_level);
#endif
    case UCT_CUDA_IPC_KEY_HANDLE_TYPE_NO_IPC:
        level = UCS_LOG_LEVEL_DEBUG;
        break;
    default:
        level = UCS_LOG_LEVEL_ERROR;
        break;
    }

    ucs_log(level, "unsupported key handle type: %u", key->ph.handle_type);
    return UCS_ERR_INVALID_PARAM;
}

static void uct_cuda_ipc_cache_invalidate_regions(uct_cuda_ipc_cache_t *cache,
                                                  void *from, void *to)
{
    ucs_list_link_t region_list;
    ucs_status_t status;
    uct_cuda_ipc_cache_region_t *region, *tmp;

    ucs_list_head_init(&region_list);
    ucs_pgtable_search_range(&cache->pgtable, (ucs_pgt_addr_t)from,
                             (ucs_pgt_addr_t)to - 1,
                             uct_cuda_ipc_cache_region_collect_callback,
                             &region_list);
    ucs_list_for_each_safe(region, tmp, &region_list, list) {
        uct_cuda_ipc_cache_region_remove(cache, region);

        status = uct_cuda_ipc_close_memhandle(region);
        if (status != UCS_OK) {
            ucs_error("failed to close memhandle for base addr:%p type:%d (%s)",
                      (void*)region->key.d_bptr, region->key.ph.handle_type,
                      ucs_status_string(status));
        }

        ucs_free(region);
    }
    ucs_trace("%s: closed memhandles in the range [%p..%p]",
              cache->name, from, to);
}

static uct_cuda_ipc_cache_t *
uct_cuda_ipc_remote_cache_get(uct_cuda_ipc_cache_hash_key_t key)
{
    const khint_t it = kh_get(cuda_ipc_rem_cache,
                              &uct_cuda_ipc_remote_cache.hash, key);

    if (it != kh_end(&uct_cuda_ipc_remote_cache.hash)) {
        return kh_value(&uct_cuda_ipc_remote_cache.hash, it);
    }

    return NULL;
}

static ucs_status_t
uct_cuda_ipc_remote_cache_put(uct_cuda_ipc_cache_hash_key_t key,
                              uct_cuda_ipc_cache_t **cache_p)
{
    uct_cuda_ipc_cache_t *cache;
    int ret;
    khint_t it;
    char target_name[64];
    ucs_status_t status;

    cache = uct_cuda_ipc_remote_cache_get(key);
    if (cache != NULL) {
        goto out;
    }

    it = kh_put(cuda_ipc_rem_cache, &uct_cuda_ipc_remote_cache.hash, key, &ret);
    if (ret == UCS_KH_PUT_FAILED) {
        ucs_error("failed to allocate cuda_ipc remote_cache hash entry");
        return UCS_ERR_NO_MEMORY;
    }

    ucs_assertv_always(ret != UCS_KH_PUT_KEY_PRESENT, "key %d:%u:%d is present",
                       key.pid, key.pid_ns, key.cu_device);
    ucs_assertv_always((ret == UCS_KH_PUT_BUCKET_EMPTY) ||
                               (ret == UCS_KH_PUT_BUCKET_CLEAR),
                       "invalid return value: %d", ret);

    ucs_snprintf_safe(target_name, sizeof(target_name), "dest:%d:%u:%d",
                      key.pid, key.pid_ns, key.cu_device);
    status = uct_cuda_ipc_create_cache(&cache, target_name);
    if (status != UCS_OK) {
        kh_del(cuda_ipc_rem_cache, &uct_cuda_ipc_remote_cache.hash, it);
        ucs_error("failed to create cuda ipc cache: %s",
                  ucs_status_string(status));
        return status;
    }

    kh_val(&uct_cuda_ipc_remote_cache.hash, it) = cache;

out:
    *cache_p = cache;
    return UCS_OK;
}

#if HAVE_CUDA_FABRIC
/* A view may be wider than the key, and a replaced view is no longer found by
 * address, so it is released by the reference the mapping holds */
static void
uct_cuda_ipc_multi_view_release(uct_cuda_ipc_cache_t *cache,
                                uct_cuda_ipc_cache_region_t *region,
                                const void *mapped_addr, int cache_enabled)
{
    uct_cuda_ipc_cache_view_t *view;

    ucs_assert(region->key.ph.handle_type ==
               UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI);
    view = ucs_derived_of(region, uct_cuda_ipc_cache_view_t);

    pthread_rwlock_wrlock(&cache->lock);
    ucs_assertv((mapped_addr >= region->mapped_addr) &&
                (mapped_addr < UCS_PTR_BYTE_OFFSET(region->mapped_addr,
                                                   region->key.b_len)),
                "mapped_addr=%p view=%p len=%zu", mapped_addr,
                region->mapped_addr, region->key.b_len);
    ucs_assert(region->refcount >= 1);
    region->refcount--;

    if ((region->refcount == 0) && (!view->in_map || !cache_enabled)) {
        uct_cuda_ipc_multi_view_retire(cache, view);
    }

    pthread_rwlock_unlock(&cache->lock);
}
#endif

static void
uct_cuda_ipc_cache_destroy_region(uct_cuda_ipc_cache_t *cache, uintptr_t d_bptr,
                                  const void *mapped_addr, int cache_enabled)
{
    ucs_pgt_region_t *pgt_region;
    uct_cuda_ipc_cache_region_t *region;

    /* use write lock because cache maybe modified */
    pthread_rwlock_wrlock(&cache->lock);
    pgt_region = UCS_PROFILE_CALL(ucs_pgtable_lookup, &cache->pgtable, d_bptr);
    if (pgt_region == NULL) {
        ucs_assert(mapped_addr == NULL);
        pthread_rwlock_unlock(&cache->lock);
        return;
    }

    region = ucs_derived_of(pgt_region, uct_cuda_ipc_cache_region_t);
    if (mapped_addr != NULL) {
        ucs_assert(region->refcount >= 1);
        region->refcount--;
    }

    if (!region->refcount && !cache_enabled) {
        if (mapped_addr != NULL) {
            ucs_assert(region->mapped_addr == mapped_addr);
        }

        uct_cuda_ipc_cache_region_destroy(cache, region);
    }

    pthread_rwlock_unlock(&cache->lock);
}

void uct_cuda_ipc_unmap_memhandle(const uct_cuda_ipc_mapping_t *mapping,
                                  CUdevice cu_dev, int cache_enabled)
{
    const uct_cuda_ipc_cache_hash_key_t key = {mapping->pid, mapping->pid_ns,
                                               cu_dev};
    uct_cuda_ipc_cache_t *cache;

    /* checking if the mapped address is the same as the d_bptr
     * this is true for the case of single process memory mapping
     * see uct_cuda_ipc_map_memhandle for more details */
    if ((mapping->d_bptr == (uintptr_t)mapping->mapped_addr) &&
        uct_cuda_ipc_is_rkey_local(mapping->pid, mapping->pid_ns)) {
        return;
    }

    ucs_rw_spinlock_read_lock(&uct_cuda_ipc_remote_cache.lock);
    cache = uct_cuda_ipc_remote_cache_get(key);
    if (cache == NULL) {
        ucs_debug("no remote cache found for key: %d:%u:%d", mapping->pid,
                  mapping->pid_ns, cu_dev);
        goto out;
    }

#if HAVE_CUDA_FABRIC
    if (mapping->cache_region != NULL) {
        uct_cuda_ipc_multi_view_release(cache, mapping->cache_region,
                                        mapping->mapped_addr, cache_enabled);
        goto out;
    }
#endif

    uct_cuda_ipc_cache_destroy_region(cache, mapping->d_bptr,
                                      mapping->mapped_addr, cache_enabled);

out:
    ucs_rw_spinlock_read_unlock(&uct_cuda_ipc_remote_cache.lock);
}

#if HAVE_CUDA_FABRIC
void uct_cuda_ipc_unmap_unused_view(const uct_cuda_ipc_extended_rkey_t *ext_key,
                                    CUdevice cu_dev)
{
    const uct_cuda_ipc_rkey_t *key               = &ext_key->super;
    const uct_cuda_ipc_cache_hash_key_t hash_key = {key->pid, ext_key->pid_ns,
                                                    cu_dev};
    uct_cuda_ipc_cache_view_t *view, *tmp;
    ucs_list_link_t view_list;
    uct_cuda_ipc_cache_t *cache;

    ucs_rw_spinlock_read_lock(&uct_cuda_ipc_remote_cache.lock);
    cache = uct_cuda_ipc_remote_cache_get(hash_key);
    if (cache == NULL) {
        goto out;
    }

    pthread_rwlock_wrlock(&cache->lock);
    uct_cuda_ipc_multi_view_overlapping(cache, key, &view_list);
    ucs_list_for_each_safe(view, tmp, &view_list, super.list) {
        if (uct_cuda_ipc_multi_view_serves(view, key) &&
            (view->super.refcount == 0)) {
            uct_cuda_ipc_multi_view_retire(cache, view);
        }
    }
    pthread_rwlock_unlock(&cache->lock);

out:
    ucs_rw_spinlock_read_unlock(&uct_cuda_ipc_remote_cache.lock);
}

static ucs_status_t
uct_cuda_ipc_multi_view_get(uct_cuda_ipc_cache_t *cache,
                            const uct_cuda_ipc_rkey_t *key, CUdevice cu_dev,
                            void **mapped_addr_p,
                            uct_cuda_ipc_cache_region_t **region_p,
                            ucs_log_level_t log_level)
{
    uct_cuda_ipc_cache_view_t *view, *overlap, *tmp;
    uct_cuda_ipc_cache_region_t *region;
    ucs_list_link_t view_list;
    CUdeviceptr mapped_addr;
    ucs_status_t status;

    view = uct_cuda_ipc_multi_view_find(cache, key);
    if (view != NULL) {
        region = &view->super;
        ucs_trace("%s: multi-chunk view hit addr:%p size:%lu in view "
                  "%p..%p", cache->name, (void*)key->d_bptr, key->b_len,
                  (void*)region->key.d_bptr,
                  (void*)(region->key.d_bptr + region->key.b_len));

        ucs_list_del(&region->lru_list);
        ucs_list_add_tail(&cache->lru_list, &region->lru_list);

        ucs_assert(region->refcount < UINT64_MAX);
        region->refcount++;
        *mapped_addr_p = UCS_PTR_BYTE_OFFSET(region->mapped_addr,
                                             key->d_bptr - region->key.d_bptr);
        *region_p      = region;
        return UCS_OK;
    }

    view = ucs_malloc(sizeof(*view), "uct_cuda_ipc_cache_view");
    if (view == NULL) {
        ucs_warn("failed to allocate uct_cuda_ipc_cache view");
        return UCS_ERR_NO_MEMORY;
    }

    status = uct_cuda_ipc_open_memhandle_vmm_multi(key, cu_dev, &mapped_addr,
                                                   log_level);
    if (status != UCS_OK) {
        ucs_debug("%s: failed to open multi-chunk key addr:%p len:%lu",
                  cache->name, (void*)key->d_bptr, key->b_len);
        ucs_free(view);
        return status;
    }

    region              = &view->super;
    region->super.start = key->d_bptr;
    region->super.end   = key->d_bptr + key->b_len;
    region->key         = *key;
    region->mapped_addr = (void*)mapped_addr;
    region->refcount    = 1;
    region->cu_dev      = cu_dev;

    /* Retire views of other metadata buffers, and views contained in the new
     * view */
    uct_cuda_ipc_multi_view_overlapping(cache, key, &view_list);
    ucs_list_for_each_safe(overlap, tmp, &view_list, super.list) {
        if ((overlap->super.key.ph.buffer_id != key->ph.buffer_id) ||
            uct_cuda_ipc_multi_view_serves(view, &overlap->super.key)) {
            uct_cuda_ipc_multi_view_retire(cache, overlap);
        }
    }

    ucs_interval_map_insert(&cache->views, &view->node, key->d_bptr,
                            key->d_bptr + key->b_len);
    view->in_map = 1;
    uct_cuda_ipc_cache_lru_add(cache, region);

    uct_cuda_ipc_cache_evict_lru(cache);

    ucs_trace("%s: new multi-chunk view addr:%p size:%lu chunks:%u",
              cache->name, (void*)key->d_bptr, key->b_len,
              key->ph.vmm_multi.num_chunks);

    *mapped_addr_p = region->mapped_addr;
    *region_p      = region;
    return UCS_OK;
}
#endif

static ucs_status_t
uct_cuda_ipc_cache_put_region(uct_cuda_ipc_cache_t *cache,
                              uct_cuda_ipc_extended_rkey_t *ext_key,
                              CUdevice cu_dev, int local_fd, void **mapped_addr,
                              uct_cuda_ipc_cache_region_t **region_p,
                              ucs_log_level_t log_level)
{
    uct_cuda_ipc_rkey_t *key = &ext_key->super;
    ucs_pgt_region_t *pgt_region;
    uct_cuda_ipc_cache_region_t *region;
    ucs_status_t status;
    int ret;

    pthread_rwlock_wrlock(&cache->lock);
#if HAVE_CUDA_FABRIC
    if (key->ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI) {
        status = uct_cuda_ipc_multi_view_get(cache, key, cu_dev, mapped_addr,
                                             region_p, log_level);
        pthread_rwlock_unlock(&cache->lock);
        return status;
    }
#endif

    pgt_region = UCS_PROFILE_CALL(ucs_pgtable_lookup,
                                  &cache->pgtable, key->d_bptr);
    if (ucs_likely(pgt_region != NULL)) {
        region = ucs_derived_of(pgt_region, uct_cuda_ipc_cache_region_t);

        if (key->ph.buffer_id == region->key.ph.buffer_id) {
            /*cache hit */
            ucs_trace("%s: cuda_ipc cache hit addr:%p size:%lu region:"
                      UCS_PGT_REGION_FMT, cache->name, (void *)key->d_bptr,
                      key->b_len, UCS_PGT_REGION_ARG(&region->super));

            /* Move to LRU tail (most recently used). Region is always on LRU
             * while alive, so unconditional del/add_tail is safe. */
            ucs_list_del(&region->lru_list);
            ucs_list_add_tail(&cache->lru_list, &region->lru_list);

            *mapped_addr = region->mapped_addr;
            ucs_assert(region->refcount < UINT64_MAX);
            region->refcount++;
            pthread_rwlock_unlock(&cache->lock);
            return UCS_OK;
        } else {
            ucs_trace("%s: cuda_ipc cache remove stale region:"
                      UCS_PGT_REGION_FMT " new_addr:%p new_size:%lu",
                      cache->name, UCS_PGT_REGION_ARG(&region->super),
                      (void *)key->d_bptr, key->b_len);

            uct_cuda_ipc_cache_region_destroy(cache, region);
        }
    }

#if HAVE_DECL_SYS_PIDFD_GETFD
    /* The descriptor of a POSIX FD handle is taken outside the locks by
     * uct_cuda_ipc_map_memhandle, which retries with it */
    if ((key->ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD) &&
        (local_fd < 0)) {
        status = UCS_ERR_NO_RESOURCE;
        goto err;
    }
#endif

    status = uct_cuda_ipc_open_memhandle(ext_key, cu_dev, local_fd,
                                         (CUdeviceptr*)mapped_addr, log_level);
    if (ucs_unlikely(status != UCS_OK)) {
        if (ucs_likely(status == UCS_ERR_ALREADY_EXISTS)) {
            /* unmap all overlapping regions and retry*/
            uct_cuda_ipc_cache_invalidate_regions(cache, (void *)key->d_bptr,
                                                  UCS_PTR_BYTE_OFFSET(key->d_bptr,
                                                                      key->b_len));
            status = uct_cuda_ipc_open_memhandle(ext_key, cu_dev, local_fd,
                                                 (CUdeviceptr*)mapped_addr,
                                                 log_level);
            if (ucs_unlikely(status != UCS_OK)) {
                if (ucs_likely(status == UCS_ERR_ALREADY_EXISTS)) {
                    /* unmap all cache entries and retry */
                    uct_cuda_ipc_cache_purge(cache, 1);
                    status = uct_cuda_ipc_open_memhandle(
                            ext_key, cu_dev, local_fd,
                            (CUdeviceptr*)mapped_addr, log_level);
                    if (status != UCS_OK) {
                        ucs_fatal("%s: failed to open ipc mem handle. addr:%p "
                                  "len:%lu (%s)", cache->name,
                                  (void *)key->d_bptr, key->b_len,
                                  ucs_status_string(status));
                    }
                } else {
                    ucs_fatal("%s: failed to open ipc mem handle. addr:%p len:%lu",
                              cache->name, (void *)key->d_bptr, key->b_len);
                }
            }
        } else {
            ucs_debug("%s: failed to open ipc mem handle. addr:%p len:%lu",
                      cache->name, (void *)key->d_bptr, key->b_len);
            goto err;
        }
    }

    /*create new cache entry */
    ret = ucs_posix_memalign((void **)&region,
                             ucs_max(sizeof(void *), UCS_PGT_ENTRY_MIN_ALIGN),
                             sizeof(uct_cuda_ipc_cache_region_t),
                             "uct_cuda_ipc_cache_region");
    if (ret != 0) {
        ucs_warn("failed to allocate uct_cuda_ipc_cache region");
        status = UCS_ERR_NO_MEMORY;
        goto err;
    }

    region->super.start = ucs_align_down_pow2((uintptr_t)key->d_bptr,
                                               UCS_PGT_ADDR_ALIGN);
    region->super.end   = ucs_align_up_pow2  ((uintptr_t)key->d_bptr + key->b_len,
                                               UCS_PGT_ADDR_ALIGN);
    region->key         = *key;
    region->mapped_addr = *mapped_addr;
    region->refcount    = 1;
    region->cu_dev      = cu_dev;

    status = UCS_PROFILE_CALL(ucs_pgtable_insert,
                              &cache->pgtable, &region->super);
    if (status == UCS_ERR_ALREADY_EXISTS) {
        /* overlapped region means memory freed at source. remove and try insert */
        uct_cuda_ipc_cache_invalidate_regions(cache,
                                              (void *)region->super.start,
                                              (void *)region->super.end);
        status = UCS_PROFILE_CALL(ucs_pgtable_insert,
                                  &cache->pgtable, &region->super);
    }
    if (status != UCS_OK) {

        ucs_error("%s: failed to insert region:"UCS_PGT_REGION_FMT" size:%lu :%s",
                  cache->name, UCS_PGT_REGION_ARG(&region->super), key->b_len,
                  ucs_status_string(status));
        ucs_free(region);
        goto err;
    }

    uct_cuda_ipc_cache_lru_add(cache, region);

    uct_cuda_ipc_cache_evict_lru(cache);

    ucs_trace("%s: cuda_ipc cache new region:"UCS_PGT_REGION_FMT" size:%lu"
              " (regions:%lu/%lu size:%zu/%zu)",
              cache->name, UCS_PGT_REGION_ARG(&region->super), key->b_len,
              cache->num_regions, uct_cuda_ipc_remote_cache.max_regions,
              cache->total_size, uct_cuda_ipc_remote_cache.max_size);

    status = UCS_OK;

err:
    pthread_rwlock_unlock(&cache->lock);
    return status;
}

/* Map the memory of the key through the cache of its owner process */
static ucs_status_t
uct_cuda_ipc_remote_cache_map_region(uct_cuda_ipc_cache_hash_key_t hash_key,
                                     uct_cuda_ipc_extended_rkey_t *ext_key,
                                     CUdevice cu_dev, int local_fd,
                                     void **mapped_addr,
                                     uct_cuda_ipc_cache_region_t **region_p,
                                     ucs_log_level_t log_level)
{
    uct_cuda_ipc_cache_t *cache;
    ucs_status_t status;

    ucs_rw_spinlock_write_lock(&uct_cuda_ipc_remote_cache.lock);
    status = uct_cuda_ipc_remote_cache_put(hash_key, &cache);
    if (status == UCS_OK) {
        status = uct_cuda_ipc_cache_put_region(cache, ext_key, cu_dev, local_fd,
                                               mapped_addr, region_p,
                                               log_level);
    }
    ucs_rw_spinlock_write_unlock(&uct_cuda_ipc_remote_cache.lock);

    return status;
}

UCS_PROFILE_FUNC(ucs_status_t, uct_cuda_ipc_map_memhandle,
                 (ext_key, cu_dev, mapped_addr, region_p, log_level),
                 uct_cuda_ipc_extended_rkey_t *ext_key, CUdevice cu_dev,
                 void **mapped_addr, uct_cuda_ipc_cache_region_t **region_p,
                 ucs_log_level_t log_level)
{
    uct_cuda_ipc_rkey_t *key                     = &ext_key->super;
    const uct_cuda_ipc_cache_hash_key_t hash_key = {key->pid, ext_key->pid_ns,
                                                    cu_dev};
    ucs_status_t status;
    CUuuid uuid;
#if HAVE_DECL_SYS_PIDFD_GETFD
    int local_fd;
#endif

    *region_p = NULL;

    if (uct_cuda_ipc_is_rkey_local(key->pid, ext_key->pid_ns)) {
        status = UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGetUuid(&uuid, cu_dev));
        if (status != UCS_OK) {
            return status;
        }

        if (memcmp(uuid.bytes, key->uuid.bytes, sizeof(uuid.bytes)) == 0) {
            /* TODO: added for test purpose to enable cuda_ipc tests in gtest
             * mapped addrr is set to be same as d_bptr avoiding any calls to
             * uct_cuda_ipc_open_memhandle which would fail with invalid
             * argument error
             */
            *mapped_addr = (CUdeviceptr*)key->d_bptr;
            return UCS_OK;
        }
    }

    status = uct_cuda_ipc_remote_cache_map_region(hash_key, ext_key, cu_dev, -1,
                                                  mapped_addr, region_p,
                                                  log_level);
#if HAVE_DECL_SYS_PIDFD_GETFD
    if ((status == UCS_ERR_NO_RESOURCE) &&
        (key->ph.handle_type == UCT_CUDA_IPC_KEY_HANDLE_TYPE_POSIX_FD)) {
        /* The region is not mapped yet, so take the descriptor from its owner
         * outside the locks, which other mapping threads spin on, and map it.
         * If another thread maps the region in the meantime, the descriptor is
         * just not used. */
        status = uct_cuda_ipc_posix_fd_import(ext_key, log_level, &local_fd);
        if (status == UCS_OK) {
            status = uct_cuda_ipc_remote_cache_map_region(hash_key, ext_key,
                                                          cu_dev, local_fd,
                                                          mapped_addr, region_p,
                                                          log_level);
            close(local_fd);
        }
    }
#endif

    return status;
}

ucs_status_t uct_cuda_ipc_create_cache(uct_cuda_ipc_cache_t **cache,
                                       const char *name)
{
    ucs_status_t status;
    uct_cuda_ipc_cache_t *cache_desc;
    int ret;

    cache_desc = ucs_malloc(sizeof(uct_cuda_ipc_cache_t), "uct_cuda_ipc_cache_t");
    if (cache_desc == NULL) {
        ucs_error("failed to allocate memory for cuda_ipc cache");
        return UCS_ERR_NO_MEMORY;
    }

    ret = pthread_rwlock_init(&cache_desc->lock, NULL);
    if (ret) {
        ucs_error("pthread_rwlock_init() failed: %m");
        status = UCS_ERR_INVALID_PARAM;
        goto err;
    }

    status = ucs_pgtable_init(&cache_desc->pgtable,
                              uct_cuda_ipc_cache_pgt_dir_alloc,
                              uct_cuda_ipc_cache_pgt_dir_release);
    if (status != UCS_OK) {
        goto err_destroy_rwlock;
    }

#if HAVE_CUDA_FABRIC
    ucs_interval_map_init(&cache_desc->views);
#endif

    cache_desc->name = strdup(name);
    if (cache_desc->name == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_destroy_rwlock;
    }

    ucs_list_head_init(&cache_desc->lru_list);
    cache_desc->num_regions = 0;
    cache_desc->total_size  = 0;

    *cache = cache_desc;
    return UCS_OK;

err_destroy_rwlock:
    pthread_rwlock_destroy(&cache_desc->lock);
err:
    free(cache_desc);
    return status;
}

void uct_cuda_ipc_destroy_cache(uct_cuda_ipc_cache_t *cache, int close_handles)
{
#if HAVE_CUDA_FABRIC
    uct_cuda_ipc_cache_region_t *region, *tmp;
#endif

    uct_cuda_ipc_cache_purge(cache, close_handles);

#if HAVE_CUDA_FABRIC
    /* Only multi-chunk views are left on the LRU list */
    ucs_list_for_each_safe(region, tmp, &cache->lru_list, lru_list) {
        ucs_assertv(region->key.ph.handle_type ==
                            UCT_CUDA_IPC_KEY_HANDLE_TYPE_VMM_MULTI,
                    "%s: handle_type=%u", cache->name,
                    region->key.ph.handle_type);
        if (close_handles) {
            uct_cuda_ipc_close_memhandle(region);
        }

        ucs_free(ucs_derived_of(region, uct_cuda_ipc_cache_view_t));
    }
#endif

    ucs_pgtable_cleanup(&cache->pgtable);
    pthread_rwlock_destroy(&cache->lock);
    free(cache->name);
    ucs_free(cache);
}

void uct_cuda_ipc_cache_set_global_limits(unsigned long max_regions,
                                          size_t max_size)
{
    uct_cuda_ipc_remote_cache.max_regions = ucs_min(uct_cuda_ipc_remote_cache.max_regions, 
                                                    max_regions);
    uct_cuda_ipc_remote_cache.max_size    = ucs_min(uct_cuda_ipc_remote_cache.max_size,
                                                    max_size);
}

UCS_STATIC_INIT {
    ucs_rw_spinlock_init(&uct_cuda_ipc_remote_cache.lock);
    kh_init_inplace(cuda_ipc_rem_cache, &uct_cuda_ipc_remote_cache.hash);
    uct_cuda_ipc_remote_cache.max_regions = ULONG_MAX;
    uct_cuda_ipc_remote_cache.max_size    = SIZE_MAX;

#if HAVE_CUDA_FABRIC
    pthread_rwlock_init(&uct_cuda_ipc_rem_mpool_cache.lock, NULL);
    /* Assumption: If import process succeeds, then the two nodes are in the
     * same domain. Within a domain, fabric handles are expected to be unique.
     * For this reason, there is no need to maintain a hashmap per peer OS as
     * key collisions are not expected to occur. */
    kh_init_inplace(cuda_ipc_rem_mpool_cache, &uct_cuda_ipc_rem_mpool_cache.hash);
#endif
}

UCS_STATIC_CLEANUP {
    uct_cuda_ipc_cache_t *rem_cache;
    int num_devices, close_handles;

#if HAVE_CUDA_FABRIC
    CUmemoryPool mpool;

    kh_foreach_value(&uct_cuda_ipc_rem_mpool_cache.hash, mpool, {
        cuMemPoolDestroy(mpool);
    });
    kh_destroy_inplace(cuda_ipc_rem_mpool_cache,
                       &uct_cuda_ipc_rem_mpool_cache.hash);
    pthread_rwlock_destroy(&uct_cuda_ipc_rem_mpool_cache.lock);
#endif

    /* There is no guarantee that this cleanup happens before the CUDA driver
     * shutdown. If the driver is already deinitialized, the memory handles
     * cannot be closed, and there is no need to do it, because the driver
     * releases all the mappings anyway. */
    close_handles = (cuDeviceGetCount(&num_devices) != CUDA_ERROR_DEINITIALIZED);

    kh_foreach_value(&uct_cuda_ipc_remote_cache.hash, rem_cache, {
        uct_cuda_ipc_destroy_cache(rem_cache, close_handles);
    })
    kh_destroy_inplace(cuda_ipc_rem_cache, &uct_cuda_ipc_remote_cache.hash);
    ucs_rw_spinlock_cleanup(&uct_cuda_ipc_remote_cache.lock);
}
