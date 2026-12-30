/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_CUDA_IPC_INL
#define UCT_CUDA_IPC_INL

#include <uct/cuda/base/cuda_iface.h>
#include <uct/cuda/cuda_ipc/cuda_ipc_md.h>
#include <uct/cuda/cuda_ipc/cuda_ipc_cache.h>
#include <uct/cuda/base/cuda_ctx.inl>


static UCS_F_ALWAYS_INLINE ucs_status_t
uct_cuda_ipc_check_and_push_ctx(CUdeviceptr address, CUdevice *cuda_device_p,
                                int *is_ctx_pushed)
{
#define UCT_CUDA_IPC_NUM_ATTRS 2
    CUpointer_attribute attr_type[UCT_CUDA_IPC_NUM_ATTRS];
    void *attr_data[UCT_CUDA_IPC_NUM_ATTRS];
    CUcontext cuda_ctx, cuda_ctx_current;
    int cuda_device_ordinal;
    ucs_status_t status;
    CUdevice cuda_device;

    attr_type[0] = CU_POINTER_ATTRIBUTE_CONTEXT;
    attr_data[0] = &cuda_ctx;
    attr_type[1] = CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL;
    attr_data[1] = &cuda_device_ordinal;

    status = UCT_CUDADRV_FUNC_LOG_ERR(
            cuPointerGetAttributes(UCT_CUDA_IPC_NUM_ATTRS, attr_type, attr_data,
                                   address));
    if (ucs_unlikely(status != UCS_OK)) {
        return status;
    }

    ucs_assertv(cuda_device_ordinal >= 0, "cuda_device_ordinal=%d",
                cuda_device_ordinal);

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuDeviceGet(&cuda_device,
                                                  cuda_device_ordinal));
    if (ucs_unlikely(status != UCS_OK)) {
        return status;
    }

    if (cuda_ctx == NULL) {
        status = uct_cuda_ctx_primary_retain(cuda_device, 0, &cuda_ctx);
        if (ucs_unlikely(status != UCS_OK)) {
           return status;
        }

        UCT_CUDADRV_FUNC_LOG_WARN(cuDevicePrimaryCtxRelease(cuda_device));
    }

    status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxGetCurrent(&cuda_ctx_current));
    if (ucs_unlikely(status != UCS_OK)) {
        return status;
    }

    if (cuda_ctx != cuda_ctx_current) {
        status = UCT_CUDADRV_FUNC_LOG_ERR(cuCtxPushCurrent(cuda_ctx));
        if (ucs_unlikely(status != UCS_OK)) {
            return status;
        }

        *is_ctx_pushed = 1;
    } else {
        *is_ctx_pushed = 0;
    }

    *cuda_device_p = cuda_device;
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE void
uct_cuda_ipc_check_and_pop_ctx(int is_ctx_pushed)
{
    if (is_ctx_pushed) {
        UCT_CUDADRV_FUNC_LOG_WARN(cuCtxPopCurrent(NULL));
    }
}

#if HAVE_CUDA_FABRIC || HAVE_DECL_SYS_PIDFD_GETFD
static UCS_F_ALWAYS_INLINE void
uct_cuda_ipc_init_access_desc(CUmemAccessDesc *access_desc, CUdevice cu_dev)
{
    access_desc->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc->flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access_desc->location.id   = cu_dev;
}
#endif

static UCS_F_ALWAYS_INLINE int
uct_cuda_ipc_is_rkey_local(pid_t rkey_pid, ucs_sys_ns_t rkey_pid_ns)
{
    static pid_t pid = 0;

    if (ucs_unlikely(pid == 0)) {
        pid = getpid();
    }

    return (pid == rkey_pid) &&
           (ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID) == rkey_pid_ns);
}

static UCS_F_ALWAYS_INLINE void *
uct_cuda_ipc_rkey_get_local_addr(const uct_cuda_ipc_rkey_t *rkey,
                                 uint64_t remote_addr, const void *mapped_addr)
{
    const ptrdiff_t offset = UCS_PTR_BYTE_DIFF(rkey->d_bptr, remote_addr);

    ucs_assertv(offset <= rkey->b_len, "offset=%ld b_len=%lu", offset,
                rkey->b_len);
    return UCS_PTR_BYTE_OFFSET(mapped_addr, offset);
}

static UCS_F_ALWAYS_INLINE void
uct_cuda_ipc_mapping_init(uct_cuda_ipc_mapping_t *mapping,
                          const uct_cuda_ipc_extended_rkey_t *key,
                          const void *mapped_addr,
                          uct_cuda_ipc_cache_region_t *cache_region)
{
    mapping->pid          = key->super.pid;
    mapping->pid_ns       = key->pid_ns;
    mapping->uuid         = key->super.uuid;
    mapping->d_bptr       = (uintptr_t)key->super.d_bptr;
    mapping->mapped_addr  = mapped_addr;
    mapping->cache_region = cache_region;
}

static UCS_F_ALWAYS_INLINE ucs_status_t uct_cuda_ipc_map_remote_addr(
        uct_cuda_ipc_extended_rkey_t *rkey, uint64_t remote_addr,
        CUdevice cu_dev, const void **mapped_addr_p, void **local_addr_p,
        uct_cuda_ipc_cache_region_t **region_p)
{
    ucs_status_t status;
    void *mapped_addr;

    status = uct_cuda_ipc_map_memhandle(rkey, cu_dev, &mapped_addr, region_p,
                                        UCS_LOG_LEVEL_ERROR);
    if (ucs_unlikely(status != UCS_OK)) {
        return status;
    }

    *mapped_addr_p = mapped_addr;
    *local_addr_p  = uct_cuda_ipc_rkey_get_local_addr(&rkey->super, remote_addr,
                                                      mapped_addr);

    return UCS_OK;
}

#endif
