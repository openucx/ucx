/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "cuda_common.h"
#include <tools/perf/lib/libperf_int.h>

#include <cuda_runtime.h>
#include <ucs/config/parser.h>
#include <ucs/datastruct/list.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/sys/compiler.h>
#include <ucs/sys/math.h>
#include <ucs/sys/ptr_arith.h>
#include <ucs/type/init_once.h>

#include <pthread.h>
#include <string.h>


static ucs_status_t ucx_perf_cuda_init(ucx_perf_context_t *perf)
{
    unsigned group_index;
    unsigned gpu_index;
    int num_gpus;
    ucs_status_t status;

    group_index = rte_call(perf, group_index);

    CUDA_CALL_RET(UCS_ERR_NO_DEVICE, cudaGetDeviceCount, &num_gpus);
    status = ucx_perf_get_device_index(perf, group_index, num_gpus,
                                       "cuda", &gpu_index);
    if (status != UCS_OK) {
        return status;
    }

    CUDA_CALL_RET(UCS_ERR_NO_DEVICE, cudaSetDevice, gpu_index);

    /* actually set device context as calling cudaSetDevice may result in
     * context being initialized lazily */
    cudaFree(0);

    return UCS_OK;
}

static inline ucs_status_t ucx_perf_cuda_mem_alloc(size_t length,
                                                   ucs_memory_type_t mem_type,
                                                   void **address_p)
{
    if (mem_type == UCS_MEMORY_TYPE_CUDA) {
        CUDA_CALL_RET(UCS_ERR_NO_MEMORY, cudaMalloc, address_p, length);
    } else if (mem_type == UCS_MEMORY_TYPE_CUDA_MANAGED) {
        CUDA_CALL_RET(UCS_ERR_NO_MEMORY, cudaMallocManaged, address_p, length,
                      cudaMemAttachGlobal);
    } else {
        ucs_error("invalid memory type %s (%d)",
                  ucs_memory_type_names[mem_type], mem_type);
        return UCS_ERR_INVALID_PARAM;
    }

    return UCS_OK;
}

static ucs_status_t ucx_perf_cuda_alloc_mem_alloc(
        const ucx_perf_context_t *perf, size_t length, void **address_p)
{
    (void)perf;
    return ucx_perf_cuda_mem_alloc(length, UCS_MEMORY_TYPE_CUDA, address_p);
}

static void ucx_perf_cuda_alloc_mem_free(const ucx_perf_context_t *perf,
                                         void *address)
{
    (void)perf;
    CUDA_CALL_WARN(cudaFree, address);
}

#if CUDART_VERSION >= 11020
static ucs_status_t ucx_perf_cuda_async_mem_alloc(
        const ucx_perf_context_t *perf, size_t length, void **address_p)
{
    cudaError_t cerr;
    void *address;

    (void)perf;

    CUDA_CALL_RET(UCS_ERR_NO_MEMORY, cudaMallocAsync, &address, length, 0);
    cerr = cudaStreamSynchronize(0);
    if (cerr != cudaSuccess) {
        ucs_error("cudaStreamSynchronize() failed: %d (%s)", (int)cerr,
                  cudaGetErrorString(cerr));
        CUDA_CALL_WARN(cudaFreeAsync, address, 0);
        CUDA_CALL_WARN(cudaStreamSynchronize, 0);
        return UCS_ERR_IO_ERROR;
    }

    *address_p = address;
    return UCS_OK;
}

static void ucx_perf_cuda_async_mem_free(
        const ucx_perf_context_t *perf, void *address)
{
    (void)perf;

    CUDA_CALL_WARN(cudaStreamSynchronize, 0);
    CUDA_CALL_WARN(cudaFreeAsync, address, 0);
    CUDA_CALL_WARN(cudaStreamSynchronize, 0);
}
#endif

static ucs_status_t ucx_perf_cuda_uct_reg_mem(
        const ucx_perf_context_t *perf, size_t length,
        ucs_memory_type_t mem_type, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    uct_md_attr_v2_t md_attr = {.field_mask = UCT_MD_ATTR_FIELD_REG_ALIGNMENT};
    size_t reg_length;
    void *reg_address;
    ucs_status_t status;

    status = uct_md_query_v2(perf->uct.md, &md_attr);
    if (status != UCS_OK) {
        ucs_error("uct_md_query_v2() returned %d", status);
        return status;
    }

    /* Register memory respecting MD reg_alignment */
    reg_address = alloc_mem->address;
    reg_length  = length;
    ucs_align_ptr_range(&reg_address, &reg_length, md_attr.reg_alignment);

    status = uct_perf_md_mem_reg(perf->uct.md, reg_address, reg_length, flags,
                                 mem_type, &alloc_mem->memh);
    if (status != UCS_OK) {
        ucs_error("failed to register memory");
        return status;
    }

    alloc_mem->mem_type = mem_type;
    alloc_mem->md       = perf->uct.md;
    alloc_mem->length   = length;
    return UCS_OK;
}

static ucs_status_t ucx_perf_cuda_uct_alloc_reg_mem(
        const ucx_perf_context_t *perf, size_t length,
        ucs_memory_type_t mem_type, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    ucs_status_t status;

    status = ucx_perf_cuda_mem_alloc(length, mem_type, &alloc_mem->address);
    if (status != UCS_OK) {
        return status;
    }

    status = ucx_perf_cuda_uct_reg_mem(perf, length, mem_type, flags,
                                       alloc_mem);
    if (status != UCS_OK) {
        CUDA_CALL_WARN(cudaFree, alloc_mem->address);
        return status;
    }

    return UCS_OK;
}

static ucs_status_t ucx_perf_cuda_uct_alloc(const ucx_perf_context_t *perf,
                                            size_t length, unsigned flags,
                                            uct_allocated_memory_t *alloc_mem)
{
    return ucx_perf_cuda_uct_alloc_reg_mem(perf, length, UCS_MEMORY_TYPE_CUDA,
                                           flags, alloc_mem);
}

static ucs_status_t ucx_perf_cuda_managed_uct_alloc(
        const ucx_perf_context_t *perf, size_t length, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    return ucx_perf_cuda_uct_alloc_reg_mem(perf, length,
                                           UCS_MEMORY_TYPE_CUDA_MANAGED, flags,
                                           alloc_mem);
}

/* Read a configuration value of the cuda_cpy memory domain, for example
 * "ASYNC_MEM_TYPE" for UCX_CUDA_COPY_ASYNC_MEM_TYPE. */
static UCS_F_MAYBE_UNUSED ucs_status_t
ucx_perf_cuda_copy_config_get(const char *name, char *value, size_t max)
{
    uct_component_h *components = NULL;
    unsigned num_components     = 0;
    uct_component_attr_t component_attr;
    uct_md_config_t *md_config;
    ucs_status_t status;
    unsigned i;

    status = uct_query_components(&components, &num_components);
    if (status != UCS_OK) {
        ucs_debug("failed to query UCT components: %s",
                  ucs_status_string(status));
        return status;
    }

    status = UCS_ERR_NO_ELEM;
    for (i = 0; i < num_components; ++i) {
        component_attr.field_mask = UCT_COMPONENT_ATTR_FIELD_NAME;
        if ((uct_component_query(components[i], &component_attr) != UCS_OK) ||
            strcmp(component_attr.name, "cuda_cpy")) {
            continue;
        }

        status = uct_md_config_read(components[i], NULL, NULL, &md_config);
        if (status != UCS_OK) {
            ucs_debug("failed to read cuda_cpy MD config: %s",
                      ucs_status_string(status));
            break;
        }

        status = uct_config_get(md_config, name, value, max);
        uct_config_release(md_config);
        if (status != UCS_OK) {
            ucs_debug("failed to get %s: %s", name, ucs_status_string(status));
        }
        break;
    }

    uct_release_component_list(components);
    if (status == UCS_ERR_NO_ELEM) {
        ucs_debug("cuda_cpy component not found, cannot get %s", name);
    }
    return status;
}

#if CUDART_VERSION >= 11020
/* Resolve async allocation memory type from UCX_CUDA_COPY_ASYNC_MEM_TYPE. */
static ucs_memory_type_t ucx_perf_cuda_async_configured_mem_type(void)
{
    static ucs_init_once_t init_once         = UCS_INIT_ONCE_INITIALIZER;
    static ucs_memory_type_t cached_mem_type = UCS_MEMORY_TYPE_CUDA_MANAGED;
    char value[64];
    ucs_memory_type_t mem_type;

    UCS_INIT_ONCE(&init_once) {
        if (ucx_perf_cuda_copy_config_get("ASYNC_MEM_TYPE", value,
                                          sizeof(value)) != UCS_OK) {
            continue; /* jump out of INIT_ONCE section */
        }

        for (mem_type = 0; mem_type < UCS_MEMORY_TYPE_LAST; ++mem_type) {
            if (strcmp(value, ucs_memory_type_names[mem_type])) {
                continue;
            }

            if ((mem_type == UCS_MEMORY_TYPE_CUDA) ||
                (mem_type == UCS_MEMORY_TYPE_CUDA_MANAGED)) {
                cached_mem_type = mem_type;
            } else {
                ucs_warn("wrong memory type for async memory allocations: "
                         "\"%s\"; cuda-managed will be used instead",
                         value);
            }
            break;
        }
    }

    return cached_mem_type;
}

static ucs_memory_type_t
ucx_perf_cuda_async_mem_type(const ucx_perf_context_t *perf,
                             const void *address, size_t length)
{
    ucs_memory_type_t mem_type;
    ucs_status_t status;

    if (perf->params.api != UCX_PERF_API_UCT) {
        return UCS_MEMORY_TYPE_LAST;
    }

    status = uct_md_detect_memory_type(perf->uct.md, address, length,
                                       &mem_type);
    if (status == UCS_OK) {
        return mem_type;
    }

    mem_type = ucx_perf_cuda_async_configured_mem_type();
    ucs_debug("failed to detect cuda async memory type: %s, using %s",
              ucs_status_string(status), ucs_memory_type_names[mem_type]);
    return mem_type;
}

static ucs_memory_type_t
ucx_perf_cuda_async_resolve_mem_type(const ucx_perf_allocator_t *allocator)
{
    (void)allocator;
    return ucx_perf_cuda_async_configured_mem_type();
}

static ucs_status_t ucx_perf_cuda_async_uct_alloc(
        const ucx_perf_context_t *perf, size_t length, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    ucs_memory_type_t mem_type;
    ucs_status_t status;

    status = ucx_perf_cuda_async_mem_alloc(perf, length, &alloc_mem->address);
    if (status != UCS_OK) {
        return status;
    }

    mem_type = ucx_perf_cuda_async_mem_type(perf, alloc_mem->address, length);
    status = ucx_perf_cuda_uct_reg_mem(perf, length, mem_type, flags,
                                       alloc_mem);
    if (status != UCS_OK) {
        ucx_perf_cuda_async_mem_free(perf, alloc_mem->address);
        return status;
    }

    return UCS_OK;
}
#endif

static void ucx_perf_cuda_uct_dereg(const ucx_perf_context_t *perf,
                                    uct_allocated_memory_t *alloc_mem)
{
    ucs_status_t status;

    ucs_assert(alloc_mem->md == perf->uct.md);

    status = uct_md_mem_dereg(perf->uct.md, alloc_mem->memh);
    if (status != UCS_OK) {
        ucs_error("failed to deregister memory");
    }
}

static void ucx_perf_cuda_uct_free(const ucx_perf_context_t *perf,
                                   uct_allocated_memory_t *alloc_mem)
{
    ucx_perf_cuda_uct_dereg(perf, alloc_mem);
    CUDA_CALL_WARN(cudaFree, alloc_mem->address);
}

#if CUDART_VERSION >= 11020
static void ucx_perf_cuda_async_uct_free(const ucx_perf_context_t *perf,
                                         uct_allocated_memory_t *alloc_mem)
{
    ucx_perf_cuda_uct_dereg(perf, alloc_mem);
    ucx_perf_cuda_async_mem_free(perf, alloc_mem->address);
}
#endif

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN

/* Only UCX_CUDA_COPY_ENABLE_FABRIC=y requests fabric handles: treating the
 * default "try" as enabled would silently change which transports can access
 * localized buffers. */
static int ucx_perf_cuda_localized_fabric_enabled(void)
{
    static ucs_init_once_t init_once = UCS_INIT_ONCE_INITIALIZER;
    static int enabled               = 0;
    int enable_fabric;
    char value[16];

    UCS_INIT_ONCE(&init_once) {
        if ((ucx_perf_cuda_copy_config_get("ENABLE_FABRIC", value,
                                           sizeof(value)) == UCS_OK) &&
            ucs_config_sscanf_ternary(value, &enable_fabric, NULL)) {
            enabled = (enable_fabric == UCS_YES);
        }
    }

    return enabled;
}

static ucs_status_t ucx_perf_cuda_localized_mem_alloc(
        const ucx_perf_context_t *UCS_V_UNUSED perf, size_t length,
        void **address_p)
{
    CUmemAllocationProp prop    = {};
    CUmemAccessDesc access_desc = {};
    CUdeviceptr dptr            = 0;
    int fabric                  = ucx_perf_cuda_localized_fabric_enabled();
    CUmemGenericAllocationHandle handle;
    size_t granularity, alloc_length;
    int device;
    ucs_status_t status;
    uint64_t allowed_types;

    CUDA_CALL_RET(UCS_ERR_NO_DEVICE, cudaGetDevice, &device);

    /* Request a VMM allocation localized to a specific GPU locality domain.
     * localityDomainId is always 0: perftest has no parameter to select a
     * domain, and the other domains of a multi-domain GPU can be exposed
     * later if there is a need for it.
     * gpuDirectRDMACapable is always 0: this allocator's purpose is strict
     * domain-local placement, and requesting GDR-capable placement is
     * rejected by the driver for locality-domain allocations. */
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;

    prop.location.localized.deviceId         = (unsigned char)device;
    prop.location.localized.localityDomainId = 0;
    prop.allocFlags.gpuDirectRDMACapable     = 0;
    if (fabric) {
        prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    }

    CUDA_DRV_CALL_RET(UCS_ERR_NO_MEMORY, cuMemGetAllocationGranularity,
                      &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

    alloc_length = ucs_align_up(length, granularity);

    CUDA_DRV_CALL_RET(UCS_ERR_NO_MEMORY, cuMemCreate, &handle, alloc_length,
                      &prop, 0);

    status = UCS_ERR_NO_MEMORY;
    CUDA_DRV_CALL(goto out_release_handle, UCS_LOG_LEVEL_ERROR,
                  cuMemAddressReserve, &dptr, alloc_length, granularity, 0, 0);

    status = UCS_ERR_IO_ERROR;
    CUDA_DRV_CALL(goto err_address_free, UCS_LOG_LEVEL_ERROR, cuMemMap, dptr,
                  alloc_length, 0, handle, 0);

    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id   = device;
    access_desc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    CUDA_DRV_CALL(goto err_unmap, UCS_LOG_LEVEL_ERROR, cuMemSetAccess, dptr,
                  alloc_length, &access_desc, 1);

    if (fabric) {
        status = UCS_ERR_UNSUPPORTED;
        CUDA_DRV_CALL(goto err_unmap, UCS_LOG_LEVEL_ERROR,
                      cuPointerGetAttribute, &allowed_types,
                      CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES, dptr);
        if (!(allowed_types & CU_MEM_HANDLE_TYPE_FABRIC)) {
            ucs_error("localized memory at %p of size %zu does not have "
                      "fabric handle type", (void*)dptr, alloc_length);
            goto err_unmap;
        }
    }

    /* The mapping keeps the allocation alive, so the handle is released here
     * and the memory is reclaimed when the range is unmapped. */
    *address_p = (void*)dptr;
    status     = UCS_OK;
    goto out_release_handle;

err_unmap:
    CUDA_DRV_CALL_WARN(cuMemUnmap, dptr, alloc_length);
err_address_free:
    CUDA_DRV_CALL_WARN(cuMemAddressFree, dptr, alloc_length);
out_release_handle:
    CUDA_DRV_CALL_WARN(cuMemRelease, handle);
    return status;
}

static void
ucx_perf_cuda_localized_mem_free(const ucx_perf_context_t *UCS_V_UNUSED perf,
                                 void *address)
{
    CUdeviceptr dptr = (CUdeviceptr)address;
    CUdeviceptr base;
    size_t alloc_length;

    /* mem_alloc()/uct_alloc() only return a bare address, with no slot to
     * stash the mapped length across the buffer's lifetime, so it is
     * re-derived here. The range cannot be unmapped without it, and the query
     * only fails for an address which was never mapped. */
    CUDA_DRV_CALL(return, UCS_LOG_LEVEL_ERROR, cuMemGetAddressRange, &base,
                  &alloc_length, dptr);

    CUDA_DRV_CALL_WARN(cuMemUnmap, dptr, alloc_length);
    CUDA_DRV_CALL_WARN(cuMemAddressFree, dptr, alloc_length);
}

static ucs_status_t ucx_perf_cuda_localized_uct_alloc(
        const ucx_perf_context_t *perf, size_t length, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    ucs_status_t status;

    status = ucx_perf_cuda_localized_mem_alloc(perf, length,
                                               &alloc_mem->address);
    if (status != UCS_OK) {
        return status;
    }

    status = ucx_perf_cuda_uct_reg_mem(perf, length, UCS_MEMORY_TYPE_CUDA,
                                       flags, alloc_mem);
    if (status != UCS_OK) {
        ucx_perf_cuda_localized_mem_free(perf, alloc_mem->address);
        return status;
    }

    return UCS_OK;
}

static void ucx_perf_cuda_localized_uct_free(const ucx_perf_context_t *perf,
                                             uct_allocated_memory_t *alloc_mem)
{
    ucx_perf_cuda_uct_dereg(perf, alloc_mem);
    ucx_perf_cuda_localized_mem_free(perf, alloc_mem->address);
}

#endif /* HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN */

#if HAVE_CUDA_FABRIC

/* Number of chunks cuda-vmm-multi aims for, as long as every message still
 * spans several chunks */
#define UCX_PERF_CUDA_VMM_MULTI_CHUNKS 16

/* A buffer made of fabric-exportable chunks mapped back to back in a single
 * address reservation */
typedef struct {
    ucs_list_link_t              list;
    CUdeviceptr                  dptr;
    size_t                       chunk_size;
    unsigned                     num_chunks;
    CUmemGenericAllocationHandle handles[];
} ucx_perf_cuda_vmm_alloc_t;

/* mem_free() only gets the buffer address, and cuMemGetAddressRange() would
 * return the range of a single chunk, so the layout of every buffer is kept
 * here until it is freed */
static UCS_LIST_HEAD(ucx_perf_cuda_vmm_allocs);

/* Protects ucx_perf_cuda_vmm_allocs, which is shared by concurrent runs */
static pthread_mutex_t ucx_perf_cuda_vmm_allocs_lock =
        PTHREAD_MUTEX_INITIALIZER;

/* Unmap all the mapped chunks before releasing their handles, so the
 * allocations stay referenced until their last mapping is gone */
static void ucx_perf_cuda_vmm_destroy(ucx_perf_cuda_vmm_alloc_t *alloc,
                                      unsigned num_created,
                                      unsigned num_mapped)
{
    unsigned i;

    for (i = 0; i < num_mapped; ++i) {
        CUDA_DRV_CALL_WARN(cuMemUnmap, alloc->dptr + (i * alloc->chunk_size),
                           alloc->chunk_size);
    }

    for (i = 0; i < num_created; ++i) {
        CUDA_DRV_CALL_WARN(cuMemRelease, alloc->handles[i]);
    }

    if (alloc->dptr != 0) {
        CUDA_DRV_CALL_WARN(cuMemAddressFree, alloc->dptr,
                           alloc->chunk_size * alloc->num_chunks);
    }

    ucs_free(alloc);
}

static ucs_status_t
ucx_perf_cuda_vmm_mem_alloc_chunks(size_t length, unsigned max_chunks,
                                   size_t msg_size, void **address_p)
{
    CUmemAllocationProp prop    = {};
    CUmemAccessDesc access_desc = {};
    unsigned num_created        = 0;
    unsigned num_mapped         = 0;
    ucx_perf_cuda_vmm_alloc_t *alloc;
    size_t granularity, chunk_size, total_length;
    unsigned num_chunks;
    uint64_t allowed_types;
    ucs_status_t status;
    int device;

    CUDA_CALL_RET(UCS_ERR_NO_DEVICE, cudaGetDevice, &device);

    prop.type                            = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type                   = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id                     = device;
    prop.requestedHandleTypes            = CU_MEM_HANDLE_TYPE_FABRIC;
    prop.allocFlags.gpuDirectRDMACapable = 1;

    CUDA_DRV_CALL_RET(UCS_ERR_NO_MEMORY, cuMemGetAllocationGranularity,
                      &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);

    /* Split the buffer into up to max_chunks chunks, which cannot be smaller
     * than the granularity */
    chunk_size = ucs_max(ucs_align_up(ucs_div_round_up(length, max_chunks),
                                      granularity),
                         granularity);

    /* A key may be packed only for the range of one message, so a message
     * which fits in a single chunk would be packed as a single-chunk key */
    if (max_chunks > 1) {
        if (msg_size <= granularity) {
            ucs_error("cuda vmm message of %zu bytes must be larger than the "
                      "allocation granularity of %zu bytes to span several "
                      "chunks", msg_size, granularity);
            return UCS_ERR_INVALID_PARAM;
        }

        chunk_size = ucs_min(chunk_size,
                             ucs_align_down(msg_size - 1, granularity));
    }

    num_chunks   = ucs_max(ucs_div_round_up(length, chunk_size), 1);
    total_length = chunk_size * num_chunks;

    alloc = ucs_calloc(1, sizeof(*alloc) +
                                  (num_chunks * sizeof(*alloc->handles)),
                       "cuda_vmm_alloc");
    if (alloc == NULL) {
        ucs_error("failed to allocate cuda vmm descriptor for %u chunks",
                  num_chunks);
        return UCS_ERR_NO_MEMORY;
    }

    alloc->chunk_size = chunk_size;
    alloc->num_chunks = num_chunks;

    status = UCS_ERR_NO_MEMORY;
    CUDA_DRV_CALL(goto err, UCS_LOG_LEVEL_ERROR, cuMemAddressReserve,
                  &alloc->dptr, total_length, granularity, 0, 0);

    for (; num_created < num_chunks; ++num_created) {
        /* Fails without an IMEX channel for fabric handles */
        CUDA_DRV_CALL(goto err, UCS_LOG_LEVEL_ERROR, cuMemCreate,
                      &alloc->handles[num_created], chunk_size, &prop, 0);
    }

    status = UCS_ERR_IO_ERROR;
    for (; num_mapped < num_chunks; ++num_mapped) {
        CUDA_DRV_CALL(goto err, UCS_LOG_LEVEL_ERROR, cuMemMap,
                      alloc->dptr + (num_mapped * chunk_size), chunk_size, 0,
                      alloc->handles[num_mapped], 0);
    }

    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id   = device;
    access_desc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    CUDA_DRV_CALL(goto err, UCS_LOG_LEVEL_ERROR, cuMemSetAccess, alloc->dptr,
                  total_length, &access_desc, 1);

    status = UCS_ERR_UNSUPPORTED;
    CUDA_DRV_CALL(goto err, UCS_LOG_LEVEL_ERROR, cuPointerGetAttribute,
                  &allowed_types, CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES,
                  alloc->dptr);
    if (!(allowed_types & CU_MEM_HANDLE_TYPE_FABRIC)) {
        ucs_error("cuda vmm memory at %p of size %zu does not have fabric "
                  "handle type", (void*)alloc->dptr, total_length);
        goto err;
    }

    ucs_debug("allocated cuda vmm memory at %p of size %zu with %u chunk(s) "
              "of %zu bytes", (void*)alloc->dptr, total_length, num_chunks,
              chunk_size);

    pthread_mutex_lock(&ucx_perf_cuda_vmm_allocs_lock);
    ucs_list_add_tail(&ucx_perf_cuda_vmm_allocs, &alloc->list);
    pthread_mutex_unlock(&ucx_perf_cuda_vmm_allocs_lock);

    *address_p = (void*)alloc->dptr;
    return UCS_OK;

err:
    ucx_perf_cuda_vmm_destroy(alloc, num_created, num_mapped);
    return status;
}

static ucs_status_t
ucx_perf_cuda_vmm_mem_alloc(const ucx_perf_context_t *UCS_V_UNUSED perf,
                            size_t length, void **address_p)
{
    return ucx_perf_cuda_vmm_mem_alloc_chunks(length, 1, 0, address_p);
}

static ucs_status_t
ucx_perf_cuda_vmm_multi_mem_alloc(const ucx_perf_context_t *perf,
                                  size_t length, void **address_p)
{
    return ucx_perf_cuda_vmm_mem_alloc_chunks(
            length, UCX_PERF_CUDA_VMM_MULTI_CHUNKS,
            ucx_perf_get_message_size(&perf->params), address_p);
}

static void
ucx_perf_cuda_vmm_mem_free(const ucx_perf_context_t *UCS_V_UNUSED perf,
                           void *address)
{
    ucx_perf_cuda_vmm_alloc_t *found = NULL;
    ucx_perf_cuda_vmm_alloc_t *alloc;

    pthread_mutex_lock(&ucx_perf_cuda_vmm_allocs_lock);
    ucs_list_for_each(alloc, &ucx_perf_cuda_vmm_allocs, list) {
        if (alloc->dptr == (CUdeviceptr)address) {
            ucs_list_del(&alloc->list);
            found = alloc;
            break;
        }
    }
    pthread_mutex_unlock(&ucx_perf_cuda_vmm_allocs_lock);

    if (found == NULL) {
        ucs_error("cuda vmm memory at %p was not allocated by perftest",
                  address);
        return;
    }

    ucx_perf_cuda_vmm_destroy(found, found->num_chunks, found->num_chunks);
}

static ucs_status_t
ucx_perf_cuda_vmm_uct_alloc_common(const ucx_perf_context_t *perf,
                                   size_t length, unsigned flags,
                                   ucx_perf_mem_alloc_func_t mem_alloc,
                                   uct_allocated_memory_t *alloc_mem)
{
    ucs_status_t status;

    status = mem_alloc(perf, length, &alloc_mem->address);
    if (status != UCS_OK) {
        return status;
    }

    status = ucx_perf_cuda_uct_reg_mem(perf, length, UCS_MEMORY_TYPE_CUDA,
                                       flags, alloc_mem);
    if (status != UCS_OK) {
        ucx_perf_cuda_vmm_mem_free(perf, alloc_mem->address);
        return status;
    }

    return UCS_OK;
}

static ucs_status_t ucx_perf_cuda_vmm_uct_alloc(
        const ucx_perf_context_t *perf, size_t length, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    return ucx_perf_cuda_vmm_uct_alloc_common(perf, length, flags,
                                              ucx_perf_cuda_vmm_mem_alloc,
                                              alloc_mem);
}

static ucs_status_t ucx_perf_cuda_vmm_multi_uct_alloc(
        const ucx_perf_context_t *perf, size_t length, unsigned flags,
        uct_allocated_memory_t *alloc_mem)
{
    return ucx_perf_cuda_vmm_uct_alloc_common(
            perf, length, flags, ucx_perf_cuda_vmm_multi_mem_alloc, alloc_mem);
}

static void ucx_perf_cuda_vmm_uct_free(const ucx_perf_context_t *perf,
                                       uct_allocated_memory_t *alloc_mem)
{
    ucx_perf_cuda_uct_dereg(perf, alloc_mem);
    ucx_perf_cuda_vmm_mem_free(perf, alloc_mem->address);
}

#endif /* HAVE_CUDA_FABRIC */

static void ucx_perf_cuda_memcpy(void *dst, ucs_memory_type_t dst_mem_type,
                                 const void *src, ucs_memory_type_t src_mem_type,
                                 size_t count)
{
    CUDA_CALL_ERR(cudaMemcpy, dst, src, count, cudaMemcpyDefault);
    CUDA_CALL_ERR(cudaDeviceSynchronize);
}

static void* ucx_perf_cuda_memset(void *dst, int value, size_t count)
{
    CUDA_CALL_RET(dst, cudaMemset, dst, value, count);
    CUDA_CALL_ERR(cudaDeviceSynchronize);
    return dst;
}

#if CUDART_VERSION >= 11020
static ucx_perf_allocator_t cuda_async_allocator = {
    .name             = "cuda-async",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA_MANAGED,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_async_uct_alloc,
    .uct_free         = ucx_perf_cuda_async_uct_free,
    .mem_alloc        = ucx_perf_cuda_async_mem_alloc,
    .mem_free         = ucx_perf_cuda_async_mem_free,
    .detect_mem_type  = ucx_perf_cuda_async_mem_type,
    .resolve_mem_type = ucx_perf_cuda_async_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};
#endif

static ucx_perf_allocator_t cuda_ucp_allocator = {
    .name             = "cuda",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_uct_alloc,
    .uct_free         = ucx_perf_cuda_uct_free,
    .resolve_mem_type = ucx_perf_allocator_default_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};

static ucx_perf_allocator_t cuda_alloc_allocator = {
    .name             = "cuda-alloc",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_uct_alloc,
    .uct_free         = ucx_perf_cuda_uct_free,
    .mem_alloc        = ucx_perf_cuda_alloc_mem_alloc,
    .mem_free         = ucx_perf_cuda_alloc_mem_free,
    .resolve_mem_type = ucx_perf_allocator_default_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};

static ucx_perf_allocator_t cuda_managed_allocator = {
    .name             = "cuda-managed",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA_MANAGED,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_managed_uct_alloc,
    .uct_free         = ucx_perf_cuda_uct_free,
    .resolve_mem_type = ucx_perf_allocator_default_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
static ucx_perf_allocator_t cuda_localized_allocator = {
    .name             = "cuda-localized",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_localized_uct_alloc,
    .uct_free         = ucx_perf_cuda_localized_uct_free,
    .mem_alloc        = ucx_perf_cuda_localized_mem_alloc,
    .mem_free         = ucx_perf_cuda_localized_mem_free,
    .resolve_mem_type = ucx_perf_allocator_default_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};
#endif

#if HAVE_CUDA_FABRIC
static ucx_perf_allocator_t cuda_vmm_allocator = {
    .name             = "cuda-vmm",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_vmm_uct_alloc,
    .uct_free         = ucx_perf_cuda_vmm_uct_free,
    .mem_alloc        = ucx_perf_cuda_vmm_mem_alloc,
    .mem_free         = ucx_perf_cuda_vmm_mem_free,
    .resolve_mem_type = ucx_perf_allocator_default_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};

static ucx_perf_allocator_t cuda_vmm_multi_allocator = {
    .name             = "cuda-vmm-multi",
    .flags            = UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID,
    .default_mem_type = UCS_MEMORY_TYPE_CUDA,
    .init             = ucx_perf_cuda_init,
    .uct_alloc        = ucx_perf_cuda_vmm_multi_uct_alloc,
    .uct_free         = ucx_perf_cuda_vmm_uct_free,
    .mem_alloc        = ucx_perf_cuda_vmm_multi_mem_alloc,
    .mem_free         = ucx_perf_cuda_vmm_mem_free,
    .resolve_mem_type = ucx_perf_allocator_default_resolve_mem_type,
    .memcpy           = ucx_perf_cuda_memcpy,
    .memset           = ucx_perf_cuda_memset
};
#endif

UCS_STATIC_INIT {
    ucx_perf_allocator_register(&cuda_ucp_allocator);
    ucx_perf_allocator_register(&cuda_alloc_allocator);
    ucx_perf_allocator_register(&cuda_managed_allocator);
#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    ucx_perf_allocator_register(&cuda_localized_allocator);
#endif
#if CUDART_VERSION >= 11020
    ucx_perf_allocator_register(&cuda_async_allocator);
#endif
#if HAVE_CUDA_FABRIC
    ucx_perf_allocator_register(&cuda_vmm_allocator);
    ucx_perf_allocator_register(&cuda_vmm_multi_allocator);
#endif
}

UCS_STATIC_CLEANUP {
#if HAVE_CUDA_FABRIC
    ucx_perf_allocator_unregister(&cuda_vmm_multi_allocator);
    ucx_perf_allocator_unregister(&cuda_vmm_allocator);
#endif
#if CUDART_VERSION >= 11020
    ucx_perf_allocator_unregister(&cuda_async_allocator);
#endif
#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    ucx_perf_allocator_unregister(&cuda_localized_allocator);
#endif
    ucx_perf_allocator_unregister(&cuda_managed_allocator);
    ucx_perf_allocator_unregister(&cuda_alloc_allocator);
    ucx_perf_allocator_unregister(&cuda_ucp_allocator);
}
