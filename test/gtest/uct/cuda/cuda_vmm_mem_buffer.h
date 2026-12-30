/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_TEST_CUDA_VMM_MEM_BUFFER_H
#define UCT_TEST_CUDA_VMM_MEM_BUFFER_H

#include <common/test_helpers.h>
#include <cuda.h>
#include <vector>

extern "C" {
#include <ucs/sys/ptr_arith.h>
}

static inline CUresult uct_test_cuda_ctx_create_compat(CUcontext *ctx,
                                                       unsigned int flags,
                                                       CUdevice dev)
{
#if CUDA_VERSION >= 13000
    CUctxCreateParams ctx_create_params = {};
    return cuCtxCreate(ctx, &ctx_create_params, flags, dev);
#else
    return cuCtxCreate(ctx, flags, dev);
#endif
}

class cuda_vmm_mem_buffer {
public:
    cuda_vmm_mem_buffer() = default;

    /* Reserve one virtual range and back it by @a num_chunks separate physical
     * allocations, each of the granularity-aligned chunk size */
    cuda_vmm_mem_buffer(size_t size, ucs_memory_type_t mem_type,
                        size_t num_chunks = 1)
    {
        skip_unless_ok(alloc(size, 0, CU_MEM_LOCATION_TYPE_DEVICE,
                             num_chunks));
    }

    virtual ~cuda_vmm_mem_buffer()
    {
        cleanup();
    }

    void *ptr() const
    {
        return (void*)m_ptr;
    }

    /* total mapped length, which is the chunk size times the chunk count */
    size_t size() const
    {
        return m_size;
    }

    size_t chunk_size() const
    {
        return m_chunk_size;
    }

    CUresult alloc(size_t size, unsigned handle_type,
                   CUmemLocationType location_type  = CU_MEM_LOCATION_TYPE_DEVICE,
                   size_t num_chunks                = 1,
                   unsigned char locality_domain_id = 0,
                   bool gdr_capable                 = false,
                   unsigned short usage             = 0)
    {
        size_t granularity             = 0;
        CUmemAllocationProp prop       = {};
        CUmemAccessDesc access_desc[2] = {};
        unsigned num_access            = 1;
        bool host_located              = false;
        CUresult ret;
        CUdevice device;
        if (cuCtxGetDevice(&device) != CUDA_SUCCESS) {
            UCS_TEST_ABORT("failed to get the device handle for the current "
                           "context");
        }

        prop.type                            = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type                   = location_type;
        prop.allocFlags.gpuDirectRDMACapable = gdr_capable;
#ifdef CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE
        prop.allocFlags.usage                = usage;
#endif
#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        if (location_type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
            prop.location.localized.deviceId         = (unsigned char)device;
            prop.location.localized.localityDomainId = locality_domain_id;
        } else
#endif
        {
            host_located      = (location_type != CU_MEM_LOCATION_TYPE_DEVICE);
            prop.location.id = host_located ? 0 : device;
        }
        if (handle_type != 0) {
            prop.requestedHandleTypes = (CUmemAllocationHandleType)handle_type;
        }

        ret = cuMemGetAllocationGranularity(&granularity, &prop,
                                            CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (ret != CUDA_SUCCESS) {
            goto err;
        }

        m_chunk_size = ucs_align_up(size, granularity);
        m_size       = m_chunk_size * num_chunks;

        ret = cuMemAddressReserve(&m_ptr, m_size, 0, 0, 0);
        if (ret != CUDA_SUCCESS) {
            m_ptr = 0;
            goto err;
        }

        for (size_t i = 0; i < num_chunks; ++i) {
            CUmemGenericAllocationHandle alloc_handle;

            ret = cuMemCreate(&alloc_handle, m_chunk_size, &prop, 0);
            if (ret != CUDA_SUCCESS) {
                goto err;
            }

            m_alloc_handles.push_back(alloc_handle);

            ret = cuMemMap(m_ptr + (i * m_chunk_size), m_chunk_size, 0,
                           alloc_handle, 0);
            if (ret != CUDA_SUCCESS) {
                goto err;
            }

            ++m_num_mapped;
        }

        access_desc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access_desc[0].location.id   = device;
        access_desc[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (host_located) {
            access_desc[1].location.type = location_type;
            access_desc[1].location.id   = 0;
            access_desc[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            num_access                   = 2;
        }

        ret = cuMemSetAccess(m_ptr, m_size, access_desc, num_access);
        if (ret != CUDA_SUCCESS) {
            goto err;
        }

        return CUDA_SUCCESS;

    err:
        cleanup();
        return ret;
    }

protected:
    static void skip_unless_ok(CUresult result)
    {
        if (result != CUDA_SUCCESS) {
            UCS_TEST_SKIP_R("failed to allocate CUDA VMM memory");
        }
    }

private:
    /* Unmap only the chunks which were actually mapped, so this is also the
     * unwind path of a partially completed alloc() */
    void cleanup()
    {
        for (size_t i = 0; i < m_num_mapped; ++i) {
            cuMemUnmap(m_ptr + (i * m_chunk_size), m_chunk_size);
        }

        for (auto alloc_handle : m_alloc_handles) {
            EXPECT_EQ(CUDA_SUCCESS, cuMemRelease(alloc_handle));
        }

        if (m_ptr != 0) {
            cuMemAddressFree(m_ptr, m_size);
        }

        m_alloc_handles.clear();
        m_num_mapped = 0;
        m_ptr        = 0;
    }

    size_t m_chunk_size = 0;
    size_t m_size       = 0;
    size_t m_num_mapped = 0;
    std::vector<CUmemGenericAllocationHandle> m_alloc_handles;
    CUdeviceptr m_ptr = 0;
};

#if HAVE_CUDA_FABRIC
class cuda_fabric_mem_buffer : public cuda_vmm_mem_buffer {
public:
    cuda_fabric_mem_buffer(size_t size, ucs_memory_type_t mem_type,
                           size_t num_chunks = 1)
    {
        skip_unless_ok(alloc(size, CU_MEM_HANDLE_TYPE_FABRIC,
                             CU_MEM_LOCATION_TYPE_DEVICE, num_chunks));
    }
};
#endif

class cuda_posix_fd_mem_buffer : public cuda_vmm_mem_buffer {
public:
    cuda_posix_fd_mem_buffer(size_t size, ucs_memory_type_t mem_type)
    {
        skip_unless_ok(alloc(size, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
    }
};

/* Device memory allocated as GPUDirect RDMA capable */
class cuda_gdr_vmm_mem_buffer : public cuda_vmm_mem_buffer {
public:
    cuda_gdr_vmm_mem_buffer(size_t size, ucs_memory_type_t mem_type,
                            size_t num_chunks = 1)
    {
        skip_unless_ok(alloc(size, 0, CU_MEM_LOCATION_TYPE_DEVICE, num_chunks,
                             0, true));
    }
};

#if CUDA_VERSION >= 12020
class cuda_host_vmm_mem_buffer : public cuda_vmm_mem_buffer {
public:
    cuda_host_vmm_mem_buffer(size_t size, ucs_memory_type_t mem_type)
    {
        skip_unless_ok(alloc(size, 0, CU_MEM_LOCATION_TYPE_HOST_NUMA));
    }
};
#endif

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
/* Memory localized to a single GPU locality domain, which the driver cannot
 * allocate as GPUDirect RDMA capable */
class cuda_localized_mem_buffer : public cuda_vmm_mem_buffer {
public:
    cuda_localized_mem_buffer(size_t size, ucs_memory_type_t mem_type)
    {
        skip_unless_ok(
                alloc(size, 0, CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN));
    }
};

#ifdef CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE
/* Localized memory allowed GPUDirect RDMA over PCIe, which MPS MLOPart reports
 * as device memory */
class cuda_localized_pcie_mem_buffer : public cuda_vmm_mem_buffer {
public:
    cuda_localized_pcie_mem_buffer(size_t size, ucs_memory_type_t mem_type)
    {
        skip_unless_ok(
                alloc(size, 0, CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN, 1,
                      0, true, CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE));
    }
};
#endif
#endif

#if CUDA_VERSION >= 11020
/* Device memory from a stream-ordered pool created by the test */
class cuda_mem_pool_buffer {
public:
    ~cuda_mem_pool_buffer()
    {
        if (m_ptr != 0) {
            cuMemFreeAsync(m_ptr, 0);
            cuStreamSynchronize(0);
        }

        if (m_pool != 0) {
            cuMemPoolDestroy(m_pool);
        }
    }

    void *ptr() const
    {
        return (void*)m_ptr;
    }

protected:
    void alloc(size_t size, CUmemAllocationHandleType handle_types,
               CUmemLocationType location_type)
    {
        CUmemPoolProps props = {};
        CUdevice device;

        if (cuCtxGetDevice(&device) != CUDA_SUCCESS) {
            UCS_TEST_SKIP_R("no CUDA device in the current context");
        }

        props.allocType     = CU_MEM_ALLOCATION_TYPE_PINNED;
        props.handleTypes   = handle_types;
        props.location.type = location_type;
        props.location.id   = device;
#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
        if (location_type == CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) {
            props.location.localized.deviceId         = device;
            props.location.localized.localityDomainId = 0;
        }
#endif

        if (cuMemPoolCreate(&m_pool, &props) != CUDA_SUCCESS) {
            m_pool = 0;
            UCS_TEST_SKIP_R("failed to create a CUDA memory pool");
        }

        if ((cuMemAllocFromPoolAsync(&m_ptr, size, m_pool, 0) !=
             CUDA_SUCCESS) ||
            (cuStreamSynchronize(0) != CUDA_SUCCESS)) {
            UCS_TEST_SKIP_R("failed to allocate from a CUDA memory pool");
        }
    }

private:
    CUmemoryPool m_pool = 0;
    CUdeviceptr m_ptr   = 0;
};

/* Device memory from a stream-ordered pool exportable to other processes,
 * unlike the default pool used by 'mem_buffer'. Memory from either pool is
 * dmabuf-exportable, and therefore registrable. */
class cuda_exportable_mem_pool_buffer : public cuda_mem_pool_buffer {
public:
    cuda_exportable_mem_pool_buffer(size_t size)
    {
        alloc(size, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
              CU_MEM_LOCATION_TYPE_DEVICE);
    }
};

#if HAVE_CUDA_FABRIC
/* Device memory from a stream-ordered pool exportable by fabric handle */
class cuda_fabric_mem_pool_buffer : public cuda_mem_pool_buffer {
public:
    cuda_fabric_mem_pool_buffer(size_t size)
    {
        alloc(size, CU_MEM_HANDLE_TYPE_FABRIC, CU_MEM_LOCATION_TYPE_DEVICE);
    }
};
#endif

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
/* Device memory from a pool localized to a GPU locality domain */
class cuda_localized_mem_pool_buffer : public cuda_mem_pool_buffer {
public:
    cuda_localized_mem_pool_buffer(size_t size)
    {
        alloc(size, CU_MEM_HANDLE_TYPE_NONE,
              CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN);
    }
};
#endif
#endif

#endif
