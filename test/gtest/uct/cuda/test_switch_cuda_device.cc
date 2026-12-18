/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include "cuda_vmm_mem_buffer.h"

#include <uct/test_md.h>
#include <uct/test_p2p_rma.h>

extern "C" {
#include <ucs/memory/memtype_cache.h>
#include <ucs/sys/ptr_arith.h>
#include <uct/base/uct_md.h>
}

#include <cuda_runtime.h>
#include <memory>
#include <thread>


class test_switch_cuda_device : public test_md {
protected:
    template<class T> void detect_mem_type(ucs_memory_type_t mem_type) const;

    void init() override {
        test_md::init();
        ASSERT_EQ(cudaGetDeviceCount(&m_num_devices), cudaSuccess);
    }

    int m_num_devices;
};

template<class T>
void test_switch_cuda_device::detect_mem_type(ucs_memory_type_t mem_type) const
{
    if (m_num_devices < 2) {
        UCS_TEST_SKIP_R("less than two cuda devices available");
    }

    const size_t size = 16;
    std::unique_ptr<T> buffer;
    {
        /* Allocate on another device, and switch back before detection */
        scoped_cuda_device device_guard((mem_buffer::get_device() + 1) %
                                        m_num_devices);
        buffer.reset(new T(size, mem_type));
    }

    ucs_memory_type_t detected_mem_type;
    ASSERT_EQ(uct_md_detect_memory_type(m_md, buffer->ptr(), size,
                                        &detected_mem_type),
              UCS_OK);
    EXPECT_EQ(detected_mem_type, mem_type);
}

UCS_TEST_P(test_switch_cuda_device, detect_mem_type_cuda)
{
    detect_mem_type<mem_buffer>(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_switch_cuda_device, detect_mem_type_cuda_managed)
{
    detect_mem_type<mem_buffer>(UCS_MEMORY_TYPE_CUDA_MANAGED);
}

UCS_TEST_P(test_switch_cuda_device, detect_mem_type_cuda_vmm)
{
    detect_mem_type<cuda_vmm_mem_buffer>(UCS_MEMORY_TYPE_CUDA);
}

#if HAVE_CUDA_FABRIC
UCS_TEST_P(test_switch_cuda_device, detect_mem_type_cuda_fabric)
{
    detect_mem_type<cuda_fabric_mem_buffer>(UCS_MEMORY_TYPE_CUDA);
}
#endif

_UCT_MD_INSTANTIATE_TEST_CASE(test_switch_cuda_device, cuda_cpy);

class test_p2p_create_destroy_ctx : public uct_p2p_rma_test {
public:
    void cleanup() override;
    void test_xfer(send_func_t send, size_t length, unsigned flags,
                   ucs_memory_type_t mem_type) override;

private:
    CUcontext m_cuda_context = nullptr;
};

void test_p2p_create_destroy_ctx::cleanup()
{
    uct_p2p_rma_test::cleanup();
    if (m_cuda_context != nullptr) {
        EXPECT_EQ(cuCtxDestroy(m_cuda_context), CUDA_SUCCESS);
    }
}

void test_p2p_create_destroy_ctx::test_xfer(send_func_t send, size_t length,
                                            unsigned flags,
                                            ucs_memory_type_t mem_type)
{
    int num_devices;
    ASSERT_EQ(cuDeviceGetCount(&num_devices), CUDA_SUCCESS);

    if (num_devices < 1) {
        UCS_TEST_SKIP_R("no cuda devices available");
    }

    CUdevice device;
    ASSERT_EQ(cuDeviceGet(&device, 0), CUDA_SUCCESS);

    auto clear_ctx = getenv("GTEST_CLEAR_CUDA_CTX_");
    if ((clear_ctx != nullptr) && (strcmp(clear_ctx, "y") == 0)) {
        ASSERT_EQ(cuDevicePrimaryCtxReset(device), CUDA_SUCCESS);

        for (;;) {
            CUcontext cuda_context;
            ASSERT_EQ(cuCtxGetCurrent(&cuda_context), CUDA_SUCCESS);
            if (cuda_context == nullptr) {
                break;
            }

            ASSERT_EQ(cuCtxPopCurrent(nullptr), CUDA_SUCCESS);
        }
    }

    ASSERT_EQ(uct_test_cuda_ctx_create_compat(&m_cuda_context, 0, device),
              CUDA_SUCCESS);
    uct_p2p_rma_test::test_xfer(send, length, flags, mem_type);
}

UCS_TEST_P(test_p2p_create_destroy_ctx, put_short)
{
    test_xfer(static_cast<send_func_t>(&uct_p2p_rma_test::put_short), 1,
              TEST_UCT_FLAG_SEND_ZCOPY, UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_p2p_create_destroy_ctx, get_short)
{
    test_xfer(static_cast<send_func_t>(&uct_p2p_rma_test::get_short), 1,
              TEST_UCT_FLAG_RECV_ZCOPY, UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_p2p_create_destroy_ctx, put_zcopy)
{
    test_xfer(static_cast<send_func_t>(&uct_p2p_rma_test::put_zcopy),
              sender().iface_attr().cap.put.min_zcopy + 1,
              TEST_UCT_FLAG_SEND_ZCOPY, UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_p2p_create_destroy_ctx, get_zcopy)
{
    test_xfer(static_cast<send_func_t>(&uct_p2p_rma_test::get_zcopy),
              sender().iface_attr().cap.get.min_zcopy + 1,
              TEST_UCT_FLAG_RECV_ZCOPY, UCS_MEMORY_TYPE_CUDA);
}

_UCT_INSTANTIATE_TEST_CASE(test_p2p_create_destroy_ctx, cuda_copy)

class test_another_thread : public test_md {
public:
    template<class T> void detect_mem_type(ucs_memory_type_t mem_type) const;
};

template<class T>
void test_another_thread::detect_mem_type(ucs_memory_type_t mem_type) const
{
    const size_t size = 16;
    T buffer(size, mem_type);

    ucs_memory_type_t detected_mem_type = UCS_MEMORY_TYPE_UNKNOWN;
    ucs_status_t status                 = UCS_ERR_LAST;
    std::thread([&]() {
        status = uct_md_detect_memory_type(this->m_md, buffer.ptr(), size,
                                           &detected_mem_type);
    }).join();

    ASSERT_EQ(status, UCS_OK);
    EXPECT_EQ(detected_mem_type, mem_type);
}

UCS_TEST_P(test_another_thread, detect_mem_type_cuda)
{
    detect_mem_type<mem_buffer>(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_another_thread, detect_mem_type_cuda_managed)
{
    detect_mem_type<mem_buffer>(UCS_MEMORY_TYPE_CUDA_MANAGED);
}

UCS_TEST_P(test_another_thread, detect_mem_type_cuda_vmm)
{
    detect_mem_type<cuda_vmm_mem_buffer>(UCS_MEMORY_TYPE_CUDA);
}

#if HAVE_CUDA_FABRIC
UCS_TEST_P(test_another_thread, detect_mem_type_cuda_fabric)
{
    detect_mem_type<cuda_fabric_mem_buffer>(UCS_MEMORY_TYPE_CUDA);
}
#endif

_UCT_MD_INSTANTIATE_TEST_CASE(test_another_thread, cuda_cpy);

class test_mem_alloc_device : public test_switch_cuda_device {
protected:
    void init() override {
        test_switch_cuda_device::init();

        {
            scoped_cuda_device device_guard;

            for (auto device = 0; device < m_num_devices; ++device) {
                uct_md_mem_attr_t attr       = {
                    .field_mask = UCT_MD_MEM_ATTR_FIELD_SYS_DEV
                };
                static constexpr size_t size = 4096;
                void *ptr;

                ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
                ASSERT_EQ(cudaSuccess, cudaMalloc(&ptr, size));
                EXPECT_UCS_OK(uct_md_mem_query(md(), ptr, size, &attr));
                ASSERT_EQ(cudaSuccess, cudaFree(ptr));

                UCS_TEST_MESSAGE << "CUDA device " << device << " sys_dev "
                                 << static_cast<int>(attr.sys_dev);
                m_sys_dev.push_back(attr.sys_dev);
            }
        }

        ASSERT_EQ(m_num_devices, m_sys_dev.size());
    }

    ucs_status_t
    allocate(ucs_memory_type_t mem_type,
             ucs_sys_device_t sys_device = UCS_SYS_DEVICE_ID_UNKNOWN,
             size_t size = 1024)
    {
        uct_alloc_method_t method = UCT_ALLOC_METHOD_MD;
        uct_md_h md_p             = md();
        uct_mem_alloc_params_t params;

        params.field_mask = UCT_MEM_ALLOC_PARAM_FIELD_FLAGS |
                            UCT_MEM_ALLOC_PARAM_FIELD_MEM_TYPE |
                            UCT_MEM_ALLOC_PARAM_FIELD_MDS;
        params.flags      = UCT_MD_MEM_ACCESS_ALL;
        params.mem_type   = mem_type;
        params.mds.mds    = &md_p;
        params.mds.count  = 1;
        if (sys_device != UCS_SYS_DEVICE_ID_UNKNOWN) {
            params.field_mask |= UCT_MEM_ALLOC_PARAM_FIELD_SYS_DEVICE;
            params.sys_device  = sys_device;
        }

        return uct_mem_alloc(size, &method, 1, &params, &mem);
    }

    ucs_status_t query_sys_dev(uct_allocated_memory_t &mem,
                               ucs_sys_device_t &sys_dev)
    {
        uct_md_mem_attr_t attr = {
            .field_mask = UCT_MD_MEM_ATTR_FIELD_SYS_DEV
        };

        ucs_status_t status = uct_md_mem_query(md(), mem.address, mem.length,
                                               &attr);
        sys_dev = attr.sys_dev;
        return status;
    }

    void test_per_device_alloc(ucs_memory_type_t mem_type)
    {
        scoped_cuda_device device_guard;
        CUdevice current;

        // Ensure a valid context for each device
        for (auto device = 0; device < m_num_devices; ++device) {
            ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
        }

        for (auto device = 0; device < m_num_devices; ++device) {
            ASSERT_UCS_OK(allocate(mem_type, m_sys_dev[device]));
            EXPECT_NE(CU_DEVICE_INVALID, m_sys_dev[device]);

            ucs_sys_device_t sys_device;
            EXPECT_UCS_OK(query_sys_dev(mem, sys_device));
            EXPECT_EQ(m_sys_dev[device], sys_device);
            EXPECT_EQ(cudaGetDevice(&current), cudaSuccess);
            EXPECT_EQ(m_num_devices - 1, current);
            ASSERT_UCS_OK(uct_mem_free(&mem));
        }
    }

    void test_same_device_alloc(ucs_memory_type_t mem_type,
                                bool set_sys_dev = true)
    {
        scoped_cuda_device device_guard;

        for (auto device = 0; device < m_num_devices; ++device) {
            ASSERT_EQ(cudaSetDevice(device), cudaSuccess);
            ASSERT_UCS_OK(allocate(mem_type,
               set_sys_dev ? m_sys_dev[device] : UCS_SYS_DEVICE_ID_UNKNOWN));
            ucs_sys_device_t sys_device;
            EXPECT_UCS_OK(query_sys_dev(mem, sys_device));
            EXPECT_EQ(m_sys_dev[device], sys_device);
            ASSERT_UCS_OK(uct_mem_free(&mem));
        }
    }

    void skip_if_no_fabric(ucs_memory_type_t mem_type)
    {
#if HAVE_CUDA_FABRIC
        cuda_fabric_mem_buffer test_fabric_support(1024, mem_type);
#else
        UCS_TEST_SKIP_R("build without fabric support");
#endif
    }

    void query_registrable_no_current_context(void *address, size_t size)
    {
        uct_md_mem_attr_v2_t mem_attr = {};
        ucs_status_t query_status     = UCS_ERR_NO_ELEM;

        std::thread([&]() {
            mem_attr.field_mask = UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE |
                                  UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS;
            query_status = uct_md_mem_query_v2(md(), address, size, &mem_attr);
        }).join();

        ASSERT_UCS_OK(query_status);
        EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_attr.mem_type);
        EXPECT_TRUE(mem_attr.mem_flags & UCS_MEM_FLAG_REGISTRABLE);
    }

    void check_managed_memory_context(void *address)
    {
        CUpointer_attribute attr_type = CU_POINTER_ATTRIBUTE_CONTEXT;
        CUcontext cuda_mem_ctx        = nullptr;

        ASSERT_EQ(CUDA_SUCCESS,
                  cuPointerGetAttribute(&cuda_mem_ctx, attr_type,
                                        (CUdeviceptr)address));
        EXPECT_NE(nullptr, cuda_mem_ctx);
    }

    void query_mem_attr(void *address, size_t size,
                        uct_md_mem_attr_v2_t *mem_attr)
    {
        mem_attr->field_mask = UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE |
                               UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS;
        EXPECT_UCS_OK(uct_md_mem_query_v2(md(), address, size, mem_attr));
    }

    void query_managed_registrable(void *address, size_t size)
    {
        uct_md_mem_attr_v2_t mem_attr = {};

        query_mem_attr(address, size, &mem_attr);
        EXPECT_EQ(UCS_MEMORY_TYPE_CUDA_MANAGED, mem_attr.mem_type);
        EXPECT_TRUE(mem_attr.mem_flags & UCS_MEM_FLAG_REGISTRABLE);
    }

    ucs_mem_flags_t query_mem_flags(void *address, size_t size)
    {
        uct_md_mem_attr_v2_t mem_attr = {};

        query_mem_attr(address, size, &mem_attr);
        return static_cast<ucs_mem_flags_t>(mem_attr.mem_flags);
    }

    void query_gdr_capable(void *address, size_t size, int expected)
    {
        ucs_mem_flags_t mem_flags = query_mem_flags(address, size);

        EXPECT_EQ(expected, !!(mem_flags & UCS_MEM_FLAG_GDR_CAPABLE));
    }

    /* GDR capability is orthogonal to registrability, so check both */
    void query_registrable_gdr_capable(void *address, size_t size,
                                       int exp_registrable, int exp_gdr_capable)
    {
        ucs_mem_flags_t mem_flags = query_mem_flags(address, size);

        EXPECT_EQ(exp_registrable, !!(mem_flags & UCS_MEM_FLAG_REGISTRABLE));
        EXPECT_EQ(exp_gdr_capable, !!(mem_flags & UCS_MEM_FLAG_GDR_CAPABLE));
    }

    void check_registrable_iff_exportable(void *address, size_t size)
    {
        uct_md_mem_attr_v2_t attr = {};
        ucs_mem_flags_t mem_flags;

        if (!(md_attr().dmabuf_mem_types & UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
            UCS_TEST_SKIP_R("dmabuf is not supported");
        }

        /* Without a requested fd, registrability is detected on its own */
        mem_flags = query_mem_flags(address, size);

        attr.field_mask = UCT_MD_MEM_ATTR_V2_FIELD_DMABUF_FD;
        ASSERT_UCS_OK(uct_md_mem_query_v2(md(), address, size, &attr));
        EXPECT_EQ(attr.dmabuf_fd != UCT_DMABUF_FD_INVALID,
                  !!(mem_flags & UCS_MEM_FLAG_REGISTRABLE));
        if (attr.dmabuf_fd != UCT_DMABUF_FD_INVALID) {
            close(attr.dmabuf_fd);
        }
    }

    /* Every chunk is GPUDirect RDMA capable, but the driver pins only within a
     * single allocation */
    void test_gdr_vmm_multi_handle_not_gdr_capable()
    {
        cuda_gdr_vmm_mem_buffer buffer(4 * UCS_MBYTE, UCS_MEMORY_TYPE_CUDA, 2);

        query_gdr_capable(buffer.ptr(), buffer.chunk_size(), 1);
        query_gdr_capable(buffer.ptr(), buffer.size(), 0);
    }

    template<class T> void test_registrable_iff_exportable()
    {
        constexpr size_t size = 4 * UCS_MBYTE;
        T buffer(size, UCS_MEMORY_TYPE_CUDA);

        check_registrable_iff_exportable(buffer.ptr(), size);
    }

    /* Stream-ordered memory from the default pool, as allocated by
     * 'cudaMallocAsync' */
    void test_mem_pool_not_gdr_capable()
    {
        constexpr size_t size = 4 * UCS_MBYTE;

        if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("asynchronous CUDA memory is not supported");
        }

        mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA,
                          mem_buffer::alloc_mode::ASYNC);

        query_gdr_capable(buffer.ptr(), size, 0);
    }

    void test_async_managed_mem_pool_registrable()
    {
        constexpr size_t size = 192;

        if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA_MANAGED)) {
            UCS_TEST_SKIP_R("asynchronous CUDA managed memory is not "
                            "supported");
        }

        mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA_MANAGED,
                          mem_buffer::alloc_mode::ASYNC);
        buffer.memset(0);

        query_managed_registrable(buffer.ptr(), size);
    }

private:
    std::vector<ucs_sys_device_t> m_sys_dev;

public:
    uct_allocated_memory_t mem;
};

UCS_TEST_P(test_mem_alloc_device, different_device_cuda)
{
    test_per_device_alloc(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_mem_alloc_device, different_device_cuda_fabric,
           "CUDA_COPY_ENABLE_FABRIC=y")
{
    skip_if_no_fabric(UCS_MEMORY_TYPE_CUDA);
    test_per_device_alloc(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_mem_alloc_device, same_device_cuda)
{
    test_same_device_alloc(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_mem_alloc_device, same_device_cuda_fabric,
           "CUDA_COPY_ENABLE_FABRIC=y")
{
    skip_if_no_fabric(UCS_MEMORY_TYPE_CUDA);
    test_same_device_alloc(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_P(test_mem_alloc_device, same_device_cuda_implicit)
{
    test_same_device_alloc(UCS_MEMORY_TYPE_CUDA, false);
}

UCS_TEST_P(test_mem_alloc_device, same_device_cuda_fabric_implicit,
           "CUDA_COPY_ENABLE_FABRIC=y")
{
    skip_if_no_fabric(UCS_MEMORY_TYPE_CUDA);
    test_same_device_alloc(UCS_MEMORY_TYPE_CUDA, false);
}

UCS_TEST_P(test_mem_alloc_device, no_current_context_cuda_registrable,
           "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    ucs_memory_info_t mem_info = {};
    ucs_status_t lookup_status = UCS_ERR_NO_ELEM;
    ucs_status_t alloc_status  = UCS_ERR_NO_MEMORY;
    CUresult ctx_status        = CUDA_ERROR_UNKNOWN;
    CUcontext cuda_ctx         = nullptr;

    /* UCP initializes the cache before allocating rendezvous fragments. */
    ucs_memory_info_t init_mem_info = {};
    (void)ucs_memtype_cache_lookup(&init_mem_info, sizeof(init_mem_info),
                                   &init_mem_info);

    std::thread([&]() {
        ctx_status = cuCtxGetCurrent(&cuda_ctx);
        if ((ctx_status != CUDA_SUCCESS) || (cuda_ctx != nullptr)) {
            return;
        }

        alloc_status = allocate(UCS_MEMORY_TYPE_CUDA);
        if (alloc_status != UCS_OK) {
            return;
        }

        lookup_status = ucs_memtype_cache_lookup(mem.address, mem.length,
                                                 &mem_info);
    }).join();

    EXPECT_EQ(CUDA_SUCCESS, ctx_status);
    EXPECT_EQ(nullptr, cuda_ctx);
    ASSERT_UCS_OK(alloc_status);

    ucs_status_t free_status = uct_mem_free(&mem);

    EXPECT_UCS_OK(lookup_status);
    if (lookup_status == UCS_OK) {
        EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_info.type);
        EXPECT_TRUE(mem_info.mem_flags & UCS_MEM_FLAG_REGISTRABLE);
    }
    EXPECT_UCS_OK(free_status);
}

UCS_TEST_SKIP_COND_P(test_mem_alloc_device,
                     no_current_context_user_mem_registrable,
                     !check_registrable(UCS_MEMORY_TYPE_CUDA),
                     "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    CUdeviceptr dptr      = 0;

    ASSERT_EQ(CUDA_SUCCESS, cuMemAlloc(&dptr, size));

    query_registrable_no_current_context(reinterpret_cast<void*>(dptr), size);

    EXPECT_EQ(CUDA_SUCCESS, cuMemFree(dptr));
}

UCS_TEST_P(test_mem_alloc_device, user_managed_mem_registrable,
           "CUDA_COPY_PREF_LOC=gpu")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA_MANAGED);

    check_managed_memory_context(buffer.ptr());
    query_managed_registrable(buffer.ptr(), size);
}

UCS_TEST_P(test_mem_alloc_device, uct_alloc_managed_mem_registrable,
           "CUDA_COPY_PREF_LOC=gpu")
{
    ASSERT_UCS_OK(allocate(UCS_MEMORY_TYPE_CUDA_MANAGED));

    check_managed_memory_context(mem.address);
    query_managed_registrable(mem.address, mem.length);

    EXPECT_UCS_OK(uct_mem_free(&mem));
}

UCS_TEST_P(test_mem_alloc_device, async_managed_mem_pool_registrable,
           "CUDA_COPY_DMABUF=try")
{
    test_async_managed_mem_pool_registrable();
}

UCS_TEST_P(test_mem_alloc_device, async_managed_mem_pool_gpu_pref_loc,
           "CUDA_COPY_DMABUF=try", "CUDA_COPY_PREF_LOC=gpu")
{
    test_async_managed_mem_pool_registrable();
}

/* Plain device memory is allocated as GPUDirect RDMA capable, except under an
 * MPS MLOPart device, where the driver allocates none. Assert what the driver
 * itself reports, so that both cases are covered. */
UCS_TEST_P(test_mem_alloc_device, legacy_mem_gdr_capable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    if (mem_buffer::cuda_mem_is_gdr_capable()) {
        query_registrable_gdr_capable(buffer.ptr(), size, 1, 1);
    } else {
        /* Registrability is not asserted under MLOPart, as it dependson
         * whether the platform can export a dma_buf fd for such memory */
        query_gdr_capable(buffer.ptr(), size, 0);
    }
}

/* Registrability, which is detected without exporting when its outcome is
 * known, must match the dmabuf export it stands for, on a plain device as well
 * as under an MPS MLOPart device */
UCS_TEST_P(test_mem_alloc_device, legacy_mem_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    test_registrable_iff_exportable<mem_buffer>();
}

UCS_TEST_P(test_mem_alloc_device, mem_pool_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try", "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    constexpr size_t size = 4 * UCS_MBYTE;

    if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("asynchronous CUDA memory is not supported");
    }

    mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA,
                      mem_buffer::alloc_mode::ASYNC);

    check_registrable_iff_exportable(buffer.ptr(), size);
}

#if CUDA_VERSION >= 11020
UCS_TEST_P(test_mem_alloc_device,
           exportable_mem_pool_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try", "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_exportable_mem_pool_buffer buffer(size);

    check_registrable_iff_exportable(buffer.ptr(), size);
}

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN && \
    HAVE_DECL_CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL
UCS_TEST_P(test_mem_alloc_device,
           localized_mem_pool_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try", "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_localized_mem_pool_buffer buffer(size);

    check_registrable_iff_exportable(buffer.ptr(), size);
}
#endif
#endif

UCS_TEST_P(test_mem_alloc_device, vmm_mem_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    test_registrable_iff_exportable<cuda_vmm_mem_buffer>();
}

UCS_TEST_P(test_mem_alloc_device, gdr_vmm_mem_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    test_registrable_iff_exportable<cuda_gdr_vmm_mem_buffer>();
}

UCS_TEST_P(test_mem_alloc_device, vmm_multi_handle_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    cuda_vmm_mem_buffer buffer(4 * UCS_MBYTE, UCS_MEMORY_TYPE_CUDA, 2);

    check_registrable_iff_exportable(buffer.ptr(), buffer.size());
}

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
UCS_TEST_P(test_mem_alloc_device, localized_mem_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    test_registrable_iff_exportable<cuda_localized_mem_buffer>();
}

#ifdef CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE
UCS_TEST_P(test_mem_alloc_device,
           localized_pcie_mem_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    test_registrable_iff_exportable<cuda_localized_pcie_mem_buffer>();
}
#endif
#endif

/* VMM device memory is GDR capable only when requested at allocation */
UCS_TEST_P(test_mem_alloc_device, vmm_mem_not_gdr_capable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_gdr_capable(buffer.ptr(), size, 0);
}

UCS_TEST_P(test_mem_alloc_device, gdr_vmm_mem_gdr_capable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_gdr_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_gdr_capable(buffer.ptr(), size, 1);
}

UCS_TEST_P(test_mem_alloc_device, gdr_vmm_multi_handle_not_gdr_capable)
{
    test_gdr_vmm_multi_handle_not_gdr_capable();
}

/* Unlike pinning, a dmabuf can span several allocations, so the NIC can still
 * register such a range */
UCS_TEST_P(test_mem_alloc_device,
           gdr_vmm_multi_handle_registrable_iff_exportable,
           "CUDA_COPY_DMABUF=try")
{
    cuda_gdr_vmm_mem_buffer buffer(4 * UCS_MBYTE, UCS_MEMORY_TYPE_CUDA, 2);

    check_registrable_iff_exportable(buffer.ptr(), buffer.size());
}

/* Spanning several allocations is detected even when the registration is not
 * extended to the whole allocation */
UCS_TEST_P(test_mem_alloc_device,
           gdr_vmm_multi_handle_not_gdr_capable_no_whole_alloc,
           "CUDA_COPY_REG_WHOLE_ALLOC=off")
{
    test_gdr_vmm_multi_handle_not_gdr_capable();
}

/* Without dmabuf the NIC pins the range, which fails across allocations */
UCS_TEST_P(test_mem_alloc_device,
           gdr_vmm_multi_handle_not_registrable_without_dmabuf,
           "CUDA_COPY_DMABUF=no")
{
    cuda_gdr_vmm_mem_buffer buffer(4 * UCS_MBYTE, UCS_MEMORY_TYPE_CUDA, 2);

    query_registrable_gdr_capable(buffer.ptr(), buffer.chunk_size(), 1, 1);
    query_registrable_gdr_capable(buffer.ptr(), buffer.size(), 0, 0);
}

/* gdr_copy only registers CUDA device memory, so managed memory is never
 * reported as GDR capable */
UCS_TEST_P(test_mem_alloc_device, managed_mem_not_gdr_capable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA_MANAGED);

    query_registrable_gdr_capable(buffer.ptr(), size, 1, 0);
}

#if CUDA_VERSION >= 11020
/* Stream-ordered memory is not GDR capable, even though it is registrable. This
 * is the combination gdr_copy has to reject. */
UCS_TEST_SKIP_COND_P(test_mem_alloc_device,
                     exportable_mem_pool_not_gdr_capable,
                     !check_registrable(UCS_MEMORY_TYPE_CUDA),
                     "CUDA_COPY_ASYNC_MEM_TYPE=cuda", "CUDA_COPY_DMABUF=try")
{
    constexpr size_t size = 4 * UCS_MBYTE;

    if (!check_dmabuf_export(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("dmabuf export is not supported");
    }

    cuda_exportable_mem_pool_buffer buffer(size);

    query_registrable_gdr_capable(buffer.ptr(), size, 1, 0);
}
#endif

/* The default, non-exportable pool is not GDR capable either */
UCS_TEST_P(test_mem_alloc_device, mem_pool_not_gdr_capable,
           "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    test_mem_pool_not_gdr_capable();
}

/* The default typing of stream-ordered memory as managed must not report it as
 * GDR capable either */
UCS_TEST_P(test_mem_alloc_device, async_managed_mem_pool_not_gdr_capable,
           "CUDA_COPY_ASYNC_MEM_TYPE=cuda-managed")
{
    test_mem_pool_not_gdr_capable();
}

/* Without dmabuf the NIC pins the pages behind the virtual address, which the
 * driver only allows for GPUDirect RDMA capable memory. Stream-ordered memory
 * is typed as cuda to keep it out of the managed flow, which is
 * non-registrable on its own. */
UCS_TEST_P(test_mem_alloc_device, mem_pool_not_registrable_without_dmabuf,
           "CUDA_COPY_ASYNC_MEM_TYPE=cuda", "CUDA_COPY_DMABUF=no")
{
    constexpr size_t size         = 4 * UCS_MBYTE;
    uct_md_mem_attr_v2_t mem_attr = {};

    if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("asynchronous CUDA memory is not supported");
    }

    mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA,
                      mem_buffer::alloc_mode::ASYNC);

    query_mem_attr(buffer.ptr(), size, &mem_attr);
    EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_attr.mem_type);
    EXPECT_FALSE(mem_attr.mem_flags & UCS_MEM_FLAG_REGISTRABLE);
}

/* Plain device memory remains registrable, unless allocated under an MPS
 * MLOPart device, where the driver allocates none as GDR capable */
UCS_TEST_P(test_mem_alloc_device, legacy_mem_registrable_without_dmabuf,
           "CUDA_COPY_DMABUF=no")
{
    constexpr size_t size    = 4 * UCS_MBYTE;
    const int is_gdr_capable = mem_buffer::cuda_mem_is_gdr_capable();
    mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_registrable_gdr_capable(buffer.ptr(), size, is_gdr_capable,
                                  is_gdr_capable);
}

UCS_TEST_P(test_mem_alloc_device, vmm_mem_not_registrable_without_dmabuf,
           "CUDA_COPY_DMABUF=no")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_registrable_gdr_capable(buffer.ptr(), size, 0, 0);
}

UCS_TEST_P(test_mem_alloc_device, gdr_vmm_mem_registrable_without_dmabuf,
           "CUDA_COPY_DMABUF=no")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_gdr_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_registrable_gdr_capable(buffer.ptr(), size, 1, 1);
}

#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
/* Localized memory cannot be allocated as GPUDirect RDMA capable.
 * Registrability is not asserted, as it depends on whether the platform can
 * export a dma_buf fd for such memory. */
UCS_TEST_P(test_mem_alloc_device, localized_mem_not_gdr_capable,
           "CUDA_COPY_REG_WHOLE_ALLOC=off")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_localized_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_gdr_capable(buffer.ptr(), size, 0);
}

#ifdef CU_MEM_CREATE_USAGE_GPU_DIRECT_RDMA_OVER_PCIE
/* Localized memory allocated for GPUDirect RDMA over PCIe is GDR capable */
UCS_TEST_P(test_mem_alloc_device, localized_pcie_mem_gdr_capable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_localized_pcie_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_gdr_capable(buffer.ptr(), size, 1);
}
#endif
#endif

UCS_TEST_P(test_mem_alloc_device,
           async_managed_mem_pool_registrable_cuda_type,
           "CUDA_COPY_DMABUF=try", "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    test_async_managed_mem_pool_registrable();
}

UCS_TEST_SKIP_COND_P(test_mem_alloc_device,
                     no_current_context_vmm_mem_registrable,
                     !check_registrable(UCS_MEMORY_TYPE_CUDA),
                     "CUDA_COPY_ASYNC_MEM_TYPE=cuda")
{
    constexpr size_t size = 4 * UCS_MBYTE;

    /* VMM memory is not GDR capable, so only dmabuf makes it registrable */
    if (!check_dmabuf_export(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("dmabuf export is not supported");
    }

    cuda_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_registrable_no_current_context(buffer.ptr(), size);
}

UCS_TEST_P(test_mem_alloc_device, vmm_multi_handle_range,
           "CUDA_COPY_REG_WHOLE_ALLOC=on")
{
    cuda_vmm_mem_buffer buffer(4 * UCS_MBYTE, UCS_MEMORY_TYPE_CUDA, 3);

    /* The handle containing the address covers only the first chunk, so the
     * requested extent must be kept */
    check_mem_query_exact_range(buffer.ptr(), buffer.size());
}

UCS_TEST_P(test_mem_alloc_device, vmm_locality_domain_mem_type)
{
#if HAVE_DECL_CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    ASSERT_EQ(cudaSuccess, cudaSetDevice(0));

    auto check_domain = [this](unsigned char domain_id,
                               ucs_sys_device_t &sys_dev) {
        cuda_vmm_mem_buffer buffer;
        CUresult ret = buffer.alloc(64, 0,
                                    CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN,
                                    1, domain_id);
        if (ret != CUDA_SUCCESS) {
            return false;
        }

        uct_md_mem_attr_t mem_attr;
        mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE |
                              UCT_MD_MEM_ATTR_FIELD_SYS_DEV;

        ASSERT_UCS_OK(uct_md_mem_query(md(), buffer.ptr(), buffer.size(),
                                       &mem_attr));
        EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_attr.mem_type);
        EXPECT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, mem_attr.sys_dev);
        sys_dev = mem_attr.sys_dev;
        return true;
    };

    ucs_sys_device_t sys_dev0, sys_dev1;

    /* Domain 1 is present only on a device with several locality domains, so
     * its absence is what tells a single-domain device apart */
    if (!check_domain(1, sys_dev1)) {
        UCS_TEST_SKIP_R("single locality-domain device");
    }

    if (!check_domain(0, sys_dev0)) {
        ADD_FAILURE() << "locality domain 0 allocation failed even though "
                         "domain 1 succeeded";
        return;
    }

    EXPECT_EQ(sys_dev0, sys_dev1);
#else
    UCS_TEST_SKIP_R("built without locality-domain support");
#endif
}

UCS_TEST_P(test_mem_alloc_device, vmm_multi_handle_unaligned_range,
           "CUDA_COPY_REG_WHOLE_ALLOC=on")
{
    cuda_vmm_mem_buffer buffer(4 * UCS_MBYTE, UCS_MEMORY_TYPE_CUDA, 2);
    size_t chunk_size = buffer.size() / 2;
    void *address     = UCS_PTR_BYTE_OFFSET(buffer.ptr(), chunk_size / 2);
    uct_md_mem_attr_t mem_attr;

    /* Contained in the first handle: extended to the whole handle */
    mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_BASE_ADDRESS |
                          UCT_MD_MEM_ATTR_FIELD_ALLOC_LENGTH;
    ASSERT_UCS_OK(uct_md_mem_query(md(), address, chunk_size / 2, &mem_attr));
    EXPECT_EQ(buffer.ptr(), mem_attr.base_address);
    EXPECT_EQ(chunk_size, mem_attr.alloc_length);

    /* Ends in the second handle, while being shorter than a single handle:
     * the requested extent must be kept */
    check_mem_query_exact_range(address, (chunk_size / 2) + 1);
}

#if CUDA_VERSION >= 12020
/* Host-located VMM is not dmabuf-exportable but is registrable by IB */
UCS_TEST_P(test_mem_alloc_device, host_vmm_mem_registrable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_host_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_registrable_no_current_context(buffer.ptr(), size);
}

/* Host-located VMM is typed as CUDA memory, but cannot be allocated as
 * GPUDirect RDMA capable */
UCS_TEST_P(test_mem_alloc_device, host_vmm_mem_not_gdr_capable)
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_host_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    query_registrable_gdr_capable(buffer.ptr(), size, 1, 0);
}

/* cuMemGetAddressRange() reports a zero base address for host-located VMM, so
 * the registration range must not be extended to it */
UCS_TEST_P(test_mem_alloc_device, host_vmm_mem_range,
           "CUDA_COPY_REG_WHOLE_ALLOC=on")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    cuda_host_vmm_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    check_mem_query_exact_range(buffer.ptr(), buffer.size());
}
#endif

UCS_TEST_P(test_mem_alloc_device, legacy_cuda_no_memtype_copy_inter_node)
{
    constexpr size_t size = 4096;
    uct_md_mem_attr_v2_t mem_attr;
    CUdeviceptr dptr;

    ASSERT_EQ(CUDA_SUCCESS, cuMemAlloc(&dptr, size));

    mem_attr.field_mask = UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE |
                          UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS;
    ASSERT_UCS_OK(uct_md_mem_query_v2(md(), reinterpret_cast<void*>(dptr), size,
                                      &mem_attr));
    EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_attr.mem_type);
    EXPECT_EQ(0, mem_attr.mem_flags &
                 UCS_MEM_FLAG_MEMTYPE_COPY_INTER_NODE);

    EXPECT_EQ(CUDA_SUCCESS, cuMemFree(dptr));
}

#if HAVE_CUDA_FABRIC
UCS_TEST_P(test_mem_alloc_device, fabric_cuda_memtype_copy_inter_node,
           "CUDA_COPY_ENABLE_FABRIC=y")
{
    constexpr size_t size = 4 * UCS_MBYTE;
    uct_md_mem_attr_v2_t mem_attr;
    cuda_fabric_mem_buffer buffer(size, UCS_MEMORY_TYPE_CUDA);

    mem_attr.field_mask = UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE |
                          UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS;
    ASSERT_UCS_OK(uct_md_mem_query_v2(md(), buffer.ptr(), size, &mem_attr));
    EXPECT_EQ(UCS_MEMORY_TYPE_CUDA, mem_attr.mem_type);
    EXPECT_TRUE(mem_attr.mem_flags & UCS_MEM_FLAG_MEMTYPE_COPY_INTER_NODE);
}
#endif

_UCT_MD_INSTANTIATE_TEST_CASE(test_mem_alloc_device, cuda_cpy);

class test_p2p_no_current_cuda_ctx : public uct_p2p_rma_test {
public:
    void test_xfer_on_thread(send_func_t send, size_t length, unsigned flags);
};

void test_p2p_no_current_cuda_ctx::test_xfer_on_thread(send_func_t send,
                                                       size_t length,
                                                       unsigned flags)
{
    mapped_buffer sendbuf(length, SEED1, sender());
    mapped_buffer recvbuf(length, SEED2, receiver(), 0, UCS_MEMORY_TYPE_CUDA);

    std::exception_ptr thread_exception;
    std::thread([&]() {
        try {
            blocking_send(send, sender_ep(), sendbuf, recvbuf, true);
        } catch (...) {
            thread_exception = std::current_exception();
        }
    }).join();

    if (thread_exception) {
        std::rethrow_exception(thread_exception);
    }

    check_buf(sendbuf, recvbuf, flags);
}

UCS_TEST_P(test_p2p_no_current_cuda_ctx, put_short)
{
    test_xfer_on_thread(static_cast<send_func_t>(&uct_p2p_rma_test::put_short),
                        1, TEST_UCT_FLAG_SEND_ZCOPY);
}

UCS_TEST_P(test_p2p_no_current_cuda_ctx, get_short)
{
    test_xfer_on_thread(static_cast<send_func_t>(&uct_p2p_rma_test::get_short),
                        1, TEST_UCT_FLAG_RECV_ZCOPY);
}

UCS_TEST_P(test_p2p_no_current_cuda_ctx, put_zcopy)
{
    test_xfer_on_thread(static_cast<send_func_t>(&uct_p2p_rma_test::put_zcopy),
                        sender().iface_attr().cap.put.min_zcopy + 1,
                        TEST_UCT_FLAG_SEND_ZCOPY);
}

UCS_TEST_P(test_p2p_no_current_cuda_ctx, get_zcopy)
{
    test_xfer_on_thread(static_cast<send_func_t>(&uct_p2p_rma_test::get_zcopy),
                        sender().iface_attr().cap.get.min_zcopy + 1,
                        TEST_UCT_FLAG_RECV_ZCOPY);
}

_UCT_INSTANTIATE_TEST_CASE(test_p2p_no_current_cuda_ctx, cuda_copy)

class test_p2p_send_on_diff_device : public uct_p2p_test {
public:
    typedef ucs_status_t (test_p2p_send_on_diff_device::*rma_send_func_t)(
                          uct_ep_h, const void*, size_t, uint64_t, uct_rkey_t);

    using rkey_mem_pair_t = std::pair<uct_rkey_bundle_t, uct_mem_h>;

    test_p2p_send_on_diff_device() : uct_p2p_test(0), m_num_devices(0) {}

    template<typename mem_src_t, typename mem_dest_t>
    void send_diff_device(const std::vector<rma_send_func_t>& send_funcs,
                          ucs_memory_type_t src_type,
                          ucs_memory_type_t dest_type)
    {
        const size_t size = UCS_MBYTE;
        mem_src_t src_buf(size, src_type);
        mem_dest_t dest_buf(size, dest_type);
        rkey_mem_pair_t rkey_dest = rkey_unpack(sender(), dest_buf.ptr(),
                                                  size, dest_type);

        /* Call the send ops from a different device, and switch back before
         * the buffers are released */
        scoped_cuda_device device_guard((mem_buffer::get_device() + 1) %
                                        m_num_devices);

        for (const auto& send_func : send_funcs) {
            ASSERT_UCS_OK_OR_INPROGRESS(
              (this->*send_func)(sender_ep(), src_buf.ptr(), size,
                                (uint64_t)dest_buf.ptr(), rkey_dest.first.rkey));
            sender().flush();
        }

        rkey_release(sender(), rkey_dest);
    }

    template<typename mem_alloc_t1, typename mem_alloc_t2>
    void test_diff_device(const std::vector<rma_send_func_t>& send_funcs,
                          ucs_memory_type_t mem_type1,
                          ucs_memory_type_t mem_type2)
    {
        send_diff_device<mem_alloc_t1, mem_alloc_t2> (send_funcs, mem_type1,
                                                      mem_type2);
        send_diff_device<mem_alloc_t2, mem_alloc_t1> (send_funcs, mem_type2,
                                                      mem_type1);
    }

    ucs_status_t uct_put_short(uct_ep_h ep, const void *send_buf, size_t size,
                               uint64_t recv_buf, uct_rkey_t rkey)
    {
        return uct_ep_put_short(ep, send_buf, size, recv_buf, rkey);
    }

    ucs_status_t uct_put_zcopy(uct_ep_h ep, const void *send_buf, size_t size,
                               uint64_t recv_buf, uct_rkey_t rkey)
    {
        UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, send_buf, size, NULL, 1);
        return uct_ep_put_zcopy(ep, iov, iovcnt, recv_buf, rkey, NULL);
    }

    ucs_status_t uct_get_short(uct_ep_h ep, const void *send_buf, size_t size,
                               uint64_t recv_buf, uct_rkey_t rkey)
    {
        return uct_ep_get_short(ep, (void*)send_buf, size, recv_buf, rkey);
    }

    ucs_status_t uct_get_zcopy(uct_ep_h ep, const void *send_buf, size_t size,
                               uint64_t recv_buf, uct_rkey_t rkey)
    {
        UCS_TEST_GET_BUFFER_IOV(iov, iovcnt, send_buf, size, NULL, 1);
        return uct_ep_get_zcopy(ep, iov, iovcnt, recv_buf, rkey, NULL);
    }

    const std::vector<rma_send_func_t> short_funcs() const
    {
        return {&test_p2p_send_on_diff_device::uct_put_short,
                &test_p2p_send_on_diff_device::uct_get_short};
    }

    const std::vector<rma_send_func_t> zcopy_funcs() const
    {
        return {&test_p2p_send_on_diff_device::uct_put_zcopy,
                &test_p2p_send_on_diff_device::uct_get_zcopy};
    }

protected:
    void init() override
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA is not supported");
        }

        ASSERT_EQ(cudaGetDeviceCount(&m_num_devices), cudaSuccess);
        if (m_num_devices < 2) {
            UCS_TEST_SKIP_R("less than two cuda devices available");
        }
        uct_p2p_test::init();
    }

private:
    rkey_mem_pair_t rkey_unpack(entity &e, void *buf, size_t size,
                                  ucs_memory_type_t mem_type)
    {
        uct_md_mem_reg_params_t reg_params = {};
        uct_rkey_bundle_t rkey             = {};
        uct_mem_h memh                     = NULL;

        reg_params.field_mask = UCT_MD_MEM_REG_FIELD_MEM_TYPE;
        reg_params.mem_type   = mem_type;
        ASSERT_UCS_OK(uct_md_mem_reg_v2(e.md(), buf, size, &reg_params, &memh));

        if (e.md_attr().rkey_packed_size == 0) {
            return {rkey, memh};
        }

        std::vector<uint8_t> packed_rkey(e.md_attr().rkey_packed_size);
        uct_md_mkey_pack_params_t pack_params = {};
        ASSERT_UCS_OK(uct_md_mkey_pack_v2(e.md(), memh, buf, size, &pack_params,
                      packed_rkey.data()));

        uct_rkey_unpack_params_t unpack_params = {};
        ASSERT_UCS_OK(uct_rkey_unpack_v2(e.md()->component, packed_rkey.data(),
                      &unpack_params, &rkey));

        return {rkey, memh};
    }

    void rkey_release(entity &e, rkey_mem_pair_t &rkey)
    {
        uct_rkey_release(e.md()->component, &rkey.first);

        uct_md_mem_dereg_params_t dereg_params;
        dereg_params.field_mask = UCT_MD_MEM_DEREG_FIELD_MEMH;
        dereg_params.memh       = rkey.second;
        ASSERT_UCS_OK(uct_md_mem_dereg_v2(e.md(), &dereg_params));
    }

    int                          m_num_devices;
};

UCS_TEST_P(test_p2p_send_on_diff_device, vmm_short)
{
    test_diff_device<cuda_vmm_mem_buffer, mem_buffer>(
                     short_funcs(), UCS_MEMORY_TYPE_CUDA, UCS_MEMORY_TYPE_HOST);
}

UCS_TEST_P(test_p2p_send_on_diff_device, vmm_zcopy)
{
    test_diff_device<cuda_vmm_mem_buffer, mem_buffer>(
                     zcopy_funcs(), UCS_MEMORY_TYPE_CUDA, UCS_MEMORY_TYPE_HOST);
}

UCS_TEST_P(test_p2p_send_on_diff_device, legacy_short)
{
    test_diff_device<mem_buffer, mem_buffer>(
                     short_funcs(), UCS_MEMORY_TYPE_CUDA, UCS_MEMORY_TYPE_HOST);
}

UCS_TEST_P(test_p2p_send_on_diff_device, legacy_zcopy)
{
    test_diff_device<mem_buffer, mem_buffer>(
                     zcopy_funcs(), UCS_MEMORY_TYPE_CUDA, UCS_MEMORY_TYPE_HOST);
}

_UCT_INSTANTIATE_TEST_CASE(test_p2p_send_on_diff_device, cuda_copy)

class test_p2p_send_on_diff_device_cuda_ipc : public test_p2p_send_on_diff_device {
};

#if HAVE_CUDA_FABRIC
UCS_TEST_P(test_p2p_send_on_diff_device_cuda_ipc, fabric_zcopy)
{
    send_diff_device<cuda_fabric_mem_buffer, cuda_fabric_mem_buffer>(
                     zcopy_funcs(), UCS_MEMORY_TYPE_CUDA, UCS_MEMORY_TYPE_CUDA);
}
#endif //HAVE_CUDA_FABRIC

_UCT_INSTANTIATE_TEST_CASE(test_p2p_send_on_diff_device_cuda_ipc, cuda_ipc)
