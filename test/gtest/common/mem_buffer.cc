/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2019-2026.  ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 * Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "mem_buffer.h"

#include <sys/types.h>
#include <ucp/core/ucp_mm.h>
#include <ucs/debug/assert.h>
#include <ucs/sys/ptr_arith.h>
#include <ucs/sys/sys.h>
#include <common/test_helpers.h>

#if HAVE_RDU
#include <atomic>
#include <dlfcn.h>
#endif

#if HAVE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>


#define CUDA_CALL(_code, _details) \
    do { \
        cudaError_t cerr = _code; \
        if (cerr != cudaSuccess) { \
            UCS_TEST_ABORT(#_code << " failed: " \
                    << cudaGetErrorString(cerr) \
                    << _details); \
        } \
    } while (0)


#define NVML_CALL(_code) \
    ({ \
        ucs_status_t _status = UCS_OK; \
        do { \
            nvmlReturn_t err = _code; \
            if (err != NVML_SUCCESS) { \
                UCS_TEST_MESSAGE << #_code \
                                 << " failed: " << nvmlErrorString(err) \
                                 << ", error code: " << err; \
                _status = UCS_ERR_IO_ERROR; \
            } \
        } while (0); \
        _status; \
    })

#endif

#if HAVE_CUDA && CUDART_VERSION >= 13000
static cudaError_t
mem_buffer_cuda_get_default_managed_pool(cudaMemPool_t *pool_p)
{
    cudaMemLocation location = {};
    int device;
    cudaError_t cuda_status;

    cuda_status = cudaGetDevice(&device);
    if (cuda_status != cudaSuccess) {
        return cuda_status;
    }

    location.type = cudaMemLocationTypeDevice;
    location.id   = device;
    cuda_status   = cudaMemGetDefaultMemPool(pool_p, &location,
                                             cudaMemAllocationTypeManaged);
    if (cuda_status != cudaSuccess) {
        (void)cudaGetLastError(); /* do not leak the error to other tests */
    }

    return cuda_status;
}
#endif

#if HAVE_ROCM
#include <hip_runtime.h>
#include <hip_version.h>

#define ROCM_CALL(_code) \
    do { \
        hipError_t cerr = _code; \
        if (cerr != hipSuccess) { \
            UCS_TEST_ABORT(# _code << " failed"); \
        } \
    } while (0)

static void *mem_buffer_rocm_vmm_alloc_mem(size_t size)
{
    hipMemGenericAllocationHandle_t handle;
    hipMemAllocationProp prop = {};
    hipMemAccessDesc access   = {};
    size_t granularity;
    size_t padded;
    int dev = 0;
    void *ptr;

    ROCM_CALL(hipGetDevice(&dev));

    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = dev;

    ROCM_CALL(hipMemGetAllocationGranularity(&granularity, &prop,
                                             hipMemAllocationGranularityMinimum));
    padded = ((size + granularity - 1) / granularity) * granularity;

    ROCM_CALL(hipMemCreate(&handle, padded, &prop, 0));
    ROCM_CALL(hipMemAddressReserve(&ptr, padded, 0, 0, 0));
    ROCM_CALL(hipMemMap(ptr, padded, 0, handle, 0));

    access.location = prop.location;
    access.flags    = hipMemAccessFlagsProtReadWrite;
    ROCM_CALL(hipMemSetAccess(ptr, padded, &access, 1));

    /* Keep the create ref; free_mem reclaims it with the retained ref. */
    return ptr;
}

/* Frees ptr via the VMM API and returns true if it was a VMM allocation.
 * hipMemRetainAllocationHandle() succeeds only for a VMM mapping, which both
 * detects the mode and recovers the handle release() does not otherwise hold. */
static bool mem_buffer_rocm_vmm_free_mem(void *ptr)
{
    hipMemGenericAllocationHandle_t handle;
    void *base;
    size_t size;

    if (hipMemRetainAllocationHandle(&handle, ptr) != hipSuccess) {
        /* Expected for non-VMM pointers; clear so the error does not leak. */
        (void)hipGetLastError();
        return false;
    }

    ROCM_CALL(hipMemGetAddressRange(&base, &size, ptr));
    ROCM_CALL(hipMemUnmap(base, size));
    ROCM_CALL(hipMemAddressFree(base, size));
    ROCM_CALL(hipMemRelease(handle)); /* retained ref */
    ROCM_CALL(hipMemRelease(handle)); /* create ref */
    return true;
}

#endif

#if HAVE_ZE
#include <level_zero/ze_api.h>

#define ZE_CALL(_code, _details) \
    do { \
        ze_result_t zerr = (_code); \
        if (zerr != ZE_RESULT_SUCCESS) { \
            UCS_TEST_ABORT(#_code << " failed: error=" << zerr << _details); \
        } \
    } while (0)


namespace {

bool mem_buffer_ze_init();
void mem_buffer_ze_copy(void *dst, const void *src, size_t length);
void mem_buffer_ze_memset(void *dst, int value, size_t length);

} // namespace

#endif


#if HAVE_RDU
namespace {

using rdu_init_func_t   = int (*)(void);
using rdu_malloc_func_t = void *(*)(uint32_t rdu_id, size_t size, int mem_type);
using rdu_free_func_t   = void (*)(uint32_t rdu_id, void *ptr);

/* RDU used by the tests */
constexpr uint32_t mem_buffer_rdu_id = 0;

/* Maximal number of live allocations supported by the runtime */
constexpr size_t mem_buffer_rdu_max_allocs = 1024;

/* Number of live allocations made by the tests */
std::atomic<size_t> mem_buffer_rdu_num_allocs(0);

rdu_malloc_func_t mem_buffer_rdu_malloc;
rdu_free_func_t mem_buffer_rdu_free;

/*
 * The runtime library is loaded to the global scope, and its allocation
 * functions are called from a helper library through the relocation table, as
 * done by applications linked with the runtime, so UCM can intercept them.
 */
bool mem_buffer_rdu_do_init()
{
    static const char *libs[] = UCX_RDU_DEVMEM_LIBS;
    rdu_init_func_t init_func;
    void *runtime = NULL;
    void *helper;

    for (size_t i = 0; (i < ucs_static_array_size(libs)) && (runtime == NULL);
         ++i) {
        runtime = dlopen(libs[i], RTLD_NOW | RTLD_GLOBAL);
    }

    if (runtime == NULL) {
        return false;
    }

    helper = dlopen(GTEST_UCM_HOOK_LIB_DIR "/librdu_test_alloc.so", RTLD_NOW);
    if (helper == NULL) {
        UCS_TEST_MESSAGE << "failed to load RDU test helper: " << dlerror();
        return false;
    }

    init_func = (rdu_init_func_t)dlsym(helper, "gtest_rdu_devmem_init");
    mem_buffer_rdu_malloc = (rdu_malloc_func_t)dlsym(helper,
                                                     "gtest_rdu_malloc");
    mem_buffer_rdu_free   = (rdu_free_func_t)dlsym(helper, "gtest_rdu_free");
    if ((init_func == NULL) || (mem_buffer_rdu_malloc == NULL) ||
        (mem_buffer_rdu_free == NULL) || (init_func() != 0)) {
        return false;
    }

    return true;
}

/* Tests may check for RDU support from several threads, so initialize once */
bool mem_buffer_rdu_init()
{
    static const bool supported = mem_buffer_rdu_do_init();

    return supported;
}

} // namespace
#endif


bool mem_buffer::is_cuda_supported()
{
#if HAVE_CUDA
    int num_gpus        = 0;
    cudaError_t cudaErr = cudaGetDeviceCount(&num_gpus);
    return (cudaErr == cudaSuccess) && (num_gpus > 0);
#else
    return false;
#endif
}

bool mem_buffer::is_rocm_supported()
{
#if HAVE_ROCM
    int num_gpus;
    hipError_t hipErr = hipGetDeviceCount(&num_gpus);
    return (hipErr == hipSuccess) && (num_gpus > 0);
#else
    return false;
#endif
}

bool mem_buffer::is_ze_supported()
{
#if HAVE_ZE
    return mem_buffer_ze_init();
#else
    return false;
#endif
}

bool mem_buffer::is_rdu_supported()
{
#if HAVE_RDU
    return mem_buffer_rdu_init();
#else
    return false;
#endif
}

void *mem_buffer::allocate_rdu(size_t size, rdu_mem_kind kind)
{
#if HAVE_RDU
    void *ptr;

    if (!mem_buffer_rdu_init()) {
        UCS_TEST_SKIP_R("RDU memory is not supported");
    }

    if (++mem_buffer_rdu_num_allocs > mem_buffer_rdu_max_allocs) {
        --mem_buffer_rdu_num_allocs;
        UCS_TEST_SKIP_R("too many RDU allocations");
    }

    ptr = mem_buffer_rdu_malloc(mem_buffer_rdu_id, size, (int)kind);
    if (ptr == NULL) {
        --mem_buffer_rdu_num_allocs;
        UCS_TEST_ABORT("rdu_malloc(size=" << size << ") failed");
    }

    return ptr;
#else
    UCS_TEST_SKIP_R("RDU memory is not supported");
#endif
}

void mem_buffer::release_rdu_unhooked(void *ptr)
{
#if HAVE_RDU
    /* Look up the runtime function itself, which is not reached through a
     * patched relocation table entry */
    rdu_free_func_t free_func = (rdu_free_func_t)dlsym(RTLD_DEFAULT,
                                                       "rdu_free");

    if (free_func == NULL) {
        UCS_TEST_ABORT("rdu_free() is not found: " << dlerror());
    }

    free_func(mem_buffer_rdu_id, ptr);
    --mem_buffer_rdu_num_allocs;
#else
    UCS_TEST_ABORT("RDU memory is not supported");
#endif
}

bool mem_buffer::is_gpu_supported()
{
    return is_cuda_supported() || is_rocm_supported() || is_ze_supported();
}

bool mem_buffer::is_rocm_managed_supported()
{
#if HAVE_ROCM
    hipError_t ret;
    void *dptr;
    hipPointerAttribute_t attr;

    ret = hipMallocManaged(&dptr, 64);
    if (ret != hipSuccess) {
        return false;
    }

    ret = hipPointerGetAttributes(&attr, dptr);
    if (ret != hipSuccess) {
        return false;
    }

    hipFree(dptr);

#if HIP_VERSION >= 50500000
    return attr.type == hipMemoryTypeUnified;
#else
    return attr.memoryType == hipMemoryTypeUnified;
#endif

#else
    return false;
#endif
}

bool mem_buffer::is_rocm_vmm_supported()
{
#ifdef HAVE_ROCM_VMM_TYPE
    int dev, supported;

    return is_rocm_supported() && (hipGetDevice(&dev) == hipSuccess) &&
           (hipDeviceGetAttribute(&supported,
                                  hipDeviceAttributeVirtualMemoryManagementSupported,
                                  dev) == hipSuccess) &&
           supported;
#else
    return false;
#endif
}

bool mem_buffer::is_vmm_supported(ucs_memory_type_t mem_type)
{
    switch (mem_type) {
    case UCS_MEMORY_TYPE_ROCM:
        return is_rocm_vmm_supported();
    default:
        return false;
    }
}

bool mem_buffer::is_rocm_malloc_pitch_supported()
{
#if HAVE_ROCM
    hipError_t ret;
    int imageSupport;

    ret = hipDeviceGetAttribute(&imageSupport, hipDeviceAttributeImageSupport,
                                0);
    if (ret != hipSuccess) {
        return false;
    }

    return (imageSupport == 1);
#else
    return false;
#endif
}

const std::vector<ucs_memory_type_t>&  mem_buffer::supported_mem_types()
{
    static std::vector<ucs_memory_type_t> vec;

    if (vec.empty()) {
        vec.push_back(UCS_MEMORY_TYPE_HOST);
        if (is_cuda_supported()) {
            vec.push_back(UCS_MEMORY_TYPE_CUDA);
            vec.push_back(UCS_MEMORY_TYPE_CUDA_MANAGED);
        }
        if (is_rocm_supported()) {
            vec.push_back(UCS_MEMORY_TYPE_ROCM);
        }
        if (is_rocm_managed_supported()) {
            vec.push_back(UCS_MEMORY_TYPE_ROCM_MANAGED);
        }
        if (is_ze_supported()) {
            vec.push_back(UCS_MEMORY_TYPE_ZE_HOST);
            vec.push_back(UCS_MEMORY_TYPE_ZE_DEVICE);
            vec.push_back(UCS_MEMORY_TYPE_ZE_MANAGED);
        }
        if (is_rdu_supported()) {
            vec.push_back(UCS_MEMORY_TYPE_RDU);
        }
    }

    return vec;
}

bool mem_buffer::is_mem_type_supported(ucs_memory_type_t mem_type)
{
    auto &mem_types = supported_mem_types();

    return std::find(mem_types.begin(), mem_types.end(), mem_type) !=
           mem_types.end();
}

void mem_buffer::set_device_context()
{
    static __thread bool device_set = false;

    if (device_set) {
        return;
    }

#if HAVE_CUDA
    if (is_cuda_supported()) {
        m_default_device = 0;
        cudaSetDevice(m_default_device);
        /* need to call free as context maybe lazily initialized when calling
         * cudaSetDevice() but calling cudaFree(0) should guarantee context
         * creation upon return */
        cudaFree(0);
    }
#endif

#if HAVE_ROCM
    if (is_rocm_supported()) {
        hipSetDevice(0);
    }
#endif

#if HAVE_ZE
    is_ze_supported();
#endif

    device_set = true;
}

int mem_buffer::get_device_count()
{
#if HAVE_CUDA
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess) {
        return -1;
    }
    return num_gpus;
#else
    return -1;
#endif
}

int mem_buffer::get_device()
{
#if HAVE_CUDA
    int device = -1;
    CUDA_CALL(cudaGetDevice(&device), "");
    return device;
#else
    return -1;
#endif
}

void mem_buffer::set_device(int device)
{
#if HAVE_CUDA
    CUDA_CALL(cudaSetDevice(device), ": device=" << device);
#else
    (void)device;
#endif
}

void mem_buffer::check_and_restore_device_context()
{
#if HAVE_CUDA
    cudaError_t cerr;
    int device;

    if ((m_default_device < 0) || (cudaGetDevice(&device) != cudaSuccess) ||
        (device == m_default_device)) {
        return;
    }

    ADD_FAILURE() << "test left CUDA device " << device
                  << " as the current device";

    cerr = cudaSetDevice(m_default_device);
    if (cerr != cudaSuccess) {
        ADD_FAILURE() << "cudaSetDevice(" << m_default_device
                      << ") failed: " << cudaGetErrorString(cerr)
                      << ", later tests run on CUDA device " << device;
    }
#endif
}

size_t mem_buffer::m_bar1_free_size = SIZE_MAX;
int mem_buffer::m_default_device    = -1;

void mem_buffer::get_bar1_free_size_nvml()
{
#if HAVE_CUDA
    nvmlDevice_t device;
    nvmlBAR1Memory_t bar1mem;

    if (NVML_CALL(nvmlInit_v2()) != UCS_OK) {
        return;
    }

    /* Assume no size limit in case of failure, in the worst case scenario
     * gtest will fail in runtime */
    if (NVML_CALL(nvmlDeviceGetHandleByIndex(0, &device)) == UCS_OK) {
        if (NVML_CALL(nvmlDeviceGetBAR1MemoryInfo(device, &bar1mem)) ==
            UCS_OK) {
            mem_buffer::m_bar1_free_size = (size_t)bar1mem.bar1Free;
        }
    }

    NVML_CALL(nvmlShutdown());
#endif
}

bool mem_buffer::cuda_gpu_has_c2c(unsigned gpu_index)
{
#if HAVE_CUDA && HAVE_DECL_NVML_FI_DEV_C2C_LINK_COUNT
    bool has_c2c;
    nvmlDevice_t device;
    nvmlFieldValue_t value = {0};

    if (NVML_CALL(nvmlInit_v2()) != UCS_OK) {
        return false;
    }

    if (NVML_CALL(nvmlDeviceGetHandleByIndex(gpu_index, &device)) != UCS_OK) {
        NVML_CALL(nvmlShutdown());
        return false;
    }

    value.fieldId = NVML_FI_DEV_C2C_LINK_COUNT;
    if (NVML_CALL(nvmlDeviceGetFieldValues(device, 1, &value)) != UCS_OK) {
        NVML_CALL(nvmlShutdown());
        return false;
    }

    has_c2c = (value.nvmlReturn == NVML_SUCCESS) && (value.value.uiVal > 0);
    NVML_CALL(nvmlShutdown());
    return has_c2c;
#else
    (void)gpu_index;
    return false;
#endif
}

bool mem_buffer::cuda_mem_is_gdr_capable()
{
#if HAVE_CUDA
#if HAVE_DECL_CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE
    /* Cache the device property, but only once it was probed successfully, so
     * that a transient allocation failure does not skip every guarded test */
    static int cached_capable = -1;
    int is_gdr_capable        = 0;
    void *ptr;

    if (cached_capable != -1) {
        return cached_capable == 1;
    }

    if (cudaMalloc(&ptr, 4096) != cudaSuccess) {
        (void)cudaGetLastError(); /* do not leak the error to other tests */
        return false;
    }

    if (cuPointerGetAttribute(&is_gdr_capable,
                              CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE,
                              (CUdeviceptr)ptr) != CUDA_SUCCESS) {
        cudaFree(ptr);
        return false;
    }

    cudaFree(ptr);
    cached_capable = !!is_gdr_capable;
    return cached_capable == 1;
#else
    /* Without the attribute the memory domain assumes capability as well */
    return true;
#endif
#else
    return false;
#endif
}

ucs_status_t mem_buffer::query_dmabuf_export(uct_md_h md,
                                             ucs_memory_type_t mem_type,
                                             bool *exported_p)
{
    uct_md_mem_attr_t mem_attr = {};
    mem_buffer buffer(ucs_get_page_size(), mem_type);
    ucs_status_t status;

    mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_DMABUF_FD;
    status = uct_md_mem_query(md, buffer.ptr(), buffer.size(), &mem_attr);
    if (status == UCS_OK) {
        *exported_p = (mem_attr.dmabuf_fd != UCT_DMABUF_FD_INVALID);
        if (*exported_p) {
            close(mem_attr.dmabuf_fd);
        }
    }

    return status;
}

#if HAVE_ZE
namespace {

ze_driver_handle_t mem_buffer_ze_driver;
ze_context_handle_t mem_buffer_ze_context;
ze_device_handle_t mem_buffer_ze_device;
ze_command_list_handle_t mem_buffer_ze_cmdlist;
int mem_buffer_ze_status = -1; // -1: not checked, 0: not supported, 1: supported

bool mem_buffer_ze_init()
{
    if (mem_buffer_ze_status != -1) {
        return mem_buffer_ze_status == 1;
    }

    ze_context_desc_t context_desc{};
    ze_command_queue_desc_t cmdq_desc{};
    uint32_t driver_count = 1;
    uint32_t device_count = 1;
    ze_result_t ret;

    context_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;

    cmdq_desc.stype    = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    cmdq_desc.ordinal  = 0;
    cmdq_desc.index    = 0;
    cmdq_desc.flags    = 0;
    cmdq_desc.mode     = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    cmdq_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    ret = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (ret != ZE_RESULT_SUCCESS) {
        mem_buffer_ze_status = 0;
        return false;
    }

    ret = zeDriverGet(&driver_count, &mem_buffer_ze_driver);
    if ((ret != ZE_RESULT_SUCCESS) || (driver_count == 0)) {
        mem_buffer_ze_status = 0;
        return false;
    }

    ret = zeDeviceGet(mem_buffer_ze_driver, &device_count,
                      &mem_buffer_ze_device);
    if ((ret != ZE_RESULT_SUCCESS) || (device_count == 0)) {
        mem_buffer_ze_status = 0;
        return false;
    }

    ret = zeContextCreate(mem_buffer_ze_driver, &context_desc,
                          &mem_buffer_ze_context);
    if (ret != ZE_RESULT_SUCCESS) {
        mem_buffer_ze_status = 0;
        return false;
    }

    ret = zeCommandListCreateImmediate(mem_buffer_ze_context,
                                       mem_buffer_ze_device, &cmdq_desc,
                                       &mem_buffer_ze_cmdlist);
    if (ret != ZE_RESULT_SUCCESS) {
        ZE_CALL(zeContextDestroy(mem_buffer_ze_context), "");
        mem_buffer_ze_context = NULL;
        mem_buffer_ze_status  = 0;
        return false;
    }

    mem_buffer_ze_status = 1;
    return true;
}

void mem_buffer_ze_cleanup()
{
    if (mem_buffer_ze_status == 1) {
        if (mem_buffer_ze_cmdlist != NULL) {
            zeCommandListDestroy(mem_buffer_ze_cmdlist);
            mem_buffer_ze_cmdlist = NULL;
        }
        if (mem_buffer_ze_context != NULL) {
            zeContextDestroy(mem_buffer_ze_context);
            mem_buffer_ze_context = NULL;
        }
    }
}

/* Cleanup guard: automatically invokes mem_buffer_ze_cleanup() at process exit */
struct ze_cleanup_guard {
    ~ze_cleanup_guard()
    {
        mem_buffer_ze_cleanup();
    }
} g_ze_cleanup_guard;

void mem_buffer_ze_copy(void *dst, const void *src, size_t length)
{
    ZE_CALL(zeCommandListAppendMemoryCopy(mem_buffer_ze_cmdlist, dst, src,
                                          length, NULL, 0, NULL),
            ": dst=" << dst << " src=" << src << " length=" << length);
    ZE_CALL(zeCommandListReset(mem_buffer_ze_cmdlist), "");
}

void mem_buffer_ze_memset(void *dst, int value, size_t length)
{
    unsigned char pattern = static_cast<unsigned char>(value);

    ZE_CALL(zeCommandListAppendMemoryFill(mem_buffer_ze_cmdlist, dst, &pattern,
                                          sizeof(pattern), length, NULL, 0,
                                          NULL),
            ": dst=" << dst << " value=" << value << " length=" << length);
    ZE_CALL(zeCommandListReset(mem_buffer_ze_cmdlist), "");
}

} // namespace
#endif

void *mem_buffer::allocate(size_t size, ucs_memory_type_t mem_type,
                           alloc_mode mode)
{
    void *ptr;

    if (size == 0) {
        return NULL;
    }

    switch (mem_type) {
    case UCS_MEMORY_TYPE_HOST:
        ptr = malloc(size);
        if (ptr == NULL) {
            UCS_TEST_ABORT("malloc(size=" << size << ") failed");
        }
        VALGRIND_MAKE_MEM_DEFINED(ptr, size);
        return ptr;
#if HAVE_CUDA
    case UCS_MEMORY_TYPE_CUDA:
        if (mode == alloc_mode::ASYNC) {
#if CUDART_VERSION >= 11020
            CUDA_CALL(cudaMallocAsync(&ptr, size, 0), ": size=" << size);
            cudaStreamSynchronize(0);
#else
            UCS_TEST_ABORT("asynchronous allocation for " +
                           std::string(ucs_memory_type_names[mem_type]) +
                           " memory type is not supported");
#endif
        } else {
            CUDA_CALL(cudaMalloc(&ptr, size), ": size=" << size);
        }
        return ptr;
    case UCS_MEMORY_TYPE_CUDA_MANAGED:
        if (mode == alloc_mode::ASYNC) {
#if CUDART_VERSION >= 13000
            cudaMemPool_t pool;

            CUDA_CALL(mem_buffer_cuda_get_default_managed_pool(&pool), "");
            CUDA_CALL(cudaMallocFromPoolAsync(&ptr, size, pool, 0),
                      ": size=" << size);
            CUDA_CALL(cudaStreamSynchronize(0), "");
#else
            UCS_TEST_ABORT("asynchronous allocation for " +
                           std::string(ucs_memory_type_names[mem_type]) +
                           " memory type is not supported");
#endif
        } else {
            CUDA_CALL(cudaMallocManaged(&ptr, size), ": size=" << size);
        }
        return ptr;
#endif
#if HAVE_ROCM
    case UCS_MEMORY_TYPE_ROCM:
        if (mode == alloc_mode::VMM) {
            return mem_buffer_rocm_vmm_alloc_mem(size);
        }
        ROCM_CALL(hipMalloc(&ptr, size));
        return ptr;
    case UCS_MEMORY_TYPE_ROCM_MANAGED:
        ROCM_CALL(hipMallocManaged(&ptr, size));
        return ptr;
#endif
#if HAVE_ZE
    case UCS_MEMORY_TYPE_ZE_HOST: {
        if (!mem_buffer_ze_init()) {
            UCS_TEST_ABORT("ZE memory is not supported");
        }

        ze_host_mem_alloc_desc_t host_desc{};
        size_t alignment = ucs_get_page_size();

        host_desc.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;

        ZE_CALL(zeMemAllocHost(mem_buffer_ze_context, &host_desc, size,
                               alignment, &ptr),
                ": size=" << size);
        return ptr;
    }
    case UCS_MEMORY_TYPE_ZE_DEVICE: {
        if (!mem_buffer_ze_init()) {
            UCS_TEST_ABORT("ZE memory is not supported");
        }

        ze_device_mem_alloc_desc_t device_desc{};
        size_t alignment = ucs_get_page_size();

        device_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;

        ZE_CALL(zeMemAllocDevice(mem_buffer_ze_context, &device_desc, size,
                                 alignment, mem_buffer_ze_device, &ptr),
                ": size=" << size);
        return ptr;
    }
    case UCS_MEMORY_TYPE_ZE_MANAGED: {
        if (!mem_buffer_ze_init()) {
            UCS_TEST_ABORT("ZE memory is not supported");
        }

        ze_device_mem_alloc_desc_t device_desc{};
        ze_host_mem_alloc_desc_t host_desc{};
        size_t alignment = ucs_get_page_size();

        device_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        host_desc.stype   = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;

        ZE_CALL(zeMemAllocShared(mem_buffer_ze_context, &device_desc,
                                 &host_desc, size, alignment,
                                 mem_buffer_ze_device, &ptr),
                ": size=" << size);
        return ptr;
    }
#endif
    case UCS_MEMORY_TYPE_RDU:
        /* The runtime places allocations next to each other, so leave a gap
         * after the buffer, since tests check the memory type beyond it */
        return allocate_rdu(size + ucs_get_page_size(), rdu_mem_kind::HBM);
    default:
        UCS_TEST_SKIP_R(std::string(ucs_memory_type_names[mem_type]) +
                        " memory is not supported");
    }
}

void mem_buffer::release(void *ptr, ucs_memory_type_t mem_type, alloc_mode mode)
{
    try {
        switch (mem_type) {
        case UCS_MEMORY_TYPE_HOST:
            free(ptr);
            break;
#if HAVE_CUDA
        case UCS_MEMORY_TYPE_CUDA:
        case UCS_MEMORY_TYPE_CUDA_MANAGED:
            if (mode == alloc_mode::ASYNC) {
#if CUDART_VERSION >= 11020
                cudaStreamSynchronize(0);
                CUDA_CALL(cudaFreeAsync(ptr, 0), ": ptr=" << ptr);
#else
                UCS_TEST_ABORT("asynchronous release for " +
                               std::string(ucs_memory_type_names[mem_type]) +
                               " memory type is not supported");
#endif
            } else {
                CUDA_CALL(cudaFree(ptr), ": ptr=" << ptr);
            }
            break;
#endif
#if HAVE_ROCM
        case UCS_MEMORY_TYPE_ROCM:
            if (mem_buffer_rocm_vmm_free_mem(ptr)) {
                break;
            }
            ROCM_CALL(hipFree(ptr));
            break;
        case UCS_MEMORY_TYPE_ROCM_MANAGED:
            ROCM_CALL(hipFree(ptr));
            break;
#endif
#if HAVE_ZE
        case UCS_MEMORY_TYPE_ZE_HOST:
        case UCS_MEMORY_TYPE_ZE_DEVICE:
        case UCS_MEMORY_TYPE_ZE_MANAGED:
            if (ptr != NULL) {
                ZE_CALL(zeMemFree(mem_buffer_ze_context, ptr), ": ptr=" << ptr);
            }
            break;
#endif
#if HAVE_RDU
        case UCS_MEMORY_TYPE_RDU:
            if (ptr != NULL) {
                mem_buffer_rdu_free(mem_buffer_rdu_id, ptr);
                --mem_buffer_rdu_num_allocs;
            }
            break;
#endif
        default:
            break;
        }
    } catch (const std::exception &e) {
        UCS_TEST_MESSAGE << "got \"" << e.what() << "\" exception when"
                << " destroying memory "
                << mem_type_name(mem_type) << " buffer";
    }
}

void mem_buffer::pattern_fill(void *buffer, size_t length, uint64_t seed)
{
    size_t word_length = ucs_align_down_pow2(length, sizeof(uint64_t));
    uint64_t *end      = (uint64_t*)UCS_PTR_BYTE_OFFSET(buffer, word_length);

    for (uint64_t *ptr = (uint64_t*)buffer; ptr < end; ++ptr) {
        *ptr = seed;
        seed = pat(seed);
    }

    memcpy(end, &seed, length - UCS_PTR_BYTE_DIFF(buffer, end));
}

void mem_buffer::pattern_check_failed(uint64_t expected, uint64_t actual,
                                      size_t length, uint64_t mask,
                                      size_t offset, const void *orig_ptr)
{

    std::stringstream ss;
    ss << "Pattern check failed at " << UCS_PTR_BYTE_OFFSET(orig_ptr, offset)
       << " offset " << offset;

    ucs_assert(length <= sizeof(actual));
    if (length != sizeof(actual)) {
        // If mask is partial, print it as well
        ss << " (length " << length << " mask: 0x" << std::hex << mask << ")";
    }

    ss << ": Expected: 0x" << std::hex << (expected & mask) << " Actual: 0x"
       << std::hex << actual << std::dec;

    UCS_TEST_ABORT(ss.str());
}

void mem_buffer::pattern_check(const void *buffer, size_t length, uint64_t seed,
                               const void *orig_ptr)
{
    const char *end     = (const char*)buffer + length;
    const uint64_t *ptr = (const uint64_t*)buffer;

    if (orig_ptr == NULL) {
        orig_ptr = buffer;
    }

    while ((const char*)(ptr + 1) <= end) {
        pattern_check(seed, *ptr, sizeof(*ptr), UCS_PTR_BYTE_DIFF(buffer, ptr),
                      buffer, orig_ptr);
        seed = pat(seed);
        ++ptr;
    }

    size_t remainder = (end - (const char*)ptr);
    if (remainder > 0) {
        ucs_assert(remainder < sizeof(*ptr));
        uint64_t value = 0;
        memcpy(&value, ptr, remainder);
        pattern_check(seed, value, remainder, UCS_PTR_BYTE_DIFF(buffer, ptr),
                      buffer, orig_ptr);
    }
}

void mem_buffer::pattern_check(const void *buffer, size_t length,
                               const void *orig_ptr)
{
    if (length > sizeof(uint64_t)) {
        pattern_check(buffer, length, *(const uint64_t*)buffer, orig_ptr);
    }
}

void mem_buffer::pattern_fill(void *buffer, size_t length, uint64_t seed,
                              ucs_memory_type_t mem_type)
{
    if (UCP_MEM_IS_HOST(mem_type)) {
        pattern_fill(buffer, length, seed);
    } else {
        ucs::auto_buffer temp(length);
        pattern_fill(*temp, length, seed);
        copy_to(buffer, *temp, length, mem_type);
    }
}

void mem_buffer::pattern_check(const void *buffer, size_t length, uint64_t seed,
                               ucs_memory_type_t mem_type)
{
    if (UCP_MEM_IS_HOST(mem_type)) {
        pattern_check(buffer, length, seed, buffer);
    } else {
        ucs::auto_buffer temp(length);
        copy_from(*temp, buffer, length, mem_type);
        pattern_check(*temp, length, seed, buffer);
    }
}

void mem_buffer::memset(void *buffer, size_t length, int c,
                        ucs_memory_type_t mem_type)
{
    switch (mem_type) {
    case UCS_MEMORY_TYPE_HOST:
    case UCS_MEMORY_TYPE_ROCM_MANAGED:
    case UCS_MEMORY_TYPE_ZE_HOST:
    case UCS_MEMORY_TYPE_ZE_MANAGED:
    case UCS_MEMORY_TYPE_RDU:
        ::memset(buffer, c, length);
        break;
#if HAVE_CUDA
    case UCS_MEMORY_TYPE_CUDA:
    case UCS_MEMORY_TYPE_CUDA_MANAGED:
        CUDA_CALL(cudaMemset(buffer, c, length),
                  ": ptr=" << buffer << " value=" << c << " count=" << length);
        CUDA_CALL(cudaDeviceSynchronize(), "");
        break;
#endif
#if HAVE_ROCM
    case UCS_MEMORY_TYPE_ROCM:
        ROCM_CALL(hipMemset(buffer, c, length));
        ROCM_CALL(hipDeviceSynchronize());
        break;
#endif
#if HAVE_ZE
    case UCS_MEMORY_TYPE_ZE_DEVICE:
        if (!mem_buffer_ze_init()) {
            UCS_TEST_ABORT("ZE memory is not supported");
        }
        mem_buffer_ze_memset(buffer, c, length);
        break;
#endif
    default:
        UCS_TEST_ABORT("Wrong buffer memory type " + mem_type_name(mem_type));
    }
}

void mem_buffer::copy_to(void *dst, const void *src, size_t length,
                         ucs_memory_type_t dst_mem_type)
{
    copy_between(dst, src, length, dst_mem_type, UCS_MEMORY_TYPE_HOST);
}

void mem_buffer::copy_from(void *dst, const void *src, size_t length,
                           ucs_memory_type_t src_mem_type)
{
    copy_between(dst, src, length, UCS_MEMORY_TYPE_HOST, src_mem_type);
}

/* check both mem types are in the given set */
bool mem_buffer::check_mem_types(ucs_memory_type_t dst_mem_type,
                                 ucs_memory_type_t src_mem_type,
                                 const uint64_t mem_types)
{
    return (UCS_BIT(dst_mem_type) & mem_types) &&
           (UCS_BIT(src_mem_type) & mem_types);
}

void mem_buffer::copy_between(void *dst, const void *src, size_t length,
                              ucs_memory_type_t dst_mem_type,
                              ucs_memory_type_t src_mem_type)
{
    const uint64_t host_mem_types = UCS_BIT(UCS_MEMORY_TYPE_HOST);
    /* RDU memory is mapped to the host address space */
    const uint64_t rdu_mem_types  = host_mem_types |
                                    UCS_BIT(UCS_MEMORY_TYPE_RDU);
#if HAVE_CUDA
    const uint64_t cuda_mem_types = host_mem_types |
                                    UCS_BIT(UCS_MEMORY_TYPE_CUDA) |
                                    UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED);
#endif
#if HAVE_ROCM
    const uint64_t rocm_mem_types = host_mem_types |
                                    UCS_BIT(UCS_MEMORY_TYPE_ROCM) |
                                    UCS_BIT(UCS_MEMORY_TYPE_ROCM_MANAGED);
#endif
#if HAVE_ZE
    const uint64_t ze_cpu_mem_types = host_mem_types |
                                      UCS_BIT(UCS_MEMORY_TYPE_ZE_HOST) |
                                      UCS_BIT(UCS_MEMORY_TYPE_ZE_MANAGED);
    const uint64_t ze_mem_types     = ze_cpu_mem_types |
                                      UCS_BIT(UCS_MEMORY_TYPE_ZE_DEVICE);
#endif

    if (check_mem_types(dst_mem_type, src_mem_type, rdu_mem_types)) {
        memcpy(dst, src, length);
#if HAVE_CUDA
    } else if (check_mem_types(dst_mem_type, src_mem_type, cuda_mem_types)) {
        CUDA_CALL(cudaMemcpy(dst, src, length, cudaMemcpyDefault),
                  ": dst=" << dst << " src=" << src << " length=" << length);
        CUDA_CALL(cudaDeviceSynchronize(), "");
#endif
#if HAVE_ROCM
    } else if (check_mem_types(dst_mem_type, src_mem_type, rocm_mem_types)) {
        ROCM_CALL(hipMemcpy(dst, src, length, hipMemcpyDefault));
        ROCM_CALL(hipDeviceSynchronize());
#endif
#if HAVE_ZE
    } else if (check_mem_types(dst_mem_type, src_mem_type, ze_cpu_mem_types)) {
        memcpy(dst, src, length);
    } else if (check_mem_types(dst_mem_type, src_mem_type, ze_mem_types)) {
        if (!mem_buffer_ze_init()) {
            UCS_TEST_ABORT("ZE memory is not supported");
        }
        mem_buffer_ze_copy(dst, src, length);
#endif
    } else {
        UCS_TEST_ABORT("Wrong buffer memory type pair " +
                       mem_type_name(src_mem_type) + "/" +
                       mem_type_name(dst_mem_type));
    }
}

bool mem_buffer::compare(const void *expected, const void *buffer,
                         size_t length, ucs_memory_type_t mem_type)
{
    /* don't access managed memory from CPU to avoid moving the pages
     * from GPU to CPU during the test
     */
    if ((mem_type == UCS_MEMORY_TYPE_HOST) ||
        (mem_type == UCS_MEMORY_TYPE_ROCM_MANAGED)) {
        return memcmp(expected, buffer, length) == 0;
    } else {
        ucs::auto_buffer temp(length);
        copy_from(*temp, buffer, length, mem_type);
        return memcmp(expected, *temp, length) == 0;
    }
}

bool mem_buffer::compare(const void *expected, const void *buffer,
                         size_t length, ucs_memory_type_t mem_type_expected,
                         ucs_memory_type_t mem_type_buffer)
{
    ucs::handle<void*> expected_copy, buffer_copy;
    const void *expected_host, *buffer_host;

    if (UCP_MEM_IS_ACCESSIBLE_FROM_CPU(mem_type_expected)) {
        expected_host = expected;
    } else {
        expected_copy.reset(malloc(length), free);
        copy_from(expected_copy.get(), expected, length, mem_type_expected);
        expected_host = expected_copy.get();
    }

    if (UCP_MEM_IS_ACCESSIBLE_FROM_CPU(mem_type_buffer)) {
        buffer_host = buffer;
    } else {
        buffer_copy.reset(malloc(length), free);
        copy_from(buffer_copy.get(), buffer, length, mem_type_buffer);
        buffer_host = buffer_copy.get();
    }

    return memcmp(expected_host, buffer_host, length) == 0;
}

std::string mem_buffer::mem_type_name(ucs_memory_type_t mem_type)
{
    return ucs_memory_type_names[mem_type];
}

bool mem_buffer::is_async_supported(ucs_memory_type_t mem_type)
{
#if CUDART_VERSION >= 11020
    if (!is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
        return false;
    }

    if (mem_type == UCS_MEMORY_TYPE_CUDA) {
        int device, pools_supported;

        return (cudaGetDevice(&device) == cudaSuccess) &&
               (cudaDeviceGetAttribute(&pools_supported,
                                       cudaDevAttrMemoryPoolsSupported,
                                       device) == cudaSuccess) &&
               (pools_supported != 0);
    }

#if CUDART_VERSION >= 13000
    if (mem_type == UCS_MEMORY_TYPE_CUDA_MANAGED) {
        cudaMemPool_t pool;

        return mem_buffer_cuda_get_default_managed_pool(&pool) == cudaSuccess;
    }
#endif
#endif

    return false;
}

mem_buffer::mem_buffer(size_t size, ucs_memory_type_t mem_type) :
    m_mem_type(mem_type), m_ptr(allocate(size, mem_type)), m_size(size),
    m_async(false) {
}

mem_buffer::mem_buffer(size_t size, ucs_memory_type_t mem_type, uint64_t seed) :
    m_mem_type(mem_type), m_ptr(allocate(size, mem_type)), m_size(size),
    m_async(false) {
    pattern_fill(seed);
}

mem_buffer::mem_buffer(size_t size, ucs_memory_type_t mem_type,
                       alloc_mode mode) :
    m_mem_type(mem_type),
    m_ptr(allocate(size, mem_type, mode)), m_size(size),
    m_async(mode == alloc_mode::ASYNC) {
}

mem_buffer::~mem_buffer() {
    release(ptr(), mem_type(),
            m_async ? alloc_mode::ASYNC : alloc_mode::DEFAULT);
}

ucs_memory_type_t mem_buffer::mem_type() const {
    return m_mem_type;
}

void *mem_buffer::ptr() const {
    return m_ptr;
}

size_t mem_buffer::size() const {
    return m_size;
}

void mem_buffer::pattern_fill(uint64_t seed, size_t length) {
    pattern_fill(ptr(), std::min(length, size()), seed, mem_type());
}

void mem_buffer::pattern_check(uint64_t seed, size_t length) const {
    pattern_check(ptr(), std::min(length, size()), seed, mem_type());
}

void mem_buffer::memset(int c) {
    memset(ptr(), size(), c, mem_type());
}

scoped_cuda_device::scoped_cuda_device(int device) :
    m_saved_device(mem_buffer::get_device())
{
    if (device >= 0) {
        mem_buffer::set_device(device);
    }
}

scoped_cuda_device::~scoped_cuda_device()
{
#if HAVE_CUDA
    /* Must not throw, so report a failure instead of using CUDA_CALL */
    cudaError_t cerr = cudaSetDevice(m_saved_device);
    if (cerr != cudaSuccess) {
        ADD_FAILURE() << "cudaSetDevice(" << m_saved_device
                      << ") failed: " << cudaGetErrorString(cerr);
    }
#endif
}
