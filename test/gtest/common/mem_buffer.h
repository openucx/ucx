/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 * Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef GTEST_MEM_BUFFER_H_
#define GTEST_MEM_BUFFER_H_

#include <uct/api/uct.h>
#include <ucs/memory/memory_type.h>
#include <ucs/sys/math.h>
#include <stdint.h>
#include <limits>
#include <string>
#include <vector>


/**
 * Wrapper and utility functions for memory type buffers, e.g buffers which are
 * not necessarily allocated on host memory, such as cuda, rocm, etc.
 */
class mem_buffer {
public:
    static const size_t size_max = std::numeric_limits<size_t>::max();

    static const std::vector<ucs_memory_type_t>& supported_mem_types();

    static bool is_mem_type_supported(ucs_memory_type_t mem_type);

    /* Allocation mode. */
    enum class alloc_mode {
        DEFAULT, /* Default synchronous allocation (cudaMalloc/hipMalloc/host) */
        ASYNC,   /* Asynchronous CUDA allocation mode */
        VMM      /* Virtual memory management allocation mode */
    };

    /* allocate buffer of a given memory type */
    static void *
    allocate(size_t size, ucs_memory_type_t mem_type,
             alloc_mode mode = alloc_mode::DEFAULT);
    /* release buffer of a given memory type */
    static void
    release(void *ptr, ucs_memory_type_t mem_type,
            alloc_mode mode = alloc_mode::DEFAULT);

    /* fill pattern in a host-accessible buffer */
    static void pattern_fill(void *buffer, size_t length, uint64_t seed);

    /* check pattern in a host-accessible buffer */
    static void pattern_check(const void *buffer, size_t length, uint64_t seed,
                              const void *orig_ptr = NULL);

    /* check pattern in a host-accessible buffer, take seed from 1st word */
    static void pattern_check(const void *buffer, size_t length,
                              const void *orig_ptr = NULL);

    /* fill pattern in a memtype buffer */
    static void pattern_fill(void *buffer, size_t length, uint64_t seed,
                             ucs_memory_type_t mem_type);

    /* check pattern in a memtype buffer */
    static void pattern_check(const void *buffer, size_t length, uint64_t seed,
                              ucs_memory_type_t mem_type);

    /* set all buffer to a constant value */
    static void
    memset(void *buffer, size_t length, int c, ucs_memory_type_t mem_type);

    /* copy from host memory to memtype buffer */
    static void copy_to(void *dst, const void *src, size_t length,
                        ucs_memory_type_t dst_mem_type);

    /* copy from memtype buffer to host memory */
    static void copy_from(void *dst, const void *src, size_t length,
                          ucs_memory_type_t src_mem_type);

    /* copy between memtype buffers */
    static void copy_between(void *dst, const void *src, size_t length,
                             ucs_memory_type_t dst_mem_type,
                             ucs_memory_type_t src_mem_type);

    /* compare memtype buffer with host memory, return true if equal */
    static bool compare(const void *expected, const void *buffer,
                        size_t length, ucs_memory_type_t mem_type);

    /* compare when both expected data and buffer can be different mem types */
    static bool compare(const void *expected, const void *buffer,
                        size_t length, ucs_memory_type_t mem_type_expected,
                        ucs_memory_type_t mem_type_buffer);

    /* return the string name of a memory type */
    static std::string mem_type_name(ucs_memory_type_t mem_type);

    /* Kind of RDU memory, the values match the RDU runtime */
    enum class rdu_mem_kind {
        HBM = 0,
        DDR = 1
    };

    /* returns whether SambaNova RDU memory is supported */
    static bool is_rdu_supported();

    /* allocate RDU memory of a given kind, release it with release() */
    static void *allocate_rdu(size_t size, rdu_mem_kind kind);

    /* release RDU memory by calling the runtime directly, so the UCM hooks of
     * the allocation functions do not run */
    static void release_rdu_unhooked(void *ptr);

    /* returns whether any other type of memory besides the CPU is supported */
    static bool is_gpu_supported();

    /* set device context if compiled with GPU support */
    static void set_device_context();

    /* Return the number of CUDA GPU devices, or -1 if not supported */
    static int get_device_count();

    /* Return the current CUDA device index, or -1 if not supported */
    static int get_device();

    /* Set the current CUDA device */
    static void set_device(int device);

    /* If the current CUDA device is not the one set by set_device_context(),
     * fail the current test and restore the device */
    static void check_and_restore_device_context();

    /* returns whether ROCM device supports managed memory */
    static bool is_rocm_managed_supported();

    /* returns whether ROCM device supports virtual memory management (VMM) */
    static bool is_rocm_vmm_supported();

    /* returns whether VMM allocation is supported for the memory type */
    static bool is_vmm_supported(ucs_memory_type_t mem_type);

    /* returns whether ROCM device supports hipMallocPitch */
    static bool is_rocm_malloc_pitch_supported();

    /* Get from NVML BAR1 free size */
    static void get_bar1_free_size_nvml();

    /* NVML NVLink-C2C link count > 0 for CUDA device */
    static bool cuda_gpu_has_c2c(unsigned gpu_index = 0);

    /* Whether the driver allocates device memory as GPUDirect RDMA capable,
     * which it does not under an MPS MLOPart device */
    static bool cuda_mem_is_gdr_capable();

    /* Query 'md' for a DMA-BUF of a page of 'mem_type' memory allocated by
     * mem_buffer, and set 'exported_p' to whether it returned one */
    static ucs_status_t query_dmabuf_export(uct_md_h md,
                                            ucs_memory_type_t mem_type,
                                            bool *exported_p);

    /* Return free memory on the BAR1 / GPU. If GPU is not used
     * SIZE_MAX is returned */
    static size_t get_bar1_free_size()
    {
        return m_bar1_free_size;
    }

    /**
     * Check whether asynchronous operations are supported for the memory type
     */
    static bool is_async_supported(ucs_memory_type_t mem_type);

    mem_buffer(size_t size, ucs_memory_type_t mem_type);
    mem_buffer(size_t size, ucs_memory_type_t mem_type, uint64_t seed);
    mem_buffer(size_t size, ucs_memory_type_t mem_type, alloc_mode mode);
    virtual ~mem_buffer();

    ucs_memory_type_t mem_type() const;

    void *ptr() const;

    size_t size() const;

    void pattern_fill(uint64_t seed, size_t length = size_max);

    void pattern_check(uint64_t seed, size_t length = size_max) const;

    void memset(int c);

private:
    static bool is_cuda_supported();

    static bool is_rocm_supported();

    static bool is_ze_supported();

    static inline uint64_t pat(uint64_t prev)
    {
        /* LFSR pattern */
        static const uint64_t polynom = 1337;
        return (prev << 1) | (__builtin_parityl(prev & polynom));
    }

    static inline void pattern_check(uint64_t expected, uint64_t actual,
                                     size_t length, size_t offset,
                                     const void *buffer, const void *orig_ptr)
    {
        const uint64_t mask = UCS_MASK(length * 8 * sizeof(char));

        if (ucs_unlikely(actual != (expected & mask))) {
            pattern_check_failed(expected, actual, length, mask, offset,
                                 orig_ptr);
        }
    }

    static void pattern_check_failed(uint64_t expected, uint64_t actual,
                                     size_t length, uint64_t mask,
                                     size_t offset, const void *orig_ptr);
    static bool check_mem_types(ucs_memory_type_t dst_mem_type,
                                ucs_memory_type_t src_mem_type,
                                const uint64_t mem_types);

    static size_t           m_bar1_free_size;
    static int              m_default_device;

    const ucs_memory_type_t m_mem_type;
    void * const            m_ptr;
    const size_t            m_size;
    const bool              m_async;
};


class scoped_async_cuda_buffer {
public:
    explicit scoped_async_cuda_buffer(size_t size) :
        m_ptr(mem_buffer::allocate(size, UCS_MEMORY_TYPE_CUDA,
                                   mem_buffer::alloc_mode::ASYNC))
    {
    }

    ~scoped_async_cuda_buffer()
    {
        mem_buffer::release(m_ptr, UCS_MEMORY_TYPE_CUDA,
                            mem_buffer::alloc_mode::ASYNC);
    }

    void *ptr() const
    {
        return m_ptr;
    }

private:
    void *m_ptr;
};


/**
 * Restores the CUDA device that was current at construction, also when the
 * scope is left early by a failed assertion or a skip.
 */
class scoped_cuda_device {
public:
    /* Save the current device, and switch to @a device unless it is -1 */
    explicit scoped_cuda_device(int device = -1);

    ~scoped_cuda_device();

    /* Non-copyable, non-moveable */
    scoped_cuda_device(const scoped_cuda_device&) = delete;
    scoped_cuda_device &operator=(const scoped_cuda_device&) = delete;

private:
    int m_saved_device;
};


#endif
