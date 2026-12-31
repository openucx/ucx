/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "test_kernels.h"
#include "test_kernels_uct.h"

#include <uct/api/device/uct_device_impl.h>
#include <common/cuda.h>


namespace ucx_cuda {

struct uct_put_result {
    ucs_status_t status[2];
};

template<uct_device_ep_sharing_mode_t sharing_mode>
static __global__ void
uct_put_kernel(uct_device_ep_h ep, const uct_device_mem_elem_t *src_elem,
               const uct_device_mem_elem_t *mem_elem, const void *va,
               uint64_t rva, size_t length, unsigned num_ops,
               uct_put_result *result)
{
    constexpr unsigned warp_size = UCS_DEVICE_NUM_THREADS_IN_WARP;
    const bool stress         = (sharing_mode == UCT_DEVICE_EP_SHARING_CTA) &&
                                (num_ops > 1);
    const unsigned producer   = stress ? threadIdx.x / warp_size : 0;
    const unsigned iterations = stress ? num_ops : 1;
    const size_t offset       = producer * length;
    uct_device_completion_t comp;
    ucs_status_t status;

    /* The CTA stress case uses one producer per warp. */
    if (stress && ((threadIdx.x % warp_size) != 0)) {
        return;
    }

    for (unsigned i = 0; i < iterations; ++i) {
        const bool last      = (i == iterations - 1);
        const uint64_t flags = last ? UCT_DEVICE_FLAG_NODELAY : 0;
        auto *completion     = last ? &comp : nullptr;
        const auto start     = stress ? clock64() : 0;

        do {
            status = uct_device_ep_put<UCS_DEVICE_LEVEL_THREAD, sharing_mode>(
                    ep, src_elem, mem_elem, UCS_PTR_BYTE_OFFSET(va, offset),
                    rva + offset, length, 0, flags, completion);
        } while (stress && (status == UCS_ERR_NO_RESOURCE) &&
                 (clock64() - start < 1000000000ull));
        if (status != UCS_INPROGRESS) {
            result->status[producer] = status;
            return;
        }
    }

    while ((status = uct_device_ep_check_completion<UCS_DEVICE_LEVEL_THREAD>(
                    ep, &comp)) == UCS_INPROGRESS) {
        uct_device_ep_progress<UCS_DEVICE_LEVEL_THREAD>(ep);
    }
    result->status[producer] = status;
}

ucs_status_t
launch_uct_put(uct_device_ep_h ep, const uct_device_mem_elem_t *src_elem,
               const uct_device_mem_elem_t *mem_elem, const void *va,
               uint64_t rva, size_t length, bool cta_sharing, unsigned num_ops)
{
    const unsigned producers = (cta_sharing && (num_ops > 1)) ? 2 : 1;
    device_result_ptr<uct_put_result> result(
            uct_put_result{{UCS_ERR_NOT_IMPLEMENTED, UCS_ERR_NOT_IMPLEMENTED}});

    if (cta_sharing) {
        const unsigned threads = (producers == 1) ?
                                         1 :
                                         2 * UCS_DEVICE_NUM_THREADS_IN_WARP;
        uct_put_kernel<UCT_DEVICE_EP_SHARING_CTA>
                <<<1, threads>>>(ep, src_elem, mem_elem, va, rva,
                                 length / producers, num_ops,
                                 result.device_ptr());
    } else {
        uct_put_kernel<UCT_DEVICE_EP_SHARING_DEFAULT>
                <<<1, 1>>>(ep, src_elem, mem_elem, va, rva, length, 1,
                           result.device_ptr());
    }

    const ucs_status_t status = synchronize();
    if (cta_sharing && (status != UCS_OK)) {
        return status;
    }

    for (unsigned i = 0; i < producers; ++i) {
        if ((*result).status[i] != UCS_OK) {
            return (*result).status[i];
        }
    }
    return UCS_OK;
}

static __global__ void
uct_atomic_kernel(uct_device_ep_h ep, uct_device_mem_elem_t *mem_elem,
                  uint64_t rva, uint64_t add, ucs_status_t *status_p)
{
    uct_device_completion_t comp;

    ucs_status_t status = uct_device_ep_atomic_add<UCS_DEVICE_LEVEL_THREAD>(
            ep, mem_elem, add, rva, 0, UCT_DEVICE_FLAG_NODELAY, &comp);
    if (status != UCS_INPROGRESS) {
        *status_p = status;
        return;
    }

    while ((status = uct_device_ep_check_completion<UCS_DEVICE_LEVEL_THREAD>(
                    ep, &comp)) == UCS_INPROGRESS) {
        uct_device_ep_progress<UCS_DEVICE_LEVEL_THREAD>(ep);
    }
    *status_p = status;
}

/**
 * Atomic operation.
 */
ucs_status_t launch_uct_atomic(uct_device_ep_h ep,
                               uct_device_mem_elem_t *mem_elem, uint64_t rva,
                               uint64_t add)
{
    device_result_ptr<ucs_status_t> status = UCS_ERR_NOT_IMPLEMENTED;

    uct_atomic_kernel<<<1, 1>>>(ep, mem_elem, rva, add, status.device_ptr());
    synchronize();
    return *status;
}

/**
 * Post several atomic operations, then flush the endpoint and verify
 * everything completed. Reuses cuda_uct's parameterized flush kernel at
 * thread level with a single thread/block, instead of duplicating it here.
 */
ucs_status_t launch_uct_flush(uct_device_ep_h ep,
                              uct_device_mem_elem_t *mem_elem, uint64_t rva,
                              uint64_t add, unsigned num_ops)
{
    return cuda_uct::launch_uct_flush(ep, mem_elem, rva, add, num_ops,
                                      UCS_DEVICE_LEVEL_THREAD, 1, 1);
}

} // namespace ucx_cuda
