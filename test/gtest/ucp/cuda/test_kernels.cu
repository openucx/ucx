/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "test_kernels.h"

#include <ucp/api/device/ucp_device_impl.h>
#include <ucs/debug/log.h>
#include <common/cuda.h>
#include <cuda.h>


UCS_F_DEVICE ucs_status_t
ucp_test_put_with_notif(const test_ucp_device_kernel_params_t &params)
{
    const auto &batch = params.notif;
    uint32_t notif;
    ucs_status_t status;

    /* Test send rejection without first polling a disabled receiver. */
    if (batch.recv_list == nullptr) {
        return ucp_device_put_with_notif(params.local_mem_list, 0, 0,
                                         params.remote_mem_list, 0, 0,
                                         sizeof(uint64_t), 0, 0,
                                         UCP_DEVICE_FLAG_NODELAY, nullptr);
    }

    /* At wraparound the first slot still contains the previous lap's CQE. */
    status = ucp_device_read_notif(batch.recv_list, 0, 0, batch.first, &notif);
    if (status != UCS_INPROGRESS) {
        ucs_device_error("expected empty CQ at index %u, status %d",
                         batch.first, status);
        return (status == UCS_OK) ? UCS_ERR_IO_ERROR : status;
    }

    for (unsigned index = batch.first; index < batch.end; ++index) {
        size_t offset = index * sizeof(uint64_t);
        status = ucp_device_put_with_notif(params.local_mem_list, 0, offset,
                                           params.remote_mem_list, 0, offset,
                                           sizeof(uint64_t), batch.base + index,
                                           0, UCP_DEVICE_FLAG_NODELAY, nullptr);
        if (UCS_STATUS_IS_ERR(status)) {
            return status;
        }
    }

    for (unsigned index = batch.first; index < batch.read_end; ++index) {
        const unsigned long long start = clock64();
        do {
            status = ucp_device_read_notif(batch.recv_list, 0, 0, index,
                                           &notif);
        } while ((status == UCS_INPROGRESS) &&
                 (clock64() - start < 1000000000ull));
        if (status != UCS_OK) {
            ucs_device_error("read failed at index %u, status %d", index,
                             status);
            return (status == UCS_INPROGRESS) ? UCS_ERR_TIMED_OUT : status;
        }

        const uint64_t payload = batch.dst[index];
        if ((notif != batch.base + index) || (payload != batch.src[index])) {
            ucs_device_error("index %u: notif %#x, payload %#llx", index, notif,
                             (unsigned long long)payload);
            return UCS_ERR_IO_ERROR;
        }
    }
    return UCS_OK;
}

template<ucs_device_level_t level>
ucs_status_t UCS_F_DEVICE
ucp_test_kernel_do_operation(const test_ucp_device_kernel_params_t &params,
                             uint64_t flags, ucp_device_request_t *req_ptr)
{
    ucs_status_t status;
    unsigned channel_id;

    if (level == UCS_DEVICE_LEVEL_THREAD) {
        channel_id = threadIdx.x % params.num_channels;
    } else if (level == UCS_DEVICE_LEVEL_WARP) {
        channel_id = (threadIdx.x / UCS_DEVICE_NUM_THREADS_IN_WARP) %
                     params.num_channels;
    }

    switch (params.operation) {
    case TEST_UCP_DEVICE_KERNEL_PUT:
        status = ucp_device_put<level>(params.local_mem_list,
                                       params.put.mem_list_index, 0,
                                       params.remote_mem_list,
                                       params.put.remote_mem_list_index, 0,
                                       params.put.length, channel_id, flags,
                                       req_ptr);
        break;
    case TEST_UCP_DEVICE_KERNEL_GET:
        status = ucp_device_get<level>(params.local_mem_list,
                                       params.put.mem_list_index, 0,
                                       params.remote_mem_list,
                                       params.put.remote_mem_list_index, 0,
                                       params.put.length, channel_id, flags,
                                       req_ptr);
        break;
    case TEST_UCP_DEVICE_KERNEL_PUT_WITH_NOTIF:
        return ucp_test_put_with_notif(params);
    case TEST_UCP_DEVICE_KERNEL_COUNTER_INC:
        status = ucp_device_counter_inc<level>(
                params.counter_inc.inc_value,
                params.remote_mem_list, params.counter_inc.mem_list_index,
                params.counter_inc.remote_offset,
                0, flags, req_ptr);
        break;
    case TEST_UCP_DEVICE_KERNEL_COUNTER_WRITE:
        ucp_device_counter_write(params.local_counter.address,
                                 params.local_counter.value);
        /* req_ptr is not used in this case */
        return UCS_OK;
    case TEST_UCP_DEVICE_KERNEL_COUNTER_READ:
        uint64_t value = ucp_device_counter_read(params.local_counter.address);
        if (value != params.local_counter.value) {
            ucs_device_error("counter value mismatch: expected %lu, got %lu",
                             params.local_counter.value, value);
            return UCS_ERR_IO_ERROR;
        }
        /* req_ptr is not used in this case */
        return UCS_OK;
    }

    if (UCS_STATUS_IS_ERR(status)) {
        return status;
    }

    if (!(flags & UCP_DEVICE_FLAG_NODELAY) || (req_ptr == nullptr)) {
        return UCS_OK;
    }

    do {
        status = ucp_device_progress_req<level>(req_ptr);
    } while (status == UCS_INPROGRESS);
    return status;
}

template<ucs_device_level_t level> class device_request {
public:
    static constexpr size_t MAX_THREADS = 256;

    __device__ device_request(ucp_device_request_t *shared_reqs) :
        m_ptr(&shared_reqs[threadIdx.x / threads_per_req()])
    {
    }

    __device__ static constexpr size_t num_shared_reqs()
    {
        return MAX_THREADS / threads_per_req();
    }

    __device__ ucp_device_request_t *ptr() const
    {
        return m_ptr;
    }

private:
    __device__ static constexpr size_t threads_per_req()
    {
        switch (level) {
        case UCS_DEVICE_LEVEL_THREAD:
            return 1;
        case UCS_DEVICE_LEVEL_WARP:
            return UCS_DEVICE_NUM_THREADS_IN_WARP;
        default:
            return MAX_THREADS;
        }
    }

    ucp_device_request_t *m_ptr;
};

template<ucs_device_level_t level>
UCS_F_DEVICE void
ucp_test_kernel_job(const test_ucp_device_kernel_params_t &params,
                    test_ucp_device_kernel_result_t *result_ptr)
{
    ucs_status_t &status = result_ptr->status;

    if (blockDim.x > device_request<level>::MAX_THREADS) {
        ucs_device_error("blockDim.x > MAX_THREADS");
        status = UCS_ERR_INVALID_PARAM;
        return;
    }

    __shared__ ucp_device_request_t
            shared_reqs[device_request<level>::num_shared_reqs()];
    device_request<level> req(shared_reqs);

    ucp_device_request_t *req_ptr = params.with_request ? req.ptr() : nullptr;
    uint64_t flags    = params.with_no_delay ? UCP_DEVICE_FLAG_NODELAY : 0;
    size_t loop_iters = params.use_flush ? params.num_iters :
                                           params.num_iters - 1;

    for (size_t i = 0; i < loop_iters; i++) {
        status = ucp_test_kernel_do_operation<level>(params, flags, req_ptr);
        if (status != UCS_OK) {
            return;
        }
    }

    if (params.use_flush) {
        uint64_t flush_flags = params.with_no_delay ? 0 : UCP_DEVICE_FLAG_PUSH;
        status = ucp_device_flush<level>(params.remote_mem_list, 0,
                                         flush_flags);
    } else {
        // Last iteration must use no-delay flag, to force execution
        status = ucp_test_kernel_do_operation<level>(params,
                                                     UCP_DEVICE_FLAG_NODELAY,
                                                     req.ptr());
    }
}

template<ucs_device_level_t level>
static __global__ void
ucp_test_kernel(const test_ucp_device_kernel_params_t params,
                test_ucp_device_kernel_result_t *result_ptr)
{
    ucp_test_kernel_job<level>(params, result_ptr);
    /* Execute fence on any return, to ensure result is visible to the host */
    __threadfence_system();
}

static ucs_status_t check_warp_size()
{
    CUdevice cuda_device;
    CUresult result;
    int warp_size;

    result = cuCtxGetDevice(&cuda_device);
    if (result != CUDA_SUCCESS) {
        ucs_error("cuCtxGetDevice failed: %d", result);
        return UCS_ERR_NO_DEVICE;
    }

    result = cuDeviceGetAttribute(&warp_size, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
                                  cuda_device);
    if (result != CUDA_SUCCESS) {
        ucs_error("cuDeviceGetAttribute failed: %d", result);
        return UCS_ERR_IO_ERROR;
    }

    if (UCS_DEVICE_NUM_THREADS_IN_WARP != warp_size) {
        ucs_error("Warp size mismatch: expected %d, got %d",
                  UCS_DEVICE_NUM_THREADS_IN_WARP, warp_size);
        return UCS_ERR_INVALID_PARAM;
    }

    return UCS_OK;
}

/**
 * Basic single element put operation.
 */
test_ucp_device_kernel_result_t
launch_test_ucp_device_kernel(const test_ucp_device_kernel_params_t &params)
{
    ucs_status_t check_status;

    check_status = check_warp_size();
    if (check_status != UCS_OK) {
        return {check_status};
    }

    ucx_cuda::device_result_ptr<test_ucp_device_kernel_result_t> result;
    result->status         = UCS_ERR_NOT_IMPLEMENTED;

    switch (params.level) {
    case UCS_DEVICE_LEVEL_THREAD:
        ucp_test_kernel<UCS_DEVICE_LEVEL_THREAD>
                <<<params.num_blocks, params.num_threads>>>(
                        params, result.device_ptr());
        break;
    case UCS_DEVICE_LEVEL_WARP:
        ucp_test_kernel<UCS_DEVICE_LEVEL_WARP>
                <<<params.num_blocks, params.num_threads>>>(
                        params, result.device_ptr());
        break;
    default:
        return {UCS_ERR_INVALID_PARAM};
    }

    ucs_status_t sync_status = ucx_cuda::synchronize();
    if (sync_status != UCS_OK) {
        return {sync_status};
    }

    return *result;
}
