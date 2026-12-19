/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "test_gda_kernels.h"
#include <uct/api/device/uct_device_impl.h>
#include <common/cuda.h>

namespace ucx_cuda {

template<ucs_device_level_t level>
static __global__ void gda_reserve_wqe_kernel(unsigned *errors_p)
{
    /* One queue per cooperative group; WARP uses exactly one full warp. */
    constexpr size_t storage_size = sizeof(uct_rc_gdaki_dev_ep_t) +
                                    sizeof(uct_rc_gdaki_dev_qp_t);
    __shared__ uint64_t storage[(storage_size + sizeof(uint64_t) - 1) /
                                 sizeof(uint64_t)];
    auto *ep            = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(storage);
    const uint64_t base = UCS_BIT(32);
    const bool is_leader =
            cooperative_groups::this_thread_block().thread_rank() == 0;
    unsigned lane_id, num_lanes;

    uct_dev_exec_init<level>(lane_id, num_lanes);

    if (is_leader) {
        ep->qps[0]               = {};
        ep->qps[0].sq_rsvd_index = base;
        ep->sq_wqe_num           = 2;
        memset(ep->qps[0].cq_buff, 0xff, sizeof(ep->qps[0].cq_buff));
    }

    __syncthreads();

    /* The driver's initial CQE counter (0xffff) represents base - 1.
     * Two queue entries allow base and base + 1, then no resource. */
    for (unsigned i = 0; i < 3; ++i) {
        uint64_t expected = (i < 2) ? base + i : UCT_RC_GDA_RESV_WQE_NO_RESOURCE;
        uint64_t wqe_base = ~expected;
        unsigned errors;

        uct_rc_mlx5_gda_reserv_wqe<level>(ep, 0, 1, lane_id, wqe_base);
        errors = __syncthreads_count(wqe_base != expected);
        if (is_leader) {
            *errors_p += errors;
        }
    }

    if (is_leader) {
        *errors_p += ep->qps[0].sq_rsvd_index != base + 2;
    }
}

ucs_status_t launch_gda_reserve_wqe(ucs_device_level_t level,
                                    unsigned num_threads, unsigned &num_errors)
{
    device_result_ptr<unsigned> errors = 0;
    ucs_status_t status;

    switch (level) {
    case UCS_DEVICE_LEVEL_THREAD:
        gda_reserve_wqe_kernel<UCS_DEVICE_LEVEL_THREAD>
                <<<1, 1>>>(errors.device_ptr());
        break;
    case UCS_DEVICE_LEVEL_WARP:
        gda_reserve_wqe_kernel<UCS_DEVICE_LEVEL_WARP>
                <<<1, num_threads>>>(errors.device_ptr());
        break;
    case UCS_DEVICE_LEVEL_BLOCK:
        gda_reserve_wqe_kernel<UCS_DEVICE_LEVEL_BLOCK>
                <<<1, num_threads>>>(errors.device_ptr());
        /* Multiple rows and planes must still share a single reservation. */
        gda_reserve_wqe_kernel<UCS_DEVICE_LEVEL_BLOCK>
                <<<1, dim3(num_threads, 2, 2)>>>(errors.device_ptr());
        break;
    default:
        return UCS_ERR_UNSUPPORTED;
    }
    status = synchronize();
    if (status != UCS_OK) {
        return status;
    }

    num_errors = *errors;
    return UCS_OK;
}

static __global__ void gda_grid_unsupported_kernel(ucs_status_t *statuses)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned size  = gridDim.x * blockDim.x;

    /* Unsupported levels must not access endpoint or completion state. */
    statuses[index] =
            uct_rc_mlx5_gda_ep_single<UCS_DEVICE_LEVEL_GRID>(
                    nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, nullptr,
                    MLX5_OPCODE_RDMA_WRITE, false, 0);
    statuses[size + index] =
            uct_ib_d2p_post_desc<UCS_DEVICE_LEVEL_GRID>(
                    nullptr, 0, 0, 0, 0, 0, 0, 0, 0, 0, nullptr);
    statuses[2 * size + index] =
            uct_rc_mlx5_gda_ep_flush<UCS_DEVICE_LEVEL_GRID>(nullptr, 0, 0);
}

ucs_status_t launch_gda_grid_unsupported(unsigned &num_errors)
{
    constexpr unsigned num_blocks  = 2;
    constexpr unsigned num_threads = 33;
    std::vector<ucs_status_t> statuses(3 * num_blocks * num_threads,
                                      UCS_INPROGRESS);
    auto device_statuses = make_device_vector(statuses);
    ucs_status_t status;

    gda_grid_unsupported_kernel<<<num_blocks, num_threads>>>(
            device_statuses.ptr());
    status = synchronize();
    if (status != UCS_OK) {
        return status;
    }

    if (cudaMemcpy(statuses.data(), device_statuses.ptr(),
                   statuses.size() * sizeof(statuses[0]),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        return UCS_ERR_IO_ERROR;
    }

    num_errors = 0;
    for (auto result : statuses) {
        num_errors += result != UCS_ERR_UNSUPPORTED;
    }
    return UCS_OK;
}

} // namespace ucx_cuda
