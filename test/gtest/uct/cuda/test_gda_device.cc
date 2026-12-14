/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <common/test.h>
#include <common/mem_buffer.h>
#include "test_gda_kernels.h"

class test_gda_device : public ucs::test {
};

UCS_TEST_SKIP_COND_F(test_gda_device, reserve_wqe_block,
                     !mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA))
{
    scoped_cuda_device device_guard;
    for (unsigned num_threads : {32u, 33u, 128u}) {
        unsigned errors = 0;
        ASSERT_UCS_OK(ucx_cuda::launch_gda_reserve_wqe(
                UCS_DEVICE_LEVEL_BLOCK, num_threads, errors));
        EXPECT_EQ(0u, errors) << "BLOCK threads=" << num_threads;
    }
}

UCS_TEST_SKIP_COND_F(test_gda_device, reserve_wqe_warp,
                     !mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA))
{
    scoped_cuda_device device_guard;
    unsigned errors = 0;
    ASSERT_UCS_OK(ucx_cuda::launch_gda_reserve_wqe(
            UCS_DEVICE_LEVEL_WARP, UCS_DEVICE_NUM_THREADS_IN_WARP, errors));
    EXPECT_EQ(0u, errors);
}

UCS_TEST_SKIP_COND_F(test_gda_device, reserve_wqe_thread,
                     !mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA))
{
    scoped_cuda_device device_guard;
    unsigned errors = 0;
    ASSERT_UCS_OK(ucx_cuda::launch_gda_reserve_wqe(
            UCS_DEVICE_LEVEL_THREAD, 1, errors));
    EXPECT_EQ(0u, errors);
}

UCS_TEST_SKIP_COND_F(test_gda_device, grid_unsupported,
                     !mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA))
{
    scoped_cuda_device device_guard;
    unsigned errors = 0;
    ASSERT_UCS_OK(ucx_cuda::launch_gda_grid_unsupported(errors));
    EXPECT_EQ(0u, errors);
}
