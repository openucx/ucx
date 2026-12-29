/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef CUDA_UCT_TEST_GDA_KERNELS_H_
#define CUDA_UCT_TEST_GDA_KERNELS_H_

#include <ucs/sys/device_code.h>
#include <ucs/type/status.h>

namespace ucx_cuda {

ucs_status_t launch_gda_reserve_wqe(ucs_device_level_t level,
                                    unsigned num_threads, unsigned &num_errors);
ucs_status_t launch_gda_grid_unsupported(unsigned &num_errors);

} // namespace ucx_cuda

#endif
