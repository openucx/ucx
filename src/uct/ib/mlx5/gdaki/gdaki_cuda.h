/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_CUDA_H
#define UCT_GDAKI_CUDA_H

#include <uct/cuda/base/cuda_mem.h>
#include <uct/ib/base/ib_md.h>

#include <cuda.h>

#define UCT_GDAKI_CUDA_REG_FLAGS \
    (CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP | \
     CU_MEMHOSTREGISTER_IOMEMORY)


enum {
    UCT_GDAKI_SUPPORTED   = UCS_BIT(0),
    UCT_GDAKI_DMABUF_UMEM = UCS_BIT(1)
};


ucs_status_t uct_gdaki_cuda_mem_alloc(size_t size, size_t *granularity_p,
                                      uct_cuda_mem_t *cuda_mem);


uint32_t uct_gdaki_get_driver_features(const uct_ib_md_t *md);

#endif /* UCT_GDAKI_CUDA_H */
