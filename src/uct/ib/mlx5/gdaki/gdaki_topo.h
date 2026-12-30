/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_GDAKI_TOPO_H
#define UCT_GDAKI_TOPO_H

#include <uct/base/uct_iface.h>
#include <uct/ib/base/ib_md.h>

#define UCT_DEVICE_CUDA_NAME     "cuda"
#define UCT_DEVICE_CUDA_NAME_LEN 4


ucs_status_t
uct_gdaki_fill_cuda_tl_devices(const uct_ib_md_t *ib_md,
                               uct_tl_device_resource_t **tl_devices_p,
                               unsigned *num_tl_devices_p);

#endif /* UCT_GDAKI_TOPO_H */
