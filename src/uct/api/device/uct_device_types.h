/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 * 
 * See file LICENSE for terms.
 */

#ifndef UCT_DEVICE_TYPES_H
#define UCT_DEVICE_TYPES_H

#include <ucs/type/status.h>
#include <uct/api/uct_def.h>
#include <stdint.h>


/**
 * @defgroup UCT_DEVICE Device API
 * @ingroup UCT_API
 * * This section describes UCT Device API.
 * @{
 * @}
 */


/**
 * @brief Device memory element for CUDA IPC.
 */
typedef struct {
    ptrdiff_t mapped_offset;
} uct_cuda_ipc_md_device_mem_element_t;


/**
 * @brief Completion object for device CUDA IPC operations.
 */
typedef struct {
} uct_cuda_ipc_completion_t;


/**
 * @brief Device memory element for ROCm IPC.
 */
typedef struct {
    ptrdiff_t mapped_offset;
} uct_rocm_ipc_device_mem_element_t;


/**
 * @brief Completion object for device ROCm IPC operations.
 */
typedef struct {
} uct_rocm_ipc_completion_t;


/**
 * @brief Device memory element for GDAKI.
 */
typedef struct uct_ib_md_device_mem_element {
    uint32_t lkey;
    uint32_t rkey;
} uct_ib_md_device_mem_element_t;


/**
 * @brief Specify modifier flags for device sending functions.
 */
typedef enum {
    UCT_DEVICE_FLAG_NODELAY = UCS_BIT(0), /**< Complete before return. */
    UCT_DEVICE_FLAG_PUSH    = UCS_BIT(1), /**< Push operations posted
                                               without NODELAY */
} uct_device_flags_t;


/**
 * @ingroup UCT_DEVICE
 * @brief Scope of concurrent submissions to a device endpoint channel.
 *
 * Use the same mode for operations that submit concurrently to a shared
 * queue, including flush. In CTA mode all such callers must be in the same
 * thread block. Transports without configurable sharing use their usual
 * synchronization.
 */
typedef enum {
    UCT_DEVICE_EP_SHARING_DEFAULT, /**< Use the transport's default mode. */
    UCT_DEVICE_EP_SHARING_CTA,     /**< Share within one thread block. */
    UCT_DEVICE_EP_SHARING_GPU      /**< Share across thread blocks on a GPU. */
} uct_device_ep_sharing_mode_t;


/* Device transport id (for internal use) */
typedef enum {
    UCT_DEVICE_TL_RC_MLX5_GDA,
    UCT_DEVICE_TL_CUDA_IPC,
    UCT_DEVICE_TL_D2P,
    UCT_DEVICE_TL_ROCM_IPC,
    UCT_DEVICE_TL_LAST
} uct_device_tl_id_t;


/* Base class for all device endpoints */
typedef struct uct_device_ep {
    uint8_t uct_tl_id; /* Defined in uct_device_tl_id_t */
} uct_device_ep_t;


/* Completion object for device operations */
typedef union uct_device_completion uct_device_completion_t;


/* Union structure of all device memory elements types */
union uct_device_mem_elem {
    uct_ib_md_device_mem_element_t       ib_md_mem_element;
    uct_cuda_ipc_md_device_mem_element_t cuda_ipc_md_mem_element;
    uct_rocm_ipc_device_mem_element_t    rocm_ipc_mem_element;
};


struct uct_device_local_mem_elem {
    void                  *addr;
    uct_device_mem_elem_t tl[0];
};


struct uct_device_remote_tl_elem {
    uct_device_ep_h       ep;
    uct_device_mem_elem_t uct;
};

struct uct_device_remote_mem_elem {
    uint64_t                    addr;
    uct_device_remote_tl_elem_t tl[0];
};

#endif
