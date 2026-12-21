/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_DEVICE_TYPES_H
#define UCP_DEVICE_TYPES_H

#include <uct/api/device/uct_device_types.h>
#include <uct/api/uct_def.h>
#include <uct/api/uct.h>
#include <ucs/sys/device_code.h>


#define UCP_DEVICE_MEM_LIST_VERSION_V1        2
#define UCP_DEVICE_REMOTE_MEM_LIST_VERSION_V2 3


typedef struct {
    uint64_t                    addr;
    uct_device_remote_tl_elem_t tl;
} ucp_device_remote_mem_elem_t;


/**
 * @ingroup UCP_DEVICE
 * @brief Descriptor list handle for remote memory stored on GPU memory.
 *
 * This handle is obtained and managed with functions called on host. It can be
 * used repeatedly from GPU code to perform memory transfers.
 *
 * The handle and most of its content is stored on GPU memory, with the intent
 * to be as memory-local as possible.
 */
typedef struct ucp_device_remote_mem_list {
    /**
     * Structure version. Allow runtime ABI compatibility checks between host
     * and device code.
     */
    uint16_t                     version;

    /**
     * Number of lanes in each memory descriptor.
     */
    uint16_t                     num_lanes;

    /**
     * Number of entries in the memory descriptors array @a elems.
     */
    uint32_t                     length;

    /**
     * Fixed-size memory elements in lane-major order.
     */
    ucp_device_remote_mem_elem_t mem_elements[0];
} ucp_device_remote_mem_list_t;


UCS_F_HOST_DEVICE ucp_device_remote_mem_elem_t *
ucp_device_get_remote_mem_elem(ucp_device_remote_mem_list_t *mem_list,
                               size_t index, size_t lane)
{
    return &mem_list->mem_elements[lane * mem_list->length + index];
}


/**
 * @ingroup UCP_DEVICE
 * @brief Descriptor list handle for local memory stored on GPU memory.
 *
 * This handle is obtained and managed with functions called on host. It can be
 * used repeatedly from GPU code to perform memory transfers.
 *
 * The handle and most of its content is stored on GPU memory, with the intent
 * to be as memory-local as possible.
 */
typedef struct ucp_device_local_mem_list {
    /**
     * Structure version. Allow runtime ABI compatibility checks between host
     * and device code.
     */
    uint16_t                    version;

    /**
     * Number of lanes in each memory descriptor.
     */
    uint16_t                    num_lanes;

    /**
     * Number of entries in the memory descriptors array @a elems.
     */
    uint32_t                    length;

    uct_device_local_mem_elem_t mem_elements[0];
} ucp_device_local_mem_list_t;

#endif /* UCP_DEVICE_TYPES_H */
