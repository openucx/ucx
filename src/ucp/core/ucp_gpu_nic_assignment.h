/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_GPU_NIC_ASSIGNMENT_H_
#define UCP_GPU_NIC_ASSIGNMENT_H_

#include "ucp_types.h"

#include <ucs/datastruct/static_bitmap.h>
#include <ucs/sys/topo/base/topo_groups.h>

#include <stddef.h>
#include <stdint.h>

BEGIN_C_DECLS


#define UCP_GPU_NIC_BITMAP_INDEX_INVALID UCS_SYS_DEVICE_ID_COUNT
#define UCP_GPU_NIC_BACKUP_NUM_TIERS      3


typedef struct {
    /* Exclusive end rank of each tier, starting with the primary. */
    uint8_t tier_end[UCP_GPU_NIC_BACKUP_NUM_TIERS];
    uint8_t rank_by_sys_dev[];
} ucp_gpu_nic_backup_order_t;


struct ucp_gpu_nic_assignment {
    /* NIC sys_dev bitmaps referenced by bitmap_idx_by_gpu_sys_dev. */
    ucs_sys_device_bitmap_t      *nic_sys_dev_bitmaps;

    /* Number of entries in nic_sys_dev_bitmaps. */
    size_t                       num_bitmaps;

    /* Maps each GPU sys_dev to a nic_sys_dev_bitmaps index, or INVALID. */
    uint8_t bitmap_idx_by_gpu_sys_dev[UCS_SYS_DEVICE_ID_COUNT];

    /* Optional backup order, indexed by the same GPU indices as the bitmaps. */
    uint8_t  *backup_orders;
    unsigned backup_num_sys_devs;
};


/**
 * Check whether the host is Vera Rubin: a Vera CPU and at least one GPU, all
 * of them Rubin GPUs.
 *
 * @return Nonzero if the host is Vera Rubin, or zero otherwise.
 */
int ucp_gpu_nic_assignment_is_vera_rubin(void);


/**
 * Build GPU-to-NIC assignments from topology groups.
 *
 * @note The groups must be disjoint: each sys_dev may appear in at most one
 *       topology group.
 *
 * @param [in]  groups        Topology groups to build assignments from.
 * @param [in]  mode          Assignment mode: flip, round-robin or shared.
 * @param [out] assignment_p  Completed assignment. Updated only on success.
 *
 * @return UCS_OK on success, or an error status if assignment construction
 *         failed.
 */
ucs_status_t
ucp_gpu_nic_assignment_build(const ucs_topo_groups_t *groups,
                             ucp_gpu_nic_assignment_mode_t mode,
                             ucp_gpu_nic_assignment_t *assignment_p);


/** Build the optional per-GPU NIC orders using the existing topology groups. */
ucs_status_t ucp_gpu_nic_backup_init(ucp_gpu_nic_assignment_t *assignment,
                                      const ucs_topo_groups_t *groups);


/** Look up a GPU's precomputed NIC order, or NULL if it has no order. */
const ucp_gpu_nic_backup_order_t *
ucp_gpu_nic_backup_lookup(const ucp_gpu_nic_assignment_t *assignment,
                           ucs_sys_device_t gpu_sys_dev);


/**
 * Look up the NIC system-device bitmap assigned to a GPU system device.
 *
 * @param [in] assignment  GPU-to-NIC assignment.
 * @param [in] gpu_sys_dev GPU system device to look up.
 *
 * @return Assigned NIC system-device bitmap. The bitmap is empty if the GPU
 *         has no assigned NICs. Returns NULL if @a gpu_sys_dev is unknown or
 *         is not represented in the assignment.
 */
const ucs_sys_device_bitmap_t *
ucp_gpu_nic_assignment_lookup(const ucp_gpu_nic_assignment_t *assignment,
                              ucs_sys_device_t gpu_sys_dev);


/**
 * Test whether a network system device is present in a GPU assignment bitmap.
 *
 * @param [in] bitmap       Valid GPU-to-NIC assignment bitmap.
 * @param [in] net_sys_dev  Network system device to test.
 *
 * @return Nonzero if @a net_sys_dev is present in @a bitmap, or zero if the
 *         system device is unknown or the bit is not set.
 */
int ucp_gpu_nic_bitmap_get(const ucs_sys_device_bitmap_t *bitmap,
                           ucs_sys_device_t net_sys_dev);


/**
 * Release an assignment returned by @ref ucp_gpu_nic_assignment_build.
 *
 * @param [in] assignment  Assignment to release.
 */
void ucp_gpu_nic_assignment_release(ucp_gpu_nic_assignment_t *assignment);


END_C_DECLS

#endif
