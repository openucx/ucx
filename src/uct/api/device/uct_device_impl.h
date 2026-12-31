/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_DEVICE_IMPL_H
#define UCT_DEVICE_IMPL_H

#include "uct_device_types.h"

#include <uct/api/uct_def.h>
#include <ucs/sys/device_code.h>

#if (defined(HAVE_CUDA) || \
     (!defined(HAVE_CONFIG_H) && __has_include(<uct/cuda/cuda_ipc/cuda_ipc.cuh>) && __has_include(<cuda/atomic>)))
#include <uct/cuda/cuda_ipc/cuda_ipc.cuh>
#define UCT_CUDA_IPC_SUPPORTED 1
#else
#define UCT_CUDA_IPC_SUPPORTED 0
#endif

#if (defined(HAVE_ROCM) || \
    (!defined(HAVE_CONFIG_H) && __has_include(<uct/rocm/ipc/rocm_ipc.h>)))
#include <uct/rocm/ipc/rocm_ipc.h>
#define UCT_ROCM_IPC_SUPPORTED 1
#else
#define UCT_ROCM_IPC_SUPPORTED 0
#endif

#if (defined(HAVE_GDA) || \
    (!defined(HAVE_CONFIG_H) && \
     __has_include(<uct/ib/mlx5/gdaki/gdaki.cuh>) && \
     __has_include(<infiniband/mlx5dv.h>)))
#include <uct/ib/mlx5/gdaki/gdaki.cuh>
#define UCT_RC_MLX5_GDA_SUPPORTED 1
#else
#define UCT_RC_MLX5_GDA_SUPPORTED 0
#endif

#if (defined(HAVE_GDA) || \
    (!defined(HAVE_CONFIG_H) && \
     __has_include(<uct/ib/mlx5/gdaki/d2p.cuh>) && \
     __has_include(<infiniband/mlx5dv.h>)))
#include <uct/ib/mlx5/gdaki/d2p.cuh>
#define UCT_D2P_SUPPORTED 1
#else
#define UCT_D2P_SUPPORTED 0
#endif

union uct_device_completion {
#if UCT_RC_MLX5_GDA_SUPPORTED
    uct_rc_gda_completion_t   rc_gda;
#endif
#if UCT_D2P_SUPPORTED
    uct_ib_d2p_completion_t   d2p;
#endif
#if UCT_CUDA_IPC_SUPPORTED
    uct_cuda_ipc_completion_t cuda_ipc;
#endif
#if UCT_ROCM_IPC_SUPPORTED
    uct_rocm_ipc_completion_t rocm_ipc;
#endif
};


#if UCT_RC_MLX5_GDA_SUPPORTED
template<uct_device_ep_sharing_mode_t sharing_mode>
struct uct_device_gdaki_sharing_mode {
    static constexpr doca_gpu_dev_verbs_resource_sharing_mode value =
            (sharing_mode == UCT_DEVICE_EP_SHARING_DEFAULT) ?
                    UCT_RC_GDAKI_RESOURCE_SHARING_MODE :
            (sharing_mode == UCT_DEVICE_EP_SHARING_CTA) ?
                    DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA :
                    DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU;
};
#endif


/**
 * @ingroup UCT_DEVICE
 * @brief Posts one memory put operation.
 *
 * This device routine writes a single memory block from the local address @a address
 * to the remote address @a remote_address using the device endpoint @a device_ep.
 * The local memory element @a src_mem_elem and remote memory element @a mem_elem
 * must be valid and contain the local and remote memory regions to be transferred.
 *
 * User can pass @a comp to track execution and completion status.
 * The @a flags parameter can be used to modify the behavior
 * of the routine.
 *
 * @tparam      sharing_mode    Endpoint sharing mode. See
 *                              @ref uct_device_ep_sharing_mode_t.
 *
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 * @param [in]  src_mem_elem    Local memory element representing the memory to be transferred.
 * @param [in]  mem_elem        Remote memory element representing the memory to be transferred.
 * @param [in]  address         Local virtual address to send data from.
 * @param [in]  remote_address  Remote virtual address to write data to.
 * @param [in]  length          Length in bytes of the data to send.
 * @param [in]  channel_id      Channel ID to use for the transfer.
 * @param [in]  flags           Flags to modify the function behavior.
 * @param [in]  comp            Completion object to track the progress of operation.
 *
 * @return UCS_INPROGRESS     - Operation successfully posted, use @ref
 *                              uct_device_ep_progress and @ref
 *                              uct_device_ep_check_completion to
 *                              check for completion.
 * @return UCS_OK             - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level, uct_device_ep_sharing_mode_t sharing_mode =
                                           UCT_DEVICE_EP_SHARING_DEFAULT>
UCS_F_DEVICE ucs_status_t uct_device_ep_put(
        uct_device_ep_h device_ep, const uct_device_mem_elem_t *src_uct_elem,
        const uct_device_mem_elem_t *mem_elem, const void *address,
        uint64_t remote_address, size_t length, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_put<
                level, uct_device_gdaki_sharing_mode<sharing_mode>::value>(
                device_ep, src_uct_elem, mem_elem, address, remote_address,
                length, channel_id, flags, comp);
    }
#endif
#if UCT_CUDA_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_CUDA_IPC) {
        return uct_cuda_ipc_ep_put<level>(device_ep, mem_elem, address,
                                          remote_address, length, flags, comp);
    }
#endif
#if UCT_D2P_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_D2P) {
        return uct_ib_d2p_ep_put<level>(device_ep, src_uct_elem, mem_elem,
                                        address, remote_address, length,
                                        channel_id, flags, comp);
    }
#endif
#if UCT_ROCM_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_ROCM_IPC) {
        return uct_rocm_ipc_ep_put<level>(device_ep, mem_elem, address,
                                          remote_address, length, flags, comp);
    }
#endif

    return UCS_ERR_UNSUPPORTED;
}


/**
 * @ingroup UCT_DEVICE
 * @brief Posts one memory get operation.
 *
 * This device routine reads a single memory block from the remote address
 * @a remote_address into the local address @a address using the device
 * endpoint @a device_ep. The local memory element @a dst_mem_elem and remote
 * memory element @a src_mem_elem must be valid and contain the local and
 * remote memory regions to be transferred.
 *
 * User can pass @a comp to track execution and completion status. The data is
 * available at @a address only after the operation completes.
 * The @a flags parameter can be used to modify the behavior of the routine.
 *
 * @tparam      sharing_mode    Endpoint sharing mode. See
 *                              @ref uct_device_ep_sharing_mode_t.
 *
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 * @param [in]  dst_mem_elem    Local memory element representing the memory
 *                              to receive the data.
 * @param [in]  src_mem_elem    Remote memory element representing the memory
 *                              to read from.
 * @param [in]  address         Local virtual address to receive data to.
 * @param [in]  remote_address  Remote virtual address to read data from.
 * @param [in]  length          Length in bytes of the data to read.
 * @param [in]  channel_id      Channel ID to use for the transfer.
 * @param [in]  flags           Flags to modify the function behavior.
 * @param [out] comp            Completion object to track the progress of
 *                              operation.
 *
 * @return UCS_INPROGRESS     - Operation successfully posted, use @ref
 *                              uct_device_ep_progress and @ref
 *                              uct_device_ep_check_completion to
 *                              check for completion.
 * @return UCS_OK             - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level, uct_device_ep_sharing_mode_t sharing_mode =
                                           UCT_DEVICE_EP_SHARING_DEFAULT>
UCS_F_DEVICE ucs_status_t uct_device_ep_get(
        uct_device_ep_h device_ep, const uct_device_mem_elem_t *dst_mem_elem,
        const uct_device_mem_elem_t *src_mem_elem, void *address,
        uint64_t remote_address, size_t length, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_get<
                level, uct_device_gdaki_sharing_mode<sharing_mode>::value>(
                device_ep, dst_mem_elem, src_mem_elem, address, remote_address,
                length, channel_id, flags, comp);
    }
#endif
#if UCT_CUDA_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_CUDA_IPC) {
        return uct_cuda_ipc_ep_get<level>(device_ep, src_mem_elem, address,
                                          remote_address, length, flags, comp);
    }
#endif

    return UCS_ERR_UNSUPPORTED;
}


/**
 * @ingroup UCT_DEVICE
 * @brief Posts one memory put operation with a notification.
 *
 * This device routine writes a single memory block from @a address to
 * @a remote_address and produces a remote receive completion carrying
 * @a notif. The local memory element @a src_uct_elem and remote memory
 * element @a mem_elem must describe the transferred memory regions.
 *
 * The remote peer reads @a notif with uct_device_ep_read_notif() on the same
 * channel.
 *
 * The sender must ensure that the number of outstanding notifications
 * per peer and channel does not exceed the receiver's configured limit.
 *
 * @tparam      level           Level of cooperation of the transfer.
 * @tparam      sharing_mode    Endpoint sharing mode. See
 *                              @ref uct_device_ep_sharing_mode_t.
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 * @param [in]  src_uct_elem    Local memory element for the source region.
 * @param [in]  mem_elem        Remote memory element for the destination.
 * @param [in]  address         Local virtual address to send data from.
 * @param [in]  remote_address  Remote virtual address to write data to.
 * @param [in]  length          Length in bytes of the data to send.
 * @param [in]  notif           32-bit notification value in host byte order.
 * @param [in]  channel_id      Channel ID to use for the transfer.
 * @param [in]  flags           Flags to modify the function behavior.
 * @param [out] comp            Optional sender-side completion object.
 *
 * @return UCS_INPROGRESS      - Operation posted. If @a comp is not NULL, use
 *                               uct_device_ep_progress() and
 *                               uct_device_ep_check_completion() to track it.
 * @return UCS_ERR_NO_RESOURCE - No send queue space. Retry the operation.
 * @return UCS_ERR_UNSUPPORTED - The transport does not support notifications.
 */
template<ucs_device_level_t level, uct_device_ep_sharing_mode_t sharing_mode =
                                           UCT_DEVICE_EP_SHARING_DEFAULT>
UCS_F_DEVICE ucs_status_t uct_device_ep_put_with_notif(
        uct_device_ep_h device_ep, const uct_device_mem_elem_t *src_uct_elem,
        const uct_device_mem_elem_t *mem_elem, const void *address,
        uint64_t remote_address, size_t length, uint32_t notif,
        unsigned channel_id, uint64_t flags, uct_device_completion_t *comp)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_put_with_notif<
                level, uct_device_gdaki_sharing_mode<sharing_mode>::value>(
                device_ep, src_uct_elem, mem_elem, address, remote_address,
                length, notif, channel_id, flags, comp);
    }
#endif
    return UCS_ERR_UNSUPPORTED;
}

/**
 * @ingroup UCT_DEVICE
 * @brief Reads a notification at the given index on an endpoint's channel.
 *
 * Notification indices start at zero on each channel of a new endpoint.
 *
 * On UCS_OK, the call performs a system-scope acquire and writes the
 * notification to @a notif. Each reader increments its own notification
 * index by one after a successful read.
 *
 * The receiver must successfully read each notification at least once
 * to make room for new notifications. A notification remains outstanding
 * until all intended readers have finished reading it.
 *
 * On the receiving rc_gda interface, UCX_RC_GDA_MAX_NOTIF_PER_CHANNEL sets the
 * maximum number of outstanding notifications per channel. Values from
 * 2 through 16384 are rounded up to a power of two. The default of 0
 * disables notification reads.
 *
 * @param [in]  device_ep   Device endpoint for the sending peer.
 * @param [in]  channel_id  Channel ID used by the sender.
 * @param [in]  notif_index Absolute notification index on this channel.
 * @param [out] notif       32-bit value in host byte order, written only on
 *                          success.
 *
 * @return UCS_OK              - Notification read successfully.
 * @return UCS_INPROGRESS      - Notification pending. Retry with the same
 *                               @a notif_index.
 * @return UCS_ERR_UNSUPPORTED - Notification reads are disabled or unsupported.
 * @return UCS_ERR_IO_ERROR    - The transport reported an error or an
 *                               unexpected completion.
 */
UCS_F_DEVICE ucs_status_t uct_device_ep_read_notif(uct_device_ep_h device_ep,
                                                   unsigned channel_id,
                                                   uint64_t notif_index,
                                                   uint32_t *notif)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_read_notif(device_ep, channel_id, notif_index,
                                             notif);
    }
#endif
    return UCS_ERR_UNSUPPORTED;
}

/**
 * @ingroup UCT_DEVICE
 * @brief Posts one atomic add operation.
 *
 * This device routine increments a single memory value by @a inc_value using the
 * device endpoint @a device_ep. The memory element @a mem_elem must be valid and
 * contain the remote memory region to be modified.
 *
 * User can pass @a comp to track execution and completion status.
 * The @a flags parameter can be used to modify the behavior
 * of the routine.
 *
 * @tparam      sharing_mode    Endpoint sharing mode. See
 *                              @ref uct_device_ep_sharing_mode_t.
 *
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 * @param [in]  mem_elem        Memory element representing the memory to be modified.
 * @param [in]  inc_value       Value of the remote increment.
 * @param [in]  remote_address  Remote virtual address to write data to.
 * @param [in]  channel_id      Channel ID to use for the transfer.
 * @param [in]  flags           Flags to modify the function behavior.
 * @param [in]  comp            Completion object to track the progress of operation.
 *
 * @return UCS_INPROGRESS      - Operation successfully posted, use @ref
 *                               uct_device_ep_progress and @ref
 *                               uct_device_ep_check_completion to check
 *                               for completion.
 * @return UCS_OK              - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level, uct_device_ep_sharing_mode_t sharing_mode =
                                           UCT_DEVICE_EP_SHARING_DEFAULT>
UCS_F_DEVICE ucs_status_t uct_device_ep_atomic_add(
        uct_device_ep_h device_ep, const uct_device_mem_elem_t *mem_elem,
        uint64_t inc_value, uint64_t remote_address, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_atomic_add<
                level, uct_device_gdaki_sharing_mode<sharing_mode>::value>(
                device_ep, mem_elem, inc_value, remote_address, channel_id,
                flags, comp);
    }
#endif
#if UCT_CUDA_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_CUDA_IPC) {
        return uct_cuda_ipc_ep_atomic_add<level>(device_ep, mem_elem, inc_value,
                                                 remote_address, flags, comp);
    }
#endif
#if UCT_D2P_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_D2P) {
        return uct_ib_d2p_ep_atomic_add<level>(device_ep, mem_elem, inc_value,
                                               remote_address, channel_id,
                                               flags, comp);
    }
#endif
#if UCT_ROCM_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_ROCM_IPC) {
        return uct_rocm_ipc_ep_atomic_add<level>(device_ep, mem_elem, inc_value,
                                                 remote_address, flags, comp);
    }
#endif

    return UCS_ERR_UNSUPPORTED;
}


/**
 * @ingroup UCT_DEVICE
 * @brief Gets a local pointer to remote memory.
 *
 * This device routine returns a local pointer to the remote memory if it is available.
 *
 * @param [in]  device_ep  Device endpoint to be used for the operation.
 * @param [in]  mem_elem   Memory element representing the memory to be accessed.
 * @param [in]  address    Local virtual address to get the pointer from.
 * @param [out] addr_p     Local pointer to the remote memory.
 *
 * @return UCS_OK              - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
UCS_F_DEVICE ucs_status_t uct_device_ep_get_ptr(
        uct_device_ep_h device_ep, const uct_device_mem_elem_t *mem_elem,
        uint64_t address, void **addr_p)
{
#if UCT_CUDA_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_CUDA_IPC) {
        return uct_cuda_ipc_ep_get_ptr(device_ep, mem_elem, address, addr_p);
    }
#endif
#if UCT_ROCM_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_ROCM_IPC) {
        return uct_rocm_ipc_ep_get_ptr(device_ep, mem_elem, address, addr_p);
    }
#endif

    return UCS_ERR_UNSUPPORTED;
}


/**
 * @ingroup UCT_DEVICE
 * @brief Progress all operations on device endpoint @a device_ep.
 *
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 */
template<ucs_device_level_t level>
UCS_F_DEVICE void uct_device_ep_progress(uct_device_ep_h device_ep)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        uct_rc_mlx5_gda_ep_progress<level>(device_ep);
    }
#endif
}


/**
 * @ingroup UCT_DEVICE
 * @brief Check whether opetation executed on device endpoint @a device_ep was
 * completed.
 *
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 * @param [in]  comp            Completion object tracking operation progress.
 *
 * @return UCS_OK           - Some operation was completed.
 * @return UCS_INPROGRESS   - No progress on the endpoint.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t uct_device_ep_check_completion(
        uct_device_ep_h device_ep, uct_device_completion_t *comp)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_check_completion<level>(device_ep, comp);
    }
#endif
#if UCT_D2P_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_D2P) {
        return uct_ib_d2p_ep_check_completion<level>(device_ep, comp);
    }
#endif

    return UCS_ERR_UNSUPPORTED;
}


/**
 * @ingroup UCT_DEVICE
 * @brief Flush all outstanding operations on channel @a channel_id of
 * device endpoint @a device_ep.
 *
 * This device routine blocks until all operations previously posted on
 * @a channel_id of @a device_ep have completed.
 *
 * @tparam      sharing_mode    Endpoint sharing mode. See
 *                              @ref uct_device_ep_sharing_mode_t.
 *
 * @param [in]  device_ep       Device endpoint to be used for the operation.
 * @param [in]  channel_id      Channel ID to flush.
 * @param [in]  flags           Flags to modify the function behavior, see
 *                              @ref uct_device_flags_t.
 *
 * @return UCS_OK             - All outstanding operations on the channel
 *                              have completed.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level, uct_device_ep_sharing_mode_t sharing_mode =
                                           UCT_DEVICE_EP_SHARING_DEFAULT>
UCS_F_DEVICE ucs_status_t uct_device_ep_flush(uct_device_ep_h device_ep,
                                              unsigned channel_id,
                                              uint64_t flags)
{
#if UCT_RC_MLX5_GDA_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_RC_MLX5_GDA) {
        return uct_rc_mlx5_gda_ep_flush<
                level, uct_device_gdaki_sharing_mode<sharing_mode>::value>(
                device_ep, channel_id, flags);
    }
#endif
#if UCT_CUDA_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_CUDA_IPC) {
        return uct_cuda_ipc_ep_flush<level>(device_ep, flags);
    }
#endif
#if UCT_D2P_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_D2P) {
        return uct_ib_d2p_ep_flush<level>(device_ep, channel_id, flags);
    }
#endif
#if UCT_ROCM_IPC_SUPPORTED
    if (device_ep->uct_tl_id == UCT_DEVICE_TL_ROCM_IPC) {
        return uct_rocm_ipc_ep_flush<level>(device_ep, flags);
    }
#endif

    return UCS_ERR_UNSUPPORTED;
}

#endif
