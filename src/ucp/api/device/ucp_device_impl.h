/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_DEVICE_IMPL_H
#define UCP_DEVICE_IMPL_H

#include "ucp_device_types.h"

#include <ucp/api/ucp_def.h>
#include <uct/api/device/uct_device_impl.h>
#include <ucs/sys/compiler_def.h>
#include <ucs/sys/device_code.h>
#include <ucs/type/status.h>
#include <stdint.h>

/**
 * @ingroup UCP_DEVICE
 * @brief GPU request descriptor of a given batch
 *
 * This request tracks a batch of memory operations in progress. It can be used
 * with @ref ucp_device_progress_req to detect request completion.
 */
typedef struct ucp_device_request {
    uct_device_completion_t comp;
    ucs_status_t            status;
    uct_device_ep_h         device_ep;
} ucp_device_request_t;


/**
 * @ingroup UCP_DEVICE
 * @brief Specify modifier flags for device sending functions.
 */
typedef enum {
    UCP_DEVICE_FLAG_NODELAY =
            UCT_DEVICE_FLAG_NODELAY, /**< Complete before return. */
    UCP_DEVICE_FLAG_PUSH =
            UCT_DEVICE_FLAG_PUSH /**< Push operations posted without NODELAY */
} ucp_device_flags_t;


/**
 * @ingroup UCP_DEVICE
 * @brief Check the parameters of the memory list handle.
 *
 * @param [in] mem_list_h  Memory list handle to check.
 * @param [in] index       Index in the memory list to check.
 *
 * @return UCS_OK if the parameters are valid.
 */
template<typename T>
UCS_F_DEVICE ucs_status_t ucp_device_check_params(const T mem_list_h,
                                                  unsigned index)
{
    if (UCP_DEVICE_ENABLE_PARAMS_CHECK) {
        if ((mem_list_h->version != UCP_DEVICE_MEM_LIST_VERSION_V1) ||
            (index >= mem_list_h->length)) {
            ucs_device_error("Invalid parameters for %p\n", mem_list_h);
            return UCS_ERR_INVALID_PARAM;
        }
    }

    return UCS_OK;
}


/**
 * @ingroup UCP_DEVICE
 * @brief Initialize a device request.
 *
 * @param [out] req  Device request to initialize.
 */
UCS_F_DEVICE void ucp_device_request_init(uct_device_ep_t *device_ep,
                                          ucp_device_request_t *req,
                                          uct_device_completion_t *&comp)
{
    if (req != nullptr) {
        comp           = &req->comp;
        req->device_ep = device_ep;
    } else {
        comp = nullptr;
    }
}


/**
 * Macro for device put operations with retry logic
 */
#define UCP_DEVICE_SEND_BLOCKING(_level, _uct_device_ep_send, _device_ep, \
                                 _req, ...) \
    ({ \
        ucs_status_t _status; \
        do { \
            _status = _uct_device_ep_send<_level>(_device_ep, __VA_ARGS__); \
            if (_status != UCS_ERR_NO_RESOURCE) { \
                break; \
            } \
            uct_device_ep_progress<_level>(_device_ep); \
        } while (1); \
        if (_req != nullptr) { \
            _req->status = _status; \
        } \
        _status; \
    })


#define UCP_DEVICE_GET_LANE(_handle, _channel_id, _lane, _uct_channel_id) \
    _lane           = _channel_id % _handle->num_lanes; \
    _uct_channel_id = _channel_id / _handle->num_lanes;


#define UCP_DEVICE_GET_ELEM(_handle, _index) \
    static_cast<ucs_typeof(_handle->mem_elements[0])*>(UCS_PTR_BYTE_OFFSET( \
            _handle->mem_elements, \
            (sizeof(_handle->mem_elements[0]) + \
             (sizeof(_handle->mem_elements[0].tl[0]) * _handle->num_lanes)) * \
                    _index))


typedef struct {
    ucp_device_ep_t *dev_ep;
    unsigned        idx;
    uint64_t        entry;
} ucp_device_lane_context_t;


#ifdef __NVCC__

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t ucp_device_lane_acquire(
        const ucp_device_remote_mem_list_h mem_list_h, unsigned index,
        unsigned channel_id, unsigned &lane, unsigned &uct_channel_id,
        ucp_device_lane_context_t &ctx)
{
    uint64_t *entry_p;
    uint64_t *req_p;
    uint64_t entry;
    unsigned num_channels;
    ucs_status_t status;

    status = ucp_device_check_params(mem_list_h, index);
    if (status != UCS_OK) {
        return status;
    }

    ctx.dev_ep = UCP_DEVICE_GET_ELEM(mem_list_h, index)->dev_ep;
    if (ctx.dev_ep == nullptr) {
        UCP_DEVICE_GET_LANE(mem_list_h, channel_id, lane, uct_channel_id);
        return UCS_OK;
    }

    if (level != UCS_DEVICE_LEVEL_THREAD) {
        ucs_device_error("device endpoint is supported at the thread level "
                         "only");
        return UCS_ERR_UNSUPPORTED;
    }

    num_channels   = ctx.dev_ep->num_channels;
    ctx.idx        = channel_id & (num_channels - 1);
    uct_channel_id = ctx.idx / mem_list_h->num_lanes;
    entry_p        = &ctx.dev_ep->entry[ctx.idx];
    req_p          = &ctx.dev_ep->entry[num_channels + ctx.idx];

    for (;;) {
        entry = ucs_device_atomic64_read(entry_p);
        if (entry & UCP_DEVICE_EP_ENTRY_DRAINING) {
            continue;
        }

        lane = entry;
        if (ucs_device_atomic64_read(req_p) == lane) {
            ctx.entry = entry;
            return UCS_OK;
        }

        if (atomicCAS(reinterpret_cast<unsigned long long*>(entry_p), entry,
                      entry | UCP_DEVICE_EP_ENTRY_DRAINING) != entry) {
            continue;
        }

        __threadfence();
        status = uct_device_ep_flush<UCS_DEVICE_LEVEL_THREAD>(
                UCP_DEVICE_GET_ELEM(mem_list_h, index)->tl[lane].ep,
                uct_channel_id, UCT_DEVICE_FLAG_NODELAY);
        if (status == UCS_OK) {
            lane = ucs_device_atomic64_read(req_p);
        }

        ctx.entry = lane;
        ucs_device_atomic64_write(entry_p, lane);
        return status;
    }
}

UCS_F_DEVICE void
ucp_device_lane_validate(const ucp_device_remote_mem_list_h mem_list_h,
                         unsigned index, unsigned lane, unsigned uct_channel_id,
                         const ucp_device_lane_context_t &ctx,
                         ucs_status_t status)
{
    if ((ctx.dev_ep == nullptr) ||
        ((status != UCS_OK) && (status != UCS_INPROGRESS))) {
        return;
    }

    __threadfence();
    if (ucs_device_atomic64_read(&ctx.dev_ep->entry[ctx.idx]) != ctx.entry) {
        uct_device_ep_flush<UCS_DEVICE_LEVEL_THREAD>(
                UCP_DEVICE_GET_ELEM(mem_list_h, index)->tl[lane].ep,
                uct_channel_id, UCT_DEVICE_FLAG_NODELAY);
    }
}

#else

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t ucp_device_lane_acquire(
        const ucp_device_remote_mem_list_h mem_list_h, unsigned index,
        unsigned channel_id, unsigned &lane, unsigned &uct_channel_id,
        ucp_device_lane_context_t &ctx)
{
    UCP_DEVICE_GET_LANE(mem_list_h, channel_id, lane, uct_channel_id);
    return UCS_OK;
}


UCS_F_DEVICE void
ucp_device_lane_validate(const ucp_device_remote_mem_list_h mem_list_h,
                         unsigned index, unsigned lane, unsigned uct_channel_id,
                         const ucp_device_lane_context_t &ctx,
                         ucs_status_t status)
{
}

#endif /* __NVCC__ */

UCS_F_DEVICE ucs_status_t ucp_device_prepare_remote(
        const ucp_device_remote_mem_list_h remote_mem_list_h,
        unsigned remote_mem_list_index, uint64_t &remote_address, unsigned lane,
        ucp_device_request_t *req, uct_device_ep_t *&device_ep,
        const uct_device_mem_elem_t *&uct_elem, uct_device_completion_t *&comp)
{
    ucs_status_t status;

    status = ucp_device_check_params(remote_mem_list_h, remote_mem_list_index);
    if (status != UCS_OK) {
        return status;
    }

    const auto remote_mem_element = UCP_DEVICE_GET_ELEM(remote_mem_list_h,
                                                        remote_mem_list_index);
    remote_address                = remote_mem_element->addr;
    device_ep                     = remote_mem_element->tl[lane].ep;
    uct_elem                      = &remote_mem_element->tl[lane].uct;
    ucp_device_request_init(device_ep, req, comp);

    return UCS_OK;
}


UCS_F_DEVICE ucs_status_t
ucp_device_prepare_rma(const ucp_device_local_mem_list_h local_mem_list_h,
                       unsigned local_mem_list_index,
                       const ucp_device_remote_mem_list_h remote_mem_list_h,
                       unsigned remote_mem_list_index, void *&local_address,
                       uint64_t &remote_address, unsigned lane,
                       ucp_device_request_t *req, uct_device_ep_t *&device_ep,
                       const uct_device_mem_elem_t *&local_uct_elem,
                       const uct_device_mem_elem_t *&remote_uct_elem,
                       uct_device_completion_t *&comp)
{
    ucs_status_t status;

    status = ucp_device_check_params(local_mem_list_h, local_mem_list_index);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_device_prepare_remote(remote_mem_list_h, remote_mem_list_index,
                                       remote_address, lane, req, device_ep,
                                       remote_uct_elem, comp);
    if (status != UCS_OK) {
        return status;
    }

    const auto local_mem_elem = UCP_DEVICE_GET_ELEM(local_mem_list_h,
                                                    local_mem_list_index);
    local_uct_elem            = local_mem_elem->tl + lane;
    local_address             = local_mem_elem->addr;

    return UCS_OK;
}


/**
 * @ingroup UCP_DEVICE
 * @brief Posts one memory put operation.
 *
 * This device routine posts one put operation using descriptor list handles.
 * The @a src_mem_list_index and @a dst_mem_list_index is used to point at the
 * respected mem_list entry to be used for the memory transfer.
 * The @a local_offset and @a remote_offset parameters specify byte offsets
 * within the selected memory list entry. The @a length, @a local_offset
 * and @a remote_offset parameters must be valid for the used @a mem_list entry.
 *
 * The routine returns a request that can be progressed and checked for
 * completion with @ref ucp_device_progress_req.
 * The routine returns only after the message has been posted or an error has occurred.
 *
 * This routine can be called repeatedly with the same handles and different
 * offsets and length. The flags parameter can be used to modify the behavior
 * of the routine with bit from @ref ucp_device_flags_t.
 *
 * @tparam      level              Level of cooperation of the transfer.
 * @param [in]  src_mem_list_h     Local memory descriptor list handle to use.
 * @param [in]  src_mem_list_index Index in descriptor list pointing to the memory
 * @param [in]  src_offset         Local offset to send data from.
 * @param [in]  dst_mem_list_h     Remote memory descriptor list handle to use.
 * @param [in]  dst_mem_list_index Index in descriptor list pointing to the memory
 * @param [in]  dst_offset         Remote offset to send data to.
 * @param [in]  length             Length in bytes of the data to send.
 * @param [in]  channel_id         Channel ID to use for the transfer.
 * @param [in]  flags              Flags usable to modify the function behavior.
 * @param [out] req                Request populated by the call.
 *
 * @return UCS_INPROGRESS     - Operation successfully posted. If @a req is not
 *                              NULL, use @ref ucp_device_progress_req to check
 *                              for completion.
 * @return UCS_OK             - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t
ucp_device_put(const ucp_device_local_mem_list_h src_mem_list_h,
               unsigned src_mem_list_index, const size_t src_offset,
               const ucp_device_remote_mem_list_h dst_mem_list_h,
               unsigned dst_mem_list_index, size_t dst_offset, size_t length,
               unsigned channel_id, uint64_t flags, ucp_device_request_t *req)
{
    unsigned uct_channel_id;
    unsigned lane;
    ucp_device_lane_context_t ctx;
    void *address;
    const uct_device_mem_elem_t *uct_elem;
    const uct_device_mem_elem_t *src_uct_elem;
    uint64_t remote_address;
    uct_device_completion_t *comp;
    uct_device_ep_t *device_ep;
    ucs_status_t status;

    status = ucp_device_lane_acquire<level>(dst_mem_list_h, dst_mem_list_index,
                                            channel_id, lane, uct_channel_id,
                                            ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_device_prepare_rma(src_mem_list_h, src_mem_list_index,
                                    dst_mem_list_h, dst_mem_list_index, address,
                                    remote_address, lane, req, device_ep,
                                    src_uct_elem, uct_elem, comp);
    if (status != UCS_OK) {
        return status;
    }

    status = UCP_DEVICE_SEND_BLOCKING(level, uct_device_ep_put, device_ep, req,
                                      src_uct_elem, uct_elem,
                                      UCS_PTR_BYTE_OFFSET(address, src_offset),
                                      remote_address + dst_offset, length,
                                      uct_channel_id, flags, comp);
    ucp_device_lane_validate(dst_mem_list_h, dst_mem_list_index, lane,
                             uct_channel_id, ctx, status);
    return status;
}


/**
 * @ingroup UCP_DEVICE
 * @brief Posts one memory get operation.
 *
 * This device routine posts one get operation using descriptor list handles,
 * reading remote memory into local memory. The @a dst_mem_list_index and
 * @a src_mem_list_index are used to point at the respective mem_list entry to
 * be used for the memory transfer. The @a dst_offset and @a src_offset
 * parameters specify byte offsets within the selected memory list entry. The
 * @a length, @a dst_offset and @a src_offset parameters must be valid for the
 * used @a mem_list entry.
 *
 * The routine returns a request that can be progressed and checked for
 * completion with @ref ucp_device_progress_req. The data is available in the
 * local memory only after the request completes, or after a successful
 * @ref ucp_device_flush on the same channel.
 * The routine returns only after the message has been posted or an error has
 * occurred.
 *
 * This routine can be called repeatedly with the same handles and different
 * offsets and length. The flags parameter can be used to modify the behavior
 * of the routine with bit from @ref ucp_device_flags_t.
 *
 * @tparam      level              Level of cooperation of the transfer.
 * @param [in]  dst_mem_list_h     Local memory descriptor list handle to use.
 * @param [in]  dst_mem_list_index Index in descriptor list pointing to the
 *                                 local memory.
 * @param [in]  dst_offset         Local offset to receive data to.
 * @param [in]  src_mem_list_h     Remote memory descriptor list handle to use.
 * @param [in]  src_mem_list_index Index in descriptor list pointing to the
 *                                 remote memory.
 * @param [in]  src_offset         Remote offset to read data from.
 * @param [in]  length             Length in bytes of the data to read.
 * @param [in]  channel_id         Channel ID to use for the transfer.
 * @param [in]  flags              Flags usable to modify the function behavior.
 * @param [out] req                Request populated by the call.
 *
 * @return UCS_INPROGRESS     - Operation successfully posted. If @a req is not
 *                              NULL, use @ref ucp_device_progress_req to check
 *                              for completion. If @a req is NULL, the caller
 *                              must call @ref ucp_device_flush on the same
 *                              channel before accessing the destination data.
 * @return UCS_OK             - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t
ucp_device_get(ucp_device_local_mem_list_h dst_mem_list_h,
               unsigned dst_mem_list_index, size_t dst_offset,
               ucp_device_remote_mem_list_h src_mem_list_h,
               unsigned src_mem_list_index, size_t src_offset, size_t length,
               unsigned channel_id, uint64_t flags, ucp_device_request_t *req)
{
    unsigned uct_channel_id;
    unsigned lane;
    ucp_device_lane_context_t ctx;
    void *address;
    const uct_device_mem_elem_t *uct_elem;
    const uct_device_mem_elem_t *dst_uct_elem;
    uint64_t remote_address;
    uct_device_completion_t *comp;
    uct_device_ep_t *device_ep;
    ucs_status_t status;

    status = ucp_device_lane_acquire<level>(src_mem_list_h, src_mem_list_index,
                                            channel_id, lane, uct_channel_id,
                                            ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_device_prepare_rma(dst_mem_list_h, dst_mem_list_index,
                                    src_mem_list_h, src_mem_list_index, address,
                                    remote_address, lane, req, device_ep,
                                    dst_uct_elem, uct_elem, comp);
    if (status != UCS_OK) {
        return status;
    }

    status = UCP_DEVICE_SEND_BLOCKING(level, uct_device_ep_get, device_ep, req,
                                      dst_uct_elem, uct_elem,
                                      UCS_PTR_BYTE_OFFSET(address, dst_offset),
                                      remote_address + src_offset, length,
                                      uct_channel_id, flags, comp);
    ucp_device_lane_validate(src_mem_list_h, src_mem_list_index, lane,
                             uct_channel_id, ctx, status);
    return status;
}


/**
 * @ingroup UCP_DEVICE
 * @brief Posts a put operation with a 32-bit notification.
 *
 * The receiver reads @a notif with ucp_device_read_notif() on the same
 * channel. A successful read makes this write and all earlier puts to the
 * same peer on this channel visible to the reading thread.
 *
 * The sender must ensure that the number of outstanding notifications
 * per peer and channel does not exceed the receiver's configured limit.
 *
 * @tparam      level              Level of cooperation of the transfer.
 * @param [in]  src_mem_list_h     Local memory descriptor list handle to use.
 * @param [in]  src_mem_list_index Index in descriptor list pointing to the memory
 * @param [in]  src_offset         Local offset to send data from.
 * @param [in]  dst_mem_list_h     Remote memory descriptor list handle to use.
 * @param [in]  dst_mem_list_index Index in descriptor list pointing to the memory
 * @param [in]  dst_offset         Remote offset to send data to.
 * @param [in]  length             Length in bytes of the data to send.
 * @param [in]  notif              32-bit notification value in host byte order.
 * @param [in]  channel_id         Channel ID to use for the transfer.
 * @param [in]  flags              Flags usable to modify the function behavior.
 * @param [out] req                Request populated by the call.
 *
 * @return UCS_INPROGRESS        - Operation posted. If @a req is not NULL, use
 *                                 ucp_device_progress_req() to check status.
 * @return UCS_ERR_INVALID_PARAM - Parameter checking detected an invalid
 *                                 memory list version or index.
 * @return UCS_ERR_UNSUPPORTED   - The transport does not support notifications.
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t ucp_device_put_with_notif(
        ucp_device_local_mem_list_h src_mem_list_h, unsigned src_mem_list_index,
        size_t src_offset, ucp_device_remote_mem_list_h dst_mem_list_h,
        unsigned dst_mem_list_index, size_t dst_offset, size_t length,
        uint32_t notif, unsigned channel_id, uint64_t flags,
        ucp_device_request_t *req)
{
    unsigned uct_channel_id, lane;
    void *address;
    const uct_device_mem_elem_t *uct_elem, *src_uct_elem;
    uint64_t remote_address;
    uct_device_completion_t *comp;
    uct_device_ep_t *device_ep;
    ucs_status_t status;

    UCP_DEVICE_GET_LANE(dst_mem_list_h, channel_id, lane, uct_channel_id);
    status = ucp_device_prepare_rma(src_mem_list_h, src_mem_list_index,
                                    dst_mem_list_h, dst_mem_list_index, address,
                                    remote_address, lane, req, device_ep,
                                    src_uct_elem, uct_elem, comp);
    if (status != UCS_OK) {
        return status;
    }
    return UCP_DEVICE_SEND_BLOCKING(level, uct_device_ep_put_with_notif,
                                    device_ep, req, src_uct_elem, uct_elem,
                                    UCS_PTR_BYTE_OFFSET(address, src_offset),
                                    remote_address + dst_offset, length, notif,
                                    uct_channel_id, flags, comp);
}

/**
 * @ingroup UCP_DEVICE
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
 * @param [in]  mem_list_h  Remote memory descriptor list handle.
 * @param [in]  index       Index of the entry identifying the sending peer.
 * @param [in]  channel_id  Channel ID used by the sender.
 * @param [in]  notif_index Absolute notification index on this channel.
 * @param [out] notif       32-bit value in host byte order, written only on
 *                          success.
 *
 * @return UCS_OK                - Notification read successfully.
 * @return UCS_INPROGRESS        - Notification pending. Retry with the same
 *                                 @a notif_index.
 * @return UCS_ERR_INVALID_PARAM - Parameter checking detected an invalid
 *                                 memory list version or index.
 * @return UCS_ERR_UNSUPPORTED   - Notifications are disabled or unsupported.
 * @return UCS_ERR_IO_ERROR      - The transport reported an error or an
 *                                 unexpected completion.
 */
UCS_F_DEVICE ucs_status_t ucp_device_read_notif(
        const ucp_device_remote_mem_list_h mem_list_h, unsigned index,
        unsigned channel_id, uint64_t notif_index, uint32_t *notif)
{
    ucs_status_t status = ucp_device_check_params(mem_list_h, index);
    unsigned lane, uct_channel_id;
    if (status != UCS_OK) {
        return status;
    }
    UCP_DEVICE_GET_LANE(mem_list_h, channel_id, lane, uct_channel_id);
    const auto elem = UCP_DEVICE_GET_ELEM(mem_list_h, index);
    return uct_device_ep_read_notif(elem->tl[lane].ep, uct_channel_id,
                                    notif_index, notif);
}

/**
 * @ingroup UCP_DEVICE
 * @brief Posts one memory increment operation.
 *
 * This device routine posts one increment operation using memory descriptor
 * list handle. The @a dst_mem_list_index is used to point at the @a dst_mem_list
 * entry to be used for the increment operation. The remote offset must be
 * valid for the used @a mem_list entry.
 *
 * The routine returns a request that can be progressed and checked for
 * completion with @ref ucp_device_progress_req.
 *
 * This routine can be called repeatedly with the same handle and different
 * counter offset. The flags parameter can be used to modify the behavior of the
 * routine.
 *
 * @tparam      level          Level of cooperation of the transfer.
 * @param [in]  inc_value      Value used to increment the remote address.
 * @param [in]  mem_list_h     Remote memory descriptor list handle to use.
 * @param [in]  mem_list_index Index in descriptor list pointing to the memory
 *                                 remote key to use for the increment operation.
 * @param [in]  offset         Remote offset to perform the increment to.
 * @param [in]  channel_id     Channel ID to use for the transfer.
 * @param [in]  flags          Flags usable to modify the function behavior.
 * @param [out] req            Request populated by the call.
 *
 * @return UCS_INPROGRESS     - Operation successfully posted. If @a req is not
 *                              NULL, use @ref ucp_device_progress_req to check
 *                              for completion.
 * @return UCS_OK             - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t ucp_device_counter_inc(
        const uint64_t inc_value, const ucp_device_remote_mem_list_h mem_list_h,
        unsigned mem_list_index, size_t offset, unsigned channel_id,
        uint64_t flags, ucp_device_request_t *req)
{
    unsigned uct_channel_id;
    unsigned lane;
    ucp_device_lane_context_t ctx;
    uint64_t remote_address;
    const uct_device_mem_elem_t *uct_elem;
    uct_device_completion_t *comp;
    uct_device_ep_t *device_ep;
    ucs_status_t status;

    status = ucp_device_lane_acquire<level>(mem_list_h, mem_list_index,
                                            channel_id, lane, uct_channel_id,
                                            ctx);
    if (status != UCS_OK) {
        return status;
    }

    status = ucp_device_prepare_remote(mem_list_h, mem_list_index,
                                       remote_address, lane, req, device_ep,
                                       uct_elem, comp);
    if (status != UCS_OK) {
        return status;
    }

    status = UCP_DEVICE_SEND_BLOCKING(level, uct_device_ep_atomic_add,
                                      device_ep, req, uct_elem, inc_value,
                                      remote_address + offset, uct_channel_id,
                                      flags, comp);
    ucp_device_lane_validate(mem_list_h, mem_list_index, lane, uct_channel_id,
                             ctx, status);
    return status;
}


/**
 * @ingroup UCP_DEVICE
 * @brief Gets a local pointer to remote memory.
 *
 * This device routine returns a local pointer to the remote memory if it is available.
 *
 * @param [in]  mem_list_h     Remote memory descriptor list handle to use.
 * @param [in]  mem_list_index Index in descriptor list pointing to the memory
 * @param [out] addr_p         Local pointer to the remote memory.
 *
 * @return UCS_OK              - Operation completed successfully.
 * @return Error code as defined by @ref ucs_status_t
 */
UCS_F_DEVICE ucs_status_t
ucp_device_get_ptr(const ucp_device_remote_mem_list_h mem_list_h,
                   unsigned mem_list_index, void **addr_p)
{
    ucs_status_t status;

    status = ucp_device_check_params(mem_list_h, mem_list_index);
    if (status != UCS_OK) {
        return status;
    }

    const auto mem_element = UCP_DEVICE_GET_ELEM(mem_list_h, mem_list_index);

    return uct_device_ep_get_ptr(mem_element->tl[0].ep, &mem_element->tl[0].uct,
                                 mem_element->addr, addr_p);
}


/**
 * @ingroup UCP_DEVICE
 * @brief Read a counter value from memory.
 *
 * This function can be used on the receiving side to detect completion of a
 * data transfer.
 *
 * The counter memory area must be initialized with the host function
 * @ref ucp_device_counter_init.
 *
 * @tparam      level       Level of cooperation of the transfer.
 * @param [in]  counter_ptr Counter memory area.
 *
 * @return value of the counter memory area, UINT64_MAX in case of error.
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE uint64_t ucp_device_counter_read(const void *counter_ptr)
{
    return ucs_device_atomic64_read(
            reinterpret_cast<const uint64_t*>(counter_ptr));
}


/**
 * @ingroup UCP_DEVICE
 * @brief Write value to the counter memory area.
 *
 * This function can be used to set counter to a specific value.
 *
 * The counter memory area must be initialized with the host function
 * @ref ucp_device_counter_init.
 *
 * @tparam      level       Level of cooperation of the transfer.
 * @param [in]  counter_ptr Counter memory area.
 * @param [in]  value       Value to write.
 *
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE void ucp_device_counter_write(void *counter_ptr, uint64_t value)
{
    ucs_device_atomic64_write(reinterpret_cast<uint64_t*>(counter_ptr), value);
}


/**
 * @ingroup UCP_DEVICE
 * @brief Flush all outstanding operations posted through a channel, on
 * every memory-list entry's endpoint for that channel's lane.
 *
 * This device routine blocks until all operations previously posted
 * through @a channel_id have completed.
 *
 * @tparam      level       Level of cooperation of the flush operation.
 * @param [in]  mem_list_h  Remote memory descriptor list handle to flush.
 * @param [in]  channel_id  Channel ID to flush.
 * @param [in]  flags       Flags to modify the function behavior, see
 *                          @ref ucp_device_flags_t.
 *
 * @return UCS_OK           - All outstanding operations completed.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t
ucp_device_flush(const ucp_device_remote_mem_list_h mem_list_h,
                 unsigned channel_id, uint64_t flags)
{
    unsigned uct_channel_id, index, lane;
    ucp_device_lane_context_t ctx;
    ucs_status_t status;

    status = ucp_device_check_params(mem_list_h, 0);
    if (status != UCS_OK) {
        return status;
    }

    for (index = 0; index < mem_list_h->length; index++) {
        status = ucp_device_lane_acquire<level>(mem_list_h, index, channel_id,
                                                lane, uct_channel_id, ctx);
        if (status != UCS_OK) {
            return status;
        }

        const auto mem_element    = UCP_DEVICE_GET_ELEM(mem_list_h, index);
        uct_device_ep_h device_ep = mem_element->tl[lane].ep;

        if (device_ep == NULL) {
            continue;
        }

        status = uct_device_ep_flush<level>(device_ep, uct_channel_id, flags);
        if (status != UCS_OK) {
            return status;
        }
    }

    return UCS_OK;
}


/**
 * @ingroup UCP_DEVICE
 * @brief Progress a device request containing a batch of operations.
 *
 * This device progress function checks and progresses a request representing a
 * batch of one or many operations in progress.
 *
 * @tparam      level  Level of cooperation of the transfer.
 * @param [in]  req    Request containing operations in progress and channel to progress.
 *
 * @return UCS_OK           - The request has completed, no more operations are
 *                            in progress.
 * @return UCS_INPROGRESS   - One or more operations in the request batch
 *                            have not completed.
 * @return Error code as defined by @ref ucs_status_t
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t ucp_device_progress_req(ucp_device_request_t *req)
{
    if (ucs_likely(req->status != UCS_INPROGRESS)) {
        return req->status;
    }

    uct_device_ep_progress<level>(req->device_ep);
    req->status = uct_device_ep_check_completion<level>(req->device_ep,
                                                        &req->comp);
    return req->status;
}

#endif /* UCP_DEVICE_IMPL_H */
