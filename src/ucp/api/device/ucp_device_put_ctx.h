/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_DEVICE_PUT_CTX_H
#define UCP_DEVICE_PUT_CTX_H

#include "ucp_device_impl.h"

/**
 * @brief PUT context for a fixed local entry and channel.
 *
 * Both memory lists must outlive the descriptor and its submitted operations.
 */
typedef struct {
    const ucp_device_remote_mem_elem_t *dst_mem_elements;
    const void                         *address;
    const uct_device_mem_elem_t        *src_uct_elem;
    uint32_t                           dst_length;
    unsigned                           uct_channel_id;
} ucp_device_put_ctx_t;


/** Resolve the local entry and the remote lane without selecting a peer. */
UCS_F_DEVICE ucs_status_t ucp_device_prepare_put_ctx(
        ucp_device_local_mem_list_h src_mem_list, unsigned src_index,
        ucp_device_remote_mem_list_h dst_mem_list, unsigned channel_id,
        ucp_device_put_ctx_t &put_ctx)
{
    if ((src_mem_list == nullptr) || (dst_mem_list == nullptr) ||
        (dst_mem_list->num_lanes == 0)) {
        return UCS_ERR_INVALID_PARAM;
    }

    const auto status = ucp_device_check_params(src_mem_list, src_index,
                                                UCP_DEVICE_MEM_LIST_VERSION_V1);
    if (status != UCS_OK) {
        return status;
    }
    if (UCP_DEVICE_ENABLE_PARAMS_CHECK &&
        (dst_mem_list->version != UCP_DEVICE_REMOTE_MEM_LIST_VERSION_V2)) {
        return UCS_ERR_INVALID_PARAM;
    }

    unsigned lane, uct_channel_id;
    UCP_DEVICE_GET_LANE(dst_mem_list, channel_id, lane, uct_channel_id);
    if (lane >= src_mem_list->num_lanes) {
        return UCS_ERR_INVALID_PARAM;
    }

    const auto *src = UCP_DEVICE_GET_LOCAL_ELEM(src_mem_list, src_index);
    put_ctx = {ucp_device_get_remote_mem_elem(dst_mem_list, 0, lane), src->addr,
               src->tl + lane, dst_mem_list->length, uct_channel_id};
    return UCS_OK;
}


/**
 * Submit a PUT to a remote entry using a PUT context.
 * The destination index must be in range when parameter checking is disabled.
 */
template<ucs_device_level_t level = UCS_DEVICE_LEVEL_THREAD>
UCS_F_DEVICE ucs_status_t
ucp_device_put_with_ctx(const ucp_device_put_ctx_t &put_ctx, unsigned dst_index,
                        size_t src_offset, size_t dst_offset, size_t length,
                        uint64_t flags, ucp_device_request_t *req)
{
    if (UCP_DEVICE_ENABLE_PARAMS_CHECK && (dst_index >= put_ctx.dst_length)) {
        return UCS_ERR_INVALID_PARAM;
    }

    const auto &mem_elem = put_ctx.dst_mem_elements[dst_index];
    auto *ep             = mem_elem.tl.ep;
    if (ep == nullptr) {
        return UCS_ERR_INVALID_PARAM;
    }

    uct_device_completion_t *comp;
    ucp_device_request_init(ep, req, comp);
    return UCP_DEVICE_SEND_BLOCKING(level, uct_device_ep_put, ep, req,
                                    put_ctx.src_uct_elem, &mem_elem.tl.uct,
                                    UCS_PTR_BYTE_OFFSET(put_ctx.address,
                                                        src_offset),
                                    mem_elem.addr + dst_offset, length,
                                    put_ctx.uct_channel_id, flags, comp);
}

#endif /* UCP_DEVICE_PUT_CTX_H */
