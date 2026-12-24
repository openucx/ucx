/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_CUDA_IPC_EP_H
#define UCT_CUDA_IPC_EP_H

#include "cuda_ipc_iface_address.h"

#include <ucs/type/class.h>
#include <uct/api/uct.h>
#include <uct/base/uct_iface.h>


typedef struct uct_cuda_ipc_ep {
    uct_base_ep_t                super;
    uct_cuda_ipc_iface_address_t remote_iface_address;
    uct_device_ep_h              device_ep;
} uct_cuda_ipc_ep_t;


UCS_CLASS_DECLARE_NEW_FUNC(uct_cuda_ipc_ep_t, uct_ep_t, const uct_ep_params_t *);
UCS_CLASS_DECLARE_DELETE_FUNC(uct_cuda_ipc_ep_t, uct_ep_t);

ucs_status_t uct_cuda_ipc_ep_get_zcopy(uct_ep_h tl_ep,
                                       const uct_iov_t *iov, size_t iovcnt,
                                       uint64_t remote_addr, uct_rkey_t rkey,
                                       uct_completion_t *comp);

ucs_status_t uct_cuda_ipc_ep_put_zcopy(uct_ep_h tl_ep,
                                       const uct_iov_t *iov, size_t iovcnt,
                                       uint64_t remote_addr, uct_rkey_t rkey,
                                       uct_completion_t *comp);

ucs_status_t uct_cuda_ipc_ep_put_sgl_zcopy(uct_ep_h tl_ep,
                                           void * const *buffers,
                                           const size_t *lengths,
                                           uct_mem_h const *memhs,
                                           const uint64_t *remote_addrs,
                                           uct_rkey_t const *rkeys,
                                           const size_t *counts,
                                           const size_t *strides,
                                           size_t count,
                                           uct_completion_t *comp);

ucs_status_t uct_cuda_ipc_ep_get_sgl_zcopy(uct_ep_h tl_ep,
                                           void * const *buffers,
                                           const size_t *lengths,
                                           uct_mem_h const *memhs,
                                           const uint64_t *remote_addrs,
                                           uct_rkey_t const *rkeys,
                                           const size_t *counts,
                                           const size_t *strides,
                                           size_t count,
                                           uct_completion_t *comp);

int uct_cuda_ipc_ep_is_connected(const uct_ep_h tl_ep,
                                 const uct_ep_is_connected_params_t *params);

ucs_status_t
uct_cuda_ipc_ep_get_device_ep(uct_ep_h tl_ep,
                              const uct_ep_get_device_ep_params_t *params,
                              uct_device_ep_h *device_ep_p);

#endif
