/*
 * Copyright (C) Advanced Micro Devices, Inc. 2019-2026. ALL RIGHTS RESERVED.
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "rocm_ipc_ep.h"
#include "rocm_ipc_iface.h"

#include <uct/rocm/base/rocm_base.h>
#include <uct/rocm/base/rocm_signal.h>
#include <uct/base/uct_iov.inl>
#include <ucs/profile/profile.h>

static UCS_CLASS_INIT_FUNC(uct_rocm_ipc_ep_t, const uct_ep_params_t *params)
{
    uct_rocm_ipc_iface_t *iface = ucs_derived_of(params->iface, uct_rocm_ipc_iface_t);

    UCS_CLASS_CALL_SUPER_INIT(uct_base_ep_t, &iface->super);

    self->remote_pid = *(const pid_t*)params->iface_addr;
    self->device_ep  = NULL;

    return UCS_OK;
}

static UCS_CLASS_CLEANUP_FUNC(uct_rocm_ipc_ep_t)
{
    if (self->device_ep != NULL) {
        hsa_amd_memory_pool_free(self->device_ep);
    }
}

UCS_CLASS_DEFINE(uct_rocm_ipc_ep_t, uct_base_ep_t);
UCS_CLASS_DEFINE_NEW_FUNC(uct_rocm_ipc_ep_t, uct_ep_t, const uct_ep_params_t *);
UCS_CLASS_DEFINE_DELETE_FUNC(uct_rocm_ipc_ep_t, uct_ep_t);

#define uct_rocm_ipc_trace_data(_remote_addr, _rkey, _fmt, ...) \
    ucs_trace_data(_fmt " to %"PRIx64"(%+ld)", ## __VA_ARGS__, (_remote_addr), \
                   (_rkey))

/* Grant all GPU agents access to the local buffer, so that the copy engine of
 * a different agent than its owner can use it. @a base_addr is the allocation
 * base of @a local_addr as reported by uct_rocm_base_get_ptr_info. */
static ucs_status_t
uct_rocm_ipc_ep_local_buf_allow_access(void *local_addr, size_t size,
                                       void *base_addr,
                                       hsa_amd_pointer_type_t mem_type)
{
    hsa_agent_t *gpu_agents;
    hsa_status_t status;
    int num_gpu;

    if (uct_rocm_base_is_vmem_type(mem_type) &&
        uct_rocm_base_vmm_range_overlaps(local_addr, size)) {
        /* VMM needs vmem_set_access; grant once per mapping on first use. */
        return uct_rocm_base_vmm_ensure_access(local_addr);
    }

    num_gpu = uct_rocm_base_get_gpu_agents(&gpu_agents);
    status  = UCS_PROFILE_CALL_ALWAYS(hsa_amd_agents_allow_access, num_gpu,
                                      gpu_agents, NULL, base_addr);
    return (status == HSA_STATUS_SUCCESS) ? UCS_OK : UCS_ERR_IO_ERROR;
}

static void uct_rocm_ipc_ep_copy_unmap(void *arg)
{
    uct_rocm_ipc_mapping_destroy(arg);
}

ucs_status_t uct_rocm_ipc_ep_zcopy(uct_ep_h tl_ep,
                                   uint64_t remote_addr,
                                   const uct_iov_t *iov,
                                   uct_rocm_ipc_key_t *key,
                                   uct_completion_t *comp,
                                   int is_put)
{
    hsa_status_t status;
    hsa_agent_t local_agent, remote_agent;
    hsa_agent_t dst_agent, src_agent;
    size_t size = uct_iov_get_length(iov);
    ucs_status_t ret = UCS_OK;
    void *base_addr, *local_addr = iov->buffer;
    uct_rocm_ipc_iface_t *iface = ucs_derived_of(tl_ep->iface, uct_rocm_ipc_iface_t);
    uct_rocm_ipc_mapping_t *copy_mapping = NULL;
    void *remote_base_addr, *remote_copy_addr;
    void *dst_addr, *src_addr;
    uct_rocm_base_signal_desc_t *rocm_ipc_signal;
    void *tmp_base_ptr;
    size_t tmp_base_size;
    hsa_amd_pointer_type_t mem_type, local_mem_type;

    /* no data to deliver */
    if (!size)
        return UCS_OK;

    if ((remote_addr < key->address) ||
        (remote_addr + size > key->address + key->length)) {
        ucs_error("remote addr %lx/%lx out of range %lx/%lx",
                  remote_addr, size, key->address, key->length);
        return UCS_ERR_INVALID_PARAM;
    }

    status = uct_rocm_base_get_ptr_info(local_addr, size, &base_addr, NULL,
                                        &local_mem_type, &local_agent, NULL);
    if ((status != HSA_STATUS_SUCCESS) ||
        (local_mem_type == HSA_EXT_POINTER_TYPE_UNKNOWN)) {
        ucs_error("local addr %p/%lx is not ROCM memory", local_addr, size);
        return UCS_ERR_INVALID_ADDR;
    }

    /* All GPU agents are granted access to the remote buffer when it is
     * mapped; the local buffer is granted below. */
    if (uct_rocm_ipc_component.enable_ipc_handle_cache) {
        /* Reuse the cached mapping created at rkey unpack. */
        ret = uct_rocm_ipc_rkey_get_mapped_addr(
                ucs_derived_of(key, uct_rocm_ipc_unpacked_rkey_t),
                &remote_base_addr);
    } else {
        /* Private mapping for this copy, which bypasses the cache and is
         * detached by the signal handler when the copy completes. */
        ret = uct_rocm_ipc_mapping_create(key, &copy_mapping);
        if (ret == UCS_OK) {
            remote_base_addr = copy_mapping->mapped_addr;
        }
    }
    if (ucs_unlikely(ret != UCS_OK)) {
        ucs_error("fail to attach ipc mem %p: %s", (void*)key->address,
                  ucs_status_string(ret));
        return ret;
    }

    remote_copy_addr = UCS_PTR_BYTE_OFFSET(remote_base_addr,
                                           remote_addr - key->address);

    memset(&remote_agent, 0, sizeof(hsa_agent_t));
    status = uct_rocm_base_get_ptr_info(remote_copy_addr, size, &tmp_base_ptr,
                                        &tmp_base_size, &mem_type,
                                        &remote_agent, NULL);
    if ((status != HSA_STATUS_SUCCESS) ||
        (mem_type == HSA_EXT_POINTER_TYPE_UNKNOWN)) {
        ucs_error("remote addr %p %lu is not ROCM memory status=%d mem_type %d",
                  remote_copy_addr, size, status, mem_type);
        ret = UCS_ERR_INVALID_ADDR;
        goto err_unmap;
    }

    if (remote_agent.handle == 0) {
        /* No access to remote agent, e.g. because of limited visibility of devices to
         * this process. Using local_agent as a backup plan. */
        remote_agent = local_agent;
    } else {
        /* Grant remote_agent's copy engine access to the local buffer. */
        ret = uct_rocm_ipc_ep_local_buf_allow_access(local_addr, size,
                                                     base_addr,
                                                     local_mem_type);
        if (ret != UCS_OK) {
            ucs_error("failed to enable direct access for mem addr %p agent "
                      "%lu",
                      local_addr, remote_agent.handle);
            ret = UCS_ERR_INVALID_ADDR;
            goto err_unmap;
        }
    }
    if (is_put) {
        dst_addr  = remote_copy_addr;
        dst_agent = remote_agent;
        src_addr  = local_addr;
        src_agent = local_agent;
    } else {
        dst_addr  = local_addr;
        dst_agent = local_agent;
        src_addr  = remote_copy_addr;
        src_agent = remote_agent;
    }

    rocm_ipc_signal = ucs_mpool_get(&iface->signal_pool);
    if (rocm_ipc_signal == NULL) {
        ucs_error("increase the maximum number of signal pool elements with "
                  "UCX_ROCM_IPC_SIGPOOL_MAX_ELEMS");
        ret = UCS_ERR_IO_ERROR;
        goto err_unmap;
    }

    hsa_signal_store_screlease(rocm_ipc_signal->signal, 1);

    status = UCS_PROFILE_CALL_ALWAYS(hsa_amd_memory_async_copy, dst_addr,
                                     dst_agent, src_addr, src_agent, size, 0,
                                     NULL, rocm_ipc_signal->signal);

    if (status != HSA_STATUS_SUCCESS) {
        ucs_error("copy error");
        ucs_mpool_put(rocm_ipc_signal);
        ret = UCS_ERR_IO_ERROR;
        goto err_unmap;
    }

    rocm_ipc_signal->comp      = comp;
    rocm_ipc_signal->unmap     = (copy_mapping != NULL) ?
                                 uct_rocm_ipc_ep_copy_unmap : NULL;
    rocm_ipc_signal->unmap_arg = copy_mapping;
    ucs_queue_push(&iface->signal_queue, &rocm_ipc_signal->queue);

    ucs_trace("rocm async copy issued :%p remote:%p, local:%p  len:%ld",
              rocm_ipc_signal, (void *)remote_addr, local_addr, size);

    return UCS_INPROGRESS;

err_unmap:
    if (copy_mapping != NULL) {
        uct_rocm_ipc_mapping_destroy(copy_mapping);
    }
    return ret;
}

ucs_status_t uct_rocm_ipc_ep_put_zcopy(uct_ep_h tl_ep, const uct_iov_t *iov, size_t iovcnt,
                                       uint64_t remote_addr, uct_rkey_t rkey,
                                       uct_completion_t *comp)
{
    ucs_status_t ret;
    uct_rocm_ipc_key_t *key = (uct_rocm_ipc_key_t*)rkey;

    ret = UCS_PROFILE_CALL_ALWAYS(uct_rocm_ipc_ep_zcopy, tl_ep, remote_addr,
                                  iov, key, comp, 1);

    UCT_TL_EP_STAT_OP(ucs_derived_of(tl_ep, uct_base_ep_t), PUT, ZCOPY,
                      uct_iov_total_length(iov, iovcnt));
    uct_rocm_ipc_trace_data(remote_addr, rkey, "PUT_ZCOPY [length %zu]",
                            uct_iov_total_length(iov, iovcnt));

    return ret;
}

ucs_status_t uct_rocm_ipc_ep_get_zcopy(uct_ep_h tl_ep, const uct_iov_t *iov, size_t iovcnt,
                                       uint64_t remote_addr, uct_rkey_t rkey,
                                       uct_completion_t *comp)
{
    ucs_status_t ret;
    uct_rocm_ipc_key_t *key = (uct_rocm_ipc_key_t*)rkey;

    ret = UCS_PROFILE_CALL_ALWAYS(uct_rocm_ipc_ep_zcopy, tl_ep, remote_addr,
                                  iov, key, comp, 0);

    UCT_TL_EP_STAT_OP(ucs_derived_of(tl_ep, uct_base_ep_t), GET, ZCOPY,
                      uct_iov_total_length(iov, iovcnt));
    uct_rocm_ipc_trace_data(remote_addr, rkey, "GET_ZCOPY [length %zu]",
                            uct_iov_total_length(iov, iovcnt));

    return ret;
}

ucs_status_t
uct_rocm_ipc_ep_get_device_ep(uct_ep_h tl_ep, uct_device_ep_h *device_ep_p)
{
    uct_rocm_ipc_ep_t *const ep = ucs_derived_of(tl_ep, uct_rocm_ipc_ep_t);
    uct_device_ep_t device_ep;
    ucs_status_t status;
    hsa_status_t hsa_status;
    hsa_amd_memory_pool_t pool;

    if (ep->device_ep != NULL) {
        goto out;
    }

    device_ep.uct_tl_id = UCT_DEVICE_TL_ROCM_IPC;

    /* Get memory pool for device allocation */
    status = uct_rocm_base_get_last_device_pool(&pool);
    if (status != UCS_OK) {
        ucs_error("Failed to get ROCm memory pool");
        goto err;
    }
    /* Allocate device memory for endpoint structure */
    hsa_status = hsa_amd_memory_pool_allocate(pool, sizeof(uct_device_ep_t), 0,
                                              (void**)&ep->device_ep);

    if (hsa_status != HSA_STATUS_SUCCESS) {
        ucs_error("Failed to allocate device endpoint memory: %d", hsa_status);
        status = UCS_ERR_NO_MEMORY;
        goto err;
    }
    /* Copy endpoint structure to device */
    hsa_status = hsa_memory_copy(ep->device_ep, &device_ep,
                                 sizeof(uct_device_ep_t));
    if (hsa_status != HSA_STATUS_SUCCESS) {
        ucs_error("Failed to copy endpoint to device: %d", hsa_status);
        status = UCS_ERR_IO_ERROR;
        goto err_free_mem;
    }

out:
    *device_ep_p = ep->device_ep;
    return UCS_OK;

err_free_mem:
    hsa_amd_memory_pool_free(ep->device_ep);
    ep->device_ep = NULL;
err:
    return status;
}
