/*
 * Copyright (C) Advanced Micro Devices, Inc. 2019-2026. ALL RIGHTS RESERVED.
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "rocm_ipc_md.h"
#include "rocm_ipc_cache.h"

#include <uct/rocm/base/rocm_base.h>
#include <uct/api/v2/uct_v2.h>
#include <uct/api/device/uct_device_types.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/ptr_arith.h>

#include <unistd.h>


static ucs_config_field_t uct_rocm_ipc_md_config_table[] = {
    {"", "", NULL,
     ucs_offsetof(uct_rocm_ipc_md_config_t, super),
     UCS_CONFIG_TYPE_TABLE(uct_md_config_table)},

    {NULL}
};

static ucs_status_t uct_rocm_ipc_md_query(uct_md_h md, uct_md_attr_v2_t *md_attr)
{
    uct_md_base_md_query(md_attr);
    md_attr->rkey_packed_size = sizeof(uct_rocm_ipc_key_t);
    md_attr->flags            = UCT_MD_FLAG_REG | UCT_MD_FLAG_NEED_RKEY |
                                UCT_MD_FLAG_INVALIDATE |
                                UCT_MD_FLAG_INVALIDATE_RMA |
                                UCT_MD_FLAG_INVALIDATE_AMO |
                                UCT_MD_FLAG_IPC_MEMTYPE_COPY;
    md_attr->reg_mem_types    = UCS_BIT(UCS_MEMORY_TYPE_ROCM);
    md_attr->cache_mem_types  = UCS_BIT(UCS_MEMORY_TYPE_ROCM);
    md_attr->access_mem_types = UCS_BIT(UCS_MEMORY_TYPE_ROCM);

    /* TODO: get accurate number */
    md_attr->reg_cost         = ucs_linear_func_make(9e-9, 0);
    return UCS_OK;
}

static ucs_status_t
uct_rocm_ipc_mkey_pack(uct_md_h uct_md, uct_mem_h memh, void *address,
                       size_t length, const uct_md_mkey_pack_params_t *params,
                       void *mkey_buffer)
{
    uct_rocm_ipc_key_t *packed = mkey_buffer;
    uct_rocm_ipc_key_t *key    = memh;

    /* A VMM key covers its whole mapping, or the registered range when it has
     * no handle, so the packed range is always within
     * [key->address, +key->length). The v1 uct_md_mkey_pack() passes the
     * NULL/SIZE_MAX sentinel, so skip it there. */
    ucs_assertv(!key->is_vmm ||
                ((address == NULL) && (length == SIZE_MAX)) ||
                (((uintptr_t)address >= key->address) &&
                 (((uintptr_t)address + length) <=
                  (key->address + key->length))),
                "VMM rkey range [%p, +0x%zx) exceeds mapping [0x%lx, +0x%zx)",
                address, length, (unsigned long)key->address, key->length);

    *packed = *key;

    /* Mark VMM keys for wire-compat so legacy peers are not misread; see
     * UCT_ROCM_IPC_RKEY_FLAG_VMM. */
    if (packed->is_vmm) {
        ucs_assertv_always(!(packed->pid & UCT_ROCM_IPC_RKEY_FLAG_VMM),
                           "pid=%d", packed->pid);
        packed->pid |= UCT_ROCM_IPC_RKEY_FLAG_VMM;
    }

    return UCS_OK;
}

static ucs_status_t uct_rocm_ipc_pack_key(void *address, size_t length,
                                          uct_rocm_ipc_key_t *key)
{
    void *base_ptr = NULL;
    size_t size    = 0;
    hsa_status_t hsa_status;
    ucs_status_t status;
    hsa_agent_t agent;
    hsa_amd_pointer_type_t mem_type;

    hsa_status = uct_rocm_base_get_ptr_info(address, length, &base_ptr, &size,
                                            &mem_type, &agent, NULL);
    if ((hsa_status != HSA_STATUS_SUCCESS) ||
        (mem_type == HSA_EXT_POINTER_TYPE_UNKNOWN)) {
        ucs_error("failed to get base ptr for %p/%lx, ROCm returned %p/%lx",
                   address, length, base_ptr, size);
        return UCS_ERR_INVALID_ADDR;
    }

    if (uct_rocm_base_is_vmem_type(mem_type)) {
        void *vmm_base;
        size_t vmm_size;
        uint64_t vmm_reg_id;

        /* A VMM buffer that cannot be exported is registered without an IPC
         * handle, and the peer drops rocm_ipc for it in rkey_unpack(), so UCP
         * uses another transport for this buffer instead of failing the
         * whole registration. */
        key->vmm.fd = -1;

        /* hsa_amd_pointer_info() reports agentBaseAddress as the queried pointer
         * for VMEM, not the hsa_amd_vmem_map() base that
         * hsa_amd_vmem_retain_alloc_handle() requires. Resolve the true base
         * (and a stable per-live-mapping reg_id) from the vmm registry; a miss
         * means the mapping base is unknown. */
        if (uct_rocm_base_vmm_lookup_base(address, &vmm_base, &vmm_size,
                                          &vmm_reg_id) != UCS_OK) {
            ucs_debug("VMM buffer %p not in registry; registering it without "
                      "an IPC handle", address);
        } else if (((uintptr_t)address + length) >
                   ((uintptr_t)vmm_base + vmm_size)) {
            /* A buffer that straddles a vmem_map boundary (e.g. a pool
             * allocator that maps a large reservation in adjacent chunks)
             * cannot be described by a single exported handle. */
            ucs_debug("VMM buffer [%p, +0x%zx) straddles mapping "
                      "[%p, +0x%zx); registering it without an IPC handle",
                      address, length, vmm_base, vmm_size);
        } else if (uct_rocm_base_vmm_is_pooled(vmm_base, vmm_size)) {
            /* Importing a pooled buffer's many chunks over IPC starts failing
             * past a point, so keep IPC for standalone mappings. */
            ucs_debug("VMM buffer [%p, +0x%zx) is a pooled chunk; registering "
                      "it without an IPC handle", address, length);
        } else if (uct_rocm_base_vmm_export_fd(vmm_base, &key->vmm.fd) !=
                   UCS_OK) {
            /* The fd is undefined after a failed export */
            key->vmm.fd = -1;
        } else {
            key->vmm.reg_id = vmm_reg_id;
            base_ptr        = vmm_base;
            size            = vmm_size;
        }

        if (key->vmm.fd < 0) {
            base_ptr = address;
            size     = length;
        }
    } else {
        hsa_status = hsa_amd_ipc_memory_create(base_ptr, size, &key->ipc);
        if (hsa_status != HSA_STATUS_SUCCESS) {
            ucs_error("Failed to create ipc for %p/%lx", address, length);
            return UCS_ERR_INVALID_ADDR;
        }
    }

    key->address = (uintptr_t)base_ptr;
    key->length  = size;
    key->dev_num = uct_rocm_base_get_dev_num(agent);
    key->is_vmm  = uct_rocm_base_is_vmem_type(mem_type);
    key->pid     = getpid();
    key->pid_ns  = ucs_sys_get_ns(UCS_SYS_NS_TYPE_PID);

    /* One IPC signal per allocation; every importer of this key watches it. */
    memset(&key->ipc_signal, 0, sizeof(key->ipc_signal));
    if (!uct_rocm_ipc_key_has_handle(key)) {
        return UCS_OK;
    }

    status = uct_rocm_ipc_export_add(key->address, key->length,
                                     &key->ipc_signal);
    if (status != UCS_OK) {
        ucs_diag("failed to export rocm ipc invalidation signal for %p: %s",
                 address, ucs_status_string(status));
        memset(&key->ipc_signal, 0, sizeof(key->ipc_signal));
    }

    return UCS_OK;
}

static ucs_status_t
uct_rocm_ipc_mem_reg(uct_md_h md, void *address, size_t length,
                     const uct_md_mem_reg_params_t *params, uct_mem_h *memh_p)
{
    uct_rocm_ipc_key_t *key;
    ucs_status_t status;

    /* The key is packed as is, so its padding must be defined as well */
    key = ucs_calloc(1, sizeof(*key), "uct_rocm_ipc_key_t");
    if (NULL == key) {
        ucs_error("Failed to allocate memory for uct_rocm_ipc_key_t");
        return UCS_ERR_NO_MEMORY;
    }

    status = uct_rocm_ipc_pack_key(address, length, key);
    if (status != UCS_OK) {
        ucs_free(key);
        return status;
    }

    *memh_p = key;

    return UCS_OK;
}

static ucs_status_t
uct_rocm_ipc_mem_dereg(uct_md_h md,
                       const uct_md_mem_dereg_params_t *params)
{
    uct_rocm_ipc_key_t *mem_hndl;

    UCT_MD_MEM_DEREG_CHECK_PARAMS(params, 0);

    /* The IPC signal is owned by the export table and stays until free. */
    mem_hndl = params->memh;
    /* The exported dmabuf fd is owned by this registration. */
    if (mem_hndl->is_vmm && (mem_hndl->vmm.fd >= 0)) {
        close(mem_hndl->vmm.fd);
    }
    ucs_free(mem_hndl);
    return UCS_OK;
}

static ucs_status_t
uct_rocm_ipc_md_mem_elem_pack(uct_md_h md_h, uct_mem_h memh, uct_rkey_t rkey,
                              uct_device_mem_elem_t *mem_elem_p,
                              void **release_handle_p)
{
    uct_rocm_ipc_unpacked_rkey_t *unpacked =
            ucs_derived_of((uct_rocm_ipc_key_t*)rkey,
                           uct_rocm_ipc_unpacked_rkey_t);
    uct_rocm_ipc_device_mem_element_t *rocm_ipc_mem_element =
            (uct_rocm_ipc_device_mem_element_t*)mem_elem_p;
    uct_rocm_ipc_cache_region_t *region;
    void *mapped_addr;
    ucs_status_t status;

    /* GPU kernels use the mapping directly, so it must outlive the element */
    status = uct_rocm_ipc_cache_map_memhandle(&unpacked->super, &mapped_addr,
                                              &region);
    if (status != UCS_OK) {
        ucs_error("Failed to map IPC handle: %s", ucs_status_string(status));
        return status;
    }

    /* Calculate offset: base_address - mapped_address */
    rocm_ipc_mem_element->mapped_offset =
            UCS_PTR_BYTE_DIFF(unpacked->super.address, mapped_addr);

    ucs_trace("rocm_ipc mem_elem_pack: key_addr=%p mapped=%p offset=%ld",
              (void*)unpacked->super.address, mapped_addr,
              rocm_ipc_mem_element->mapped_offset);

    *release_handle_p = region;
    return UCS_OK;
}

static void uct_rocm_ipc_md_mem_elem_release(uct_md_h md, void *release_handle)
{
    uct_rocm_ipc_cache_unpin(release_handle);
}

static ucs_status_t
uct_rocm_ipc_md_open(uct_component_h component, const char *md_name,
                     const uct_md_config_t *uct_md_config, uct_md_h *md_p)
{
    static uct_md_ops_t md_ops = {
        .close              = (uct_md_close_func_t)ucs_empty_function,
        .query              = uct_rocm_ipc_md_query,
        .mem_alloc          = (uct_md_mem_alloc_func_t)
                ucs_empty_function_return_unsupported,
        .mem_free           = (uct_md_mem_free_func_t)
                ucs_empty_function_return_unsupported,
        .mem_advise         = (uct_md_mem_advise_func_t)
                ucs_empty_function_return_unsupported,
        .mem_reg            = uct_rocm_ipc_mem_reg,
        .mem_dereg          = uct_rocm_ipc_mem_dereg,
        .mem_query          = (uct_md_mem_query_func_t)
                ucs_empty_function_return_unsupported,
        .mkey_pack          = uct_rocm_ipc_mkey_pack,
        .mem_elem_pack      = uct_rocm_ipc_md_mem_elem_pack,
        .mem_attach         = (uct_md_mem_attach_func_t)
                ucs_empty_function_return_unsupported,
        .detect_memory_type = (uct_md_detect_memory_type_func_t)
                ucs_empty_function_return_unsupported,
        .mem_elem_release   = uct_rocm_ipc_md_mem_elem_release
    };
    static uct_md_t md         = {
        .ops       = &md_ops,
        .component = &uct_rocm_ipc_component.super,
    };

    uct_rocm_ipc_export_init();
    /* pidfd_getfd() import requires passing the peer's ptrace check. */
    ucs_sys_pidfd_enable_peers();
    *md_p = &md;
    return UCS_OK;
}

static ucs_status_t
uct_rocm_ipc_rkey_unpack(uct_component_t *component, const void *rkey_buffer,
                         const uct_rkey_unpack_params_t *params,
                         uct_rkey_t *rkey_p, void **handle_p)
{
    uct_rocm_ipc_key_t *packed = (uct_rocm_ipc_key_t *)rkey_buffer;
    uct_rocm_ipc_unpacked_rkey_t *unpacked;

    unpacked = ucs_malloc(sizeof(*unpacked), "uct_rocm_ipc_unpacked_rkey_t");
    if (NULL == unpacked) {
        ucs_error("Failed to allocate memory for uct_rocm_ipc_unpacked_rkey_t");
        return UCS_ERR_NO_MEMORY;
    }

    unpacked->super       = *packed;
    unpacked->region      = NULL;
    unpacked->mapped_addr = NULL;

    /* Derive is_vmm from the wire flag (a legacy key leaves it clear) and
     * restore pid before it is used as a cache key / for pidfd_open. */
    unpacked->super.is_vmm = !!(unpacked->super.pid & UCT_ROCM_IPC_RKEY_FLAG_VMM);
    unpacked->super.pid   &= ~UCT_ROCM_IPC_RKEY_FLAG_VMM;

    if (!uct_rocm_ipc_key_has_handle(&unpacked->super)) {
        /* Only this remote buffer is not accessible over rocm_ipc */
        ucs_free(unpacked);
        return UCS_ERR_UNSUPPORTED;
    }

    /* Map eagerly so an import failure drops the rocm_ipc lane here and UCP
     * falls back, instead of failing the put/get later. */
    if (unpacked->super.is_vmm) {
        ucs_status_t status = uct_rocm_ipc_cache_map_memhandle(
                &unpacked->super, &unpacked->mapped_addr, &unpacked->region);
        if (status != UCS_OK) {
            ucs_free(unpacked);
            return UCS_ERR_UNREACHABLE;
        }
    }

    *handle_p             = NULL;
    *rkey_p               = (uintptr_t)unpacked;

    return UCS_OK;
}

static ucs_status_t uct_rocm_ipc_rkey_release(uct_component_t *component,
                                              uct_rkey_t rkey, void *handle)
{
    uct_rocm_ipc_unpacked_rkey_t *unpacked =
            ucs_derived_of((uct_rocm_ipc_key_t*)rkey,
                           uct_rocm_ipc_unpacked_rkey_t);

    ucs_assert(NULL == handle);
    if (unpacked->region != NULL) {
        uct_rocm_ipc_cache_unpin(unpacked->region);
    }
    ucs_free(unpacked);
    return UCS_OK;
}

ucs_status_t uct_rocm_ipc_rkey_ptr(uct_component_t *component, uct_rkey_t rkey,
                                   void *handle, uint64_t raddr, void **laddr_p)
{
    uct_rocm_ipc_unpacked_rkey_t *unpacked =
            ucs_derived_of((uct_rocm_ipc_key_t*)rkey,
                           uct_rocm_ipc_unpacked_rkey_t);
    ptrdiff_t offset;
    ucs_status_t status;

    /* The returned address is valid until the rkey is released */
    if (unpacked->region == NULL) {
        status = uct_rocm_ipc_cache_map_memhandle(&unpacked->super,
                                                  &unpacked->mapped_addr,
                                                  &unpacked->region);
        if (status != UCS_OK) {
            ucs_error("Failed to map IPC handle: %s",
                      ucs_status_string(status));
            return status;
        }
    }

    /* Calculate offset from base address */
    offset   = UCS_PTR_BYTE_DIFF(unpacked->super.address, raddr);
    *laddr_p = UCS_PTR_BYTE_OFFSET(unpacked->mapped_addr, offset);

    ucs_trace("rocm_ipc rkey_ptr: raddr=%p mapped=%p offset=%ld laddr=%p",
              (void*)raddr, unpacked->mapped_addr, offset, *laddr_p);

    return UCS_OK;
}

uct_rocm_ipc_component_t uct_rocm_ipc_component = {
    .super = {.query_md_resources = uct_rocm_base_query_md_resources,
              .md_open            = uct_rocm_ipc_md_open,
              .cm_open            = (uct_component_cm_open_func_t)
                                 ucs_empty_function_return_unsupported,
              .rkey_unpack        = uct_rocm_ipc_rkey_unpack,
              .rkey_ptr           = uct_rocm_ipc_rkey_ptr,
              .rkey_release       = uct_rocm_ipc_rkey_release,
              .rkey_compare       = uct_base_rkey_compare,
              .name               = "rocm_ipc",
              .md_config =
                      {
                              .name   = "ROCm-IPC memory domain",
                              .prefix = "ROCM_IPC_MD_",
                              .table  = uct_rocm_ipc_md_config_table,
                              .size   = sizeof(uct_rocm_ipc_md_config_t),
                      },
              .cm_config   = UCS_CONFIG_EMPTY_GLOBAL_LIST_ENTRY,
              .tl_list     = UCT_COMPONENT_TL_LIST_INITIALIZER(
                      &uct_rocm_ipc_component.super),
              .flags       = 0,
              .md_vfs_init = (uct_component_md_vfs_init_func_t)
                      ucs_empty_function}
};
UCT_COMPONENT_REGISTER(&uct_rocm_ipc_component.super);
