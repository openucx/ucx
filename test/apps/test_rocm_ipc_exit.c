/**
 * Copyright (C) Haohui Mai 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <ucp/api/ucp.h>

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#define _QUOTE(x) #x
#define QUOTE(x)  _QUOTE(x)


/*
 * Exit while a buffer exported by rocm_ipc is still allocated. HIP is loaded
 * with dlopen(), as Python frameworks load it, so ROCr frees its state from
 * exit() handlers. The process must not abort during library teardown.
 */
int main(void)
{
    int (*hip_malloc_f)(void**, size_t);
    ucp_mem_map_params_t mem_params;
    ucp_params_t ucp_params;
    ucp_context_h ucp_context;
    ucs_status_t status;
    ucp_mem_h memh;
    void *hip_handle, *rkey_buffer, *buffer;
    size_t rkey_size;

    hip_handle = dlopen(QUOTE(HIP_LIB_PATH), RTLD_NOW | RTLD_LOCAL);
    if (hip_handle == NULL) {
        printf("SKIP: %s\n", dlerror());
        return EXIT_SUCCESS;
    }

    hip_malloc_f = (int (*)(void**, size_t))dlsym(hip_handle, "hipMalloc");
    if ((hip_malloc_f == NULL) || (hip_malloc_f(&buffer, 1024 * 1024) != 0)) {
        printf("SKIP: no ROCm device\n");
        return EXIT_SUCCESS;
    }

    ucp_params.field_mask = UCP_PARAM_FIELD_FEATURES;
    ucp_params.features   = UCP_FEATURE_RMA;
    status                = ucp_init(&ucp_params, NULL, &ucp_context);
    if (status != UCS_OK) {
        printf("ucp_init failed: %s\n", ucs_status_string(status));
        return EXIT_FAILURE;
    }

    mem_params.field_mask  = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                             UCP_MEM_MAP_PARAM_FIELD_LENGTH |
                             UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE;
    mem_params.address     = buffer;
    mem_params.length      = 1024 * 1024;
    mem_params.memory_type = UCS_MEMORY_TYPE_ROCM;
    status                 = ucp_mem_map(ucp_context, &mem_params, &memh);
    if (status != UCS_OK) {
        printf("ucp_mem_map failed: %s\n", ucs_status_string(status));
        goto out;
    }

    /* Packing the rkey makes rocm_ipc export the buffer */
    status = ucp_rkey_pack(ucp_context, memh, &rkey_buffer, &rkey_size);
    if (status == UCS_OK) {
        ucp_rkey_buffer_release(rkey_buffer);
        printf("SUCCESS\n");
    } else {
        printf("ucp_rkey_pack failed: %s\n", ucs_status_string(status));
    }

    ucp_mem_unmap(ucp_context, memh);
out:
    /* The buffer stays allocated at exit */
    ucp_cleanup(ucp_context);
    return (status == UCS_OK) ? EXIT_SUCCESS : EXIT_FAILURE;
}
