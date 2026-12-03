/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "musa_base.h"

#include <musa_runtime_api.h>

#include <pthread.h>

#include <ucs/debug/log.h>

static pthread_once_t uct_musa_base_once = PTHREAD_ONCE_INIT;
static ucs_status_t  uct_musa_base_init_status;
static unsigned      uct_musa_base_num_devices;

static void uct_musa_base_init_once(void)
{
    int count = 0;
    musaError_t error;

    error = musaGetDeviceCount(&count);
    if (error != musaSuccess) {
        ucs_debug("musaGetDeviceCount failed: %d", error);
        uct_musa_base_init_status = UCS_ERR_IO_ERROR;
        return;
    }

    if (count <= 0) {
        uct_musa_base_init_status = UCS_ERR_NO_DEVICE;
        return;
    }

    uct_musa_base_num_devices = (unsigned)count;
    uct_musa_base_init_status = UCS_OK;
}

ucs_status_t uct_musa_base_get_device_count(unsigned *count_p)
{
    pthread_once(&uct_musa_base_once, uct_musa_base_init_once);
    if (uct_musa_base_init_status != UCS_OK) {
        return uct_musa_base_init_status;
    }

    *count_p = uct_musa_base_num_devices;
    return UCS_OK;
}

ucs_status_t
uct_musa_base_query_md_resources(uct_component_h component,
                                 uct_md_resource_desc_t **resources_p,
                                 unsigned *num_resources_p)
{
    ucs_status_t status;

    status = uct_musa_base_get_device_count(num_resources_p);
    if (status != UCS_OK) {
        ucs_debug("MUSA runtime is unavailable: %s",
                  ucs_status_string(status));
        return uct_md_query_empty_md_resource(resources_p, num_resources_p);
    }

    return uct_md_query_single_md_resource(component, resources_p,
                                           num_resources_p);
}
