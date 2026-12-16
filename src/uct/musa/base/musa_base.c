/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "musa_base.h"

#include <ucs/debug/log.h>
#include <ucs/type/init_once.h>

#include <musa_runtime_api.h>
#include <errno.h>
#include <unistd.h>

static int uct_musa_base_path_missing(const char *path)
{
    return (access(path, F_OK) != 0) && (errno == ENOENT);
}

static unsigned uct_musa_base_init_devices(void)
{
    static ucs_init_once_t init_once = UCS_INIT_ONCE_INITIALIZER;
    static unsigned num_devices      = 0;
    musaError_t error;
    int count;

    UCS_INIT_ONCE(&init_once) {
        /* Avoid the driver's stdout diagnostic on hosts without MUSA.
         * If sysfs is hidden, let the runtime probe the DRM devices. */
        if (uct_musa_base_path_missing("/dev/dri") ||
            (uct_musa_base_path_missing("/sys/module/mtgpu") &&
             (access("/sys/module", F_OK) == 0))) {
            continue;
        }

        error = musaGetDeviceCount(&count);
        if (error != musaSuccess) {
            ucs_debug("musaGetDeviceCount() failed: %s",
                      musaGetErrorString(error));
        } else if (count > 0) {
            num_devices = count;
        }
    }

    return num_devices;
}

ucs_status_t
uct_musa_base_query_md_resources(uct_component_h component,
                                 uct_md_resource_desc_t **resources_p,
                                 unsigned *num_resources_p)
{
    if (uct_musa_base_init_devices() == 0) {
        return uct_md_query_empty_md_resource(resources_p, num_resources_p);
    }

    return uct_md_query_single_md_resource(component, resources_p,
                                           num_resources_p);
}
