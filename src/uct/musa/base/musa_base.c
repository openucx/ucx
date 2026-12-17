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
#include <ucs/sys/string.h>
#include <ucs/type/init_once.h>

#include <musa_runtime_api.h>
#include <errno.h>
#include <unistd.h>

#define UCT_MUSA_PCI_BUS_ID_LEN          32
#define UCT_MUSA_SYS_DEVICE_NAME_PRIORITY 10

static ucs_sys_device_t uct_musa_base_sys_devices[UCS_SYS_DEVICE_ID_COUNT];

static int uct_musa_base_path_missing(const char *path)
{
    return (access(path, F_OK) != 0) && (errno == ENOENT);
}

static ucs_status_t
uct_musa_base_query_sys_dev(unsigned device, ucs_sys_device_t *sys_dev_p);

static unsigned uct_musa_base_init_devices(void)
{
    static ucs_init_once_t init_once = UCS_INIT_ONCE_INITIALIZER;
    static unsigned num_devices      = 0;
    musaError_t error;
    int count;
    unsigned i;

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
            num_devices = ucs_min((unsigned)count, UCS_SYS_DEVICE_ID_COUNT);
            for (i = 0; i < num_devices; ++i) {
                uct_musa_base_sys_devices[i] = UCS_SYS_DEVICE_ID_UNKNOWN;
                uct_musa_base_query_sys_dev(i, &uct_musa_base_sys_devices[i]);
            }
        }
    }

    return num_devices;
}

ucs_status_t uct_musa_base_get_device_count(unsigned *count_p)
{
    unsigned count = uct_musa_base_init_devices();

    if (count == 0) {
        return UCS_ERR_NO_DEVICE;
    }

    *count_p = count;
    return UCS_OK;
}

ucs_status_t
uct_musa_base_get_sys_dev(unsigned device, ucs_sys_device_t *sys_dev_p)
{
    if ((device >= uct_musa_base_init_devices()) ||
        (uct_musa_base_sys_devices[device] == UCS_SYS_DEVICE_ID_UNKNOWN)) {
        return UCS_ERR_NO_DEVICE;
    }

    *sys_dev_p = uct_musa_base_sys_devices[device];
    return UCS_OK;
}

ucs_status_t
uct_musa_base_get_device_by_sys_dev(ucs_sys_device_t sys_dev, int *device_p)
{
    return uct_musa_lookup_device_by_sys_dev(uct_musa_base_sys_devices,
                                             uct_musa_base_init_devices(),
                                             sys_dev, device_p);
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

static ucs_status_t
uct_musa_base_query_sys_dev(unsigned device, ucs_sys_device_t *sys_dev_p)
{
    ucs_sys_bus_id_t bus_id;
    ucs_sys_device_t sys_dev;
    char pci_bus_id[UCT_MUSA_PCI_BUS_ID_LEN];
    char device_name[10];
    ucs_status_t status;
    musaError_t err;

    /* MUSA runtime exposes the PCI location only as a
     * "domain:bus:slot.function" string (no per-attribute query). */
    err = musaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), (int)device);
    if (err != musaSuccess) {
        ucs_debug("musaDeviceGetPCIBusId() failed for device %u: %s", device,
                  musaGetErrorString(err));
        return UCS_ERR_INVALID_PARAM;
    }

    if (!uct_musa_parse_pci_bus_id(pci_bus_id, &bus_id)) {
        ucs_debug("failed to parse MUSA PCI bus id \"%s\"", pci_bus_id);
        return UCS_ERR_INVALID_PARAM;
    }

    status = ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev);
    if (status != UCS_OK) {
        return status;
    }

    status = ucs_topo_sys_device_set_class(sys_dev, UCS_TOPO_DEVICE_CLASS_ACC);
    if (status != UCS_OK) {
        return status;
    }

    ucs_snprintf_safe(device_name, sizeof(device_name), "GPU%u", device);
    status = ucs_topo_sys_device_set_name(sys_dev, device_name,
                                          UCT_MUSA_SYS_DEVICE_NAME_PRIORITY);
    if (status != UCS_OK) {
        return status;
    }

    status = ucs_topo_sys_device_enable_aux_path(sys_dev);
    if (status != UCS_OK) {
        return status;
    }

    *sys_dev_p = sys_dev;
    return UCS_OK;
}
