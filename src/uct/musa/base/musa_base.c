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
#include <stdint.h>
#include <unistd.h>

#define UCT_MUSA_PCI_BUS_ID_LEN          32
#define UCT_MUSA_SYS_DEVICE_NAME_PRIORITY 10

typedef struct {
    unsigned          num_devices;
    ucs_sys_device_t  sys_devices[UCS_SYS_DEVICE_ID_COUNT];
} uct_musa_base_devices_t;

static int uct_musa_base_path_missing(const char *path)
{
    return (access(path, F_OK) != 0) && (errno == ENOENT);
}

static ucs_sys_device_t uct_musa_base_query_sys_dev(unsigned device)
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
        ucs_debug("device %u: musaDeviceGetPCIBusId() failed: %s", device,
                  musaGetErrorString(err));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    if (!ucs_topo_parse_bus_id(pci_bus_id, &bus_id)) {
        ucs_debug("device %u: failed to parse MUSA PCI bus id \"%s\"", device,
                  pci_bus_id);
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    status = ucs_topo_find_device_by_bus_id_and_user_value(
            &bus_id, (uintptr_t)device, &sys_dev);
    if (status != UCS_OK) {
        ucs_debug("device %u: failed to find PCI bus id %s: %s", device,
                  pci_bus_id, ucs_status_string(status));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    status = ucs_topo_sys_device_set_class(sys_dev, UCS_TOPO_DEVICE_CLASS_ACC);
    if (status != UCS_OK) {
        ucs_debug("device %u: failed to set sys_dev %u class: %s", device,
                  sys_dev, ucs_status_string(status));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    ucs_snprintf_safe(device_name, sizeof(device_name), "GPU%u", device);
    status = ucs_topo_sys_device_set_name(sys_dev, device_name,
                                          UCT_MUSA_SYS_DEVICE_NAME_PRIORITY);
    if (status != UCS_OK) {
        ucs_debug("device %u: failed to set sys_dev %u name %s: %s", device,
                  sys_dev, device_name, ucs_status_string(status));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    status = ucs_topo_sys_device_enable_aux_path(sys_dev);
    if (status != UCS_OK) {
        ucs_debug("device %u: failed to enable aux path for sys_dev %u: %s",
                  device, sys_dev, ucs_status_string(status));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    ucs_debug("MUSA device %u bus id %s is sys_dev %u", device, pci_bus_id,
              sys_dev);
    return sys_dev;
}

static const uct_musa_base_devices_t *uct_musa_base_init_devices(void)
{
    static ucs_init_once_t init_once = UCS_INIT_ONCE_INITIALIZER;
    static uct_musa_base_devices_t devices;
    musaError_t error;
    int count;
    unsigned i;
    int dri_missing;
    int sysfs_missing;
    int mtgpu_missing;

    UCS_INIT_ONCE(&init_once) {
        /* Avoid the driver's stdout diagnostic on hosts without MUSA.
         * If sysfs is hidden, let the runtime probe the DRM devices. */
        dri_missing    = uct_musa_base_path_missing("/dev/dri");
        sysfs_missing  = uct_musa_base_path_missing("/sys/module");
        mtgpu_missing  = !sysfs_missing &&
                         uct_musa_base_path_missing("/sys/module/mtgpu");
        if (dri_missing || mtgpu_missing) {
            if (dri_missing) {
                ucs_debug("MUSA discovery skipped: /dev/dri is unavailable");
            } else {
                ucs_debug("MUSA discovery skipped: mtgpu module is not loaded");
            }
            continue;
        }

        error = musaGetDeviceCount(&count);
        if (error != musaSuccess) {
            ucs_debug("musaGetDeviceCount() failed: %s",
                      musaGetErrorString(error));
        } else if (count > 0) {
            if ((unsigned)count > UCS_SYS_DEVICE_ID_COUNT) {
                ucs_diag("MUSA runtime reports %d devices, limiting to %u",
                         count, UCS_SYS_DEVICE_ID_COUNT);
            }

            devices.num_devices = ucs_min((unsigned)count,
                                          (unsigned)UCS_SYS_DEVICE_ID_COUNT);
            for (i = 0; i < devices.num_devices; ++i) {
                devices.sys_devices[i] = uct_musa_base_query_sys_dev(i);
            }
            ucs_debug("MUSA discovery found %u devices", devices.num_devices);
        }
    }

    return &devices;
}

unsigned uct_musa_base_get_device_count(void)
{
    return uct_musa_base_init_devices()->num_devices;
}

ucs_sys_device_t uct_musa_base_get_sys_dev(unsigned device)
{
    const uct_musa_base_devices_t *devices = uct_musa_base_init_devices();

    if (device >= devices->num_devices) {
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    return devices->sys_devices[device];
}

int uct_musa_base_get_device_by_sys_dev(ucs_sys_device_t sys_dev)
{
    const uct_musa_base_devices_t *devices = uct_musa_base_init_devices();
    unsigned i;

    for (i = 0; i < devices->num_devices; ++i) {
        if ((devices->sys_devices[i] != UCS_SYS_DEVICE_ID_UNKNOWN) &&
            (devices->sys_devices[i] == sys_dev)) {
            return (int)i;
        }
    }

    return -1;
}

ucs_status_t
uct_musa_base_query_md_resources(uct_component_h component,
                                 uct_md_resource_desc_t **resources_p,
                                 unsigned *num_resources_p)
{
    if (uct_musa_base_get_device_count() == 0) {
        return uct_md_query_empty_md_resource(resources_p, num_resources_p);
    }

    return uct_md_query_single_md_resource(component, resources_p,
                                           num_resources_p);
}
