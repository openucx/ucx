/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "musa_base.h"

#include <ucs/debug/assert.h>
#include <ucs/debug/log.h>
#include <ucs/sys/string.h>
#include <ucs/type/init_once.h>

#include <musa_runtime_api.h>
#include <unistd.h>

#define UCT_MUSA_PCI_BUS_ID_LEN          32
#define UCT_MUSA_SYS_DEVICE_NAME_PRIORITY 10

ucs_sys_device_t uct_musa_base_get_sys_dev(int device)
{
    ucs_sys_bus_id_t bus_id;
    ucs_sys_device_t sys_dev;
    char pci_bus_id[UCT_MUSA_PCI_BUS_ID_LEN];
    ucs_status_t status;
    musaError_t err;

    /* MUSA runtime exposes the PCI location only as a
     * "domain:bus:slot.function" string (no per-attribute query). */
    err = musaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device);
    if (err != musaSuccess) {
        ucs_debug("failed to get PCI bus id of musa device %d: %s", device,
                  musaGetErrorString(err));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    if (!ucs_topo_parse_bus_id(pci_bus_id, &bus_id)) {
        ucs_debug("failed to parse PCI bus id %s of musa device %d",
                  pci_bus_id, device);
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    status = ucs_topo_find_device_by_bus_id_and_user_value(&bus_id, device,
                                                           &sys_dev);
    if (status != UCS_OK) {
        ucs_debug("failed to add musa device %d bus id %s to the topology: %s",
                  device, pci_bus_id, ucs_status_string(status));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    status = ucs_topo_sys_device_set_class(sys_dev, UCS_TOPO_DEVICE_CLASS_ACC);
    if (status != UCS_OK) {
        ucs_debug("failed to set class for musa device %d sys_dev %u: %s",
                  device, sys_dev, ucs_status_string(status));
        return UCS_SYS_DEVICE_ID_UNKNOWN;
    }

    return sys_dev;
}

static unsigned uct_musa_base_init_devices(void)
{
    static ucs_init_once_t init_once = UCS_INIT_ONCE_INITIALIZER;
    static unsigned num_devices;
    musaError_t error;
    ucs_sys_device_t sys_dev;
    ucs_status_t status;
    char device_name[10];
    int count, device;

    UCS_INIT_ONCE(&init_once) {
        /* The MUSA runtime prints to stdout when it cannot use a device */
        if (access("/sys/module/mtgpu", F_OK) != 0) {
            ucs_debug("skipping musa device discovery: "
                      "mtgpu module is not loaded");
            continue;
        }

        if (access("/dev/dri", F_OK) != 0) {
            ucs_debug("skipping musa device discovery: "
                      "/dev/dri does not exist");
            continue;
        }

        error = musaGetDeviceCount(&count);
        if (error != musaSuccess) {
            ucs_debug("musaGetDeviceCount() failed: %s",
                      musaGetErrorString(error));
            continue;
        }

        if (count <= 0) {
            ucs_debug("found no musa devices");
            continue;
        }

        num_devices = count;
        for (device = 0; device < count; ++device) {
            sys_dev = uct_musa_base_get_sys_dev(device);
            if (sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
                ucs_diag("failed to initialize musa device %d", device);
                continue;
            }

            ucs_snprintf_safe(device_name, sizeof(device_name), "GPU%d",
                              device);
            status = ucs_topo_sys_device_set_name(
                    sys_dev, device_name, UCT_MUSA_SYS_DEVICE_NAME_PRIORITY);
            if (status != UCS_OK) {
                ucs_debug("failed to set name %s for musa device %d "
                          "sys_dev %u: %s",
                          device_name, device, sys_dev,
                          ucs_status_string(status));
            }
            ucs_assert_always(status == UCS_OK);
        }

        ucs_debug("found %u musa devices", num_devices);
    }

    return num_devices;
}

int uct_musa_base_get_device_by_sys_dev(ucs_sys_device_t sys_dev)
{
    uintptr_t user_value;
    unsigned num_devices;

    user_value = ucs_topo_sys_device_get_user_value(sys_dev);
    if (user_value == UCS_SYS_DEVICE_USER_VALUE_EMPTY) {
        return -1;
    }

    /*
     * Topology user values are shared by GPU backends. Validate the MUSA
     * ordinal against its PCI mapping before returning it.
     */
    num_devices = uct_musa_base_init_devices();
    if (user_value >= (uintptr_t)num_devices) {
        return -1;
    }

    if (uct_musa_base_get_sys_dev((int)user_value) != sys_dev) {
        return -1;
    }

    return (int)user_value;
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
