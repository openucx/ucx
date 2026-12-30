/*
 * Copyright (C) Intel Corporation, 2023-2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef ZE_BASE_H
#define ZE_BASE_H

#include <ucs/type/status.h>
#include <ucs/sys/topo/base/topo.h>
#include <uct/base/uct_iface.h>
#include <uct/base/uct_md.h>

#include <level_zero/ze_api.h>


#define UCT_ZE_FUNC(_func, _log_level) \
    ({ \
        ucs_status_t _status = UCS_OK; \
        do { \
            ze_result_t _ret = (_func); \
            if (_ret == ZE_RESULT_NOT_READY) { \
                _status = UCS_INPROGRESS; \
            } else if (_ret != ZE_RESULT_SUCCESS) { \
                ucs_log((_log_level), "%s failed: 0x%x", \
                        UCS_PP_MAKE_STRING(_func), _ret); \
                _status = UCS_ERR_IO_ERROR; \
            } \
        } while (0); \
        _status; \
    })

#define UCT_ZE_FUNC_LOG_ERR(_func)   UCT_ZE_FUNC(_func, UCS_LOG_LEVEL_ERROR)
#define UCT_ZE_FUNC_LOG_DEBUG(_func) UCT_ZE_FUNC(_func, UCS_LOG_LEVEL_DEBUG)

#define UCT_ZE_MAX_SUBDEVICES 8

/* Level Zero device (root device) with sub-devices */
typedef struct {
    ze_device_handle_t     root_device;
    ze_device_properties_t device_props;
    ucs_sys_device_t       sys_dev;
    int                    num_subdevices;
    ze_device_handle_t     subdevices[UCT_ZE_MAX_SUBDEVICES];
    int                    device_index;
} uct_ze_device_t;


/* Level Zero sub-device descriptor */
typedef struct {
    const uct_ze_device_t *device;
    int                   subdevice_idx;
    int                   global_id;
} uct_ze_subdevice_t;


ze_result_t uct_ze_base_init(void);

ze_driver_handle_t uct_ze_base_get_driver(void);

const uct_ze_subdevice_t *uct_ze_base_get_subdevice_by_global_id(int global_id);

ze_device_handle_t uct_ze_base_get_device_handle_from_subdevice(
        const uct_ze_subdevice_t *subdevice);

ucs_sys_device_t uct_ze_base_get_sys_dev_from_handle(ze_device_handle_t device);

/* Engine which runs memory copies: the driver recommends a copy engine for
 * copies to host or to another device, where they do not compete with the
 * application's kernels, and keeps copies within one device on the compute
 * engine, which can be faster for cache-resident same-device copies */
typedef enum {
    UCT_ZE_ENGINE_COPY,
    UCT_ZE_ENGINE_COMPUTE
} uct_ze_engine_t;

/* Name of an engine, for logs */
const char *uct_ze_base_engine_name(uct_ze_engine_t engine);

/* Find the queue group to run memory copies on an engine of a device: for the
 * copy engine a dedicated copy engine group if the device has one, or else
 * any group which can copy; for the compute engine a group with both the
 * compute and the copy flag. A failure is logged at log_level, as the caller
 * may be able to continue without the group. num_queues_p may be NULL. */
ucs_status_t
uct_ze_base_get_queue_ordinal(ze_device_handle_t device, uct_ze_engine_t engine,
                              ucs_log_level_t log_level, uint32_t *ordinal_p,
                              uint32_t *num_queues_p);

/* Get root device handle by ordinal, returns NULL if out of range */
ze_device_handle_t uct_ze_base_get_device(int ordinal);

/* Get an IPC handle of the allocation which contains ptr with a duplicate of
 * its fd, and return the handle to the driver. On success the caller owns the
 * duplicate and has to close it. The handle is only a copy of the data: its own
 * fd must not be used, as the driver may have closed it. A failure to get the
 * handle is logged at log_level, as the caller may be able to continue. */
ucs_status_t
uct_ze_base_dup_ipc_handle(ze_context_handle_t context, const void *ptr,
                           ucs_log_level_t log_level,
                           ze_ipc_mem_handle_t *ipc_handle_p, int *dup_fd_p);

/* Get the fd number which is stored in an IPC handle */
int uct_ze_base_get_ipc_handle_fd(const ze_ipc_mem_handle_t *ipc_handle);

/* Get a DMA-BUF of the allocation which contains ptr. On success the caller
 * owns the fd and has to close it, unless it is UCT_DMABUF_FD_INVALID because
 * the driver did not provide one. */
ucs_status_t uct_ze_base_export_dmabuf(ze_context_handle_t context,
                                       const void *ptr, int *dmabuf_fd_p);


int uct_ze_base_get_num_devices(void);


ucs_status_t
uct_ze_base_query_md_resources(uct_component_h component,
                               uct_md_resource_desc_t **resources_p,
                               unsigned *num_resources_p);

ucs_status_t uct_ze_base_query_devices(uct_md_h md,
                                       uct_tl_device_resource_t **tl_devices_p,
                                       unsigned *num_tl_devices_p);

ucs_status_t
uct_ze_base_query_devices_common(uct_md_h md, uct_device_type_t dev_type,
                                 uct_tl_device_resource_t **tl_devices_p,
                                 unsigned *num_tl_devices_p);

#endif
