/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "ucp_gpu_nic_assignment.h"

#include <ucs/arch/cpu.h>
#include <ucs/datastruct/string_buffer.h>
#include <ucs/debug/assert.h>
#include <ucs/debug/log.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/sys/compiler.h>

#include <string.h>


#define UCP_GPU_NIC_STRING_BUFFERS_ONSTACK(_var, _capacity) \
    UCS_STRING_BUFFER_ONSTACK(UCS_PP_TOKENPASTE(_var, _names), (_capacity)); \
    UCS_STRING_BUFFER_ONSTACK(UCS_PP_TOKENPASTE(_var, _sys_devs), (_capacity)); \
    ucp_nics_string_buffers_t _var = {&UCS_PP_TOKENPASTE(_var, _names), \
                                      &UCS_PP_TOKENPASTE(_var, _sys_devs), 0}


typedef struct {
    ucs_string_buffer_t *names;
    ucs_string_buffer_t *sys_devs;
    size_t              count;
} ucp_nics_string_buffers_t;


/* What flip and round_robin rotate over the GPUs of a group, or shared if
 * every GPU of the group gets all functions */
typedef enum {
    UCP_GPU_NIC_ASSIGNMENT_UNIT_NIC,
    UCP_GPU_NIC_ASSIGNMENT_UNIT_FUNCTION,
    UCP_GPU_NIC_ASSIGNMENT_UNIT_SHARED
} ucp_gpu_nic_assignment_unit_t;


static const char *ucp_gpu_nic_assignment_unit_names[] = {
    [UCP_GPU_NIC_ASSIGNMENT_UNIT_NIC]      = "nic",
    [UCP_GPU_NIC_ASSIGNMENT_UNIT_FUNCTION] = "function",
    [UCP_GPU_NIC_ASSIGNMENT_UNIT_SHARED]   = "shared"
};


int ucp_gpu_nic_assignment_is_vera_rubin(void)
{
    const unsigned num_devices = ucs_topo_num_devices();
    unsigned num_gpus          = 0;
    ucs_sys_device_t sys_dev;
    unsigned i;

    if (ucs_arch_get_cpu_model() != UCS_CPU_MODEL_NVIDIA_VERA) {
        ucs_debug("cpu model %s is not vera", ucs_cpu_model_name());
        return 0;
    }

    if (ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_ACC)) {
        ucs_diag("gpu discovery is incomplete, cannot detect vera rubin");
        return 0;
    }

    for (i = 0; i < num_devices; ++i) {
        sys_dev = (ucs_sys_device_t)i;
        if (ucs_topo_sys_device_get_class(sys_dev) !=
            UCS_TOPO_DEVICE_CLASS_ACC) {
            continue;
        }

        if (!(ucs_topo_sys_device_get_flags(sys_dev) &
              UCS_TOPO_DEVICE_FLAG_RUBIN)) {
            ucs_diag("gpu %s is not rubin",
                     ucs_topo_sys_device_get_name(sys_dev));
            return 0;
        }

        ++num_gpus;
    }

    if (num_gpus == 0) {
        ucs_debug("no gpus found");
        return 0;
    }

    return 1;
}

static size_t
ucp_gpu_nic_assignment_get_gpu_idx(ucp_gpu_nic_assignment_mode_t mode,
                                   size_t num_gpus, size_t unit_idx)
{
    size_t gpu_idx, leg;

    ucs_assert(num_gpus > 0);

    gpu_idx = unit_idx % num_gpus;
    if (mode == UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN) {
        return gpu_idx;
    }

    ucs_assertv(mode == UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP, "invalid mode: %d",
                (int)mode);
    leg = unit_idx / num_gpus;
    if ((leg % 2) != 0) {
        gpu_idx = num_gpus - 1 - gpu_idx;
    }

    return gpu_idx;
}

const ucs_sys_device_bitmap_t *
ucp_gpu_nic_assignment_lookup(const ucp_gpu_nic_assignment_t *assignment,
                              ucs_sys_device_t gpu_sys_dev)
{
    uint8_t nic_sys_dev_bitmap_idx;

    ucs_assert(assignment != NULL);

    if (gpu_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
        return NULL;
    }

    nic_sys_dev_bitmap_idx = assignment->bitmap_idx_by_gpu_sys_dev[gpu_sys_dev];
    if (nic_sys_dev_bitmap_idx == UCP_GPU_NIC_BITMAP_INDEX_INVALID) {
        return NULL;
    }

    ucs_assertv(nic_sys_dev_bitmap_idx < assignment->num_bitmaps,
                "invalid nic_sys_dev_bitmap_idx %u (num_bitmaps: %zu) assigned "
                "to gpu_sys_dev %u",
                nic_sys_dev_bitmap_idx, assignment->num_bitmaps, gpu_sys_dev);

    return &assignment->nic_sys_dev_bitmaps[nic_sys_dev_bitmap_idx];
}

static void ucp_gpu_nic_assignment_append_device_names(
        const ucs_topo_group_element_t *element, ucs_string_buffer_t *strb)
{
    size_t i;

    ucs_assertv((element->num_sys_devs > 0) &&
                        (element->num_sys_devs <=
                         UCS_TOPO_MAX_SYS_DEVS_PER_ELEMENT),
                "invalid num_sys_devs: %zu", element->num_sys_devs);

    for (i = 0; i < element->num_sys_devs; ++i) {
        ucs_string_buffer_appendf(strb, "%s/",
                                  ucs_topo_sys_device_get_name(
                                          element->sys_devs[i]));
    }
    ucs_string_buffer_rtrim(strb, "/");
}

static void
ucp_gpu_nic_assignment_append_nic(const ucs_topo_group_element_t *nic,
                                  ucp_nics_string_buffers_t *strbs)
{
    if (strbs->count > 0) {
        ucs_string_buffer_appendf(strbs->names, ", ");
        ucs_string_buffer_appendf(strbs->sys_devs, ", ");
    }

    ++strbs->count;

    ucp_gpu_nic_assignment_append_device_names(nic, strbs->names);
    ucs_string_buffer_append_array(strbs->sys_devs, "/", "%hhu", nic->sys_devs,
                                   nic->num_sys_devs);
}

/* Appends a single PCI function of a NIC to the string buffers */
static void
ucp_gpu_nic_assignment_append_function(ucs_sys_device_t function_sys_dev,
                                       ucp_nics_string_buffers_t *strbs)
{
    ucs_topo_group_element_t function;

    function.sys_devs[0]  = function_sys_dev;
    function.num_sys_devs = 1;
    ucp_gpu_nic_assignment_append_nic(&function, strbs);
}

static void
ucp_gpu_nic_assignment_log_gpu(const ucp_gpu_nic_assignment_t *assignment,
                               const ucs_topo_group_t *group,
                               const ucs_topo_group_element_t *gpu,
                               ucp_gpu_nic_assignment_unit_t unit)
{
    UCS_STRING_BUFFER_ONSTACK(gpu_strb, 128);
    UCP_GPU_NIC_STRING_BUFFERS_ONSTACK(nic_strbs, 256);
    char bdf_name[UCS_SYS_BDF_NAME_MAX];
    const ucs_sys_device_bitmap_t *nic_sys_dev_bitmap;
    const ucs_topo_group_element_t *nic;
    const ucs_sys_device_t *function_sys_dev;
    const char *devices_desc;

    ucs_assert((gpu->num_sys_devs > 0) &&
               (gpu->sys_devs[0] != UCS_SYS_DEVICE_ID_UNKNOWN));

    nic_sys_dev_bitmap = ucp_gpu_nic_assignment_lookup(assignment,
                                                       gpu->sys_devs[0]);
    ucs_assert(nic_sys_dev_bitmap != NULL);

    ucp_gpu_nic_assignment_append_device_names(gpu, &gpu_strb);

    ucs_string_buffer_appendf(&gpu_strb, " (bdf %s sys_dev ",
                              ucs_topo_sys_device_bdf_name(gpu->sys_devs[0],
                                                           bdf_name,
                                                           sizeof(bdf_name)));
    ucs_string_buffer_append_array(&gpu_strb, "/", "%hhu", gpu->sys_devs,
                                   gpu->num_sys_devs);
    ucs_string_buffer_appendf(&gpu_strb, ")");

    if (unit == UCP_GPU_NIC_ASSIGNMENT_UNIT_FUNCTION) {
        devices_desc = "functions";

        ucs_array_for_each(nic, &group->nics) {
            ucs_carray_for_each(function_sys_dev, nic->sys_devs,
                                nic->num_sys_devs) {
                if (!ucp_gpu_nic_bitmap_get(nic_sys_dev_bitmap,
                                            *function_sys_dev)) {
                    continue;
                }

                ucp_gpu_nic_assignment_append_function(*function_sys_dev,
                                                       &nic_strbs);
            }
        }
    } else {
        devices_desc = "nics";

        ucs_array_for_each(nic, &group->nics) {
            if (!ucp_gpu_nic_bitmap_get(nic_sys_dev_bitmap, nic->sys_devs[0])) {
                continue;
            }

            ucp_gpu_nic_assignment_append_nic(nic, &nic_strbs);
        }
    }

    if (nic_strbs.count == 0) {
        ucs_diag("gpu %s is assigned 0 nics",
                 ucs_string_buffer_cstr(&gpu_strb));
    } else {
        ucs_debug("gpu %s is assigned %zu %s: [%s] sys_devs [%s]",
                  ucs_string_buffer_cstr(&gpu_strb), nic_strbs.count,
                  devices_desc, ucs_string_buffer_cstr(nic_strbs.names),
                  ucs_string_buffer_cstr(nic_strbs.sys_devs));
    }
}

/* Logs the unit of the group and the NICs or functions of each of its GPUs */
static void
ucp_gpu_nic_assignment_log_group(const ucp_gpu_nic_assignment_t *assignment,
                                 const ucs_topo_group_t *group,
                                 size_t group_idx,
                                 ucp_gpu_nic_assignment_unit_t unit)
{
    const ucs_topo_group_element_t *gpu;

    if (!ucs_log_is_enabled(UCS_LOG_LEVEL_DIAG)) {
        return;
    }

    ucs_debug("topology group %zu: %zu gpus, %zu nics, %zu functions, "
              "assignment unit %s",
              group_idx, ucs_array_length(&group->gpus),
              ucs_array_length(&group->nics),
              ucs_topo_group_num_nic_functions(group),
              ucp_gpu_nic_assignment_unit_names[unit]);
    ucs_array_for_each(gpu, &group->gpus) {
        ucp_gpu_nic_assignment_log_gpu(assignment, group, gpu, unit);
    }
}

static void ucp_gpu_nic_assignment_log_unassigned_nics(
        const ucp_gpu_nic_assignment_t *assignment,
        const ucs_topo_groups_t *groups)
{
    UCP_GPU_NIC_STRING_BUFFERS_ONSTACK(nic_strbs, 256);
    ucs_sys_device_bitmap_t assigned_nics = UCS_STATIC_BITMAP_ZERO_INITIALIZER;
    const ucs_topo_group_element_t *nic;
    const ucs_topo_group_t *nic_group;
    size_t bitmap_idx;

    if (!ucs_log_is_enabled(UCS_LOG_LEVEL_DIAG)) {
        return;
    }

    /* nic_sys_dev_bitmaps is NULL when no group has GPUs */
    for (bitmap_idx = 0; bitmap_idx < assignment->num_bitmaps; ++bitmap_idx) {
        UCS_STATIC_BITMAP_OR_INPLACE(
                &assigned_nics, assignment->nic_sys_dev_bitmaps[bitmap_idx]);
    }

    ucs_array_for_each(nic_group, groups) {
        ucs_array_for_each(nic, &nic_group->nics) {
            if (ucp_gpu_nic_bitmap_get(&assigned_nics, nic->sys_devs[0])) {
                continue;
            }

            ucp_gpu_nic_assignment_append_nic(nic, &nic_strbs);
        }
    }

    if (nic_strbs.count == 0) {
        ucs_debug("all nics are assigned");
    } else {
        ucs_diag("%zu nics are unassigned: [%s] sys_devs [%s]", nic_strbs.count,
                 ucs_string_buffer_cstr(nic_strbs.names),
                 ucs_string_buffer_cstr(nic_strbs.sys_devs));
    }
}

static ucs_status_t
ucp_gpu_nic_assignment_allocate_bitmaps(ucp_gpu_nic_assignment_t *assignment,
                                        const ucs_topo_groups_t *groups)
{
    size_t num_bitmaps = 0;
    const ucs_topo_group_t *group;

    ucs_array_for_each(group, groups) {
        num_bitmaps += ucs_array_length(&group->gpus);
    }

    if (num_bitmaps == 0) {
        return UCS_OK;
    }

    if (num_bitmaps > UCP_GPU_NIC_BITMAP_INDEX_INVALID) {
        ucs_error("gpu-nic sys_dev bitmap count %zu exceeds limit %u",
                  num_bitmaps, (unsigned)UCP_GPU_NIC_BITMAP_INDEX_INVALID);
        return UCS_ERR_EXCEEDS_LIMIT;
    }

    assignment->nic_sys_dev_bitmaps =
            ucs_calloc(num_bitmaps, sizeof(*assignment->nic_sys_dev_bitmaps),
                       "gpu_nic_sys_dev_bitmaps");
    if (assignment->nic_sys_dev_bitmaps == NULL) {
        ucs_error("failed to allocate gpu-nic sys_dev bitmaps");
        return UCS_ERR_NO_MEMORY;
    }

    assignment->num_bitmaps = num_bitmaps;
    return UCS_OK;
}

static void ucp_gpu_nic_assignment_map_gpu(ucp_gpu_nic_assignment_t *assignment,
                                           const ucs_topo_group_element_t *gpu,
                                           size_t nic_sys_dev_bitmap_idx)
{
    const ucs_sys_device_t *gpu_sys_dev;

    ucs_assertv((gpu->num_sys_devs > 0) && (gpu->num_sys_devs <=
                                            UCS_TOPO_MAX_SYS_DEVS_PER_ELEMENT),
                "invalid num_sys_devs: %zu", gpu->num_sys_devs);
    ucs_assertv(nic_sys_dev_bitmap_idx < assignment->num_bitmaps,
                "invalid nic_sys_dev_bitmap_idx: %zu (num_bitmaps: %zu)",
                nic_sys_dev_bitmap_idx, assignment->num_bitmaps);

    /* Assign the same bitmap to all devices under the same GPU. */
    ucs_carray_for_each(gpu_sys_dev, gpu->sys_devs, gpu->num_sys_devs) {
        ucs_assert(*gpu_sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN);
        ucs_assertv(assignment->bitmap_idx_by_gpu_sys_dev[*gpu_sys_dev] ==
                            UCP_GPU_NIC_BITMAP_INDEX_INVALID,
                    "gpu_sys_dev %u is already assigned to bitmap %u",
                    *gpu_sys_dev,
                    assignment->bitmap_idx_by_gpu_sys_dev[*gpu_sys_dev]);

        assignment->bitmap_idx_by_gpu_sys_dev[*gpu_sys_dev] = (uint8_t)
                nic_sys_dev_bitmap_idx;
    }
}

static ucs_status_t
ucp_gpu_nic_assignment_init(ucp_gpu_nic_assignment_t *assignment,
                            const ucs_topo_groups_t *groups)
{
    size_t bitmap_idx = 0;
    const ucs_topo_group_t *group;
    const ucs_topo_group_element_t *gpu;
    ucs_status_t status;

    UCS_STATIC_ASSERT(UCP_GPU_NIC_BITMAP_INDEX_INVALID <= UINT8_MAX);

    assignment->nic_sys_dev_bitmaps = NULL;
    assignment->num_bitmaps         = 0;
    memset(assignment->bitmap_idx_by_gpu_sys_dev,
           UCP_GPU_NIC_BITMAP_INDEX_INVALID,
           sizeof(assignment->bitmap_idx_by_gpu_sys_dev));

    status = ucp_gpu_nic_assignment_allocate_bitmaps(assignment, groups);
    if (status != UCS_OK) {
        return status;
    }

    /* Map every GPU to a bitmap */
    ucs_array_for_each(group, groups) {
        ucs_array_for_each(gpu, &group->gpus) {
            ucp_gpu_nic_assignment_map_gpu(assignment, gpu, bitmap_idx++);
        }
    }

    ucs_assertv(bitmap_idx == assignment->num_bitmaps,
                "not all bitmaps are mapped: %zu != %zu", bitmap_idx,
                assignment->num_bitmaps);

    return UCS_OK;
}

/* Adds a PCI function of a NIC to the functions assigned to the GPU */
static void
ucp_gpu_nic_assignment_add_function_to_gpu(ucp_gpu_nic_assignment_t *assignment,
                                           const ucs_topo_group_element_t *gpu,
                                           ucs_sys_device_t function_sys_dev)
{
    ucs_sys_device_bitmap_t *nic_sys_dev_bitmap;

    ucs_assert((gpu->num_sys_devs > 0) &&
               (gpu->sys_devs[0] != UCS_SYS_DEVICE_ID_UNKNOWN));
    ucs_assert(function_sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN);

    nic_sys_dev_bitmap = ucs_const_cast(
            ucs_sys_device_bitmap_t*,
            ucp_gpu_nic_assignment_lookup(assignment, gpu->sys_devs[0]));
    ucs_assert(nic_sys_dev_bitmap != NULL);

    UCS_STATIC_BITMAP_SET(nic_sys_dev_bitmap, function_sys_dev);
}

/* Returns the assignment unit of the group for the requested mode */
static ucp_gpu_nic_assignment_unit_t
ucp_gpu_nic_assignment_group_unit(const ucs_topo_group_t *group,
                                  ucp_gpu_nic_assignment_mode_t mode)
{
    size_t num_gpus      = ucs_array_length(&group->gpus);
    size_t num_nics      = ucs_array_length(&group->nics);
    size_t num_functions = ucs_topo_group_num_nic_functions(group);
    ucp_gpu_nic_assignment_unit_t unit;

    /* Choose the unit of the group:
     * - shared mode, or functions < GPUs: shared, every GPU gets all
     *   functions.
     * - NICs < GPUs <= functions: flip and round_robin rotate single
     *   functions, so each GPU still gets its own function.
     * - NICs >= GPUs: flip and round_robin rotate whole NICs.
     * Every NIC has at least one function, so functions < GPUs implies
     * NICs < GPUs. */
    if ((mode == UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED) ||
        (num_functions < num_gpus)) {
        unit = UCP_GPU_NIC_ASSIGNMENT_UNIT_SHARED;
    } else if (num_nics < num_gpus) {
        unit = UCP_GPU_NIC_ASSIGNMENT_UNIT_FUNCTION;
    } else {
        unit = UCP_GPU_NIC_ASSIGNMENT_UNIT_NIC;
    }

    return unit;
}

/* Assigns the PCI functions of the group's NICs to its GPUs. flip and
 * round_robin rotate the unit over the GPUs, and the shared unit assigns every
 * function to every GPU of the group. */
static void
ucp_gpu_nic_assignment_add_group(ucp_gpu_nic_assignment_t *assignment,
                                 const ucs_topo_group_t *group,
                                 ucp_gpu_nic_assignment_mode_t mode,
                                 ucp_gpu_nic_assignment_unit_t unit)
{
    size_t num_gpus     = ucs_array_length(&group->gpus);
    size_t function_idx = 0;
    const ucs_topo_group_element_t *gpu, *nic;
    const ucs_sys_device_t *function_sys_dev;
    size_t nic_idx, unit_idx, gpu_idx;

    ucs_array_for_each_index(nic, nic_idx, &group->nics) {
        ucs_carray_for_each(function_sys_dev, nic->sys_devs,
                            nic->num_sys_devs) {
            if (unit == UCP_GPU_NIC_ASSIGNMENT_UNIT_SHARED) {
                /* Assign the function to every GPU in the group. */
                ucs_array_for_each(gpu, &group->gpus) {
                    ucp_gpu_nic_assignment_add_function_to_gpu(
                            assignment, gpu, *function_sys_dev);
                }
            } else {
                unit_idx = (unit == UCP_GPU_NIC_ASSIGNMENT_UNIT_FUNCTION) ?
                                   function_idx :
                                   nic_idx;
                gpu_idx  = ucp_gpu_nic_assignment_get_gpu_idx(mode, num_gpus,
                                                              unit_idx);
                gpu      = &ucs_array_elem(&group->gpus, gpu_idx);
                ucp_gpu_nic_assignment_add_function_to_gpu(assignment, gpu,
                                                           *function_sys_dev);
            }
            ++function_idx;
        }
    }
}

ucs_status_t
ucp_gpu_nic_assignment_build(const ucs_topo_groups_t *groups,
                             ucp_gpu_nic_assignment_mode_t mode,
                             ucp_gpu_nic_assignment_t *assignment_p)
{
    ucp_gpu_nic_assignment_t assignment;
    const ucs_topo_group_t *group;
    ucp_gpu_nic_assignment_unit_t unit;
    size_t group_idx;
    ucs_status_t status;

    ucs_assert(groups != NULL);
    ucs_assertv((mode == UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP) ||
                        (mode == UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN) ||
                        (mode == UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED),
                "invalid gpu-nic assignment mode %d", (int)mode);

    status = ucp_gpu_nic_assignment_init(&assignment, groups);
    if (status != UCS_OK) {
        return status;
    }

    ucs_array_for_each_index(group, group_idx, groups) {
        if (ucs_array_is_empty(&group->gpus)) {
            continue;
        }

        unit = ucp_gpu_nic_assignment_group_unit(group, mode);
        ucp_gpu_nic_assignment_add_group(&assignment, group, mode, unit);
        ucp_gpu_nic_assignment_log_group(&assignment, group, group_idx, unit);
    }

    ucp_gpu_nic_assignment_log_unassigned_nics(&assignment, groups);

    ucs_assert(assignment_p != NULL);
    *assignment_p = assignment;

    return UCS_OK;
}

int ucp_gpu_nic_bitmap_get(const ucs_sys_device_bitmap_t *bitmap,
                           ucs_sys_device_t net_sys_dev)
{
    ucs_assert(bitmap != NULL);

    if (net_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
        return 0;
    }

    return UCS_STATIC_BITMAP_GET(*bitmap, net_sys_dev);
}

void ucp_gpu_nic_assignment_release(ucp_gpu_nic_assignment_t *assignment)
{
    ucs_assert(assignment != NULL);
    ucs_free(assignment->nic_sys_dev_bitmaps);
    assignment->nic_sys_dev_bitmaps = NULL;
    assignment->num_bitmaps         = 0;
    memset(assignment->bitmap_idx_by_gpu_sys_dev,
           UCP_GPU_NIC_BITMAP_INDEX_INVALID,
           sizeof(assignment->bitmap_idx_by_gpu_sys_dev));
}
