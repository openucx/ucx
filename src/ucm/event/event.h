/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCM_EVENT_H_
#define UCM_EVENT_H_

#include <ucm/api/ucm.h>
#include <ucm/util/log.h>
#include <ucs/datastruct/list.h>
#include <ucs/type/status.h>

#define UCM_NATIVE_EVENT_VM_MAPPED (UCM_EVENT_MMAP  | UCM_EVENT_MREMAP | \
                                    UCM_EVENT_SHMAT | UCM_EVENT_SBRK | \
                                    UCM_EVENT_BRK)

#define UCM_NATIVE_EVENT_VM_UNMAPPED (UCM_EVENT_MMAP   | UCM_EVENT_MUNMAP | \
                                      UCM_EVENT_MREMAP | UCM_EVENT_SHMDT  | \
                                      UCM_EVENT_SHMAT  | UCM_EVENT_SBRK   | \
                                      UCM_EVENT_MADVISE | UCM_EVENT_BRK)


typedef struct ucm_event_handler {
    ucs_list_link_t       list;
    int                   events;
    int                   priority;
    ucm_event_callback_t  cb;
    void                  *arg;
} ucm_event_handler_t;


typedef struct ucm_event_installer {
    ucs_status_t          (*install)(int events);
    /* Prefix of the mapped device file path (as in /proc/self/maps) used to
     * report existing allocations, or NULL if the module has none */
    const char            *path_pattern;
    /* Bitmap of memory types whose events are reported by this module */
    uint64_t              mem_types;
    ucs_list_link_t       list;
} ucm_event_installer_t;

extern ucs_list_link_t ucm_event_installer_list;

void ucm_event_handler_add(ucm_event_handler_t *handler);

void ucm_event_handler_remove(ucm_event_handler_t *handler);

void ucm_event_dispatch(ucm_event_type_t event_type, ucm_event_t *event);

void ucm_event_enter();

void ucm_event_enter_exclusive();

void ucm_event_leave();

/**
 * @return Bitmap of @ref ucs_memory_type_t for which the hooks that report
 *         UCM_EVENT_MEM_TYPE_ALLOC and UCM_EVENT_MEM_TYPE_FREE are installed,
 *         or all memory types if both events are external.
 */
uint64_t ucm_get_installed_mem_types(void);

static UCS_F_ALWAYS_INLINE void
ucm_dispatch_vm_mmap(void *addr, size_t length)
{
    ucm_event_t event;

    ucm_trace("vm_map addr=%p length=%zu", addr, length);

    event.vm_mapped.address = addr;
    event.vm_mapped.size    = length;
    ucm_event_dispatch(UCM_EVENT_VM_MAPPED, &event);
}

static UCS_F_ALWAYS_INLINE void
ucm_dispatch_vm_munmap(void *addr, size_t length)
{
    ucm_event_t event;

    ucm_trace("vm_unmap addr=%p length=%zu", addr, length);

    event.vm_unmapped.address = addr;
    event.vm_unmapped.size    = length;
    ucm_event_dispatch(UCM_EVENT_VM_UNMAPPED, &event);
}

static UCS_F_ALWAYS_INLINE void
ucm_event_mem_type_init(ucm_event_t *event, void *addr, size_t length,
                        ucs_memory_type_t mem_type, uint8_t mem_flags)
{
    event->mem_type.address   = addr;
    event->mem_type.size      = length;
    event->mem_type.mem_type  = mem_type;
    event->mem_type.sys_dev   = UCS_SYS_DEVICE_ID_UNKNOWN;
    event->mem_type.mem_flags = mem_flags;
}

static UCS_F_ALWAYS_INLINE void
ucm_dispatch_mem_type_alloc(void *addr, size_t length,
                            ucs_memory_type_t mem_type, uint8_t mem_flags)
{
    ucm_event_t event;

    ucm_event_mem_type_init(&event, addr, length, mem_type, mem_flags);
    ucm_event_dispatch(UCM_EVENT_MEM_TYPE_ALLOC, &event);
}

static UCS_F_ALWAYS_INLINE void
ucm_dispatch_mem_type_free(void *addr, size_t length,
                           ucs_memory_type_t mem_type)
{
    ucm_event_t event;

    ucm_event_mem_type_init(&event, addr, length, mem_type,
                            UCS_MEM_FLAG_REGISTRABLE);
    ucm_event_dispatch(UCM_EVENT_MEM_TYPE_FREE, &event);
}

#endif
