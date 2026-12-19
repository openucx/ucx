/**
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <ucp/api/ucp.h>
#include <ucm/api/ucm.h>
#include <ucs/memory/memtype_cache.h>
#include <level_zero/ze_api.h>
#include <dlfcn.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Resolve the Level Zero memory functions with dlsym before UCP installs its
 * memory hooks, as a library that loads the loader at run time does. Check the
 * memory type events and memory type cache entries of allocations made through
 * them. Optionally send a device buffer allocated this way and check data */

#define TEST_SIZE       65536
#define TEST_MAX_EVENTS 64

#define TEST_CHECK(_cond, _fmt, ...) \
    do { \
        if (!(_cond)) { \
            printf("FAIL: " _fmt "\n", ##__VA_ARGS__); \
            return -1; \
        } \
    } while (0)

#define TEST_ZE_CHECK(_func) \
    TEST_CHECK((_func) == ZE_RESULT_SUCCESS, "%s failed", #_func)

static struct {
    ucm_event_type_t  type;
    void              *address;
    ucs_memory_type_t mem_type;
} test_events[TEST_MAX_EVENTS];

static struct {
    __typeof__(zeMemAllocHost)   *alloc_host;
    __typeof__(zeMemAllocDevice) *alloc_device;
    __typeof__(zeMemAllocShared) *alloc_shared;
    __typeof__(zeMemFree)        *free;
} test_funcs;

static ze_device_mem_alloc_desc_t test_device_desc = {
    ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC
};
static ze_host_mem_alloc_desc_t test_host_desc     = {
    ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC
};
static int test_num_events;
static ze_context_handle_t test_context;
static ze_device_handle_t test_device;

static void
test_event_cb(ucm_event_type_t event_type, ucm_event_t *event, void *arg)
{
    if (test_num_events < TEST_MAX_EVENTS) {
        test_events[test_num_events].type     = event_type;
        test_events[test_num_events].address  = event->mem_type.address;
        test_events[test_num_events].mem_type = event->mem_type.mem_type;
        ++test_num_events;
    }
}

/* Count the events of @a type for @a address since the previous call */
static int test_count_events(ucm_event_type_t type, void *address,
                             ucs_memory_type_t mem_type)
{
    int count = 0;
    int i;

    for (i = 0; i < test_num_events; ++i) {
        count += (test_events[i].type == type) &&
                 (test_events[i].address == address) &&
                 (test_events[i].mem_type == mem_type);
    }

    test_num_events = 0;
    return count;
}

static int test_init_ze()
{
    void *loader                   = dlopen("libze_loader.so.1", RTLD_NOW);
    ze_context_desc_t context_desc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    uint32_t count                 = 1;
    ze_driver_handle_t driver;

    TEST_CHECK(loader != NULL, "dlopen: %s", dlerror());
    test_funcs.alloc_host   = dlsym(loader, "zeMemAllocHost");
    test_funcs.alloc_device = dlsym(loader, "zeMemAllocDevice");
    test_funcs.alloc_shared = dlsym(loader, "zeMemAllocShared");
    test_funcs.free         = dlsym(loader, "zeMemFree");
    TEST_CHECK((test_funcs.alloc_host != NULL) &&
                       (test_funcs.alloc_device != NULL) &&
                       (test_funcs.free != NULL),
               "dlsym failed");

    TEST_ZE_CHECK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    TEST_ZE_CHECK(zeDriverGet(&count, &driver));
    TEST_ZE_CHECK(zeDeviceGet(driver, &count, &test_device));
    TEST_ZE_CHECK(zeContextCreate(driver, &context_desc, &test_context));
    return 0;
}

/* Check the events and the memory type cache entry of the allocation at @a ptr,
 * then release it and check again. A negative @a num_events skips the event
 * counts: hooks installed before a failed install still dispatch events. */
static int test_check(void *ptr, ucs_memory_type_t mem_type, int num_events)
{
    const char *name = ucs_memory_type_names[mem_type];
    ucs_memory_info_t info;
    ucs_status_t status;
    int count;

    count = test_count_events(UCM_EVENT_MEM_TYPE_ALLOC, ptr, mem_type);
    TEST_CHECK((num_events < 0) || (count == num_events),
               "%s: %d alloc events, expected %d", name, count, num_events);

    status = ucs_memtype_cache_lookup(ptr, TEST_SIZE, &info);
    TEST_CHECK((num_events <= 0) ?
                       (status != UCS_OK) :
                       ((status == UCS_OK) && (info.type == mem_type)),
               "%s: memtype cache lookup returned %s", name,
               ucs_status_string(status));

    TEST_ZE_CHECK(test_funcs.free(test_context, ptr));
    count = test_count_events(UCM_EVENT_MEM_TYPE_FREE, ptr, mem_type);
    TEST_CHECK((num_events < 0) || (count == num_events),
               "%s: %d free events, expected %d", name, count, num_events);
    TEST_CHECK(ucs_memtype_cache_lookup(ptr, TEST_SIZE, &info) != UCS_OK,
               "%s: memtype cache entry after free", name);
    return 0;
}

static int test_events_all_types(int num_events)
{
    void *ptr;

    TEST_ZE_CHECK(test_funcs.alloc_host(test_context, &test_host_desc,
                                        TEST_SIZE, 1, &ptr));
    TEST_CHECK(test_check(ptr, UCS_MEMORY_TYPE_ZE_HOST, num_events) == 0, "");

    TEST_ZE_CHECK(test_funcs.alloc_device(test_context, &test_device_desc,
                                          TEST_SIZE, 1, test_device, &ptr));
    TEST_CHECK(test_check(ptr, UCS_MEMORY_TYPE_ZE_DEVICE, num_events) == 0, "");

    /* A loader without zeMemAllocShared tests the bistro missing symbol case */
    if (test_funcs.alloc_shared == NULL) {
        printf("zeMemAllocShared not found, skipping shared memory\n");
    } else {
        TEST_ZE_CHECK(test_funcs.alloc_shared(test_context, &test_device_desc,
                                              &test_host_desc, TEST_SIZE, 1,
                                              test_device, &ptr));
        TEST_CHECK(test_check(ptr, UCS_MEMORY_TYPE_ZE_MANAGED, num_events) == 0,
                   "");
    }

    printf("event counts %s\n",
           (num_events < 0) ? "not checked" : "as expected");
    return 0;
}

static ucs_status_t test_wait(ucp_worker_h worker, void *request)
{
    ucs_status_t status;

    if (!UCS_PTR_IS_PTR(request)) {
        return UCS_PTR_STATUS(request);
    }

    while ((status = ucp_request_check_status(request)) == UCS_INPROGRESS) {
        ucp_worker_progress(worker);
    }

    ucp_request_free(request);
    return status;
}

/* Send a device buffer to a host buffer on the same worker */
static int test_transfer(ucp_context_h context)
{
    ze_command_queue_desc_t queue_desc = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .mode  = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS
    };
    ucp_worker_params_t worker_params  = {0};
    ucp_request_param_t param          = {0};
    static char send_data[TEST_SIZE];
    static char recv_data[TEST_SIZE];
    ze_command_list_handle_t cmdlist;
    ucs_status_t send_status, status;
    ucp_ep_params_t ep_params;
    ucp_address_t *address;
    size_t address_length;
    ucp_worker_h worker;
    void *recv_req;
    ucp_ep_h ep;
    void *ptr;
    int i;

    for (i = 0; i < TEST_SIZE; ++i) {
        send_data[i] = (char)(i * 7 + 1);
    }

    TEST_ZE_CHECK(test_funcs.alloc_device(test_context, &test_device_desc,
                                          TEST_SIZE, 1, test_device, &ptr));
    TEST_ZE_CHECK(zeCommandListCreateImmediate(test_context, test_device,
                                               &queue_desc, &cmdlist));
    TEST_ZE_CHECK(zeCommandListAppendMemoryCopy(cmdlist, ptr, send_data,
                                                TEST_SIZE, NULL, 0, NULL));
    TEST_ZE_CHECK(zeCommandListDestroy(cmdlist));

    status = ucp_worker_create(context, &worker_params, &worker);
    TEST_CHECK(status == UCS_OK, "ucp_worker_create failed");
    status = ucp_worker_get_address(worker, &address, &address_length);
    TEST_CHECK(status == UCS_OK, "ucp_worker_get_address failed");

    ep_params.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
    ep_params.address    = address;
    status               = ucp_ep_create(worker, &ep_params, &ep);
    ucp_worker_release_address(worker, address);
    TEST_CHECK(status == UCS_OK, "ucp_ep_create failed");

    recv_req    = ucp_tag_recv_nbx(worker, recv_data, TEST_SIZE, 0, 0, &param);
    send_status = test_wait(worker,
                            ucp_tag_send_nbx(ep, ptr, TEST_SIZE, 0, &param));
    if ((send_status != UCS_OK) && UCS_PTR_IS_PTR(recv_req)) {
        /* Nothing will match the receive, cancel it to complete the wait */
        ucp_request_cancel(worker, recv_req);
    }
    status = test_wait(worker, recv_req);
    TEST_CHECK((send_status == UCS_OK) && (status == UCS_OK),
               "transfer failed: send %s receive %s",
               ucs_status_string(send_status), ucs_status_string(status));

    param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
    param.flags        = UCP_EP_CLOSE_FLAG_FORCE;
    test_wait(worker, ucp_ep_close_nbx(ep, &param));
    ucp_worker_destroy(worker);
    TEST_ZE_CHECK(test_funcs.free(test_context, ptr));

    TEST_CHECK(memcmp(send_data, recv_data, TEST_SIZE) == 0,
               "received data differs from the device buffer");
    printf("transfer from device memory is correct\n");
    return 0;
}

int main(int argc, char **argv)
{
    static const int events = UCM_EVENT_MEM_TYPE_ALLOC |
                              UCM_EVENT_MEM_TYPE_FREE;
    ucp_params_t params     = {
        .field_mask = UCP_PARAM_FIELD_FEATURES,
        .features   = UCP_FEATURE_TAG
    };
    int num_events          = 1;
    int transfer            = 0;
    int init_fails          = 0;
    int cache_created       = 1;
    ucp_context_h context;
    ucs_status_t status;
    char *end;
    int ret, c;

    while ((c = getopt(argc, argv, "e:ntf")) != -1) {
        switch (c) {
        case 'e':
            num_events = strtol(optarg, &end, 10);
            TEST_CHECK((end != optarg) && (*end == '\0') && (num_events >= -1),
                       "invalid event count '%s'", optarg);
            break;
        case 'n':
            cache_created = 0;
            break;
        case 't':
            transfer = 1;
            break;
        case 'f':
            init_fails = 1;
            break;
        default:
            printf("Usage: test_ze_hook [-e <count>] [-n] [-t] [-f]\n"
                   "  -e : Expected events per call, -1: not checked\n"
                   "  -n : Expect no memory type cache after ucp_init()\n"
                   "  -t : Send a device buffer and check the data\n"
                   "  -f : Expect ucp_init() to fail\n");
            return -1;
        }
    }

    /* Nothing has registered for memory type events yet, so the functions are
     * resolved before any hook is installed */
    TEST_CHECK(ucs_memtype_cache_global_instance == NULL,
               "memtype cache exists before ucp_init");
    if (test_init_ze() != 0) {
        return -1;
    }

    status = ucp_init(&params, NULL, &context);
    if (init_fails) {
        TEST_CHECK(status != UCS_OK, "ucp_init succeeded");
        printf("ucp_init failed as expected: %s\n", ucs_status_string(status));
        return 0;
    }

    TEST_CHECK(status == UCS_OK, "ucp_init: %s", ucs_status_string(status));
    TEST_CHECK((ucs_memtype_cache_global_instance != NULL) == cache_created,
               "memtype cache is %screated", cache_created ? "not " : "");

    /* Observe the hooks installed by ucp_init(), without installing them */
    status = ucm_set_event_handler(events | UCM_EVENT_FLAG_NO_INSTALL, 1000,
                                   test_event_cb, NULL);
    TEST_CHECK(status == UCS_OK, "ucm_set_event_handler failed");

    ret = test_events_all_types(num_events);
    if ((ret == 0) && transfer) {
        ret = test_transfer(context);
    }

    ucm_unset_event_handler(events, test_event_cb, NULL);
    ucp_cleanup(context);
    zeContextDestroy(test_context);
    return ret;
}
