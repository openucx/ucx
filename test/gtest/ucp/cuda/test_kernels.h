/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef CUDA_TEST_KERNELS_H_
#define CUDA_TEST_KERNELS_H_

#include <ucp/api/device/ucp_host.h>
#include <ucs/sys/device_code.h>

typedef enum {
    TEST_UCP_DEVICE_KERNEL_PUT,
    TEST_UCP_DEVICE_KERNEL_GET,
    TEST_UCP_DEVICE_KERNEL_PUT_WITH_NOTIF,
    TEST_UCP_DEVICE_KERNEL_COUNTER_INC,
    TEST_UCP_DEVICE_KERNEL_COUNTER_WRITE,
    TEST_UCP_DEVICE_KERNEL_COUNTER_READ
} test_ucp_device_operation_t;

typedef struct {
    unsigned                     num_channels;
    unsigned                     num_threads;
    unsigned                     num_blocks;
    test_ucp_device_operation_t  operation;
    ucs_device_level_t           level;
    bool                         with_no_delay;
    bool                         with_request;
    bool                         use_flush;
    size_t                       num_iters;
    ucp_device_local_mem_list_h  local_mem_list;
    ucp_device_remote_mem_list_h remote_mem_list;
    union {
        /* Used by both put and get operations */
        struct {
            unsigned   mem_list_index;
            unsigned   remote_mem_list_index;
            const void *address;
            uint64_t   remote_address;
            size_t     length;
        } put;
        struct {
            ucp_device_remote_mem_list_h recv_list;
            const uint64_t               *src;
            const volatile uint64_t      *dst;
            uint32_t                     base;
            unsigned                     first;
            unsigned                     end;
            unsigned                     read_end;
        } notif;
        struct {
            unsigned mem_list_index;
            uint64_t inc_value;
            uint64_t remote_address;
            size_t   remote_offset;
        } counter_inc;
        struct {
            void     *address;
            uint64_t value;
        } local_counter;
    };
} test_ucp_device_kernel_params_t;

struct test_ucp_device_kernel_result_t {
    ucs_status_t status;
};

test_ucp_device_kernel_result_t
launch_test_ucp_device_kernel(const test_ucp_device_kernel_params_t &params);

#endif
