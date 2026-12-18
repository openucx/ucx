/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <ucp/api/ucp.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Transfer CUDA buffers without a memory type hint, so UCP detects the memory
 * type by itself. It is used to check that the memory type cache does not
 * report CUDA memory as host memory when the CUDA memory hooks are not
 * available.
 */

#define TAG     0x1337
#define PATTERN 0x5a

#define CUDA_CALL(_func, _action) \
    do { \
        cudaError_t _err = (_func); \
        if (_err != cudaSuccess) { \
            printf("%s failed: %s\n", #_func, cudaGetErrorString(_err)); \
            _action; \
        } \
    } while (0)

#define UCS_CALL(_func, _action) \
    do { \
        ucs_status_t _status = (_func); \
        if (_status != UCS_OK) { \
            printf("%s failed: %s\n", #_func, ucs_status_string(_status)); \
            _action; \
        } \
    } while (0)


static ucs_status_t wait_request(ucp_worker_h worker, void *request)
{
    ucs_status_t status;

    if (request == NULL) {
        return UCS_OK;
    }

    if (UCS_PTR_IS_ERR(request)) {
        return UCS_PTR_STATUS(request);
    }

    do {
        ucp_worker_progress(worker);
        status = ucp_request_check_status(request);
    } while (status == UCS_INPROGRESS);

    ucp_request_free(request);
    return status;
}

static int test_transfer(ucp_worker_h worker, ucp_ep_h ep, size_t length)
{
    ucp_request_param_t param = {.op_attr_mask = 0};
    void *send_buf, *recv_buf, *send_req, *recv_req;
    unsigned char *host_buf;
    ucs_status_t send_status, recv_status;
    size_t i, num_errors;
    int ret = -1;

    host_buf = malloc(length);
    if (host_buf == NULL) {
        printf("failed to allocate host buffer\n");
        return -1;
    }

    CUDA_CALL(cudaMalloc(&send_buf, length), goto out_free_host);
    CUDA_CALL(cudaMalloc(&recv_buf, length), goto out_free_send);
    CUDA_CALL(cudaMemset(send_buf, PATTERN, length), goto out_free_recv);
    CUDA_CALL(cudaMemset(recv_buf, 0, length), goto out_free_recv);
    CUDA_CALL(cudaDeviceSynchronize(), goto out_free_recv);

    recv_req    = ucp_tag_recv_nbx(worker, recv_buf, length, TAG, (ucp_tag_t)-1,
                                   &param);
    send_req    = ucp_tag_send_nbx(ep, send_buf, length, TAG, &param);
    send_status = wait_request(worker, send_req);
    recv_status = wait_request(worker, recv_req);
    if ((send_status != UCS_OK) || (recv_status != UCS_OK)) {
        printf("transfer of %zu bytes failed: send %s, receive %s\n", length,
               ucs_status_string(send_status), ucs_status_string(recv_status));
        goto out_free_recv;
    }

    CUDA_CALL(cudaMemcpy(host_buf, recv_buf, length, cudaMemcpyDeviceToHost),
              goto out_free_recv);

    num_errors = 0;
    for (i = 0; i < length; ++i) {
        num_errors += (host_buf[i] != PATTERN);
    }

    printf("transfer of %zu bytes: %zu wrong bytes\n", length, num_errors);
    ret = (num_errors == 0) ? 0 : -1;

out_free_recv:
    cudaFree(recv_buf);
out_free_send:
    cudaFree(send_buf);
out_free_host:
    free(host_buf);
    return ret;
}

int main(int argc, char **argv)
{
    static const size_t lengths[] = {64, 65536, 4 * 1024 * 1024};
    ucp_params_t params           = {
        .field_mask = UCP_PARAM_FIELD_FEATURES,
        .features   = UCP_FEATURE_TAG
    };
    ucp_worker_params_t worker_params = {
        .field_mask  = UCP_WORKER_PARAM_FIELD_THREAD_MODE,
        .thread_mode = UCS_THREAD_MODE_SINGLE
    };
    ucp_request_param_t close_param   = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS,
        .flags        = UCP_EP_CLOSE_FLAG_FORCE
    };
    ucp_ep_params_t ep_params;
    ucp_context_h context;
    ucp_worker_h worker;
    ucp_address_t *address;
    size_t address_length;
    ucp_ep_h ep;
    void *close_req;
    int ret = EXIT_FAILURE;
    size_t i;

    /* Create the CUDA context before UCP, as an application would do */
    CUDA_CALL(cudaFree(NULL), return EXIT_FAILURE);

    UCS_CALL(ucp_init(&params, NULL, &context), return EXIT_FAILURE);
    UCS_CALL(ucp_worker_create(context, &worker_params, &worker),
             goto out_cleanup_context);
    UCS_CALL(ucp_worker_get_address(worker, &address, &address_length),
             goto out_destroy_worker);

    ep_params.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
    ep_params.address    = address;
    UCS_CALL(ucp_ep_create(worker, &ep_params, &ep), goto out_release_address);

    for (i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
        if (test_transfer(worker, ep, lengths[i]) != 0) {
            goto out_close_ep;
        }
    }

    ret = EXIT_SUCCESS;

out_close_ep:
    close_req = ucp_ep_close_nbx(ep, &close_param);
    wait_request(worker, close_req);
out_release_address:
    ucp_worker_release_address(worker, address);
out_destroy_worker:
    ucp_worker_destroy(worker);
out_cleanup_context:
    ucp_cleanup(context);
    return ret;
}
