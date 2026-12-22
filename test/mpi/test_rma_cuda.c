/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "test_cuda_common.h"
#include "test_mpi_tags_def.h"
#include "test_ucp.h"
#include "test_ucx_check_def.h"

#include <ucp/api/ucp.h>
#include <ucs/sys/string.h>

#include <stdio.h>
#include <mpi.h>

typedef enum {
    OP_TYPE_GET,
    OP_TYPE_PUT
} op_type_t;

typedef struct {
    const char *name;
    op_type_t  type;
} operation_t;

typedef struct {
    const operation_t *operation;
    ucp_t             ucp;
} xfer_args_t;

const operation_t operations[] = {{"get", OP_TYPE_GET}, {"put", OP_TYPE_PUT}};

static int is_initiator(int sender, op_type_t op_type)
{
    return (sender && (op_type == OP_TYPE_PUT)) ||
           (!sender && (op_type == OP_TYPE_GET));
}

static void request_wait(ucp_worker_h ucp_worker, void *request)
{
    ucs_status_t ucs_status;

    if (UCS_PTR_IS_PTR(request)) {
        do {
            ucp_worker_progress(ucp_worker);
            ucs_status = ucp_request_check_status(request);
        } while (ucs_status == UCS_INPROGRESS);

        ucp_request_free(request);
    } else {
        ucs_status = UCS_PTR_STATUS(request);
    }

    if (ucs_status != UCS_OK) {
        fprintf(stderr, "failed to wait for request: %s\n",
                ucs_status_string(ucs_status));
    }
}

/* State of a single test case */
typedef struct {
    ucp_mem_h mem;  /* Local buffer which is accessed by the peer */
    rkey_t    rkey; /* Remote key of the buffer of the peer */
} rma_data_t;

void initiate_rma(int peer_rank, op_type_t op_type, ucp_worker_h ucp_worker,
                  ucp_ep_h ucp_ep, const rkey_t *rkey, void *buffer,
                  size_t size)
{
    ucp_request_param_t ucp_request_param = {0};
    int ack                               = 0;

    if (op_type == OP_TYPE_GET) {
        request_wait(ucp_worker,
                     ucp_get_nbx(ucp_ep, buffer, size, rkey->remote_address,
                                 rkey->rkey, &ucp_request_param));
    } else {
        request_wait(ucp_worker,
                     ucp_put_nbx(ucp_ep, buffer, size, rkey->remote_address,
                                 rkey->rkey, &ucp_request_param));

        request_wait(ucp_worker, ucp_ep_flush_nbx(ucp_ep, &ucp_request_param));
    }

    MPI_Ssend(&ack, 1, MPI_INT, peer_rank, MPI_TAG_ACK, MPI_COMM_WORLD);
}

void complete_rma(int peer_rank, ucp_worker_h ucp_worker)
{
    int request_complete = 0;
    int ack;
    MPI_Request request;

    MPI_Irecv(&ack, 1, MPI_INT, peer_rank, MPI_TAG_ACK, MPI_COMM_WORLD,
              &request);

    while (!request_complete) {
        ucp_worker_progress(ucp_worker);
        MPI_Test(&request, &request_complete, MPI_STATUS_IGNORE);
    }
}

static const xfer_args_t *get_xfer_args(const xfer_params_t *params)
{
    return (const xfer_args_t*)params->xfer_args;
}

static const operation_t *get_operation(const xfer_params_t *params)
{
    return get_xfer_args(params)->operation;
}

static ucp_context_h get_ucp_context(const xfer_params_t *params)
{
    return get_xfer_args(params)->ucp.context;
}

static ucp_worker_h get_ucp_worker(const xfer_params_t *params)
{
    return get_xfer_args(params)->ucp.worker;
}

static ucp_ep_h get_ucp_ep(const xfer_params_t *params)
{
    return get_xfer_args(params)->ucp.ep;
}

static int get_peer_rank(const xfer_params_t *params)
{
    return (params->rank + 1) % 2;
}

static void *get_remote_accessed_buffer(const xfer_params_t *params)
{
    return (void*)((get_operation(params)->type == OP_TYPE_PUT) ?
                   params->recv.ptr : params->send.ptr);
}

static void ucp_rma_init(xfer_params_t *params)
{
    int peer_rank = get_peer_rank(params);
    rma_data_t *data;

    data = malloc(sizeof(*data));
    if (data == NULL) {
        fprintf(stderr, "malloc rma data failed\n");
        exit(EXIT_FAILURE);
    }

    /* The ranks exchange the keys in the opposite order to avoid a deadlock */
    if (params->rank == 0) {
        data->mem  = send_rkey(peer_rank, get_remote_accessed_buffer(params),
                               params->size, get_ucp_context(params));
        data->rkey = recv_rkey(peer_rank, get_ucp_ep(params));
    } else {
        data->rkey = recv_rkey(peer_rank, get_ucp_ep(params));
        data->mem  = send_rkey(peer_rank, get_remote_accessed_buffer(params),
                               params->size, get_ucp_context(params));
    }

    params->xfer_data = data;
}

static void ucp_rma_cleanup(xfer_params_t *params)
{
    rma_data_t *data = params->xfer_data;

    ucp_rkey_destroy(data->rkey.rkey);
    ucp_mem_unmap(get_ucp_context(params), data->mem);
    free(data);
    params->xfer_data = NULL;
}

static void ucp_rma(int sender, const xfer_params_t *params)
{
    int peer_rank          = get_peer_rank(params);
    int is_sender          = params->rank == sender;
    void *buffer           = (void*)(is_sender ? params->send.ptr :
                                                 params->recv.ptr);
    op_type_t op_type      = get_operation(params)->type;
    const rma_data_t *data = params->xfer_data;

    if (is_initiator(is_sender, op_type)) {
        initiate_rma(peer_rank, op_type, get_ucp_worker(params),
                     get_ucp_ep(params), &data->rkey, buffer, params->size);
    } else {
        complete_rma(peer_rank, get_ucp_worker(params));
    }
}

static void ucp_rma_pingpong(const xfer_params_t *params)
{
    ucp_rma(0, params);
    ucp_rma(1, params);
}

int main(int argc, char **argv)
{
    init_params_h init_params;
    xfer_args_t xfer_args;
    int operation_idx;

    if (test_cuda_init(argc, argv, &init_params) != 0) {
        return -1;
    }

    xfer_args.ucp = create_ucp(UCP_FEATURE_RMA | UCP_FEATURE_WAKEUP);

    for (operation_idx = 0; operation_idx < ucs_static_array_size(operations);
         ++operation_idx) {
        xfer_args.operation = operations + operation_idx;
        PRINT_ROOT("\nTesting operation: %s\n", xfer_args.operation->name);
        test_cuda(init_params, ucp_rma_pingpong, ucp_rma_init,
                  ucp_rma_cleanup, &xfer_args);
    }

    destroy_ucp(xfer_args.ucp);
    return test_cuda_cleanup(init_params);
}
