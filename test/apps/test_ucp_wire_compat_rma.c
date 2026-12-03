/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <ucp/api/ucp.h>

#include "hello_world_util.h"

#include <stdint.h>


typedef struct {
    size_t   address_length;
    size_t   rkey_length;
    uint64_t remote_address;
} peer_info_t;


static const char server_payload[] = "PUT from server";
static const char client_payload[] = "PUT from client";


static void check_status(ucs_status_t status, const char *operation)
{
    if (status != UCS_OK) {
        fprintf(stderr, "%s failed: %s\n", operation,
                ucs_status_string(status));
        exit(EXIT_FAILURE);
    }
}

static void wait_request(ucp_worker_h worker, void *request)
{
    ucs_status_t status;

    if (UCS_PTR_IS_PTR(request)) {
        do {
            ucp_worker_progress(worker);
            status = ucp_request_check_status(request);
        } while (status == UCS_INPROGRESS);

        ucp_request_free(request);
    } else {
        status = UCS_PTR_STATUS(request);
    }

    check_status(status, "UCP request");
}

static void progress_worker(void *arg)
{
    ucp_worker_progress(arg);
}

static void exchange(int sock, int server, const void *local,
                     size_t local_length, void *remote, size_t remote_length)
{
    /* Receive first on the server so the peers cannot block on both sends. */
    CHKERR_ACTION(!server && (send(sock, local, local_length, 0) !=
                              (ssize_t)local_length), "send peer data",
                  exit(EXIT_FAILURE));
    CHKERR_ACTION(recv(sock, remote, remote_length, MSG_WAITALL) !=
                  (ssize_t)remote_length, "receive peer data",
                  exit(EXIT_FAILURE));
    CHKERR_ACTION(server && (send(sock, local, local_length, 0) !=
                             (ssize_t)local_length), "send peer data",
                  exit(EXIT_FAILURE));
}

int main(int argc, char **argv)
{
    const int server                      = (argc == 2);
    const char *payload                   = server ? server_payload :
                                                     client_payload;
    const char *expected                  = server ? client_payload :
                                                     server_payload;
    char received[sizeof(client_payload)] = {0};
    ucp_params_t params                   = {0};
    ucp_worker_params_t worker_params     = {0};
    ucp_mem_map_params_t map_params       = {0};
    ucp_ep_params_t ep_params             = {0};
    ucp_request_param_t request_param     = {0};
    peer_info_t local_info;
    peer_info_t remote_info;
    ucp_context_h context;
    ucp_worker_h worker;
    ucp_mem_h memory;
    ucp_ep_h ep;
    ucp_rkey_h rkey;
    ucp_address_t *local_address;
    void *remote_address, *local_rkey, *remote_rkey;
    char *end;
    unsigned long port;
    int sock;

    if (!server && (argc != 3)) {
        fprintf(stderr, "Usage: %s PORT [SERVER]\n", argv[0]);
        return EXIT_FAILURE;
    }

    port = strtoul(argv[1], &end, 10);
    CHKERR_ACTION((*end != '\0') || (port == 0) || (port > UINT16_MAX),
                  "parse port", return EXIT_FAILURE);

    params.field_mask = UCP_PARAM_FIELD_FEATURES;
    params.features   = UCP_FEATURE_RMA;
    check_status(ucp_init(&params, NULL, &context), "ucp_init");
    check_status(ucp_worker_create(context, &worker_params, &worker),
                 "ucp_worker_create");

    map_params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                            UCP_MEM_MAP_PARAM_FIELD_LENGTH;
    map_params.address    = received;
    map_params.length     = sizeof(received);
    check_status(ucp_mem_map(context, &map_params, &memory), "ucp_mem_map");
    check_status(ucp_rkey_pack(context, memory, &local_rkey,
                              &local_info.rkey_length), "ucp_rkey_pack");
    check_status(ucp_worker_get_address(worker, &local_address,
                                       &local_info.address_length),
                 "ucp_worker_get_address");
    local_info.remote_address = (uintptr_t)received;

    sock = connect_common(server ? NULL : argv[2], port, AF_INET);
    CHKERR_ACTION(sock < 0, "connect control socket", return EXIT_FAILURE);
    exchange(sock, server, &local_info, sizeof(local_info), &remote_info,
             sizeof(remote_info));

    remote_address = malloc(remote_info.address_length);
    remote_rkey    = malloc(remote_info.rkey_length);
    CHKERR_ACTION((remote_address == NULL) || (remote_rkey == NULL),
                  "allocate peer address and key", return EXIT_FAILURE);
    exchange(sock, server, local_address, local_info.address_length,
             remote_address, remote_info.address_length);
    exchange(sock, server, local_rkey, local_info.rkey_length, remote_rkey,
             remote_info.rkey_length);
    ucp_worker_release_address(worker, local_address);
    ucp_rkey_buffer_release(local_rkey);

    ep_params.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
    ep_params.address    = remote_address;
    check_status(ucp_ep_create(worker, &ep_params, &ep), "ucp_ep_create");
    check_status(ucp_ep_rkey_unpack(ep, remote_rkey, &rkey),
                 "ucp_ep_rkey_unpack");
    free(remote_rkey);
    free(remote_address);

    wait_request(worker, ucp_put_nbx(ep, payload, sizeof(received),
                                     remote_info.remote_address, rkey,
                                     &request_param));
    wait_request(worker, ucp_ep_flush_nbx(ep, &request_param));
    CHKERR_ACTION(barrier(sock, progress_worker, worker) != 0,
                  "synchronize PUT completion", return EXIT_FAILURE);
    CHKERR_ACTION(memcmp(received, expected, sizeof(received)) != 0,
                  "verify PUT payload", return EXIT_FAILURE);

    ucp_rkey_destroy(rkey);
    wait_request(worker, ucp_ep_close_nbx(ep, &request_param));
    check_status(ucp_mem_unmap(context, memory), "ucp_mem_unmap");
    ucp_worker_destroy(worker);
    ucp_cleanup(context);
    close(sock);
    return EXIT_SUCCESS;
}
