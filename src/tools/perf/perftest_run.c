/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "perftest.h"

#include <ucs/sys/string.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/sock.h>
#include <ucs/sys/uid.h>
#include <ucs/debug/log.h>

#include <getopt.h>
#include <string.h>
#include <locale.h>
#include <inttypes.h>
#include <unistd.h>


/* The last 6 bytes of the boot id, in their order in the string form */
static uint64_t checkpoint_boot_id_node(uint64_t boot_id_high)
{
    uint64_t node = 0;
    int i;

    for (i = 0; i < 6; ++i) {
        node = (node << 8) | ((boot_id_high >> (16 + (i * 8))) & 0xff);
    }

    return node;
}

/* Printed while the test holds its UCP context, so UCS releases the identity it
 * caches with the context, before a checkpoint */
static void checkpoint_print_identity(struct perftest_context *ctx)
{
    uint64_t boot_id_high = 0, boot_id_low = 0;

    if (!ctx->checkpoint ||
        (ctx->identity_test == ctx->num_tests)) {
        return;
    }

    ctx->identity_test = ctx->num_tests;
    ucs_sys_get_boot_id(&boot_id_high, &boot_id_low);
    /* The boot id as in /proc/sys/kernel/random/boot_id */
    printf("CHECKPOINT IDENTITY pid=%d seq=%u host=%s system_id=0x%" PRIx64
           " boot_id=%08x-%04x-%04x-%04x-%012" PRIx64 " netns=%u\n", getpid(),
           ctx->num_tests - 1, ucs_get_host_name(), ucs_get_system_id(),
           (uint32_t)boot_id_low, (uint16_t)(boot_id_low >> 32),
           (uint16_t)(boot_id_low >> 48), (uint16_t)boot_id_high,
           checkpoint_boot_id_node(boot_id_high),
           ucs_sys_get_ns(UCS_SYS_NS_TYPE_NET));
    fflush(stdout);
}

void print_progress(void *UCS_V_UNUSED rte_group,
                    const ucx_perf_result_t *result, void *arg,
                    const char *extra_info, int final, int is_multi_thread)
{
    struct perftest_context *ctx = arg;

    UCS_STRING_BUFFER_ONSTACK(strb, 256);
    UCS_STRING_BUFFER_ONSTACK(test_name, 128);
    static const char *fmt_csv;
    static const char *fmt_numeric;
    static const char *fmt_plain;
    unsigned i;

    if (final) {
        checkpoint_print_identity(ctx);
    }

    if (!(ctx->flags & TEST_FLAG_PRINT_RESULTS) ||
        (!final && (ctx->flags & TEST_FLAG_PRINT_FINAL)))
    {
        return;
    }

    if (ctx->flags & TEST_FLAG_PRINT_CSV) {
        for (i = 0; i < ctx->num_batch_files; ++i) {
            ucs_string_buffer_appendf(&strb, "%s,", ctx->test_names[i]);
        }
    }

    if (!final) {
#if _OPENMP
        ucs_string_buffer_appendf(&strb, "[thread %d]", omp_get_thread_num());
#endif
    } else if ((ctx->flags & TEST_FLAG_PRINT_RESULTS) &&
               !(ctx->flags & TEST_FLAG_PRINT_CSV)) {
        if (ctx->flags & TEST_FLAG_PRINT_FINAL) {
            /* Print test name in the final and only output line */
            ucs_string_buffer_append_array(&strb, "/", "%s", ctx->test_names,
                                           ctx->num_batch_files);
            ucs_string_buffer_appendf(&strb, "%10s",
                                      ucs_string_buffer_cstr(&test_name));
        } else {
            ucs_string_buffer_appendf(&strb, "Final:    ");
        }
    }

    if (is_multi_thread && final) {
        fmt_csv     = "%4.0f,%.3f,%.2f,%.0f";
        fmt_numeric = "%'18.0f %29.3f %22.2f %'24.0f";
        fmt_plain   = "%18.0f %29.3f %22.2f %23.0f";

        ucs_string_buffer_appendf(&strb,
                                  (ctx->flags & TEST_FLAG_PRINT_CSV) ? fmt_csv :
                                  (ctx->flags & TEST_FLAG_NUMERIC_FMT) ?
                                                                  fmt_numeric :
                                                                  fmt_plain,
                                  (double)result->iters,
                                  result->latency.total_average * 1000000.0,
                                  result->bandwidth.total_average /
                                          (1024.0 * 1024.0),
                                  result->msgrate.total_average);
    } else {
        fmt_csv     = "%4.0f,%.3f,%.3f,%.3f,%.2f,%.2f,%.0f,%.0f";
        fmt_numeric = "%'18.0f %10.3f %9.3f %9.3f %11.2f %10.2f %'11.0f %'11.0f";
        fmt_plain   = "%18.0f %10.3f %9.3f %9.3f %11.2f %10.2f %11.0f %11.0f";

        ucs_string_buffer_appendf(
                &strb,
                (ctx->flags & TEST_FLAG_PRINT_CSV)   ? fmt_csv :
                (ctx->flags & TEST_FLAG_NUMERIC_FMT) ? fmt_numeric :
                                                  fmt_plain,
                (double)result->iters, result->latency.percentile * 1000000.0,
                result->latency.moment_average * 1000000.0,
                result->latency.total_average * 1000000.0,
                result->bandwidth.moment_average / (1024.0 * 1024.0),
                result->bandwidth.total_average / (1024.0 * 1024.0),
                result->msgrate.moment_average, result->msgrate.total_average);
    }

    if ((ctx->flags & TEST_FLAG_PRINT_EXTRA_INFO) &&
        !(ctx->flags & TEST_FLAG_PRINT_CSV)) {
        ucs_string_buffer_appendf(&strb, "  %s", extra_info);
    }

    fprintf(stdout, "%s\n", ucs_string_buffer_cstr(&strb));
    fflush(stdout);
}

static void print_header(struct perftest_context *ctx)
{
    const char *overhead_lat_str;
    const char *test_data_str;
    const char *test_api_str;
    test_type_t *test;
    size_t buffer_count;
    unsigned i;

    test = (ctx->params.test_id == TEST_ID_UNDEFINED) ? NULL :
           &tests[ctx->params.test_id];

    if ((ctx->flags & TEST_FLAG_PRINT_TEST) && (test != NULL)) {
        if (test->api == UCX_PERF_API_UCT) {
            test_api_str = "transport layer";
            switch (ctx->params.super.uct.data_layout) {
            case UCT_PERF_DATA_LAYOUT_SHORT:
                test_data_str = "short";
                break;
            case UCT_PERF_DATA_LAYOUT_SHORT_IOV:
                test_data_str = "short iov";
                break;
            case UCT_PERF_DATA_LAYOUT_BCOPY:
                test_data_str = "bcopy";
                break;
            case UCT_PERF_DATA_LAYOUT_ZCOPY:
                test_data_str = "zcopy";
                break;
            default:
                test_data_str = "(undefined)";
                break;
            }
        } else if (test->api == UCX_PERF_API_UCP) {
            test_api_str  = "protocol layer";
            test_data_str = "(automatic)"; /* TODO contig/stride/stream */
        } else {
            return;
        }

        printf("+----------------------------------------------------------------------------------------------------------+\n");
        printf("| API:          %-60s                               |\n", test_api_str);
        printf("| Test:         %-60s                               |\n", test->desc);
        printf("| Data layout:  %-60s                               |\n", test_data_str);
        printf("| Send memory:  %-60s                               |\n",
               ucx_perf_mem_alloc_name(&ctx->params.super, 1));
        printf("| Recv memory:  %-60s                               |\n",
               ucx_perf_mem_alloc_name(&ctx->params.super, 0));
        if (ctx->params.super.flags & UCX_PERF_TEST_FLAG_DEVICE) {
            printf("| Device API:   %-60s                               |\n",
                   "enabled");
        }
        /* TODO: report the device index picked by default placement */
        if (ctx->params.super.send_device_id != UCX_PERF_MEM_DEV_DEFAULT) {
            printf("| Send device:  %-60d                               |\n",
                   ctx->params.super.send_device_id);
        }
        if (ctx->params.super.recv_device_id != UCX_PERF_MEM_DEV_DEFAULT) {
            printf("| Recv device:  %-60d                               |\n",
                   ctx->params.super.recv_device_id);
        }
        printf("| Message size: %-60zu                               |\n", ucx_perf_get_message_size(&ctx->params.super));
        buffer_count = ucx_perf_get_buffer_count(&ctx->params.super);
        if (buffer_count > 1) {
            printf("| Buffer count: %-60zu                               |\n",
                   buffer_count);
        }
        printf("| Window size:  %-60u                               |\n", ctx->params.super.max_outstanding);

        if ((test->api == UCX_PERF_API_UCP) &&
            (test->command == UCX_PERF_CMD_AM)) {
            printf("| AM header size: %-60zu                             |\n",
                   ctx->params.super.ucp.am_hdr_size);
        }
    }

    if (ctx->flags & TEST_FLAG_PRINT_CSV) {
        if (ctx->flags & TEST_FLAG_PRINT_RESULTS) {
            for (i = 0; i < ctx->num_batch_files; ++i) {
                printf("%s,", ucs_basename(ctx->batch_files[i]));
            }
            printf("iterations,%.1f_percentile_lat,avg_lat,overall_lat,avg_bw,overall_bw,avg_mr,overall_mr\n", ctx->params.super.percentile_rank);
        }
    } else {
        if (ctx->flags & TEST_FLAG_PRINT_RESULTS) {
            overhead_lat_str = (test == NULL) ? "overhead" : test->overhead_lat;

            printf("+--------------+--------------+------------------------------+---------------------+-----------------------+\n");
            printf("|              |              |       %8s (usec)        |   bandwidth (MB/s)  |  message rate (msg/s) |\n", overhead_lat_str);
            printf("+--------------+--------------+----------+---------+---------+----------+----------+-----------+-----------+\n");
            printf("|    %5s     | # iterations | %4.1f%%ile | average | overall |  average |  overall |  average  |  overall  |\n",
                   (ctx->flags & TEST_FLAG_PRINT_FINAL) ? "Test" : "Stage",
                   ctx->params.super.percentile_rank);
            printf("+--------------+--------------+----------+---------+---------+----------+----------+-----------+-----------+\n");
        } else if (ctx->flags & TEST_FLAG_PRINT_TEST) {
            printf("+----------------------------------------------------------------------------------------------------------+\n");
        }
    }
}

static void print_test_name(struct perftest_context *ctx)
{
    char buf[200];
    unsigned i, pos;

    if (!(ctx->flags & (TEST_FLAG_PRINT_CSV | TEST_FLAG_PRINT_FINAL)) &&
        (ctx->num_batch_files > 0)) {
        strcpy(buf, "+--------------+--------------+----------+---------+---------+----------+----------+-----------+-----------+");

        pos = 1;
        for (i = 0; i < ctx->num_batch_files; ++i) {
           if (i != 0) {
               buf[pos++] = '/';
           }
           memcpy(&buf[pos], ctx->test_names[i],
                  ucs_min(strlen(ctx->test_names[i]), sizeof(buf) - pos - 1));
           pos += strlen(ctx->test_names[i]);
        }

        if (ctx->flags & TEST_FLAG_PRINT_RESULTS) {
            printf("%s\n", buf);
        }
    }
}

static ucs_status_t read_batch_file(FILE *batch_file, const char *file_name,
                                    int checkpoint, int *line_num,
                                    perftest_params_t *params,
                                    char** test_name_p)
{
#define MAX_SIZE 256
#define MAX_ARG_SIZE 2048
    ucs_status_t status;
    char buf[MAX_ARG_SIZE];
    char error_prefix[MAX_ARG_SIZE];
    int argc;
    char *argv[MAX_SIZE + 1];
    int c;
    char *p;

    do {
        if (fgets(buf, sizeof(buf) - 1, batch_file) == NULL) {
            return UCS_ERR_NO_ELEM;
        }
        ++(*line_num);

        argc = 0;
        p = strtok(buf, " \t\n\r");
        while (p && (argc < MAX_SIZE)) {
            argv[argc++] = p;
            p = strtok(NULL, " \t\n\r");
        }
        argv[argc] = NULL;
    } while ((argc == 0) || (argv[0][0] == '#'));

    /* New server host for --checkpoint, not a test */
    if (checkpoint && (argv[0][0] == '@')) {
        *test_name_p = strdup(argv[0]);
        return UCS_OK;
    }

    ucs_snprintf_safe(error_prefix, sizeof(error_prefix),
                      "in batch file '%s' line %d: ", file_name, *line_num);

    optind = 1;
    while ((c = getopt_long(argc, argv, TEST_PARAMS_ARGS,
                            TEST_PARAMS_ARGS_LONG, NULL)) != -1) {
        status = parse_test_params(params, c, optarg);
        if (status != UCS_OK) {
            ucs_error("%s-%c %s: %s", error_prefix, c, optarg,
                      ucs_status_string(status));
            return status;
        }
    }

    status = adjust_test_params(params, error_prefix);
    if (status != UCS_OK) {
        return status;
    }

    *test_name_p = strdup(argv[0]);
    return UCS_OK;
}

static int checkpoint_loopback(const struct perftest_context *ctx)
{
    return ctx->params.super.flags & UCX_PERF_TEST_FLAG_LOOPBACK;
}

static void checkpoint_print(const struct perftest_context *ctx,
                             const char *event)
{
    printf("CHECKPOINT %s pid=%d seq=%u", event, getpid(), ctx->num_tests);
    if (ctx->server_addr != NULL) {
        printf(" server=%s:%u", ctx->server_addr, ctx->port);
    }
    printf("\n");
    fflush(stdout);
}

/* No UCP context exists while waiting for the next test, the process can be
 * checkpointed without its connection to the peer */
static void checkpoint_pause(struct perftest_context *ctx)
{
    if (!checkpoint_loopback(ctx)) {
        ctx->params.super.rte->cleanup(ctx);
        ctx->sock_rte_group.sendfd = -1;
        ctx->sock_rte_group.recvfd = -1;
    }

    checkpoint_print(ctx, "READY");
}

static ucs_status_t checkpoint_resume(struct perftest_context *ctx)
{
    ucs_status_t status;

    checkpoint_print(ctx, "RESUMED");
    if (checkpoint_loopback(ctx)) {
        return UCS_OK;
    }

    status = ctx->params.super.rte->setup(ctx);

    /* The server merged the client parameters, including the report argument */
    ctx->params.super.report_func = print_progress;
    ctx->params.super.report_arg  = ctx;
    return status;
}

static void checkpoint_set_server(struct perftest_context *ctx,
                                  const char *server)
{
    if (ctx->server_addr != NULL) {
        ucs_strncpy_safe(ctx->checkpoint_server, server,
                         sizeof(ctx->checkpoint_server));
        ctx->server_addr = ctx->checkpoint_server;
    }
}

static ucs_status_t run_test_recurs(struct perftest_context *ctx,
                                    perftest_params_t *parent_params,
                                    unsigned depth)
{
    ucs_status_t batch_status = UCS_OK;
    int paused                = 0;
    perftest_params_t params;
    ucx_perf_result_t result;
    ucs_status_t status, test_status;
    FILE *batch_file;
    int line_num;

    ucs_trace_func("depth=%u, num_files=%u", depth, ctx->num_batch_files);

    if (depth >= ctx->num_batch_files) {
        print_test_name(ctx);
        status = check_params(parent_params);
        if (status != UCS_OK) {
            return status;
        }

        ++ctx->num_tests;
        return ucx_perf_run(&parent_params->super, &result);
    }

    if (!strcmp(ctx->batch_files[depth], "-")) {
        batch_file = stdin;
    } else {
        batch_file = fopen(ctx->batch_files[depth], "r");
    }
    if (batch_file == NULL) {
        ucs_error("Failed to open batch file '%s': %m", ctx->batch_files[depth]);
        return UCS_ERR_IO_ERROR;
    }

    line_num = 0;
    do {
        status = clone_params(&params, parent_params);
        if (status != UCS_OK) {
            goto out;
        }

        if (ctx->checkpoint && (ctx->num_tests > 0) && !paused) {
            checkpoint_pause(ctx);
            paused = 1;
        }

        status = read_batch_file(batch_file, ctx->batch_files[depth],
                                 ctx->checkpoint, &line_num, &params,
                                 &ctx->test_names[depth]);
        if (status == UCS_OK) {
            if (ctx->checkpoint && (ctx->test_names[depth][0] == '@')) {
                checkpoint_set_server(ctx, ctx->test_names[depth] + 1);
                test_status = UCS_OK;
            } else {
                test_status = paused ? checkpoint_resume(ctx) : UCS_OK;
                paused      = 0;
                if (test_status == UCS_OK) {
                    test_status = run_test_recurs(ctx, &params, depth + 1);
                } else {
                    status = test_status; /* No connection to the peer */
                }
            }

            /* Batch files cross all tests and sizes, some are unsupported */
            if ((test_status != UCS_OK) &&
                (test_status != UCS_ERR_UNSUPPORTED) &&
                (batch_status == UCS_OK)) {
                batch_status = test_status;
            }

            free(ctx->test_names[depth]);
            ctx->test_names[depth] = NULL;
        }

        free(params.super.msg_size_list);
        params.super.msg_size_list = NULL;
    } while (status == UCS_OK);

    if (status == UCS_ERR_NO_ELEM) {
        status = batch_status;
    }

out:
    if (batch_file != stdin) {
        fclose(batch_file);
    }
    return status;
}

ucs_status_t run_test(struct perftest_context *ctx)
{
    const char *error_prefix;
    ucs_status_t status;

    ucs_trace_func("");

    setlocale(LC_ALL, "en_US");

    ctx->params.super.report_func = print_progress;
    ctx->params.super.report_arg  = ctx;

    /* no batch files, only command line params */
    if (ctx->num_batch_files == 0) {
        error_prefix = (ctx->flags & TEST_FLAG_PRINT_RESULTS) ?
                       "command line: " : "";
        status       = adjust_test_params(&ctx->params, error_prefix);
        if (status != UCS_OK) {
            return status;
        }
    }

    print_header(ctx);

    status = run_test_recurs(ctx, &ctx->params, 0);
    if (status != UCS_OK) {
        ucs_error("Failed to run test: %s", ucs_status_string(status));
    }

    return status;
}
