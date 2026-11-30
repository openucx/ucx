/*
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/mlx5dv.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <uct/ib/mlx5/dv/ib_mlx5_ifc.h>

/* The single-DCI perftest client loads this optional, process-local tracer. */
static pthread_mutex_t trace_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t trace_wakeup = PTHREAD_COND_INITIALIZER;
static struct ibv_qp *trace_qp;
static pthread_t trace_thread;
static bool trace_running;
static bool trace_stop;
static bool trace_devx;
static unsigned read_number;
static unsigned short_read_number;
static unsigned delayed_read_number;
static unsigned post_delay;
static void (*start_wr)(struct ibv_qp_ex *);
static void (*set_sge)(struct ibv_qp_ex *, uint32_t, uint64_t, uint32_t);

static void trace_start_read(struct ibv_qp_ex *qp)
{
    if ((read_number + 1 == delayed_read_number) && (post_delay != 0)) {
        struct timespec remaining = {.tv_sec = post_delay};

        while ((nanosleep(&remaining, &remaining) == -1) &&
               (errno == EINTR)) {
        }
    }
    start_wr(qp);
}

static void trace_set_read_sge(struct ibv_qp_ex *qp, uint32_t lkey,
                               uint64_t addr, uint32_t length)
{
    struct timespec now;

    ++read_number;
    if (read_number == short_read_number) {
        length = 1024;
    }
    clock_gettime(CLOCK_MONOTONIC, &now);
    fprintf(stderr, "QPC READ t=%.3f number=%u bytes=%u\n",
            now.tv_sec + now.tv_nsec / 1e9, read_number, length);
    set_sge(qp, lkey, addr, length);
}

struct ibv_qp_ex *ibv_qp_to_qp_ex(struct ibv_qp *qp)
{
    struct ibv_qp_ex *(*qp_to_ex)(struct ibv_qp *);
    struct ibv_qp_ex *qp_ex;
    const char *short_read, *delayed_read, *delay;

    qp_to_ex = dlsym(RTLD_NEXT, "ibv_qp_to_qp_ex");
    if (qp_to_ex == NULL) {
        errno = ENOSYS;
        return NULL;
    }

    qp_ex        = qp_to_ex(qp);
    short_read   = getenv("BF3_DC_SHORT_READ");
    delayed_read = getenv("BF3_DC_DELAYED_READ");
    delay        = getenv("BF3_DC_POST_DELAY");
    if ((short_read != NULL) && (qp == trace_qp) && (qp_ex != NULL) &&
        (qp_ex->wr_set_sge != NULL) && (qp_ex->wr_start != NULL) &&
        (set_sge == NULL)) {
        short_read_number   = strtoul(short_read, NULL, 10);
        delayed_read_number = (delayed_read == NULL) ?
                              0 : strtoul(delayed_read, NULL, 10);
        post_delay          = (delay == NULL) ? 0 : strtoul(delay, NULL, 10);
        set_sge             = qp_ex->wr_set_sge;
        start_wr            = qp_ex->wr_start;
        qp_ex->wr_set_sge   = trace_set_read_sge;
        qp_ex->wr_start     = trace_start_read;
    }
    return qp_ex;
}

static void trace_sample(struct ibv_qp *qp, const char *phase)
{
    _Alignas(uint32_t) char in[UCT_IB_MLX5DV_ST_SZ_BYTES(query_qp_in)]   = {0};
    _Alignas(uint32_t) char out[UCT_IB_MLX5DV_ST_SZ_BYTES(query_qp_out)] = {0};
    struct ibv_qp_attr attr                                              = {0};
    struct ibv_qp_init_attr init_attr                                    = {0};
    struct timespec now;
    char *qpc;
    double timestamp;
    int status;

    clock_gettime(CLOCK_MONOTONIC, &now);
    timestamp = now.tv_sec + now.tv_nsec / 1e9;

    if (trace_devx) {
        UCT_IB_MLX5DV_SET(query_qp_in, in, opcode,
                          UCT_IB_MLX5_CMD_OP_QUERY_QP);
        UCT_IB_MLX5DV_SET(query_qp_in, in, qpn, qp->qp_num);
        errno  = 0;
        status = mlx5dv_devx_qp_query(qp, in, sizeof(in), out, sizeof(out));
        if (status == 0) {
            qpc = UCT_IB_MLX5DV_ADDR_OF(query_qp_out, out, qpc);
            fprintf(stderr,
                    "QPC %s devx t=%.3f qpn=0x%x state=%u "
                    "next_send_psn=0x%06x last_acked_psn=0x%06x "
                    "retry=%u/%u ack_timeout=%u mtu_code=%u "
                    "log_msg_max=%u read_credits=%u\n",
                    phase, timestamp, qp->qp_num,
                    UCT_IB_MLX5DV_GET(qpc, qpc, state),
                    UCT_IB_MLX5DV_GET(qpc, qpc, next_send_psn),
                    UCT_IB_MLX5DV_GET(qpc, qpc, last_acked_psn),
                    UCT_IB_MLX5DV_GET(qpc, qpc, cur_retry_count),
                    UCT_IB_MLX5DV_GET(qpc, qpc, retry_count),
                    UCT_IB_MLX5DV_GET(qpc, qpc,
                                      primary_address_path.ack_timeout),
                    UCT_IB_MLX5DV_GET(qpc, qpc, mtu),
                    UCT_IB_MLX5DV_GET(qpc, qpc, log_msg_max),
                    1u << UCT_IB_MLX5DV_GET(qpc, qpc, log_sra_max));
            return;
        }

        fprintf(stderr, "QPC %s devx t=%.3f qpn=0x%x query_error=%d errno=%d\n",
                phase, timestamp, qp->qp_num, status, errno);
        trace_devx = false;
    }

    status = ibv_query_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_RETRY_CNT |
                          IBV_QP_TIMEOUT | IBV_QP_PATH_MTU |
                          IBV_QP_MAX_QP_RD_ATOMIC, &init_attr);
    if (status != 0) {
        fprintf(stderr, "QPC %s verbs t=%.3f qpn=0x%x query_error=%d\n",
                phase, timestamp, qp->qp_num, status);
        return;
    }

    fprintf(stderr,
            "QPC %s verbs t=%.3f qpn=0x%x state=%u "
            "next_send_psn=0x%06x retry_limit=%u ack_timeout=%u "
            "mtu_code=%u read_credits=%u\n",
            phase, timestamp, qp->qp_num, (unsigned)attr.qp_state, attr.sq_psn,
            (unsigned)attr.retry_cnt, (unsigned)attr.timeout,
            (unsigned)attr.path_mtu, (unsigned)attr.max_rd_atomic);
}

static void *trace_reader(void *arg)
{
    struct ibv_qp *qp = arg;
    struct timespec deadline;
    int status;

    pthread_mutex_lock(&trace_lock);
    while (!trace_stop) {
        clock_gettime(CLOCK_REALTIME, &deadline);
        ++deadline.tv_sec;
        do {
            status = pthread_cond_timedwait(&trace_wakeup, &trace_lock,
                                            &deadline);
        } while (!trace_stop && (status == 0));

        if (trace_stop || (status != ETIMEDOUT)) {
            break;
        }

        trace_sample(qp, "sample");
    }
    pthread_mutex_unlock(&trace_lock);
    return NULL;
}

struct ibv_qp *mlx5dv_create_qp(struct ibv_context *context,
                               struct ibv_qp_init_attr_ex *attr,
                               struct mlx5dv_qp_init_attr *mlx5_attr)
{
    struct ibv_qp *(*create_qp)(struct ibv_context *,
                                struct ibv_qp_init_attr_ex *,
                                struct mlx5dv_qp_init_attr *);
    struct ibv_qp *qp;
    int saved_errno;

    create_qp = dlsym(RTLD_NEXT, "mlx5dv_create_qp");
    if (create_qp == NULL) {
        errno = ENOSYS;
        return NULL;
    }

    qp          = create_qp(context, attr, mlx5_attr);
    saved_errno = errno;
    if ((qp != NULL) && (mlx5_attr != NULL) &&
        (mlx5_attr->comp_mask & MLX5DV_QP_INIT_ATTR_MASK_DC) &&
        (mlx5_attr->dc_init_attr.dc_type == MLX5DV_DCTYPE_DCI)) {
        pthread_mutex_lock(&trace_lock);
        if (trace_qp == NULL) {
            trace_qp = qp;
        }
        pthread_mutex_unlock(&trace_lock);
    }
    errno = saved_errno;
    return qp;
}

int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *attr, int attr_mask)
{
    int (*modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
    int status, saved_errno, thread_status;

    modify_qp = dlsym(RTLD_NEXT, "ibv_modify_qp");
    if (modify_qp == NULL) {
        return ENOSYS;
    }

    status      = modify_qp(qp, attr, attr_mask);
    saved_errno = errno;
    if ((status == 0) && (attr_mask & IBV_QP_STATE) &&
        (attr->qp_state == IBV_QPS_RTS)) {
        pthread_mutex_lock(&trace_lock);
        if ((trace_qp == qp) && !trace_running) {
            trace_stop = false;
            trace_devx = true;
            trace_sample(qp, "rts");
            thread_status = pthread_create(&trace_thread, NULL, trace_reader,
                                           qp);
            trace_running = (thread_status == 0);
            if (!trace_running) {
                fprintf(stderr, "QPC qpn=0x%x sampler_error=%d\n",
                        qp->qp_num, thread_status);
            }
        }
        pthread_mutex_unlock(&trace_lock);
    }
    errno = saved_errno;
    return status;
}

static void trace_join_locked(void)
{
    if (trace_running) {
        trace_stop = true;
        pthread_cond_signal(&trace_wakeup);
        pthread_mutex_unlock(&trace_lock);
        pthread_join(trace_thread, NULL);
        pthread_mutex_lock(&trace_lock);
        trace_running = false;
    }
}

static void __attribute__((destructor)) trace_close(void)
{
    pthread_mutex_lock(&trace_lock);
    trace_join_locked();
    pthread_mutex_unlock(&trace_lock);
}

int ibv_destroy_qp(struct ibv_qp *qp)
{
    int saved_errno = errno;
    int (*destroy_qp)(struct ibv_qp *);

    destroy_qp = dlsym(RTLD_NEXT, "ibv_destroy_qp");
    if (destroy_qp == NULL) {
        return ENOSYS;
    }

    pthread_mutex_lock(&trace_lock);
    if (trace_qp == qp) {
        trace_join_locked();
        trace_sample(qp, "destroy");
        trace_qp = NULL;
    }
    pthread_mutex_unlock(&trace_lock);

    errno = saved_errno;
    return destroy_qp(qp);
}
