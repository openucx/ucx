/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) The University of Tennessee and The University
*               of Tennessee Research Foundation. 2016. ALL RIGHTS RESERVED.
* Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifndef LIBPERF_INT_H_
#define LIBPERF_INT_H_

#include <tools/perf/api/libperf.h>
#include <uct/api/v2/uct_v2.h>


#if _OPENMP
#include <omp.h>
#endif

#include <string.h>

BEGIN_C_DECLS

/** @file libperf_int.h */

#include <ucs/async/async.h>
#include <ucs/debug/log.h>
#include <ucs/time/time.h>
#include <ucs/sys/math.h>


#define TIMING_QUEUE_SIZE    2048
#define UCT_PERF_TEST_AM_ID  5
#define ADDR_BUF_SIZE        4096
#define EXTRA_INFO_SIZE      256
#define ONESIDED_SIGNAL_SIZE sizeof(uint64_t)
#define UCX_PERF_ALLOCATOR_MAX (UCS_MEMORY_TYPE_LAST + 16)

#define UCX_PERF_TEST_FOREACH(perf) \
    while (!ucx_perf_context_done(perf))

#define rte_call(_perf, _func, ...) \
    ((_perf)->params.rte->_func((_perf)->params.rte_group, ## __VA_ARGS__))


typedef struct ucx_perf_context        ucx_perf_context_t;
typedef struct ucx_perf_allocator      ucx_perf_allocator_t;
typedef struct uct_peer                uct_peer_t;
typedef struct ucp_perf_request        ucp_perf_request_t;
typedef struct ucx_perf_thread_context ucx_perf_thread_context_t;


typedef ucs_status_t (*ucx_perf_init_func_t)(ucx_perf_context_t *perf);

typedef ucs_status_t (*ucx_perf_uct_alloc_func_t)(
        const ucx_perf_context_t *perf, size_t length, unsigned flags,
        uct_allocated_memory_t *alloc_mem);

typedef void (*ucx_perf_uct_free_func_t)(const ucx_perf_context_t *perf,
                                         uct_allocated_memory_t *alloc_mem);

typedef ucs_status_t (*ucx_perf_mem_alloc_func_t)(
        const ucx_perf_context_t *perf, size_t length, void **address_p);

typedef void (*ucx_perf_mem_free_func_t)(const ucx_perf_context_t *perf,
                                         void *address);

typedef ucs_memory_type_t (*ucx_perf_mem_type_func_t)(
        const ucx_perf_context_t *perf, const void *address, size_t length);

typedef ucs_memory_type_t (*ucx_perf_resolve_mem_type_func_t)(
        const ucx_perf_allocator_t *allocator);

typedef void (*ucx_perf_memcpy_func_t)(void *dst,
                                       ucs_memory_type_t dst_mem_type,
                                       const void *src,
                                       ucs_memory_type_t src_mem_type,
                                       size_t count);

typedef void *(*ucx_perf_memset_func_t)(void *dst, int value, size_t count);

enum {
    UCX_PERF_ALLOCATOR_FLAG_DEVICE_ID = UCS_BIT(0)
};

struct ucx_perf_allocator {
    const char                       *name;
    unsigned                         flags;
    ucs_memory_type_t                default_mem_type;
    ucx_perf_init_func_t             init;
    ucx_perf_uct_alloc_func_t        uct_alloc;
    ucx_perf_uct_free_func_t         uct_free;
    ucx_perf_mem_alloc_func_t        mem_alloc;
    ucx_perf_mem_free_func_t         mem_free;
    ucx_perf_mem_type_func_t         detect_mem_type;
    ucx_perf_resolve_mem_type_func_t resolve_mem_type;
    ucx_perf_memcpy_func_t           memcpy;
    ucx_perf_memset_func_t           memset;
};

extern const ucx_perf_allocator_t *ucx_perf_allocators[UCX_PERF_ALLOCATOR_MAX];
extern unsigned ucx_perf_num_allocators;

static UCS_F_ALWAYS_INLINE ucs_status_t
ucx_perf_allocator_register(const ucx_perf_allocator_t *allocator)
{
    const char *name = allocator->name;
    unsigned i;

    if (name == NULL) {
        ucs_error("perftest memory allocator name is not set");
        return UCS_ERR_INVALID_PARAM;
    }

    if (allocator->resolve_mem_type == NULL) {
        ucs_error("perftest memory allocator resolve_mem_type is not set");
        return UCS_ERR_INVALID_PARAM;
    }

    if (strlen(name) >= UCX_PERF_ALLOC_NAME_MAX) {
        ucs_error("perftest memory allocator name is too long: \"%s\"", name);
        return UCS_ERR_INVALID_PARAM;
    }

    for (i = 0; i < ucx_perf_num_allocators; ++i) {
        if (!strcmp(name, ucx_perf_allocators[i]->name)) {
            return (ucx_perf_allocators[i] == allocator) ?
                   UCS_OK : UCS_ERR_ALREADY_EXISTS;
        }
    }

    if (ucx_perf_num_allocators == ucs_static_array_size(ucx_perf_allocators)) {
        ucs_error("too many perftest memory allocators");
        return UCS_ERR_EXCEEDS_LIMIT;
    }

    ucx_perf_allocators[ucx_perf_num_allocators++] = allocator;
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE void
ucx_perf_allocator_unregister(const ucx_perf_allocator_t *allocator)
{
    unsigned i;

    for (i = 0; i < ucx_perf_num_allocators; ++i) {
        if (ucx_perf_allocators[i] == allocator) {
            --ucx_perf_num_allocators;
            ucx_perf_allocators[i] =
                    ucx_perf_allocators[ucx_perf_num_allocators];
            ucx_perf_allocators[ucx_perf_num_allocators] = NULL;
            return;
        }
    }
}


typedef ucs_status_t (*ucp_perf_dispatch_func_t)(ucx_perf_context_t *perf);

struct ucx_perf_device_dispatcher {
    ucp_perf_dispatch_func_t ucp_dispatch;
};

typedef struct {
    void   *address;
    size_t length;
} ucx_perf_exported_mem_t;

typedef struct {
    void                **buffers;
    size_t              *lengths;
    ucp_mem_h           *memhs;
    uint64_t            *remote_addrs;
    ucp_rkey_h          *rkeys;
} ucp_perf_sgl_state_t;

struct ucx_perf_context {
    ucx_perf_params_t            params;

    /* Buffers */
    void                         *send_buffer;
    void                         *recv_buffer;

    /* Measurements */
    double                       start_time_acc;  /* accurate start time */
    ucs_time_t                   end_time;        /* inaccurate end time (upper bound) */
    ucs_time_t                   prev_time;       /* time of previous iteration */
    ucs_time_t                   report_interval; /* interval of showing report */
    ucx_perf_counter_t           max_iter;

    /* Measurements of current/previous **report** */
    struct {
        ucx_perf_counter_t       msgs;    /* number of messages */
        ucx_perf_counter_t       bytes;   /* number of bytes */
        ucx_perf_counter_t       iters;   /* number of iterations */
        ucs_time_t               time;    /* inaccurate time (for median and report interval) */
        double                   time_acc; /* accurate time (for avg latency/bw/msgrate) */
    } current, prev;

    ucs_time_t                   timing_queue[TIMING_QUEUE_SIZE];
    unsigned                     timing_queue_head;

    const ucx_perf_allocator_t   *send_allocator;
    const ucx_perf_allocator_t   *recv_allocator;

    char                         extra_info[EXTRA_INFO_SIZE];

    union {
        struct {
            ucs_async_context_t    async;
            uct_component_h        cmpt;
            uct_md_h               md;
            uct_worker_h           worker;
            uct_iface_h            iface;
            uct_peer_t             *peers;
            uct_allocated_memory_t send_mem;
            uct_allocated_memory_t recv_mem;
            uct_iov_t              *iov;
        } uct;

        struct {
            ucp_context_h              context;
            ucx_perf_thread_context_t* tctx;
            ucp_worker_h               worker;
            ucp_ep_h                   ep;
            ucp_rkey_h                 rkey;
            unsigned long              remote_addr;
            ucp_mem_h                  send_memh;
            ucp_mem_h                  recv_memh;
            ucx_perf_exported_mem_t    send_exported_mem;
            ucx_perf_exported_mem_t    recv_exported_mem;
            ucp_perf_daemon_req_t      daemon_req;
            ucp_dt_iov_t               *send_iov;
            ucp_dt_iov_t               *recv_iov;
            ucp_perf_sgl_state_t       sgl;
            void                       *am_hdr;
            ucp_ep_h                   self_ep;
            ucp_rkey_h                 self_send_rkey;
            ucp_rkey_h                 self_recv_rkey;
        } ucp;
    };
};

struct ucx_perf_thread_context {
    pthread_t           pt;
    int                 tid;
    ucs_status_t        status;
    ucx_perf_context_t  perf;
    ucx_perf_result_t   result;
};

struct uct_peer {
    uct_ep_h                     ep;
    unsigned long                remote_addr;
    uct_rkey_bundle_t            rkey;
};

struct ucp_perf_request {
    void                         *context;
};

typedef struct {
    ucs_status_t (*setup)(ucx_perf_context_t *perf);
    void         (*cleanup)(ucx_perf_context_t *perf);
    ucs_status_t (*run)(ucx_perf_context_t *perf);
    void         (*barrier)(ucx_perf_context_t *perf);
} ucx_perf_funcs_t;

extern ucx_perf_funcs_t ucx_perf_funcs[];

unsigned rte_peer_index(unsigned group_size, unsigned group_index);
void ucx_perf_test_start_clock(ucx_perf_context_t *perf);
void uct_perf_ep_flush_b(ucx_perf_context_t *perf, int peer_index);
void uct_perf_iface_flush_b(ucx_perf_context_t *perf);
ucs_status_t uct_perf_test_dispatch(ucx_perf_context_t *perf);
ucs_status_t ucp_perf_test_dispatch(ucx_perf_context_t *perf);
void ucx_perf_calc_result(ucx_perf_context_t *perf, ucx_perf_result_t *result);
void uct_perf_barrier(ucx_perf_context_t *perf);
void ucp_perf_thread_barrier(ucx_perf_context_t *perf);
void ucp_perf_barrier(ucx_perf_context_t *perf);
ucs_status_t
ucx_perf_test_exchange_status(ucx_perf_context_t *perf, ucs_status_t status);

ucs_status_t ucp_perf_test_alloc_mem(ucx_perf_context_t *perf);
void ucp_perf_test_free_mem(ucx_perf_context_t *perf);
ucs_status_t uct_perf_test_alloc_mem(ucx_perf_context_t *perf);

static inline ucs_status_t
uct_perf_md_mem_reg(uct_md_h md, void *address, size_t length, unsigned flags,
                    ucs_memory_type_t mem_type, uct_mem_h *memh_p)
{
    uct_md_mem_reg_params_t params;

    params.field_mask = UCT_MD_MEM_REG_FIELD_FLAGS |
                        UCT_MD_MEM_REG_FIELD_MEM_TYPE;
    params.flags      = flags;
    params.mem_type   = mem_type;

    return uct_md_mem_reg_v2(md, address, length, &params, memh_p);
}

void uct_perf_test_free_mem(ucx_perf_context_t *perf);
ucs_status_t ucx_perf_thread_spawn(ucx_perf_context_t *perf,
                                   ucx_perf_result_t* result);
void ucx_perf_test_prepare_new_run(ucx_perf_context_t *perf,
                                   const ucx_perf_params_t *params);
ucs_status_t
ucx_perf_do_warmup(ucx_perf_context_t *perf, const ucx_perf_params_t *params);

/**
 * Get the total length of the message size given by parameters
 */
size_t ucx_perf_get_message_size(const ucx_perf_params_t *params);

/**
 * Get the size of the buffer used by a single thread: the span of the strided
 * IOV elements if iov_stride is set, otherwise the total message size
 */
size_t ucx_perf_get_thread_buffer_size(const ucx_perf_params_t *params);

/**
 * Get the number of message buffers that consecutive operations rotate
 * through: the requested count, or one derived from the message size if no
 * count is requested
 */
size_t ucx_perf_get_buffer_count(const ucx_perf_params_t *params);

void ucx_perf_report(ucx_perf_context_t *perf);

ucs_status_t ucx_perf_allocators_init_thread(ucx_perf_context_t *perf);

const ucx_perf_allocator_t *ucx_perf_allocator_by_name(const char *name);


static UCS_F_ALWAYS_INLINE ucs_memory_type_t
ucx_perf_allocator_default_resolve_mem_type(
        const ucx_perf_allocator_t *allocator)
{
    return allocator->default_mem_type;
}

static UCS_F_ALWAYS_INLINE ucs_memory_type_t ucx_perf_allocator_mem_type(
        const ucx_perf_context_t *perf, const ucx_perf_allocator_t *allocator,
        const void *address, size_t length)
{
    if (allocator->detect_mem_type != NULL) {
        return allocator->detect_mem_type(perf, address, length);
    }

    return allocator->resolve_mem_type(allocator);
}

static UCS_F_ALWAYS_INLINE const char *
ucx_perf_mem_alloc_name(const ucx_perf_params_t *params, int is_send)
{
    const char *alloc_name;
    ucs_memory_type_t mem_type;

    alloc_name = is_send ? params->send_mem_alloc_name :
                           params->recv_mem_alloc_name;
    if (alloc_name[0] != '\0') {
        return alloc_name;
    }

    mem_type = is_send ? params->send_mem_type : params->recv_mem_type;
    return ucs_memory_type_names[mem_type];
}

/*
 * Return the device requested for this process, or UCX_PERF_MEM_DEV_DEFAULT
 */
static inline int
ucx_perf_get_device_id(const ucx_perf_context_t *perf, unsigned group_index)
{
    int device_id;

    if (perf->params.flags & UCX_PERF_TEST_FLAG_LOOPBACK) {
        device_id = perf->params.recv_device_id;
        if (device_id == UCX_PERF_MEM_DEV_DEFAULT) {
            device_id = perf->params.send_device_id;
        }
    } else {
        device_id = (group_index == 0) ? perf->params.recv_device_id :
                                         perf->params.send_device_id;
    }

    return device_id;
}

static inline ucs_status_t
ucx_perf_get_device_index(const ucx_perf_context_t *perf,
                          unsigned group_index, unsigned device_count,
                          const char *device_type,
                          unsigned *device_index_p)
{
    int device_id = ucx_perf_get_device_id(perf, group_index);

    if (device_count == 0) {
        ucs_error("no %s devices available", device_type);
        return UCS_ERR_NO_DEVICE;
    }

    if (device_id == UCX_PERF_MEM_DEV_DEFAULT) {
        *device_index_p = group_index % device_count;
        return UCS_OK;
    }

    if ((device_id < 0) || ((unsigned)device_id >= device_count)) {
        ucs_error("%s device index %d is invalid for %u available devices",
                  device_type, device_id, device_count);
        return UCS_ERR_NO_DEVICE;
    }

    *device_index_p = device_id;
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE int ucx_perf_context_done(ucx_perf_context_t *perf)
{
    return ucs_unlikely((perf->current.iters >= perf->max_iter) ||
                        (perf->current.time  > perf->end_time));
}

static inline void ucx_perf_get_time(ucx_perf_context_t *perf)
{
    perf->current.time_acc = ucs_get_accurate_time();
}

static inline void ucx_perf_omp_barrier(ucx_perf_context_t *perf)
{
#if _OPENMP
    if (perf->params.thread_count > 1) {
#pragma omp barrier
    }
#endif
}

static UCS_F_ALWAYS_INLINE void ucx_perf_update(ucx_perf_context_t *perf,
                                                ucx_perf_counter_t iters,
                                                ucx_perf_counter_t msgs,
                                                size_t bytes_per_iter)
{
    perf->current.time   = ucs_get_time();
    perf->current.iters += iters;
    perf->current.bytes += msgs * bytes_per_iter;
    perf->current.msgs  += msgs;

    if (iters == 1) {
        perf->timing_queue[perf->timing_queue_head] = perf->current.time -
                                                      perf->prev_time;
        ++perf->timing_queue_head;
        if (perf->timing_queue_head == TIMING_QUEUE_SIZE) {
            perf->timing_queue_head = 0;
        }
    }

    perf->prev_time = perf->current.time;

    if (ucs_unlikely((perf->current.time - perf->prev.time) >=
                     perf->report_interval) &&
        (perf->current.iters < perf->max_iter)) {
        ucx_perf_report(perf);
    }
}

END_C_DECLS

#endif
