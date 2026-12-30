/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018. ALL RIGHTS RESERVED.
 * Copyright (C) Dmitry Spikhalsky 2026. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCT_CUDA_IFACE_H
#define UCT_CUDA_IFACE_H

#include <uct/base/uct_iface.h>
#include <ucs/sys/preprocessor.h>
#include <ucs/profile/profile.h>
#include <ucs/sys/checker.h>
#include <ucs/async/eventfd.h>
#include <ucs/datastruct/khash.h>
#include <ucs/datastruct/mpool.h>
#include <uct/cuda/base/cuda_util.h>



typedef enum uct_cuda_base_gen {
    UCT_CUDA_BASE_GEN_P100 = 6,
    UCT_CUDA_BASE_GEN_V100 = 7,
    UCT_CUDA_BASE_GEN_A100 = 8,
    UCT_CUDA_BASE_GEN_H100 = 9,
    UCT_CUDA_BASE_GEN_B100 = 10,
    UCT_CUDA_BASE_GEN_BRTX = 12  /* Blackwell RTX */
} uct_cuda_base_gen_t;


typedef struct {
    /* Needed to allow queue descriptor to be added to iface queue */
    ucs_queue_elem_t  queue;
    /* Stream on which asynchronous memcpy operations are enqueued */
    CUstream          stream;
    /* Queue of cuda events */
    ucs_queue_head_t  event_queue;
    /* Event fd to signal from the wakeup callback */
    int               eventfd;
    /* Nonzero while a wakeup callback is enqueued on the stream */
    volatile uint32_t wakeup_pending;
} uct_cuda_queue_desc_t;


typedef struct {
    ucs_queue_elem_t queue;
    CUevent          event;
    uct_completion_t *comp;
} uct_cuda_event_desc_t;


static UCS_F_ALWAYS_INLINE void*
uct_cuda_base_event_desc_mpool_get(ucs_mpool_t *mp)
{
    uct_cuda_event_desc_t *event_desc =
            (uct_cuda_event_desc_t*)ucs_mpool_get(mp);

    if (ucs_likely(event_desc != NULL)) {
        VALGRIND_MAKE_MEM_DEFINED(&event_desc->event,
                                  sizeof(event_desc->event));
    }

    return event_desc;
}


/* Base flush descriptor */
typedef struct {
    /* How many streams are currently active */
    uint32_t          stream_counter;
    uct_completion_t *comp;
} uct_cuda_flush_desc_t;


/* Stream Flush descriptor */
typedef struct {
    uct_cuda_event_desc_t  super;
    /* Pointer to base flush descriptor */
    uct_cuda_flush_desc_t *flush_desc;
    uct_completion_t       comp;
} uct_cuda_flush_stream_desc_t;


typedef struct {
    /* CUDA context handle */
    CUcontext          ctx;
    /* CUDA device, if @ctx is a primary context. CU_DEVICE_INVALID otherwise */
    CUdevice           cuda_device;
    /* CUDA context id */
    unsigned long long ctx_id;
    /* pool of cuda events to check completion of memcpy operations */
    ucs_mpool_t        event_mp;
} uct_cuda_ctx_rsc_t;


/* Hash map for CUDA context resources. The key is the CUDA context Id. */
KHASH_INIT(cuda_ctx_rscs, unsigned long long, uct_cuda_ctx_rsc_t*, 1,
           kh_int64_hash_func, kh_int64_hash_equal);


typedef uct_cuda_ctx_rsc_t* (*uct_cuda_create_rsc_fn_t)(uct_iface_h);
typedef void (*uct_cuda_destroy_rsc_fn_t)(uct_iface_h, uct_cuda_ctx_rsc_t*);
typedef void (*uct_cuda_complete_event_fn_t)(uct_iface_h, uct_cuda_event_desc_t*);


typedef struct {
    uct_cuda_create_rsc_fn_t     create_rsc;
    uct_cuda_destroy_rsc_fn_t    destroy_rsc;
    uct_cuda_complete_event_fn_t complete_event;
} uct_cuda_iface_ops_t;


typedef struct {
    uct_base_iface_t          super;
    int                       eventfd;
    /* CUDA resources per context */
    khash_t(cuda_ctx_rscs)    ctx_rscs;
    /* list of queues which require progress */
    ucs_queue_head_t          active_queue;
    uct_cuda_iface_ops_t      *ops;
    /* Pool for flush events */
    ucs_mpool_t               flush_mpool;

    struct {
        unsigned              max_events;
        unsigned              max_poll;
        size_t                event_desc_size;
    } config;
} uct_cuda_iface_t;

ucs_status_t uct_cuda_base_iface_event_fd_get(uct_iface_h tl_iface, int *fd_p);

ucs_status_t uct_cuda_base_iface_event_fd_arm(uct_iface_h tl_iface,
                                              unsigned events);

unsigned uct_cuda_base_iface_progress(uct_iface_h tl_iface);

ucs_status_t uct_cuda_base_iface_flush(uct_iface_h tl_iface, unsigned flags,
                                       uct_completion_t *comp);

ucs_status_t
uct_cuda_base_ep_flush(uct_ep_h tl_ep, unsigned flags, uct_completion_t *comp);
ucs_status_t
uct_cuda_base_query_devices_common(
        uct_md_h md, uct_device_type_t dev_type,
        uct_tl_device_resource_t **tl_devices_p, unsigned *num_tl_devices_p);

ucs_status_t uct_cuda_base_ctx_rsc_create(uct_cuda_iface_t *iface,
                                          unsigned long long ctx_id,
                                          uct_cuda_ctx_rsc_t **ctx_rsc_p);

void uct_cuda_base_queue_desc_init(uct_cuda_queue_desc_t *qdesc);

void uct_cuda_base_queue_desc_destroy(const uct_cuda_ctx_rsc_t *ctx_rsc,
                                      uct_cuda_queue_desc_t *qdesc);

void uct_cuda_base_stream_destroy(const uct_cuda_ctx_rsc_t *ctx_rsc,
                                  CUstream *stream);

#if (__CUDACC_VER_MAJOR__ >= 100000)
void CUDA_CB uct_cuda_base_iface_stream_cb_fxn(void *arg);
#else
void CUDA_CB uct_cuda_base_iface_stream_cb_fxn(CUstream hStream,  CUresult status,
                                               void *arg);
#endif

UCS_CLASS_INIT_FUNC(uct_cuda_iface_t, uct_iface_ops_t *tl_ops,
                    uct_iface_internal_ops_t *ops, uct_md_h md,
                    uct_worker_h worker, const uct_iface_params_t *params,
                    const uct_iface_config_t *tl_config, const char *dev_name);


static UCS_F_ALWAYS_INLINE ucs_status_t
uct_cuda_base_ctx_rsc_get(uct_cuda_iface_t *iface, unsigned long long ctx_id,
                          uct_cuda_ctx_rsc_t **ctx_rsc_p)
{
    khiter_t iter;

    iter = kh_get(cuda_ctx_rscs, &iface->ctx_rscs, ctx_id);
    if (ucs_likely(iter != kh_end(&iface->ctx_rscs))) {
        *ctx_rsc_p = kh_value(&iface->ctx_rscs, iter);
        return UCS_OK;
    }

    return uct_cuda_base_ctx_rsc_create(iface, ctx_id, ctx_rsc_p);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
uct_cuda_base_init_stream(CUstream *stream)
{
    if (ucs_likely(*stream != NULL)) {
        return UCS_OK;
    }

    return UCT_CUDADRV_FUNC_LOG_ERR(
            cuStreamCreate(stream, CU_STREAM_NON_BLOCKING));
}

#endif
