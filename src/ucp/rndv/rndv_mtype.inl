/*
 * Copyright (C) 2021-2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
 * See file LICENSE for terms.
 */

#ifndef UCP_RNDV_MTYPE_INL_
#define UCP_RNDV_MTYPE_INL_

#include "proto_rndv.inl"
#include "rndv.h"

#include <ucp/core/ucp_worker.h>


static ucp_ep_h ucp_proto_rndv_mtype_ep(ucp_worker_t *worker,
                                        ucs_memory_type_t frag_mem_type,
                                        ucs_memory_type_t buf_mem_type)
{
    if (worker->mem_type_ep[buf_mem_type] != NULL) {
        return worker->mem_type_ep[buf_mem_type];
    }

    return worker->mem_type_ep[frag_mem_type];
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rndv_mtype_init(const ucp_proto_init_params_t *init_params,
                          ucs_memory_type_t frag_mem_type,
                          ucp_md_map_t *mdesc_md_map_p, size_t *frag_size_p)
{
    ucp_worker_h worker        = init_params->worker;
    ucp_context_h context      = worker->context;
    ucs_memory_type_t mem_type = init_params->select_param->mem_type;

    if ((ucp_proto_rndv_mtype_ep(worker, frag_mem_type, mem_type) == NULL) ||
        !init_params->worker->context->config.ext.memtype_copy_enable ||
        !ucp_proto_init_check_op(init_params, UCP_PROTO_RNDV_OP_ID_MASK)) {
        return UCS_ERR_UNSUPPORTED;
    }

    *mdesc_md_map_p = context->reg_md_map[frag_mem_type];
    *frag_size_p    = context->config.ext.rndv_frag_size[frag_mem_type];

    return UCS_OK;
}

/**
 * Reschedule a pending throttled request after a fragment is released back to
 * the mpool, or a copy to a fragment completes if the copies are limited, from
 * the first @a num_queues queues.  Dequeue priority:
 * PUT/GET > RTR.
 *
 * Priority rationale:
 * PUT/GET - Completing a PUT or GET frees a staging buffer, reducing memory
 *           pressure. PUT also unblocks the remote side.
 * RTR     - Scheduling RTR triggers a remote PUT allocation, increasing total
 *           memory pressure.
 */
static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_fc_reschedule_pending(ucp_worker_h worker,
                                           unsigned num_queues)
{
    ucp_request_t *pending_req;
    unsigned q_index;

    ucs_assert(num_queues <= UCP_WORKER_RNDV_FC_OP_LAST);

    /* Dequeue from highest-priority non-empty queue (PUT/GET before RTR) */
    for (q_index = 0; q_index < num_queues; q_index++) {
        if (ucs_queue_is_empty(&worker->rndv_mtype_fc.pending_q[q_index])) {
            continue;
        }

        pending_req = ucs_queue_pull_elem_non_empty(
                &worker->rndv_mtype_fc.pending_q[q_index], ucp_request_t,
                send.rndv.fc.queue_elem);
        ucs_assert(pending_req->send.rndv.fc_state ==
                   UCP_REQUEST_RNDV_MTYPE_FC_QUEUED);
        pending_req->send.rndv.fc_state = UCP_REQUEST_RNDV_MTYPE_FC_RESCHED;
        ucp_trace_req(pending_req, "mtype_fc: dequeue %s",
                      (q_index == UCP_WORKER_RNDV_FC_OP_RTR) ? "rtr" : "put/get");
        ucs_callbackq_add_oneshot(&worker->uct->progress_q, pending_req->send.ep,
                                  ucp_proto_rndv_mtype_fc_reschedule_cb,
                                  pending_req);
        /* The retry is not tied to any event, so wake up a blocked worker */
        ucp_worker_signal_internal(worker);
        return;
    }
}

/* Whether a reserved fragment pool can exist, see ucp_rndv_mpool_get() */
static UCS_F_ALWAYS_INLINE int
ucp_proto_rndv_mtype_frag_has_reserve(ucp_context_h context)
{
    const size_t max_mem = context->config.ext.rndv_frag_worker_max_mem;

    /* A reserved pool exists whenever the quota is limited */
    return (max_mem != UCS_MEMUNITS_INF) && (max_mem != UCS_MEMUNITS_AUTO);
}

/* Throttle a request until ucp_proto_rndv_mtype_fc_reschedule_pending() */
static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_fc_enqueue(ucp_request_t *req, unsigned fc_op)
{
    ucp_worker_h worker = req->send.ep->worker;

    UCP_WORKER_STAT_RNDV(worker, MTYPE_FC_THROTTLED, 1);
    ucs_assert(req->send.rndv.fc_state == UCP_REQUEST_RNDV_MTYPE_FC_NONE);
    req->send.rndv.fc_state = UCP_REQUEST_RNDV_MTYPE_FC_QUEUED;
    ucs_queue_push(&worker->rndv_mtype_fc.pending_q[fc_op],
                   &req->send.rndv.fc.queue_elem);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rndv_mtype_request_init(ucp_request_t *req,
                                  ucs_memory_type_t frag_mem_type,
                                  ucs_sys_device_t frag_sys_dev,
                                  unsigned fc_op)
{
    ucp_ep_h ep         = req->send.ep;
    ucp_worker_h worker = ep->worker;
    /* A rescheduled request owns the wakeup of a fragment which was released
     * back to the mpool, and must pass it on if it does not consume one. */
    int owns_wakeup     = (req->send.rndv.fc_state ==
                           UCP_REQUEST_RNDV_MTYPE_FC_RESCHED);
    ucs_status_t status;

    /* A queued request is retried only after being rescheduled */
    ucs_assert(req->send.rndv.fc_state != UCP_REQUEST_RNDV_MTYPE_FC_QUEUED);
    if (owns_wakeup) {
        ucp_proto_rndv_mtype_fc_leave(req);
    }

    req->send.rndv.mdesc = NULL;
    status               = UCS_ERR_NO_RESOURCE;

    /* PUT/GET take from the reserved pool first, so that the shared pool
     * stays available for RTR as long as possible */
    if ((fc_op != UCP_WORKER_RNDV_FC_OP_RTR) &&
        ucp_proto_rndv_mtype_frag_has_reserve(worker->context)) {
        status = ucp_rndv_mpool_get(worker, frag_mem_type, frag_sys_dev,
                                    UCP_WORKER_RNDV_FRAG_POOL_RESERVED,
                                    &req->send.rndv.mdesc);
        if ((status == UCS_OK) && owns_wakeup) {
            /* The wakeup may have been for a shared fragment, which is then
             * still free, so pass it on rather than leave it unused. */
            ucp_proto_rndv_mtype_fc_reschedule_pending(
                                    worker, UCP_WORKER_RNDV_FC_OP_LAST);
        }
    }

    if (status == UCS_ERR_NO_RESOURCE) {
        status = ucp_rndv_mpool_get(worker, frag_mem_type, frag_sys_dev,
                                    UCP_WORKER_RNDV_FRAG_POOL_SHARED,
                                    &req->send.rndv.mdesc);
    }

    if (status != UCS_ERR_NO_RESOURCE) {
        if ((status != UCS_OK) && owns_wakeup) {
            /* The caller aborts the request, so the wakeup would be lost. */
            ucp_proto_rndv_mtype_fc_reschedule_pending(
                                    worker, UCP_WORKER_RNDV_FC_OP_LAST);
        }

        return status;
    }

    /* Quota exhausted - throttle by queuing the request in the appropriate
     * pending queue ordered by priority. */
    ucp_trace_req(req,
                  "mtype_fc: quota exhausted, queue %s mem_type %s "
                  "sys_dev %u",
                  (fc_op == UCP_WORKER_RNDV_FC_OP_RTR) ? "rtr" : "put/get",
                  ucs_memory_type_names[frag_mem_type],
                  frag_sys_dev);
    ucp_proto_rndv_mtype_fc_enqueue(req, fc_op);

    return UCS_ERR_NO_RESOURCE;
}

static UCS_F_ALWAYS_INLINE uct_mem_h
ucp_proto_rndv_mtype_get_memh(ucp_request_t *req, ucp_md_index_t md_index)
{
    ucp_mem_desc_t *mdesc = req->send.rndv.mdesc;

    if (md_index == UCP_NULL_RESOURCE) {
        return UCT_MEM_HANDLE_NULL;
    }

    ucs_assertv(UCS_BIT(md_index) & mdesc->memh->md_map,
                "md_index=%d md_map=0x%" PRIx64, md_index,
                mdesc->memh->md_map);
    return mdesc->memh->uct[md_index];
}

static ucp_ep_h ucp_proto_rndv_req_mtype_ep(ucp_request_t *req)
{
    ucp_ep_h mem_type_ep;

    mem_type_ep = ucp_proto_rndv_mtype_ep(req->send.ep->worker,
                                          req->send.rndv.mdesc->memh->mem_type,
                                          req->send.state.dt_iter.mem_info.type);
    ucs_assert(mem_type_ep != NULL);

    return mem_type_ep;
}

static UCS_F_ALWAYS_INLINE uct_mem_h
ucp_proto_rndv_mtype_get_req_memh(ucp_request_t *req)
{
    ucp_ep_h mtype_ep          = ucp_proto_rndv_req_mtype_ep(req);
    ucp_lane_index_t lane      = ucp_ep_config(mtype_ep)->key.rma_bw_lanes[0];
    ucp_md_index_t md_index    = ucp_ep_md_index(mtype_ep, lane);

    return ucp_proto_rndv_mtype_get_memh(req, md_index);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_iov_init(ucp_request_t *req, void *buffer,
                              size_t length, size_t offset, uct_mem_h memh,
                              uct_iov_t *iov)
{
    ucs_assert(req->send.state.dt_iter.dt_class == UCP_DATATYPE_CONTIG);

    iov->length = length;
    iov->buffer = UCS_PTR_BYTE_OFFSET(buffer, offset);
    iov->memh   = memh;
    iov->stride = 0;
    iov->count  = 1;
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_next_iov(ucp_request_t *req,
                              const ucp_proto_rndv_bulk_priv_t *rpriv,
                              const ucp_proto_multi_lane_priv_t *lpriv,
                              ucp_datatype_iter_t *next_iter, uct_iov_t *iov)
{
    size_t max_payload = ucp_proto_rndv_bulk_max_payload(req, rpriv, lpriv);
    size_t length      = ucp_datatype_iter_next(&req->send.state.dt_iter,
                                                max_payload, next_iter);
    uct_mem_h memh     = ucp_proto_rndv_mtype_get_memh(req,
                                                       lpriv->super.md_index);

    ucp_proto_rndv_mtype_iov_init(req, req->send.rndv.mdesc->ptr, length,
                                  req->send.state.dt_iter.offset, memh, iov);
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_proto_rndv_mtype_copy(
        ucp_request_t *req, void *buffer, uct_mem_h memh,
        ucs_memory_type_t frag_mem_type, uct_ep_put_zcopy_func_t copy_func,
        uct_completion_callback_t comp_func, const char *mode)
{
    ucp_ep_h mtype_ep     = ucp_proto_rndv_mtype_ep(
                              req->send.ep->worker, frag_mem_type,
                              req->send.state.dt_iter.mem_info.type);
    ucp_lane_index_t lane = ucp_ep_config(mtype_ep)->key.rma_bw_lanes[0];
    ucp_context_t UCS_V_UNUSED *context = req->send.ep->worker->context;
    ucs_status_t status;
    uct_iov_t iov;

    ucp_trace_req(req, "buffer %p copy-%s %p %s-%s using memtype-ep %p lane[%d]",
                  buffer, mode, req->send.state.dt_iter.type.contig.buffer,
                  ucs_memory_type_names[req->send.state.dt_iter.mem_info.type],
                  ucs_memory_type_names[frag_mem_type],
                  mtype_ep, lane);

    ucp_proto_completion_init(&req->send.state.uct_comp, comp_func);

    /* Set up IOV pointing to the mdesc */
    ucp_proto_rndv_mtype_iov_init(req, buffer, req->send.state.dt_iter.length,
                                  0, memh, &iov);

    /* Copy from mdesc to user buffer */
    ucs_assert(req->send.state.dt_iter.dt_class == UCP_DATATYPE_CONTIG);
    status = copy_func(ucp_ep_get_lane(mtype_ep, lane), &iov, 1,
                       (uintptr_t)req->send.state.dt_iter.type.contig.buffer,
                       UCT_INVALID_RKEY, &req->send.state.uct_comp);
    ucp_trace_req(req, "buffer %p copy returned %s", buffer,
                  ucs_status_string(status));
    ucs_assert(status != UCS_ERR_NO_RESOURCE);

    if (status != UCS_INPROGRESS) {
        ucp_invoke_uct_completion(&req->send.state.uct_comp, status);
    }

    return status;
}

static UCS_F_ALWAYS_INLINE int
ucp_proto_rndv_mtype_fc_reschedule_pred(const ucs_callbackq_elem_t *elem,
                                        void *arg)
{
    return (elem->cb == ucp_proto_rndv_mtype_fc_reschedule_cb) &&
           (elem->arg == arg);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_fc_cancel(ucp_request_t *req, unsigned fc_op)
{
    ucp_ep_h ep         = req->send.ep;
    ucp_worker_h worker = ep->worker;
    int owns_wakeup;

    ucs_assert(fc_op < UCP_WORKER_RNDV_FC_OP_LAST);

    if (req->send.rndv.fc_state == UCP_REQUEST_RNDV_MTYPE_FC_NONE) {
        return;
    }

    if (req->send.rndv.fc_state == UCP_REQUEST_RNDV_MTYPE_FC_QUEUED) {
        ucp_trace_req(req, "mtype_fc: remove aborted request from queue");
        /* O(n) for a single request; endpoint purge and reconfiguration
         * dequeue all requests of the endpoint in one pass instead */
        ucs_queue_remove(&worker->rndv_mtype_fc.pending_q[fc_op],
                         &req->send.rndv.fc.queue_elem);
        owns_wakeup = 0;
    } else {
        ucs_assert(req->send.rndv.fc_state ==
                   UCP_REQUEST_RNDV_MTYPE_FC_RESCHED);
        ucp_trace_req(req, "mtype_fc: remove aborted reschedule callback");
        /* No-op if the callback was already dispatched and the retry is in
         * progress. */
        ucs_callbackq_remove_oneshot(&worker->uct->progress_q, ep,
                                     ucp_proto_rndv_mtype_fc_reschedule_pred,
                                     req);
        owns_wakeup = 1;
    }

    ucp_proto_rndv_mtype_fc_leave(req);

    if (owns_wakeup) {
        /* A fragment was already released on behalf of this request, so pass
         * the wakeup to the next waiter rather than dropping it, otherwise the
         * remaining waiters could stall while the fragment is free. */
        ucp_proto_rndv_mtype_fc_reschedule_pending(worker,
                                                   UCP_WORKER_RNDV_FC_OP_LAST);
    }
}

/**
 * Release the staging buffer back to the mpool and reschedule a request that
 * waits for a fragment.  This pairs with ucp_proto_rndv_mtype_request_init()
 * which allocates the mdesc from the mpool.
 */
static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_mdesc_release(ucp_request_t *req)
{
    ucp_worker_h worker          = req->send.ep->worker;
    ucp_mem_desc_t *mdesc        = req->send.rndv.mdesc;
    ucp_rndv_mpool_priv_t *mpriv = ucs_mpool_priv(ucs_mpool_obj_owner(mdesc));
    unsigned num_queues;

    /* Only PUT/GET requests can use a fragment of the reserved pool. A woken
     * up PUT/GET which takes a reserved fragment passes its wakeup on, see
     * ucp_proto_rndv_mtype_request_init(), so a shared fragment freed in the
     * meantime is not left without a waiter. */
    num_queues = (mpriv->pool == UCP_WORKER_RNDV_FRAG_POOL_RESERVED) ?
                                           (UCP_WORKER_RNDV_FC_OP_PUT + 1) :
                                           UCP_WORKER_RNDV_FC_OP_LAST;

    ucs_mpool_put_inline(mdesc);
    req->send.rndv.mdesc = NULL;

    /* Without a quota, the queued requests do not wait for a fragment but for a
     * copy to complete, see ucp_proto_rndv_put_mtype_copy_progress() */
    if (ucp_proto_rndv_mtype_frag_has_reserve(worker->context)) {
        ucp_proto_rndv_mtype_fc_reschedule_pending(worker, num_queues);
    }
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_proto_rndv_mdesc_mtype_copy(ucp_request_t *req,
                                uct_ep_put_zcopy_func_t copy_func,
                                uct_completion_callback_t comp_func,
                                const char *mode)
{
    ucp_mem_desc_t *mdesc = req->send.rndv.mdesc;

    return ucp_proto_rndv_mtype_copy(
                 req, mdesc->ptr, ucp_proto_rndv_mtype_get_req_memh(req),
                 mdesc->memh->mem_type, copy_func, comp_func, mode);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_mtype_query_desc(const ucp_proto_query_params_t *params,
                                ucs_memory_type_t frag_mem_type,
                                ucp_proto_query_attr_t *attr,
                                const char *xfer_desc)
{
    UCS_STRING_BUFFER_FIXED(strb, attr->desc, sizeof(attr->desc));
    ucp_context_h context      = params->worker->context;
    ucs_memory_type_t mem_type = params->select_param->mem_type;
    ucp_ep_h mtype_ep;
    ucp_lane_index_t lane;
    ucp_rsc_index_t rsc_index;
    const char *tl_name;

    /* Make coverity happy */
    ucs_assertv(frag_mem_type < UCS_MEMORY_TYPE_UNKNOWN, "frag_mem_type = %u",
                frag_mem_type);

    mtype_ep  = ucp_proto_rndv_mtype_ep(params->worker, frag_mem_type,
                                        mem_type);
    ucs_assert(mtype_ep != NULL);

    lane      = ucp_ep_config(mtype_ep)->key.rma_bw_lanes[0];
    rsc_index = ucp_ep_get_rsc_index(mtype_ep, lane);
    tl_name   = context->tl_rscs[rsc_index].tl_rsc.tl_name;

    if (ucp_proto_select_op_id(params->select_param) == UCP_OP_ID_RNDV_SEND) {
        ucs_string_buffer_appendf(&strb, "%s, ", tl_name);
    }

    ucs_string_buffer_appendf(&strb, "%s", xfer_desc);

    if (ucp_proto_select_op_id(params->select_param) == UCP_OP_ID_RNDV_RECV) {
        ucs_string_buffer_appendf(&strb, ", %s", tl_name);
    }

    ucs_string_buffer_appendf(&strb, ", frag %s",
                              ucs_memory_type_names[frag_mem_type]);
}

#endif
