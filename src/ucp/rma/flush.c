/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <ucp/core/ucp_ep.h>
#include <ucp/wireup/wireup_ep.h>
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_request.inl>

#include "rma.inl"

static unsigned ucp_ep_flush_resume_slow_path_callback(void *arg);
static unsigned ucp_ep_flush_failover_oneshot_cb(void *arg);
static unsigned ucp_ep_pending_rma_reqs_resume(void *arg);
static void ucp_ep_flush_request_resched(ucp_ep_h ep, ucp_request_t *req);

static void
ucp_ep_flush_request_update_uct_comp(ucp_request_t *req, int diff,
                                     ucp_lane_map_t new_started_lanes)
{
    ucp_lane_map_t started_lanes;

    ucs_assertv((req->send.state.uct_comp.count + diff) >= 0,
                "req=%p comp=%p count=%d diff=%d", req,
                &req->send.state.uct_comp, req->send.state.uct_comp.count,
                diff);
    ucs_assertv(!(req->send.flush.started_lanes & new_started_lanes),
                "req=%p started_lanes=0x%" PRIx64
                " new_started_lanes=0x%" PRIx64,
                req, req->send.flush.started_lanes, new_started_lanes);

    started_lanes = req->send.flush.started_lanes | new_started_lanes;

    ucp_trace_req(req,
                  "flush update ep %p comp_count %d->%d num_lanes %d->%d "
                  "started_lanes 0x%" PRIx64 "->0x%" PRIx64,
                  req->send.ep, req->send.state.uct_comp.count,
                  req->send.state.uct_comp.count + diff,
                  ucs_popcount(req->send.flush.all_lanes), ucp_ep_num_lanes(req->send.ep),
                  req->send.flush.started_lanes, started_lanes);

    req->send.state.uct_comp.count += diff;
    req->send.flush.started_lanes  = started_lanes;
}

/**
 * Update an in-progress flush after the endpoint's live lanes changed.
 *
 * Lanes that disappeared before their flush started no longer need a
 * completion. Lanes already started remain accounted for by their completion
 * or discard flow. Newly created lanes need a completion and are added to the
 * requested lane mask.
 *
 * If the lane generation changed without changing the live lane map, a
 * transport endpoint was replaced at the same lane index. Preserve already
 * started completions and restart the current live lanes.
 */
static void
ucp_ep_flush_lane_state_update(ucp_request_t *req, ucp_lane_map_t live_lanes,
                               int lane_generation_changed)
{
    ucp_lane_map_t unstarted_lanes;
    ucp_lane_map_t destroyed_lanes;
    ucp_lane_map_t new_lanes;
    int diff;

    unstarted_lanes = req->send.flush.all_lanes &
                      req->send.flush.lane_mask &
                      ~req->send.flush.started_lanes;
    if (lane_generation_changed) {
        req->send.flush.lane_mask       |= live_lanes;
        req->send.flush.started_lanes    = 0;
        diff = ucs_popcount(live_lanes) - ucs_popcount(unstarted_lanes);
    } else {
        destroyed_lanes = unstarted_lanes & ~live_lanes;
        new_lanes       = live_lanes & ~req->send.flush.all_lanes;
        req->send.flush.lane_mask       |= new_lanes;
        diff = ucs_popcount(new_lanes) - ucs_popcount(destroyed_lanes);
    }

    req->send.flush.all_lanes = live_lanes;
    ucp_ep_flush_request_update_uct_comp(req, diff, 0);
    req->send.flush.lane_generation = req->send.ep->ext->lane_generation;
}

static void ucp_ep_flush_error(ucp_request_t *req, ucp_lane_index_t lane,
                               ucs_status_t status)
{
    ucp_ep_h ep           = req->send.ep;
    ucs_log_level_t level = ucp_ep_config_err_handling_enabled(ep) ?
                            UCS_LOG_LEVEL_TRACE_REQ : UCS_LOG_LEVEL_ERROR;

    ucs_assertv(lane != UCP_NULL_LANE, "req=%p ep=%p lane=%d status=%s",
                req, ep, lane, ucs_status_string(status));

    req->status = status;

    /* Mark lane failed and reconfigure EP for failover */
    if (ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER)) {
        ucp_ep_set_lanes_failed_schedule(ep, UCS_BIT(lane), status);
    }

    ucp_ep_flush_request_update_uct_comp(req, -1, UCS_BIT(lane));

    ucs_log(level, "req %p: error during flush: %s", req,
            ucs_status_string(status));
}

static int ucp_ep_flush_is_completed(ucp_request_t *req)
{
    /* Replay may still be posting earlier requests. Do not complete even if
     * there is nothing to flush on the lanes yet. */
    return !(req->send.ep->flags & UCP_EP_FLAG_BLOCK_FLUSH) &&
           (req->send.flush.sw_state != UCP_FLUSH_SW_STATE_RESTART_PENDING) &&
           (req->send.state.uct_comp.count == 0) && req->send.flush.sw_done;
}

static void ucp_ep_flush_progress(ucp_request_t *req)
{
    ucp_ep_h ep                  = req->send.ep;
    ucp_lane_map_t ep_live_lanes = ucp_ep_get_live_lanes(ep);
    ucp_ep_flush_state_t *flush_state;
    ucp_lane_index_t lane;
    ucs_status_t status;
    uct_ep_h uct_ep;
    ucp_lane_map_t next_lanes;
    int lane_generation_changed;

    ucs_assertv(!(ep->flags & UCP_EP_FLAG_BLOCK_FLUSH), "req=%p ep=%p", req,
                ep);

    if (req->send.flush.sw_state == UCP_FLUSH_SW_STATE_RESTART_PENDING) {
        return;
    }

    /* If the set of live lanes changed since flush operation was submitted,
     * adjust the number of expected completions. Decrement the count only for
     * lanes we never started: started lanes are already accounted for - by
     * ucp_ep_flush_error, by the synchronous-OK decrement, or by the pending
     * uct completion that will be delivered via the discard flow. */
    lane_generation_changed =
            req->send.flush.lane_generation != ep->ext->lane_generation;
    if (ucs_unlikely(lane_generation_changed ||
                     (ep_live_lanes != req->send.flush.all_lanes))) {
        ucp_ep_flush_lane_state_update(req, ep_live_lanes,
                                       lane_generation_changed);
    }

    ucp_trace_req(req,
                  "progress ep=%p flush flags=0x%x started_lanes=0x%" PRIx64
                  " count=%d",
                  ep, ep->flags, req->send.flush.started_lanes,
                  req->send.state.uct_comp.count);

    next_lanes = ep_live_lanes & req->send.flush.lane_mask &
                 ~req->send.flush.started_lanes;

    if (req->send.lane != UCP_NULL_LANE) {
        /* The pending callback exclusively owns this lane until it runs. */
        next_lanes &= ~UCS_BIT(req->send.lane);
    }

    while (next_lanes != 0) {

        /* Search for next lane to start flush */
        lane   = ucs_ffs64(next_lanes);
        next_lanes &= ~UCS_BIT(lane);
        uct_ep = ucp_ep_get_lane(ep, lane);
        if (uct_ep == NULL) {
            ucp_ep_flush_request_update_uct_comp(req, -1, UCS_BIT(lane));
            continue;
        }

        /* Start flush operation on UCT endpoint */
        if (req->send.flush.uct_flags & UCT_FLUSH_FLAG_CANCEL) {
            uct_ep_pending_purge(uct_ep, ucp_ep_err_pending_purge,
                                 UCS_STATUS_PTR(UCS_ERR_CANCELED));
        }
        status = uct_ep_flush(uct_ep, req->send.flush.uct_flags,
                              &req->send.state.uct_comp);
        ucp_trace_req(req, "ep %p flush lane[%d]=%p flags 0x%x: %s",
                      ep, lane, uct_ep, req->send.flush.uct_flags,
                      ucs_status_string(status));
        if (status == UCS_OK) {
            ucp_ep_flush_request_update_uct_comp(req, -1, UCS_BIT(lane));
        } else if (status == UCS_INPROGRESS) {
            ucp_ep_flush_request_update_uct_comp(req, 0, UCS_BIT(lane));
        } else if (status == UCS_ERR_NO_RESOURCE) {
            if (req->send.lane != UCP_NULL_LANE) {
                ucp_trace_req(req,
                              "ep %p not adding pending flush on lane %d "
                              "because it's already pending on lane %d",
                              ep, lane, req->send.lane);
                break;
            }

            status = uct_ep_pending_add(uct_ep, &req->send.uct, 0);
            ucp_trace_req(req, "adding pending flush on ep %p lane[%d]: %s",
                          ep, lane, ucs_status_string(status));
            if (status == UCS_OK) {
                req->send.lane = lane;
            } else if (status == UCS_ERR_BUSY) {
                ucp_ep_flush_request_resched(ep, req);
                return;
            } else {
                ucp_ep_flush_error(req, lane, status);
                break;
            }
        } else {
            ucp_ep_flush_error(req, lane, status);
        }
    }

    if ((req->send.flush.sw_state == UCP_FLUSH_SW_STATE_NOT_STARTED) &&
        (req->send.state.uct_comp.count == 0)) {
        /* Start waiting for remote completions only after all lanes are flushed
         * on the transport level, so we are sure all pending requests were sent.
         * We don't need to wait for remote completions in these cases:
         * - The flush operation is in 'cancel' mode
         * - The endpoint is either not used or did not resolve the peer endpoint,
         *   which means we didn't have any user operations which require remote
         *   completion. In this case, the flush state may not even be initialized.
         */
        if ((req->send.flush.uct_flags & UCT_FLUSH_FLAG_CANCEL) ||
            !ucs_test_all_flags(ep->flags, UCP_EP_FLAG_USED |
                                           UCP_EP_FLAG_REMOTE_ID)) {
            ucp_trace_req(req,
                          "flush ep %p not waiting for remote completions", ep);
            req->send.flush.sw_done = 1;
        } else {
            /* All pending requests were sent, so 'send_sn' value is up-to-date */
            flush_state = ucp_ep_flush_state(ep);
            if (flush_state->send_sn == flush_state->cmpl_sn) {
                req->send.flush.sw_done = 1;
                ucp_trace_req(req, "flush ep=%p remote completions done sn=%d",
                              ep, flush_state->send_sn);
            } else {
                req->send.flush.cmpl_sn = flush_state->send_sn;
                ucs_hlist_add_tail(&flush_state->reqs, &req->send.list);
                ucp_trace_req(req,
                              "flush ep %p add request to ep remote completion "
                              "queue with sn %d", ep, req->send.flush.cmpl_sn);
            }
        }

        req->send.flush.sw_state = UCP_FLUSH_SW_STATE_STARTED;
    }
}

static int
ucp_ep_flush_slow_path_remove_filter(const ucs_callbackq_elem_t *elem,
                                     void *arg)
{
    return (elem->cb == ucp_ep_flush_resume_slow_path_callback) &&
           (elem->arg == arg);
}

static int
ucp_ep_flush_restart_remove_filter(const ucs_callbackq_elem_t *elem,
                                   void *arg)
{
    return (elem->cb == ucp_ep_flush_failover_oneshot_cb) &&
           (elem->arg == arg);
}

void ucp_ep_flush_mem_completion(uct_completion_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t,
                                          send.flush.mem.uct_comp);

    ucs_assertv(req->send.ep->ext->flush_state.mem_in_progress > 0,
                "req=%p uct completion flush_mem_inprogress=%d", req,
                req->send.ep->ext->flush_state.mem_in_progress);
    ucp_trace_req(req, "flush mem uct completion called");
}

static ucs_status_t ucp_ep_flush_mem_start(ucp_request_t *req)
{
    ucp_ep_h ep = req->send.ep;
    size_t count;
    ucp_mem_area_t *entry;
    ucp_worker_remote_flush_key_t key;
    khiter_t khiter;

    if (req->status != UCS_OK) {
        /* The lanes used by the memory flush may already be discarded */
        ucp_trace_req(req, "flush mem: skipped after %s",
                      ucs_status_string(req->status));
        return UCS_OK;
    }

    if (ep->ext->flush_sys_dev_map == 0) {
        /* No other potentially related flushes on this EP */
        ucp_trace_req(req, "flush mem: no work to do");
        return UCS_OK;
    }

    ucs_assertv(ep->flags & UCP_EP_FLAG_FLUSH_STATE_VALID,
                "ep=%p ep->flags=0x%x", ep, ep->flags);

    count                       = ucs_popcount(ep->ext->flush_sys_dev_map);
    req->send.flush.mem.entries = ucs_malloc(count * sizeof(*entry),
                                             "flush_mem_entries");
    if (req->send.flush.mem.entries == NULL) {
        ucs_fatal("Cannot allocate flush mem entries");
    }

    entry  = req->send.flush.mem.entries;
    key.ep = ep;
    ucs_for_each_bit(key.sys_dev, ep->ext->flush_sys_dev_map) {
        khiter = kh_get(ucp_worker_remote_flush, &ep->worker->remote_flush_hash,
                        key);
        ucs_assert(khiter != kh_end(&ep->worker->remote_flush_hash));

        *entry = kh_value(&ep->worker->remote_flush_hash, khiter);
        ++entry;
    }

    ep->ext->flush_sys_dev_map = 0;

    req->send.flush.mem.count           = count;
    req->send.flush.mem.started         = 0;
    req->send.uct.func                  = ucp_ep_flush_mem_progress;
    req->send.flush.mem.uct_comp.func   = ucp_ep_flush_mem_completion;
    req->send.flush.mem.uct_comp.count  = count;
    req->send.flush.mem.uct_comp.status = UCS_OK;

    /* Count one more in-progress memory flush for the EP */
    ep->ext->flush_state.mem_in_progress++;

    ucp_ep_flush_mem_progress(&req->send.uct);

    return UCS_INPROGRESS;
}

static int ucp_flush_check_completion(ucp_request_t *req)
{
    ucp_worker_h worker = req->send.ep->worker;
    ucs_status_t status;

    /* Check if flushed all lanes */
    if (!ucp_ep_flush_is_completed(req)) {
        return 0;
    }

    ucp_trace_req(req, "flush ep %p completed", req->send.ep);
    if (req->send.flush.resume_queued) {
        ucs_callbackq_remove_oneshot(&worker->uct->progress_q, req->send.ep,
                                     ucp_ep_flush_slow_path_remove_filter, req);
        req->send.flush.resume_queued = 0;
    }

    status = ucp_ep_flush_mem_start(req);
    if (status == UCS_OK) {
        /* Nothing more to perform regarding memory specific flush */
        req->send.flushed_cb(req);
    }

    return 1;
}

static int ucp_ep_flush_wait_for_rma(ucp_request_t *req)
{
    ucp_ep_h ep               = req->send.ep;
    ucs_hlist_head_t *pending = &ep->ext->pending_rma_reqs;

    if (!req->send.flush.wait_rma_reqs || ucs_hlist_is_empty(pending) ||
        !(ucs_hlist_head_elem(pending, ucp_request_t, send.list)->flags &
          UCP_REQUEST_FLAG_BLOCK_FLUSH)) {
        return 0;
    }

    ucp_trace_req(req, "flush ep %p wait for pending RMA requests", ep);
    req->send.lane = UCP_NULL_LANE;
    ucp_ep_pending_rma_reqs_add(req);
    return 1;
}

/* A flush pending on a surviving lane must wait for replay before
 * flushing the new set of lanes. */
static int ucp_ep_flush_wait_for_replay(ucp_request_t *req)
{
    return (req->send.flush.lane_generation !=
            req->send.ep->ext->lane_generation) &&
           ucp_ep_err_mode_eq(req->send.ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
           ucp_ep_flush_wait_for_rma(req);
}

static unsigned ucp_ep_flush_resume_slow_path_callback(void *arg)
{
    ucp_request_t *req = arg;

    ucs_assert(req->send.lane == UCP_NULL_LANE);
    ucp_trace_req(req, "resume slow path callback comp %d",
                  req->send.state.uct_comp.count);

    req->send.flush.resume_queued = 0;
    if (!ucp_ep_flush_wait_for_replay(req)) {
        ucp_ep_flush_progress(req);
        ucp_flush_check_completion(req);
    }
    return 0;
}

static void ucp_ep_flush_assert_started_lanes(ucp_ep_h ep, ucp_request_t *req)
{
#if UCS_ENABLE_ASSERT
    ucp_lane_index_t lane;
    uct_ep_h uct_ep;

    ucs_assertv((req->send.lane == UCP_NULL_LANE) ||
                !(UCS_BIT(req->send.lane) & req->send.flush.started_lanes),
                "req=%p lane=%d started_lanes=0x%" PRIx64, req,
                req->send.lane, req->send.flush.started_lanes);

    if (ucp_ep_err_mode_eq(ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
        /* Sockaddr endpoints do not recover lanes */
        !ucp_ep_has_cm_lane(ep)) {
        /* A lane still on its wireup proxy cannot have been flushed.
         * Recovery switches lanes one at a time, so another lane may already
         * be on the transport with a flush in progress. */
        ucs_for_each_bit(lane, req->send.flush.started_lanes) {
            uct_ep = ucp_ep_get_lane(ep, lane);
            ucs_assertv((uct_ep == NULL) || !ucp_wireup_ep_test(uct_ep),
                        "req=%p flush started on wireup lane %d"
                        " started_lanes=0x%" PRIx64,
                        req, lane, req->send.flush.started_lanes);
        }
    } else if (ucp_ep_has_cm_lane(ep) ||
               (ucp_ep_config(ep)->p2p_lanes &&
                ep->worker->context->config.ext.proto_request_reset)) {
        /* All lanes are on wireup proxies until the endpoint is connected */
        ucs_assertv(!req->send.flush.started_lanes,
                    "req=%p flush started_lanes=0x%" PRIx64, req,
                    req->send.flush.started_lanes);
    } else {
        /* Only lanes connected to iface can be started/flushed before
         * wireup is done because connect2iface does not create wireup_ep
         * without cm mode */
        ucs_assertv(!(req->send.flush.started_lanes &
                      ucp_ep_config(ep)->p2p_lanes),
                    "req=%p flush started_lanes=0x%" PRIx64
                    " p2p_lanes=0x%" PRIx64,
                    req, req->send.flush.started_lanes,
                    ucp_ep_config(ep)->p2p_lanes);
    }
#endif
}

static void ucp_ep_flush_request_resched(ucp_ep_h ep, ucp_request_t *req)
{
    if (ep->flags & UCP_EP_FLAG_BLOCK_FLUSH) {
        /* Request was detached from pending and should be scheduled again */
        ucp_ep_flush_assert_started_lanes(ep, req);
        ucs_assertv(req->send.flush.sw_state ==
                    UCP_FLUSH_SW_STATE_NOT_STARTED, "req=%p sw_state=%d", req,
                    req->send.flush.sw_state);
        req->send.lane = UCP_NULL_LANE;
    }

    if (req->send.flush.resume_queued) {
        return;
    }

    ucp_trace_req(req, "flush ep %p adding slow-path callback to resume flush",
                  ep);
    req->send.flush.resume_queued = 1;
    /* Use the endpoint as a key, to find its requests when it is closed */
    ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                              ucp_ep_flush_resume_slow_path_callback, req);
}

ucs_status_t ucp_ep_flush_progress_pending(uct_pending_req_t *self)
{
    ucp_request_t *req    = ucs_container_of(self, ucp_request_t, send.uct);
    ucp_lane_index_t lane = req->send.lane;
    ucp_ep_h ep           = req->send.ep;
    ucs_status_t status;

    ucs_assert(!(req->flags & UCP_REQUEST_FLAG_COMPLETED));

    if ((req->send.flush.sw_state == UCP_FLUSH_SW_STATE_RESTART_PENDING) ||
        ucp_ep_flush_wait_for_replay(req)) {
        return UCS_OK;
    }

    if (ep->flags & UCP_EP_FLAG_BLOCK_FLUSH) {
        ucp_ep_flush_request_resched(ep, req);
        return UCS_OK;
    }

    ucs_assertv(lane != UCP_NULL_LANE, "ep=%p flush_req=%p lane=%d",
                ep, req, lane);

    status = uct_ep_flush(ucp_ep_get_lane(ep, lane), req->send.flush.uct_flags,
                          &req->send.state.uct_comp);
    ucp_trace_req(req, "flush ep %p lane[%d]=%p: %s", ep, lane,
                  ucp_ep_get_lane(ep, lane), ucs_status_string(status));
    if (status == UCS_OK) {
        ucp_ep_flush_request_update_uct_comp(req, -1, UCS_BIT(lane));
    } else if (status == UCS_INPROGRESS) {
        ucp_ep_flush_request_update_uct_comp(req, 0, UCS_BIT(lane));
    } else if (status != UCS_ERR_NO_RESOURCE) {
        ucp_ep_flush_error(req, lane, status);
    }

    /* Keep ownership through progress so another lane cannot queue the
     * same pending request. Completion may release it. */
    ucp_ep_flush_progress(req);
    if (ucp_flush_check_completion(req)) {
        return UCS_OK;
    }

    /* On NO_RESOURCE the UCT pending queue still owns the request.
     * Rescheduling it could also put it on the pending RMA list. */
    if (status == UCS_ERR_NO_RESOURCE) {
        return status;
    }

    req->send.lane = UCP_NULL_LANE;
    if (req->send.flush.all_lanes & req->send.flush.lane_mask &
        ~req->send.flush.started_lanes) {
        ucp_ep_flush_request_resched(ep, req);
    }

    return UCS_OK;
}

static void ucp_ep_flush_request_reset(ucp_request_t *req)
{
    ucp_lane_map_t lanes       = ucp_ep_get_live_lanes(req->send.ep);
    ucp_lane_map_t flush_lanes = lanes & req->send.flush.lane_mask;

    req->status                     = UCS_OK;
    req->send.lane                  = UCP_NULL_LANE;
    req->send.state.uct_comp.count  = ucs_popcount(flush_lanes);
    req->send.state.uct_comp.status = UCS_OK;
    req->send.flush.all_lanes       = lanes;
    req->send.flush.started_lanes   = 0;
    req->send.flush.uct_flags       = req->send.flush.uct_flags_orig;
    req->send.flush.sw_state        = UCP_FLUSH_SW_STATE_NOT_STARTED;
    req->send.flush.sw_done         = 0;
    req->send.flush.lane_generation = req->send.ep->ext->lane_generation;
}

static unsigned ucp_ep_flush_failover_oneshot_cb(void *arg)
{
    ucp_request_t *req = arg;

    ucp_trace_req(req, "flush restart");
    ucs_assert(req->send.flush.sw_state == UCP_FLUSH_SW_STATE_RESTART_PENDING);
    req->send.flush.lane_mask |= ucp_ep_get_live_lanes(req->send.ep);
    ucp_ep_flush_request_reset(req);

    /* The requests restarted by the lane failure may be queued again */
    if (ucp_ep_flush_wait_for_rma(req)) {
        return 1;
    }

    ucp_ep_flush_progress(req);
    ucp_flush_check_completion(req);
    return 1;
}

void ucp_ep_flush_completion(uct_completion_t *self)
{
    ucp_request_t *req  = ucs_container_of(self, ucp_request_t,
                                          send.state.uct_comp);
    ucs_status_t status = self->status;

    ucp_trace_req(req, "flush completion status=%d", status);

    ucs_assert(!(req->flags & UCP_REQUEST_FLAG_COMPLETED));
    ucs_assert(status != UCS_INPROGRESS);

    req->status = status;

    if (status == UCS_OK) {
        if (ucp_ep_flush_wait_for_replay(req)) {
            return;
        }
        ucp_ep_flush_progress(req);
    } else {
        /* In case of lane failure the flush operation should be resubmitted
         * as well as any other outstanding requests on this EP since
         * the flush guarantees ordering. */
        if ((req->send.flush.sw_state == UCP_FLUSH_SW_STATE_STARTED) &&
            !req->send.flush.sw_done) {
            ucs_hlist_del(&ucp_ep_flush_state(req->send.ep)->reqs,
                          &req->send.list);
        }

        if (ucp_ep_err_mode_eq(req->send.ep, UCP_ERR_HANDLING_MODE_FAILOVER) &&
            !(req->send.flush.uct_flags_orig & UCT_FLUSH_FLAG_CANCEL) &&
            !(req->send.ep->flags & UCP_EP_FLAG_CLOSED) &&
            (ucp_ep_get_live_lanes(req->send.ep) != 0)) {
            ucp_trace_req(req,
                          "flush completion error: %s, scheduling failover "
                          "and restart", ucs_status_string(status));
            req->send.flush.sw_state = UCP_FLUSH_SW_STATE_RESTART_PENDING;
            ucs_callbackq_add_oneshot(&req->send.ep->worker->uct->progress_q,
                                      req->send.ep,
                                      ucp_ep_flush_failover_oneshot_cb, req);
            ucp_worker_signal_internal(req->send.ep->worker);
            return;
        }

        /* force flush completion in case of error */
        req->send.flush.sw_done        = 1;
        req->send.state.uct_comp.count = 0;
    }

    ucp_trace_req(req, "flush completion comp_count %d status %s",
                  req->send.state.uct_comp.count, ucs_status_string(status));
    ucp_flush_check_completion(req);
}

void ucp_ep_flush_request_ff(ucp_request_t *req, ucs_status_t status)
{
    ucp_ep_h ep = req->send.ep;
    ucp_lane_map_t ff_lanes;
    int num_comps;

    if (req->send.flush.sw_state == UCP_FLUSH_SW_STATE_RESTART_PENDING) {
        if (!(ep->flags & UCP_EP_FLAG_CLOSED) &&
            (ucp_ep_get_live_lanes(ep) != 0)) {
            ucp_trace_req(req, "skip stale fast-forward while restarting");
            return;
        }

        /* A terminal endpoint cannot use the queued restart. */
        ucs_callbackq_remove_oneshot(&ep->worker->uct->progress_q, ep,
                                     ucp_ep_flush_restart_remove_filter, req);
        req->send.flush.sw_state = UCP_FLUSH_SW_STATE_NOT_STARTED;
    }

    ff_lanes = req->send.flush.all_lanes &
               req->send.flush.lane_mask &
               ~req->send.flush.started_lanes;
    num_comps = ucs_popcount(ff_lanes);

    ucp_trace_req(
            req, "fast-forward flush, comp-=%d live_lanes=0x%" PRIx64
            " started_lanes=0x%" PRIx64, num_comps,
            ucp_ep_get_live_lanes(req->send.ep),
            req->send.flush.started_lanes);

    if (!(req->send.flush.uct_flags & UCT_FLUSH_FLAG_CANCEL)) {
        ucp_trace_req(req, "fast-forward flush, setting cancel flag");
        req->send.flush.uct_flags |= UCT_FLUSH_FLAG_CANCEL;
    }

    ucp_ep_flush_request_update_uct_comp(req, -num_comps, ff_lanes);
    uct_completion_update_status(&req->send.state.uct_comp, status);
    ucp_send_request_invoke_uct_completion(req);
}

static int ucp_ep_flush_queued_reqs_filter(const ucs_callbackq_elem_t *elem,
                                           void *arg)
{
    ucs_hlist_head_t *reqs = arg;
    ucp_request_t *req     = elem->arg;

    if (elem->cb == ucp_ep_flush_failover_oneshot_cb) {
        ucs_hlist_add_tail(reqs, &req->send.list);
        return 1;
    } else if (elem->cb != ucp_ep_flush_resume_slow_path_callback) {
        return 0;
    }

    req->send.flush.resume_queued = 0;

    /* In other cases the request is found by its restart callback, or it is on
     * an endpoint list which is purged by @ref ucp_ep_reqs_purge */
    if ((req->send.flush.sw_state == UCP_FLUSH_SW_STATE_NOT_STARTED) &&
        !(req->flags & UCP_REQUEST_FLAG_PENDING_RMA)) {
        ucs_hlist_add_tail(reqs, &req->send.list);
    }

    return 1;
}

void ucp_ep_flush_queued_reqs_purge(ucp_ep_h ep, ucs_status_t status)
{
    ucs_hlist_head_t reqs;
    ucp_request_t *req;

    ucs_hlist_head_init(&reqs);
    ucs_callbackq_remove_oneshot(&ep->worker->uct->progress_q, ep,
                                 ucp_ep_flush_queued_reqs_filter, &reqs);

    ucs_hlist_for_each_extract(req, &reqs, send.list) {
        ucp_trace_req(req, "flush ep %p purge from progress queue", ep);
        ucp_ep_flush_request_ff(req, status);
    }
}

void ucp_ep_flush_remote_completed(ucp_request_t *req)
{
    ucp_trace_req(req, "flush ep %p remote ops completed", req->send.ep);

    if (!req->send.flush.sw_done) {
        req->send.flush.sw_done = 1;
        ucp_flush_check_completion(req);
    }
}

#define UCP_EP_PENDING_RMA_FLAGS \
    (UCP_REQUEST_FLAG_PENDING_RMA | UCP_REQUEST_FLAG_BLOCK_FLUSH)

static int ucp_ep_pending_rma_reqs_is_flush(ucp_request_t *req)
{
    return req->send.uct.func == ucp_ep_flush_progress_pending;
}

void ucp_ep_pending_rma_reqs_add(ucp_request_t *req)
{
    ucs_assert(!(req->flags & UCP_REQUEST_FLAG_PENDING_RMA));

    ucp_trace_req(req, "ep %p add to pending RMA requests", req->send.ep);
    req->flags |= UCP_REQUEST_FLAG_PENDING_RMA;
    ucs_hlist_add_tail(&req->send.ep->ext->pending_rma_reqs,
                       &req->send.list);
}

/* A pending send or a lane failure makes UCT flush alone insufficient.
 * Mark the current prefix so flush needs only to check the head. New sends
 * stay unmarked, and each request is marked at most once while on the list. */
void ucp_ep_pending_rma_reqs_block_flush(ucp_ep_h ep, ucp_request_t *req)
{
    ucs_hlist_head_t *pending = &ep->ext->pending_rma_reqs;
    ucp_request_t *head;

    if (req == NULL) {
        /* Lane failure and graceful close cover the entire list. */
        if (ucs_hlist_is_empty(pending)) {
            return;
        }
        req = ucs_list_tail(&pending->ptr->list, ucp_request_t,
                            send.list.list);
    } else if (!(req->flags & UCP_REQUEST_FLAG_PENDING_RMA)) {
        ucp_ep_pending_rma_reqs_add(req);
    }

    head = ucs_hlist_head_elem(pending, ucp_request_t, send.list);
    while (!(req->flags & UCP_REQUEST_FLAG_BLOCK_FLUSH)) {
        req->flags |= UCP_REQUEST_FLAG_BLOCK_FLUSH;
        if (req == head) {
            break;
        }
        req = ucs_list_prev(&req->send.list.list, ucp_request_t,
                            send.list.list);
    }
}

void ucp_ep_pending_rma_reqs_remove(ucp_request_t *req)
{
    ucp_ep_h ep                    = req->send.ep;
    ucs_hlist_head_t *pending_reqs = &ep->ext->pending_rma_reqs;
    int is_head;

    ucs_assert(!ucp_ep_pending_rma_reqs_is_flush(req));

    ucp_trace_req(req, "ep %p remove from pending RMA requests", ep);
    is_head     = ucs_hlist_head_elem(pending_reqs, ucp_request_t,
                                      send.list) == req;
    req->flags &= ~UCP_EP_PENDING_RMA_FLAGS;
    ucs_hlist_del(pending_reqs, &req->send.list);

    /* Resume from the progress queue, since this request may complete while
     * a lane pending queue is dispatched or purged */
    if (is_head && !ucs_hlist_is_empty(pending_reqs) &&
        ucp_ep_pending_rma_reqs_is_flush(
                ucs_hlist_head_elem(pending_reqs, ucp_request_t, send.list))) {
        ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, ep,
                                  ucp_ep_pending_rma_reqs_resume, ep);
        ucp_worker_signal_internal(ep->worker);
    }
}

static unsigned ucp_ep_pending_rma_reqs_resume(void *arg)
{
    ucp_ep_h ep = arg;
    ucp_request_t *req;

    /* A completed flush may destroy the endpoint */
    ucp_ep_refcount_add(ep, flush);
    ucs_hlist_for_each_extract_if(req, &ep->ext->pending_rma_reqs, send.list,
                                  ucp_ep_pending_rma_reqs_is_flush(req)) {
        ucp_trace_req(req, "flush ep %p resume after RMA requests", ep);
        req->flags &= ~UCP_EP_PENDING_RMA_FLAGS;
        ucp_ep_flush_progress(req);
        ucp_flush_check_completion(req);
    }

    ucp_ep_refcount_remove(ep, flush);
    return 1;
}

int ucp_ep_pending_rma_reqs_resume_filter(const ucs_callbackq_elem_t *elem,
                                          void *arg)
{
    return (elem->cb == ucp_ep_pending_rma_reqs_resume) && (elem->arg == arg);
}

void ucp_ep_pending_rma_reqs_purge(ucp_ep_h ep, ucs_status_t status)
{
    ucp_request_t *req;

    ucs_hlist_for_each_extract_if(req, &ep->ext->pending_rma_reqs, send.list,
                                  ucp_ep_pending_rma_reqs_is_flush(req)) {
        ucp_trace_req(req, "flush ep %p purge after RMA requests", ep);
        req->flags &= ~UCP_EP_PENDING_RMA_FLAGS;
        ucp_ep_flush_request_ff(req, status);
    }
}

static ucp_request_t *
ucp_ep_flush_request_get(ucp_ep_h ep, unsigned req_flags,
                         const ucp_request_param_t *param,
                         ucp_request_t *worker_req,
                         ucp_request_callback_t flushed_cb,
                         const char *debug_name, unsigned uct_flags,
                         ucp_lane_map_t lane_mask)
{
    ucp_request_t *req;

    ucs_debug("%s ep %p", debug_name, ep);

    req = ucp_request_get_param(ep->worker, param, {return NULL;});

    /*
     * Flush operation can be queued on the pending queue of only one of the
     * lanes (indicated by req->send.lane) and scheduled for completion on any
     * number of lanes. req->send.uct_comp.count keeps track of how many lanes
     * are not flushed yet, and when it reaches zero, it means all lanes are
     * flushed. req->send.flush keeps track of which lanes we still have
     * to start flush on.
     */
    req->send.ep = ep;
    req->flags                        = req_flags;
    req->send.flushed_cb              = flushed_cb;
    req->send.flush.uct_flags         =
    req->send.flush.uct_flags_orig    = uct_flags;
    req->send.flush.lane_mask         = lane_mask;
    req->send.flush.wait_rma_reqs     = 0;
    req->send.flush.resume_queued     = 0;
    ucp_ep_flush_request_reset(req);

    req->send.uct.func                = ucp_ep_flush_progress_pending;
    req->send.state.uct_comp.func     = ucp_ep_flush_completion;

    ucp_request_set_super(req, worker_req);
    ucp_request_set_send_callback_param(param, req, send);
    return req;
}

static ucs_status_ptr_t
ucp_ep_flush_request_start(ucp_request_t *req, const ucp_request_param_t *param)
{
    ucs_status_t status;

    if (req->send.ep->flags & UCP_EP_FLAG_BLOCK_FLUSH) {
        ucp_ep_flush_request_resched(req->send.ep, req);
    } else {
        ucp_ep_flush_progress(req);
    }

    if (ucp_ep_flush_is_completed(req)) {
        status = ucp_ep_flush_mem_start(req);
        if (status == UCS_OK) {
            status = req->status;
            ucp_trace_req(req, "releasing flush ep %p, returning status %s",
                          req->send.ep, ucs_status_string(status));
            ucp_request_put_param(param, req);
            return UCS_STATUS_PTR(status);
        }
    }

    ucp_trace_req(req, "return inprogress flush ep %p request %p", req->send.ep,
                  req + 1);
    return req + 1;
}

ucs_status_ptr_t
ucp_ep_flush_lanes_internal(ucp_ep_h ep, unsigned req_flags,
                            const ucp_request_param_t *param,
                            ucp_request_t *worker_req,
                            ucp_request_callback_t flushed_cb,
                            const char *debug_name, unsigned uct_flags,
                            ucp_lane_map_t lane_mask)
{
    ucp_request_t *req;

    req = ucp_ep_flush_request_get(ep, req_flags, param, worker_req, flushed_cb,
                                   debug_name, uct_flags, lane_mask);
    if (req == NULL) {
        return UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
    }

    return ucp_ep_flush_request_start(req, param);
}

ucs_status_ptr_t ucp_ep_flush_internal(ucp_ep_h ep, unsigned req_flags,
                                       const ucp_request_param_t *param,
                                       ucp_request_t *worker_req,
                                       ucp_request_callback_t flushed_cb,
                                       const char *debug_name,
                                       unsigned uct_flags)
{
    ucp_request_t *req;

    req = ucp_ep_flush_request_get(ep, req_flags, param, worker_req, flushed_cb,
                                   debug_name, uct_flags, (ucp_lane_map_t)-1);
    if (req == NULL) {
        return UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
    }

    req->send.flush.wait_rma_reqs = 1;
    if (ucp_ep_flush_wait_for_rma(req)) {
        return req + 1;
    }

    return ucp_ep_flush_request_start(req, param);
}

static void ucp_ep_flushed_callback(ucp_request_t *req)
{
    ucp_request_complete_send(req, req->status);
}

UCS_PROFILE_FUNC(ucs_status_ptr_t, ucp_ep_flush_nb, (ep, flags, cb),
                 ucp_ep_h ep, unsigned flags, ucp_send_callback_t cb)
{
    ucp_request_param_t param = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK,
        .cb.send      = (ucp_send_nbx_callback_t)cb
    };

    return ucp_ep_flush_nbx(ep, &param);
}

UCS_PROFILE_FUNC(ucs_status_ptr_t, ucp_ep_flush_nbx, (ep, param),
                 ucp_ep_h ep, const ucp_request_param_t *param)
{
    void *request;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);

    request = ucp_ep_flush_internal(ep, 0, param, NULL, ucp_ep_flushed_callback,
                                    "flush_nbx", UCT_FLUSH_FLAG_LOCAL);

    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);

    return request;
}

static ucs_status_t ucp_worker_flush_check(ucp_worker_h worker)
{
    ucp_rsc_index_t iface_id;
    ucp_worker_iface_t *wiface;
    ucs_status_t status;

    for (iface_id = 0; iface_id < worker->num_ifaces; ++iface_id) {
        wiface = worker->ifaces[iface_id];
        if (wiface->iface == NULL) {
            continue;
        }

        status = uct_iface_flush(wiface->iface, 0, NULL);
        if (status != UCS_OK) {
            if (UCS_STATUS_IS_ERR(status)) {
                ucs_error("iface[%d] "UCT_TL_RESOURCE_DESC_FMT" flush failed: %s",
                          iface_id,
                          UCT_TL_RESOURCE_DESC_ARG(&worker->context->tl_rscs[wiface->rsc_index].tl_rsc),
                          ucs_status_string(status));
            }
            return status;
        }
    }

    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE ucp_ep_h
ucp_worker_flush_req_set_next_ep(ucp_request_t *req, int is_current_ep_valid,
                                 ucs_list_link_t *next_ep_iter)
{
    ucp_worker_h worker          = req->flush_worker.worker;
    ucp_ep_ext_t *next_ep_ext    = ucs_container_of(next_ep_iter, ucp_ep_ext_t,
                                                    ep_list);
    ucp_ep_ext_t *current_ep_ext = req->flush_worker.next_ep_ext;
    ucp_ep_h current_ep;

    req->flush_worker.next_ep_ext = next_ep_ext;

    if (next_ep_iter != &worker->all_eps) {
        /* Increment UCP EP reference counter to avoid destroying UCP EP while
         * it is being scheduled to be flushed */
        ucp_ep_refcount_add(next_ep_ext->ep, flush);
    }

    if (!is_current_ep_valid) {
        return NULL;
    }

    ucs_assert(&current_ep_ext->ep_list != &worker->all_eps);

    current_ep = current_ep_ext->ep;
    return ucp_ep_refcount_remove(current_ep, flush) ? NULL : current_ep;
}

static void ucp_worker_flush_complete_one(ucp_request_t *req, ucs_status_t status,
                                          int force_progress_unreg)
{
    ucp_worker_h worker = req->flush_worker.worker;
    int complete;

    --req->flush_worker.comp_count;
    complete = (req->flush_worker.comp_count == 0) || (status != UCS_OK);

    if (complete || force_progress_unreg) {
        uct_worker_progress_unregister_safe(worker->uct,
                                            &req->flush_worker.prog_id);
    }

    if (complete) {
        ucs_assert(status != UCS_INPROGRESS);

        if (&req->flush_worker.next_ep_ext->ep_list != &worker->all_eps) {
            /* Cleanup EP iterator */
            ucp_worker_flush_req_set_next_ep(req, 1, &worker->all_eps);
        }

        /* Coverity wrongly resolves completion callback function to
         * 'ucp_cm_server_conn_request_progress' */
        /* coverity[offset_free] */
        ucp_request_complete(req, flush_worker.cb, status, req->user_data);
    }
}

static void ucp_worker_flush_ep_flushed_cb(ucp_request_t *req)
{
    ucp_worker_flush_complete_one(ucp_request_get_super(req), UCS_OK, 0);
    ucp_request_put(req);
}

/* Drive the worker flush state machine one step. Returns the number of
 * completed operations in this invocation (0 means no work was done;
 * non-zero advertises progress to the UCT worker progress engine). */
static unsigned ucp_worker_flush_progress(void *arg)
{
    ucp_request_t *req        = arg;
    ucp_worker_h worker       = req->flush_worker.worker;
    ucp_ep_ext_t *next_ep_ext = req->flush_worker.next_ep_ext;
    void *ep_flush_request;
    ucs_status_t status;
    ucp_ep_h ep;

    if (worker->flush_ops_count == 0) {
        /* all scheduled progress operations on worker were completed */
        status = ucp_worker_flush_check(worker);
        if ((status == UCS_OK) || (&next_ep_ext->ep_list == &worker->all_eps)) {
            /* If all ifaces are flushed, or we finished going over all
             * endpoints, no need to progress this request actively anymore
             * and we complete the flush operation with UCS_OK status. */
            ucp_worker_flush_complete_one(req, UCS_OK, 1);
            return 1;
        } else if (status != UCS_INPROGRESS) {
            /* Error returned from uct iface flush, no need to progress
             * this request actively anymore and we complete the flush
             * operation with an error status. */
            ucp_worker_flush_complete_one(req, status, 1);
            return 1;
        }
    }

    if ((worker->context->config.ext.flush_worker_eps ||
         (req->flush_worker.uct_flags & UCT_FLUSH_FLAG_REMOTE)) &&
        (&next_ep_ext->ep_list != &worker->all_eps)) {
        /* Some endpoints are not flushed yet. Take the endpoint from the list
         * and start flush operation on it. */
        ep = ucp_worker_flush_req_set_next_ep(req, 1, next_ep_ext->ep_list.next);
        if (ep == NULL) {
            return 1;
        }

        ep_flush_request = ucp_ep_flush_internal(ep, UCP_REQUEST_FLAG_RELEASED,
                                                 &ucp_request_null_param, req,
                                                 ucp_worker_flush_ep_flushed_cb,
                                                 "flush_worker",
                                                 req->flush_worker.uct_flags);
        if (UCS_PTR_IS_ERR(ep_flush_request)) {
            /* Endpoint flush resulted in an error which will be reported by
             * the EP error callback accordingly to the error handling mode of
             * the EP but doesn't affect the worker flush. */
            status = UCS_PTR_STATUS(ep_flush_request);
            ucs_diag("ucp_ep_flush_internal() failed: %s",
                     ucs_status_string(status));
        } else if (UCS_PTR_IS_PTR(ep_flush_request)) {
            /* endpoint flush started, increment refcount */
            ++req->flush_worker.comp_count;
        }

        return 1;
    }

    /* no work was done */
    return 0;
}

static ucs_status_ptr_t
ucp_worker_flush_nbx_internal(ucp_worker_h worker,
                              const ucp_request_param_t *param,
                              unsigned uct_flags)
{
    ucs_status_t status;
    ucp_request_t *req;

    if (!worker->flush_ops_count) {
        status = ucp_worker_flush_check(worker);
        if ((status != UCS_INPROGRESS) && (status != UCS_ERR_NO_RESOURCE)) {
            /* UCS_OK is returned here as well */
            return UCS_STATUS_PTR(status);
        }
    }

    req = ucp_request_get_param(worker, param,
                                {return UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);});

    req->flags                   = 0;
    req->status                  = UCS_OK;
    req->flush_worker.worker     = worker;
    req->flush_worker.comp_count = 1; /* counting starts from 1, and decremented
                                         when finished going over all endpoints */
    req->flush_worker.uct_flags  = uct_flags;
    req->flush_worker.prog_id    = UCS_CALLBACKQ_ID_NULL;

    ucp_worker_flush_req_set_next_ep(req, 0, worker->all_eps.next);
    ucp_request_set_send_callback_param(param, req, flush_worker);
    uct_worker_progress_register_safe(worker->uct, ucp_worker_flush_progress,
                                      req, 0, &req->flush_worker.prog_id);
    return req + 1;
}

UCS_PROFILE_FUNC(ucs_status_ptr_t, ucp_worker_flush_nb, (worker, flags, cb),
                 ucp_worker_h worker, unsigned flags, ucp_send_callback_t cb)
{
    ucp_request_param_t param = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK,
        .cb.send      = (ucp_send_nbx_callback_t)cb
    };

    return ucp_worker_flush_nbx(worker, &param);
}

UCS_PROFILE_FUNC(ucs_status_ptr_t, ucp_worker_flush_nbx, (worker, param),
                 ucp_worker_h worker, const ucp_request_param_t *param)
{
    void *request;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);

    request = ucp_worker_flush_nbx_internal(worker, param,
                                            UCT_FLUSH_FLAG_LOCAL);

    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);

    return request;
}

static ucs_status_t ucp_flush_wait(ucp_worker_h worker, void *request)
{
    return ucp_rma_wait(worker, request, "flush");
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_worker_flush, (worker), ucp_worker_h worker)
{
    ucs_status_t status;
    void *request;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);

    request = ucp_worker_flush_nbx_internal(worker, &ucp_request_null_param,
                                            UCT_FLUSH_FLAG_LOCAL);
    status  = ucp_flush_wait(worker, request);

    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);

    return status;
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_ep_flush, (ep), ucp_ep_h ep)
{
    ucs_status_t status;
    void *request;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);

    request = ucp_ep_flush_internal(ep, 0, &ucp_request_null_param, NULL,
                                    ucp_ep_flushed_callback, "flush",
                                    UCT_FLUSH_FLAG_LOCAL);
    status = ucp_flush_wait(ep->worker, request);

    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
    return status;
}

static ucs_status_t ucp_worker_fence_weak(ucp_worker_h worker)
{
    ucp_worker_iface_t *wiface;
    ucp_rsc_index_t rsc_index;
    ucs_status_t status;

    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &worker->context->tl_bitmap) {
        wiface = ucp_worker_iface(worker, rsc_index);
        if (wiface->iface == NULL) {
            continue;
        }

        status = uct_iface_fence(wiface->iface, 0);
        if (status != UCS_OK) {
            return status;
        }
    }

    return UCS_OK;
}

static ucs_status_t ucp_worker_fence_strong(ucp_worker_h worker)
{
    void *request = ucp_worker_flush_nbx_internal(worker,
                                                  &ucp_request_null_param,
                                                  UCT_FLUSH_FLAG_REMOTE);
    return ucp_rma_wait(worker, request, "strong_fence");
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_worker_fence, (worker), ucp_worker_h worker)
{
    ucs_status_t status = UCS_OK;

    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);

    switch (worker->context->config.worker_fence_mode) {
    case UCP_FENCE_MODE_EP_BASED:
        worker->fence_seq++;
        break;
    case UCP_FENCE_MODE_STRONG:
        status = ucp_worker_fence_strong(worker);
        break;
    case UCP_FENCE_MODE_WEAK:
        status = ucp_worker_fence_weak(worker);
        break;
    default:
        ucs_error("invalid fence mode %d",
                  worker->context->config.worker_fence_mode);
        status = UCS_ERR_INVALID_PARAM;
    }

    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);
    return status;
}

ucs_status_t ucp_ep_fence_weak(ucp_ep_h ep)
{
    ucp_lane_index_t lane;

    ucs_assertv(ucs_is_pow2(ep->ext->unflushed_lanes),
                "ep=%p unflushed_lanes=0x%" PRIx64, ep,
                ep->ext->unflushed_lanes);

    lane = ucs_ffs64_safe(ep->ext->unflushed_lanes);
    return uct_ep_fence(ucp_ep_get_lane(ep, lane), 0);
}

ucs_status_t ucp_ep_fence_strong(ucp_ep_h ep)
{
    ucs_status_t status;
    void *request;

    ucs_assertv(ep->ext->unflushed_lanes != 0,
                "ep=%p unflushed_lanes=0x%" PRIx64, ep,
                ep->ext->unflushed_lanes);

    /* Do not wait for the pending RMA requests, the fence may be applied by
     * one of them while a lane pending queue is dispatched */
    request = ucp_ep_flush_lanes_internal(ep, 0, &ucp_request_null_param, NULL,
                                          ucp_ep_flushed_callback,
                                          "ep_fence_strong",
                                          UCT_FLUSH_FLAG_REMOTE,
                                          (ucp_lane_map_t)-1);
    status  = ucp_flush_wait(ep->worker, request);
    if (status != UCS_OK) {
        return status;
    }

    ep->ext->unflushed_lanes = 0;
    ep->ext->fence_seq       = ep->worker->fence_seq;
    return UCS_OK;
}

static unsigned ucp_ep_flush_mem_resume_callback(void *arg)
{
    ucp_request_t *req = arg;
    ucp_trace_req(req, "flush mem resume slow path callback");

    ucp_ep_flush_mem_progress(&req->send.uct);
    return 0;
}

ucs_status_t ucp_ep_flush_mem_progress(uct_pending_req_t *self)
{
    ucp_request_t *req   = ucs_container_of(self, ucp_request_t, send.uct);
    ucp_mem_flush_t *mem = &req->send.flush.mem;
    ucp_ep_h ep          = req->send.ep;
    ucs_status_t status;
    int i;
    ucp_mem_area_t *entry;

    ucs_assert(mem->uct_comp.func == ucp_ep_flush_mem_completion);

    /* Start any remaining operation */
    for (i = 0; (i < mem->count) && (mem->started < mem->count); i++) {
        entry = &mem->entries[i];
        if (entry->uct_ep == NULL) {
            continue;
        }

        status = uct_ep_get_bcopy(entry->uct_ep,
                                  (uct_unpack_callback_t)ucs_empty_function,
                                  NULL, 0, entry->address, entry->uct_rkey,
                                  &mem->uct_comp);

        /* Consume entry only when successfully submitted */
        if (status == UCS_OK) {
            mem->uct_comp.count--;
        } else if (status != UCS_INPROGRESS) {
            ucs_assertv(status == UCS_ERR_NO_RESOURCE, "status=%s",
                        ucs_status_string(status));
            continue;
        }

        entry->uct_ep = NULL;
        mem->started++;
    }

    if ((mem->entries != NULL) && (mem->uct_comp.count == 0)) {
        ucs_free(mem->entries);
        mem->entries = NULL;
        ep->ext->flush_state.mem_in_progress--;
    }

    ucp_trace_req(req,
                  "flush mem %s completed status=%s started=%d/%d "
                  "to_completed=%d ep_flush_in_progress=%d",
                  (ep->ext->flush_state.mem_in_progress > 0) ? "read" : "req",
                  ucs_status_string(req->status), mem->started, mem->count,
                  mem->uct_comp.count, ep->ext->flush_state.mem_in_progress);

    if (ep->ext->flush_state.mem_in_progress > 0) {
        /* An unrelated flush might still be executing our 0-read flush */
        ucs_callbackq_add_oneshot(&ep->worker->uct->progress_q, req,
                                  ucp_ep_flush_mem_resume_callback, req);
        return UCS_OK;
    }

    req->send.flushed_cb(req);
    return UCS_OK;
}
