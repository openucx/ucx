/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include "ucp_test.h"
#include <common/test_helpers.h>

extern "C" {
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_request.inl>
#include <uct/base/uct_iface.h>
}

static unsigned test_flush_call_count;

static ucs_status_t
test_flush_count_calls(uct_ep_h, unsigned, uct_completion_t *)
{
    ++test_flush_call_count;
    return UCS_ERR_IO_ERROR;
}

static uct_completion_t *test_flush_comp;
static uct_ep_h test_flush_eps[4];
static uct_ep_h test_flush_no_resource_ep;

static ucs_status_t
test_flush_inprogress(uct_ep_h ep, unsigned, uct_completion_t *comp)
{
    if (test_flush_call_count < ucs_static_array_size(test_flush_eps)) {
        test_flush_eps[test_flush_call_count] = ep;
    }

    ++test_flush_call_count;
    test_flush_comp = comp;
    return UCS_INPROGRESS;
}

static ucs_status_t
test_flush_inprogress_except_ep(uct_ep_h ep, unsigned flags,
                                uct_completion_t *comp)
{
    if (ep == test_flush_no_resource_ep) {
        ++test_flush_call_count;
        return UCS_ERR_NO_RESOURCE;
    }

    return test_flush_inprogress(ep, flags, comp);
}

static ucs_status_t
test_flush_no_resource(uct_ep_h, unsigned, uct_completion_t *)
{
    return UCS_ERR_NO_RESOURCE;
}

static ucs_status_t
test_flush_no_resource_once(uct_ep_h, unsigned, uct_completion_t *)
{
    return (test_flush_call_count++ == 0) ? UCS_ERR_NO_RESOURCE : UCS_OK;
}

static ucs_status_t
test_flush_pending_add_busy(uct_ep_h, uct_pending_req_t *, unsigned)
{
    return UCS_ERR_BUSY;
}

static ucp_request_t *test_flush_lane_generation_req;
static unsigned test_flush_lane_generation_count;
static bool test_flush_pending_lane_started_twice;
static uct_ep_h test_flush_lane_generation_ep;

static ucs_status_t
test_flush_inprogress_change_lane_generation(uct_ep_h ep, unsigned,
                                             uct_completion_t *comp)
{
    if (ep != test_flush_lane_generation_ep) {
        return UCS_OK;
    }

    ++test_flush_lane_generation_count;
    test_flush_comp = comp;
    if (test_flush_lane_generation_count == 1) {
        ++test_flush_lane_generation_req->send.ep->ext->lane_generation;
    } else if (test_flush_lane_generation_req->send.lane != UCP_NULL_LANE) {
        test_flush_pending_lane_started_twice = true;
    }

    return UCS_INPROGRESS;
}

static uct_ep_h test_flush_pending_error_ep;
static unsigned test_flush_pending_error_inprogress_count;
static bool test_flush_pending_error_seen;

static ucs_status_t
test_flush_pending_error(uct_ep_h ep, unsigned, uct_completion_t *comp)
{
    if ((ep == test_flush_pending_error_ep) &&
        !test_flush_pending_error_seen) {
        test_flush_pending_error_seen = true;
        return UCS_ERR_IO_ERROR;
    }

    ++test_flush_pending_error_inprogress_count;
    test_flush_comp = comp;
    return UCS_INPROGRESS;
}

static ucs_status_t
test_flush_pending_add(uct_ep_h, uct_pending_req_t *, unsigned)
{
    return UCS_OK;
}

static void test_flush_completion(ucp_request_t *req)
{
    ucp_request_complete_send(req, req->status);
}

static unsigned test_flush_completion_count;

static void test_flush_count_completion(ucp_request_t *req)
{
    ++test_flush_completion_count;
    ucp_request_complete_send(req, req->status);
}

static uct_pending_req_t *test_flush_pending_req;

static ucs_status_t
test_flush_pending_add_store(uct_ep_h, uct_pending_req_t *req, unsigned)
{
    test_flush_pending_req = req;
    return UCS_OK;
}

static void test_flush_pending_purge_stored(uct_ep_h,
                                            uct_pending_purge_callback_t cb,
                                            void *arg)
{
    uct_pending_req_t *req = test_flush_pending_req;

    test_flush_pending_req = NULL;
    if (req != NULL) {
        cb(req, arg);
    }
}

static ucs_status_t test_flush_get_bcopy(uct_ep_h, uct_unpack_callback_t, void*,
                                         size_t, uint64_t, uct_rkey_t,
                                         uct_completion_t*)
{
    ++test_flush_call_count;
    return UCS_ERR_NO_RESOURCE;
}

class test_flush_worker_cs_guard {
public:
    explicit test_flush_worker_cs_guard(ucp_worker_h worker) : m_worker(worker)
    {
        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(m_worker);
    }

    ~test_flush_worker_cs_guard()
    {
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(m_worker);
    }

private:
    ucp_worker_h m_worker;
};

class test_flush_send_sn_guard {
public:
    test_flush_send_sn_guard(ucp_ep_flush_state_t *flush_state,
                             uint32_t send_sn) :
            m_flush_state(flush_state), m_send_sn(send_sn)
    {
    }

    ~test_flush_send_sn_guard()
    {
        m_flush_state->send_sn = m_send_sn;
    }

private:
    ucp_ep_flush_state_t *m_flush_state;
    uint32_t             m_send_sn;
};

class test_ucp_flush : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_TAG);
    }

    /// @override
    virtual void init()
    {
        ucp_test::init();
        sender().connect(&receiver(), get_ep_params());
    }
};

static void test_flush_err_handler(void*, ucp_ep_h, ucs_status_t)
{
}

class test_ucp_flush_failover : public test_ucp_flush {
public:
    ucp_ep_params_t get_ep_params() override
    {
        ucp_ep_params_t params = test_ucp_flush::get_ep_params();

        params.field_mask    |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_FAILOVER;
        params.err_handler.cb  = test_flush_err_handler;
        params.err_handler.arg = NULL;
        return params;
    }

protected:
    /* Restart a flush after a lane error, while a request which the lane
     * failure restarted is queued again */
    void test_restart_with_pending_rma_req(bool wait_rma_reqs)
    {
        ucp_request_param_t param = {};
        ucp_request_t pending_req = {};
        unsigned num_flushes;
        ucp_request_t *req;
        ucp_ep_h ep;
        ucs_status_ptr_t request;
        unsigned i;

        flush_ep(sender());
        ep                    = sender().ep();
        test_flush_call_count = 0;
        test_flush_comp       = NULL;
        pending_req.send.ep   = ep;

        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);
            if (wait_rma_reqs) {
                request = ucp_ep_flush_internal(ep, 0, &param, NULL,
                                                test_flush_completion,
                                                "restart_with_pending_rma_req",
                                                UCT_FLUSH_FLAG_LOCAL);
            } else {
                request = ucp_ep_flush_lanes_internal(
                        ep, 0, &param, NULL, test_flush_completion,
                        "restart_with_pending_rma_req", UCT_FLUSH_FLAG_LOCAL,
                        UCS_BIT(0));
            }
        }
        ASSERT_TRUE(UCS_PTR_IS_PTR(request));
        ASSERT_TRUE(test_flush_comp != NULL);
        req         = static_cast<ucp_request_t*>(request) - 1;
        num_flushes = test_flush_call_count;

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);
            ucp_ep_pending_rma_reqs_add(&pending_req);
            while (req->send.state.uct_comp.count > 0) {
                uct_invoke_completion(test_flush_comp,
                                      UCS_ERR_ENDPOINT_TIMEOUT);
            }
        }
        EXPECT_EQ(UCP_FLUSH_SW_STATE_RESTART_PENDING, req->send.flush.sw_state);

        for (i = 0; i < 100; ++i) {
            sender().progress();
        }

        if (wait_rma_reqs) {
            EXPECT_EQ(num_flushes, test_flush_call_count);
            EXPECT_TRUE(req->flags & UCP_REQUEST_FLAG_PENDING_RMA);
        } else {
            EXPECT_GT(test_flush_call_count, num_flushes);
            EXPECT_FALSE(req->flags & UCP_REQUEST_FLAG_PENDING_RMA);
        }

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);
            ucp_ep_pending_rma_reqs_remove(&pending_req);
        }

        for (i = 0; (i < 100) && (test_flush_call_count == num_flushes); ++i) {
            sender().progress();
        }

        EXPECT_GT(test_flush_call_count, num_flushes);
        {
            test_flush_worker_cs_guard cs_guard(ep->worker);
            for (i = 0; (i < 100) && (req->send.state.uct_comp.count > 0);
                 ++i) {
                uct_invoke_completion(test_flush_comp, UCS_OK);
            }
            EXPECT_EQ(0, req->send.state.uct_comp.count);
            ucp_ep_flush_remote_completed(req);
        }

        EXPECT_UCS_OK(ucp_request_check_status(request));
        ucp_request_release(request);
    }

    ucs_status_ptr_t start_flush(const char *name, unsigned uct_flags)
    {
        ucp_request_param_t param = {};
        ucp_ep_h ep               = sender().ep();

        test_flush_completion_count = 0;
        test_flush_call_count       = 0;
        test_flush_comp             = NULL;
        test_flush_pending_req      = NULL;
        return ucp_ep_flush_lanes_internal(ep, 0, &param, NULL,
                                           test_flush_count_completion, name,
                                           uct_flags, UCS_BIT(0));
    }

    /* Start a flush which has no resources and is added to the pending queue
     * of the lane. When it is dispatched and still has no resources, it stays
     * there and is added to the progress queue as well. */
    ucs_status_ptr_t start_pending_flush(ucs::mock &mock, const char *name,
                                         unsigned uct_flags)
    {
        ucp_ep_h ep = sender().ep();
        ucs_status_ptr_t request;

        mock_ep_flush(ep, mock, test_flush_no_resource);
        mock.setup(&ucp_ep_get_lane(ep, 0)->iface->ops.ep_pending_add,
                   test_flush_pending_add_store);

        request = start_flush(name, uct_flags);
        EXPECT_TRUE(UCS_PTR_IS_PTR(request));
        EXPECT_TRUE(test_flush_pending_req != NULL);
        if (test_flush_pending_req != NULL) {
            EXPECT_EQ(UCS_ERR_NO_RESOURCE,
                      ucp_ep_flush_progress_pending(test_flush_pending_req));
        }

        return request;
    }

    /* As @ref start_pending_flush, but when the flush is dispatched again it
     * starts, and completes on the lane with the given status. The callback to
     * resume it is still on the progress queue. */
    ucs_status_ptr_t start_flush_with_stale_resume(const char *name,
                                                   unsigned uct_flags,
                                                   ucs_status_t status)
    {
        test_flush_worker_cs_guard cs_guard(sender().worker());
        ucs_status_ptr_t request;

        {
            ucs::mock mock;
            request = start_pending_flush(mock, name, uct_flags);
        }

        if (test_flush_pending_req != NULL) {
            ucs::mock mock;
            mock_ep_flush(sender().ep(), mock, test_flush_inprogress);
            EXPECT_UCS_OK(
                    ucp_ep_flush_progress_pending(test_flush_pending_req));
            EXPECT_TRUE(test_flush_comp != NULL);
            if (test_flush_comp != NULL) {
                uct_invoke_completion(test_flush_comp, status);
            }
        }

        return request;
    }

    static ucp_request_t *get_request(ucs_status_ptr_t request)
    {
        return static_cast<ucp_request_t*>(request) - 1;
    }

    /* The endpoint is destroyed, and the flush completes exactly once */
    void force_close_and_check(ucs_status_ptr_t request)
    {
        void *close_req = sender().disconnect_nb(0, 0, UCP_EP_CLOSE_FLAG_FORCE);

        request_wait(close_req);
        for (unsigned i = 0; i < 100; ++i) {
            progress();
        }

        EXPECT_EQ(1u, test_flush_completion_count);
        EXPECT_NE(UCS_INPROGRESS, ucp_request_check_status(request));
    }
};

UCS_TEST_P(test_ucp_flush, empty_lane_mask_skips_transport_flush)
{
    ucp_request_param_t param = {};
    ucp_ep_h ep;
    uct_iface_h iface;
    ucs_status_ptr_t request;

    ep    = sender().ep();
    iface = ucp_ep_get_lane(ep, 0)->iface;

    test_flush_call_count = 0;
    {
        ucs::mock mock;
        mock.setup(&iface->ops.ep_flush, test_flush_count_calls);

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        request = ucp_ep_flush_lanes_internal(
                ep, 0, &param, NULL, test_flush_completion,
                "flush_lane_mask_test", UCT_FLUSH_FLAG_LOCAL, 0);
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
    }

    EXPECT_EQ(0, test_flush_call_count);
    EXPECT_EQ(NULL, request);
}

UCS_TEST_P(test_ucp_flush, replace_lane_during_selective_flush)
{
    ucp_request_param_t param = {};
    uct_ep_t replacement_lane = {};
    ucp_ep_h ep;
    uct_ep_h original_lane;
    ucs_status_ptr_t request;
    unsigned i;
    unsigned num_lanes;

    ep                       = sender().ep();
    num_lanes                = ucp_ep_num_lanes(ep);
    original_lane            = ucp_ep_get_lane(ep, 0);
    replacement_lane.iface   = original_lane->iface;
    test_flush_call_count    = 0;
    test_flush_comp          = NULL;
    test_flush_eps[0]        = NULL;
    test_flush_eps[1]        = NULL;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        request = ucp_ep_flush_lanes_internal(
                ep, 0, &param, NULL, test_flush_completion,
                "replace_lane_during_flush", UCT_FLUSH_FLAG_LOCAL, UCS_BIT(0));
        EXPECT_TRUE(UCS_PTR_IS_PTR(request));
        EXPECT_EQ(1u, test_flush_call_count);
        EXPECT_EQ(original_lane, test_flush_eps[0]);

        ucp_ep_set_lane(ep, 0, &replacement_lane);
        EXPECT_TRUE(test_flush_comp != NULL);
        if (test_flush_comp != NULL) {
            uct_invoke_completion(test_flush_comp, UCS_OK);
        }

        EXPECT_EQ(num_lanes + 1, test_flush_call_count);
        EXPECT_EQ(&replacement_lane, test_flush_eps[1]);

        EXPECT_TRUE(test_flush_comp != NULL);
        if (test_flush_comp != NULL) {
            for (i = 0; i < num_lanes; ++i) {
                uct_invoke_completion(test_flush_comp, UCS_OK);
            }
        }
        ucp_ep_set_lane(ep, 0, original_lane);
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
    }

    EXPECT_UCS_OK(ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush, replace_other_lane_during_inprogress_flush)
{
    ucp_ep_h ep;
    uct_ep_h original_lane;
    uct_ep_h original_second_lane;
    ucs_status_ptr_t request;
    unsigned i;
    unsigned num_lanes;

    ucp_request_param_t param = {};
    uct_ep_t replacement_second_lane = {};

    ep = sender().ep();
    if (ucp_ep_num_lanes(ep) < 2) {
        UCS_TEST_SKIP_R("requires two endpoint lanes");
    }

    original_lane                 = ucp_ep_get_lane(ep, 0);
    num_lanes                     = ucp_ep_num_lanes(ep);
    original_second_lane          = ucp_ep_get_lane(ep, 1);
    replacement_second_lane.iface = original_second_lane->iface;
    test_flush_call_count         = 0;
    test_flush_comp               = NULL;
    test_flush_eps[0]             = NULL;
    test_flush_eps[1]             = NULL;
    test_flush_eps[2]             = NULL;
    test_flush_eps[3]             = NULL;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        request = ucp_ep_flush_lanes_internal(
                ep, 0, &param, NULL, test_flush_completion,
                "replace_other_lane_during_flush", UCT_FLUSH_FLAG_LOCAL,
                UCS_BIT(0) | UCS_BIT(1));
        EXPECT_TRUE(UCS_PTR_IS_PTR(request));
        EXPECT_EQ(2u, test_flush_call_count);
        EXPECT_EQ(original_lane, test_flush_eps[0]);
        EXPECT_EQ(original_second_lane, test_flush_eps[1]);

        ucp_ep_set_lane(ep, 1, &replacement_second_lane);
        EXPECT_TRUE(test_flush_comp != NULL);
        if (test_flush_comp != NULL) {
            uct_invoke_completion(test_flush_comp, UCS_OK);
            uct_invoke_completion(test_flush_comp, UCS_OK);
        }

        EXPECT_EQ(num_lanes + 2, test_flush_call_count);
        EXPECT_EQ(original_lane, test_flush_eps[2]);
        EXPECT_EQ(&replacement_second_lane, test_flush_eps[3]);

        EXPECT_TRUE(test_flush_comp != NULL);
        if (test_flush_comp != NULL) {
            for (i = 0; i < num_lanes; ++i) {
                uct_invoke_completion(test_flush_comp, UCS_OK);
            }
        }
        ucp_ep_set_lane(ep, 1, original_second_lane);
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
    }

    EXPECT_UCS_OK(ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush, lane_replacement_skips_pending_lane)
{
    ucp_request_param_t param = {};
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    uct_ep_h lane_ep;
    ucs_status_ptr_t request  = NULL;
    ucp_lane_map_t live_lanes;
    ucp_lane_index_t lane;
    uint32_t lane_generation;
    unsigned i;

    ep         = sender().ep();
    live_lanes = ucp_ep_get_live_lanes(ep);
    if (live_lanes == 0) {
        UCS_TEST_SKIP_R("requires a live transport lane");
    }

    lane                                  = ucs_ffs64(live_lanes);
    lane_ep                               = ucp_ep_get_lane(ep, lane);
    test_flush_call_count                 = 0;
    test_flush_comp                       = NULL;
    test_flush_lane_generation_req        = NULL;
    test_flush_lane_generation_count      = 0;
    test_flush_pending_lane_started_twice = false;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_no_resource);
        mock.setup(&lane_ep->iface->ops.ep_pending_add, test_flush_pending_add);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "lane_replacement_skips_pending_lane", UCT_FLUSH_FLAG_LOCAL,
                    UCS_BIT(lane));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            EXPECT_EQ(lane, req->send.lane);
            lane_generation                = ep->ext->lane_generation;
            test_flush_lane_generation_req = req;
            test_flush_lane_generation_ep  = lane_ep;
            mock_ep_flush(ep, mock, test_flush_inprogress_change_lane_generation);
            ASSERT_UCS_OK(ucp_ep_flush_progress_pending(&req->send.uct));
            EXPECT_EQ(1u, test_flush_lane_generation_count);
            EXPECT_FALSE(test_flush_pending_lane_started_twice);
        }

        sender().progress();

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            EXPECT_EQ(2u, test_flush_lane_generation_count);
            EXPECT_FALSE(test_flush_pending_lane_started_twice);
            ASSERT_TRUE(test_flush_comp != NULL);
            for (i = 0; (i < 2) &&
                        (req->send.state.uct_comp.count > 0); ++i) {
                uct_invoke_completion(test_flush_comp, UCS_OK);
            }
            ucp_ep_flush_remote_completed(req);
            EXPECT_EQ(0, req->send.state.uct_comp.count);
            ep->ext->lane_generation = lane_generation;
            EXPECT_TRUE(req->send.flush.sw_done);
        }
    }

    test_flush_lane_generation_req = NULL;
    test_flush_lane_generation_ep  = NULL;
    EXPECT_UCS_OK(ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush, pending_error_lane_replacement,
           "MAX_EAGER_LANES=2")
{
    ucp_request_param_t param = {};
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    uct_ep_h lane0_ep;
    ucs_status_ptr_t request  = NULL;
    uct_ep_t replacement_lane = {};
    ucs_status_t status;
    unsigned i;

    ep = sender().ep();
    if (ucp_ep_num_lanes(ep) < 2) {
        UCS_TEST_SKIP_R("requires two endpoint lanes");
    }

    lane0_ep                                  = ucp_ep_get_lane(ep, 0);
    replacement_lane.iface                    = lane0_ep->iface;
    test_flush_call_count                     = 0;
    test_flush_comp                           = NULL;
    test_flush_no_resource_ep                 = lane0_ep;
    test_flush_pending_error_ep               = NULL;
    test_flush_pending_error_inprogress_count = 0;
    test_flush_pending_error_seen             = false;
    {
        ucs::mock mock;
        scoped_log_handler slh(hide_errors_logger);
        mock_ep_flush(ep, mock, test_flush_inprogress_except_ep);
        mock.setup(&lane0_ep->iface->ops.ep_pending_add,
                   test_flush_pending_add);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "pending_error_lane_replacement", UCT_FLUSH_FLAG_LOCAL,
                    UCS_BIT(0) | UCS_BIT(1));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            ASSERT_EQ(0, req->send.lane);
            ASSERT_TRUE(test_flush_comp != NULL);

            test_flush_pending_error_ep = lane0_ep;
            mock_ep_flush(ep, mock, test_flush_pending_error);
            ASSERT_UCS_OK(ucp_ep_flush_progress_pending(&req->send.uct));
            ASSERT_TRUE(test_flush_pending_error_seen);

            ucp_ep_set_lane(ep, 0, &replacement_lane);
            uct_invoke_completion(test_flush_comp, UCS_OK);
            for (i = 0; i < test_flush_pending_error_inprogress_count; ++i) {
                uct_invoke_completion(test_flush_comp, UCS_OK);
            }

            status = ucp_request_check_status(request);
            if (status == UCS_INPROGRESS) {
                req->send.lane = UCP_NULL_LANE;
                ucp_ep_flush_request_ff(req, UCS_ERR_CANCELED);
            }
            ucp_ep_set_lane(ep, 0, lane0_ep);
        }
    }

    test_flush_pending_error_ep = NULL;
    EXPECT_UCS_OK(status);
    ucp_request_release(request);
}


UCS_TEST_P(test_ucp_flush, pending_add_busy_reschedules)
{
    ucp_request_param_t param = {};
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    uct_ep_h lane_ep;
    ucs_status_ptr_t request  = NULL;
    ucp_lane_map_t live_lanes;
    ucp_lane_index_t lane;

    ep         = sender().ep();
    live_lanes = ucp_ep_get_live_lanes(ep);
    if (live_lanes == 0) {
        UCS_TEST_SKIP_R("requires a live transport lane");
    }

    lane                  = ucs_ffs64(live_lanes);
    lane_ep               = ucp_ep_get_lane(ep, lane);
    test_flush_call_count = 0;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_no_resource_once);
        mock.setup(&lane_ep->iface->ops.ep_pending_add,
                   test_flush_pending_add_busy);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "pending_add_busy_reschedules", UCT_FLUSH_FLAG_LOCAL,
                    UCS_BIT(lane));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            EXPECT_EQ(1u, test_flush_call_count);
            EXPECT_EQ(UCP_NULL_LANE, req->send.lane);
            EXPECT_EQ(0, req->send.flush.started_lanes);
        }

        sender().progress();

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            EXPECT_EQ(2u, test_flush_call_count);
            if (test_flush_call_count == 2) {
                EXPECT_EQ(UCS_BIT(lane), req->send.flush.started_lanes);
                ucp_ep_flush_remote_completed(req);
            } else {
                ucp_ep_flush_request_ff(req, UCS_ERR_CANCELED);
            }
        }
    }

    if (test_flush_call_count == 2) {
        EXPECT_UCS_OK(ucp_request_check_status(request));
    } else {
        EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
    }
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush, partial_mask_pending_reschedule, "MAX_EAGER_LANES=2")
{
    ucp_request_param_t param = {};
    ucp_request_t *req = NULL;
    ucp_ep_h ep;
    uct_iface_h iface;
    ucs_status_ptr_t request = NULL;

    ep = sender().ep();
    if (ucp_ep_num_lanes(ep) < 2) {
        UCS_TEST_SKIP_R("requires two endpoint lanes");
    }

    iface = ucp_ep_get_lane(ep, 1)->iface;
    {
        ucs::mock mock;
        mock.setup(&iface->ops.ep_flush, test_flush_no_resource);
        mock.setup(&iface->ops.ep_pending_add, test_flush_pending_add);

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        request = ucp_ep_flush_lanes_internal(
                ep, 0, &param, NULL, test_flush_completion,
                "partial_mask_pending_reschedule", UCT_FLUSH_FLAG_LOCAL,
                UCS_BIT(1));
        EXPECT_TRUE(UCS_PTR_IS_PTR(request));
        if (UCS_PTR_IS_PTR(request)) {
            req = static_cast<ucp_request_t*>(request) - 1;

            EXPECT_EQ(0, req->send.flush.started_lanes);
            ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;
            EXPECT_EQ(UCS_OK, ucp_ep_flush_progress_pending(&req->send.uct));
            ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
            ucp_ep_flush_request_ff(req, UCS_ERR_CANCELED);
        }
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
    }

    if (UCS_PTR_IS_PTR(request)) {
        EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
        ucp_request_release(request);
    }
}

/* The wireup replays pending requests with flushes blocked, and the send
 * callback of a replayed request can issue a flush. That flush must start only
 * after the replay, and then complete. */
UCS_TEST_P(test_ucp_flush, blocked_flush_starts_after_replay)
{
    ucp_request_param_t param = {};
    ucp_ep_h ep               = sender().ep();
    ucs_status_ptr_t request;

    flush_ep(sender());
    {
        test_flush_worker_cs_guard cs_guard(ep->worker);

        ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;

        request = ucp_ep_flush_internal(ep, 0, &param, NULL,
                                        test_flush_completion,
                                        "blocked_flush_starts_after_replay",
                                        UCT_FLUSH_FLAG_LOCAL);

        ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
    }

    ASSERT_TRUE(UCS_PTR_IS_PTR(request))
            << "flush completed while flushes were blocked";
    EXPECT_EQ(0, (static_cast<ucp_request_t*>(request) - 1)
                         ->send.flush.started_lanes)
            << "flush started while flushes were blocked";
    EXPECT_UCS_OK(request_wait(request));
}

UCS_TEST_P(test_ucp_flush,
           force_completion_removes_remote_completion_request)
{
    ucp_request_param_t param = {};
    ucp_ep_flush_state_t *flush_state;
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    ucs_status_ptr_t request  = NULL;
    uint32_t send_sn;

    ASSERT_UCS_OK(ucp_ep_resolve_remote_id(sender().ep(), 0));
    flush_ep(sender());
    ep          = sender().ep();
#if ENABLE_DEBUG_DATA || UCS_ENABLE_ASSERT
    ASSERT_TRUE(ep->flags & UCP_EP_FLAG_FLUSH_STATE_VALID);
#endif
    flush_state = ucp_ep_flush_state(ep);
    send_sn     = flush_state->send_sn;
    ++flush_state->send_sn;
    test_flush_send_sn_guard send_sn_guard(flush_state, send_sn);

    test_flush_call_count = 0;
    test_flush_comp       = NULL;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "force_completion_removes_remote_completion_request",
                    0, UCS_BIT(0));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            ASSERT_TRUE(test_flush_comp != NULL);

            uct_invoke_completion(test_flush_comp, UCS_OK);
            ASSERT_EQ(UCP_FLUSH_SW_STATE_STARTED,
                      req->send.flush.sw_state);
            ASSERT_FALSE(req->send.flush.sw_done);
            ASSERT_EQ(1ul, ucs_hlist_length(&flush_state->reqs));

            /* Model a reissued lane flush which fails after the software
             * completion stage has queued this request. */
            req->send.state.uct_comp.count = 1;
            uct_invoke_completion(test_flush_comp, UCS_ERR_ENDPOINT_TIMEOUT);
            EXPECT_TRUE(ucs_hlist_is_empty(&flush_state->reqs));
        }
    }

    EXPECT_EQ(UCS_ERR_ENDPOINT_TIMEOUT, ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, restart_pending_skips_stale_resume,
           "MAX_EAGER_LANES=2")
{
    ucp_ep_h ep;
    unsigned initial_flush_count;

    ucp_request_param_t param = {};
    ucp_request_t *req        = NULL;
    ucs_status_ptr_t request  = NULL;

    ep = sender().ep();
    if (ucp_ep_num_lanes(ep) < 2) {
        UCS_TEST_SKIP_R("requires two endpoint lanes");
    }

    test_flush_call_count     = 0;
    test_flush_comp           = NULL;
    test_flush_no_resource_ep = ucp_ep_get_lane(ep, 1);
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress_except_ep);
        mock.setup(&test_flush_no_resource_ep->iface->ops.ep_pending_add,
                   test_flush_pending_add);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "restart_pending_skips_stale_resume", UCT_FLUSH_FLAG_LOCAL,
                    UCS_BIT(1));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            initial_flush_count = test_flush_call_count;
            ASSERT_GT(initial_flush_count, 0u);

            ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;
            ASSERT_UCS_OK(ucp_ep_flush_progress_pending(&req->send.uct));
            ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
            req->send.flush.sw_state = UCP_FLUSH_SW_STATE_RESTART_PENDING;
            ASSERT_UCS_OK(ucp_ep_flush_progress_pending(&req->send.uct));
            ucp_ep_err_pending_purge(&req->send.uct,
                                     UCS_STATUS_PTR(UCS_ERR_CANCELED));
            EXPECT_EQ(UCP_FLUSH_SW_STATE_RESTART_PENDING,
                      req->send.flush.sw_state);
            EXPECT_EQ(initial_flush_count, test_flush_call_count);
        }

        sender().progress();
        EXPECT_EQ(initial_flush_count, test_flush_call_count);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            req->send.flush.sw_state = UCP_FLUSH_SW_STATE_NOT_STARTED;
            req->send.flush.uct_flags_orig |= UCT_FLUSH_FLAG_CANCEL;
            req->send.lane = UCP_NULL_LANE;
            ucp_ep_flush_request_ff(req, UCS_ERR_CANCELED);
        }
    }

    EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, block_flush_resched_started_lane,
           "MAX_EAGER_LANES=2", "PROTO_REQUEST_RESET=y")
{
    ucp_request_param_t param = {};
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    ucs_status_ptr_t request  = NULL;

    flush_ep(sender());
    ep = sender().ep();
    if (ucp_ep_num_lanes(ep) < 2) {
        UCS_TEST_SKIP_R("requires two endpoint lanes");
    }

    test_flush_call_count     = 0;
    test_flush_comp           = NULL;
    test_flush_no_resource_ep = ucp_ep_get_lane(ep, 1);
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress_except_ep);
        mock.setup(&test_flush_no_resource_ep->iface->ops.ep_pending_add,
                   test_flush_pending_add);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "block_flush_resched_started_lane", UCT_FLUSH_FLAG_LOCAL,
                    UCS_BIT(0) | UCS_BIT(1));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            ASSERT_EQ(1, req->send.lane);
            ASSERT_EQ(UCS_BIT(0), req->send.flush.started_lanes);

            /* Replayed from lane 1 pending queue while lane 0 flush is
             * in progress */
            ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;
            ASSERT_UCS_OK(ucp_ep_flush_progress_pending(&req->send.uct));
            ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
            EXPECT_EQ(UCP_NULL_LANE, req->send.lane);
            EXPECT_EQ(UCS_BIT(0), req->send.flush.started_lanes);
        }

        sender().progress();

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            EXPECT_EQ(1, req->send.lane);
            test_flush_no_resource_ep = NULL;
            ASSERT_UCS_OK(ucp_ep_flush_progress_pending(&req->send.uct));
            EXPECT_EQ(UCS_BIT(0) | UCS_BIT(1), req->send.flush.started_lanes);
            ASSERT_TRUE(test_flush_comp != NULL);
            uct_invoke_completion(test_flush_comp, UCS_OK);
            uct_invoke_completion(test_flush_comp, UCS_OK);
            ucp_ep_flush_remote_completed(req);
        }
    }

    EXPECT_UCS_OK(ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, completion_error_restarts_flush)
{
    ucp_request_param_t param = {};
    ucp_request_t *req = NULL;
    ucp_ep_h ep;
    ucs_status_ptr_t request = NULL;
    unsigned i;

    flush_ep(sender());
    ep                    = sender().ep();
    test_flush_call_count = 0;
    test_flush_comp       = NULL;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        request = ucp_ep_flush_lanes_internal(
                ep, 0, &param, NULL, test_flush_completion,
                "completion_error_restarts_flush", UCT_FLUSH_FLAG_LOCAL,
                UCS_BIT(0));
        EXPECT_TRUE(UCS_PTR_IS_PTR(request));
        if (UCS_PTR_IS_PTR(request)) {
            req = static_cast<ucp_request_t*>(request) - 1;
            EXPECT_TRUE(test_flush_comp != NULL);
            if (test_flush_comp != NULL) {
                uct_invoke_completion(test_flush_comp, UCS_ERR_ENDPOINT_TIMEOUT);
                EXPECT_EQ(UCP_FLUSH_SW_STATE_RESTART_PENDING,
                          req->send.flush.sw_state);
            }
        }
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);

        if (req != NULL) {
            for (i = 0; i < 100; ++i) {
                sender().progress();
                if (test_flush_call_count >= 2) {
                    break;
                }
            }

            EXPECT_GE(test_flush_call_count, 2u);
            EXPECT_TRUE(test_flush_comp != NULL);
            if (test_flush_comp != NULL) {
                UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
                for (i = 0; (i < 100) &&
                            (req->send.state.uct_comp.count > 0); ++i) {
                    uct_invoke_completion(test_flush_comp, UCS_OK);
                }
                EXPECT_EQ(0, req->send.state.uct_comp.count);
                ucp_ep_flush_remote_completed(req);
                UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
            }
        }
    }

    if (UCS_PTR_IS_PTR(request)) {
        EXPECT_UCS_OK(ucp_request_check_status(request));
        ucp_request_release(request);
    }
}

UCS_TEST_P(test_ucp_flush_failover, force_close_cancels_queued_flush)
{
    ucp_ep_h ep = sender().ep();
    ucs_status_ptr_t request;

    flush_ep(sender());
    {
        test_flush_worker_cs_guard cs_guard(ep->worker);

        ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;
        request    = start_flush("force_close_cancels_queued_flush",
                                 UCT_FLUSH_FLAG_LOCAL);
        ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
    }

    ASSERT_TRUE(UCS_PTR_IS_PTR(request));
    force_close_and_check(request);
    EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
    ucp_request_release(request);
}

/* A canceled flush does not start the memory flush on the discarded lanes */
UCS_TEST_P(test_ucp_flush_failover, force_close_skips_memory_flush)
{
    ucp_ep_h ep = sender().ep();
    ucs::mock mock;
    ucs_status_ptr_t request;
    uct_ep_h uct_ep;

    ASSERT_UCS_OK(ucp_ep_resolve_remote_id(ep, 0));
    flush_ep(sender());
    {
        test_flush_worker_cs_guard cs_guard(ep->worker);

        uct_ep = ucp_ep_get_lane(ep, 0);
        mock.setup(&uct_ep->iface->ops.ep_get_bcopy, test_flush_get_bcopy);
        ucp_worker_remote_flush_hash_put(&ep->worker->remote_flush_hash, ep, 0,
                                         0, uct_ep, 0);
        ep->ext->flush_sys_dev_map |= UCS_BIT(0);

        ep->flags |= UCP_EP_FLAG_BLOCK_FLUSH;
        request    = start_flush("force_close_skips_memory_flush",
                                 UCT_FLUSH_FLAG_LOCAL);
        ep->flags &= ~UCP_EP_FLAG_BLOCK_FLUSH;
    }

    ASSERT_TRUE(UCS_PTR_IS_PTR(request));
    force_close_and_check(request);
    EXPECT_EQ(0, test_flush_call_count);
    EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, force_close_cancels_queued_pending_flush)
{
    ucs::mock purge_mock;
    ucs_status_ptr_t request;

    flush_ep(sender());
    purge_mock.setup(
            &ucp_ep_get_lane(sender().ep(), 0)->iface->ops.ep_pending_purge,
            test_flush_pending_purge_stored);
    {
        test_flush_worker_cs_guard cs_guard(sender().worker());
        ucs::mock mock;
        request = start_pending_flush(
                mock, "force_close_cancels_queued_pending_flush",
                UCT_FLUSH_FLAG_LOCAL);
    }

    ASSERT_TRUE(UCS_PTR_IS_PTR(request));
    force_close_and_check(request);
    EXPECT_TRUE(test_flush_pending_req == NULL);
    EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, force_close_cancels_queued_restart)
{
    ucs_status_ptr_t request;

    flush_ep(sender());
    request = start_flush_with_stale_resume(
            "force_close_cancels_queued_restart", UCT_FLUSH_FLAG_LOCAL,
            UCS_ERR_ENDPOINT_TIMEOUT);
    ASSERT_TRUE(UCS_PTR_IS_PTR(request));
    ASSERT_EQ(UCP_FLUSH_SW_STATE_RESTART_PENDING,
              get_request(request)->send.flush.sw_state);

    force_close_and_check(request);
    EXPECT_TRUE(UCS_STATUS_IS_ERR(ucp_request_check_status(request)));
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, force_close_waiting_remote_completion)
{
    ucs_status_ptr_t request;

    ASSERT_UCS_OK(ucp_ep_resolve_remote_id(sender().ep(), 0));
    flush_ep(sender());
    {
        /* A remote operation which is completed by closing the endpoint */
        test_flush_worker_cs_guard cs_guard(sender().worker());
        ucp_worker_flush_ops_count_add(sender().worker(), +1);
        ++ucp_ep_flush_state(sender().ep())->send_sn;
    }

    request = start_flush_with_stale_resume(
            "force_close_waiting_remote_completion", 0, UCS_OK);
    ASSERT_TRUE(UCS_PTR_IS_PTR(request));
    ASSERT_EQ(UCP_FLUSH_SW_STATE_STARTED,
              get_request(request)->send.flush.sw_state);
    ASSERT_FALSE(get_request(request)->send.flush.sw_done);

    force_close_and_check(request);
    ucp_request_release(request);
}

UCS_TEST_P(test_ucp_flush_failover, restart_waits_for_pending_rma_reqs)
{
    test_restart_with_pending_rma_req(true);
}

UCS_TEST_P(test_ucp_flush_failover, lanes_restart_skips_pending_rma_reqs)
{
    test_restart_with_pending_rma_req(false);
}

UCS_TEST_P(test_ucp_flush_failover, restart_pending_cancels_on_ep_close)
{
    ucp_request_param_t param = {};
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    ucs_status_ptr_t request  = NULL;
    unsigned initial_flush_count = 0;
    unsigned i;

    flush_ep(sender());
    ep                    = sender().ep();
    test_flush_call_count = 0;
    test_flush_comp       = NULL;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        request = ucp_ep_flush_lanes_internal(
                ep, 0, &param, NULL, test_flush_completion,
                "restart_pending_cancels_on_ep_close", UCT_FLUSH_FLAG_LOCAL,
                UCS_BIT(0));
        EXPECT_TRUE(UCS_PTR_IS_PTR(request));
        if (UCS_PTR_IS_PTR(request)) {
            req = static_cast<ucp_request_t*>(request) - 1;
            EXPECT_TRUE(test_flush_comp != NULL);
            if (test_flush_comp != NULL) {
                uct_invoke_completion(test_flush_comp,
                                      UCS_ERR_ENDPOINT_TIMEOUT);
                EXPECT_EQ(UCP_FLUSH_SW_STATE_RESTART_PENDING,
                          req->send.flush.sw_state);
                initial_flush_count = test_flush_call_count;

                ep->flags |= UCP_EP_FLAG_CLOSED;
                ucp_ep_flush_request_ff(req, UCS_ERR_CANCELED);
                EXPECT_EQ(UCS_ERR_ENDPOINT_TIMEOUT,
                          ucp_request_check_status(request));
                ep->flags &= ~UCP_EP_FLAG_CLOSED;
            }
        }
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);

        sender().progress();
        EXPECT_EQ(initial_flush_count, test_flush_call_count);
        if (UCS_PTR_IS_PTR(request) &&
            (ucp_request_check_status(request) == UCS_INPROGRESS)) {
            UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
            EXPECT_TRUE(test_flush_comp != NULL);
            if (test_flush_comp != NULL) {
                for (i = 0; (i < 100) &&
                            (req->send.state.uct_comp.count > 0); ++i) {
                    uct_invoke_completion(test_flush_comp, UCS_OK);
                }
                ucp_ep_flush_remote_completed(req);
            }
            UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
        }
    }
    if (UCS_PTR_IS_PTR(request)) {
        ucp_request_release(request);
    }
}

UCS_TEST_P(test_ucp_flush_failover,
           restart_pending_removes_remote_completion_request)
{
    ucp_request_param_t param = {};
    ucp_ep_flush_state_t *flush_state;
    ucp_request_t *req        = NULL;
    ucp_ep_h ep;
    ucs_status_ptr_t request  = NULL;
    uint32_t send_sn;

    ASSERT_UCS_OK(ucp_ep_resolve_remote_id(sender().ep(), 0));
    flush_ep(sender());
    ep          = sender().ep();
#if ENABLE_DEBUG_DATA || UCS_ENABLE_ASSERT
    ASSERT_TRUE(ep->flags & UCP_EP_FLAG_FLUSH_STATE_VALID);
#endif
    flush_state = ucp_ep_flush_state(ep);
    send_sn     = flush_state->send_sn;
    ++flush_state->send_sn;
    test_flush_send_sn_guard send_sn_guard(flush_state, send_sn);

    test_flush_call_count = 0;
    test_flush_comp       = NULL;
    {
        ucs::mock mock;
        mock_ep_flush(ep, mock, test_flush_inprogress);

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            request = ucp_ep_flush_lanes_internal(
                    ep, 0, &param, NULL, test_flush_completion,
                    "restart_pending_removes_remote_completion_request",
                    0, UCS_BIT(0));
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            ASSERT_TRUE(test_flush_comp != NULL);

            uct_invoke_completion(test_flush_comp, UCS_OK);
            ASSERT_EQ(UCP_FLUSH_SW_STATE_STARTED,
                      req->send.flush.sw_state);
            ASSERT_FALSE(req->send.flush.sw_done);
            ASSERT_EQ(1ul, ucs_hlist_length(&flush_state->reqs));

            /* Model a reissued lane flush which fails after the software
             * completion stage has queued this request. */
            req->send.state.uct_comp.count = 1;
            uct_invoke_completion(test_flush_comp, UCS_ERR_ENDPOINT_TIMEOUT);
            ASSERT_EQ(UCP_FLUSH_SW_STATE_RESTART_PENDING,
                      req->send.flush.sw_state);
        }

        sender().progress();
        EXPECT_TRUE(ucs_hlist_is_empty(&flush_state->reqs));

        {
            test_flush_worker_cs_guard cs_guard(ep->worker);

            /* The mock does not register the reissued UCT flush, so complete
             * the request explicitly after verifying the queue invariant. */
            req->status = UCS_ERR_CANCELED;
            test_flush_completion(req);
        }
    }

    EXPECT_EQ(UCS_ERR_CANCELED, ucp_request_check_status(request));
    ucp_request_release(request);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_flush, self, "self")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_flush, shm_ib, "shm,ib")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_flush_failover, shm_ib, "shm,ib")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_flush_failover, shm_tcp, "shm,tcp")
