/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (c) UT-Battelle, LLC. 2015. ALL RIGHTS RESERVED.
* Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include "test_ucp_gpu_nic_assignment.h"
#include "test_ucp_memheap.h"

#include <algorithm>
#include <functional>

extern "C" {
#include <ucp/core/ucp_context.h>
#include <ucp/core/ucp_mm.h> /* for UCP_MEM_IS_ACCESSIBLE_FROM_CPU */
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_request.inl>
#include <ucp/core/ucp_rkey.h>
#include <ucp/core/ucp_rkey.inl>
#include <ucp/proto/proto_multi.h>
#include <ucp/proto/proto_select.h>
#include <ucp/wireup/wireup.h>
#include <ucs/sys/sys.h>
#include <uct/api/v2/uct_v2.h>
}


class test_ucp_rma : public test_ucp_memheap {
public:
    using iov_op_t = ucs_status_ptr_t (test_ucp_rma::*)(
            size_t size, void *expected_data, ucp_request_param_t *param,
            void *target_ptr, ucp_rkey_h rkey, ucp_dt_iov_t *iov,
            size_t iov_count, void *arg);

    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "flush_worker");
        add_variant_with_value(variants, UCP_FEATURE_RMA, FLUSH_EP, "flush_ep");
        add_variant_with_value(variants, UCP_FEATURE_RMA, USER_MEMH,
                               "user_memh");
    }

    test_ucp_rma()
    {
        modify_config("MAX_RMA_LANES", "2");
    }

    void do_nbi_iov(iov_op_t op, size_t size, void *expected_data,
                    void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        ucp_dt_iov_t iov[UCP_MAX_IOV];
        ucs_status_ptr_t status_ptr;
        ucp_request_param_t param;

        param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
        param.datatype     = DATATYPE_IOV;

        for (auto iov_count = 0; iov_count <= UCP_MAX_IOV;
             iov_count += ucs_max(iov_count, 1)) {
            status_ptr = (this->*op)(size, expected_data, &param, target_ptr,
                                     rkey, iov, iov_count, arg);
            flush_ep(sender());
            request_release(status_ptr);
        }
    }

    void replay_pending(ucp_request_t *req, bool drain = false)
    {
        ucs_queue_head_t pending;

        ucs_queue_head_init(&pending);
        uct_ep_pending_purge(ucp_ep_get_lane(req->send.ep, req->send.lane),
                             ucp_request_purge_enqueue_cb, &pending);
        EXPECT_EQ(1, ucs_queue_length(&pending));
        if (drain) {
            /* Leave only the posting reference at reset. */
            auto &comp = req->send.state.uct_comp;
            wait_for_value(&comp.count, 1);
            EXPECT_EQ(1, comp.count);
        }
        ucp_wireup_replay_pending_requests(req->send.ep, &pending);
    }

    ucs_status_ptr_t do_put(size_t size, void *expected_data, ucp_mem_h memh,
                            void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        ucs_memory_type_t *mem_types = reinterpret_cast<ucs_memory_type_t*>(
                arg);
        mem_buffer::pattern_fill(expected_data, size, ucs::rand(),
                                 mem_types[0]);

        ucp_request_param_t param;
        request_param_init(&param, memh);

        return ucp_put_nbx(sender().ep(), expected_data, size,
                           (uintptr_t)target_ptr, rkey, &param);
    }

    void put_b(size_t size, void *expected_data, ucp_mem_h memh,
               void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        ucs_status_ptr_t status_ptr = do_put(size, expected_data, memh,
                                             target_ptr, rkey, arg);
        request_wait(status_ptr);
    }

    void put_nbi(size_t size, void *expected_data, ucp_mem_h memh,
                 void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        ucs_status_ptr_t status_ptr = do_put(size, expected_data, memh,
                                             target_ptr, rkey, arg);
        request_release(status_ptr);
    }

    void put_nbi_iov(size_t size, void *expected_data, ucp_mem_h memh,
                     void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        do_nbi_iov(&test_ucp_rma::do_put_iov, size, expected_data, target_ptr,
                   rkey, arg);
    }

    ucs_status_ptr_t do_get(size_t size, void *expected_data, ucp_mem_h memh,
                            void *target_ptr, ucp_rkey_h rkey)
    {
        ucp_request_param_t param;
        request_param_init(&param, memh);

        return ucp_get_nbx(sender().ep(), expected_data, size,
                           (uintptr_t)target_ptr, rkey, &param);
    }

    void get_b(size_t size, void *expected_data, ucp_mem_h memh,
               void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        ucs_status_ptr_t status_ptr = do_get(size, expected_data, memh,
                                             target_ptr, rkey);
        request_wait(status_ptr);
    }

    void get_nbi(size_t size, void *expected_data, ucp_mem_h memh,
                 void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        ucs_status_ptr_t status_ptr = do_get(size, expected_data, memh,
                                             target_ptr, rkey);
        request_release(status_ptr);
    }

    void get_nbi_iov(size_t size, void *expected_data, ucp_mem_h memh,
                     void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        do_nbi_iov(&test_ucp_rma::do_get_iov, size, expected_data, target_ptr,
                   rkey, arg);
    }

protected:
    static size_t default_max_size() {
        return (100 * UCS_MBYTE) / ucs::test_time_multiplier();
    }

    virtual unsigned size_step() {
        return 4;
    }

    virtual unsigned max_iters() {
        return 100;
    }

    void test_mem_types(send_func_t send_func, size_t min_size = 128,
                        size_t max_size = default_max_size()) {
        const std::vector<std::vector<ucs_memory_type_t> >& pairs =
                ucs::supported_mem_type_pairs();

        for (size_t i = 0; i < pairs.size(); ++i) {
            /* Memory type put/get is fully supported only with new protocols */
            if (!is_proto_enabled() && (!UCP_MEM_IS_HOST(pairs[i][0]) ||
                                        !UCP_MEM_IS_HOST(pairs[i][1]))) {
                continue;
            }

            test_message_sizes(send_func, min_size, max_size, pairs[i][0],
                               pairs[i][1], 0);
        }

        /* test non-blocking map with host memory */
        test_message_sizes(send_func, min_size, max_size, UCS_MEMORY_TYPE_HOST,
                           UCS_MEMORY_TYPE_HOST, UCP_MEM_MAP_NONBLOCK);
    }

    void test_message_sizes(send_func_t send_func, size_t min_size,
                            size_t max_size, ucs_memory_type_t send_mem_type,
                            ucs_memory_type_t target_mem_type,
                            unsigned mem_map_flags) {
        ucs::detail::message_stream ms("INFO");

        ucs_assert(min_size <= max_size);
        ms << ucs_memory_type_names[send_mem_type] << "->" <<
              ucs_memory_type_names[target_mem_type] << " ";
        if (mem_map_flags & UCP_MEM_MAP_NONBLOCK) {
            ms << "map_nb ";
        }

        /* Test different random sizes */
        for (size_t current_max_size = min_size; current_max_size <= max_size;
             current_max_size *= size_step()) {
            size_t size = min_size;
            if (min_size < current_max_size) {
                size += ucs::rand() % (current_max_size - min_size);
            }

            unsigned num_iters = ucs_min(max_iters(), max_size / (size + 1));
            num_iters          = ucs_max(1, num_iters / ucs::test_time_multiplier());

            ms << num_iters << "x" << size << " ";
            fflush(stdout);

            ucs_memory_type_t mem_types[] = {send_mem_type, target_mem_type};
            test_xfer(send_func, size, num_iters, 1, send_mem_type,
                      target_mem_type, mem_map_flags, is_ep_flush(), user_memh(),
                      mem_types);

            if (HasFailure() || (num_errors() > 0)) {
                break;
            }
        }
    }

    bool user_memh()
    {
        return get_variant_value() & USER_MEMH;
    }

protected:
    /* Test variants */
    enum {
        FLUSH_EP  = UCS_BIT(0), /* If not set, flush worker */
        USER_MEMH = UCS_BIT(1),
    };

    void init_iov(size_t size, ucp_dt_iov_t *iov, size_t iov_count,
                  void *expected_data)  {
        const auto iov_buffer_length = size / iov_count;

        for (size_t i = 0; i < iov_count; ++i) {
            iov[i].buffer = UCS_PTR_BYTE_OFFSET(expected_data,
                                                i * iov_buffer_length);
            iov[i].length = iov_buffer_length;
        }

        iov[iov_count - 1].length += size % iov_count;
    }

    void request_param_init(ucp_request_param_t *param, ucp_mem_h memh)
    {
        param->op_attr_mask = 0;

        if (memh == NULL) {
            return;
        }

        param->op_attr_mask |= UCP_OP_ATTR_FIELD_MEMH;
        param->memh          = memh;
    }

    ucs_status_ptr_t do_put_iov(size_t size, void *expected_data,
                                ucp_request_param_t *param, void *target_ptr,
                                ucp_rkey_h rkey, ucp_dt_iov_t *iov,
                                size_t iov_count, void *arg)
    {
        ucs_memory_type_t *mem_types;

        if (iov_count > 0) {
            mem_types = reinterpret_cast<ucs_memory_type_t*>(arg);
            mem_buffer::pattern_fill(expected_data, size, ucs::rand(),
                                     mem_types[0]);

            init_iov(size, iov, iov_count, expected_data);
        }

        return ucp_put_nbx(sender().ep(), iov, iov_count, (uintptr_t)target_ptr,
                           rkey, param);
    }

    ucs_status_ptr_t do_get_iov(size_t size, void *expected_data,
                                ucp_request_param_t *param, void *target_ptr,
                                ucp_rkey_h rkey, ucp_dt_iov_t *iov,
                                size_t iov_count, void * /*arg*/)
    {
        if (iov_count > 0) {
            init_iov(size, iov, iov_count, expected_data);
        }

        return ucp_get_nbx(sender().ep(), iov, iov_count, (uintptr_t)target_ptr,
                           rkey, param);
    }

    bool is_ep_flush() {
        return get_variant_value() & FLUSH_EP;
    }

};

UCS_TEST_P(test_ucp_rma, put_blocking) {
    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCS_TEST_P(test_ucp_rma, put_nonblocking) {
    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::put_nbi));
}

UCS_TEST_SKIP_COND_P(test_ucp_rma, put_nonblocking_iov_zcopy,
                     !is_proto_enabled(), "ZCOPY_THRESH=0")
{
    if (!sender().has_lane_with_caps(UCT_IFACE_FLAG_PUT_ZCOPY)) {
        UCS_TEST_SKIP_R("put_zcopy is not supported");
    }

    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::put_nbi_iov), 2000,
                   64 * UCS_KBYTE);
}


UCS_TEST_P(test_ucp_rma, get_blocking) {
    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCS_TEST_P(test_ucp_rma, get_nonblocking) {
    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::get_nbi));
}

UCS_TEST_SKIP_COND_P(test_ucp_rma, get_nonblocking_iov_zcopy,
                     !is_proto_enabled(), "ZCOPY_THRESH=0")
{
    if (!sender().has_lane_with_caps(UCT_IFACE_FLAG_GET_ZCOPY)) {
        UCS_TEST_SKIP_R("get_zcopy is not supported");
    }

    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::get_nbi_iov), 2000,
                   64 * UCS_KBYTE);
}

UCS_TEST_P(test_ucp_rma, get_blocking_zcopy, "ZCOPY_THRESH=0") {
    /* test get_zcopy minimal message length is respected */
    test_mem_types(static_cast<send_func_t>(&test_ucp_rma::get_b), 128,
                   64 * UCS_KBYTE);
}

UCS_TEST_P(test_ucp_rma, put_nbx_nonblock_map_user_memh)
{
    constexpr size_t size = 512 * UCS_KBYTE;
    mem_buffer sendbuf(size, UCS_MEMORY_TYPE_HOST);
    mapped_buffer rbuf(size, receiver(), UCP_MEM_MAP_NONBLOCK);
    ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());
    ucp_mem_map_params_t mem_map_params = {0};
    ucp_request_param_t param           = {0};
    ucp_mem_h memh;
    ucs_status_ptr_t request;

    mem_map_params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                                UCP_MEM_MAP_PARAM_FIELD_LENGTH |
                                UCP_MEM_MAP_PARAM_FIELD_FLAGS;
    mem_map_params.address    = sendbuf.ptr();
    mem_map_params.length     = sendbuf.size();
    mem_map_params.flags      = UCP_MEM_MAP_NONBLOCK;
    ASSERT_UCS_OK(ucp_mem_map(sender().ucph(), &mem_map_params, &memh));

    ucs::handle<ucp_mem_h, ucp_context_h> send_memh(
            memh,
            [](ucp_mem_h memh, ucp_context_h context) {
                static_cast<void>(ucp_mem_unmap(context, memh));
            },
            sender().ucph());

    mem_buffer::pattern_fill(sendbuf.ptr(), size, ucs::rand());

    param.op_attr_mask = UCP_OP_ATTR_FIELD_MEMH;
    param.memh         = send_memh;
    request            = ucp_put_nbx(sender().ep(), sendbuf.ptr(), size,
                                     (uint64_t)rbuf.ptr(), rkey, &param);
    ASSERT_UCS_OK(request_wait(request));
    flush_worker(sender());

    EXPECT_TRUE(mem_buffer::compare(sendbuf.ptr(), rbuf.ptr(), size,
                                    UCS_MEMORY_TYPE_HOST));
}

UCS_TEST_P(test_ucp_rma, proto_disabled_unsupported, "PROTO_ENABLE=n")
{
    constexpr size_t size = 8;
    mem_buffer sendbuf(size, UCS_MEMORY_TYPE_HOST);
    mem_buffer recvbuf(size, UCS_MEMORY_TYPE_HOST);
    mapped_buffer rbuf(size, receiver());
    ucs::handle<ucp_rkey_h> rkey;
    ucp_request_param_t param = {0};

    rbuf.rkey(sender(), rkey);

    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              UCS_PTR_STATUS(ucp_put_nbx(sender().ep(), sendbuf.ptr(), size,
                                         (uint64_t)rbuf.ptr(), rkey, &param)));
    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              UCS_PTR_STATUS(ucp_get_nbx(sender().ep(), recvbuf.ptr(), size,
                                         (uint64_t)rbuf.ptr(), rkey, &param)));

    param.op_attr_mask = UCP_OP_ATTR_FLAG_FORCE_IMM_CMPL;
    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              UCS_PTR_STATUS(ucp_put_nbx(sender().ep(), sendbuf.ptr(), size,
                                         (uint64_t)rbuf.ptr(), rkey, &param)));
    EXPECT_EQ(UCS_ERR_UNSUPPORTED,
              UCS_PTR_STATUS(ucp_get_nbx(sender().ep(), recvbuf.ptr(), size,
                                         (uint64_t)rbuf.ptr(), rkey, &param)));
}

UCP_INSTANTIATE_TEST_CASE_GPU_AWARE(test_ucp_rma)


/*
 * A multi-lane put or get request which stalled on one lane may send its next
 * fragments on a lane which a later flush has already flushed. The transport
 * limits the outstanding operations of each lane, so most of the requests
 * stall on both lanes, before and after the flush starts.
 */
class test_ucp_rma_stalled_lane : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "flush_worker");
        add_variant_with_value(variants, UCP_FEATURE_RMA, FLUSH_EP, "flush_ep");
    }

    test_ucp_rma_stalled_lane() :
        m_flushed(false), m_inprogress_at_flush(0), m_num_stalled_iters(0)
    {
    }

    void init() override
    {
        modify_config("MAX_RMA_RAILS", "2");
        modify_config("RMA_ZCOPY_MAX_SEG_SIZE", std::to_string(FRAG_SIZE));
        modify_config("IB_NUM_PATHS", "2", SETENV_IF_NOT_EXIST);
        modify_config("RC_TX_NUM_GET_BYTES", std::to_string(FRAG_SIZE),
                      SETENV_IF_NOT_EXIST);
        modify_config("RC_TX_QUEUE_LEN", "8", SETENV_IF_NOT_EXIST);
        modify_config("RC_TX_CQ_LEN", "16", SETENV_IF_NOT_EXIST);
        test_ucp_rma::init();
    }

protected:
    enum teardown_t {
        TEARDOWN_WORKER_DESTROY, /* Destroy the worker, do not close the ep */
        TEARDOWN_CLOSE,          /* Close the ep gracefully */
        TEARDOWN_FORCE_CLOSE     /* Close the ep by force */
    };

    void test_flush_after_stalls(bool is_get)
    {
        const unsigned num_iters = 10;
        mapped_buffer lbuf(NUM_REQS * REQ_SIZE, sender());
        mapped_buffer rbuf(NUM_REQS * REQ_SIZE, receiver());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());

        complete_wireup(is_get, lbuf, rbuf, rkey);

        for (unsigned iter = 0; iter < num_iters; ++iter) {
            flush_after_rma(is_get, lbuf, rbuf, rkey, iter);
        }

        EXPECT_GT(m_num_stalled_iters, 0u);
    }

    /* The requests wait for the wireup, and may restart with another
     * protocol */
    void test_flush_on_fresh_ep(bool is_get)
    {
        mapped_buffer lbuf(NUM_REQS * REQ_SIZE, sender());
        mapped_buffer rbuf(NUM_REQS * REQ_SIZE, receiver());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());

        flush_after_rma(is_get, lbuf, rbuf, rkey, 0);
        if (m_num_stalled_iters == 0) {
            UCS_TEST_SKIP_R("no request was added to a pending queue");
        }
    }

    void post_parked_flush(const mapped_buffer &lbuf, const mapped_buffer &rbuf,
                           ucp_rkey_h rkey, void **flush_req_p)
    {
        complete_wireup(false, lbuf, rbuf, rkey);

        for (size_t offset = 0; offset < lbuf.size(); offset += REQ_SIZE) {
            m_rma_reqs.push_back(rma_nbx(false, lbuf, rbuf, rkey, offset));
        }

        if (ucs_hlist_is_empty(&sender().ep()->ext->pending_rma_reqs)) {
            ASSERT_UCS_OK(requests_wait(m_rma_reqs));
            UCS_TEST_SKIP_R("no request was added to a pending queue");
        }

        /* The flush waits for the queued requests */
        *flush_req_p = flush_nbx();
        ASSERT_TRUE(UCS_PTR_IS_PTR(*flush_req_p));
        EXPECT_FALSE(m_flushed);
    }

    void test_force_close_parked_flush()
    {
        mapped_buffer lbuf(NUM_REQS * REQ_SIZE, sender());
        mapped_buffer rbuf(NUM_REQS * REQ_SIZE, receiver());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());
        void *flush_req;

        post_parked_flush(lbuf, rbuf, rkey, &flush_req);

        scoped_log_handler slh(wrap_errors_logger);
        rkey.reset();
        request_wait(ep_close_nbx(sender().revoke_ep(),
                                  UCP_EP_CLOSE_FLAG_FORCE));
        EXPECT_NE(UCS_OK, requests_wait(m_rma_reqs));
        request_wait(flush_req);
        EXPECT_TRUE(m_flushed);
    }

    /* The worker destroy completes the parked flush without progress */
    void test_destroy_parked_flush(teardown_t teardown)
    {
        mapped_buffer lbuf(NUM_REQS * REQ_SIZE, sender());
        mapped_buffer rbuf(NUM_REQS * REQ_SIZE, receiver());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());
        uint32_t close_flags         = (teardown == TEARDOWN_FORCE_CLOSE) ?
                                       UCP_EP_CLOSE_FLAG_FORCE : 0;
        void *flush_req, *close_req;
        ucp_ep_h ep;

        if (!is_ep_flush()) {
            UCS_TEST_SKIP_R("the worker destroy does not complete a worker "
                            "flush");
        }

        post_parked_flush(lbuf, rbuf, rkey, &flush_req);

        /* Release the requests at once, as applications do */
        for (void *req : m_rma_reqs) {
            if (UCS_PTR_IS_PTR(req)) {
                ucp_request_free(req);
            }
        }
        m_rma_reqs.clear();
        /* Keep the callback, which reports the flush completion */
        ucp_request_release(flush_req);
        rkey.reset();

        ep = sender().revoke_ep();
        if (teardown != TEARDOWN_WORKER_DESTROY) {
            close_req = ep_close_nbx(ep, close_flags);
            ASSERT_FALSE(UCS_PTR_IS_ERR(close_req));
            if (close_req != NULL) {
                ucp_request_free(close_req);
            }
        }

        {
            scoped_log_handler slh_warn(wrap_warns_logger);
            scoped_log_handler slh_err(wrap_errors_logger);

            sender().destroy_worker();
            receiver().destroy_worker();
        }

        EXPECT_TRUE(m_flushed);
    }

private:
    static constexpr size_t NUM_REQS  = 32;
    static constexpr size_t FRAG_SIZE = 64 * UCS_KBYTE;
    static constexpr size_t REQ_SIZE  = 4 * FRAG_SIZE;

    void flush_after_rma(bool is_get, mapped_buffer &lbuf, mapped_buffer &rbuf,
                         ucp_rkey_h rkey, unsigned iter)
    {
        if (is_get) {
            rbuf.pattern_fill(iter);
            lbuf.memset(0);
        } else {
            lbuf.pattern_fill(iter);
            rbuf.memset(0);
        }

        for (size_t offset = 0; offset < lbuf.size(); offset += REQ_SIZE) {
            m_rma_reqs.push_back(rma_nbx(is_get, lbuf, rbuf, rkey, offset));
        }

        if (!ucs_hlist_is_empty(&sender().ep()->ext->pending_rma_reqs)) {
            ++m_num_stalled_iters;
        }

        ASSERT_UCS_OK(request_wait(flush_nbx()));
        EXPECT_TRUE(m_flushed);
        EXPECT_EQ(0u, m_inprogress_at_flush) << "iteration " << iter;

        ASSERT_UCS_OK(requests_wait(m_rma_reqs));
        if (is_get) {
            lbuf.pattern_check(iter);
        } else {
            flush_workers();
            rbuf.pattern_check(iter);
        }
    }

    void complete_wireup(bool is_get, const mapped_buffer &lbuf,
                         const mapped_buffer &rbuf, ucp_rkey_h rkey)
    {
        /* Complete the wireup, so the endpoint uses its final lanes */
        ASSERT_UCS_OK(request_wait(rma_nbx(is_get, lbuf, rbuf, rkey, 0)));
        flush_workers();

        if (ucp_ep_config(sender().ep())->key.rma_bw_lanes[1] ==
            UCP_NULL_LANE) {
            UCS_TEST_SKIP_R("requires two RMA lanes");
        }
    }

    ucs_status_ptr_t rma_nbx(bool is_get, const mapped_buffer &lbuf,
                             const mapped_buffer &rbuf, ucp_rkey_h rkey,
                             size_t offset)
    {
        void *buffer         = UCS_PTR_BYTE_OFFSET(lbuf.ptr(), offset);
        uint64_t remote_addr = (uint64_t)rbuf.ptr() + offset;
        ucp_request_param_t param;

        param.op_attr_mask = UCP_OP_ATTR_FIELD_MEMH;
        param.memh         = lbuf.memh();
        if (is_get) {
            return ucp_get_nbx(sender().ep(), buffer, REQ_SIZE, remote_addr,
                               rkey, &param);
        }

        return ucp_put_nbx(sender().ep(), buffer, REQ_SIZE, remote_addr, rkey,
                           &param);
    }

    void *flush_nbx()
    {
        ucp_request_param_t param;
        void *request;

        m_flushed          = false;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                             UCP_OP_ATTR_FIELD_USER_DATA;
        param.cb.send      = flushed_cb;
        param.user_data    = this;
        request            = is_ep_flush() ?
                                     ucp_ep_flush_nbx(sender().ep(), &param) :
                                     ucp_worker_flush_nbx(sender().worker(),
                                                          &param);
        EXPECT_FALSE(UCS_PTR_IS_ERR(request));
        if (request == NULL) {
            flushed();
        }

        return request;
    }

    void flushed()
    {
        m_inprogress_at_flush = std::count_if(
                m_rma_reqs.begin(), m_rma_reqs.end(), [](void *req) {
                    return UCS_PTR_IS_PTR(req) &&
                           (ucp_request_check_status(req) == UCS_INPROGRESS);
                });
        m_flushed             = true;
    }

    static void flushed_cb(void*, ucs_status_t, void *user_data)
    {
        static_cast<test_ucp_rma_stalled_lane*>(user_data)->flushed();
    }

    std::vector<void*> m_rma_reqs;
    bool               m_flushed;
    /* Number of RMA requests in progress when the flush completed */
    size_t             m_inprogress_at_flush;
    /* Number of iterations which added a request to a pending queue */
    unsigned           m_num_stalled_iters;
};

UCS_TEST_P(test_ucp_rma_stalled_lane, flush_after_stalled_gets)
{
    test_flush_after_stalls(true);
}

UCS_TEST_P(test_ucp_rma_stalled_lane, flush_after_stalled_puts)
{
    test_flush_after_stalls(false);
}

UCS_TEST_P(test_ucp_rma_stalled_lane, flush_gets_on_fresh_ep,
           "PROTO_REQUEST_RESET=y")
{
    test_flush_on_fresh_ep(true);
}

UCS_TEST_P(test_ucp_rma_stalled_lane, flush_puts_on_fresh_ep,
           "PROTO_REQUEST_RESET=y")
{
    test_flush_on_fresh_ep(false);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_stalled_lane, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_stalled_lane, dcx, "dc_x")


class test_ucp_rma_stalled_lane_peer : public test_ucp_rma_stalled_lane {
protected:
    ucp_ep_params_t get_ep_params() override
    {
        ucp_ep_params_t params = test_ucp_rma_stalled_lane::get_ep_params();

        params.field_mask |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE;
        params.err_mode    = UCP_ERR_HANDLING_MODE_PEER;
        return params;
    }
};

UCS_TEST_P(test_ucp_rma_stalled_lane_peer, force_close_parked_flush)
{
    test_force_close_parked_flush();
}

UCS_TEST_P(test_ucp_rma_stalled_lane_peer, worker_destroy_parked_flush)
{
    test_destroy_parked_flush(TEARDOWN_WORKER_DESTROY);
}

UCS_TEST_P(test_ucp_rma_stalled_lane_peer, close_destroy_parked_flush)
{
    test_destroy_parked_flush(TEARDOWN_CLOSE);
}

UCS_TEST_P(test_ucp_rma_stalled_lane_peer, force_close_destroy_parked_flush)
{
    test_destroy_parked_flush(TEARDOWN_FORCE_CLOSE);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_stalled_lane_peer, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_stalled_lane_peer, dcx, "dc_x")


class test_ucp_rma_dmabuf : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
    }

    void init() override
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA is not supported");
        }

        modify_config("MEMTYPE_REG_WHOLE_ALLOC_TYPES", "");
        modify_config("CUDA_COPY_REG_WHOLE_ALLOC", "on", SETENV_IF_NOT_EXIST);
        modify_config("CUDA_COPY_DMABUF", "try", SETENV_IF_NOT_EXIST);
        test_ucp_rma::init();

        if (receiver().ucph()->dmabuf_mds[UCS_MEMORY_TYPE_CUDA] ==
            UCP_NULL_RESOURCE) {
            UCS_TEST_SKIP_R("CUDA dmabuf is not supported");
        }

        if (receiver().ucph()->dmabuf_reg_md_map == 0) {
            UCS_TEST_SKIP_R("dmabuf registration is not supported");
        }
    }
};

UCS_TEST_P(test_ucp_rma_dmabuf, put_registration_offset)
{
    ucs_memory_type_t mem_types[] = {UCS_MEMORY_TYPE_HOST,
                                     UCS_MEMORY_TYPE_CUDA};

    test_xfer(static_cast<send_func_t>(&test_ucp_rma::put_b),
              ucs_get_page_size() - 1, 1, 1, UCS_MEMORY_TYPE_HOST,
              UCS_MEMORY_TYPE_CUDA, 0, false, false, mem_types,
              ucs_get_page_size());
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_dmabuf, ib_cuda, "ib,cuda_copy")


class test_ucp_rma_gpu_nic :
    protected gpu_nic_assignment_checks,
    public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_values(variants, get_mode_variants,
                           UCS_BIT(GPU_NIC_ASSIGNMENT_GROUP_BY_NUMA),
                           gpu_nic_assignment_group_by);
        /* Grouping does not depend on the mode, so one mode covers it */
        add_variant_values(variants, get_shared_mode_variants,
                           UCS_BIT(GPU_NIC_ASSIGNMENT_GROUP_BY_PCI_SWITCH),
                           gpu_nic_assignment_group_by);
    }

    std::string init_skip_filter() const override
    {
        return no_assignable_devices_error();
    }

    void init() override
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA is not supported");
        }

        modify_config("GPU_NIC_ASSIGNMENT_MODE",
                      gpu_nic_assignment_modes[get_variant_value(1)]);
        modify_config("GPU_NIC_ASSIGNMENT_GROUP_BY",
                      gpu_nic_assignment_group_by[get_variant_value(2)]);
        /* Enough lanes to use every NIC assigned to a GPU */
        modify_config("MAX_RMA_LANES", "8");
        modify_config("MAX_RNDV_LANES", "8");
        /* Count protocol selections, which expect_assigned_lanes() checks */
        modify_config("PROTO_INFO", "used");
        test_ucp_rma::init();
    }

protected:
    static void get_rma_variants(std::vector<ucp_test_variant> &variants)
    {
        /* The base flags stay clear: flush worker, no user memory handle */
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
    }

    static void get_mode_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_values(variants, get_rma_variants,
                           UCS_MASK(ucs_static_array_size(
                                   gpu_nic_assignment_modes)),
                           gpu_nic_assignment_modes);
    }

    static void
    get_shared_mode_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_values(variants, get_rma_variants,
                           UCS_BIT(GPU_NIC_ASSIGNMENT_MODE_SHARED),
                           gpu_nic_assignment_modes);
    }

    void test_cuda_mem_types(send_func_t send_func,
                             const std::string &proto_name,
                             size_t max_size = 16 * UCS_MBYTE)
    {
        if (!is_buffer_gpu_assigned(sender().ucph())) {
            UCS_TEST_SKIP_R("no nic is assigned to the test buffers' gpu");
        }

        /* The assignment follows the local buffer, so it must be CUDA */
        test_message_sizes(send_func, 128, max_size, UCS_MEMORY_TYPE_CUDA,
                           UCS_MEMORY_TYPE_CUDA, 0);
        expect_assigned_lanes(entities(), proto_name);
    }
};

UCS_TEST_P(test_ucp_rma_gpu_nic, put_blocking)
{
    test_cuda_mem_types(static_cast<send_func_t>(&test_ucp_rma::put_b),
                        "put/offload/zcopy");
}

UCS_TEST_P(test_ucp_rma_gpu_nic, get_blocking)
{
    test_cuda_mem_types(static_cast<send_func_t>(&test_ucp_rma::get_b),
                        "get/zcopy");
}

/* Network lanes only, since the assignment restricts only NIC lanes */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_gpu_nic, rcx_cuda, "rc_x,cuda_copy")


static const char *gpu_nic_rndv_schemes[] = {"put_zcopy", "put_ppln"};

/* Run the RMA rendezvous protocols by the RTR flow: the side receiving the data
 * sends RTR, and the other side writes the data by rndv/put/zcopy, or by
 * rndv/put/mtype from host staging fragments. */
class test_ucp_rma_rndv_gpu_nic : public test_ucp_rma_gpu_nic {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_values(variants, test_ucp_rma_gpu_nic::get_test_variants,
                           UCS_MASK(
                                   ucs_static_array_size(gpu_nic_rndv_schemes)),
                           gpu_nic_rndv_schemes);
    }

    test_ucp_rma_rndv_gpu_nic()
    {
        /* The RMA rendezvous put/get protocols are a fallback of the direct
         * zcopy protocols; keep only the rendezvous ones so they are always
         * selected. */
        modify_config("PROTOS", "put/rndv,get/rndv,rndv/*");
    }

    void init() override
    {
        modify_config("RNDV_SCHEME",
                      gpu_nic_rndv_schemes[get_variant_value(3)]);
        if (get_variant_value(3) == RNDV_SCHEME_PUT_PPLN) {
            modify_config("RNDV_FRAG_MEM_TYPES", "host");
            modify_config("RNDV_FRAG_SIZE", "host:512K");

            /* TODO: Remove when rndv/put/mtype implements reset. CI exports
             * UCX_PROTO_REQUEST_RESET=y, which restarts its pending requests */
            modify_config("PROTO_REQUEST_RESET", "n");
        }

        test_ucp_rma_gpu_nic::init();
    }

protected:
    static constexpr int RNDV_SCHEME_PUT_PPLN = 1;
    static constexpr size_t PPLN_FRAG_SIZE    = 512 * UCS_KBYTE;

    bool has_cuda_net_md()
    {
        const ucp_context_h context = sender().ucph();
        const ucp_tl_resource_desc_t *rsc;

        ucs_carray_for_each(rsc, context->tl_rscs, context->num_tls) {
            if ((rsc->tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) &&
                (context->reg_md_map[UCS_MEMORY_TYPE_CUDA] &
                 UCS_BIT(rsc->md_index))) {
                return true;
            }
        }

        return false;
    }

    void test_rtr_flow(send_func_t send_func)
    {
        if (get_variant_value(3) == RNDV_SCHEME_PUT_PPLN) {
            /* Larger messages fall back to the zero-copy protocols */
            test_cuda_mem_types(send_func, "rndv/put/mtype", PPLN_FRAG_SIZE);
            return;
        }

        /* Includes registration by dmabuf, which the MD attributes miss */
        if (!has_cuda_net_md()) {
            UCS_TEST_SKIP_R(
                    "no network memory domain can register CUDA memory");
        }

        test_cuda_mem_types(send_func, "rndv/put/zcopy");
    }
};

UCS_TEST_P(test_ucp_rma_rndv_gpu_nic, put_blocking)
{
    test_rtr_flow(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCS_TEST_P(test_ucp_rma_rndv_gpu_nic, get_blocking)
{
    test_rtr_flow(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_rndv_gpu_nic, rcx_cuda,
                              "rc_x,cuda_copy")


/* Without GPUDirect RDMA no NIC registers the responder's CUDA buffer, so the
 * peer's rkey has no sys_dev, and the responder must detect the buffer's GPU
 * locally to keep its host-staged rndv/put/mtype on the NICs assigned to it */
class test_ucp_rma_rndv_gpu_nic_no_gdr : public test_ucp_rma_rndv_gpu_nic {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_values(variants, test_ucp_rma_gpu_nic::get_test_variants,
                           UCS_BIT(RNDV_SCHEME_PUT_PPLN), gpu_nic_rndv_schemes);
    }

    void init() override
    {
        m_env.push_back(new ucs::scoped_setenv("UCX_IB_GPU_DIRECT_RDMA", "n"));
        test_ucp_rma_rndv_gpu_nic::init();
    }

    /* RTR_REQ carries this rkey's sys_dev, which must stay unknown so the
     * responder has to detect its buffer's GPU locally */
    void get_b_expect_empty_rkey(size_t size, void *expected_data,
                                 ucp_mem_h memh, void *target_ptr,
                                 ucp_rkey_h rkey, void *arg)
    {
        EXPECT_EQ(0, rkey->md_map);
        EXPECT_EQ(UCS_SYS_DEVICE_ID_UNKNOWN,
                  ucp_rkey_config(sender().worker(), rkey)->key.sys_dev);
        get_b(size, expected_data, memh, target_ptr, rkey, arg);
    }
};

UCS_TEST_P(test_ucp_rma_rndv_gpu_nic_no_gdr, get_blocking)
{
    if (has_cuda_net_md()) {
        UCS_TEST_SKIP_R("a network memory domain can register CUDA memory");
    }

    if (!is_buffer_gpu_assigned(receiver().ucph())) {
        UCS_TEST_SKIP_R("no nic is assigned to the test buffers' gpu");
    }

    /* The initiator's buffer is host memory, so the put can land */
    test_message_sizes(
            static_cast<send_func_t>(
                    &test_ucp_rma_rndv_gpu_nic_no_gdr::get_b_expect_empty_rkey),
            128, PPLN_FRAG_SIZE, UCS_MEMORY_TYPE_HOST, UCS_MEMORY_TYPE_CUDA, 0);
    expect_assigned_lanes(entities(), "rndv/put/mtype");
}

/* cuda_ipc is reachable intra-node and would resolve the sys_dev */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_rndv_gpu_nic_no_gdr, rcx_cuda,
                              "rc_x,cuda_copy")


/* Read by get/rndv from a remote buffer whose memory type is not supported by
 * the reading context, like GPU memory of another vendor. The reader cannot
 * estimate the protocols of the peer writing the data from that buffer. */
class test_ucp_rma_foreign_mem_type : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_memtypes(variants, get_rma_variants,
                             UCS_MASK(UCS_MEMORY_TYPE_LAST) &
                             ~UCS_BIT(UCS_MEMORY_TYPE_HOST));
    }

    void init() override
    {
        /* Without GPUDirect RDMA the NIC cannot access the receiver's buffer,
         * so only the rendezvous protocols can transfer it */
        m_env.push_back(new ucs::scoped_setenv("UCX_IB_GPU_DIRECT_RDMA", "n"));
        test_base::init();
        create_entity();
        if (!UCS_BIT_GET(receiver().ucph()->supported_mem_type_mask,
                         mem_type())) {
            UCS_TEST_SKIP_R(std::string("no transport detects ") +
                            ucs_memory_type_names[mem_type()] + " memory");
        }

        ucp_test_param params = GetParam();
        params.transports.erase(std::remove_if(params.transports.begin(),
                                               params.transports.end(),
                                               is_gpu_transport),
                                params.transports.end());
        create_entity(true, params);
        sender().connect(&receiver(), get_ep_params());
    }

    void get_b_foreign(size_t size, void *expected_data, ucp_mem_h memh,
                       void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        EXPECT_EQ(mem_type(), rkey->mem_type);
        get_b(size, expected_data, memh, target_ptr, rkey, arg);
    }

protected:
    static void get_rma_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_RMA);
    }

    static bool is_gpu_transport(const std::string &tl_name)
    {
        static const std::string prefixes[] = {"cuda", "rocm", "ze", "gdr"};

        for (const auto &prefix : prefixes) {
            if (tl_name.compare(0, prefix.size(), prefix) == 0) {
                return true;
            }
        }

        return false;
    }

    ucs_memory_type_t mem_type() const
    {
        return static_cast<ucs_memory_type_t>(get_variant_value());
    }

    void test_sizes(send_func_t send_func)
    {
        static const size_t sizes[] = {1, 8, 64, 65, 4 * UCS_KBYTE, UCS_MBYTE};
        ucs_memory_type_t mem_types[] = {UCS_MEMORY_TYPE_HOST, mem_type()};
        const ucp_context_h context   = sender().ucph();

        ASSERT_FALSE(UCS_BIT_GET(context->supported_mem_type_mask, mem_type()));
        ASSERT_EQ(0, context->reg_md_map[mem_type()]);
        ASSERT_EQ(nullptr, sender().worker()->mem_type_ep[mem_type()]);

        for (size_t size : sizes) {
            UCS_TEST_MESSAGE << "size " << size;
            test_xfer(send_func, size, 1, 1, UCS_MEMORY_TYPE_HOST, mem_type(),
                      0, false, false, mem_types);
            if (HasFailure() || (num_errors() > 0)) {
                break;
            }
        }
    }
};

UCS_TEST_P(test_ucp_rma_foreign_mem_type, get_blocking)
{
    test_sizes(static_cast<send_func_t>(
            &test_ucp_rma_foreign_mem_type::get_b_foreign));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_foreign_mem_type, rcx,
                                        "rc_x")


class test_ucp_rma_rndv : public test_ucp_rma {
public:
    static constexpr size_t SIZE = 512 * UCS_KBYTE;

    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "flush_worker");
        add_variant_with_value(variants, UCP_FEATURE_RMA, FLUSH_EP, "flush_ep");
    }

    test_ucp_rma_rndv()
    {
        /* The RMA rendezvous put/get protocols are a fallback of the direct
         * zcopy protocols; keep only the rendezvous ones so they are always
         * selected. */
        modify_config("PROTOS", "put/rndv,get/rndv,rndv/*");
    }

    void init() override
    {
        m_env.push_back(
                new ucs::scoped_setenv("UCX_IB_GPU_DIRECT_RDMA", "n"));
        test_ucp_rma::init();
    }

protected:
    static bool is_rndv_mem_type_pair(ucs_memory_type_t local_mem_type,
                                      ucs_memory_type_t remote_mem_type)
    {
        return !UCP_MEM_IS_HOST(local_mem_type) ||
               !UCP_MEM_IS_HOST(remote_mem_type);
    }

    void test_forced_rndv(send_func_t send_func)
    {
        unsigned num_tested = 0;

        for (const auto &pair : ucs::supported_mem_type_pairs()) {
            if (!is_rndv_mem_type_pair(pair[0], pair[1])) {
                continue;
            }

            test_message_sizes(send_func, 128, default_max_size(),
                               pair[0], pair[1], 0);
            ++num_tested;
            if (HasFailure() || (num_errors() > 0)) {
                break;
            }
        }

        if (num_tested == 0) {
            UCS_TEST_SKIP_R("no memory type pair supports RMA/RNDV");
        }
    }
};

UCS_TEST_P(test_ucp_rma_rndv, put_blocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCS_TEST_P(test_ucp_rma_rndv, put_nonblocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::put_nbi));
}

UCS_TEST_P(test_ucp_rma_rndv, get_blocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCS_TEST_P(test_ucp_rma_rndv, get_nonblocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::get_nbi));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_rndv, ib, "ib")


class test_ucp_rma_rndv_cuda_async : public test_ucp_rma_rndv {
public:
    void init() override
    {
        if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("asynchronous CUDA memory is not supported");
        }

        m_env.push_back(
                new ucs::scoped_setenv("UCX_IB_GPU_DIRECT_RDMA", "y"));
        test_ucp_rma::init();
    }

protected:
    mem_buffer *create_mem_buffer(size_t size,
                                  ucs_memory_type_t mem_type) override
    {
        const mem_buffer::alloc_mode mode =
                (mem_type == UCS_MEMORY_TYPE_CUDA) ?
                        mem_buffer::alloc_mode::ASYNC :
                        mem_buffer::alloc_mode::DEFAULT;
        return new mem_buffer(size, mem_type, mode);
    }
};

UCS_TEST_P(test_ucp_rma_rndv_cuda_async, put_blocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCS_TEST_P(test_ucp_rma_rndv_cuda_async, put_nonblocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::put_nbi));
}

UCS_TEST_P(test_ucp_rma_rndv_cuda_async, get_blocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCS_TEST_P(test_ucp_rma_rndv_cuda_async, get_nonblocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::get_nbi));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_rndv_cuda_async, ib, "ib")


class test_ucp_rma_rndv_vmm : public test_ucp_rma_rndv {
public:
    void init() override
    {
        if (!any_vmm_supported()) {
            UCS_TEST_SKIP_R("no memory type supports VMM");
        }
        test_ucp_rma_rndv::init();
    }

protected:
    mem_buffer *create_mem_buffer(size_t size,
                                  ucs_memory_type_t mem_type) override
    {
        return new mem_buffer(size, mem_type,
                              mem_buffer::is_vmm_supported(mem_type) ?
                                      mem_buffer::alloc_mode::VMM :
                                      mem_buffer::alloc_mode::DEFAULT);
    }

private:
    static bool any_vmm_supported()
    {
        for (auto mem_type : mem_buffer::supported_mem_types()) {
            if (mem_buffer::is_vmm_supported(mem_type)) {
                return true;
            }
        }
        return false;
    }
};

UCS_TEST_P(test_ucp_rma_rndv_vmm, put_blocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCS_TEST_P(test_ucp_rma_rndv_vmm, put_nonblocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::put_nbi));
}

UCS_TEST_P(test_ucp_rma_rndv_vmm, get_blocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCS_TEST_P(test_ucp_rma_rndv_vmm, get_nonblocking)
{
    test_forced_rndv(static_cast<send_func_t>(&test_ucp_rma::get_nbi));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_rndv_vmm, ib, "ib")


class test_ucp_proto_emulation_enable : public test_ucp_rma {
public:
    static constexpr size_t SMALL_SIZE = 8;
    static constexpr size_t BIG_SIZE   = 512 * UCS_KBYTE;

    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
    }

    test_ucp_proto_emulation_enable()
    {
        modify_config("PROTO_EMULATION_ENABLE", "n");
        modify_config("IB_TX_INLINE_RESP", "0", SETENV_IF_NOT_EXIST);
    }

protected:
    enum rma_op_t {
        RMA_OP_PUT,
        RMA_OP_GET
    };

    void run_expect_canceled(rma_op_t op, size_t size)
    {
        mapped_buffer rbuf(size * 2, receiver());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());
        mem_buffer lbuf(size, UCS_MEMORY_TYPE_HOST);
        ucs_memory_type_t mem_types[] = {UCS_MEMORY_TYPE_HOST,
                                         UCS_MEMORY_TYPE_HOST};

        scoped_log_handler slh(wrap_errors_logger);

        ucs_status_ptr_t req;
        if (op == RMA_OP_PUT) {
            req = do_put(size, lbuf.ptr(), NULL, rbuf.ptr(), rkey.get(),
                         mem_types);
        } else {
            req = do_get(size, lbuf.ptr(), NULL, rbuf.ptr(), rkey.get());
        }
        ucs_status_t status = request_wait(req);
        EXPECT_EQ(UCS_ERR_CANCELED, status)
                << (op == RMA_OP_PUT ? "put" : "get") << " should be canceled";

        /* Verify PROTO_EMULATION_ENABLE error message was logged */
        bool found_rma_msg = false;
        for (const auto &err : m_errors) {
            if (err.find("set UCX_PROTO_EMULATION_ENABLE=y to proceed") !=
                std::string::npos) {
                found_rma_msg = true;
                break;
            }
        }
        EXPECT_TRUE(found_rma_msg) << "Expected error message with "
                                      "UCX_PROTO_EMULATION_ENABLE=y advice";
    }

    void test_forced_message_sizes(send_func_t send_func)
    {
        for (const auto &pair : ucs::supported_mem_type_pairs()) {
            if (check_reg_mem_types(sender(), pair[0]) &&
                check_reg_mem_types(sender(), pair[1])) {
                test_message_sizes(send_func, SMALL_SIZE, BIG_SIZE, pair[0],
                                   pair[1], 0);
            }
        }
    }
};

UCS_TEST_P(test_ucp_proto_emulation_enable, no_zcopy_proto_fails_put_small,
           "PROTOS=put/am/*,get/am/*,reconfig")
{
    run_expect_canceled(RMA_OP_PUT, SMALL_SIZE);
}

UCS_TEST_P(test_ucp_proto_emulation_enable, no_zcopy_proto_fails_put_big,
           "PROTOS=put/am/*,get/am/*,reconfig")
{
    run_expect_canceled(RMA_OP_PUT, BIG_SIZE);
}

UCS_TEST_P(test_ucp_proto_emulation_enable, no_zcopy_proto_fails_get_small,
           "PROTOS=put/am/*,get/am/*,reconfig")
{
    run_expect_canceled(RMA_OP_GET, SMALL_SIZE);
}

UCS_TEST_P(test_ucp_proto_emulation_enable, no_zcopy_proto_fails_get_big,
           "PROTOS=put/am/*,get/am/*,reconfig")
{
    run_expect_canceled(RMA_OP_GET, BIG_SIZE);
}

UCS_TEST_P(test_ucp_proto_emulation_enable, get_zcopy_forced_success,
           "PROTOS=get/bcopy,get/zcopy,reconfig")
{
    test_forced_message_sizes(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCS_TEST_P(test_ucp_proto_emulation_enable, put_zcopy_forced_success,
           "PROTOS=put/offload/*,reconfig")
{
    test_forced_message_sizes(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto_emulation_enable, ib,
                                        "ib")


/* Restart a partially sent PUT, as an endpoint reconfiguration does */
class test_ucp_rma_restart : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "contig");
        add_variant_with_value(variants, UCP_FEATURE_RMA, IOV, "iov");
    }

    test_ucp_rma_restart()
    {
        modify_config("PROTO_REQUEST_RESET", "y");
    }

protected:
    void test_restart()
    {
        /* Larger than the send queue, so it is sent partially */
        static const size_t size  = 8 * UCS_MBYTE;
        bool is_iov               = get_variant_value() & IOV;
        mem_buffer sbuf(size, UCS_MEMORY_TYPE_HOST);
        mapped_buffer rbuf(size, receiver());
        ucp_dt_iov_t iov[]        = {{sbuf.ptr(), size / 2},
                                     {UCS_PTR_BYTE_OFFSET(sbuf.ptr(), size / 2),
                                      size / 2}};
        ucp_request_param_t param = {};
        ucs::handle<ucp_rkey_h> rkey;
        ucs_status_ptr_t sptr;
        ucp_request_t *req;

        mem_buffer::pattern_fill(sbuf.ptr(), size, ucs::rand());
        rbuf.rkey(sender(), rkey);

        /* Complete the wireup, which would hold the request without sending */
        ASSERT_UCS_OK(request_wait(ucp_put_nbx(sender().ep(), sbuf.ptr(), 1,
                                               (uint64_t)rbuf.ptr(), rkey,
                                               &param)));

        param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
        param.datatype     = is_iov ? ucp_dt_make_iov() : ucp_dt_make_contig(1);
        sptr = ucp_put_nbx(sender().ep(), is_iov ? (void*)iov : sbuf.ptr(),
                           is_iov ? ucs_static_array_size(iov) : size,
                           (uint64_t)rbuf.ptr(), rkey, &param);
        ASSERT_TRUE(UCS_PTR_IS_PTR(sptr));
        req = (ucp_request_t*)sptr - 1;
        UCS_ASYNC_BLOCK(&sender().worker()->async);
        if (req->send.state.dt_iter.offset == 0) {
            UCS_ASYNC_UNBLOCK(&sender().worker()->async);
            ASSERT_UCS_OK(request_wait(sptr));
            UCS_TEST_SKIP_R("request was not partially sent");
        }

        replay_pending(req);

        /* A contig request skips the sent data, an IOV request resumes */
        EXPECT_EQ(is_iov,
                  !!(req->send.proto_config->select_param.op_id_flags &
                     UCP_PROTO_SELECT_OP_FLAG_RESUME));
        UCS_ASYNC_UNBLOCK(&sender().worker()->async);

        ASSERT_UCS_OK(request_wait(sptr));
        flush_ep(sender());
        EXPECT_TRUE(mem_buffer::compare(sbuf.ptr(), rbuf.ptr(), size,
                                        UCS_MEMORY_TYPE_HOST));
    }

private:
    enum {
        IOV = UCS_BIT(2)
    };
};

UCS_TEST_SKIP_COND_P(test_ucp_rma_restart, put_offload_bcopy,
                     !is_proto_enabled(), "PROTOS=put/offload/bcopy,reconfig")
{
    ucp_lane_index_t lane = ucp_ep_config(sender().ep())->key.rma_bw_lanes[0];

    if ((lane == UCP_NULL_LANE) ||
        !(ucp_ep_get_iface_attr(sender().ep(), lane)->cap.flags &
          UCT_IFACE_FLAG_PUT_BCOPY)) {
        UCS_TEST_SKIP_R("put bcopy is not supported");
    }

    test_restart();
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_restart, put_am_bcopy, !is_proto_enabled(),
                     "PROTOS=put/am/bcopy,reconfig")
{
    test_restart();
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_restart, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_restart, shm, "shm")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_restart, tcp, "tcp")


class test_ucp_rma_reg : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
        add_variant_with_value(variants, UCP_FEATURE_RMA, NON_BLOCK, "nb");
        add_variant_with_value(variants, UCP_FEATURE_RMA, NON_BLOCK | NO_DEVX, "no_devx");
        add_variant_with_value(variants, UCP_FEATURE_RMA, NO_RCACHE, "no_rcache");
        add_variant_with_value(variants, UCP_FEATURE_RMA, NON_BLOCK | NO_RCACHE, "nb_no_rcache");
        add_variant_with_value(variants, UCP_FEATURE_RMA, NO_DEVX | GVA, "gva");
        add_variant_with_value(variants, UCP_FEATURE_RMA,
                               NO_DEVX | NO_RCACHE | GVA, "gva_no_rcache");
    }

    virtual void init() {
        if (get_variant_value() & NON_BLOCK) {
            modify_config("REG_NONBLOCK_MEM_TYPES", "host");
        }
        if (get_variant_value() & NO_DEVX) {
            modify_config("IB_MLX5_DEVX_OBJECTS", "", SETENV_IF_NOT_EXIST);
        }
        if (get_variant_value() & NO_RCACHE) {
            modify_config("RCACHE_ENABLE", "n");
        }
        if (get_variant_value() & GVA) {
            modify_config("GVA_ENABLE", "y");
        }
        test_ucp_rma::init();
    }

protected:
    void test_reg(send_func_t send_func) {
        const std::vector<ucs_memory_type_t>& mem_types = host_only() ?
            std::vector<ucs_memory_type_t>{ UCS_MEMORY_TYPE_HOST } :
            mem_buffer::supported_mem_types();

        for (size_t i = 0; i < mem_types.size(); ++i) {
            if ((get_variant_value() & GVA) &&
                !check_gva_supported(sender(), mem_types[i])) {
                continue;
            }
            test_message_sizes(send_func, 128, default_max_size(),
                               mem_types[i], mem_types[i], 0);
        }
    }

    virtual unsigned size_step() {
        return 16;
    }

    virtual unsigned max_iters() {
        return 5;
    }

    bool host_only() {
        // RMA does not support non-host memory with proto v1
        return (get_variant_value() & NON_BLOCK) || !is_proto_enabled();
    }

private:
    enum {
        NON_BLOCK = UCS_BIT(3),
        NO_DEVX   = UCS_BIT(4),
        NO_RCACHE = UCS_BIT(5),
        GVA       = UCS_BIT(6),
    };

    bool check_gva_supported(const entity &e, ucs_memory_type_t mem_type)
    {
        for (ucp_lane_index_t lane = 0; lane < ucp_ep_num_lanes(e.ep());
             lane++) {
            if (ucp_ep_md_attr(e.ep(), lane)->gva_mem_types &
                UCS_BIT(mem_type)) {
                return true;
            }
        }
        return false;
    }
};

/* TODO temp workaround. Pending RM 4170682 fix */
UCS_TEST_P(test_ucp_rma_reg, put_blocking, "IB_INDIRECT_ATOMIC?=n") {
    test_reg(static_cast<send_func_t>(&test_ucp_rma::put_b));
}

UCS_TEST_P(test_ucp_rma_reg, put_nonblocking, "IB_INDIRECT_ATOMIC?=n") {
    test_reg(static_cast<send_func_t>(&test_ucp_rma::put_nbi));
}

UCS_TEST_P(test_ucp_rma_reg, get_blocking) {
    test_reg(static_cast<send_func_t>(&test_ucp_rma::get_b));
}

UCS_TEST_P(test_ucp_rma_reg, get_nonblocking) {
    test_reg(static_cast<send_func_t>(&test_ucp_rma::get_nbi));
}

UCP_INSTANTIATE_TEST_CASE_GPU_AWARE(test_ucp_rma_reg)


class test_ucp_rma_order : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
        add_variant_with_value(variants, UCP_FEATURE_RMA, EP_BASED_FENCE,
                               "ep_based");
    }

    virtual void init() {
        if (get_variant_value() & EP_BASED_FENCE) {
            if (!is_proto_enabled()) {
                UCS_TEST_SKIP_R("Proto v2 is disabled");
            }
            modify_config("FENCE_MODE", "ep_based");
            modify_config("MAX_RMA_LANES", "2");
        }

        test_ucp_memheap::init();
    }

    void put_nbx(void *sbuf, size_t size, uint64_t target, ucp_rkey_h rkey,
                 uint32_t flags) {
        ucp_request_param_t param = { .op_attr_mask = flags };

        ucs_status_ptr_t sptr = ucp_put_nbx(sender().ep(), sbuf, size, target,
                                            rkey, &param);
        request_release(sptr);
    }

    void test_ordering(size_t size, uint32_t put_flags) {
        mem_buffer sbuf(size, UCS_MEMORY_TYPE_HOST);
        mapped_buffer rbuf(size, receiver());

        rbuf.memset(0);
        sbuf.memset(CHAR_MAX);

        ucs::handle<ucp_rkey_h> rkey;
        rbuf.rkey(sender(), rkey);

        uint8_t *first = static_cast<uint8_t*>(rbuf.ptr());
        uint8_t *last  = static_cast<uint8_t*>(rbuf.ptr()) + rbuf.size() - 1;

        for (uint8_t iter = 0; iter < 50; ++iter) {
            put_nbx(sbuf.ptr(), sbuf.size(), (uint64_t)rbuf.ptr(), rkey,
                    put_flags);
            sender().fence();
            // Update first and last bytes of the target buffer and make sure
            // it is not overwritten by the sender buffer (note fence() above)
            put_nbx(&iter, sizeof(iter), (uint64_t)last, rkey, put_flags);
            put_nbx(&iter, sizeof(iter), (uint64_t)first, rkey, put_flags);
            flush_workers();
            EXPECT_EQ(*first, iter) << "size is " << size;
            EXPECT_EQ(*last, iter) << "size is " << size;
        }
    }
private:
    enum {
        EP_BASED_FENCE = UCS_BIT(0)
    };
};

UCS_TEST_P(test_ucp_rma_order, put_ordering) {
    for (size_t size = 1000000; size >= 1; size /= 10) {
        test_ordering(size, 0);
        test_ordering(size, UCP_OP_ATTR_FLAG_FAST_CMPL);
        test_ordering(size, UCP_OP_ATTR_FLAG_MULTI_SEND);
    }
}

// TODO: Strong fence hangs with SW RMA emulation, because it requires progress
// on both peers. Add other tls, when fence implementation revised
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_order, shm_rc_dc, "self,shm,rc,dc")


/*
 * A put after a transport fence uses the atomic key of the remote memory, at
 * the atomic MR offset which the peer passes in its address. A weak fence
 * orders the operations of a single lane, and puts of the same size use the
 * same lane.
 */
class test_ucp_rma_weak_fence : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
        add_variant_with_value(variants, UCP_FEATURE_RMA, NO_DEVX, "no_devx");
    }

    void init() override
    {
        modify_config("FENCE_MODE", "weak");
        modify_config("MAX_RMA_LANES", "1");
        /* Make the transport fence take effect on any device */
        modify_config("RC_FENCE", "weak", SETENV_IF_NOT_EXIST);
        if (get_variant_value() & NO_DEVX) {
            /* The mlx5 memory domain without DevX has no indirect atomic
             * keys */
            modify_config("IB_MLX5_DEVX", "n", SETENV_IF_NOT_EXIST);
        }

        test_ucp_rma::init();
    }

protected:
    void put(const mem_buffer &sbuf, const mapped_buffer &rbuf, ucp_rkey_h rkey)
    {
        ucp_request_param_t param = {};

        request_release(ucp_put_nbx(sender().ep(), sbuf.ptr(), sbuf.size(),
                                    (uintptr_t)rbuf.ptr(), rkey, &param));
    }

    void test_fence_put(size_t size)
    {
        /* Covers the largest atomic MR offset */
        static const size_t guard_size = 2 * UCS_KBYTE;
        mem_buffer sbuf1(size, UCS_MEMORY_TYPE_HOST);
        mem_buffer sbuf2(size, UCS_MEMORY_TYPE_HOST);
        mem_buffer expected(size + guard_size, UCS_MEMORY_TYPE_HOST);
        mapped_buffer rbuf(size + guard_size, receiver());
        ucs::handle<ucp_rkey_h> rkey;

        sbuf1.memset(1);
        sbuf2.memset(2);
        expected.memset(0);
        memset(expected.ptr(), 2, size);
        rbuf.memset(0);
        rbuf.rkey(sender(), rkey);

        put(sbuf1, rbuf, rkey);
        sender().fence();
        put(sbuf2, rbuf, rkey);
        flush_workers();

        EXPECT_TRUE(mem_buffer::compare(expected.ptr(), rbuf.ptr(), rbuf.size(),
                                        UCS_MEMORY_TYPE_HOST))
                << "size is " << size;
    }

private:
    enum {
        NO_DEVX = UCS_BIT(2)
    };
};

UCS_TEST_P(test_ucp_rma_weak_fence, put) {
    for (size_t size = 1000000; size >= 1; size /= 10) {
        test_fence_put(size);
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_weak_fence, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_weak_fence, dcx, "dc_x")

class test_ucp_ep_based_fence : public test_ucp_rma {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant(variants,
                    UCP_FEATURE_RMA | UCP_FEATURE_AMO64 | UCP_FEATURE_AMO32);
    }

    virtual void init() {
        if (!is_proto_enabled()) {
            UCS_TEST_SKIP_R("Proto v2 is disabled");
        }

        modify_config("FENCE_MODE", "ep_based");
        modify_config("MAX_RMA_LANES", "2");
        test_ucp_memheap::init();
    }

    uint64_t worker_fence_seq() {
        return sender().ep()->worker->fence_seq;
    }

    uint64_t ep_fence_seq() {
        return sender().ep()->ext->fence_seq;
    }

    void do_fence() {
        uint64_t worker_fence_seq_before = worker_fence_seq();
        sender().fence();

        EXPECT_EQ(worker_fence_seq_before + 1, worker_fence_seq());
        EXPECT_GT(worker_fence_seq(), ep_fence_seq());
    }

    enum op_type_t { OP_PUT, OP_GET, OP_ATOMIC };

    using fence_func_t = void (test_ucp_ep_based_fence::*)(op_type_t, void*,
                                                           size_t, void*,
                                                           ucp_rkey_h);

    void do_rma_op(op_type_t op, void *sbuf, size_t size, void *target,
                   ucp_rkey_h rkey) {
        ucp_request_param_t param = {0};
        ucs_status_ptr_t sptr;

        switch (op) {
        case OP_PUT:
            sptr = ucp_put_nbx(sender().ep(), sbuf, size, (uint64_t)target,
                               rkey, &param);
            break;
        case OP_GET:
            sptr = ucp_get_nbx(sender().ep(), sbuf, size, (uint64_t)target,
                               rkey, &param);
            break;
        case OP_ATOMIC:
            param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
            param.datatype = ucp_dt_make_contig(size);
            sptr = ucp_atomic_op_nbx(sender().ep(), UCP_ATOMIC_OP_ADD, sbuf, 1,
                                     (uint64_t)target, rkey, &param);
            break;
        default:
            UCS_TEST_ABORT("Invalid operation type");
        }

        ASSERT_FALSE(UCS_PTR_IS_ERR(sptr));
        ASSERT_NE(sender().ep()->ext->unflushed_lanes, 0);
        request_release(sptr);
    }

    void do_rma_op_with_fence(op_type_t op, void *sbuf, size_t size,
                              void *target, ucp_rkey_h rkey) {
        do_rma_op(op, sbuf, size, target, rkey);
        do_fence();
        do_rma_op(op, sbuf, size, target, rkey);
    }

    void test_ep_based_fence_common(op_type_t op,
                                   fence_func_t fence_func) {
        mem_buffer sbuf(TEST_BUF_SIZE, UCS_MEMORY_TYPE_HOST);
        mapped_buffer rbuf(TEST_BUF_SIZE, receiver());
        rbuf.memset(0);
        sbuf.memset(CHAR_MAX);

        ucs::handle<ucp_rkey_h> rkey;
        rbuf.rkey(sender(), rkey);

        /*
         * Some transports might need some bidirectional progress to be able
         * to transmit without using their pending queue.
         */
        do_rma_op(op, sbuf.ptr(), sizeof(uint32_t), rbuf.ptr(), rkey);
        flush_workers();
        flush_sender_cleanup();

        if (op == OP_ATOMIC) {
            (this->*fence_func)(op, sbuf.ptr(), sizeof(uint32_t), rbuf.ptr(),
                                rkey);
            (this->*fence_func)(op, sbuf.ptr(), sizeof(uint64_t), rbuf.ptr(),
                                rkey);
        } else {
            for (size_t size = 1; size <= TEST_BUF_SIZE; size *= 10) {
                (this->*fence_func)(op, sbuf.ptr(), size, rbuf.ptr(), rkey);
            }
        }

        flush_workers();
    }

    void flush_sender_cleanup() {
        /*
         * flush_worker() doesn't reset unflushed_lanes yet (planned).
         * Manually clear unflushed_lanes to simulate a fence-before-op scenario
         * (seen in verification).
         * Multiple message sizes are used to trigger both weak and strong
         * fences, requiring reset of unflushed_lanes after flush between
         * iterations.
         */
        sender().ep()->ext->unflushed_lanes = 0;
    }

    void do_rma_op_with_fence_before(op_type_t op, void *sbuf, size_t size,
                                     void *target, ucp_rkey_h rkey) {
        do_fence();
        do_rma_op(op, sbuf, size, target, rkey);

        flush_worker(sender());
        flush_sender_cleanup();
    }
private:
    static constexpr size_t TEST_BUF_SIZE = 1000000;
};

UCS_TEST_P(test_ucp_ep_based_fence, test_ep_based_fence_put) {
    test_ep_based_fence_common(
        OP_PUT, &test_ucp_ep_based_fence::do_rma_op_with_fence);
}

UCS_TEST_P(test_ucp_ep_based_fence, test_ep_based_fence_get) {
    test_ep_based_fence_common(
        OP_GET, &test_ucp_ep_based_fence::do_rma_op_with_fence);
}

UCS_TEST_P(test_ucp_ep_based_fence, test_ep_based_fence_atomic) {
    test_ep_based_fence_common(
        OP_ATOMIC, &test_ucp_ep_based_fence::do_rma_op_with_fence);
}

UCS_TEST_P(test_ucp_ep_based_fence, test_ep_based_fence_before_put) {
    test_ep_based_fence_common(
        OP_PUT, &test_ucp_ep_based_fence::do_rma_op_with_fence_before);
}

UCS_TEST_P(test_ucp_ep_based_fence, test_ep_based_fence_before_get) {
    test_ep_based_fence_common(
        OP_GET, &test_ucp_ep_based_fence::do_rma_op_with_fence_before);
}

UCS_TEST_P(test_ucp_ep_based_fence, test_ep_based_fence_before_atomic) {
    test_ep_based_fence_common(
        OP_ATOMIC, &test_ucp_ep_based_fence::do_rma_op_with_fence_before);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_ep_based_fence, all, "all")

#define UCP_SGL_EMULATION_PROTOS \
    "PROTOS=put/sgl/am/*,get/sgl/contig,get/am/*,reconfig"

class test_ucp_rma_sgl : public test_ucp_rma {
public:
    static void get_base_variants(std::vector<ucp_test_variant>& variants) {
        /* Keep the base flags clear (flush worker, no user memh), so the
         * memory type lands at variant value 1 */
        add_variant_with_value(variants, UCP_FEATURE_RMA, 0, "");
    }

    /* Parameter validation tests do not depend on the memory type, so they
     * run with a single memory type for both source and destination */
    static void get_memtype_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_memtypes(variants, get_base_variants, SGL_MEM_TYPES_MASK);
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        static const char *op_names[] = {"put", "get"};
        add_variant_values(variants, get_memtype_variants, UCS_MASK(2),
                           op_names);
    }

    virtual void init() override {
        modify_config("MAX_RMA_RAILS", "2");
        test_ucp_rma::init();
    }

    ucs_memory_type_t src_mem_type() const {
        return static_cast<ucs_memory_type_t>(get_variant_value(1));
    }

    virtual ucs_memory_type_t dst_mem_type() const {
        return src_mem_type();
    }

protected:
    static constexpr uint64_t SGL_MEM_TYPES_MASK =
            UCS_BIT(UCS_MEMORY_TYPE_HOST) | UCS_BIT(UCS_MEMORY_TYPE_CUDA);

    enum sgl_op_t {
        SGL_OP_PUT,
        SGL_OP_GET
    };

    bool m_require_zcopy_lane = true;

    virtual void check_posted_request(ucs_status_ptr_t sptr) {
    }

    sgl_op_t op() const {
        return static_cast<sgl_op_t>(get_variant_value(2));
    }

    struct sgl_ctx {
        std::vector<mapped_buffer>           src;
        std::vector<mapped_buffer>           dst;
        std::vector<ucs::handle<ucp_rkey_h>> rkey_handles;
        std::vector<void*>                   buffers;
        std::vector<uint64_t>                remote_addrs;
        std::vector<size_t>                  lengths;
        std::vector<size_t>                  remote_lengths;
        std::vector<ucp_mem_h>               memhs;
        std::vector<ucp_rkey_h>              rkeys;
        std::vector<size_t>                  counts;
        std::vector<size_t>                  strides;
        std::vector<size_t>                  remote_counts;
        std::vector<size_t>                  remote_strides;
        std::vector<std::vector<uint8_t>>    remote_data;
        ucs_status_t                         cb_status;
        size_t                               guard              = 0;
        uint64_t                             null_local_arrays  = 0;
        uint64_t                             null_remote_arrays = 0;
    };

    static void
    copy_to_buffer(mapped_buffer &buffer, const std::vector<uint8_t> &data) {
        mem_buffer::copy_to(buffer.ptr(), data.data(), data.size(),
                            buffer.mem_type());
    }

    static size_t strided_span(size_t length, size_t count, size_t stride) {
        return ((count > 1) && (length != 0)) ?
                       (((count - 1) * stride) + length) :
                       (length * count);
    }

    static std::vector<uint8_t> sgl_local_data(const sgl_ctx &ctx, size_t i) {
        std::vector<uint8_t> data(ctx.src[i].size(),
                                  static_cast<uint8_t>(SGL_GAP_SENTINEL));

        for (size_t k = 0; (ctx.lengths[i] != 0) && (k < ctx.counts[i]); k++) {
            std::copy_n(ctx.remote_data[i].begin() + (k * ctx.lengths[i]),
                        ctx.lengths[i],
                        data.begin() + ctx.guard + (k * ctx.strides[i]));
        }
        return data;
    }

    void init_sgl_ctx(sgl_ctx &ctx, const std::vector<size_t> &lengths,
                      const std::vector<size_t> &counts               = {},
                      const std::vector<size_t> &strides              = {},
                      const std::vector<ucs_memory_type_t> &mem_types = {},
                      size_t guard                                    = 0) {
        size_t num = lengths.size();

        ctx.rkey_handles.resize(num);
        ctx.buffers.resize(num);
        ctx.remote_addrs.resize(num);
        ctx.lengths = lengths;
        ctx.remote_lengths.resize(num);
        ctx.memhs.resize(num);
        ctx.rkeys.resize(num);
        ctx.src.reserve(num);
        ctx.dst.reserve(num);
        ctx.counts  = counts.empty() ? std::vector<size_t>(num, 1) : counts;
        ctx.strides = strides.empty() ? lengths : strides;
        ctx.remote_data.resize(num);
        ctx.guard   = guard;

        /* A zero-length element still needs a buffer, to have a valid rkey */
        for (size_t i = 0; i < num; i++) {
            size_t length = lengths[i] * ctx.counts[i];
            size_t span   = strided_span(lengths[i], ctx.counts[i],
                                         ctx.strides[i]);

            ctx.src.emplace_back(std::max<size_t>(span + 2 * guard, 1),
                                 sender(), 0,
                                 mem_types.empty() ? src_mem_type() :
                                                     mem_types[i]);
            ctx.dst.emplace_back(std::max<size_t>(length + 2 * guard, 1),
                                 receiver(), 0,
                                 mem_types.empty() ? dst_mem_type() :
                                                     mem_types[i]);
            ctx.dst[i].rkey(sender(), ctx.rkey_handles[i]);

            ctx.buffers[i]      = UCS_PTR_BYTE_OFFSET(ctx.src[i].ptr(), guard);
            ctx.memhs[i]        = ctx.src[i].memh();
            ctx.remote_addrs[i] = uintptr_t(ctx.dst[i].ptr()) + guard;
            ctx.rkeys[i]        = ctx.rkey_handles[i];

            ctx.remote_lengths[i] = length;
            ctx.remote_data[i].resize(ctx.dst[i].size());
            mem_buffer::pattern_fill(ctx.remote_data[i].data() + guard, length,
                                     ucs::rand());
            if (op() == SGL_OP_PUT) {
                copy_to_buffer(ctx.src[i], sgl_local_data(ctx, i));
                ctx.dst[i].memset(0);
            } else {
                ctx.src[i].memset(SGL_GAP_SENTINEL);
                copy_to_buffer(ctx.dst[i], ctx.remote_data[i]);
            }
        }
    }

    void init_sgl_ctx(sgl_ctx &ctx, size_t num_elems, size_t buf_size) {
        init_sgl_ctx(ctx, std::vector<size_t>(num_elems, buf_size));
    }

    void init_sgl_ctx_mixed_mem_types(sgl_ctx &ctx) {
        init_sgl_ctx(ctx, {64, 64}, {}, {},
                     {UCS_MEMORY_TYPE_HOST, UCS_MEMORY_TYPE_CUDA});
    }

    void check_sgl_data(const sgl_ctx &ctx) const {
        const bool put = (op() == SGL_OP_PUT);

        for (size_t i = 0; i < ctx.lengths.size(); i++) {
            const mapped_buffer &result   = put ? ctx.dst[i] : ctx.src[i];
            std::vector<uint8_t> expected = put ? ctx.remote_data[i] :
                                                  sgl_local_data(ctx, i);
            std::vector<uint8_t> data(result.size());

            mem_buffer::copy_from(data.data(), result.ptr(), data.size(),
                                  result.mem_type());
            auto diff = std::mismatch(data.begin(), data.end(),
                                      expected.begin());
            EXPECT_TRUE(diff.first == data.end())
                    << "element " << i << ": mismatch at offset "
                    << (diff.first - data.begin());
        }
    }

    template<typename T>
    static const T *sgl_array(const std::vector<T> &array, uint64_t null_arrays,
                              uint64_t field) {
        return (null_arrays & field) ? nullptr : array.data();
    }

    static ucp_dt_local_sgl_t
    make_local_sgl(sgl_ctx &ctx, uint64_t field_mask) {
        ucp_dt_local_sgl_t sgl = {};
        sgl.field_mask         = field_mask;
        sgl.buffers            = sgl_array(ctx.buffers, ctx.null_local_arrays,
                                           UCP_DT_LOCAL_SGL_FIELD_BUFFERS);
        sgl.lengths            = sgl_array(ctx.lengths, ctx.null_local_arrays,
                                           UCP_DT_LOCAL_SGL_FIELD_LENGTHS);
        if (field_mask & UCP_DT_LOCAL_SGL_FIELD_MEMHS) {
            sgl.memhs = sgl_array(ctx.memhs, ctx.null_local_arrays,
                                  UCP_DT_LOCAL_SGL_FIELD_MEMHS);
        }
        if (field_mask & UCP_DT_LOCAL_SGL_FIELD_COUNTS) {
            sgl.counts = ctx.counts.data();
        }
        if (field_mask & UCP_DT_LOCAL_SGL_FIELD_STRIDES) {
            sgl.strides = ctx.strides.data();
        }
        return sgl;
    }

    static ucp_dt_remote_sgl_t
    make_remote_sgl(sgl_ctx &ctx, uint64_t field_mask) {
        ucp_dt_remote_sgl_t sgl = {};
        sgl.field_mask          = field_mask;
        sgl.remote_addrs        = sgl_array(
                ctx.remote_addrs, ctx.null_remote_arrays,
                UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS);
        sgl.lengths             = sgl_array(ctx.remote_lengths,
                                            ctx.null_remote_arrays,
                                            UCP_DT_REMOTE_SGL_FIELD_LENGTHS);
        sgl.rkeys               = sgl_array(ctx.rkeys, ctx.null_remote_arrays,
                                            UCP_DT_REMOTE_SGL_FIELD_RKEYS);
        if (field_mask & UCP_DT_REMOTE_SGL_FIELD_COUNTS) {
            sgl.counts = ctx.remote_counts.data();
        }
        if (field_mask & UCP_DT_REMOTE_SGL_FIELD_STRIDES) {
            sgl.strides = ctx.remote_strides.data();
        }
        return sgl;
    }

    ucp_request_param_t
    make_sgl_param(ucp_dt_remote_sgl_t *remote, size_t remote_count,
                   uint32_t extra_mask = 0) {
        ucp_request_param_t param = {};
        param.op_attr_mask    = UCP_OP_ATTR_FIELD_DATATYPE |
                                UCP_OP_ATTR_FIELD_REMOTE_DATATYPE |
                                UCP_OP_ATTR_FIELD_REMOTE |
                                UCP_OP_ATTR_FIELD_REMOTE_COUNT |
                                extra_mask;
        param.datatype        = ucp_dt_make_sgl();
        param.remote_datatype = ucp_dt_make_sgl();
        param.remote          = remote;
        param.remote_count    = remote_count;
        return param;
    }

    ucs_status_ptr_t sgl_op_nbx(void *local_sgl, size_t count,
                                uint64_t remote_addr, ucp_rkey_h rkey,
                                const ucp_request_param_t *param) {
        if (op() == SGL_OP_PUT) {
            return ucp_put_nbx(sender().ep(), local_sgl, count, remote_addr,
                               rkey, param);
        }

        return ucp_get_nbx(sender().ep(), local_sgl, count, remote_addr, rkey,
                           param);
    }

    ucs_status_ptr_t post_sgl(sgl_ctx &ctx, bool use_memhs = true,
                              bool use_callback = false,
                              bool set_remote_count = true,
                              bool strided = false)
    {
        uint64_t local_mask = LOCAL_MASK_DEFAULT;
        if (use_memhs) {
            local_mask |= UCP_DT_LOCAL_SGL_FIELD_MEMHS;
        }
        if (strided) {
            local_mask |= LOCAL_MASK_STRIDED;
        }

        size_t num                 = ctx.lengths.size();
        ucp_dt_local_sgl_t local   = make_local_sgl(ctx, local_mask);
        ucp_dt_remote_sgl_t remote = make_remote_sgl(ctx, REMOTE_MASK_DEFAULT);
        ucp_request_param_t param  = make_sgl_param(&remote, num);

        if (!set_remote_count) {
            param.op_attr_mask &= ~UCP_OP_ATTR_FIELD_REMOTE_COUNT;
        }

        if (use_callback) {
            ctx.cb_status       = UCS_INPROGRESS;
            param.op_attr_mask |= UCP_OP_ATTR_FIELD_CALLBACK |
                                  UCP_OP_ATTR_FIELD_USER_DATA |
                                  UCP_OP_ATTR_FLAG_NO_IMM_CMPL;
            param.user_data = &ctx.cb_status;
            param.cb.send   = [](void*, ucs_status_t status, void *arg) {
                auto &result = *static_cast<ucs_status_t*>(arg);
                EXPECT_EQ(UCS_INPROGRESS, result); /* Complete exactly once. */
                EXPECT_NE(UCS_INPROGRESS, status);
                result = status;
            };
        }

        return sgl_op_nbx(&local, num, UCP_REMOTE_ADDR_INVALID,
                          UCP_RKEY_INVALID, &param);
    }

    void test_sgl_strided(const std::vector<size_t> &lengths,
                          const std::vector<size_t> &counts,
                          const std::vector<size_t> &strides,
                          bool use_memhs = true, bool use_callback = false,
                          bool set_remote_count            = true,
                          bool expect_immediate_completion = false) {
        ASSERT_FALSE(expect_immediate_completion && use_callback);

        uint64_t zcopy_cap = (op() == SGL_OP_PUT) ? UCT_IFACE_FLAG_PUT_ZCOPY :
                                                    UCT_IFACE_FLAG_GET_ZCOPY;
        if (m_require_zcopy_lane && !sender().has_lane_with_caps(zcopy_cap)) {
            UCS_TEST_SKIP_R("zcopy is not supported");
        }

        sgl_ctx ctx;
        init_sgl_ctx(ctx, lengths, counts, strides);

        auto sptr = post_sgl(ctx, use_memhs, use_callback, set_remote_count,
                             !counts.empty());
        check_posted_request(sptr);
        if (expect_immediate_completion) {
            EXPECT_FALSE(UCS_PTR_IS_ERR(sptr));
            EXPECT_FALSE(UCS_PTR_IS_PTR(sptr));
            EXPECT_EQ(UCS_OK, UCS_PTR_STATUS(sptr));
            return;
        }

        ASSERT_UCS_OK(request_wait(sptr));
        if (use_callback) {
            EXPECT_UCS_OK(ctx.cb_status);
        }

        flush_ep(sender());
        check_sgl_data(ctx);
    }

    void test_sgl(const std::vector<size_t> &elem_sizes, bool use_memhs = true,
                  bool use_callback = false, bool set_remote_count = true,
                  bool expect_immediate_completion = false) {
        test_sgl_strided(elem_sizes, {}, {}, use_memhs, use_callback,
                         set_remote_count, expect_immediate_completion);
    }

    void test_sgl(size_t num_elems, size_t buf_size, bool use_memhs = true,
                  bool use_callback = false, bool set_remote_count = true,
                  bool expect_immediate_completion = false) {
        test_sgl(std::vector<size_t>(num_elems, buf_size), use_memhs,
                 use_callback, set_remote_count, expect_immediate_completion);
    }

    bool offload_proto_selected(ucs_status_ptr_t sptr) const {
        if (!UCS_PTR_IS_PTR(sptr)) {
            /* Only the emulation protocol can complete the operation in-place
               (e.g. put, by copying the data to a bounce buffer) */
            return false;
        }

        const ucp_request_t *req = (const ucp_request_t*)sptr - 1;
        return strstr(req->send.proto_config->proto->name,
                      (op() == SGL_OP_PUT) ? "put/sgl/offload" :
                                             "get/sgl/offload") != nullptr;
    }

    /* Post one SGL with the given element count and size, and expect the
       selected protocol to split it between all its lanes */
    void test_sgl_split(size_t num_elems, size_t buf_size) {
        /* Complete the wireup, so that the operation below is posted rather
           than added to a pending queue */
        test_sgl(1, UCS_KBYTE);

        sgl_ctx ctx;
        init_sgl_ctx(ctx, num_elems, buf_size);

        auto sptr = post_sgl(ctx);
        if (!offload_proto_selected(sptr)) {
            ASSERT_UCS_OK(request_wait(sptr));
            flush_ep(sender());
            UCS_TEST_SKIP_R("SGL offload protocol was not selected");
        }

        const ucp_request_t *req = (const ucp_request_t*)sptr - 1;
        const ucp_proto_multi_priv_t *mpriv =
                static_cast<const ucp_proto_multi_priv_t*>(
                        req->send.proto_config->priv);
        EXPECT_GE(req->send.state.uct_comp.count, mpriv->num_lanes);

        request_wait(sptr);
        flush_ep(sender());
        check_sgl_data(ctx);
    }

    /* Post one SGL whose local blocks are contiguous, and expect it to be
       posted at once, rather than a block per entry. The blocks must not be
       shorter than the minimal GET fragment, otherwise GET splits the elements
       to contiguous requests. */
    void test_sgl_contig_blocks(const std::vector<size_t> &lengths,
                                const std::vector<size_t> &counts) {
        const char *proto_name = (op() == SGL_OP_PUT) ? "put/sgl/offload" :
                                                        "get/sgl/offload";

        test_sgl(1, UCS_KBYTE);

        sgl_ctx ctx;
        init_sgl_ctx(ctx, lengths, counts, lengths);

        auto sptr                = post_sgl(ctx, true, false, true, true);
        const ucp_request_t *req = UCS_PTR_IS_PTR(sptr) ?
                                   (const ucp_request_t*)sptr - 1 : nullptr;
        if ((req == nullptr) ||
            strcmp(req->send.proto_config->proto->name, proto_name)) {
            ASSERT_UCS_OK(request_wait(sptr));
            flush_ep(sender());
            UCS_TEST_SKIP_R("SGL offload protocol was not selected");
        }

        EXPECT_EQ(lengths.size(), req->send.state.dt_iter.offset);

        request_wait(sptr);
        flush_ep(sender());
        check_sgl_data(ctx);
    }

    static constexpr uint8_t SGL_GAP_SENTINEL = 0xab;

    static constexpr uint64_t LOCAL_MASK_DEFAULT =
            UCP_DT_LOCAL_SGL_FIELD_BUFFERS | UCP_DT_LOCAL_SGL_FIELD_LENGTHS;

    static constexpr uint64_t LOCAL_MASK_STRIDED =
            LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_COUNTS |
            UCP_DT_LOCAL_SGL_FIELD_STRIDES;

    static constexpr uint64_t REMOTE_MASK_DEFAULT =
            UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
            UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
            UCP_DT_REMOTE_SGL_FIELD_RKEYS;

    void expect_sgl_status_ctx(
            sgl_ctx &ctx, uint64_t local_mask, uint64_t remote_mask,
            size_t count, ucs_status_t expected_status,
            uint32_t extra_param_mask = 0,
            uint64_t remote_addr = UCP_REMOTE_ADDR_INVALID,
            ucp_rkey_h rkey = UCP_RKEY_INVALID,
            uint32_t clear_param_mask = 0, bool null_remote = false,
            size_t remote_count = 0)
    {
        size_t effective_remote_count = remote_count ? remote_count : count;
        ucp_dt_local_sgl_t local      = make_local_sgl(ctx, local_mask);
        ucp_dt_remote_sgl_t remote    = make_remote_sgl(ctx, remote_mask);
        ucp_request_param_t param     = make_sgl_param(&remote,
                                                       effective_remote_count,
                                                       extra_param_mask);
        param.op_attr_mask &= ~clear_param_mask;

        if (null_remote) {
            param.remote = nullptr;
        }

        scoped_log_handler wrap_err(wrap_errors_logger);
        ucs_status_ptr_t sptr = sgl_op_nbx(&local, count, remote_addr, rkey,
                                           &param);
        EXPECT_EQ(expected_status, UCS_PTR_STATUS(sptr));
    }

    void expect_sgl_invalid_param_ctx(
            sgl_ctx &ctx, uint64_t local_mask, uint64_t remote_mask,
            size_t count, uint64_t remote_addr = UCP_REMOTE_ADDR_INVALID,
            ucp_rkey_h rkey = UCP_RKEY_INVALID,
            uint32_t clear_param_mask = 0, bool null_remote = false,
            size_t remote_count = 0)
    {
        expect_sgl_status_ctx(ctx, local_mask, remote_mask, count,
                              UCS_ERR_INVALID_PARAM, 0, remote_addr, rkey,
                              clear_param_mask, null_remote, remote_count);
    }

    void expect_sgl_invalid_param(uint64_t local_mask,
                                  uint64_t remote_mask,
                                  uint64_t remote_addr = UCP_REMOTE_ADDR_INVALID,
                                  ucp_rkey_h rkey = UCP_RKEY_INVALID,
                                  uint32_t clear_param_mask = 0,
                                  bool null_remote = false,
                                  size_t count = 2,
                                  size_t remote_count = 0)
    {
        sgl_ctx ctx;
        init_sgl_ctx(ctx, count, 64);
        expect_sgl_invalid_param_ctx(ctx, local_mask, remote_mask, count,
                                     remote_addr, rkey, clear_param_mask,
                                     null_remote, remote_count);
    }
};

class test_ucp_rma_sgl_restart : public test_ucp_rma_sgl {
public:
    static void get_test_variants(variant_vec_t &variants)
    {
        auto protocols = [](variant_vec_t &v) {
            static const char *names[] = {"native", "emulated", "contig"};
            add_variant_values(v, test_ucp_rma_sgl::get_test_variants,
                               UCS_MASK(3), names);
        };
        static const char *names[] = {"pending", "drained"};
        add_variant_values(variants, protocols, UCS_MASK(2), names);
    }

    void init() override
    {
        std::string protos = protocol();
        if ((op() == SGL_OP_PUT) && (get_variant_value(3) == NATIVE)) {
            protos += ",put/sgl/offload_sw";
        }
        modify_config("PROTOS", protos +
                                ",put/offload/zcopy,get/zcopy,reconfig,repost");
        modify_config("RC_TX_QUEUE_LEN", "64", SETENV_IF_NOT_EXIST);
        modify_config("RMA_ZCOPY_MAX_SEG_SIZE", "4096");
        test_ucp_rma_sgl::init();
        auto cap = (op() == SGL_OP_PUT) ? UCT_IFACE_FLAG_PUT_ZCOPY :
                                          UCT_IFACE_FLAG_GET_ZCOPY;
        if (!sender().is_rndv_zcopy_supported(cap, src_mem_type())) {
            UCS_TEST_SKIP_R("no zcopy lane for the local memory type");
        }
    }

protected:
    enum { NATIVE, EMULATED, CONTIG };

    const char *protocol() const
    {
        static const char *names[][3] = {
            {"put/sgl/offload", "put/sgl/offload_sw", "put/offload/zcopy"},
            {"get/sgl/offload", "get/sgl/offload_sw", "get/zcopy"}
        };
        return names[op()][get_variant_value(3)];
    }

    /* Hold all requests before progressing any of them. */
    void queue_restart(const std::vector<ucp_request_t*> &reqs,
                       const std::function<bool()> &ready = {})
    {
        for (auto *req : reqs) {
            ++req->send.state.uct_comp.count;
        }
        for (auto *req : reqs) {
            wait_for_value(&req->send.state.uct_comp.count, 1);
        }
        if (ready) {
            wait_for_cond(ready, [this]() { short_progress_loop(); });
        }
        short_progress_loop(); /* Run flush callbacks before replay. */
        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(sender().worker());
        for (auto *req : reqs) {
            auto &comp = req->send.state.uct_comp;
            EXPECT_EQ(1, comp.count);
            ucp_invoke_uct_completion(&comp, UCS_OK);
        }
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(sender().worker());
    }

    void check_buffers(const sgl_ctx &ctx)
    {
        for (size_t i = 0; i < ctx.lengths.size(); ++i) {
            EXPECT_TRUE(mem_buffer::compare(ctx.src[i].ptr(), ctx.dst[i].ptr(),
                                            ctx.lengths[i], src_mem_type(),
                                            dst_mem_type())) << i;
        }
    }

    void check_posted_request(ucs_status_ptr_t request) override
    {
        ASSERT_TRUE(UCS_PTR_IS_PTR(request));
        auto *req          = static_cast<ucp_request_t*>(request) - 1;
        const bool drained = get_variant_value(4);
        ASSERT_STREQ(protocol(), req->send.proto_config->proto->name);
        ASSERT_FALSE(ucp_datatype_iter_is_end(&req->send.state.dt_iter));
        ASSERT_NE(UCP_NULL_LANE, req->send.lane);
        ASSERT_GT(req->send.state.uct_comp.count, 1);

        UCS_ASYNC_BLOCK(&sender().worker()->async);
        replay_pending(req, drained);
        UCS_ASYNC_UNBLOCK(&sender().worker()->async);
        if (drained) {
            EXPECT_GT(req->send.state.uct_comp.count, 1);
        } else {
            queue_restart({req});
            EXPECT_FALSE(ucp_request_is_completed(request));
        }
        ASSERT_UCS_OK(request_wait(sender().flush_worker_nb()));
        EXPECT_TRUE(ucp_request_is_completed(request));
    }
};

UCS_TEST_P(test_ucp_rma_sgl_restart, restart, "PROTO_REQUEST_RESET=y")
{
    flush_workers();
    if (get_variant_value(3) != CONTIG) {
        test_sgl(512, 4096, true, true);
        return;
    }

    sgl_ctx ctx;
    init_sgl_ctx(ctx, 1, 2 * UCS_MBYTE);
    ucp_request_param_t param = {};
    auto request = sgl_op_nbx(ctx.buffers[0], ctx.lengths[0],
                              ctx.remote_addrs[0], ctx.rkeys[0], &param);
    check_posted_request(request);
    ASSERT_UCS_OK(request_wait(request));
    flush_ep(sender());
    check_buffers(ctx);
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_sgl_restart, rcx, "rc_x")

class test_ucp_rma_sgl_failover : public test_ucp_rma_sgl_restart {
public:
    static void get_sgl_variants(variant_vec_t &variants)
    {
        auto put = [](variant_vec_t &v) {
            add_variant_values(v, get_memtype_variants, SGL_OP_PUT, "put");
        };
        static const char *names[] = {"native", "emulated"};
        add_variant_values(variants, put, UCS_MASK(2), names);
    }

    static void get_test_variants(variant_vec_t &variants)
    {
        auto modes = [](variant_vec_t &v) {
            static const char *names[] = {"sw", "token"};
            add_variant_values(v, get_sgl_variants, UCS_MASK(2), names);
        };
        static const char *cases[] = {
            "posted", "pending", "fragmented", "force_close"
        };
        add_variant_values(variants, modes,
                           UCS_MASK(ucs_static_array_size(cases)), cases);
    }

    void init() override
    {
        configure_peer_failure_settings();
        modify_config("FAILOVER_MODE", get_variant_value(4) ? "token" : "sw");
        modify_config("IB_NUM_PATHS", "1", SETENV_IF_NOT_EXIST);
        modify_config("IB_INDIRECT_ATOMIC", "n", SETENV_IF_NOT_EXIST);
        test_ucp_rma_sgl_restart::init();
        receiver().connect(&sender(), get_ep_params());
        flush_workers();
    }

protected:
    enum { POSTED, PENDING, FRAGMENTED, FORCE_CLOSE };

    std::vector<std::vector<uint8_t>>
    prepare_buffers(sgl_ctx &ctx, size_t guard, size_t seed)
    {
        std::vector<std::vector<uint8_t>> expected(ctx.lengths.size());
        for (size_t i = 0; i < ctx.lengths.size(); ++i) {
            expected[i].resize(ctx.dst[i].size(), 0xa5);
            auto *data = expected[i].data() + guard;
            mem_buffer::pattern_fill(data, ctx.lengths[i], seed + i + 1);
            ctx.src[i].memset(0x5a); /* Distinct guards expose overruns. */
            mem_buffer::copy_to(ctx.buffers[i], data, ctx.lengths[i],
                                src_mem_type());
            ctx.dst[i].memset(0xa5);
        }

        return expected;
    }

    ucp_ep_params_t get_ep_params() override
    {
        auto params            = test_ucp_rma_sgl::get_ep_params();
        params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                 UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_FAILOVER;
        params.err_handler.cb  = err_handler_cb;
        params.err_handler.arg = &sender();
        return params;
    }
};

UCS_TEST_P(test_ucp_rma_sgl_failover, put, "KEEPALIVE_INTERVAL=0.1s",
           "RECOVERY_RETRIES=10", "GPU_NIC_ASSIGNMENT_MODE=off",
           "MULTI_LANE_MAX_RATIO=1000")
{
    const size_t guard = 64;
    const bool token   = get_variant_value(4);
    const int scenario = get_variant_value(5);
    const bool pending = (scenario == PENDING) || (scenario == FRAGMENTED);

    /* Stop within the first element or after posting several elements. */
    std::vector<size_t> sizes{4096, 0, 8192, 4096, 8192};
    if (scenario == PENDING) {
        sizes.assign(512, 4096);
    } else if (scenario == FRAGMENTED) {
        sizes = {2 * UCS_MBYTE, 4096};
    }

    sgl_ctx ctx;
    std::vector<sgl_ctx> others((scenario == POSTED) ? 2 : 0);
    init_sgl_ctx(ctx, sizes, {}, {}, {}, guard);
    for (auto &other : others) {
        init_sgl_ctx(other, 2, 4096);
    }

    auto *ep              = sender().ep();
    auto generation       = ep->ext->lane_generation;
    ucp_lane_index_t lane = UCP_NULL_LANE;

    auto recovered = [ep, &generation]() {
        return (ep->ext->lane_generation != generation) &&
               !ucp_ep_get_failed_lanes(ep) &&
               (ucp_ep_recovery_arg(ep) == nullptr);
    };

    /* Use the same endpoint and keys before, during and after recovery. */
    enum { WARMUP, INJECT, REUSE };
    for (auto phase : {WARMUP, INJECT, REUSE}) {
        auto expected = prepare_buffers(ctx, guard, phase * sizes.size());

        if (phase == INJECT) {
            if (lane == UCP_NULL_LANE) {
                UCS_TEST_SKIP_R("SGL PUT needs two usable RMA memory domains");
            }
            auto *uct_ep = ucp_ep_get_lane(ep, lane);
            ASSERT_UCS_OK(uct_ep_invalidate(uct_ep, nullptr));
        }

        /* Exercise automatic registration on partial sends and user
         * registrations on fully posted requests. */
        const bool use_memhs = !pending;
        auto request         = post_sgl(ctx, use_memhs, true);
        ASSERT_TRUE(UCS_PTR_IS_PTR(request));
        auto *req = static_cast<ucp_request_t*>(request) - 1;
        std::vector<ucp_request_t*> reqs{req};
        if (phase == INJECT) {
            for (auto &other : others) {
                auto extra = post_sgl(other, true, true);
                ASSERT_TRUE(UCS_PTR_IS_PTR(extra));
                reqs.push_back(static_cast<ucp_request_t*>(extra) - 1);
            }
        }

        const auto &iter = req->send.state.dt_iter;
        auto *proto      = req->send.proto_config;
        ASSERT_STREQ(protocol(), proto->proto->name);
        EXPECT_EQ(src_mem_type(), iter.mem_info.type);

        if (phase == WARMUP) {
            auto *priv = static_cast<const ucp_proto_multi_priv_t*>(
                    proto->priv);
            if (ucs_popcount(priv->reg_md_map) > 1) {
                lane = priv->lanes[0].super.lane;
            }
        } else if ((phase == INJECT) && pending) {
            EXPECT_LT(iter.offset, iter.length);
            EXPECT_EQ(scenario == FRAGMENTED, iter.offset == 0);
            EXPECT_TRUE((iter.offset > 0) || (iter.type.sgl.frag_offset > 0));
        } else if (phase == INJECT) {
            if ((scenario == FORCE_CLOSE) && !token) {
                queue_restart({req});
            } else if ((scenario == FORCE_CLOSE) || !token) {
                /* Close before the token arrives or flush after removal. */
                auto failed = [ep]() { return ucp_ep_get_failed_lanes(ep); };
                wait_for_cond(failed, [this]() { sender().progress(); });
                ASSERT_TRUE(failed());
            }

            if (scenario == FORCE_CLOSE) {
                ASSERT_UCS_OK(request_wait(ep_close_nbx(
                        sender().revoke_ep(), UCP_EP_CLOSE_FLAG_FORCE)));
                scoped_log_handler errors(wrap_errors_logger);
                EXPECT_EQ(UCS_ERR_CANCELED, request_wait(request));
                EXPECT_EQ(UCS_ERR_CANCELED, ctx.cb_status);
                return;
            }
        }

        /* A flush started before lane removal must also wait for replay. */
        auto flush = sender().flush_ep_nb();
        if ((phase == INJECT) && (scenario == POSTED) && token) {
            /* Fail the restored lane with all three replays in flight. */
            queue_restart(reqs, recovered);
            ASSERT_TRUE(recovered());
            for (auto *r : reqs) {
                ASSERT_FALSE(ucp_request_is_completed(r + 1));
                EXPECT_EQ(UCS_ERR_CANCELED, r->send.state.uct_comp.status);
            }
            sender().progress();
            for (auto *r : reqs) {
                ASSERT_FALSE(ucp_request_is_completed(r + 1));
                EXPECT_UCS_OK(r->send.state.uct_comp.status);
                EXPECT_GT(r->send.state.uct_comp.count, 0u);
            }
            EXPECT_TRUE(UCS_PTR_IS_PTR(flush) && !is_request_completed(flush));
            generation   = ep->ext->lane_generation;
            auto *uct_ep = ucp_ep_get_lane(ep, lane);
            ASSERT_NE(nullptr, uct_ep);
            ASSERT_UCS_OK(uct_ep_invalidate(uct_ep, nullptr));
        }
        ASSERT_UCS_OK(request_wait(flush));
        if (phase == INJECT) {
            for (const auto &other : others) {
                EXPECT_UCS_OK(other.cb_status);
                check_buffers(other);
            }
        }
        for (size_t i = 0; i < sizes.size(); ++i) {
            const auto &buf = expected[i];
            EXPECT_TRUE(mem_buffer::compare(buf.data(), ctx.dst[i].ptr(),
                                            buf.size(), dst_mem_type())) << i;
        }
        for (auto *r : reqs) {
            ASSERT_UCS_OK(request_wait(r + 1));
        }
        ASSERT_UCS_OK(ctx.cb_status);
        EXPECT_EQ(0u, sender().get_err_num());
        if (phase == INJECT) {
            wait_for_cond(recovered, [this]() { short_progress_loop(); });
            ASSERT_TRUE(recovered());
            ASSERT_NE(nullptr, ucp_ep_get_lane(ep, lane));
            ASSERT_UCS_OK(request_wait(sender().flush_ep_nb()));
        }
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_sgl_failover, rcx, "rc_x")

/* Tests which verify the transferred data run for every combination of source
 * and destination memory types, with and without the offload protocols */
class test_ucp_rma_sgl_data : public test_ucp_rma_sgl {
public:
    static void get_dst_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_memtypes(variants, test_ucp_rma_sgl::get_test_variants,
                             SGL_MEM_TYPES_MASK);
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_values(variants, get_dst_variants, 0);
        add_variant_values(variants, get_dst_variants, 1, "no_offload");
    }

    test_ucp_rma_sgl_data() {
        if (get_variant_value(4)) {
            modify_config("PROTOS", "^put/sgl/offload,get/sgl/offload");
            if ((op() == SGL_OP_GET) && UCP_MEM_IS_HOST(src_mem_type()) &&
                UCP_MEM_IS_HOST(dst_mem_type())) {
                m_expected_proto = "get/sgl/offload_sw";
            }
        }
    }

    virtual ucs_memory_type_t dst_mem_type() const override {
        return static_cast<ucs_memory_type_t>(get_variant_value(3));
    }

protected:
    void use_emulation() {
        m_require_zcopy_lane = false;
        m_expected_proto     = nullptr;
    }

    virtual void check_posted_request(ucs_status_ptr_t sptr) override {
        if (m_expected_proto == nullptr) {
            return;
        }

        if (!UCS_PTR_IS_PTR(sptr)) {
            ASSERT_UCS_OK(UCS_PTR_STATUS(sptr));
            return;
        }

        const ucp_request_t *req = (const ucp_request_t*)sptr - 1;
        EXPECT_STREQ(m_expected_proto, req->send.proto_config->proto->name);
    }

    const char *m_expected_proto = nullptr;
};

UCS_TEST_P(test_ucp_rma_sgl_data, various_counts) {
    static const size_t counts[] = {1, 2, 4, 10, 1024};
    for (size_t count : counts) {
        test_sgl(count, 2 * UCS_KBYTE);
        if (HasFailure() || (num_errors() > 0)) {
            break;
        }
    }

    if (!RUNNING_ON_VALGRIND && !HasFailure() && (num_errors() == 0)) {
        test_sgl(1000, 2 * UCS_KBYTE);
        if (!HasFailure() && (num_errors() == 0)) {
            test_sgl(4096, 2 * UCS_KBYTE);
        }
    }
}

UCS_TEST_P(test_ucp_rma_sgl_data, various_sizes) {
    static const size_t buf_sizes[] = {1, 256, UCS_KBYTE, 4 * UCS_KBYTE};
    for (size_t buf_size : buf_sizes) {
        test_sgl(4, buf_size);
        if (HasFailure() || (num_errors() > 0)) {
            break;
        }
    }
}

UCS_TEST_P(test_ucp_rma_sgl_data, various_lengths) {
    test_sgl({64, 256, UCS_KBYTE, 4 * UCS_KBYTE, 512});
}

UCS_TEST_P(test_ucp_rma_sgl_data, various_lengths_no_inline_resp) {
    cleanup();
    modify_config("IB_TX_INLINE_RESP", "0", SETENV_IF_NOT_EXIST);
    test_ucp_rma::init();
    test_sgl({64, 256, UCS_KBYTE, 4 * UCS_KBYTE, 512});
}

UCS_TEST_P(test_ucp_rma_sgl_data, with_callback) {
    test_sgl(10, UCS_KBYTE, true, true);
}

UCS_TEST_P(test_ucp_rma_sgl_data, no_memhs) {
    test_sgl(4, 2 * UCS_KBYTE, false);
}

UCS_TEST_P(test_ucp_rma_sgl_data, no_remote_count) {
    test_sgl(4, 2 * UCS_KBYTE, true, false, false);
}

UCS_TEST_P(test_ucp_rma_sgl_data, emulation, UCP_SGL_EMULATION_PROTOS) {
    use_emulation();
    test_sgl({64, 256, UCS_KBYTE, 4 * UCS_KBYTE, 512});
}

UCS_TEST_P(test_ucp_rma_sgl_data, emulation_with_callback,
           UCP_SGL_EMULATION_PROTOS) {
    use_emulation();
    test_sgl(10, UCS_KBYTE, true, true);
}

UCS_TEST_P(test_ucp_rma_sgl_data, emulation_no_memhs,
           UCP_SGL_EMULATION_PROTOS) {
    use_emulation();
    test_sgl(4, 2 * UCS_KBYTE, false);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, emulation_fragmented,
                     RUNNING_ON_VALGRIND, UCP_SGL_EMULATION_PROTOS) {
    use_emulation();
    test_sgl(4, 256 * UCS_KBYTE);
}

UCS_TEST_P(test_ucp_rma_sgl_data, split_between_lanes) {
    test_sgl_split(16, 64 * UCS_KBYTE);
}

UCS_TEST_P(test_ucp_rma_sgl_data, split_single_element) {
    test_sgl_split(1, UCS_MBYTE);
}

/* An element count which is not a multiple of the lane count makes a lane
   payload end in the middle of an element */
UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, split_uneven_elements,
                     RUNNING_ON_VALGRIND) {
    static const char *rail_counts[] = {"2", "4"};
    for (const char *rails : rail_counts) {
        cleanup();
        modify_config("MAX_RMA_RAILS", rails);
        test_ucp_rma::init();
        test_sgl_split(3, UCS_MBYTE);
        test_sgl_split(5, UCS_MBYTE);
        if (HasFailure() || (num_errors() > 0)) {
            break;
        }
    }
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, multi_rail,
                     RUNNING_ON_VALGRIND) {
    static const char *rail_counts[] = {"1", "4", "6", "8"};
    for (const char *rails : rail_counts) {
        cleanup();
        modify_config("MAX_RMA_RAILS", rails);
        test_ucp_rma::init();
        test_sgl(100, 2 * UCS_KBYTE);
        test_sgl(1, UCS_MBYTE);
        if (HasFailure() || (num_errors() > 0)) {
            break;
        }
    }
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, fragmented_elements,
                     RUNNING_ON_VALGRIND) {
    cleanup();
    modify_config("RMA_ZCOPY_MAX_SEG_SIZE", "256");
    test_ucp_rma::init();
    test_sgl({255, 256, 257, 1024, 64});
}

/* Elements which are shorter than the minimal fragment of a lane */
UCS_TEST_P(test_ucp_rma_sgl_data, short_elements) {
    test_sgl({1, 2, 4 * UCS_KBYTE, 4 * UCS_KBYTE, 3, 8 * UCS_KBYTE, 100, 7,
              4 * UCS_KBYTE, 4 * UCS_KBYTE, 1});
    test_sgl({1, 2, 3, 4});
    test_sgl({4 * UCS_KBYTE, 5, 4 * UCS_KBYTE});
    test_sgl({4 * UCS_KBYTE, 4 * UCS_KBYTE, 4 * UCS_KBYTE, 9});
    test_sgl({0, 7, 0, 4 * UCS_KBYTE, 4 * UCS_KBYTE, 0});
    test_sgl({64, 65, 4 * UCS_KBYTE, 64}, false);
    test_sgl({1, 4 * UCS_KBYTE, 4 * UCS_KBYTE, 2}, true, true);
}

/* Fragments of long elements which are shorter than the minimal fragment of a
   lane */
UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, short_fragments,
                     RUNNING_ON_VALGRIND) {
    cleanup();
    modify_config("RMA_ZCOPY_MAX_SEG_SIZE", "256");
    test_ucp_rma::init();
    test_sgl({1, 300, 4096, 64, 700, 2, 257, 66, 513, 4096});
    test_sgl({300, 300, 300, 300});
    test_sgl({65, 66, 67, 68, 69, 70});
}

UCS_TEST_P(test_ucp_rma_sgl_data, strided) {
    test_sgl_strided({256}, {8}, {512});
    test_sgl_strided({128, 256, 64}, {4, 8, 16}, {256, 512, 128});
    test_sgl_strided({256, 256, 256, 256}, {1, 2, 16, 64}, {0, 512, 512, 512});
    test_sgl_strided({1, 64, UCS_KBYTE}, {4, 4, 4}, {2, 128, 2 * UCS_KBYTE});
    test_sgl_strided({256}, {8}, {256});
    test_sgl_strided({128, 2 * UCS_KBYTE, 64}, {4, 1, 8}, {256, 0, 512});
    test_sgl_strided({256}, {4}, {512}, false);
    test_sgl_strided({256}, {8}, {512}, true, true);
}

/* Contiguous local blocks, alone and mixed with strided and single blocks */
UCS_TEST_P(test_ucp_rma_sgl_data, strided_contig_blocks) {
    test_sgl_strided({64}, {4096}, {64});
    test_sgl_strided({64, 128, 256}, {4096, 4, 16}, {64, 256, 256});
    test_sgl_strided({128, 64, 512}, {4, 2048, 1}, {256, 64, 0});
}

/* More blocks than the send queues of all lanes can hold */
UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data,
                     strided_contig_blocks_posted_at_once,
                     RUNNING_ON_VALGRIND) {
    test_sgl_contig_blocks({256}, {64 * UCS_KBYTE});
    test_sgl_contig_blocks({256, 512}, {32 * UCS_KBYTE, 16 * UCS_KBYTE});
}

UCS_TEST_P(test_ucp_rma_sgl_data, strided_empty) {
    test_sgl_strided({0, 64, 128, 256}, {1, 0, 4, 1}, {0, 128, 256, 0});
    test_sgl_strided({64, 128, 0}, {0, 4, 1}, {64, 512, 0});
    test_sgl_strided({0, 64}, {1, 4}, {0, 128}, false);
    test_sgl_strided({0, 64}, {4, 4}, {UCS_GBYTE, 128});
    test_sgl_strided({0, 64}, {4, 4}, {UCS_GBYTE, 128}, false);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, strided_large,
                     RUNNING_ON_VALGRIND) {
    test_sgl_strided({64}, {4}, {128 * UCS_KBYTE});
    test_sgl_strided({128 * UCS_KBYTE}, {2}, {256 * UCS_KBYTE});
}

/* Elements with more blocks than a batch, so that batches and lane payloads end
   in the middle of an element */
UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, strided_batches,
                     RUNNING_ON_VALGRIND) {
    static const char *rail_counts[] = {"1", "2", "4"};
    for (const char *rails : rail_counts) {
        cleanup();
        modify_config("MAX_RMA_RAILS", rails);
        test_ucp_rma::init();
        test_sgl_strided({512}, {1000}, {1024});
        test_sgl_strided({64, 512, 100}, {300, 129, 3}, {128, 1024, 300});
        test_sgl_strided({4 * UCS_KBYTE}, {300}, {8 * UCS_KBYTE});
        test_sgl_strided({64}, {4096}, {64});
        if (HasFailure() || (num_errors() > 0)) {
            break;
        }
    }
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, strided_fragmented,
                     RUNNING_ON_VALGRIND) {
    cleanup();
    modify_config("RMA_ZCOPY_MAX_SEG_SIZE", "256");
    test_ucp_rma::init();
    test_sgl_strided({1024, 64, 512, 300}, {1, 4, 3, 1}, {0, 192, 1024, 0});
    test_sgl_strided({300, 257}, {4, 3}, {512, 300});
}

UCS_TEST_P(test_ucp_rma_sgl_data, strided_emulation, UCP_SGL_EMULATION_PROTOS) {
    use_emulation();
    test_sgl_strided({128, 256, 64}, {4, 8, 16}, {256, 512, 128});
    test_sgl_strided({0, 64, 128}, {1, 4, 1}, {0, 128, 0});
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl_data, strided_emulation_fragmented,
                     RUNNING_ON_VALGRIND, UCP_SGL_EMULATION_PROTOS) {
    use_emulation();
    test_sgl_strided({64 * UCS_KBYTE}, {4}, {128 * UCS_KBYTE});
}

UCS_TEST_P(test_ucp_rma_sgl, force_imm_cmpl) {
    static constexpr size_t NUM_ELEMS = 4;

    sgl_ctx ctx;
    init_sgl_ctx(ctx, NUM_ELEMS, UCS_KBYTE);
    expect_sgl_status_ctx(
            ctx, LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            REMOTE_MASK_DEFAULT, NUM_ELEMS, UCS_ERR_NO_RESOURCE,
            UCP_OP_ATTR_FLAG_FORCE_IMM_CMPL);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, invalid_remote_addr,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT, REMOTE_MASK_DEFAULT,
                             0x1234, UCP_RKEY_INVALID);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, invalid_rkey,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                 REMOTE_MASK_DEFAULT, 2,
                                 UCP_REMOTE_ADDR_INVALID, ctx.rkeys[0]);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_remote_field,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT, REMOTE_MASK_DEFAULT,
                             UCP_REMOTE_ADDR_INVALID, UCP_RKEY_INVALID,
                             UCP_OP_ATTR_FIELD_REMOTE);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_remote_datatype_field,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT, REMOTE_MASK_DEFAULT,
                             UCP_REMOTE_ADDR_INVALID, UCP_RKEY_INVALID,
                             UCP_OP_ATTR_FIELD_REMOTE_DATATYPE);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, invalid_remote_datatype,
                     !ENABLE_PARAMS_CHECK) {
    static constexpr size_t NUM_ELEMS = 2;

    sgl_ctx ctx;
    init_sgl_ctx(ctx, NUM_ELEMS, 64);

    ucp_dt_local_sgl_t local   = make_local_sgl(ctx, LOCAL_MASK_DEFAULT);
    ucp_dt_remote_sgl_t remote = make_remote_sgl(ctx, REMOTE_MASK_DEFAULT);
    ucp_request_param_t param  = make_sgl_param(&remote, NUM_ELEMS);
    param.remote_datatype      = ucp_dt_make_contig(1);

    scoped_log_handler wrap_err(wrap_errors_logger);
    ucs_status_ptr_t sptr = sgl_op_nbx(&local, NUM_ELEMS,
                                       UCP_REMOTE_ADDR_INVALID,
                                       UCP_RKEY_INVALID, &param);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, UCS_PTR_STATUS(sptr));
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, null_remote,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT, REMOTE_MASK_DEFAULT,
                             UCP_REMOTE_ADDR_INVALID, UCP_RKEY_INVALID,
                             0, true);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_local_buffers,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(UCP_DT_LOCAL_SGL_FIELD_LENGTHS,
                             REMOTE_MASK_DEFAULT);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_local_lengths,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(UCP_DT_LOCAL_SGL_FIELD_BUFFERS,
                             REMOTE_MASK_DEFAULT);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_remote_addrs,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT,
                             UCP_DT_REMOTE_SGL_FIELD_LENGTHS |
                             UCP_DT_REMOTE_SGL_FIELD_RKEYS);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_remote_rkeys,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT,
                             UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
                             UCP_DT_REMOTE_SGL_FIELD_LENGTHS);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, missing_remote_lengths,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT,
                             UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS |
                             UCP_DT_REMOTE_SGL_FIELD_RKEYS);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, count_mismatch,
                     !ENABLE_PARAMS_CHECK) {
    expect_sgl_invalid_param(LOCAL_MASK_DEFAULT, REMOTE_MASK_DEFAULT,
                             UCP_REMOTE_ADDR_INVALID, UCP_RKEY_INVALID,
                             0, false, 4, 3);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, mixed_mem_types,
                     !ENABLE_PARAMS_CHECK ||
                             !mem_buffer::is_mem_type_supported(
                                     UCS_MEMORY_TYPE_CUDA)) {
    sgl_ctx ctx;
    init_sgl_ctx_mixed_mem_types(ctx);
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                 REMOTE_MASK_DEFAULT, 2);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, memhs_null_memh,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);
    ctx.memhs[1] = NULL;
    expect_sgl_invalid_param_ctx(
            ctx, LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            REMOTE_MASK_DEFAULT, 2);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, memhs_buffer_out_of_range,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);
    ctx.buffers[1] = reinterpret_cast<void*>(0xdeadbeefUL);
    expect_sgl_invalid_param_ctx(
            ctx, LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            REMOTE_MASK_DEFAULT, 2);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, memhs_inconsistent_mem_info,
                     !ENABLE_PARAMS_CHECK ||
                             !mem_buffer::is_mem_type_supported(
                                     UCS_MEMORY_TYPE_CUDA)) {
    sgl_ctx ctx;
    init_sgl_ctx_mixed_mem_types(ctx);
    expect_sgl_invalid_param_ctx(
            ctx, LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            REMOTE_MASK_DEFAULT, 2);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, rkeys_null,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);
    ctx.rkeys[1] = NULL;
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                 REMOTE_MASK_DEFAULT, 2);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, rkeys_mismatched_cfg,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);

    /* Give rkeys[1] a configuration which differs from the one of rkeys[0] in
     * the unreachable MD map, not only in the endpoint configuration */
    ucp_worker_h worker                    = sender().worker();
    ucp_worker_cfg_index_t saved_cfg_index = ctx.rkeys[1]->cfg_index;
    const ucp_rkey_config_t *rkey_config   = ucp_rkey_config(worker,
                                                             ctx.rkeys[1]);
    ucp_rkey_config_key_t key              = rkey_config->key;
    ucp_worker_cfg_index_t cfg_index;

    key.unreachable_md_map ^= UCS_BIT(UCP_MAX_MDS - 1);
    ASSERT_UCS_OK(ucp_worker_rkey_config_get(worker, &key,
                                             rkey_config->lanes_distance,
                                             &cfg_index));
    ctx.rkeys[1]->cfg_index = cfg_index;
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                 REMOTE_MASK_DEFAULT, 2);
    ctx.rkeys[1]->cfg_index = saved_cfg_index;
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, single_elem_rkey_null,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 1, 64);
    ctx.rkeys[0] = NULL;
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                 REMOTE_MASK_DEFAULT, 1);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, null_local_arrays,
                     !ENABLE_PARAMS_CHECK) {
    static const uint64_t fields[] = {UCP_DT_LOCAL_SGL_FIELD_BUFFERS,
                                      UCP_DT_LOCAL_SGL_FIELD_LENGTHS,
                                      UCP_DT_LOCAL_SGL_FIELD_MEMHS};
    sgl_ctx ctx;

    init_sgl_ctx(ctx, 2, 64);
    for (uint64_t field : fields) {
        ctx.null_local_arrays = field;
        expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT | field,
                                     REMOTE_MASK_DEFAULT, 2);
    }
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, null_remote_arrays,
                     !ENABLE_PARAMS_CHECK) {
    static const uint64_t fields[] = {UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS,
                                      UCP_DT_REMOTE_SGL_FIELD_LENGTHS,
                                      UCP_DT_REMOTE_SGL_FIELD_RKEYS};
    sgl_ctx ctx;

    init_sgl_ctx(ctx, 2, 64);
    for (uint64_t field : fields) {
        ctx.null_remote_arrays = field;
        expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                     REMOTE_MASK_DEFAULT, 2);
    }
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, strided_counts_without_strides,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, {64}, {4}, {128});
    expect_sgl_invalid_param_ctx(
            ctx, LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_COUNTS,
            REMOTE_MASK_DEFAULT, 1);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, strided_remote_length_mismatch,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, {64}, {4}, {128});
    ctx.remote_lengths[0] = 64;
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_STRIDED, REMOTE_MASK_DEFAULT,
                                 1);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, strided_overlapping_blocks,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, {64}, {4}, {128});
    ctx.strides[0] = 32;
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_STRIDED, REMOTE_MASK_DEFAULT,
                                 1);
}

UCS_TEST_P(test_ucp_rma_sgl, remote_counts_strides_unsupported) {
    static const uint64_t fields[] = {UCP_DT_REMOTE_SGL_FIELD_COUNTS,
                                      UCP_DT_REMOTE_SGL_FIELD_STRIDES,
                                      UCP_DT_REMOTE_SGL_FIELD_COUNTS |
                                      UCP_DT_REMOTE_SGL_FIELD_STRIDES};
    sgl_ctx ctx;

    init_sgl_ctx(ctx, {64}, {4}, {128});
    ctx.remote_lengths = {128};
    ctx.remote_counts  = {2};
    ctx.remote_strides = {256};
    for (uint64_t field : fields) {
        expect_sgl_status_ctx(ctx, LOCAL_MASK_STRIDED,
                              REMOTE_MASK_DEFAULT | field, 1,
                              UCS_ERR_UNSUPPORTED);
    }
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, strided_memh_out_of_range,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, {64}, {4}, {128});
    ctx.strides[0] = UCS_GBYTE;
    expect_sgl_invalid_param_ctx(
            ctx, LOCAL_MASK_STRIDED | UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            REMOTE_MASK_DEFAULT, 1);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, remote_lengths_mismatch,
                     !ENABLE_PARAMS_CHECK) {
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);
    ctx.remote_lengths[1] = 32;
    expect_sgl_invalid_param_ctx(ctx, LOCAL_MASK_DEFAULT,
                                 REMOTE_MASK_DEFAULT, 2);
}

UCS_TEST_P(test_ucp_rma_sgl, zero_count) {
    test_sgl(0, 64, true, false, true, true);
}

UCS_TEST_SKIP_COND_P(test_ucp_rma_sgl, without_proto,
                     !ENABLE_PARAMS_CHECK, "PROTO_ENABLE=n")
{
    sgl_ctx ctx;
    init_sgl_ctx(ctx, 2, 64);
    expect_sgl_status_ctx(
            ctx, LOCAL_MASK_DEFAULT | UCP_DT_LOCAL_SGL_FIELD_MEMHS,
            REMOTE_MASK_DEFAULT, 2, UCS_ERR_UNSUPPORTED);
}

class test_ucp_rma_sgl_contig : public test_ucp_rma_sgl {
public:
    test_ucp_rma_sgl_contig() {
        const bool host = UCP_MEM_IS_HOST(src_mem_type());

        if (op() == SGL_OP_PUT) {
            modify_config("PROTOS", host ? "put/sgl/contig,put/offload/*" :
                                           "put/sgl/contig,put/rndv,rndv/*");
        } else {
            modify_config("PROTOS", host ?
                                    "get/sgl/contig,get/bcopy,get/zcopy" :
                                    "get/sgl/contig,get/rndv,rndv/*");
        }
    }

    virtual void init() override {
        if (!UCP_MEM_IS_HOST(src_mem_type()) &&
            mem_buffer::cuda_mem_is_gdr_capable()) {
            m_env.push_back(
                    new ucs::scoped_setenv("UCX_IB_GPU_DIRECT_RDMA", "n"));
        }

        test_ucp_rma_sgl::init();
        m_require_zcopy_lane = false;
    }

protected:
    virtual void check_posted_request(ucs_status_ptr_t sptr) override {
        if (!UCS_PTR_IS_PTR(sptr)) {
            ASSERT_UCS_OK(UCS_PTR_STATUS(sptr));
            return;
        }

        const ucp_request_t *req = (const ucp_request_t*)sptr - 1;
        EXPECT_STREQ((op() == SGL_OP_PUT) ? "put/sgl/contig" :
                                            "get/sgl/contig",
                     req->send.proto_config->proto->name);
    }
};

UCS_TEST_P(test_ucp_rma_sgl_contig, various_sizes) {
    test_sgl({64, 256, UCS_KBYTE, 4 * UCS_KBYTE, 512});
}

UCS_TEST_P(test_ucp_rma_sgl_contig, with_callback) {
    test_sgl(10, UCS_KBYTE, true, true);
}

UCS_TEST_P(test_ucp_rma_sgl_contig, strided) {
    test_sgl_strided({128, 256, 0, 64}, {4, 1, 1, 8}, {256, 0, 0, 128});
    test_sgl_strided({128, 256, 0, 64}, {4, 1, 1, 8}, {256, 0, 0, 128}, false);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_sgl, all, "all")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_sgl, tcp, "tcp")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_sgl_contig, ib, "ib")

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rma_sgl_data, all, "all")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_rma_sgl_data, tcp, "tcp")
