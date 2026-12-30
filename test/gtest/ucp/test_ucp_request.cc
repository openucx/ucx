/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021. ALL RIGHTS RESERVED.
 * Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <string.h>
#include "ucp_test.h"
#include <common/mem_buffer.h>
extern "C" {
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_request.inl>
#include <ucp/core/ucp_worker.h>
#include <ucp/proto/proto_am.h>
#include <ucp/proto/proto_common.h>
#include <ucp/rma/rma_rndv.h>
#include <ucp/rndv/proto_rndv.h>
#include <ucp/rndv/rndv.h>
#include <ucp/wireup/wireup_ep.h>
#include <uct/base/uct_component.h>
}


class test_ucp_request : public ucp_test {
public:
    virtual void init()
    {
        ucp_test::init();
        int mem_type_pair_index = get_variant_value() %
                                  mem_buffer::supported_mem_types().size();
        m_mem_type              =
                mem_buffer::supported_mem_types()[mem_type_pair_index];
        if (!is_mem_type_copy_supported(m_mem_type)) {
            UCS_TEST_SKIP_R("memory type cannot be copied");
        }

        sender().connect(&receiver(), get_ep_params());
    }

    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        int count = 0;
        add_variant(variants, UCP_FEATURE_TAG);

        for (auto mem_type : mem_buffer::supported_mem_types()) {
            std::string name = ucs_memory_type_names[mem_type];
            add_variant_with_value(variants, UCP_FEATURE_TAG, count, name);
            ++count;
        }
    }

    static const size_t msg_size = 4;

protected:
    ucs_memory_type_t m_mem_type;
};


UCS_TEST_P(test_ucp_request, test_request_query)
{
    ucp_request_param_t param = {};
    ucp_request_attr_t attr;
    ucp_worker_attr_t worker_attr;
    void *reqs[2];

    mem_buffer m_recv_mem_buf(msg_size, m_mem_type);
    mem_buffer m_send_mem_buf(msg_size, m_mem_type);

    param.op_attr_mask = UCP_OP_ATTR_FLAG_NO_IMM_CMPL;

    void *sreq = ucp_tag_send_nbx(sender().ep(), m_send_mem_buf.ptr(), msg_size,
                                  0, &param);
    ASSERT_TRUE(UCS_PTR_IS_PTR(sreq));
    reqs[0] = sreq;

    void *rreq = ucp_tag_recv_nbx(receiver().worker(), m_recv_mem_buf.ptr(),
                                  msg_size, 0, 0, &param);
    ASSERT_TRUE(UCS_PTR_IS_PTR(rreq));
    reqs[1] = rreq;

    while ((ucp_request_check_status(sreq) == UCS_INPROGRESS) ||
           (ucp_request_check_status(rreq) == UCS_INPROGRESS)) {
        progress();
    }

    worker_attr.field_mask = UCP_WORKER_ATTR_FIELD_MAX_INFO_STRING;
    ucp_worker_query(receiver().worker(), &worker_attr);

    char debug_string[worker_attr.max_debug_string];
    memset(&debug_string, 0, worker_attr.max_debug_string);

    attr.field_mask        = UCP_REQUEST_ATTR_FIELD_INFO_STRING      |
                             UCP_REQUEST_ATTR_FIELD_INFO_STRING_SIZE |
                             UCP_REQUEST_ATTR_FIELD_MEM_TYPE         |
                             UCP_REQUEST_ATTR_FIELD_STATUS;
    attr.debug_string      = debug_string;
    attr.debug_string_size = worker_attr.max_debug_string;

    for (int i = 0; i < 2; i++) {
        const char *req_type = (i == 0) ? "send" : "recv";
        ucp_request_query(UCS_STATUS_PTR(reqs[i]), &attr);
        UCS_TEST_MESSAGE << req_type << " req: " << attr.debug_string;
        std::string str(attr.debug_string);
        EXPECT_GT(str.size(), 0);
        EXPECT_NE(str.find(req_type), std::string::npos);
        EXPECT_NE(str.find(ucs_memory_type_names[m_mem_type]),
                  std::string::npos);
        ASSERT_EQ(attr.status, UCS_OK);
        ASSERT_EQ(attr.mem_type, m_mem_type);

        ucp_request_free(reqs[i]);
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_request, all, "all")

class test_proto_reset : public ucp_test {
public:
    typedef enum {
        TAG,
        RMA_GET,
        RMA_PUT,
        STREAM,
        AM
    } operation_t;

    test_proto_reset() : m_completed(false), m_am_cb_cnt(0)
    {
    }

    virtual void init() override
    {
        if (!m_ucp_config->ctx.proto_enable) {
            UCS_TEST_SKIP_R("reset is not supported for proto v1");
        }

        if (is_self()) {
            UCS_TEST_SKIP_R("self transport has no pending queue");
        }

        ucp_test::init();
        modify_config("TCP_SNDBUF", "8K", IGNORE_IF_NOT_EXIST);
        modify_config("IB_TX_QUEUE_LEN", "65", IGNORE_IF_NOT_EXIST);
        modify_config("MM_FIFO_SIZE", "64", IGNORE_IF_NOT_EXIST);
        create_entity(true);
        create_entity();

        sender().connect(&receiver(), get_ep_params());
        receiver().connect(&sender(), get_ep_params());
    }

    virtual void cleanup() override
    {
        m_rkeys.clear();
        m_rbufs.clear();
        ucp_test::cleanup();
    }

    void get_stream_data(mapped_buffer &rbuf)
    {
        size_t roffset            = 0;
        ucp_request_param_t param = {0};
        constexpr double timeout  = 10;
        const ucs_time_t deadline = ucs::get_deadline(timeout);
        size_t length;
        ucs_status_ptr_t request;
        ucs_status_t status;

        param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
        param.datatype     = ucp_dt_make_contig(1);

        do {
            progress();
            request = ucp_stream_recv_nbx(receiver().ep(),
                                          (uint8_t*)rbuf.ptr() + roffset,
                                          rbuf.size() - roffset, &length,
                                          &param);
            ASSERT_FALSE(UCS_PTR_IS_ERR(request));

            if (UCS_PTR_IS_PTR(request)) {
                do {
                    progress();
                    status = ucp_stream_recv_request_test(request, &length);

                } while ((status == UCS_INPROGRESS) &&
                         (ucs_get_time() < deadline));
                ASSERT_UCS_OK(status);
                ucp_request_free(request);
            }

            roffset += length;
        } while (roffset < rbuf.size());
    }

    static ucs_status_t
    am_data_cb(void *arg, const void *header, size_t header_length, void *data,
               size_t length, const ucp_am_recv_param_t *param)
    {
        test_proto_reset *self = (test_proto_reset*)arg;

        ucs_assert(length == self->m_rbufs[self->m_am_cb_cnt]->size());
        memcpy(self->m_rbufs[self->m_am_cb_cnt]->ptr(), data, length);
        self->m_am_cb_cnt++;
        return UCS_OK;
    }

    void *send_am(std::vector<uint8_t> &sbuf)
    {
        ucp_request_param_t req_param = {0};
        static unsigned am_id         = 1;
        ucp_am_handler_param_t param;
        void *sreq;

        param.field_mask = UCP_AM_HANDLER_PARAM_FIELD_ID |
                           UCP_AM_HANDLER_PARAM_FIELD_CB |
                           UCP_AM_HANDLER_PARAM_FIELD_ARG;
        param.id         = am_id;
        param.cb         = am_data_cb;
        param.arg        = this;

        ucs_status_t status;
        status = ucp_worker_set_am_recv_handler(receiver().worker(), &param);
        ASSERT_UCS_OK(status);

        sreq = ucp_am_send_nbx(sender().ep(), am_id, NULL, 0, sbuf.data(),
                               sbuf.size(), &req_param);
        am_id++;
        return sreq;
    }

    static void flushed_cb(ucp_request_t *request)
    {
        test_proto_reset *self = static_cast<test_proto_reset*>(
                request->user_data);

        self->m_completed = true;
        ucp_request_complete_send(request, request->status);
    }

    static void purge_enqueue_cb(uct_pending_req_t *uct_req, void *arg)
    {
        ucp_request_t *req = ucs_container_of(uct_req, ucp_request_t, send.uct);
        test_proto_reset *self;

        self = static_cast<test_proto_reset*>(arg);
        self->m_pending.push_back(req);
    }

    void restart(ucp_ep_h ep)
    {
        ucp_request_param_t param;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_USER_DATA |
                             UCP_OP_ATTR_FIELD_CALLBACK,
        param.user_data    = this;
        param.cb.send      = (ucp_send_nbx_callback_t)ucs_empty_function;

        ucp_ep_purge_lanes(ep, purge_enqueue_cb, this);
        void *request = ucp_ep_flush_lanes_internal(ep, 0, &param, NULL,
                                                    flushed_cb, "ep_restart",
                                                    UCT_FLUSH_FLAG_LOCAL,
                                                    (ucp_lane_map_t)-1);

        ASSERT_FALSE(UCS_PTR_IS_ERR(request));
        if (request != NULL) {
            wait_for_value(&m_completed, true);
            ASSERT_TRUE(m_completed);
            ucp_request_release(request);
        }

        unsigned restart_count = 0;

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        for (auto &req : m_pending) {
            ucp_proto_request_restart(req);
            restart_count++;
        }
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);

        EXPECT_GT(restart_count, 0);
    }

    void send_nb(std::vector<uint8_t> &sbuf, mapped_buffer *rbuf,
                 operation_t op, bool sync, std::vector<void*> &reqs)
    {
        ucp_request_param_t param = {0};
        void *rreq                = NULL;
        void *sreq                = NULL;
        ucs::fill_random(sbuf);

        switch (op) {
        case TAG:
            param.op_attr_mask = UCP_OP_ATTR_FLAG_NO_IMM_CMPL;
            sreq               = (sync ? ucp_tag_send_sync_nbx :
                                                       ucp_tag_send_nbx)(sender().ep(), sbuf.data(),
                                                           sbuf.size(), 0, &param);
            rreq = ucp_tag_recv_nbx(receiver().worker(), rbuf->ptr(),
                                    rbuf->size(), 0, 0, &param);
            ASSERT_FALSE(UCS_PTR_IS_ERR(rreq));
            break;
        case RMA_GET:
            param.op_attr_mask = UCP_OP_ATTR_FLAG_NO_IMM_CMPL;
            m_rkeys.push_back(rbuf->rkey(sender()));
            sreq = ucp_get_nbx(sender().ep(), sbuf.data(), sbuf.size(),
                               (uint64_t)rbuf->ptr(), m_rkeys.back(), &param);
            break;
        case RMA_PUT:
            m_rkeys.push_back(rbuf->rkey(sender()));
            sreq = ucp_put_nbx(sender().ep(), sbuf.data(), sbuf.size(),
                               (uint64_t)rbuf->ptr(), m_rkeys.back(), &param);
            break;
        case STREAM:
            param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
            param.datatype     = ucp_dt_make_contig(1);
            sreq = ucp_stream_send_nbx(sender().ep(), sbuf.data(), sbuf.size(),
                                       &param);
            break;
        case AM:
            sreq = send_am(sbuf);
            break;
        }

        ASSERT_FALSE(UCS_PTR_IS_ERR(sreq));
        reqs.push_back(sreq);
        reqs.push_back(rreq);
    }

    void wait_reqs(operation_t op, std::vector<void*> &reqs)
    {
        size_t reqs_count = reqs.size() / 2;

        if (op == STREAM) {
            for (unsigned i = 0; i < reqs_count; ++i) {
                get_stream_data(*m_rbufs[i].get());
            }
        } else if (op == AM) {
            wait_for_value(&m_am_cb_cnt, reqs_count);
            ASSERT_EQ(m_am_cb_cnt, reqs_count);
        }

        requests_wait(reqs);
    }

    void send_requests(unsigned reqs_count, std::vector<void*> &reqs,
                       operation_t op, bool sync)
    {
        reqs.clear();
        m_am_cb_cnt = 0;

        for (int i = 0; i < reqs_count; ++i) {
            send_nb(m_sbufs[i], m_rbufs[i].get(), op, sync, reqs);
        }
    }

    virtual void wait_and_restart(const std::vector<void*> &reqs)
    {
        wait_any(reqs, [this](const void *ureq) {
            const ucp_request_t *req = get_request(ureq, true);
            if (req == NULL) {
                return false;
            }

            return is_request_in_the_middle(req);
        });

        restart(sender().ep());
    }

    typedef std::function<bool(const void*)> predicate_t;

    void wait_any(const std::vector<void*> &reqs, const predicate_t &predicate)
    {
        const double timeout      = 10;
        const ucs_time_t deadline = ucs::get_deadline(timeout);

        while (ucs_get_time() < deadline) {
            for (auto &req : reqs) {
                if (predicate(req)) {
                    return;
                }
            }

            progress();
        }

        ASSERT_LT(ucs_get_time(), deadline);
    }

    void reset_protocol(operation_t op, bool sync = false,
                        unsigned reqs_count = 1000,
                        size_t msg_size = UCS_KBYTE * 70)
    {
        for (int i = 0; i < reqs_count; ++i) {
            mapped_buffer *rbuf = new mapped_buffer(msg_size, receiver());
            rbuf->memset(0);
            m_rbufs.push_back(std::unique_ptr<mapped_buffer>(rbuf));
            m_sbufs.push_back(std::vector<uint8_t>(msg_size));
        }

        /* Send a single message to complete wireup before sending actual
           data */
        std::vector<void*> reqs;
        send_requests(1, reqs, op, sync);
        wait_reqs(op, reqs);
        flush_workers();

        /* Send all messages */
        send_requests(reqs_count, reqs, op, sync);
        wait_and_restart(reqs);
        wait_reqs(op, reqs);
        flush_ep(sender());

        for (int i = 0; i < reqs_count; ++i) {
            auto rbuf = (uint8_t*)m_rbufs[i]->ptr();
            std::vector<uint8_t> rvec(rbuf, rbuf + m_rbufs[i]->size());
            EXPECT_EQ(m_sbufs[i], rvec);
        }
    }

    void skip_no_pending_rma()
    {
        const auto config = ucp_ep_config(sender().ep());
        static const std::vector<std::string> np_tls = {"cma", "knem", "xpmem",
                                                        "sysv", "posix"};

        for (ucp_lane_index_t i = 0; i < config->key.num_lanes; ++i) {
            const auto lane = config->key.rma_bw_lanes[i];
            if (lane == UCP_NULL_LANE) {
                break;
            }

            auto tl_name = ucp_ep_get_tl_rsc(sender().ep(), lane)->tl_name;
            if (std::find(np_tls.begin(), np_tls.end(), tl_name) !=
                np_tls.end()) {
                UCS_TEST_SKIP_R("RMA transport does not support pending queue");
            }
        }
    }

    unsigned count_tl_with_caps(uint64_t capability)
    {
        /* EPs with no RMA transport use single type protocol */
        const auto config  = ucp_ep_config(sender().ep());
        unsigned rma_count = 0;

        for (ucp_lane_index_t lane = 0; lane < config->key.num_lanes; ++lane) {
            if (ucp_ep_get_iface_attr(sender().ep(), lane)->cap.flags &
                capability) {
                rma_count++;
            }
        }

        return rma_count;
    }

    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants,
                               UCP_FEATURE_TAG | UCP_FEATURE_RMA |
                               UCP_FEATURE_STREAM | UCP_FEATURE_AM,
                               0, "");
    }

protected:
    bool is_request_in_the_middle(const ucp_request_t *req)
    {
        const ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;

        return !ucp_datatype_iter_is_begin(dt_iter) &&
               !ucp_datatype_iter_is_end(dt_iter);
    }

    const ucp_request_t *get_request(const void *ureq, bool is_send)
    {
        if (ureq == NULL) {
            return NULL;
        }

        ucp_request_t *req = (ucp_request_t*)ureq - 1;
        return (!!(req->flags & UCP_REQUEST_FLAG_PROTO_SEND) == is_send) ? req :
                                                                           NULL;
    }

    const ucp_request_t *get_rndv_request(const void *ureq);

    std::vector<std::vector<uint8_t>>           m_sbufs;
    std::vector<std::unique_ptr<mapped_buffer>> m_rbufs;
    std::vector<ucs::handle<ucp_rkey_h>>        m_rkeys;
    bool                                        m_completed;
    size_t                                      m_am_cb_cnt;
    std::vector<ucp_request_t *>                m_pending;
};

UCS_TEST_P(test_proto_reset, tag_eager_multi_bcopy, "ZCOPY_THRESH=inf",
           "RNDV_THRESH=inf")
{
    reset_protocol(TAG);
}

UCS_TEST_P(test_proto_reset, get_offload_bcopy, "ZCOPY_THRESH=inf",
           "RNDV_THRESH=inf")
{
    if (count_tl_with_caps(UCT_IFACE_FLAG_GET_BCOPY) == 0) {
        UCS_TEST_SKIP_R("no RMA transports found");
    }

    skip_no_pending_rma();
    reset_protocol(RMA_GET);
}

UCS_TEST_P(test_proto_reset, put_offload_bcopy, "ZCOPY_THRESH=inf",
           "RNDV_THRESH=inf", "RMA_ZCOPY_MAX_SEG_SIZE=1024")
{
    skip_no_pending_rma();
    reset_protocol(RMA_PUT);
}

UCS_TEST_P(test_proto_reset, stream_multi_bcopy, "ZCOPY_THRESH=inf",
           "RNDV_THRESH=inf")
{
    reset_protocol(STREAM);
}

UCS_TEST_P(test_proto_reset, rndv_am_bcopy, "ZCOPY_THRESH=inf", "RNDV_THRESH=0",
           "RNDV_SCHEME=am")
{
    reset_protocol(TAG);
}

UCS_TEST_P(test_proto_reset, eager_sync_multi_bcopy, "ZCOPY_THRESH=inf",
           "RNDV_THRESH=inf")
{
    reset_protocol(TAG, true);
}

UCS_TEST_P(test_proto_reset, am_eager_multi_bcopy, "ZCOPY_THRESH=inf",
           "RNDV_THRESH=inf")
{
    reset_protocol(AM);
}

UCS_TEST_P(test_proto_reset, tag_eager_multi_zcopy, "ZCOPY_THRESH=0",
           "RNDV_THRESH=inf")
{
    reset_protocol(TAG);
}

UCS_TEST_P(test_proto_reset, get_offload_zcopy, "ZCOPY_THRESH=0",
           "RNDV_THRESH=inf", "RMA_ZCOPY_MAX_SEG_SIZE=1024")
{
    if (count_tl_with_caps(UCT_IFACE_FLAG_GET_ZCOPY) == 0) {
        UCS_TEST_SKIP_R("no RMA transports found");
    }

    skip_no_pending_rma();
    reset_protocol(RMA_GET);
}

UCS_TEST_P(test_proto_reset, put_offload_zcopy, "ZCOPY_THRESH=0",
           "RNDV_THRESH=inf", "RMA_ZCOPY_MAX_SEG_SIZE=1024")
{
    skip_no_pending_rma();
    reset_protocol(RMA_PUT);
}

UCS_TEST_P(test_proto_reset, stream_multi_zcopy, "ZCOPY_THRESH=0",
           "RNDV_THRESH=inf")
{
    reset_protocol(STREAM);
}

UCS_TEST_P(test_proto_reset, rndv_am_zcopy, "ZCOPY_THRESH=0", "RNDV_THRESH=0",
           "RNDV_SCHEME=am")
{
    reset_protocol(TAG);
}

UCS_TEST_P(test_proto_reset, am_eager_multi_zcopy, "ZCOPY_THRESH=0",
           "RNDV_THRESH=inf")
{
    reset_protocol(AM);
}

UCS_TEST_P(test_proto_reset, rndv_put, "RNDV_THRESH=0", "RNDV_SCHEME=put_zcopy",
           "RMA_ZCOPY_MAX_SEG_SIZE=1024")
{
    skip_no_pending_rma();
    reset_protocol(TAG);
}

UCP_INSTANTIATE_TEST_CASE(test_proto_reset)

/* The following tests require ENABLE_DEBUG_DATA flag in order to access
 * req->recv.proto_rndv_request, which is only present with this flag. */
#if ENABLE_DEBUG_DATA
const ucp_request_t *test_proto_reset::get_rndv_request(const void *ureq)
{
    auto req = get_request(ureq, false);
    if ((req == NULL) || (req->recv.proto_rndv_request == NULL)) {
        return NULL;
    }

    return req->recv.proto_rndv_request;
}

class test_proto_reset_rndv_get : public test_proto_reset {
protected:
    void wait_and_restart(const std::vector<void*> &reqs) override
    {
        wait_any(reqs, [this](const void *ureq) {
            auto rndv_req = get_rndv_request(ureq);
            return (rndv_req != NULL) && is_request_in_the_middle(rndv_req);
        });

        restart(receiver().ep());
    }
};

UCS_TEST_P(test_proto_reset_rndv_get, rndv_get, "RNDV_THRESH=0",
           "RNDV_SCHEME=get_zcopy", "RMA_ZCOPY_MAX_SEG_SIZE=1024")
{
    if (count_tl_with_caps(UCT_IFACE_FLAG_GET_ZCOPY) == 0) {
        UCS_TEST_SKIP_R("no RMA transports found");
    }

    skip_no_pending_rma();
    reset_protocol(TAG);
}

UCP_INSTANTIATE_TEST_CASE(test_proto_reset_rndv_get)

class test_proto_reset_rkey_ptr : public test_proto_reset {
protected:
    void wait_and_restart(const std::vector<void*> &reqs) override
    {
        wait_any(reqs, [this](const void *ureq) {
            auto rndv_req = get_rndv_request(ureq);
            return (rndv_req != NULL) &&
                   (rndv_req->send.state.completed_size > 0);
        });

        ucs_queue_iter_t iter;
        ucp_request_t *req;

        ucs_queue_for_each_safe(req, iter, &receiver().worker()->rkey_ptr_reqs,
                                send.rndv.rkey_ptr.queue_elem) {
            m_pending.push_back(req);
        }

        restart(receiver().ep());
    }
};

UCS_TEST_P(test_proto_reset_rkey_ptr, rkey_ptr, "RNDV_THRESH=0",
           "RKEY_PTR_SEG_SIZE=1024")
{
    if (!has_resource(sender(), "xpmem")) {
        UCS_TEST_SKIP_R("xpmem must be present for rkey_ptr protocol");
    }

    reset_protocol(TAG, false, 1000, UCS_KBYTE * 20);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_proto_reset_rkey_ptr, shm_ib, "shm,ib")

/* This test is intended to check resetting request during ATP phase for
 * RNDV_PUT protocol.
 * We use uct hooks on some UCT level functions in order to simulate the
 * required scenario.
 * The request is paused after the first ATP was sent, and then get reset.
 * We need at least 2 lanes to send the data, in order for multiple ATP
 * messages to be sent. */
class test_proto_reset_atp : public test_proto_reset {
public:
    void cleanup() override
    {
        m_pending_reqs.clear();
        m_ops.clear();
        m_atp_count = 0;
        test_proto_reset::cleanup();
    }

private:
    void hook_uct_cbs()
    {
        ucp_ep_h ep                = sender().ep();
        ucp_lane_index_t num_lanes = ucp_ep_config(ep)->key.num_lanes;
        uct_ep_h uct_ep;
        uct_iface_ops_t *ops;

        for (ucp_lane_index_t lane = 0; lane < num_lanes; ++lane) {
            uct_ep                = ucp_ep_get_lane(ep, lane);
            m_ops[uct_ep]         = uct_ep->iface->ops;
            ops                   = &uct_ep->iface->ops;
            ops->ep_pending_add   = add_pending;
            ops->ep_pending_purge = purge_pending;
            ops->ep_am_short      = uct_am_short;
        }
    }

    void restore_uct_cbs()
    {
        ucp_ep_h ep                = sender().ep();
        ucp_lane_index_t num_lanes = ucp_ep_config(ep)->key.num_lanes;

        for (ucp_lane_index_t lane = 0; lane < num_lanes; ++lane) {
            uct_ep_h uct_ep    = ucp_ep_get_lane(ep, lane);
            uct_ep->iface->ops = m_ops[uct_ep];
        }
    }

    static ucs_status_t uct_am_short(uct_ep_h ep, uint8_t id, uint64_t header,
                                     const void *payload, unsigned length)
    {
        if ((id == UCP_AM_ID_RNDV_ATP) && (++m_atp_count == 2)) {
            return UCS_ERR_NO_RESOURCE;
        }

        return m_ops[ep].ep_am_short(ep, id, header, payload, length);
    }

    static ucs_status_t
    add_pending(uct_ep_h tl_ep, uct_pending_req_t *n, unsigned flag)
    {
        m_pending_reqs.push_back(n);
        return UCS_OK;
    }

    static void
    purge_pending(uct_ep_h ep, uct_pending_purge_callback_t cb, void *arg)
    {
        for (auto &req : m_pending_reqs) {
            cb(req, arg);
        }

        m_pending_reqs.clear();
    }

protected:
    void wait_and_restart(const std::vector<void*> &reqs) override
    {
        hook_uct_cbs();

        /* Wait until first ATP was sent */
        wait_any(reqs, [](const void *ureq) {
            if (ureq == NULL) {
                return false;
            }

            ucp_request_t *req = (ucp_request_t*)ureq - 1;
            return (req->flags & UCP_REQUEST_FLAG_PROTO_SEND) &&
                   (req->send.proto_stage ==
                    UCP_PROTO_RNDV_PUT_STAGE_FENCED_ATP);
        });


       /*
        * Restore the pending_add callbacks, as some transport need to be able
        * to add ep flush request to the pending queue. For instance RDNV put
        * and fence scheme will block ep_flush on SRD transport.
        *
        * Purge must be done with test callbacks first.
        */
        ucp_ep_purge_lanes(sender().ep(), purge_enqueue_cb, this);
        restore_uct_cbs();

        restart(sender().ep());
    }

    static unsigned m_atp_count;
    static std::vector<uct_pending_req_t*> m_pending_reqs;
    static std::map<uct_ep_h, uct_iface_ops> m_ops;
};

std::vector<uct_pending_req_t*> test_proto_reset_atp::m_pending_reqs;
std::map<uct_ep_h, uct_iface_ops> test_proto_reset_atp::m_ops;
unsigned test_proto_reset_atp::m_atp_count;

UCS_TEST_P(test_proto_reset_atp, rndv_put, "RNDV_THRESH=0",
           "RNDV_SCHEME=put_zcopy", "RMA_ZCOPY_MAX_SEG_SIZE=1024")
{
    if (count_tl_with_caps(UCT_IFACE_FLAG_PUT_ZCOPY) < 2) {
        UCS_TEST_SKIP_R("not enough RMA lanes were found");
    }

    reset_protocol(TAG, false, 1);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_proto_reset_atp, ib, "ib")
UCP_INSTANTIATE_TEST_CASE_TLS(test_proto_reset_atp, srd, "srd")

#endif

/* A rendezvous error ack does not select a protocol. When it is queued on the
 * AM lane, an endpoint error must release it without using a protocol
 * configuration. */
class test_ucp_rndv_err_ack : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_RMA);
    }

    void init() override
    {
        ucp_test::init();
        sender().connect(&receiver(), get_ep_params());
        receiver().connect(&sender(), get_ep_params());
        flush_workers();

        if (ucp_wireup_ep_test(ucp_ep_get_am_uct_ep(receiver().ep()))) {
            UCS_TEST_SKIP_R("wireup is not completed");
        }
    }

    void cleanup() override
    {
        restore_hooks();
        m_ack_reqs.clear();
        m_rkey_unpack_count = 0;
        ucp_test::cleanup();
    }

protected:
    static const size_t m_size = UCS_KBYTE;

    /* Pack a control header followed by the remote key of a sender buffer */
    void pack_ctrl_msg(size_t hdr_size, const mapped_buffer &rbuf,
                       std::vector<uint8_t> &msg)
    {
        const ucp_ep_config_t *ep_config = ucp_ep_config(receiver().ep());
        ucp_md_map_t md_map;
        size_t rkey_buffer_size;
        void *rkey_buffer;

        ASSERT_UCS_OK(ucp_rkey_pack(sender().ucph(), rbuf.memh(), &rkey_buffer,
                                    &rkey_buffer_size));
        msg.resize(hdr_size + rkey_buffer_size);
        memcpy(&msg[hdr_size], rkey_buffer, rkey_buffer_size);
        ucp_rkey_buffer_release(rkey_buffer);

        memcpy(&md_map, &msg[hdr_size], sizeof(md_map));
        if (!(md_map & ep_config->key.reachable_md_map &
              ~ep_config->rndv.proto_rndv_rkey_skip_mds)) {
            UCS_TEST_SKIP_R("no remote key to unpack");
        }
    }

    /* Receive a control message whose remote key fails to unpack, and
     * release the error ack it queues */
    void release_err_ack(uint8_t ack_id, const std::function<void()> &recv_ctrl)
    {
        ucp_request_t *req;

        UCS_ASYNC_BLOCK(&receiver().worker()->async);
        {
            scoped_log_handler slh(wrap_errors_logger);
            hook(receiver().ep(), ack_id);
            recv_ctrl();
            restore_hooks();
        }
        UCS_ASYNC_UNBLOCK(&receiver().worker()->async);

        EXPECT_GT(m_rkey_unpack_count, 0u);
        ASSERT_EQ(1u, m_ack_reqs.size());
        req = m_ack_reqs.front();
        m_ack_reqs.clear();
        ASSERT_FALSE(req->flags & UCP_REQUEST_FLAG_PROTO_SEND);

        UCS_ASYNC_BLOCK(&receiver().worker()->async);
        ucp_ep_err_pending_purge(&req->send.uct,
                                 UCS_STATUS_PTR(UCS_ERR_CANCELED));
        UCS_ASYNC_UNBLOCK(&receiver().worker()->async);
    }

private:
    void hook(ucp_ep_h ep, uint8_t ack_id)
    {
        ucp_context_h context = ep->worker->context;
        uct_component_h cmpt;

        m_ack_id    = ack_id;
        m_iface     = ucp_ep_get_am_uct_ep(ep)->iface;
        m_iface_ops = m_iface->ops;

        m_iface->ops.ep_am_short    = am_short;
        m_iface->ops.ep_am_bcopy    = am_bcopy;
        m_iface->ops.ep_pending_add = pending_add;

        for (ucp_rsc_index_t i = 0; i < context->num_cmpts; ++i) {
            cmpt                = context->tl_cmpts[i].cmpt;
            m_rkey_unpack[cmpt] = cmpt->rkey_unpack;
            cmpt->rkey_unpack   = rkey_unpack;
        }
    }

    void restore_hooks()
    {
        if (m_iface != NULL) {
            m_iface->ops = m_iface_ops;
            m_iface      = NULL;
        }

        for (auto &it : m_rkey_unpack) {
            it.first->rkey_unpack = it.second;
        }
        m_rkey_unpack.clear();
    }

    static ucs_status_t am_short(uct_ep_h ep, uint8_t id, uint64_t header,
                                 const void *payload, unsigned length)
    {
        if (id == m_ack_id) {
            return UCS_ERR_NO_RESOURCE;
        }

        return m_iface_ops.ep_am_short(ep, id, header, payload, length);
    }

    static ssize_t am_bcopy(uct_ep_h ep, uint8_t id,
                            uct_pack_callback_t pack_cb, void *arg,
                            unsigned flags)
    {
        if (id == m_ack_id) {
            return UCS_ERR_NO_RESOURCE;
        }

        return m_iface_ops.ep_am_bcopy(ep, id, pack_cb, arg, flags);
    }

    static ucs_status_t
    pending_add(uct_ep_h ep, uct_pending_req_t *uct_req, unsigned flags)
    {
        ucp_request_t *req = ucs_container_of(uct_req, ucp_request_t, send.uct);

        if ((uct_req->func == ucp_proto_progress_am_single) &&
            (req->send.proto.am_id == m_ack_id)) {
            m_ack_reqs.push_back(req);
            return UCS_OK;
        }

        return m_iface_ops.ep_pending_add(ep, uct_req, flags);
    }

    static ucs_status_t rkey_unpack(uct_component_t*, const void*,
                                    const uct_rkey_unpack_params_t*,
                                    uct_rkey_t*, void**)
    {
        ++m_rkey_unpack_count;
        return UCS_ERR_IO_ERROR;
    }

    static uint8_t m_ack_id;
    static uct_iface_h m_iface;
    static uct_iface_ops_t m_iface_ops;
    static std::map<uct_component_h, uct_component_rkey_unpack_func_t>
            m_rkey_unpack;
    static std::vector<ucp_request_t*> m_ack_reqs;
    static unsigned m_rkey_unpack_count;
};

uint8_t test_ucp_rndv_err_ack::m_ack_id;
uct_iface_h test_ucp_rndv_err_ack::m_iface = NULL;
uct_iface_ops_t test_ucp_rndv_err_ack::m_iface_ops;
std::map<uct_component_h, uct_component_rkey_unpack_func_t>
        test_ucp_rndv_err_ack::m_rkey_unpack;
std::vector<ucp_request_t*> test_ucp_rndv_err_ack::m_ack_reqs;
unsigned test_ucp_rndv_err_ack::m_rkey_unpack_count = 0;

UCS_TEST_SKIP_COND_P(test_ucp_rndv_err_ack, rtr_req_atp, !is_proto_enabled())
{
    mapped_buffer rbuf(m_size, sender());
    std::vector<uint8_t> sbuf(m_size);
    ucp_rndv_rtr_req_hdr_t *rtr_req;
    std::vector<uint8_t> msg;

    /* The sender asks the receiver to send its buffer */
    pack_ctrl_msg(sizeof(*rtr_req), rbuf, msg);
    rtr_req                = (ucp_rndv_rtr_req_hdr_t*)msg.data();
    rtr_req->super.sreq_id = UCS_PTR_MAP_KEY_INVALID;
    rtr_req->super.rreq_id = 1;
    rtr_req->super.address = (uintptr_t)rbuf.ptr();
    rtr_req->super.size    = m_size;
    rtr_req->super.offset  = 0;
    rtr_req->req.ep_id     = ucp_ep_local_id(receiver().ep());
    rtr_req->req.req_id    = UCS_PTR_MAP_KEY_INVALID;
    rtr_req->address       = (uintptr_t)sbuf.data();
    rtr_req->sys_dev       = UCS_SYS_DEVICE_ID_UNKNOWN;
    rtr_req->mem_type      = UCS_MEMORY_TYPE_HOST;

    release_err_ack(UCP_AM_ID_RNDV_ATP, [&]() {
        ucp_proto_rndv_handle_rtr(receiver().worker(), msg.data(), msg.size(),
                                  0);
    });
}

UCS_TEST_SKIP_COND_P(test_ucp_rndv_err_ack, rma_rts_ats, !is_proto_enabled())
{
    mapped_buffer rbuf(m_size, sender());
    std::vector<uint8_t> lbuf(m_size);
    ucp_rma_rndv_rts_hdr_t *rts;
    std::vector<uint8_t> msg;

    /* The sender puts its buffer to the receiver */
    pack_ctrl_msg(sizeof(*rts), rbuf, msg);
    rts                    = (ucp_rma_rndv_rts_hdr_t*)msg.data();
    rts->super.sreq.ep_id  = ucp_ep_local_id(receiver().ep());
    rts->super.sreq.req_id = 1;
    rts->super.address     = (uintptr_t)rbuf.ptr();
    rts->super.size        = m_size;
    rts->super.opcode      = UCP_RNDV_RTS_RMA;
    rts->address           = (uintptr_t)lbuf.data();
    rts->sys_dev           = UCS_SYS_DEVICE_ID_UNKNOWN;
    rts->mem_type          = UCS_MEMORY_TYPE_HOST;

    if (sender().ep()->flags & UCP_EP_FLAG_ON_MATCH_CTX) {
        UCS_TEST_SKIP_R("sender endpoint has no flush state");
    }

    /* The receiver sends a remote completion before the error ATS */
    UCS_ASYNC_BLOCK(&sender().worker()->async);
    ucp_worker_flush_ops_count_add(sender().worker(), +1);
    ++ucp_ep_flush_state(sender().ep())->send_sn;
    UCS_ASYNC_UNBLOCK(&sender().worker()->async);

    release_err_ack(UCP_AM_ID_RNDV_ATS, [&]() {
        ucp_rma_rndv_process_rts(receiver().worker(), rts, msg.size());
    });
    flush_workers();
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rndv_err_ack, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_rndv_err_ack, udx, "ud_x")
