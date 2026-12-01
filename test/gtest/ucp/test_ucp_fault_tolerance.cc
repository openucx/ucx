/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include "test_ucp_memheap.h"
#include <common/test_helpers.h>
#include <algorithm>
#include <string>

extern "C" {
#include <ucp/core/ucp_am.h>
#include <ucp/core/ucp_ep.h>
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_context.h>
#include <ucp/core/ucp_rkey.h>
#include <ucp/core/ucp_worker.inl>
#include <ucp/proto/proto.h>
#include <ucp/proto/proto_debug.h>
#include <ucp/proto/proto_select.inl>
#include <ucp/wireup/wireup_ep.h>
#include <uct/base/uct_iface.h>
}

/**
 * Test class for fault tolerance with injected failures
 */
class test_ucp_fault_tolerance : public test_ucp_memheap {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        static constexpr unsigned msg_size_variants[] = {
            TEST_MSG_SIZE_SMALL, TEST_MSG_SIZE_MEDIUM, TEST_MSG_SIZE_LARGE
        };
        static constexpr unsigned rma_ops[]           = {
            TEST_OP_PUT, TEST_OP_GET
        };
        static constexpr unsigned am_ops[]            = {
            TEST_OP_AM, TEST_OP_AM | TEST_OP_ALL_LANES_FAILED,
            TEST_OP_AM | TEST_OP_FLUSH
        };
        static constexpr unsigned am_msg_size_variants[] = {
            TEST_MSG_SIZE_SMALL, TEST_MSG_SIZE_MEDIUM
        };

        for (unsigned rma_op : rma_ops) {
            for (ucs_memory_type_t mem_type :
                 mem_buffer::supported_mem_types()) {
                /* CUDA managed memory is unsupported for now. */
                if (mem_type == UCS_MEMORY_TYPE_CUDA_MANAGED) {
                    continue;
                }

                for (unsigned msg_size_variant : msg_size_variants) {
                    /* TODO: close the short CUDA GET gap. Zcopy starts at
                     * the inline CQE size, and emulation has no failover. */
                    if ((rma_op == TEST_OP_GET) &&
                        (mem_type == UCS_MEMORY_TYPE_CUDA) &&
                        (msg_size_variant == TEST_MSG_SIZE_SMALL)) {
                        continue;
                    }

                    add_variant_with_value(variants, UCP_FEATURE_RMA,
                                           rma_op | msg_size_variant,
                                           op_name(rma_op | msg_size_variant));
                    /* Memory type is variant value 1. Value 0 holds the
                     * operation bits. */
                    add_variant_value(variants.back().values, mem_type,
                                      ucs_memory_type_names[mem_type]);
                }
            }

            add_variant_with_value(variants, UCP_FEATURE_RMA,
                                   rma_op | TEST_OP_FLUSH,
                                   op_name(rma_op | TEST_OP_FLUSH));
        }
        for (unsigned am_op : am_ops) {
            for (unsigned msg_size_variant : am_msg_size_variants) {
                add_variant_with_value(variants, UCP_FEATURE_AM,
                                       am_op | msg_size_variant,
                                       op_name(am_op | msg_size_variant));
            }
        }

        add_variant_with_value(variants, UCP_FEATURE_AM | UCP_FEATURE_RMA,
                               TEST_OP_PUT | TEST_OP_AM | TEST_OP_FLUSH,
                               op_name(TEST_OP_PUT |TEST_OP_AM | TEST_OP_FLUSH));

        add_variant_with_value(variants, UCP_FEATURE_AM,
                               TEST_OP_WIREUP | TEST_OP_AM,
                               op_name(TEST_OP_WIREUP | TEST_OP_AM));
    }

    test_ucp_fault_tolerance() {
        configure_peer_failure_settings();
        // reduce UD testing time 
        modify_config("KEEPALIVE_INTERVAL", "0.3s");
    }

protected:
    static constexpr uint16_t AM_ID = 0;

    enum {
        GOOD_EP_INDEX = 0,      /* Index for good endpoint */
        INJECTED_EP_INDEX = 1   /* Index for failure-injected endpoint */
    };

    enum failure_side_t {
        FAILURE_SIDE_INITIATOR, /* Inject failure on sender (initiator) side */
        FAILURE_SIDE_TARGET     /* Inject failure on receiver (target) side */
    };

    enum test_op_t {
        TEST_OP_PUT              = UCS_BIT(0),
        TEST_OP_GET              = UCS_BIT(1),
        TEST_OP_AM               = UCS_BIT(2),
        TEST_OP_FLUSH            = UCS_BIT(3),
        TEST_OP_ALL_LANES_FAILED = UCS_BIT(4),
        TEST_MSG_SIZE_SMALL      = UCS_BIT(5),
        TEST_MSG_SIZE_MEDIUM     = UCS_BIT(6),
        TEST_MSG_SIZE_LARGE      = UCS_BIT(7),
        TEST_OP_WIREUP           = UCS_BIT(8),
        TEST_MSG_SIZE_MASK       = TEST_MSG_SIZE_SMALL | TEST_MSG_SIZE_MEDIUM |
                                   TEST_MSG_SIZE_LARGE
    };

    /* Must stay below cap.get.min_zcopy, so GET cannot use zcopy */
    static constexpr size_t SMALL_MSG_SIZE  = 1;
    static constexpr size_t MEDIUM_MSG_SIZE = UCS_KBYTE;
    static constexpr size_t LARGE_MSG_SIZE  = 100 * UCS_MBYTE;
    static constexpr size_t RMA_IOV_COUNT   = 8;

    void init() override {
        if (get_variant_value() & TEST_OP_ALL_LANES_FAILED) {
            modify_config("RECOVERY_RETRIES", "1");
            modify_config("KEEPALIVE_INTERVAL", std::to_string(3) + "s");
        }

        ucp_test::init();

        ucp_ep_params_t ep_params = get_ep_params();
        sender().connect(&receiver(), ep_params, GOOD_EP_INDEX);
        receiver().connect(&sender(), ep_params, GOOD_EP_INDEX);

        /* The injected endpoint is created by the test after the peer is
         * destroyed */
        if (!(get_variant_value() & TEST_OP_WIREUP)) {
            sender().connect(&receiver(), ep_params, INJECTED_EP_INDEX);
            receiver().connect(&sender(), ep_params, INJECTED_EP_INDEX);
        }

        if (get_variant_value() & TEST_OP_AM) {
            set_am_handler();
        }
    }

    void cleanup() override {
        test_ucp_memheap::cleanup();

        m_probe_mock      = NULL;
        m_probe_count     = 0;
        m_held_probe_comp = NULL;
    }

    void set_am_handler() {
        ucp_am_handler_param_t param;
        param.field_mask = UCP_AM_HANDLER_PARAM_FIELD_ID |
                           UCP_AM_HANDLER_PARAM_FIELD_CB |
                           UCP_AM_HANDLER_PARAM_FIELD_ARG;
        param.id         = AM_ID;
        param.cb         = am_recv_cb;
        param.arg        = reinterpret_cast<void*>(this);

        ucs_status_t status = ucp_worker_set_am_recv_handler(receiver().worker(), &param);
        ASSERT_UCS_OK(status);
    }

    static ucs_status_t am_recv_cb(void *arg, const void *header,
                                   size_t header_length, void *data,
                                   size_t length,
                                   const ucp_am_recv_param_t *param) {
        test_ucp_fault_tolerance *self =
            reinterpret_cast<test_ucp_fault_tolerance*>(arg);

        /* Rendezvous passes a descriptor, not the payload. Inline and
         * persistent receives both point at the payload for this callback. */
        if (param->recv_attr & UCP_AM_RECV_ATTR_FLAG_RNDV) {
            ADD_FAILURE() << "RNDV is not covered yet";
            return UCS_OK;
        }

        self->m_am_rbuf.resize(length);
        memcpy(self->m_am_rbuf.data(), data, length);
        self->m_am_received = true;

        return UCS_OK;
    }

    /**
     * Get endpoint parameters with optional failure injection flag
     */
    ucp_ep_params_t get_ep_params() override {
        ucp_ep_params_t params = test_ucp_memheap::get_ep_params();

        params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                 UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_FAILOVER;
        params.err_handler.cb  = err_cb;
        params.err_handler.arg = reinterpret_cast<void*>(this);

        return params;
    }

    /**
     * Error callback for endpoint failures
     */
    static void err_cb(void *arg, ucp_ep_h ep, ucs_status_t status) {
        test_ucp_fault_tolerance *self =
            reinterpret_cast<test_ucp_fault_tolerance*>(arg);
        ucp_ep_h sender_ep = self->sender().ep(0, INJECTED_EP_INDEX);

        UCS_TEST_MESSAGE << "Error callback invoked: " << ucs_status_string(status);

        EXPECT_TRUE((UCS_ERR_CONNECTION_RESET == status) ||
                    (UCS_ERR_ENDPOINT_TIMEOUT == status) ||
                    (UCS_ERR_CANCELED == status));

        self->m_err_status = status;
        ++self->m_total_err_count;
        if (ep == sender_ep) {
            ++self->m_initiator_err_count;
        }
    }

    static void shuffle_lanes(std::vector<ucp_lane_index_t> &lanes, const std::string &lane_type) {
        if (lanes.size() < 2) {
            UCS_TEST_SKIP_R("At least 2 " + lane_type + "lanes are required, but only " + std::to_string(lanes.size()) +
                            " available");
        }

        std::random_shuffle(lanes.begin(), lanes.end(), ucs::rand_range);
        for (ucp_lane_index_t lane : lanes) {
            UCS_TEST_MESSAGE << lane_type << ": " << size_t(lane) << "/" << lanes.size();
        }
    }

    ucp_ep_h get_ucp_ep_for_err_injection(failure_side_t failure_side) {
        return (failure_side == FAILURE_SIDE_INITIATOR) ? sender().ep(0, INJECTED_EP_INDEX) :
               receiver().ep(0, INJECTED_EP_INDEX);
    }

    std::vector<ucp_lane_index_t> get_lanes(unsigned op_mask) {
        std::set<ucp_lane_index_t> tmp_lanes;
        std::string lane_type_str;
        unsigned lane_types;
        const ucp_lane_index_t *lane_idx;
        const ucp_lane_index_t *lanes_key_p;

        unsigned lane_type_mask = 0;
        if (op_mask & (TEST_OP_PUT | TEST_OP_GET)) {
            lane_type_mask |= UCS_BIT(UCP_LANE_TYPE_RMA_BW);
        }

        if (op_mask & TEST_OP_AM) {
            lane_type_mask |= UCS_BIT(UCP_LANE_TYPE_AM_BW);
        }

        if (op_mask & (TEST_OP_PUT | TEST_OP_GET)) {
            lane_type_str  += "RMA BW ";
            lanes_key_p = ucp_ep_config(sender().ep(0, INJECTED_EP_INDEX))->key.rma_bw_lanes;
            ucs_carray_for_each(lane_idx, lanes_key_p, UCP_MAX_LANES) {
                if (*lane_idx == UCP_NULL_LANE) {
                    continue;
                }

                lane_types = ucp_ep_config(sender().ep(0, INJECTED_EP_INDEX))->key.lanes[*lane_idx].lane_types;
                if (ucs_test_all_flags(lane_types, lane_type_mask)) {
                    tmp_lanes.insert(*lane_idx);
                }
            }
        }

        if (op_mask & TEST_OP_AM) {
            lane_type_mask |= UCS_BIT(UCP_LANE_TYPE_AM_BW);
            lane_type_str  += "AM BW ";
            lanes_key_p = ucp_ep_config(sender().ep(0, INJECTED_EP_INDEX))->key.am_bw_lanes;
            ucs_carray_for_each(lane_idx, lanes_key_p, UCP_MAX_LANES) {
                if (*lane_idx == UCP_NULL_LANE) {
                    continue;
                }

                lane_types = ucp_ep_config(sender().ep(0, INJECTED_EP_INDEX))->key.lanes[*lane_idx].lane_types;
                if (ucs_test_all_flags(lane_types, lane_type_mask)) {
                    tmp_lanes.insert(*lane_idx);
                }
            }
        }

        std::vector<ucp_lane_index_t> lanes(tmp_lanes.begin(), tmp_lanes.end());
        shuffle_lanes(lanes, lane_type_str);
        check_proto_coverage(op_mask);
        return lanes;
    }

    void dump_proto_select_elem(ucp_worker_cfg_index_t rkey_cfg_index,
                                const ucp_proto_select_param_t *select_param,
                                const ucp_proto_select_elem_t *select_elem) {
        ucs_string_buffer_t strb = UCS_STRING_BUFFER_INITIALIZER;
        char *line;

        ucp_proto_select_elem_info(sender().worker(),
                                   sender().ep(0, INJECTED_EP_INDEX)->cfg_index,
                                   rkey_cfg_index, select_param, select_elem, 1,
                                   0, &strb);
        ucs_string_buffer_for_each_token(line, &strb, "\n") {
            UCS_TEST_MESSAGE << line;
        }
        ucs_string_buffer_cleanup(&strb);
    }

    /**
     * Walk the selected message size ranges of 'op_id' and verify that every
     * range is served by a real protocol. A range left to the 'reconfig' stub
     * protocol can never be completed on this endpoint configuration.
     */
    void check_op_proto_coverage(ucp_operation_id_t op_id,
                                 ucp_proto_select_t *proto_select,
                                 ucp_worker_cfg_index_t rkey_cfg_index) {
        ucp_worker_h worker = sender().worker();
        ucp_proto_select_param_t select_param;
        ucp_proto_select_elem_t *select_elem;
        ucp_proto_query_attr_t query_attr;
        ucp_memory_info_t mem_info;
        size_t range_start;
        bool gap_found;

        ucp_memory_info_set_host(&mem_info);
        mem_info.type = mem_type();
        ucp_proto_select_param_init(&select_param, op_id, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);

        select_elem = ucp_proto_select_lookup_slow(
                worker, proto_select, 0,
                sender().ep(0, INJECTED_EP_INDEX)->cfg_index, rkey_cfg_index,
                &select_param);
        if (select_elem == nullptr) {
            ADD_FAILURE() << ucp_operation_names[op_id]
                          << ": protocol selection is not initialized";
            return;
        }

        gap_found   = false;
        range_start = 0;
        do {
            if (!ucp_proto_select_elem_query(worker, select_elem, range_start,
                                             &query_attr)) {
                /* Short CUDA GET has no failover protocol below min_zcopy. */
                if ((op_id == UCP_OP_ID_GET) &&
                    (mem_type() == UCS_MEMORY_TYPE_CUDA) &&
                    (range_start == 1)) {
                    UCS_TEST_MESSAGE << "get: no protocol for message sizes "
                                     << range_start << ".."
                                     << query_attr.max_msg_length
                                     << " (known limitation for CUDA memory)";
                } else {
                    ADD_FAILURE() << ucp_operation_names[op_id]
                                  << ": no protocol for message sizes "
                                  << range_start << ".."
                                  << query_attr.max_msg_length;
                    gap_found = true;
                }
            }

            range_start = query_attr.max_msg_length + 1;
        } while (query_attr.max_msg_length != SIZE_MAX);

        if (gap_found) {
            dump_proto_select_elem(rkey_cfg_index, &select_param, select_elem);
        }
    }

    /**
     * Verify that the operations exercised by the current variant have no
     * message size range without a protocol.
     */
    void check_proto_coverage(unsigned op_mask) {
        ucp_ep_h ep = sender().ep(0, INJECTED_EP_INDEX);
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_t *proto_select;

        if (op_mask & TEST_OP_AM) {
            check_op_proto_coverage(UCP_OP_ID_AM_SEND,
                                    &ucp_ep_config(ep)->proto_select,
                                    UCP_WORKER_CFG_INDEX_NULL);
        }

        if (!(op_mask & (TEST_OP_PUT | TEST_OP_GET))) {
            return;
        }

        /* RMA protocols are selected per remote key configuration */
        mapped_buffer rbuf(1, receiver(), 0, mem_type());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());

        proto_select = ucp_proto_select_get(sender().worker(), ep->cfg_index,
                                            rkey->cfg_index, &rkey_cfg_index);
        ASSERT_NE(nullptr, proto_select) << "no rkey protocol selection";

        if (op_mask & TEST_OP_PUT) {
            check_op_proto_coverage(UCP_OP_ID_PUT, proto_select,
                                    rkey_cfg_index);
        }

        if (op_mask & TEST_OP_GET) {
            check_op_proto_coverage(UCP_OP_ID_GET, proto_select,
                                    rkey_cfg_index);
        }
    }

    /**
     * Common helper function to test PUT, AM and FLUSH operations with injected failure
     */
    void test_put_am_flush_with_injected_failure(failure_side_t failure_side, unsigned op_mask) {
        const std::string op_str = op_name(op_mask);

        /* TODO: cover case when wireup is in progress, flush here is to complete wireup */
        flush_workers();

        std::vector<ucp_lane_index_t> lanes = get_lanes(op_mask);

        size_t size = rma_msg_size();
        mem_buffer lbuf(size, UCS_MEMORY_TYPE_HOST);
        mapped_buffer rbuf(size, receiver());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());

        ucp_ep_h ucp_ep_for_injection = get_ucp_ep_for_err_injection(failure_side);
        for (size_t lane_idx = 0; lane_idx < lanes.size() - 1; ++lane_idx) {
            std::vector<ucs_status_ptr_t> status_ptrs;
            ucp_lane_index_t lane = lanes[lane_idx];
            uct_ep_h uct_ep_for_injection = ucp_ep_get_lane(ucp_ep_for_injection, lane);
            ucs_status_t status = uct_ep_invalidate(uct_ep_for_injection, 0);
            if (status == UCS_ERR_UNSUPPORTED) {
                UCS_TEST_SKIP_R("uct_ep_invalidate is not supported");
            }

            EXPECT_EQ(UCS_OK, status) << "uct_ep_invalidate returned status: "
                                      << ucs_status_string(status);

            UCS_TEST_MESSAGE << "Attempting " << op_str
                             << " operation after failure injection on lane "
                             << size_t(lane) << '/' << lanes.size() << "...";

            status_ptrs.push_back(
                    ucp_put_nbx(sender().ep(0, INJECTED_EP_INDEX), lbuf.ptr(), size,
                    uintptr_t(rbuf.ptr()), rkey, &m_req_empty_param));
            status_ptrs.push_back(
                    ucp_am_send_nbx(sender().ep(0, INJECTED_EP_INDEX), AM_ID, NULL, 0,
                                       lbuf.ptr(), am_msg_size(), &m_req_empty_param));
            status_ptrs.push_back(
                    ucp_ep_flush_nbx(sender().ep(0, INJECTED_EP_INDEX), &m_req_empty_param));

            status = requests_wait(status_ptrs);
            EXPECT_EQ(UCS_OK, status) << "PUT, AM and FLUSH operations completed with status: "
                                      << ucs_status_string(status);

            // Check that no other lanes have been affected
            for (ucp_lane_index_t valid_lane = lane_idx + 1; valid_lane < lanes.size();
                 ++valid_lane) {
                const ucp_ep_config_t *ep_config = ucp_ep_config(sender().ep(0, INJECTED_EP_INDEX));
                ASSERT_FALSE(UCS_BIT(UCP_LANE_TYPE_FAILED) &
                             ep_config->key.lanes[lanes[valid_lane]].lane_types)
                    << "Lane " << size_t(valid_lane) << " has being marked as failed after "
                    << "failure injection on lane " << size_t(lane);
            }
        }

        short_progress_loop();
        ASSERT_EQ(0, m_total_err_count) << "Error callback invoked " << m_total_err_count << " times";
        UCS_TEST_MESSAGE << "Success";
    }

    /**
     * Common helper function to test AM send with injected failure
     */
    void test_am_with_injected_failure(failure_side_t failure_side, unsigned op_mask) {
        const std::string op_str = op_name(op_mask);

        /* TODO: cover case when wireup is in progress, flush here is to complete wireup */
        flush_workers();

        std::vector<ucp_lane_index_t> am_bw_lanes = get_lanes(op_mask);

        UCS_TEST_MESSAGE << "Attempting " << op_str << " operation before failure injection...";
        ucs_status_t status = do_am_send_and_wait(sender().ep(0, INJECTED_EP_INDEX), am_msg_size(),
                                                  op_mask & TEST_OP_FLUSH);
        EXPECT_EQ(UCS_OK, status) << op_str << " operation returned status: "
                                  << ucs_status_string(status);

        ucp_ep_h ucp_ep_for_injection = get_ucp_ep_for_err_injection(failure_side);
        for (size_t num_lanes_to_fail = (op_mask & TEST_OP_ALL_LANES_FAILED) ? am_bw_lanes.size() :
                                        (am_bw_lanes.size() - 1),
             lane_idx = 0; lane_idx < num_lanes_to_fail; ++lane_idx) {
            ucp_lane_index_t lane = am_bw_lanes[lane_idx];
            uct_ep_h uct_ep_for_injection = ucp_ep_get_lane(ucp_ep_for_injection, lane);
            const bool last_lane = (lane_idx == (am_bw_lanes.size() - 1));
            if (last_lane && has_any_transport({"ud_v", "ud_x"}) &&
                (failure_side == FAILURE_SIDE_INITIATOR)) {
                /* TODO: remove this once UD ep purge assertions are fixed */
                UCS_TEST_MESSAGE << "Keep 1 live lane for UD transports since "
                                 << "local error injection on all lanes leads to "
                                 << "failed assertion in ud_ep_purge";
                break;
            }

            status = uct_ep_invalidate(uct_ep_for_injection, 0);
            if (status == UCS_ERR_UNSUPPORTED) {
                UCS_TEST_SKIP_R("uct_ep_invalidate is not supported");
            }

            EXPECT_EQ(UCS_OK, status) << "uct_ep_invalidate returned status: "
                                      << ucs_status_string(status);

            UCS_TEST_MESSAGE << "Attempting " << op_str
                             << " operation after failure injection on lane "
                             << size_t(lane) << '/' << am_bw_lanes.size() << "...";

            std::unique_ptr<scoped_log_handler> slh;
            if (last_lane) {
                slh.reset(new scoped_log_handler(hide_errors_logger));
            }

            status = do_am_send_and_wait(sender().ep(0, INJECTED_EP_INDEX), am_msg_size(),
                                         op_mask & TEST_OP_FLUSH);
            if (!last_lane) {
                EXPECT_EQ(UCS_OK, status) << op_str << " operation returned status: "
                                          << ucs_status_string(status);
                ASSERT_EQ(0, m_total_err_count) << "Error callback invoked " << m_total_err_count << " times";
            } else if ((failure_side == FAILURE_SIDE_TARGET) &&
                       has_transport("dc_x")) {
                /* DC cannot detect remote DCI failure (connect2iface); test limitation. */
            } else if (status == UCS_OK) {
                /* Some lanes recovered; EP still operable, no error callback required. */
            } else {
                /* Operation failed => EP must fail with exactly one initiator err CB. */
                ucs_time_t deadline = ucs::get_deadline();
                while ((m_initiator_err_count == 0) &&
                       (ucs_get_time() < deadline)) {
                    short_progress_loop();
                }

                ASSERT_EQ(1, m_initiator_err_count)
                        << "Error callback invoked " << m_initiator_err_count
                        << " times";
                /* Remote may detect failure via KA/control msgs, at most once. */
                ASSERT_LE(m_total_err_count - m_initiator_err_count, 1)
                        << "Error callback invoked " << m_total_err_count
                        << " times";
            }
        }

        UCS_TEST_MESSAGE << "Success";
    }

    /**
     * Common helper function to test RMA operation with injected failure
     */
    void test_rma_with_injected_failure(failure_side_t failure_side, unsigned op_mask) {
        const size_t size        = rma_msg_size();
        const std::string op_str = op_name(op_mask);

        /* TODO: cover case when wireup is in progress, flush here is to complete wireup */
        flush_workers();

        std::vector<ucp_lane_index_t> rma_bw_lanes = get_lanes(op_mask);

        mem_buffer lbuf(size, mem_type());
        mapped_buffer rbuf(size, receiver(), 0, mem_type());
        ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());

        if (op_mask & TEST_OP_PUT) {
            lbuf.pattern_fill(m_seed);
        } else {
            ASSERT_TRUE(op_mask & TEST_OP_GET);
            rbuf.pattern_fill(m_seed);
        }

        UCS_TEST_MESSAGE << "Attempting " << op_str << " operation before failure injection...";
        ucs_status_t status = do_rma_and_wait(sender().ep(0, INJECTED_EP_INDEX), op_mask,
                                              lbuf, rbuf, rkey.get(), size);
        EXPECT_EQ(UCS_OK, status) << op_str << " operation returned status: "
                                  << ucs_status_string(status);

        ucp_ep_h ucp_ep_for_injection = get_ucp_ep_for_err_injection(failure_side);
        for (size_t lane_idx = 0; lane_idx < rma_bw_lanes.size() - 1; ++lane_idx) {
            ucp_lane_index_t lane = rma_bw_lanes[lane_idx];
            uct_ep_h uct_ep_for_injection = ucp_ep_get_lane(ucp_ep_for_injection, lane);
            status = uct_ep_invalidate(uct_ep_for_injection, 0);
            if (status == UCS_ERR_UNSUPPORTED) {
                UCS_TEST_SKIP_R("uct_ep_invalidate is not supported");
            }

            EXPECT_EQ(UCS_OK, status) << "uct_ep_invalidate returned status: "
                                    << ucs_status_string(status);

            UCS_TEST_MESSAGE << "Attempting " << op_str
                             << " operation after failure injection on lane "
                             << size_t(lane) << '/' << rma_bw_lanes.size() << "...";
            status = do_rma_and_wait(sender().ep(0, INJECTED_EP_INDEX), op_mask, lbuf, rbuf,
                                     rkey.get(), size);
            EXPECT_EQ(UCS_OK, status) << op_str << " operation returned status: "
                                    << ucs_status_string(status);

            for (ucp_lane_index_t valid_lane = lane_idx + 1; valid_lane < rma_bw_lanes.size();
                 ++valid_lane) {
                const ucp_ep_config_t *ep_config = ucp_ep_config(sender().ep(0, INJECTED_EP_INDEX));
                ASSERT_FALSE(UCS_BIT(UCP_LANE_TYPE_FAILED) &
                             ep_config->key.lanes[rma_bw_lanes[valid_lane]].lane_types)
                    << "Lane " << size_t(rma_bw_lanes[valid_lane]) << " has being marked as failed after "
                    << "failure injection on lane " << size_t(lane);
            }
        }

        short_progress_loop();
        ASSERT_EQ(0, m_total_err_count) << "Error callback invoked " << m_total_err_count << " times";
        UCS_TEST_MESSAGE << "Success";
    }

    void test_recovery(unsigned op_mask) {
        if (op_mask & TEST_OP_ALL_LANES_FAILED) {
            // Recovery is not expected, it depends on timings
            return;
        }

        UCS_TEST_MESSAGE << "Checking recovery status...";

        wait_for_cond([this]() {
            return ucp_ep_get_failed_lanes(sender().ep(0, INJECTED_EP_INDEX)) == 0;
        }, [this]() {
            short_progress_loop();
        });

        const ucp_lane_map_t failed_lanes =
                ucp_ep_get_failed_lanes(sender().ep(0, INJECTED_EP_INDEX));
        ASSERT_EQ(0, failed_lanes)
            << "Failed lanes are not recovered" << std::hex << failed_lanes;
        for (ucp_lane_index_t lane_idx = 0;
             lane_idx < ucp_ep_num_lanes(sender().ep(0, INJECTED_EP_INDEX));) {
            if (ucp_wireup_ep_test(ucp_ep_get_lane(sender().ep(0, INJECTED_EP_INDEX), lane_idx))) {
                short_progress_loop();
                continue;
            }

            ++lane_idx;
        }

        if (op_mask & TEST_OP_AM) {
            ucs_status_t status = do_am_send_and_wait(sender().ep(0, INJECTED_EP_INDEX),
                                                      am_msg_size(), true);
            EXPECT_EQ(UCS_OK, status) << "AM operation returned status: "
                                      << ucs_status_string(status);
        }

        if (op_mask & TEST_OP_PUT) {
            mem_buffer lbuf(rma_msg_size(), mem_type());
            mapped_buffer rbuf(rma_msg_size(), receiver(), 0, mem_type());
            ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());
            lbuf.pattern_fill(m_seed);
            ucs_status_t status = do_put_and_wait(sender().ep(0, INJECTED_EP_INDEX), lbuf, rbuf,
                                                  rkey, rma_msg_size(), true);
            EXPECT_EQ(UCS_OK, status) << "PUT operation returned status: "
                                      << ucs_status_string(status);
        }

        if (op_mask & TEST_OP_GET) {
            mem_buffer lbuf(rma_msg_size(), mem_type());
            mapped_buffer rbuf(rma_msg_size(), receiver(), 0, mem_type());
            ucs::handle<ucp_rkey_h> rkey = rbuf.rkey(sender());
            rbuf.pattern_fill(m_seed);
            ucs_status_t status = do_get_and_wait(sender().ep(0, INJECTED_EP_INDEX), lbuf, rbuf,
                                                  rkey, rma_msg_size(), true);
            EXPECT_EQ(UCS_OK, status) << "GET operation returned status: "
                                      << ucs_status_string(status);
        }

        ASSERT_EQ(0, m_total_err_count) << "Error callback invoked " << m_total_err_count
                                        << " times";
        UCS_TEST_MESSAGE << "All lanes are operational";
    }

    /* Destroy the peer before connecting to it, so the handshake cannot
     * finish. */
    void test_target_wireup() {
        mem_buffer sbuf(am_msg_size(), UCS_MEMORY_TYPE_HOST);
        ucp_address_t *address;
        size_t address_length;
        ucs_status_t status;
        ucs_time_t deadline;
        uct_ep_h am_ep;
        ucp_ep_h ep;

        sender().set_ib_ud_peer_timeout(3.);

        ASSERT_UCS_OK(ucp_worker_get_address(receiver().worker(), &address,
                                             &address_length));
        std::string address_copy(reinterpret_cast<const char*>(address),
                                 address_length);
        ucp_worker_release_address(receiver().worker(), address);

        {
            scoped_log_handler slh(hide_errors_logger);

            receiver().destroy_worker();
            sender().connect_to_address(
                    0, reinterpret_cast<const ucp_address_t*>(
                               address_copy.data()),
                    get_ep_params(), INJECTED_EP_INDEX);
            sender().progress();

            ep    = sender().ep(0, INJECTED_EP_INDEX);
            am_ep = ucp_ep_get_lane(ep, ucp_ep_config(ep)->key.am_lane);
            ASSERT_NE((uct_ep_h)NULL, am_ep);
            ASSERT_TRUE(ucp_wireup_ep_test(am_ep));
            ASSERT_FALSE(ep->flags & UCP_EP_FLAG_REMOTE_CONNECTED);

            status = request_wait(ucp_am_send_nbx(ep, AM_ID, NULL, 0,
                                                  sbuf.ptr(), am_msg_size(),
                                                  &m_req_empty_param));
            EXPECT_NE(UCS_INPROGRESS, status) <<
                    "operation timed out during wireup";

            /* Both sender endpoints see the dead worker. Count only the
             * injected one. */
            deadline = ucs::get_deadline();
            while ((m_initiator_err_count == 0) &&
                   (ucs_get_time() < deadline)) {
                short_progress_loop();
            }

            ASSERT_EQ(1, m_initiator_err_count)
                    << "Error callback invoked " << m_initiator_err_count
                    << " times";
        }

        /* Peer is gone, so cleanup must force-close instead of flushing. */
        sender().add_err(UCS_ERR_ENDPOINT_TIMEOUT);
    }

    void do_test(failure_side_t failure_side) {
        const unsigned op_mask = get_variant_value();

        if (is_target_wireup(op_mask, failure_side)) {
            if (!has_any_transport({"rc_x", "rc_v", "rc_mlx5",
                                    "rc_verbs"})) {
                UCS_TEST_SKIP_R("initial wireup failure is RC-only for now");
            }

            test_target_wireup();
            return;
        }

        if (op_mask & TEST_OP_WIREUP) {
            /* The flush before injection completes the handshake. */
            UCS_TEST_SKIP_R("initial wireup failure is covered by "
                            "target_failure");
        }

        if (ucs_test_all_flags(op_mask, TEST_OP_PUT | TEST_OP_AM | TEST_OP_FLUSH)) {
            test_put_am_flush_with_injected_failure(failure_side, op_mask);
        } else if (op_mask & TEST_OP_AM) {
            ASSERT_FALSE(op_mask & (TEST_OP_PUT|TEST_OP_GET));
            test_am_with_injected_failure(failure_side, op_mask);
        } else {
            ASSERT_TRUE(op_mask & (TEST_OP_PUT|TEST_OP_GET));
            test_rma_with_injected_failure(failure_side, op_mask);
        }

        test_recovery(op_mask);
    }
protected:
    size_t msg_size_by_variant(size_t default_size) const {
        const unsigned op_mask = get_variant_value();

        if (op_mask & TEST_MSG_SIZE_SMALL) {
            return SMALL_MSG_SIZE;
        }

        if (op_mask & TEST_MSG_SIZE_MEDIUM) {
            return ucs::limit_buffer_size(MEDIUM_MSG_SIZE);
        }

        if (op_mask & TEST_MSG_SIZE_LARGE) {
            return ucs::limit_buffer_size(LARGE_MSG_SIZE /
                                          ucs::test_time_multiplier());
        }

        return ucs::limit_buffer_size(default_size);
    }

    size_t rma_msg_size() const {
        return msg_size_by_variant(LARGE_MSG_SIZE /
                                   ucs::test_time_multiplier());
    }

    /* Variant value 1 is the memory type from the RMA size loop.
     * Variants that do not set it keep the default, which is host. */
    ucs_memory_type_t mem_type() const {
        return static_cast<ucs_memory_type_t>(get_variant_value(1));
    }

    size_t am_msg_size() const {
        return msg_size_by_variant(UCS_KBYTE);
    }

    static bool is_target_wireup(unsigned op_mask, failure_side_t failure_side)
    {
        return (op_mask & TEST_OP_WIREUP) &&
               (failure_side == FAILURE_SIDE_TARGET);
    }

    static std::string op_name(unsigned op_mask)
    {
        std::string name;

        if (op_mask & TEST_OP_WIREUP) {
            name += "WIREUP|";
        }

        if (op_mask & TEST_OP_PUT) {
            name += "PUT|";
        }

        if (op_mask & TEST_OP_GET) {
            name += "GET|";
        }

        if (op_mask & TEST_OP_AM) {
            name += "AM|";
        }

        if (op_mask & TEST_OP_FLUSH) {
            name += "FLUSH|";
        }

        if (op_mask & TEST_OP_ALL_LANES_FAILED) {
            name += "ALL_LANES_FAILED|";
        }

        if (op_mask & TEST_MSG_SIZE_SMALL) {
            name += "MSG_SMALL|";
        }

        if (op_mask & TEST_MSG_SIZE_MEDIUM) {
            name += "MSG_MEDIUM|";
        }

        if (op_mask & TEST_MSG_SIZE_LARGE) {
            name += "MSG_LARGE|";
        }

        if (!name.empty()) {
            name.pop_back();
        }

        return name;
    }

    ucs_status_t do_am_send_and_wait(ucp_ep_h ep, size_t size, bool flush_after) {
        m_am_received = false;

        mem_buffer sbuf(size, UCS_MEMORY_TYPE_HOST);
        sbuf.pattern_fill(m_seed, size);

        ucp_request_param_t param = {};

        ucs_status_ptr_t sptr = ucp_am_send_nbx(ep, AM_ID, NULL, 0, sbuf.ptr(),
                                                size, &param);
        if (flush_after) {
            ucs_status_t status = request_wait(ucp_ep_flush_nbx(ep, &param));
            if (status != UCS_OK) {
                request_wait(sptr);
                return status;
            }
        }

        ucs_status_t status = request_wait(sptr);
        if (status != UCS_OK) {
            return status;
        }

        wait_for_value(&m_am_received, true);
        mem_buffer::pattern_check(m_am_rbuf.data(), size, m_seed);
        return UCS_OK;
    }

    /* Datatype of the local buffer of do_put_and_wait() and do_get_and_wait() */
    virtual bool rma_iov() const {
        return false;
    }

    /* The local buffer of an RMA operation: contiguous, or with rma_iov() split
     * into RMA_IOV_COUNT equal elements (not the random lengths of
     * ucp::data_type_desc_t: GET zero-copy of very short elements is a
     * separate issue) */
    void rma_local_buffer(void *buffer, size_t size, std::vector<ucp_dt_iov_t> &iov,
                          void *&ptr, size_t &count, ucp_request_param_t &param) {
        param.op_attr_mask = 0;
        if (!rma_iov()) {
            ptr   = buffer;
            count = size;
            return;
        }

        const size_t elem = size / RMA_IOV_COUNT;
        iov.resize(RMA_IOV_COUNT);
        for (size_t i = 0; i < RMA_IOV_COUNT; ++i) {
            iov[i].buffer = UCS_PTR_BYTE_OFFSET(buffer, i * elem);
            iov[i].length = (i == RMA_IOV_COUNT - 1) ? size - i * elem : elem;
        }

        ptr                = iov.data();
        count              = iov.size();
        param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
        param.datatype     = ucp_dt_make_iov();
    }

    ucs_status_t do_put_and_wait(ucp_ep_h ep, mem_buffer &lbuf, mapped_buffer &rbuf,
                                 ucp_rkey_h rkey, size_t size, bool flush) {
        std::vector<ucp_dt_iov_t> iov;
        ucp_request_param_t param;
        size_t count;
        void *ptr;

        rma_local_buffer(lbuf.ptr(), size, iov, ptr, count, param);
        rbuf.memset(0);
        ucs_status_ptr_t put_status_ptr   = ucp_put_nbx(ep, ptr, count, uintptr_t(rbuf.ptr()),
                                                        rkey, &param);
        ucs_status_ptr_t flush_status_ptr = flush ? ucp_ep_flush_nbx(ep, &m_req_empty_param) : NULL;
        ucs_status_t status               = request_wait(put_status_ptr);
        if (status == UCS_OK) {
            rbuf.pattern_check(m_seed, size);
        }

        EXPECT_EQ(UCS_OK, status) << "put operation returned status: " << ucs_status_string(status);
        if (flush) {
            status = request_wait(flush_status_ptr);
            EXPECT_EQ(UCS_OK, status) << "flush operation returned status: " << ucs_status_string(status);
        }

        return status;
    }

    ucs_status_t do_get_and_wait(ucp_ep_h ep, mem_buffer &lbuf, mapped_buffer &rbuf,
                                 ucp_rkey_h rkey, size_t size, bool flush) {
        std::vector<ucp_dt_iov_t> iov;
        ucp_request_param_t param;
        size_t count;
        void *ptr;

        rma_local_buffer(lbuf.ptr(), size, iov, ptr, count, param);
        lbuf.memset(0);
        ucs_status_ptr_t status_ptr       = ucp_get_nbx(ep, ptr, count, uintptr_t(rbuf.ptr()), rkey, &param);
        ucs_status_ptr_t flush_status_ptr = flush ? ucp_ep_flush_nbx(ep, &m_req_empty_param) : NULL;
        ucs_status_t status               = request_wait(status_ptr);
        EXPECT_EQ(UCS_OK, status) << "get operation returned status: " << ucs_status_string(status);
        if (status == UCS_OK) {
            lbuf.pattern_check(m_seed, size);
        }

        if (flush) {
            status = request_wait(flush_status_ptr);
            EXPECT_EQ(UCS_OK, status) << "flush operation returned status: " << ucs_status_string(status);
        }

        return status;
    }

    ucs_status_t do_rma_and_wait(ucp_ep_h ep, unsigned op_mask, mem_buffer &lbuf, mapped_buffer &rbuf,
                                 ucp_rkey_h rkey, size_t size) {
        if (op_mask & TEST_OP_PUT) {
            return do_put_and_wait(ep, lbuf, rbuf, rkey, size, op_mask & TEST_OP_FLUSH);
        }

        if (op_mask & TEST_OP_GET) {
            return do_get_and_wait(ep, lbuf, rbuf, rkey, size, op_mask & TEST_OP_FLUSH);
        }

        return UCS_ERR_INVALID_PARAM;
    }

protected:
    static constexpr uint64_t m_seed = 0x12345678;

    void skip_unless_rc_probe_gate() {
        /* Size bits do not change which operation the variant runs. */
        if ((get_variant_value() & ~TEST_MSG_SIZE_MASK) != TEST_OP_AM) {
            UCS_TEST_SKIP_R("pure AM variant only");
        }

        if (!has_any_transport({"rc_x", "rc_v", "rc_mlx5", "rc_verbs", "ib"})) {
            UCS_TEST_SKIP_R("probe gate applies to RC p2p lanes only");
        }
    }

    static ucs_status_t recovery_probe_fail(uct_ep_h ep, unsigned flags,
                                            uct_completion_t *comp)
    {
        return UCS_ERR_ENDPOINT_TIMEOUT;
    }

    static ucs_status_t recovery_probe_count(uct_ep_h ep, unsigned flags,
                                             uct_completion_t *comp)
    {
        /* Keepalive passes no completion, recovery probes always do */
        if (comp != NULL) {
            ++m_probe_count;
        }

        return m_probe_mock->orig_func(&ep->iface->ops.ep_check, ep, flags,
                                       comp);
    }

    static ucs_status_t recovery_probe_hold(uct_ep_h ep, unsigned flags,
                                            uct_completion_t *comp)
    {
        if ((m_held_probe_comp == NULL) && (comp != NULL)) {
            m_held_probe_comp = comp;
            return UCS_INPROGRESS;
        }

        return UCS_ERR_ENDPOINT_TIMEOUT;
    }

    static void mock_recovery_probe(ucp_worker_h worker, ucs::mock &mock,
                                    uct_ep_check_func_t ep_check)
    {
        ucp_context_h context = worker->context;
        ucp_rsc_index_t rsc_index;

        m_probe_mock = &mock;

        for (rsc_index = 0; rsc_index < context->num_tls; ++rsc_index) {
            if (!UCS_STATIC_BITMAP_GET(context->tl_bitmap, rsc_index)) {
                continue;
            }

            ucp_worker_iface_t *wiface = ucp_worker_iface(worker, rsc_index);
            if ((wiface == NULL) || (wiface->iface == NULL)) {
                continue;
            }

            uint64_t flags = wiface->attr.cap.flags;
            if ((flags & UCT_IFACE_FLAG_EP_CHECK) &&
                (flags & UCT_IFACE_FLAG_CONNECT_TO_IFACE)) {
                mock.setup(&wiface->iface->ops.ep_check, ep_check);
            }
        }
    }

    static void mock_invoke_completion(ucs_status_t status)
    {
        uct_completion_t *comp = m_held_probe_comp;
        m_held_probe_comp      = NULL;
        if (comp == NULL) {
            UCS_TEST_ABORT("hold mock did not capture the in-flight probe completion");
        }

        uct_invoke_completion(comp, status);
    }

    bool wait_for_recovery_probe_in_flight(ucp_ep_h ep, ucs_time_t deadline)
    {
        ucp_ep_recovery_arg_t *arg;
        ucp_lane_index_t lane;

        while (ucs_get_time() < deadline) {
            short_progress_loop();

            arg = ucp_ep_recovery_arg(ep);
            if (arg == NULL) {
                continue;
            }

            for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
                if (arg->probe[lane].comp.count != 0) {
                    return true;
                }
            }
        }

        return false;
    }

    const ucp_request_param_t m_req_empty_param = { 0 };
    std::vector<uint8_t> m_am_rbuf              = std::vector<uint8_t>(am_msg_size());
    volatile bool m_am_received                 = false;

    size_t total_err_count() const {
        return m_total_err_count;
    }

    static uct_completion_t *m_held_probe_comp;
    static ucs::mock        *m_probe_mock;
    static unsigned          m_probe_count;

    void run_initiator_failure();
    void run_target_failure();
    void run_probe_gated_recovery();
    void run_teardown_with_outstanding_probe();
    void run_worker_flush_during_recovery();
    void run_recovery_retries_exhausted_live_lanes();

private:
    size_t m_initiator_err_count = 0;
    size_t m_total_err_count     = 0;
    ucs_status_t m_err_status    = UCS_OK;
};

uct_completion_t *test_ucp_fault_tolerance::m_held_probe_comp = NULL;
ucs::mock *test_ucp_fault_tolerance::m_probe_mock             = NULL;
unsigned test_ucp_fault_tolerance::m_probe_count              = 0;

/* Same cases as test_ucp_fault_tolerance with UCX_FAILOVER_MODE=token, but
 * only on transports that support token based retransmits. */
class test_ucp_fault_tolerance_tf : public test_ucp_fault_tolerance {
public:
    test_ucp_fault_tolerance_tf() {
        modify_config("FAILOVER_MODE", "token");
        /* IB MD key; set UCX_IB_INDIRECT_ATOMIC so token mode stays selected. */
        modify_config("IB_INDIRECT_ATOMIC", "n", SETENV_IF_NOT_EXIST);
    }
};

class test_ucp_flush_lane_recovery : public test_ucp_fault_tolerance {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_AM, TEST_OP_AM, "am");
    }

    static ucs::mock *m_flush_mock;
    static uct_completion_t *m_held_flush_comp;
    static unsigned m_held_flush_count;
    static uct_ep_h m_replacement_uct_ep;
    static unsigned m_replacement_flush_count;

    static ucs_status_t hold_flush(uct_ep_h ep, unsigned flags,
                                   uct_completion_t *comp)
    {
        ucs_assert(m_flush_mock != NULL);

        if (comp == NULL) {
            return m_flush_mock->orig_func(&ep->iface->ops.ep_flush, ep, flags,
                                           comp);
        }

        if (m_held_flush_comp == NULL) {
            m_held_flush_comp = comp;
        }

        if (comp == m_held_flush_comp) {
            if (ep == m_replacement_uct_ep) {
                ++m_replacement_flush_count;
            }

            ++m_held_flush_count;
            return UCS_INPROGRESS;
        }

        return m_flush_mock->orig_func(&ep->iface->ops.ep_flush, ep, flags,
                                       comp);
    }

    static void drain_held_flush(ucp_ep_h ep, ucp_request_t *req)
    {
        unsigned i;

        if ((req == NULL) || (m_held_flush_comp == NULL)) {
            return;
        }

        UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
        for (i = 0; (i < 100) &&
                    (req->send.state.uct_comp.count > 0); ++i) {
            uct_invoke_completion(m_held_flush_comp, UCS_OK);
        }
        UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);
    }

    class held_flush_request_guard {
    public:
        held_flush_request_guard(test_ucp_flush_lane_recovery &test,
                                 ucp_ep_h ep, ucs_status_ptr_t &request,
                                 ucp_request_t *&req)
            : m_test(test), m_ep(ep), m_request(request), m_req(req)
        {
        }

        ~held_flush_request_guard()
        {
            cleanup_flush();
        }

        void cleanup()
        {
            ucs_status_ptr_t request;

            cleanup_flush();
            if (m_req != NULL) {
                EXPECT_EQ(0, m_req->send.state.uct_comp.count);
            }

            request   = m_request;
            m_request = NULL;
            m_req     = NULL;
            if (UCS_PTR_IS_PTR(request)) {
                EXPECT_UCS_OK(m_test.request_wait(request));
            }
        }

    private:
        void cleanup_flush()
        {
            m_flush_mock = NULL;
            drain_held_flush(m_ep, m_req);
        }

        test_ucp_flush_lane_recovery &m_test;
        ucp_ep_h m_ep;
        ucs_status_ptr_t &m_request;
        ucp_request_t *&m_req;
    };

};

ucs::mock *test_ucp_flush_lane_recovery::m_flush_mock             = NULL;
uct_completion_t *test_ucp_flush_lane_recovery::m_held_flush_comp = NULL;
unsigned test_ucp_flush_lane_recovery::m_held_flush_count         = 0;
uct_ep_h test_ucp_flush_lane_recovery::m_replacement_uct_ep       = NULL;
unsigned test_ucp_flush_lane_recovery::m_replacement_flush_count  = 0;

UCS_TEST_P(test_ucp_flush_lane_recovery, lane_replaced_during_inprogress_flush,
           "MAX_EAGER_LANES=8", "RECOVERY_RETRIES=100")
{
    ucp_request_param_t param      = {};
    ucp_request_t *req             = NULL;
    ucs_status_ptr_t request       = NULL;
    ucs_status_t invalidate_status = UCS_OK;
    bool invalidate_unsupported    = false;
    std::vector<ucp_lane_index_t> lanes;
    ucp_ep_h ep;
    uct_ep_h original_uct_ep;
    ucp_lane_index_t lane;
    uint32_t lane_generation;
    unsigned initial_flush_count;
    unsigned i;

    flush_workers();
    lanes                     = get_lanes(TEST_OP_AM);
    ep                        = sender().ep(0, INJECTED_EP_INDEX);
    lane                      = lanes[0];
    original_uct_ep           = ucp_ep_get_lane(ep, lane);
    m_held_flush_comp         = NULL;
    m_held_flush_count        = 0;
    m_replacement_uct_ep      = NULL;
    m_replacement_flush_count = 0;
    lane_generation           = ep->ext->lane_generation;

    {
        held_flush_request_guard guard(*this, ep, request, req);
        {
            ucs::mock mock;
            m_flush_mock = &mock;
            mock_ep_flush(ep, mock, hold_flush);

            request = ucp_ep_flush_nbx(ep, &param);
            ASSERT_TRUE(UCS_PTR_IS_PTR(request));
            req = static_cast<ucp_request_t*>(request) - 1;
            ASSERT_TRUE(m_held_flush_comp != NULL);
            ASSERT_EQ(req->send.state.uct_comp.func, m_held_flush_comp->func);

            invalidate_status = uct_ep_invalidate(original_uct_ep, 0);
            if (invalidate_status != UCS_ERR_UNSUPPORTED) {
                ASSERT_UCS_OK(invalidate_status);
                ASSERT_UCS_OK(do_am_send_and_wait(ep, am_msg_size(), false));

                wait_for_cond([ep, lane, original_uct_ep]() {
                    uct_ep_h uct_ep = ucp_ep_get_lane(ep, lane);

                    return (uct_ep != original_uct_ep) &&
                           !ucp_wireup_ep_test(uct_ep) &&
                           (ucp_ep_get_failed_lanes(ep) == 0);
                }, [this]() {
                    short_progress_loop();
                });

                m_replacement_uct_ep = ucp_ep_get_lane(ep, lane);
                mock_ep_flush(ep, mock, hold_flush);
                ASSERT_NE(lane_generation, ep->ext->lane_generation);
                initial_flush_count = m_held_flush_count;

                UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(ep->worker);
                for (i = 0; (i < initial_flush_count) &&
                            (req->send.state.uct_comp.count > 0); ++i) {
                    uct_invoke_completion(m_held_flush_comp, UCS_OK);
                }
                UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(ep->worker);

                EXPECT_GT(m_held_flush_count, initial_flush_count);
                EXPECT_GT(m_replacement_flush_count, 0u);
            } else {
                invalidate_unsupported = true;
            }
        }

        guard.cleanup();
    }

    if (invalidate_unsupported) {
        UCS_TEST_SKIP_R("uct_ep_invalidate is not supported");
    }

    test_recovery(TEST_OP_AM);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_flush_lane_recovery, shm_ib, "shm,ib")

void test_ucp_fault_tolerance::run_initiator_failure()
{
    if (has_any_transport({"ud_v", "ud_x"}) &&
        (get_variant_value() & (TEST_OP_AM | TEST_OP_ALL_LANES_FAILED))) {
        UCS_TEST_SKIP_R("UD transport BUG: local AM or all-lanes invalidation "
                        "leads to assertion failure in ud_ep_purge");
    }

    do_test(FAILURE_SIDE_INITIATOR);
}

void test_ucp_fault_tolerance::run_target_failure()
{
    do_test(FAILURE_SIDE_TARGET);
}

void test_ucp_fault_tolerance::run_probe_gated_recovery()
{
    skip_unless_rc_probe_gate();

    ucs::mock mock;
    mock_recovery_probe(sender().worker(), mock, recovery_probe_count);

    test_am_with_injected_failure(FAILURE_SIDE_TARGET, TEST_OP_AM);

    ucp_ep_h ep = sender().ep(0, INJECTED_EP_INDEX);

    /* Target invalidate shows up on the sender later. Lanes that are not
     * failed yet are not a finished recovery, so wait until the aux probe
     * has been armed and the failed lanes are clear. */
    wait_for_cond([ep]() {
        return (m_probe_count != 0) && (ucp_ep_get_failed_lanes(ep) == 0);
    }, [this]() {
        short_progress_loop();
    });

    ASSERT_EQ(0, ucp_ep_get_failed_lanes(ep))
            << "failed lanes are not recovered";
    EXPECT_NE(0u, m_probe_count)
            << "RC p2p lane recovery completed without arming an aux probe";
}

void test_ucp_fault_tolerance::run_teardown_with_outstanding_probe()
{
    skip_unless_rc_probe_gate();

    ucs::mock mock;
    mock_recovery_probe(sender().worker(), mock, recovery_probe_hold);

    test_am_with_injected_failure(FAILURE_SIDE_INITIATOR, TEST_OP_AM);

    ucp_ep_h ep = sender().ep(0, INJECTED_EP_INDEX);
    if (ucp_ep_get_failed_lanes(ep) == 0) {
        UCS_TEST_SKIP_R("no RC p2p lane was marked failed");
    }

    ASSERT_TRUE(wait_for_recovery_probe_in_flight(
            ep, ucs_get_time() + ucs_time_from_sec(5.0)))
            << "could not catch an aux probe in flight to exercise teardown";

    void *creq = sender().disconnect_nb(0, INJECTED_EP_INDEX,
                                        UCP_EP_CLOSE_FLAG_FORCE);
    mock_invoke_completion(UCS_ERR_CANCELED);
    ASSERT_FALSE(UCS_PTR_IS_ERR(creq))
            << "disconnect failed: "
            << ucs_status_string(UCS_PTR_STATUS(creq));
    if (UCS_PTR_IS_PTR(creq)) {
        EXPECT_EQ(UCS_OK, request_wait(creq));
    }
}

void test_ucp_fault_tolerance::run_worker_flush_during_recovery()
{
    skip_unless_rc_probe_gate();

    m_held_probe_comp = NULL;

    ucs::mock mock;
    mock_recovery_probe(sender().worker(), mock, recovery_probe_hold);

    test_am_with_injected_failure(FAILURE_SIDE_INITIATOR, TEST_OP_AM);

    ucp_ep_h ep = sender().ep(0, INJECTED_EP_INDEX);
    if (ucp_ep_get_failed_lanes(ep) == 0) {
        UCS_TEST_SKIP_R("no RC p2p lane was marked failed");
    }

    ASSERT_TRUE(wait_for_recovery_probe_in_flight(ep, ucs::get_deadline(5.0)))
            << "could not catch an aux recovery probe in flight";

    void *flush_req = sender().flush_worker_nb(0);
    ASSERT_FALSE(UCS_PTR_IS_ERR(flush_req))
            << "worker flush failed: "
            << ucs_status_string(UCS_PTR_STATUS(flush_req));

    ucs_status_t flush_status = UCS_PTR_STATUS(flush_req);
    ucs_time_t deadline       = ucs::get_deadline(1.0);
    while (UCS_PTR_IS_PTR(flush_req) && (flush_status == UCS_INPROGRESS) &&
           (ucs_get_time() < deadline)) {
        short_progress_loop();
        flush_status = ucp_request_check_status(flush_req);
    }

    /*
     * Close the endpoint and release the held probe before checking the
     * result, so the test can clean up even when the regression leaves
     * worker flush incomplete.
     */
    void *close_req = sender().disconnect_nb(0, INJECTED_EP_INDEX,
                                             UCP_EP_CLOSE_FLAG_FORCE);
    mock_invoke_completion(UCS_ERR_CANCELED);
    ASSERT_FALSE(UCS_PTR_IS_ERR(close_req))
            << "disconnect failed: "
            << ucs_status_string(UCS_PTR_STATUS(close_req));
    if (UCS_PTR_IS_PTR(close_req)) {
        EXPECT_EQ(UCS_OK, request_wait(close_req));
    }

    EXPECT_EQ(UCS_OK, flush_status)
            << "idle recovery wireup endpoint blocked worker flush";
    if (UCS_PTR_IS_PTR(flush_req)) {
        EXPECT_EQ(UCS_OK, request_wait(flush_req));
    }
}

void test_ucp_fault_tolerance::run_recovery_retries_exhausted_live_lanes()
{
    skip_unless_rc_probe_gate();

    ucs::mock mock;
    mock_recovery_probe(sender().worker(), mock, recovery_probe_fail);
    test_am_with_injected_failure(FAILURE_SIDE_INITIATOR, TEST_OP_AM);

    ucp_ep_h ep = sender().ep(0, INJECTED_EP_INDEX);
    if (ucp_ep_get_failed_lanes(ep) == 0) {
        UCS_TEST_SKIP_R("no RC p2p lane was marked failed");
    }

    ASSERT_NE(nullptr, ucp_ep_recovery_arg(ep));
    wait_for_cond([ep]() { return ucp_ep_recovery_arg(ep) == NULL; },
                  [this]() { short_progress_loop(); });
    ASSERT_EQ(nullptr, ucp_ep_recovery_arg(ep))
            << "recovery retries were not exhausted";

    EXPECT_EQ(0, total_err_count())
            << "EP was failed even though live lanes remained";
    EXPECT_NE(0, ucp_ep_get_failed_lanes(ep))
            << "failed lanes were cleared without a successful probe";
    EXPECT_EQ(UCS_OK, do_am_send_and_wait(ep, am_msg_size(), true))
            << "data did not flow on live lanes after recovery give-up";
}

#define UCP_FT_TEST(_fixture, _name, ...) \
    UCS_TEST_P(_fixture, _name, __VA_ARGS__) \
    { \
        run_##_name(); \
    }

#define UCP_FT_TESTS(_fixture) \
    UCP_FT_TEST(_fixture, initiator_failure, "MAX_EAGER_LANES=8", \
                "RECOVERY_RETRIES=100") \
    UCP_FT_TEST(_fixture, target_failure, "MAX_EAGER_LANES=8", \
                "RECOVERY_RETRIES=100") \
    UCP_FT_TEST(_fixture, probe_gated_recovery, "MAX_EAGER_LANES=8", \
                "RECOVERY_RETRIES=100") \
    UCP_FT_TEST(_fixture, teardown_with_outstanding_probe, \
                "MAX_EAGER_LANES=8", "RECOVERY_RETRIES=1000") \
    UCP_FT_TEST(_fixture, worker_flush_during_recovery, \
                "MAX_EAGER_LANES=8", "RECOVERY_RETRIES=1000", \
                "KEEPALIVE_INTERVAL=0.1s") \
    UCP_FT_TEST(_fixture, recovery_retries_exhausted_live_lanes, \
                "MAX_EAGER_LANES=8", "RECOVERY_RETRIES=2", \
                "KEEPALIVE_INTERVAL=0.1s")

UCP_FT_TESTS(test_ucp_fault_tolerance)
UCP_FT_TESTS(test_ucp_fault_tolerance_tf)

#undef UCP_FT_TEST
#undef UCP_FT_TESTS

UCP_INSTANTIATE_TEST_CASE(test_ucp_fault_tolerance)
/* cuda_copy detects device memory. RC performs the transfer. */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_fault_tolerance_tf, rcx,
                              "rc_x,cuda_copy")

/* RMA with an IOV datatype restarts its zero-copy request after a lane
 * failure */
class test_ucp_fault_tolerance_iov : public test_ucp_fault_tolerance {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, TEST_OP_PUT, "put");
        add_variant_with_value(variants, UCP_FEATURE_RMA, TEST_OP_GET, "get");
    }

protected:
    bool rma_iov() const override
    {
        return true;
    }
};

/* Every RMA lane carries a fragment, so each invalidated lane restarts the
 * request */
UCS_TEST_P(test_ucp_fault_tolerance_iov, initiator_failure, "MAX_RMA_LANES=8")
{
    run_initiator_failure();
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_fault_tolerance_iov, rcx, "rc_x")

/* A send on a FAILOVER endpoint is canceled locally when the user closes the
 * endpoint or destroys the worker while the send is still pending or in flight.
 * The send must complete once, without a restart on the endpoint which is going
 * away. */
class test_ucp_fault_tolerance_teardown : public test_ucp_fault_tolerance {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_AM, 256, "small");
        add_variant_with_value(variants, UCP_FEATURE_AM, UCS_MBYTE, "large");
    }

protected:
    enum teardown_t {
        TEARDOWN_WORKER_DESTROY, /* Destroy the worker, do not close the ep */
        TEARDOWN_CLOSE,          /* Close the ep gracefully, destroy the worker
                                    before the close completes */
        TEARDOWN_FORCE_CLOSE     /* Close the ep by force, then destroy the
                                    worker */
    };

    void init() override
    {
        ucp_am_handler_param_t param;

        ucp_test::init();

        /* The receiver does not connect back, so only the sender starts
         * the wireup */
        sender().connect(&receiver(), get_ep_params());

        param.field_mask = UCP_AM_HANDLER_PARAM_FIELD_ID |
                           UCP_AM_HANDLER_PARAM_FIELD_CB |
                           UCP_AM_HANDLER_PARAM_FIELD_ARG;
        param.id         = AM_ID;
        param.cb         = am_count_cb;
        param.arg        = this;
        ASSERT_UCS_OK(ucp_worker_set_am_recv_handler(receiver().worker(),
                                                     &param));

        m_sbuf.resize(get_variant_value());
    }

    static ucs_status_t
    am_count_cb(void *arg, const void *header, size_t header_length,
                void *data, size_t length, const ucp_am_recv_param_t *param)
    {
        ++static_cast<test_ucp_fault_tolerance_teardown*>(arg)->m_am_recv_count;
        return UCS_OK;
    }

    static void am_send_cb(void *request, ucs_status_t status, void *user_data)
    {
        test_ucp_fault_tolerance_teardown *self =
                static_cast<test_ucp_fault_tolerance_teardown*>(user_data);
        ucp_request_t *req = static_cast<ucp_request_t*>(request) - 1;

        ++self->m_am_send_count;
        self->m_am_send_status = status;
        /* A restart of the AM marks it as resent */
        self->m_am_restarted   = req->send.msg_proto.am.flags &
                                 UCP_AM_HDR_FLAG_RESEND;
        ucp_request_free(request);
    }

    static bool has_wireup_lane(ucp_ep_h ep)
    {
        ucp_lane_index_t lane;

        for (lane = 0; lane < ucp_ep_num_lanes(ep); ++lane) {
            if (ucp_wireup_ep_test(ucp_ep_get_lane(ep, lane))) {
                return true;
            }
        }

        return false;
    }

    void test_teardown(bool connected, teardown_t teardown)
    {
        ucp_ep_h ep = sender().ep();
        ucp_request_param_t param;
        ucs_status_ptr_t sptr;
        ucp_request_t *req;

        if (connected) {
            /* The receiver gets an AM once the wireup is complete */
            sptr = ucp_am_send_nbx(ep, AM_ID, NULL, 0, m_sbuf.data(),
                                   m_sbuf.size(), &m_req_empty_param);
            ASSERT_UCS_OK(request_wait(sptr));
            wait_for_value(&m_am_recv_count, 1u);
            ASSERT_EQ(1u, m_am_recv_count);
            wait_for_cond([ep]() { return !has_wireup_lane(ep); },
                          [this]() { short_progress_loop(); });
            ASSERT_FALSE(has_wireup_lane(ep));
        }

        param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                             UCP_OP_ATTR_FIELD_USER_DATA;
        param.cb.send      = am_send_cb;
        param.user_data    = this;
        sptr               = ucp_am_send_nbx(ep, AM_ID, NULL, 0, m_sbuf.data(),
                                             m_sbuf.size(), &param);
        ASSERT_FALSE(UCS_PTR_IS_ERR(sptr))
                << ucs_status_string(UCS_PTR_STATUS(sptr));
        if (sptr == NULL) {
            UCS_TEST_SKIP_R("the AM send completed at once");
        }

        req = static_cast<ucp_request_t*>(sptr) - 1;
        if (!connected) {
            /* The receiver does not progress, so the wireup cannot complete */
            ASSERT_TRUE(ucp_wireup_ep_test(ucp_ep_get_lane(ep, req->send.lane)))
                    << "the AM send does not wait for the wireup";
        }

        /* The worker or the close destroys the endpoint */
        sender().revoke_ep();

        if (teardown != TEARDOWN_WORKER_DESTROY) {
            /* Release the close request at once, as applications do */
            param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
            param.flags        = (teardown == TEARDOWN_FORCE_CLOSE) ?
                                 UCP_EP_CLOSE_FLAG_FORCE : 0;
            sptr               = ucp_ep_close_nbx(ep, &param);
            ASSERT_FALSE(UCS_PTR_IS_ERR(sptr))
                    << ucs_status_string(UCS_PTR_STATUS(sptr));
            if (sptr != NULL) {
                ucp_request_free(sptr);
            }
        }

        if (teardown == TEARDOWN_FORCE_CLOSE) {
            /* Let the force close discard the lanes; an in-flight send may
             * complete only when the worker destroys them */
            wait_for_cond([this]() { return m_am_send_count != 0; },
                          [this]() { sender().progress(); }, 1.0);
        }

        {
            /* Both peers go away; the transports may warn about the
             * operations which they release */
            scoped_log_handler slh_warn(wrap_warns_logger);
            scoped_log_handler slh_err(wrap_errors_logger);

            sender().destroy_worker();
            receiver().destroy_worker();
        }

        EXPECT_EQ(1u, m_am_send_count)
                << "the AM send completed " << m_am_send_count << " times";
        if (connected) {
            EXPECT_TRUE((m_am_send_status == UCS_OK) ||
                        (m_am_send_status == UCS_ERR_CANCELED))
                    << ucs_status_string(m_am_send_status);
        } else {
            EXPECT_EQ(UCS_ERR_CANCELED, m_am_send_status)
                    << ucs_status_string(m_am_send_status);
        }

        EXPECT_FALSE(m_am_restarted) << "the canceled AM send was restarted";
    }

    std::vector<char> m_sbuf;
    volatile unsigned m_am_recv_count = 0;
    unsigned          m_am_send_count = 0;
    ucs_status_t      m_am_send_status = UCS_INPROGRESS;
    bool              m_am_restarted   = false;
};

UCS_TEST_P(test_ucp_fault_tolerance_teardown, pending_am_worker_destroy)
{
    test_teardown(false, TEARDOWN_WORKER_DESTROY);
}

UCS_TEST_P(test_ucp_fault_tolerance_teardown, pending_am_close)
{
    test_teardown(false, TEARDOWN_CLOSE);
}

UCS_TEST_P(test_ucp_fault_tolerance_teardown, pending_am_force_close)
{
    test_teardown(false, TEARDOWN_FORCE_CLOSE);
}

UCS_TEST_P(test_ucp_fault_tolerance_teardown, inflight_am_worker_destroy)
{
    test_teardown(true, TEARDOWN_WORKER_DESTROY);
}

UCS_TEST_P(test_ucp_fault_tolerance_teardown, inflight_am_close)
{
    test_teardown(true, TEARDOWN_CLOSE);
}

UCS_TEST_P(test_ucp_fault_tolerance_teardown, inflight_am_force_close)
{
    test_teardown(true, TEARDOWN_FORCE_CLOSE);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_fault_tolerance_teardown, tcp, "tcp")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_fault_tolerance_teardown, rc, "rc_v")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_fault_tolerance_teardown, rcx, "rc_x")

/* Token failover holds a failed lane until the peer returns its token: the
 * operations outstanding on the lane wait to be reposted, and the requests from
 * the pending queue of the lane wait in the recovery queue. */
class test_ucp_ft_tf_hold : public test_ucp_fault_tolerance_tf {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA | UCP_FEATURE_AM,
                               TEST_MSG_SIZE_MEDIUM, "rma");
    }

    test_ucp_ft_tf_hold()
    {
        modify_config("MAX_EAGER_LANES", "8");
        modify_config("RECOVERY_RETRIES", "1000");
        m_self                       = this;
        m_live_transport_comp.func   = live_transport_completion;
        m_live_transport_comp.count  = 1;
        m_live_transport_comp.status = UCS_OK;
    }

protected:
    void cleanup() override
    {
        /* Before the workers and the contexts which own them */
        m_mock.cleanup();
        m_rkey.reset();
        m_lbuf.reset();
        m_rbuf.reset();
        test_ucp_fault_tolerance_tf::cleanup();
    }

    /* Map the buffers of a contiguous 'op_id' of 'size' bytes, and return the
     * lanes which serve it, if they are 'num_lanes' with the protocol 'proto',
     * if given, and token failover can hold the first of them */
    ucp_lane_map_t init_rma(size_t size,
                            ucp_operation_id_t op_id = UCP_OP_ID_PUT,
                            const std::string &proto = "",
                            unsigned num_lanes = 1)
    {
        ucp_worker_h worker                      = sender().worker();
        const ucp_proto_threshold_elem_t *thresh = nullptr;
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_param_t select_param;
        ucp_proto_query_attr_t query_attr;
        ucp_proto_select_t *proto_select;
        ucp_memory_info_t mem_info;
        ucp_lane_index_t lane;
        std::string name;

        flush_workers();
        m_op_id = op_id;
        m_ep    = sender().ep(0, INJECTED_EP_INDEX);
        m_lbuf.reset(new mapped_buffer(size, sender()));
        m_rbuf.reset(new mapped_buffer(size, receiver()));
        /* Assign from an lvalue: ucs::handle has no move assignment */
        ucs::handle<ucp_rkey_h> rkey = m_rbuf->rkey(sender());
        m_rkey = rkey;
        ((op_id == UCP_OP_ID_PUT) ? m_lbuf : m_rbuf)->pattern_fill(m_seed);
        ((op_id == UCP_OP_ID_PUT) ? m_rbuf : m_lbuf)->memset(0);

        proto_select = ucp_proto_select_get(worker, m_ep->cfg_index,
                                            m_rkey->cfg_index, &rkey_cfg_index);
        ucp_memory_info_set_host(&mem_info);
        ucp_proto_select_param_init(&select_param, op_id, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        if (proto_select != nullptr) {
            thresh = ucp_proto_select_lookup(worker, proto_select,
                                             m_ep->cfg_index, rkey_cfg_index,
                                             &select_param, size);
        }

        if ((thresh == nullptr) ||
            (thresh->proto_config.proto->flags & UCP_PROTO_FLAG_INVALID)) {
            UCS_TEST_ABORT("no protocol for " << size << " bytes");
        }

        ucp_proto_config_query(worker, &thresh->proto_config, size,
                               &query_attr);
        name = thresh->proto_config.proto->name;
        if ((!proto.empty() && (name != proto)) ||
            (ucs_popcount(query_attr.lane_map) != num_lanes)) {
            UCS_TEST_SKIP_R(name + " of " + std::to_string(size) +
                            " bytes uses " +
                            std::to_string(ucs_popcount(query_attr.lane_map)) +
                            " lanes");
        }

        m_lane   = ucs_ffs64(query_attr.lane_map);
        m_uct_ep = ucp_ep_get_lane(m_ep, m_lane);
        if (!(ucp_worker_iface(worker, ucp_ep_get_rsc_index(m_ep, m_lane))
                      ->attr_v2.cap.flags & UCT_IFACE_FLAG_V2_QUERY_TOKEN)) {
            UCS_TEST_SKIP_R("token failover is not supported");
        }

        /* Token failover does not hold the last AM lane */
        for (lane = 0; lane < ucp_ep_num_lanes(m_ep); ++lane) {
            if ((lane != m_lane) &&
                (ucp_ep_config(m_ep)->key.lanes[lane].lane_types &
                 UCS_BIT(UCP_LANE_TYPE_AM))) {
                break;
            }
        }

        if (lane == ucp_ep_num_lanes(m_ep)) {
            UCS_TEST_SKIP_R("lane " + std::to_string(unsigned(m_lane)) +
                            " is the last AM lane");
        }

        UCS_TEST_MESSAGE << name << " of " << size << " bytes on lanes 0x"
                         << std::hex << query_attr.lane_map;
        return query_attr.lane_map;
    }

    bool is_delivered() const
    {
        return mem_buffer::compare(m_lbuf->ptr(), m_rbuf->ptr(),
                                   m_lbuf->size(), UCS_MEMORY_TYPE_HOST);
    }

    /* The failed lane is purged, or not held */
    bool purged() const
    {
        return !ucp_ep_tf_is_held(m_ep, m_lane, m_uct_ep) ||
               ucp_ep_recovery_arg(m_ep)->tf[m_lane].purged;
    }

    /* Fail the lane, and post the RMA operation. The lane takes 'posts' RMA
     * operations of the request, which are not delivered, and then has no
     * resources, so the request waits in a pending queue which only the test
     * holds. Wait until the hold moves the request to the recovery queue,
     * before the peer returns the token of the lane. */
    void *post_parked(int posts, const ucp_request_param_t &param)
    {
        uct_iface_ops_t *ops = &m_uct_ep->iface->ops;
        void *req;

        m_rma_posts      = posts;
        m_pending_uct_ep = m_uct_ep;
        m_orig_purge     = ops->ep_pending_purge;
        m_mock.setup(&ops->ep_pending_add, pending_add);
        m_mock.setup(&ops->ep_pending_purge, pending_purge);
        m_mock.setup(&ops->ep_put_zcopy, zcopy<&uct_iface_ops_t::ep_put_zcopy>);
        m_mock.setup(&ops->ep_get_zcopy, zcopy<&uct_iface_ops_t::ep_get_zcopy>);
        m_mock.setup(&ops->ep_get_bcopy, get_bcopy);
        if (uct_ep_invalidate(m_uct_ep, 0) != UCS_OK) {
            UCS_TEST_ABORT("uct_ep_invalidate failed");
        }

        req = (m_op_id == UCP_OP_ID_PUT) ?
                      ucp_put_nbx(m_ep, m_lbuf->ptr(), m_lbuf->size(),
                                  uintptr_t(m_rbuf->ptr()), m_rkey, &param) :
                      ucp_get_nbx(m_ep, m_lbuf->ptr(), m_lbuf->size(),
                                  uintptr_t(m_rbuf->ptr()), m_rkey, &param);
        if (!UCS_PTR_IS_PTR(req) ||
            (m_pending_req != &ucp_req(req)->send.uct)) {
            UCS_TEST_ABORT("request does not wait in the pending queue of lane "
                           << unsigned(m_lane));
        }

        wait_for_cond(
                [this]() { return ucp_ep_tf_is_held(m_ep, m_lane, m_uct_ep); },
                [this]() { progress(); });
        if (purged() || (m_pending_req != NULL)) {
            UCS_TEST_ABORT("lane " << unsigned(m_lane) << " is not held, is"
                           << " purged, or kept the request in its pending"
                           << " queue");
        }

        m_mock.cleanup();
        EXPECT_FALSE(
                ucs_queue_is_empty(&ucp_ep_recovery_arg(m_ep)->tf_pending_q));
        return req;
    }

    /* A request of several fragments posts some of them on the failed lane, and
     * then waits in its pending queue. Token failover moves the request to the
     * recovery queue while the fragments are outstanding on the held lane, and
     * with two lanes, while a fragment is in flight on the other lane. The
     * request must complete once. IB may signal that completion before the
     * HCA has written host memory. */
    void test_parked_rma(ucp_operation_id_t op_id, const std::string &proto,
                         unsigned num_lanes = 1)
    {
        const size_t size          = 32 * UCS_KBYTE;
        const unsigned op          = (op_id == UCP_OP_ID_PUT) ? TEST_OP_PUT :
                                                                TEST_OP_GET;
        const ucp_lane_map_t lanes = init_rma(size, op_id, proto, num_lanes);
        mapped_buffer &dst         = (op == TEST_OP_PUT) ? *m_rbuf : *m_lbuf;
        ucp_lane_index_t live_lane = UCP_NULL_LANE;
        std::vector<uint8_t> zeros(size, 0);
        ucp_request_param_t param;
        ucp_request_t *req;

        /* The restarted request needs another lane */
        get_lanes(op);

        /* The memory handle is registered on every memory domain, so the token
         * purge could send a zero copy fragment again on any lane */
        param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                             UCP_OP_ATTR_FIELD_MEMH;
        param.cb.send      = rma_cb;
        param.memh         = m_lbuf->memh();
        if (num_lanes > 1) {
            live_lane     = ucs_ffs64(lanes & ~UCS_BIT(m_lane));
            m_live_uct_ep = ucp_ep_get_lane(m_ep, live_lane);
            m_mock.setup(&m_live_uct_ep->iface->ops.ep_put_zcopy,
                         zcopy<&uct_iface_ops_t::ep_put_zcopy>);
            m_mock.setup(&m_live_uct_ep->iface->ops.ep_get_zcopy,
                         zcopy<&uct_iface_ops_t::ep_get_zcopy>);
        }

        /* With two lanes, one fragment on the failed lane is enough to leave
         * another one in flight on the live lane */
        req = ucp_req(post_parked((num_lanes == 1) ? 2 : 1, param));
        EXPECT_LT(m_rma_posts, 0) << "posted less fragments on lane "
                                  << unsigned(m_lane);
        if (num_lanes > 1) {
            EXPECT_NE(0u, m_live_count) << "posted no fragment on lane "
                                        << unsigned(live_lane);

            /* Neither the purge nor the replay may restart the request while
             * its fragment is in flight */
            wait_for_cond([this]() { return purged(); },
                          [this]() { progress(); });
            wait_for_cond([this]() { return m_completions != 0; },
                          [this]() { progress(); }, 0.1);
            EXPECT_EQ(0u, m_completions) << "completed while " << m_live_count
                                         << " fragments were in flight on lane "
                                         << unsigned(live_lane);
            for (; (m_live_count > 0) && (m_live_comp->count > 0);
                 --m_live_count) {
                uct_invoke_completion(m_live_comp, UCS_OK);
            }

            EXPECT_EQ(0u, m_live_count) << "completed before " << m_live_count
                                        << " fragments in flight";
        }

        /* The receiver returns the token: the purge, and then the replay. The
         * initiator completion may precede the write to host memory. The data
         * must still arrive, and nothing may write the destination after
         * that. */
        wait_for_cond([this]() { return m_completions != 0; },
                      [this]() { progress(); });
        wait_for_cond([this]() { return is_delivered(); },
                      [this]() { progress(); });
        EXPECT_TRUE(is_delivered()) << "data did not arrive";
        dst.memset(0);
        short_progress_loop();
        EXPECT_EQ(1u, m_completions);
        /* Without assertions, a late completion only decrements the count */
        EXPECT_EQ(0, req->send.state.uct_comp.count)
                << "completed with operations in flight";
        EXPECT_UCS_OK(m_status);
        EXPECT_TRUE(mem_buffer::compare(zeros.data(), dst.ptr(), size,
                                        UCS_MEMORY_TYPE_HOST))
                << "wrote to its destination after it completed";
        ucp_request_free(req + 1);
        EXPECT_EQ(0u, total_err_count());
        test_recovery(op);
    }

    /* Count the completions of the request */
    static void rma_cb(void *request, ucs_status_t status, void *user_data)
    {
        if (m_self->m_completions++ == 0) {
            m_self->m_status = status;
        }
    }

    static ucp_request_t *ucp_req(void *req)
    {
        return static_cast<ucp_request_t*>(req) - 1;
    }

    /* The failed lane takes 'm_rma_posts' more operations, and then has no
     * resources */
    static bool no_resource(uct_ep_h ep)
    {
        return (ep == m_self->m_pending_uct_ep) && (m_self->m_rma_posts-- <= 0);
    }

    /* The transport moved the fragment. The test completes UCP separately. */
    static void live_transport_completion(uct_completion_t *)
    {
    }

    /* A zero copy operation of 'm_live_uct_ep' stays in flight for UCP until
     * the test completes it. The transport still performs the copy: a resumed
     * request does not post this range again. */
    template<uct_ep_put_zcopy_func_t uct_iface_ops_t::*op>
    static ucs_status_t
    zcopy(uct_ep_h ep, const uct_iov_t *iov, size_t iovcnt,
          uint64_t remote_addr, uct_rkey_t rkey, uct_completion_t *comp)
    {
        uct_completion_t *transport_comp;
        ucs_status_t status;

        if (no_resource(ep)) {
            return UCS_ERR_NO_RESOURCE;
        } else if ((ep != m_self->m_live_uct_ep) || (comp == NULL)) {
            return m_self->m_mock.orig_func(&(ep->iface->ops.*op), ep, iov,
                                            iovcnt, remote_addr, rkey, comp);
        }

        transport_comp         = &m_self->m_live_transport_comp;
        transport_comp->func   = live_transport_completion;
        transport_comp->count  = 1;
        transport_comp->status = UCS_OK;
        status = m_self->m_mock.orig_func(&(ep->iface->ops.*op), ep, iov,
                                          iovcnt, remote_addr, rkey,
                                          transport_comp);
        if (UCS_STATUS_IS_ERR(status)) {
            return status;
        }

        m_self->m_live_comp = comp;
        ++m_self->m_live_count;
        return UCS_INPROGRESS;
    }

    static ucs_status_t
    get_bcopy(uct_ep_h ep, uct_unpack_callback_t unpack_cb, void *arg,
              size_t length, uint64_t remote_addr, uct_rkey_t rkey,
              uct_completion_t *comp)
    {
        return no_resource(ep) ? UCS_ERR_NO_RESOURCE :
               m_self->m_mock.orig_func(&ep->iface->ops.ep_get_bcopy, ep,
                                        unpack_cb, arg, length, remote_addr,
                                        rkey, comp);
    }

    static ucs_status_t
    pending_add(uct_ep_h ep, uct_pending_req_t *req, unsigned flags)
    {
        if ((ep != m_self->m_pending_uct_ep) ||
            (m_self->m_pending_req != NULL)) {
            return m_self->m_mock.orig_func(&ep->iface->ops.ep_pending_add, ep,
                                            req, flags);
        }

        m_self->m_pending_req = req;
        return UCS_OK;
    }

    static void
    pending_purge(uct_ep_h ep, uct_pending_purge_callback_t cb, void *arg)
    {
        uct_pending_req_t *req = m_self->m_pending_req;

        if ((ep == m_self->m_pending_uct_ep) && (req != NULL)) {
            m_self->m_pending_req = NULL;
            cb(req, arg);
        }

        m_self->m_orig_purge(ep, cb, arg);
    }

    static test_ucp_ft_tf_hold     *m_self;
    ucs::mock                      m_mock;
    ucp_operation_id_t             m_op_id          = UCP_OP_ID_PUT;
    ucp_ep_h                       m_ep             = NULL;
    ucp_lane_index_t               m_lane           = UCP_NULL_LANE;
    uct_ep_h                       m_uct_ep         = NULL;
    std::unique_ptr<mapped_buffer> m_lbuf, m_rbuf;
    ucs::handle<ucp_rkey_h>        m_rkey;
    /* The failed lane, if only the test holds its pending queue */
    uct_ep_h                       m_pending_uct_ep = NULL;
    uct_pending_req_t              *m_pending_req   = NULL;
    uct_ep_pending_purge_func_t    m_orig_purge     = NULL;
    int                            m_rma_posts      = 0;
    /* The other lane of a request of two lanes */
    uct_ep_h                       m_live_uct_ep    = NULL;
    uct_completion_t               *m_live_comp     = NULL;
    uct_completion_t               m_live_transport_comp;
    unsigned                       m_live_count     = 0;
    /* The completions of the request of test_parked_rma() */
    unsigned                       m_completions    = 0;
    ucs_status_t                   m_status         = UCS_INPROGRESS;
};

test_ucp_ft_tf_hold *test_ucp_ft_tf_hold::m_self = NULL;

/* A put waits in the pending queue of a lane which fails and does not recover.
 * Once the peer returns the token of the lane, the put must be sent on the live
 * lanes. */
UCS_TEST_P(test_ucp_ft_tf_hold, parked_put_lane_down)
{
    ucs::mock probe_mock;

    init_rma(rma_msg_size());
    /* The probes of the rebuilt lane fail, so it does not recover */
    mock_recovery_probe(sender().worker(), probe_mock, recovery_probe_fail);
    EXPECT_UCS_OK(request_wait(post_parked(0, m_req_empty_param)));
    EXPECT_TRUE(is_delivered()) << "put data was not delivered";
    EXPECT_TRUE(ucp_ep_get_failed_lanes(m_ep) & UCS_BIT(m_lane))
            << "lane " << unsigned(m_lane) << " recovered";
    EXPECT_EQ(0, total_err_count());
}

UCS_TEST_P(test_ucp_ft_tf_hold, parked_get_bcopy, "ZCOPY_THRESH=inf")
{
    test_parked_rma(UCP_OP_ID_GET, "get/bcopy");
}

UCS_TEST_P(test_ucp_ft_tf_hold, parked_get_zcopy, "ZCOPY_THRESH=0",
           "RMA_ZCOPY_MAX_SEG_SIZE=8k")
{
    test_parked_rma(UCP_OP_ID_GET, "get/zcopy");
}

UCS_TEST_P(test_ucp_ft_tf_hold, parked_put_zcopy, "RMA_ZCOPY_MAX_SEG_SIZE=8k")
{
    test_parked_rma(UCP_OP_ID_PUT, "put/offload/zcopy");
}

UCS_TEST_P(test_ucp_ft_tf_hold, parked_get_zcopy_2_rails, "ZCOPY_THRESH=0",
           "RMA_ZCOPY_MAX_SEG_SIZE=8k", "MAX_RMA_RAILS=2")
{
    test_parked_rma(UCP_OP_ID_GET, "get/zcopy", 2);
}

UCS_TEST_P(test_ucp_ft_tf_hold, parked_put_zcopy_2_rails,
           "RMA_ZCOPY_MAX_SEG_SIZE=8k", "MAX_RMA_RAILS=2")
{
    test_parked_rma(UCP_OP_ID_PUT, "put/offload/zcopy", 2);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_ft_tf_hold, rcx, "rc_x")
