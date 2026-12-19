/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include <common/test.h>

#include "ucp_test.h"
#include "common/test.h"
#include "common/test_helpers.h"
#include "ucp/ucp_test.h"
#include "test_ucp_wireup.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <memory>
#include <set>

extern "C" {
#include <ucp/wireup/address.h>
#include <ucp/wireup/wireup.h>
#include <ucp/wireup/wireup_cm.h>
#include <ucp/wireup/wireup_ep.h>
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_rkey.h>
#include <ucp/proto/proto_select.inl>
#include <ucs/sys/math.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucs/sys/topo/base/topo_int.h>
#include <uct/base/uct_iface.h>
}

class test_ucp_wireup : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants,
                                  uint64_t features, bool test_all = false);

protected:
    enum {
        TEST_RMA       = UCS_BIT(0),
        TEST_TAG       = UCS_BIT(1),
        TEST_STREAM    = UCS_BIT(2),
        UNIFIED_MODE   = UCS_BIT(3),
        TEST_AMO       = UCS_BIT(4),
        NO_EP_MATCH    = UCS_BIT(5),
        WORKER_ADDR_V2 = UCS_BIT(6)
    };

    typedef uint64_t               elem_type;
    typedef std::vector<elem_type> vec_type;

    static const size_t BUFFER_LENGTH  = 16384;
    static const ucp_datatype_t DT_U64 = ucp_dt_make_contig(sizeof(elem_type));
    static const uint64_t TAG          = 0xdeadbeef;
    static const elem_type SEND_DATA   = 0xdeadbeef12121212ull;

    virtual void init();
    virtual void cleanup();

    void send_nb(ucp_ep_h ep, size_t length, int repeat, std::vector<void*>& reqs,
                 uint64_t send_data = SEND_DATA);

    void send_b(ucp_ep_h ep, size_t length, int repeat,
                uint64_t send_data = SEND_DATA);

    void recv_b(ucp_worker_h worker, ucp_ep_h ep, size_t length, int repeat,
                uint64_t recv_data = SEND_DATA);

    void send_recv(ucp_ep_h send_ep, ucp_worker_h recv_worker, ucp_ep_h recv_ep,
                   size_t vecsize, int repeat);

    void disconnect(ucp_ep_h ep, bool force = false);

    void disconnect(ucp_test::entity &e, bool force = false);

    static void close_completion(void *request, ucs_status_t status,
                                 void *user_data);

    static void send_completion(void *request, ucs_status_t status);

    static void tag_recv_completion(void *request, ucs_status_t status,
                                    ucp_tag_recv_info_t *info);

    void rkeys_cleanup();

    void memhs_cleanup();

    void clear_recv_data();

    void fill_send_data();

    ucp_rkey_h get_rkey(ucp_ep_h ep, ucp_mem_h memh);

    bool ep_iface_has_caps(const entity& e, const std::string& tl,
                           uint64_t caps);

    static void unmap_memh(ucp_mem_h memh, ucp_context_h context);

protected:
    vec_type                               m_send_data;
    vec_type                               m_recv_data;
    ucs::handle<ucp_mem_h, ucp_context_h>  m_memh_sender;
    ucs::handle<ucp_mem_h, ucp_context_h>  m_memh_receiver;
    std::vector< ucs::handle<ucp_rkey_h> > m_rkeys;

private:
    static void stream_recv_completion(void *request, ucs_status_t status,
                                       size_t length);
};

void test_ucp_wireup::get_test_variants(std::vector<ucp_test_variant>& variants,
                                        uint64_t features, bool test_all)
{
    std::vector<ucp_test_param> result;

    if (features & UCP_FEATURE_RMA) {
        add_variant_with_value(variants, UCP_FEATURE_RMA, TEST_RMA, "rma");
        add_variant_with_value(variants, UCP_FEATURE_RMA,
                               TEST_RMA | UNIFIED_MODE, "rma,unified");
        add_variant_with_value(variants, UCP_FEATURE_RMA,
                               TEST_RMA | NO_EP_MATCH, "rma,no_ep_match");
        add_variant_with_value(variants, UCP_FEATURE_RMA,
                               TEST_RMA | UNIFIED_MODE | NO_EP_MATCH,
                               "rma,unified,no_ep_match");
    }

    if (features & UCP_FEATURE_TAG) {
        add_variant_with_value(variants, UCP_FEATURE_TAG, TEST_TAG, "tag");
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | UNIFIED_MODE, "tag,unified");
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | NO_EP_MATCH, "tag,no_ep_match");
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | UNIFIED_MODE | NO_EP_MATCH,
                               "tag,unified,no_ep_match");
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | WORKER_ADDR_V2, "tag,addr_v2");
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | WORKER_ADDR_V2 | UNIFIED_MODE,
                               "tag,unified,addr_v2");
    }

    if (features & UCP_FEATURE_STREAM) {
        add_variant_with_value(variants, UCP_FEATURE_STREAM, TEST_STREAM, "stream");
        add_variant_with_value(variants, UCP_FEATURE_STREAM,
                               TEST_STREAM | UNIFIED_MODE, "stream,unified");
    }

    if (features & (UCP_FEATURE_AMO32 | UCP_FEATURE_AMO64)) {
        add_variant_with_value(variants, UCP_FEATURE_AMO32 | UCP_FEATURE_AMO64,
                               TEST_AMO, "amo");
        add_variant_with_value(variants, UCP_FEATURE_AMO32 | UCP_FEATURE_AMO64,
                               TEST_AMO | NO_EP_MATCH, "amo,no_ep_match");
    }

    if (test_all) {
        uint64_t all_flags = (TEST_TAG | TEST_RMA | TEST_STREAM);
        add_variant_with_value(variants, features, all_flags, "all");
        add_variant_with_value(variants, features, all_flags | UNIFIED_MODE,
                               "all,unified");
    }
}

void test_ucp_wireup::unmap_memh(ucp_mem_h memh, ucp_context_h context)
{
    ucs_status_t status = ucp_mem_unmap(context, memh);
    if (status != UCS_OK) {
        ucs_warn("failed to unmap memory: %s", ucs_status_string(status));
    }
}

void test_ucp_wireup::init()
{
    if (get_variant_value() & UNIFIED_MODE) {
        modify_config("UNIFIED_MODE", "y");
    }

    if (get_variant_value() & WORKER_ADDR_V2) {
        modify_config("ADDRESS_VERSION", "v2");
    }

    ucp_test::init();

    if (get_variant_value() & NO_EP_MATCH) {
        sender().worker()->conn_match_ctx.max_conn_sn   = 0;
        receiver().worker()->conn_match_ctx.max_conn_sn = 0;
    }

    m_send_data.resize(BUFFER_LENGTH, 0);
    m_recv_data.resize(BUFFER_LENGTH + 1, 0);

    if (get_variant_value() & (TEST_RMA | TEST_AMO)) {
        ucs_status_t status;
        ucp_mem_map_params_t params;
        ucp_mem_h memh;

        params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                            UCP_MEM_MAP_PARAM_FIELD_LENGTH |
                            UCP_MEM_MAP_PARAM_FIELD_FLAGS;
        params.address    = &m_recv_data[0];
        params.length     = m_recv_data.size() * sizeof(m_recv_data[0]);
        params.flags      = 0;

        status = ucp_mem_map(sender().ucph(), &params, &memh);
        ASSERT_UCS_OK(status);
        m_memh_sender.reset(memh, unmap_memh, sender().ucph());

        status = ucp_mem_map(receiver().ucph(), &params, &memh);
        ASSERT_UCS_OK(status);
        m_memh_receiver.reset(memh, unmap_memh, receiver().ucph());
    }
}

ucp_rkey_h test_ucp_wireup::get_rkey(ucp_ep_h ep, ucp_mem_h memh)
{
    void *rkey_buffer;
    size_t rkey_size;
    ucs_status_t status;
    ucp_rkey_h rkey;

    if (memh == m_memh_receiver) {
        status = ucp_rkey_pack(receiver().ucph(), memh, &rkey_buffer, &rkey_size);
    } else if (memh == m_memh_sender) {
        status = ucp_rkey_pack(sender().ucph(), memh, &rkey_buffer, &rkey_size);
    } else {
        status = UCS_ERR_INVALID_PARAM;
    }
    ASSERT_UCS_OK(status);

    status = ucp_ep_rkey_unpack(ep, rkey_buffer, &rkey);
    ASSERT_UCS_OK(status);

    ucp_rkey_buffer_release(rkey_buffer);

    return rkey;
}

void test_ucp_wireup::rkeys_cleanup() {
    m_rkeys.clear();
}

void test_ucp_wireup::memhs_cleanup() {
    m_memh_sender.reset();
    m_memh_receiver.reset();
}

void test_ucp_wireup::cleanup() {
    rkeys_cleanup();
    memhs_cleanup();
    ucp_test::cleanup();
}

void test_ucp_wireup::clear_recv_data() {
    std::fill(m_recv_data.begin(), m_recv_data.end(), 0);
}

void test_ucp_wireup::send_nb(ucp_ep_h ep, size_t length, int repeat,
                              std::vector<void*>& reqs, uint64_t send_data)
{
    if (get_variant_value() & TEST_TAG) {
        std::fill(m_send_data.begin(), m_send_data.end(), send_data);
        for (int i = 0; i < repeat; ++i) {
            void *req = ucp_tag_send_nb(ep, &m_send_data[0], length,
                                        DT_U64, TAG, send_completion);
            if (UCS_PTR_IS_PTR(req)) {
                reqs.push_back(req);
            } else {
                ASSERT_UCS_OK(UCS_PTR_STATUS(req));
            }
        }
    } else if (get_variant_value() & TEST_STREAM) {
        std::fill(m_send_data.begin(), m_send_data.end(), send_data);
        for (int i = 0; i < repeat; ++i) {
            void *req = ucp_stream_send_nb(ep, &m_send_data[0], length, DT_U64,
                                           send_completion, 0);
            if (UCS_PTR_IS_PTR(req)) {
                reqs.push_back(req);
            } else {
                ASSERT_UCS_OK(UCS_PTR_STATUS(req));
            }
        }
    } else if (get_variant_value() & TEST_RMA) {
        clear_recv_data();

        ucp_mem_h memh  = (sender().ucph() == ep->worker->context) ?
                            m_memh_receiver : m_memh_sender;
        ucp_rkey_h rkey = get_rkey(ep, memh);

        m_rkeys.push_back(ucs::handle<ucp_rkey_h>(rkey, ucp_rkey_destroy));

        std::fill(m_send_data.begin(), m_send_data.end(), send_data);
        for (int i = 0; i < repeat; ++i) {
            void *req = ucp_put_nb(ep, m_send_data.data(),
                                   length * sizeof(m_send_data[0]),
                                   (uintptr_t)m_recv_data.data(), rkey,
                                   send_completion);
            ASSERT_UCS_PTR_OK(req);
            reqs.push_back(req);
        }

        /* FIXME: using flush here instead of fence, because strong fence
         * implementation is currently blocking and may hang if target side
         * is not progressed. Need to use fence here as soon as strong fence
         * implementation is updated to be non-blocking. */
        ucp_request_param_t param = {};
        void *req = ucp_ep_flush_nbx(ep, &param);
        ASSERT_UCS_PTR_OK(req);
        request_wait(req);

        req = ucp_put_nb(ep, &m_send_data[0], sizeof(m_send_data[0]),
                         (uintptr_t)&m_recv_data[length], rkey,
                         send_completion);
        ASSERT_UCS_PTR_OK(req);
        reqs.push_back(req);
    }
}

void test_ucp_wireup::send_b(ucp_ep_h ep, size_t length, int repeat,
                             uint64_t send_data)
{
    std::vector<void*> reqs;
    send_nb(ep, length, repeat, reqs, send_data);
    requests_wait(reqs);
}

void test_ucp_wireup::recv_b(ucp_worker_h worker, ucp_ep_h ep, size_t length,
                             int repeat, uint64_t recv_data)
{
    if (get_variant_value() & (TEST_TAG | TEST_STREAM)) {
        for (int i = 0; i < repeat; ++i) {
            size_t recv_length;
            void *req;

            clear_recv_data();
            if (get_variant_value() & TEST_TAG) {
                req = ucp_tag_recv_nb(worker, &m_recv_data[0], length, DT_U64,
                                      TAG, (ucp_tag_t)-1, tag_recv_completion);
            } else if (get_variant_value() & TEST_STREAM) {
                req = ucp_stream_recv_nb(ep, &m_recv_data[0], length, DT_U64,
                                         stream_recv_completion, &recv_length,
                                         UCP_STREAM_RECV_FLAG_WAITALL);
            } else {
                req = NULL;
            }
            if (UCS_PTR_IS_PTR(req)) {
                request_wait(req);
            } else {
                ASSERT_UCS_OK(UCS_PTR_STATUS(req));
            }
            EXPECT_EQ(recv_data, m_recv_data[0])
                      << "repeat " << i << "/" << repeat;
            EXPECT_EQ(length,
                      (size_t)std::count(m_recv_data.begin(),
                                         m_recv_data.begin() + length,
                                         recv_data));
        }
    } else if (get_variant_value() & TEST_RMA) {
        wait_for_value(&m_recv_data[length], recv_data);

        ucs_memory_cpu_load_fence();
        vec_type::iterator end = m_recv_data.begin() + length;
        vec_type::iterator it  = std::find_if(m_recv_data.begin(), end,
                                              [recv_data](uint64_t data) {
                                                  return data != recv_data;
                                              });
        uint64_t data          = *it;
        ASSERT_EQ(recv_data, data) << "length " << length
                                   << ", invalid data at index "
                                   << std::distance(m_recv_data.begin(), it)
                                   << ((it == end) ? " (control)" : "");
    }
}

void test_ucp_wireup::send_completion(void *request, ucs_status_t status)
{
}

void test_ucp_wireup::close_completion(void *request, ucs_status_t status,
                                       void *user_data)
{
    ASSERT_UCS_OK(status);
    ASSERT_NE((test_ucp_wireup *)NULL, (test_ucp_wireup *)user_data);
}


void test_ucp_wireup::tag_recv_completion(void *request, ucs_status_t status,
                                          ucp_tag_recv_info_t *info)
{
}

void test_ucp_wireup::stream_recv_completion(void *request, ucs_status_t status,
                                             size_t length)
{
}

void test_ucp_wireup::send_recv(ucp_ep_h send_ep, ucp_worker_h recv_worker,
                                ucp_ep_h recv_ep, size_t length, int repeat)
{
    std::vector<void*> send_reqs;
    static uint64_t next_send_data = 0;
    uint64_t send_data = ++next_send_data;

    send_nb(send_ep, length, repeat, send_reqs, send_data);
    recv_b (recv_worker, recv_ep, length, repeat, send_data);
    requests_wait(send_reqs);
    m_rkeys.clear();
}

void test_ucp_wireup::disconnect(ucp_ep_h ep, bool force) {
    void *req = ep_close_nbx(ep, force ? UCP_EP_CLOSE_FLAG_FORCE : 0);
    if (!UCS_PTR_IS_PTR(req)) {
        ASSERT_UCS_OK(UCS_PTR_STATUS(req));
    }
    request_wait(req);
}

void test_ucp_wireup::disconnect(ucp_test::entity &e, bool force) {
    disconnect(e.revoke_ep(), force);
}

bool test_ucp_wireup::ep_iface_has_caps(const entity& e, const std::string& tl,
                                        uint64_t caps)
{
    ucp_worker_h worker = e.worker();
    ucp_context_h ctx   = worker->context;

    for (unsigned i = 0; i < worker->num_ifaces; ++i) {
        ucp_worker_iface_t *wiface = worker->ifaces[i];

        char* name = ctx->tl_rscs[wiface->rsc_index].tl_rsc.tl_name;
        if ((tl.empty() || !strcmp(name, tl.c_str())) &&
            ucs_test_all_flags(wiface->attr.cap.flags, caps)) {
            return true;
        }
    }

    return false;
}

class test_ucp_wireup_1sided : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_wireup::get_test_variants(variants,
                                           UCP_FEATURE_RMA | UCP_FEATURE_TAG);
    }

    test_ucp_wireup_1sided() {
        for (ucp_lane_index_t i = 0; i < UCP_MAX_LANES; ++i) {
            m_lanes2remote[i] = i;
        }
    }

    ucp_object_version_t address_version() const {
        return (get_variant_value() & WORKER_ADDR_V2) ?
               UCP_OBJECT_VERSION_V2 : UCP_OBJECT_VERSION_V1;
    }

    ucp_lane_index_t m_lanes2remote[UCP_MAX_LANES];

protected:
    /* A send whose callback flushes the endpoint of the send */
    struct flush_send_arg {
        ucp_ep_h     ep;
        ucs_status_t status;
        void         *flush_req;
    };

    static void
    flush_send_cb(void *request, ucs_status_t status, void *user_data)
    {
        flush_send_arg *arg       = static_cast<flush_send_arg*>(user_data);
        ucp_request_param_t param = {};

        arg->status    = status;
        arg->flush_req = ucp_ep_flush_nbx(arg->ep, &param);
    }
};

UCS_TEST_P(test_ucp_wireup_1sided, address) {
    ucs_status_t status;
    size_t size;
    void *buffer;
    std::set<uint8_t> packed_dev_priorities, unpacked_dev_priorities;
    std::set<ucs_sys_device_t> packed_sys_devices, unpacked_sys_devices;
    ucp_rsc_index_t tl;

    ucp_object_version_t addr_v = address_version();
    status = ucp_address_pack(sender().worker(), NULL, &ucp_tl_bitmap_max,
                              UCP_ADDRESS_PACK_FLAGS_ALL, addr_v,
                              m_lanes2remote, UINT_MAX, &size, &buffer);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(buffer != NULL);
    ASSERT_GT(size, 0ul);
    EXPECT_LE(size, 2048ul); /* Expect a reasonable address size */
    EXPECT_EQ(addr_v, sender().ucph()->config.ext.worker_addr_version);

    UCP_TL_BITMAP_FOR_EACH_BIT(tl, &sender().worker()->context->tl_bitmap) {
        const ucp_tl_resource_desc_t &rsc =
                sender().worker()->context->tl_rscs[tl];
        packed_dev_priorities.insert(
                ucp_worker_iface_get_attr(sender().worker(), tl)->priority);
        packed_sys_devices.insert(rsc.tl_rsc.sys_device);
    }

    ucp_unpacked_address unpacked_address;

    status = ucp_address_unpack(sender().worker(), buffer,
                                UCP_ADDRESS_PACK_FLAGS_ALL, &unpacked_address);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(sender().worker()->uuid, unpacked_address.uuid);
#if ENABLE_DEBUG_DATA
    EXPECT_EQ(std::string(ucp_worker_get_address_name(sender().worker())),
              std::string(unpacked_address.name));
#endif
    EXPECT_LE(unpacked_address.address_count,
              static_cast<unsigned>(sender().ucph()->num_tls));

    const ucp_address_entry_t *ae;
    ucp_unpacked_address_for_each(ae, &unpacked_address) {
        unpacked_dev_priorities.insert(ae->iface_attr.priority);
        unpacked_sys_devices.insert(ae->sys_dev);
    }

    /* TODO test addresses */

    ucs_free(unpacked_address.address_list);
    ucs_free(buffer);
    /* Make sure that the packed device priorities are equal to the unpacked
     * device priorities */
    ASSERT_TRUE(packed_dev_priorities == unpacked_dev_priorities);
    ASSERT_TRUE(packed_sys_devices == unpacked_sys_devices);
}

UCS_TEST_P(test_ucp_wireup_1sided, ep_address, "IB_NUM_PATHS?=2") {
    ucs_status_t status;
    size_t size;
    void *buffer;

    sender().connect(&receiver(), get_ep_params());

    status = ucp_address_pack(sender().worker(), sender().ep(),
                              &ucp_tl_bitmap_max, UCP_ADDRESS_PACK_FLAGS_ALL,
                              UCP_OBJECT_VERSION_V1, m_lanes2remote, UINT_MAX,
                              &size, &buffer);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(buffer != NULL);

    ucp_unpacked_address unpacked_address;

    status = ucp_address_unpack(sender().worker(), buffer,
                                UCP_ADDRESS_PACK_FLAGS_ALL, &unpacked_address);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(sender().worker()->uuid, unpacked_address.uuid);
    EXPECT_LE(unpacked_address.address_count,
              static_cast<unsigned>(sender().ucph()->num_tls));

    ucs_free(unpacked_address.address_list);
    ucs_free(buffer);
}

UCS_TEST_P(test_ucp_wireup_1sided, empty_address) {
    ucs_status_t status;
    size_t size;
    void *buffer;

    ucp_object_version_t addr_v = address_version();
    status = ucp_address_pack(sender().worker(), NULL, &ucp_tl_bitmap_min,
                              UCP_ADDRESS_PACK_FLAGS_ALL, addr_v,
                              m_lanes2remote, UINT_MAX, &size, &buffer);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(buffer != NULL);
    ASSERT_GT(size, 0ul);
    EXPECT_EQ(addr_v, sender().ucph()->config.ext.worker_addr_version);

    ucp_unpacked_address unpacked_address;

    status = ucp_address_unpack(sender().worker(), buffer,
                                UCP_ADDRESS_PACK_FLAGS_ALL, &unpacked_address);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(sender().worker()->uuid, unpacked_address.uuid);
#if ENABLE_DEBUG_DATA
    EXPECT_EQ(std::string(ucp_worker_get_address_name(sender().worker())),
              std::string(unpacked_address.name));
#endif
    EXPECT_EQ(0u, unpacked_address.address_count);

    ucs_free(unpacked_address.address_list);
    ucs_free(buffer);
}

UCS_TEST_P(test_ucp_wireup_1sided, one_sided_wireup) {
    sender().connect(&receiver(), get_ep_params());
    send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
    flush_worker(sender());
}

UCS_TEST_P(test_ucp_wireup_1sided, one_sided_wireup_rndv, "RNDV_THRESH=1") {
    sender().connect(&receiver(), get_ep_params());
    send_recv(sender().ep(), receiver().worker(), receiver().ep(), BUFFER_LENGTH, 1);
    if (is_loopback() && (get_variant_value() & TEST_TAG)) {
        /* expect the endpoint to be connected to itself */
        ucp_ep_h ep         = sender().ep();
        ucp_worker_h worker = sender().worker();
        ucp_ep_h ep_by_id;
        ucs_status_t status = ucp_worker_get_ep_by_id(worker,
                                                      ucp_ep_remote_id(ep),
                                                      &ep_by_id);
        ASSERT_EQ(UCS_OK, status);
        EXPECT_EQ(ep, ep_by_id);
    }
    flush_worker(sender());
}

UCS_TEST_P(test_ucp_wireup_1sided, multi_wireup) {
    skip_loopback();

    const size_t count = ucs_max(2, 10 / ucs::test_time_multiplier());
    while (entities().size() < count) {
        create_entity();
    }

    /* connect from sender() to all the rest */
    for (size_t i = 0; i < count; ++i) {
        sender().connect(&entities().at(i), get_ep_params(), i);
    }
}

UCS_TEST_P(test_ucp_wireup_1sided, stress_connect) {
    for (int i = 0; i < 30; ++i) {
        sender().connect(&receiver(), get_ep_params());
        send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1,
                  10000 / (ucs::test_time_multiplier() *
                           ucs::test_time_multiplier()));
        if (!is_loopback()) {
            receiver().connect(&sender(), get_ep_params());
        }

        disconnect(sender());
        if (!is_loopback()) {
            disconnect(receiver());
        }
    }
}

UCS_TEST_P(test_ucp_wireup_1sided, stress_connect2) {
    int max_count = (int)ucs_max(10,
                                 (1000.0 / (ucs::test_time_multiplier() *
                                            ucs::test_time_multiplier())));
    int count     = ucs_min(max_count, max_connections() / 2);

    for (int i = 0; i < count; ++i) {
        sender().connect(&receiver(), get_ep_params());
        send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
        if (!is_loopback()) {
            receiver().connect(&sender(), get_ep_params());
        }

        disconnect(sender());
        if (!is_loopback()) {
            disconnect(receiver());
        }
    }
}

UCS_TEST_P(test_ucp_wireup_1sided, disconnect_nonexistent) {
    skip_loopback();
    sender().connect(&receiver(), get_ep_params());
    disconnect(sender());
    receiver().destroy_worker();
    sender().destroy_worker();
}

UCS_TEST_P(test_ucp_wireup_1sided, disconnect_reconnect,
           /* RNDV requires progress on both sides - sender and receiver */
           "RNDV_THRESH=inf") {
    sender().connect(&receiver(), get_ep_params());
    send_b(sender().ep(), 1000, 1);
    disconnect(sender());
    recv_b(receiver().worker(), receiver().ep(), 1000, 1);

    sender().connect(&receiver(), get_ep_params());
    send_b(sender().ep(), 1000, 1);
    disconnect(sender());
    recv_b(receiver().worker(), receiver().ep(), 1000, 1);
}

UCS_TEST_P(test_ucp_wireup_1sided, send_disconnect_onesided,
           /* RNDV requires progress on both sides - sender and receiver */
           "RNDV_THRESH=inf") {
    sender().connect(&receiver(), get_ep_params());
    send_b(sender().ep(), 1000, 100);
    disconnect(sender());
    recv_b(receiver().worker(), receiver().ep(), 1000, 100);
}

UCS_TEST_P(test_ucp_wireup_1sided, send_disconnect_onesided_nozcopy,
           "ZCOPY_THRESH=-1",
           /* RNDV requires progress on both sides - sender and receiver */
           "RNDV_THRESH=inf") {
    sender().connect(&receiver(), get_ep_params());
    send_b(sender().ep(), 1000, 100);
    disconnect(sender());
    recv_b(receiver().worker(), receiver().ep(), 1000, 100);
}

UCS_TEST_P(test_ucp_wireup_1sided, send_disconnect_onesided_wait,
           /* RNDV requires progress on both sides - sender and receiver */
           "RNDV_THRESH=inf") {
    sender().connect(&receiver(), get_ep_params());
    send_recv(sender().ep(), receiver().worker(), receiver().ep(), 8, 1);
    send_b(sender().ep(), 1000, 200);
    disconnect(sender());
    recv_b(receiver().worker(), receiver().ep(), 1000, 200);
}

UCS_TEST_P(test_ucp_wireup_1sided, send_disconnect_reply1) {
    sender().connect(&receiver(), get_ep_params());
    if (!is_loopback()) {
        receiver().connect(&sender(), get_ep_params());
    }

    send_b(sender().ep(), 8, 1);
    if (!is_loopback()) {
        disconnect(sender());
    }

    recv_b(receiver().worker(), receiver().ep(), 8, 1);
    send_b(receiver().ep(), 8, 1);
    disconnect(receiver());
    recv_b(sender().worker(), sender().ep(), 8, 1);
}

UCS_TEST_P(test_ucp_wireup_1sided, send_disconnect_reply2) {
    sender().connect(&receiver(), get_ep_params());

    send_b(sender().ep(), 8, 1);
    if (!is_loopback()) {
        disconnect(sender());
    }
    recv_b(receiver().worker(), receiver().ep(),  8, 1);

    if (!is_loopback()) {
        receiver().connect(&sender(), get_ep_params());
    }

    send_b(receiver().ep(), 8, 1);
    disconnect(receiver());
    recv_b(sender().worker(), receiver().ep(), 8, 1);
}


// Cannot disconnect only one side when using self (using the same ep)
UCS_TEST_SKIP_COND_P(test_ucp_wireup_1sided, disconnect_nb_onesided, is_self()) {
    sender().connect(&receiver(), get_ep_params());

    std::vector<void*> sreqs;
    send_nb(sender().ep(), 1000, 1000, sreqs);

    void *req = sender().disconnect_nb();
    ucs_time_t deadline = ucs::get_deadline();
    while (!is_request_completed(req) && (ucs_get_time() < deadline)) {
        progress();
    }

    sender().close_ep_req_free(req);

    recv_b(receiver().worker(), receiver().ep(), 1000, 1000);
    requests_wait(sreqs);
}

UCS_TEST_P(test_ucp_wireup_1sided, multi_ep_1sided) {
    const unsigned count = 10;

    for (unsigned i = 0; i < count; ++i) {
        sender().connect(&receiver(), get_ep_params(), i);
    }

    for (unsigned i = 0; i < count; ++i) {
        send_recv(sender().ep(0, i), receiver().worker(), receiver().ep(), 8, 1);
    }
}

/* The wireup ACK is sent on the AM lane before any protocol selects it, so its
 * iface has to be progressed already during wireup, without waiting for a data
 * operation to be issued. */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_1sided, am_lane_iface_activation,
                     !is_proto_enabled())
{
    sender().connect(&receiver(), get_ep_params());

    ucp_ep_h ep                 = sender().ep();
    const ucp_lane_index_t lane = ucp_ep_get_am_lane(ep);
    if (lane == UCP_NULL_LANE) {
        /* RMA variants over transports which need no AM emulation */
        UCS_TEST_SKIP_R("endpoint has no AM lane");
    }

    /* Only the AM lane aliasing the CM lane has no resource, which cannot
     * happen when connecting by worker address */
    const ucp_rsc_index_t rsc_index = ucp_ep_get_rsc_index(ep, lane);
    ASSERT_NE(UCP_NULL_RESOURCE, rsc_index);

    ucp_worker_iface_t *wiface = ucp_worker_iface(sender().worker(), rsc_index);
    ASSERT_TRUE(ucp_worker_iface_is_activated(wiface));

    flush_worker(sender());
    disconnect(sender());
}

/* A send which waits for the wireup in a pending queue is replayed when the
 * lanes are connected, with flushes of the endpoint blocked. A send which
 * completes when it is posted calls its callback from the replay, so a flush
 * issued there must start after the replay, and complete. */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_1sided, flush_from_replayed_send_cb,
                     !(get_variant_value() & TEST_TAG)) {
    flush_send_arg arg = {NULL, UCS_INPROGRESS, NULL};
    ucp_request_param_t param;
    void *req;

    sender().connect(&receiver(), get_ep_params());

    arg.ep             = sender().ep();
    m_send_data[0]     = SEND_DATA;
    param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK |
                         UCP_OP_ATTR_FIELD_USER_DATA |
                         UCP_OP_ATTR_FIELD_DATATYPE;
    param.cb.send      = flush_send_cb;
    param.user_data    = &arg;
    param.datatype     = DT_U64;
    req = ucp_tag_send_nbx(arg.ep, m_send_data.data(), 1, TAG, &param);
    ASSERT_UCS_PTR_OK(req);

    /* Before a skip as well: a message left unmatched makes the cleanup warn */
    recv_b(receiver().worker(), receiver().ep(), 1, 1);
    if (req == NULL) {
        UCS_TEST_SKIP_R("the send did not wait for the wireup");
    }

    EXPECT_EQ(UCS_OK, request_wait(req));
    EXPECT_EQ(UCS_OK, arg.status);
    EXPECT_EQ(UCS_OK, request_wait(arg.flush_req));
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_wireup_1sided)

class test_ucp_wireup_2sided : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_wireup::get_test_variants(variants, UCP_FEATURE_RMA |
                                           UCP_FEATURE_TAG | UCP_FEATURE_STREAM);
    }

protected:
    void test_connect_loopback(bool delay_before_connect, bool enable_loopback);
};

UCS_TEST_P(test_ucp_wireup_2sided, two_sided_wireup) {
    sender().connect(&receiver(), get_ep_params());
    if (!is_loopback()) {
        receiver().connect(&sender(), get_ep_params());
    }

    send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
    flush_worker(sender());
    send_recv(receiver().ep(), sender().worker(), sender().ep(), 1, 1);
    flush_worker(receiver());
}

void test_ucp_wireup_2sided::test_connect_loopback(bool delay_before_connect,
                                                   bool enable_loopback) {
    ucp_ep_params_t params = test_ucp_wireup::get_ep_params();
    if (!enable_loopback) {
        params.field_mask |= UCP_EP_PARAM_FIELD_FLAGS;
        params.flags      |= UCP_EP_PARAMS_FLAGS_NO_LOOPBACK;
    }

    for (int i = 0; i < 5; ++i) {
        int base_index = i * 2;
        sender().connect(&sender(), params, base_index);
        ucp_ep_h ep1 = sender().ep(0, base_index);

        if (delay_before_connect) {
            /* let one side create ep */
            short_progress_loop(0);
        }

        sender().connect(&sender(), params, base_index + 1);
        ucp_ep_h ep2 = sender().ep(0, base_index + 1);

        EXPECT_NE(ep1, ep2);

        if (get_variant_value() & TEST_STREAM) {
            uint64_t data1 = (base_index * 10) + 1;
            uint64_t data2 = (base_index * 10) + 2;

            send_b(ep1, 1, 1, data1);
            send_b(ep2, 1, 1, data2);

            if (enable_loopback) {
                /* self-send - each ep receives what was sent on it */
                recv_b(sender().worker(), ep1, 1, 1, data1);
                recv_b(sender().worker(), ep2, 1, 1, data2);
            } else {
                /* cross-send - each ep receives what was sent on the other ep */
                recv_b(sender().worker(), ep1, 1, 1, data2);
                recv_b(sender().worker(), ep2, 1, 1, data1);
            }
        }
    }
    flush_worker(sender());
}

UCS_TEST_P(test_ucp_wireup_2sided, loopback) {
    test_connect_loopback(false, true);
}

UCS_TEST_P(test_ucp_wireup_2sided, loopback_with_delay) {
    test_connect_loopback(true, true);
}

UCS_TEST_P(test_ucp_wireup_2sided, no_loopback) {
    test_connect_loopback(false, false);
}

UCS_TEST_P(test_ucp_wireup_2sided, no_loopback_with_delay) {
    test_connect_loopback(true, false);
}

UCS_TEST_SKIP_COND_P(test_ucp_wireup_2sided, async_connect,
                     !(get_variant_ctx_params().features & UCP_FEATURE_TAG)) {
    sender().connect(&receiver(), get_ep_params());
    ucp_ep_h send_ep = sender().ep();
    std::vector<void *> reqs;

    reqs.push_back(ucp_tag_send_nb(send_ep, NULL, 0, DT_U64, 1, send_completion));
    EXPECT_FALSE(UCS_PTR_IS_ERR(reqs.back()));

    ucs_time_t deadline = ucs::get_deadline();
    /* waiting of async reply on wireup without calling progress on receiver */
    while(!(send_ep->flags & UCP_EP_FLAG_LOCAL_CONNECTED) &&
          (ucs_get_time() < deadline)) {
        ucp_worker_progress(sender().worker());
        ucp_worker_progress(receiver().worker());
    }

    reqs.push_back(ucp_tag_recv_nb(receiver().worker(), NULL, 0, DT_U64, 1,
                                   (ucp_tag_t)-1, tag_recv_completion));
    EXPECT_FALSE(UCS_PTR_IS_ERR(reqs.back()));
    requests_wait(reqs);
}

UCS_TEST_P(test_ucp_wireup_2sided, connect_disconnect) {
    sender().connect(&receiver(), get_ep_params());
    if (!is_loopback()) {
        receiver().connect(&sender(), get_ep_params());
    }
    disconnect(sender());
    if (!is_loopback()) {
        disconnect(receiver());
    }
}

UCS_TEST_P(test_ucp_wireup_2sided, close_nbx_callback) {
    sender().connect(&receiver(), get_ep_params());
    if (!is_loopback()) {
        receiver().connect(&sender(), get_ep_params());
    }

    std::vector<void *> reqs;
    ucp_request_param_t param;

    param.op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK  |
                         UCP_OP_ATTR_FIELD_USER_DATA |
                         UCP_OP_ATTR_FLAG_NO_IMM_CMPL;
    param.cb.send      = close_completion;
    param.user_data    = this;

    reqs.push_back(ucp_ep_close_nbx(sender().revoke_ep(), &param));
    EXPECT_FALSE(UCS_PTR_IS_ERR(reqs.back()));

    if (!is_loopback()) {
        reqs.push_back(ucp_ep_close_nbx(receiver().revoke_ep(), &param));
        EXPECT_FALSE(UCS_PTR_IS_ERR(reqs.back()));
    }

    requests_wait(reqs);
}

UCS_TEST_P(test_ucp_wireup_2sided, multi_ep_2sided) {
    const unsigned count = 10;

    for (unsigned j = 0; j < 4; ++j) {

        unsigned offset = j * count;

        for (unsigned i = 0; i < count; ++i) {
            unsigned ep_idx = offset + i;
            sender().connect(&receiver(), get_ep_params(), ep_idx);
            if (!is_loopback()) {
                receiver().connect(&sender(), get_ep_params(), ep_idx);
            }
            UCS_TEST_MESSAGE << "iteration " << j << " pair " << i << ": " <<
                            sender().ep(0, ep_idx) << " <--> " << receiver().ep(0, ep_idx);
        }

        for (unsigned i = 0; i < count; ++i) {
            unsigned ep_idx = offset + i;
            send_recv(sender().ep(0, ep_idx), receiver().worker(),
                      receiver().ep(0, ep_idx), 8, 1);
            send_recv(receiver().ep(0, ep_idx), sender().worker(),
                      sender().ep(0, ep_idx), 8, 1);
        }

        short_progress_loop(0);
    }
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_wireup_2sided)
/* Test use tcp as AUX transport */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_2sided,
                              tcp_aux, "tcp,rc_verbs")

class test_ucp_wireup_errh_peer : public test_ucp_wireup_1sided
{
public:
    virtual ucp_ep_params_t get_ep_params() {
        ucp_ep_params_t params = test_ucp_wireup::get_ep_params();
        params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                 UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_PEER;
        params.err_handler.cb  = err_cb;
        params.err_handler.arg = NULL;
        return params;
    }

    virtual void init() {
        test_ucp_wireup::init();
        skip_loopback();
    }

    static void err_cb(void *, ucp_ep_h, ucs_status_t) {}

    void force_close_simultaneous_connect(bool close_winner)
    {
        if (get_variant_value() & NO_EP_MATCH) {
            UCS_TEST_SKIP_R("simultaneous connect requires EP matching");
        }

        /* The connection request of the worker with the lower UUID is
         * accepted by the peer and the other request is ignored. Either way
         * the receiving EP is bound to the requesting EP, so force close the
         * requesting EP before its request is handled */
        bool sender_wins = sender().worker()->uuid < receiver().worker()->uuid;
        entity &winner   = sender_wins ? sender() : receiver();
        entity &peer     = sender_wins ? receiver() : sender();
        entity &closer   = close_winner ? winner : peer;
        entity &other    = close_winner ? peer : winner;

        winner.connect(&peer, get_ep_params());
        peer.connect(&winner, get_ep_params());
        disconnect(closer, true);

        closer.connect(&other, get_ep_params());
        if (get_variant_value() & TEST_TAG) {
            send_recv(closer.ep(), other.worker(), NULL, 1, 1);
        }
        flush_worker(closer);
        disconnect(other, true);
    }

    static ssize_t wireup_am_bcopy_conn_reset(uct_ep_h ep, uint8_t id,
                                              uct_pack_callback_t pack_cb,
                                              void *arg, unsigned flags)
    {
        if (id != UCP_AM_ID_WIREUP) {
            return m_orig_am_bcopy(ep, id, pack_cb, arg, flags);
        }

        /* Report the error from the send call, as tcp does on a broken
         * socket */
        ++m_wireup_send_errors;
        uct_iface_handle_ep_err(ep->iface, ep, UCS_ERR_CONNECTION_RESET);
        return UCS_ERR_ENDPOINT_TIMEOUT;
    }

    static void mock_wireup_msg_am_bcopy(ucp_ep_h ep, ucs::mock &mock)
    {
        ucp_wireup_ep_t *wireup_ep = ucp_wireup_ep(
                ucp_ep_get_lane(ep, ucp_ep_get_wireup_msg_lane(ep)));
        uct_iface_h iface;

        ASSERT_TRUE(wireup_ep != NULL);
        iface           = ucp_wireup_ep_get_msg_ep(wireup_ep)->iface;
        m_orig_am_bcopy = iface->ops.ep_am_bcopy;
        mock.setup(&iface->ops.ep_am_bcopy, wireup_am_bcopy_conn_reset);
    }

    static uct_ep_am_bcopy_func_t m_orig_am_bcopy;
    static volatile unsigned m_wireup_send_errors;
};

uct_ep_am_bcopy_func_t test_ucp_wireup_errh_peer::m_orig_am_bcopy = NULL;
volatile unsigned test_ucp_wireup_errh_peer::m_wireup_send_errors = 0;

UCS_TEST_P(test_ucp_wireup_errh_peer, msg_after_ep_create) {
    receiver().connect(&sender(), get_ep_params());

    sender().connect(&receiver(), get_ep_params());
    send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
    flush_worker(sender());
}

UCS_TEST_P(test_ucp_wireup_errh_peer, msg_before_ep_create) {

    sender().connect(&receiver(), get_ep_params());
    send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
    flush_worker(sender());

    receiver().connect(&sender(), get_ep_params());

    send_recv(receiver().ep(), sender().worker(), receiver().ep(), 1, 1);
    flush_worker(receiver());
}

UCS_TEST_P(test_ucp_wireup_errh_peer, stress_connect_force_disconnect) {
    int max_count = (int)ucs_max(10,
                                 (1000.0 / (ucs::test_time_multiplier() *
                                            ucs::test_time_multiplier())));
    int count     = (get_variant_value() & NO_EP_MATCH) ?
                    ucs_min(max_count, max_connections() / 2) : max_count;

    for (int i = 0; i < count; ++i) {
        sender().connect(&receiver(), get_ep_params());
        send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
        if (!is_loopback()) {
            receiver().connect(&sender(), get_ep_params());
            send_recv(receiver().ep(), sender().worker(), sender().ep(), 1, 1);
        }

        flush_worker(sender());
        flush_worker(receiver());

        disconnect(sender(), true);
        if (!is_loopback()) {
            disconnect(receiver(), true);
        }
    }
}

UCS_TEST_P(test_ucp_wireup_errh_peer, force_close_simultaneous_connect_winner) {
    force_close_simultaneous_connect(true);
}

UCS_TEST_P(test_ucp_wireup_errh_peer, force_close_simultaneous_connect_peer) {
    force_close_simultaneous_connect(false);
}

UCS_TEST_P(test_ucp_wireup_errh_peer, pending_wireup_msg_send_error,
           "WIREUP_VIA_AM_LANE=y") {
    if (!has_transport("tcp")) {
        UCS_TEST_SKIP_R("wireup message is pending only on connecting tcp");
    }

    /* The wireup request stays pending on the wireup EP of the AM lane until
     * the tcp connection is established, then it is sent from the tcp pending
     * queue */
    sender().connect(&receiver(), get_ep_params());

    {
        scoped_log_handler slh(wrap_errors_logger);
        ucs::mock mock;

        m_wireup_send_errors = 0;
        ASSERT_NO_FATAL_FAILURE(mock_wireup_msg_am_bcopy(sender().ep(), mock));
        wait_for_value(&m_wireup_send_errors, 1u);
    }

    EXPECT_EQ(1u, m_wireup_send_errors);
    EXPECT_TRUE(sender().ep()->flags & UCP_EP_FLAG_FAILED);
    disconnect(sender(), true);
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_wireup_errh_peer)

class test_ucp_wireup_errh_peer_self : public test_ucp_wireup_errh_peer
{
public:
    void init() override {
        test_ucp_wireup::init();
    }
};

UCS_TEST_P(test_ucp_wireup_errh_peer_self, config)
{
    ucp_ep_params_t ep_params = get_ep_params();
    ucp_address_t *address;
    ucp_ep_h ep;
    size_t address_length;
    ucs_status_t status;

    EXPECT_FALSE(ep_iface_has_caps(sender(), "self",
                                   UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE));

    status = ucp_worker_get_address(receiver().worker(), &address,
                                    &address_length);
    ASSERT_UCS_OK(status);

    ep_params.field_mask |= UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
    ep_params.address     = address;
    {
        scoped_log_handler slh(hide_errors_logger);
        status = ucp_ep_create(sender().worker(), &ep_params, &ep);
    }

    ucp_worker_release_address(receiver().worker(), address);
    ASSERT_UCS_OK(status);

    const ucp_ep_config_key_t &key = ucp_ep_config(ep)->key;
    EXPECT_EQ(UCP_ERR_HANDLING_MODE_PEER, key.err_mode);
    EXPECT_TRUE(key.flags & UCP_EP_CONFIG_KEY_FLAG_SELF);
    EXPECT_GT(key.num_lanes, 0);
    for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
        EXPECT_STREQ("self", ucp_ep_get_tl_rsc(ep, lane)->tl_name);
    }

    disconnect(ep);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_errh_peer_self, self, "self")

class test_ucp_wireup_fallback : public test_ucp_wireup {
public:
    test_ucp_wireup_fallback() {
        m_num_lanes = 0;
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_wireup::get_test_variants(variants, UCP_FEATURE_RMA |
                                           UCP_FEATURE_TAG | UCP_FEATURE_STREAM);
    }

    void init() {
        /* do nothing */
    }

    void cleanup() {
        /* do nothing */
    }

    bool check_scalable_tls(const ucp_worker_h worker, size_t est_num_eps) {
        bool has_scalable_tls = false;
        ucp_rsc_index_t rsc_index;

        UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &worker->context->tl_bitmap) {
            ucp_md_index_t md_index         = worker->context->tl_rscs[rsc_index].md_index;
            const uct_md_attr_v2_t *md_attr = &worker->context->tl_mds[md_index].attr;

            if ((worker->context->tl_rscs[rsc_index].flags & UCP_TL_RSC_FLAG_AUX) ||
                (md_attr->flags & UCT_MD_FLAG_SOCKADDR) ||
                (worker->context->tl_rscs[rsc_index].tl_rsc.dev_type == UCT_DEVICE_TYPE_ACC)) {
                // Skip TLs for wireup and CM and acceleration TLs
                continue;
            }

            size_t max_num_eps =
                    ucp_worker_iface_get_attr(worker, rsc_index)->max_num_eps;

            if ((est_num_eps == 1) && (max_num_eps != UCS_ULUNITS_INF)) {
                m_max_num_eps.insert(max_num_eps);
            }

            if (max_num_eps >= est_num_eps) {
                EXPECT_TRUE(UCS_STATIC_BITMAP_GET(worker->scalable_tl_bitmap,
                                                  rsc_index));
                has_scalable_tls = true;
            } else {
                EXPECT_FALSE(UCS_STATIC_BITMAP_GET(worker->scalable_tl_bitmap,
                                                   rsc_index));
            }
        }

        return has_scalable_tls;
    }

    bool test_est_num_eps_fallback(size_t est_num_eps) {
        size_t num_lanes = 0;
        bool res         = true;
        bool has_only_unscalable;

        UCS_TEST_MESSAGE << "Testing " << est_num_eps << " number of EPs";
        modify_config("NUM_EPS", ucs::to_string(est_num_eps).c_str());
        test_ucp_wireup::init();

        sender().connect(&receiver(), get_ep_params());
        if (!is_loopback()) {
            receiver().connect(&sender(), get_ep_params());
        }
        send_recv(sender().ep(), receiver().worker(), receiver().ep(), 1, 1);
        flush_worker(sender());

        has_only_unscalable = !check_scalable_tls(sender().worker(),
                                                  est_num_eps);

        for (ucp_lane_index_t lane = 0;
             lane < ucp_ep_num_lanes(sender().ep()); lane++) {
            uct_ep_h uct_ep = ucp_ep_get_lane(sender().ep(), lane);
            if (uct_ep == NULL) {
                continue;
            }

            uct_iface_attr_t iface_attr;
            ucs_status_t status = uct_iface_query(uct_ep->iface, &iface_attr);
            ASSERT_UCS_OK(status);

            num_lanes++;

            if (!has_only_unscalable && (iface_attr.max_num_eps < est_num_eps)) {
                res = false;
                goto out;
            }
        }

out:
        test_ucp_wireup::cleanup();

        if (est_num_eps == 1) {
            m_num_lanes = num_lanes;
        } else if (has_only_unscalable) {
            /* If has only unscalable transports, check that the number of
             * lanes is the same as for the case when "est_num_eps == 1" */
            res = (num_lanes == m_num_lanes);
        }

        return res;
    }

protected:
    std::set<size_t> m_max_num_eps;

private:

    /* The number of lanes activated for the case when "est_num_eps == 1" */
    size_t m_num_lanes;
};

UCS_TEST_P(test_ucp_wireup_fallback, est_num_eps_fallback) {
    EXPECT_TRUE(test_est_num_eps_fallback(1));

    for (auto max_num_eps : m_max_num_eps) {
        if (max_num_eps > 1) {
            EXPECT_TRUE(test_est_num_eps_fallback(max_num_eps - 1));
        }

        EXPECT_TRUE(test_est_num_eps_fallback(max_num_eps));
        EXPECT_TRUE(test_est_num_eps_fallback(max_num_eps + 1));
    }
}

/* Test fallback from RC to UD, since RC isn't scalable enough
 * as its iface max_num_eps attribute = 256 by default */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback,
                              rc_ud, "rc_x,rc_v,ud_x,ud_v")
/* Test fallback selection of UD only TLs, since TCP shouldn't
 * be used for any lanes */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback,
                              ud_tcp, "ud_x,ud_v,tcp")
/* Test two scalable enough transports */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback,
                              dc_ud, "dc_x,ud_x,ud_v")
/* Test unscalable transports only */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback,
                              rc, "rc_x,rc_v")
/* Test all available IB transports */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback,
                              ib, "ib")
/* Test on TCP only */
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback,
                              tcp, "tcp")

class test_ucp_wireup_unified : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | UNIFIED_MODE, "uni");
    }

    bool context_has_tls(ucp_context_h ctx, const std::string& tl,
                         ucp_rsc_index_t md_idx)
    {
        for (ucp_rsc_index_t idx = 0; idx < ctx->num_tls; ++idx) {
            if (ctx->tl_rscs[idx].md_index != md_idx) {
                continue;
            }

            if (!strcmp(ctx->tl_rscs[idx].tl_rsc.tl_name, tl.c_str())) {
                return true;
            }
        }

        return false;
    }

    bool worker_has_tls(ucp_worker_h worker, const std::string& tl,
                        ucp_rsc_index_t md_idx)
    {
        ucp_context_h ctx = worker->context;

        for (unsigned i = 0; i < worker->num_ifaces; ++i) {
            ucp_worker_iface_t *wiface = worker->ifaces[i];
            ucp_rsc_index_t md_idx_it  = ctx->tl_rscs[wiface->rsc_index].md_index;

            if (md_idx_it != md_idx) {
                continue;
            }

            char* name = ctx->tl_rscs[wiface->rsc_index].tl_rsc.tl_name;
            if (!strcmp(name, tl.c_str())) {
                return true;
            }
        }

        return false;
    }

    void check_unified_ifaces(entity *e,
                              const std::string& better_tl,
                              const std::string& tl)
    {
        ucp_context_h ctx   = e->ucph();
        ucp_worker_h worker = e->worker();

        for (ucp_rsc_index_t i = 0; i < ctx->num_mds; ++i) {
            if (!(context_has_tls(ctx, better_tl, i) &&
                  context_has_tls(ctx, tl, i))) {
               continue;
            }

            ASSERT_TRUE(ctx->num_tls > worker->num_ifaces);
            EXPECT_TRUE(worker_has_tls(worker, better_tl, i)) <<
                " transport " << better_tl << " should not be closed";
            EXPECT_FALSE(worker_has_tls(worker, tl, i)) <<
                " transport " << tl << " should be closed";
        }
    }
};


UCS_TEST_P(test_ucp_wireup_unified, select_best_ifaces)
{
    // Accelerated transports have better performance characteristics than their
    // verbs counterparts. Check that corresponding verbs transports are not used
    // by workers in unified mode.
    check_unified_ifaces(&sender(), "rc_mlx5", "rc_verbs");
    check_unified_ifaces(&sender(), "ud_mlx5", "ud_verbs");

    // RC and DC has similar capabilities, but RC has better latency while
    // estimated number of endpoints is relatively small.
    // sender() is created with 1 ep, so RC should be selected over DC.
    check_unified_ifaces(&sender(), "rc_mlx5", "dc_mlx5");

    // Set some big enough number of endpoints for DC to be more performance
    // efficient than RC. Now check that DC is selected over RC.
    modify_config("NUM_EPS", "1000");
    entity *e = create_entity();
    check_unified_ifaces(e, "dc_mlx5", "rc_mlx5");
    EXPECT_FALSE(ep_iface_has_caps(sender(), "dc_mlx5",
                 UCT_IFACE_FLAG_EP_CHECK));
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_unified, rc, "rc")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_unified, ud, "ud")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_unified, rc_dc, "rc,dc")

class select_ep_transport : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, TEST_RMA, "rma");
    }

    const char *rma_transport(const entity *e)
    {
        const ucp_ep_config_t *config = ucp_ep_config(e->ep());
        ucp_lane_index_t lane_index   = config->key.rma_lanes[0];
        return (lane_index != UCP_NULL_LANE) ?
                       ucp_ep_get_tl_rsc(e->ep(), lane_index)->tl_name :
                       NULL;
    }

    void verify_symmetric_tl_selection(const std::string &num_eps1,
                                       const std::string &num_eps2)
    {
        /* First context initialized with num_eps above threshold */
        modify_config("NUM_EPS", num_eps1);
        entity *e1 = create_entity();

        /* Second context initialized with num_eps below threshold */
        modify_config("NUM_EPS", num_eps2);
        entity *e2 = create_entity();

        e1->connect(e2, get_ep_params());
        e2->connect(e1, get_ep_params());

        auto tl1 = rma_transport(e1);
        auto tl2 = rma_transport(e2);

        /* Verify that selection is the same for both eps */
        ASSERT_EQ(!tl1, !tl2);
        if (tl1 != NULL) {
            ASSERT_STREQ(tl1, tl2);
        }
    }
};

UCS_TEST_P(select_ep_transport, fp8_modify_result_v2)
{
    /* num_eps threshold for selecting DC over RC is 60 */
    modify_config("ADDRESS_VERSION", "v2");
    verify_symmetric_tl_selection("65", "55");
}

UCP_INSTANTIATE_TEST_CASE_TLS(select_ep_transport, ib, "ib")
UCP_INSTANTIATE_TEST_CASE_TLS(select_ep_transport, ib_shm, "ib,shm")
UCP_INSTANTIATE_TEST_CASE_TLS(select_ep_transport, all, "all")


class select_transport_rndv : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_TAG, TEST_TAG, "tag");
    }
};

/* This test checks that DC transport is selected for scaled communication,
 * even if RNDV_PUT is disabled (default behavior) */
UCS_TEST_P(select_transport_rndv, select_dc, "NUM_EPS=300")
{
    ucs::scoped_setenv max_num_eps("UCX_RC_MAX_NUM_EPS", "1024");
    ucp_test_base::entity *e1 = create_entity();

    if (!has_resource(*e1, "dc_mlx5")) {
        UCS_TEST_SKIP_R("dc_mlx5 transport is not present");
    }

    e1->connect(&receiver(), get_ep_params());
    const ucp_ep_config_t *config = ucp_ep_config(e1->ep());
    ucp_lane_index_t lane_index   = config->key.rma_bw_lanes[0];
    const char *transport = ucp_ep_get_tl_rsc(e1->ep(), lane_index)->tl_name;

    ASSERT_STREQ(transport, "dc_mlx5");
}

UCP_INSTANTIATE_TEST_CASE_TLS(select_transport_rndv, ib, "ib")

class select_transport_rma_bw : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, TEST_RMA, "rma");
    }
};

UCS_TEST_P(select_transport_rma_bw, select_rc, "NUM_EPS=56", "NUM_PPN=28")
{
    const auto rc_count = count_resources(sender(), "rc_mlx5");

    if (rc_count == 0) {
        UCS_TEST_SKIP_R("no RC resources");
    }

    sender().connect(&receiver(), get_ep_params());
    const auto config = ucp_ep_config(sender().ep());

    for (int i = 0; i < config->key.num_lanes; ++i) {
        const auto lane = config->key.rma_bw_lanes[i];
        /* Only the first rc_count lanes are relevant, because
         * no more RC resources exist. */
        if ((lane == UCP_NULL_LANE) || (i >= rc_count)) {
            break;
        }

        /* Verify TCP is not selected for rma_bw lanes */
        const std::string tl_name =
                ucp_ep_get_tl_rsc(sender().ep(), lane)->tl_name;
        ASSERT_TRUE((tl_name == "rc_mlx5") || (tl_name == "dc_mlx5"));
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(select_transport_rma_bw, tcp_ib, "tcp,ib")

/* Skip a test of redirected peer-to-peer traffic on a network device which the
 * lane selection leaves out of it */
static void
skip_p2p_redirect_left_out(ucp_context_h context, ucs_sys_device_t sys_dev)
{
    if (sys_dev >= UCP_MAX_SYS_DEVICES) {
        UCS_TEST_SKIP_R("system device unknown or beyond the supported ones");
    }

    if (context->shared_net_sys_dev_map & UCS_BIT(sys_dev)) {
        UCS_TEST_SKIP_R("network devices share a system device");
    }
}

class test_ucp_wireup_p2p_redirect : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_RMA, TEST_RMA, "rma");
    }

protected:
    /* Whether a network device of the sender reaches another device of the
     * receiver, e.g. not if one is InfiniBand and the other one RoCE */
    bool has_cross_device_path()
    {
        ucp_context_h context = sender().ucph();
        unpacked_address remote(receiver().worker());
        const ucp_address_entry_t *ae;
        ucp_rsc_index_t rsc_index;

        remote.unpack(sender().worker());
        ucp_unpacked_address_for_each(ae, &remote.address) {
            UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
                const uct_tl_resource_desc_t &tl_rsc =
                        context->tl_rscs[rsc_index].tl_rsc;
                if ((tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) &&
                    (tl_rsc.sys_device != ae->sys_dev) &&
                    ucp_wireup_is_reachable(sender().ep(), 0, rsc_index, ae,
                                            NULL, 0)) {
                    return true;
                }
            }
        }

        return false;
    }

    /* Skip the test unless the entities have two network devices for RMA_BW
     * lanes, with a system device per network device. The entities share the
     * topology, so their system devices are comparable. */
    void skip_without_net_devices()
    {
        ucp_context_h context = sender().ucph();
        std::map<ucs_sys_device_t, std::set<std::string>> net_devices;
        ucp_rsc_index_t i;

        skip_loopback();
        UCP_TL_BITMAP_FOR_EACH_BIT(i, &context->tl_bitmap) {
            const uct_tl_resource_desc_t &tl_rsc = context->tl_rscs[i].tl_rsc;
            if ((tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) &&
                (ucp_worker_iface_get_attr(sender().worker(), i)->cap.flags &
                 UCT_IFACE_FLAG_PUT_ZCOPY)) {
                net_devices[tl_rsc.sys_device].insert(tl_rsc.dev_name);
            }
        }

        if (net_devices.size() < 2) {
            UCS_TEST_SKIP_R("less than two network devices");
        }

        for (const auto &net_device : net_devices) {
            if (net_device.second.size() > 1) {
                UCS_TEST_SKIP_R("network devices share a system device");
            }

            skip_p2p_redirect_left_out(context, net_device.first);
        }
    }

    /* Connect the sender to the receiver over network devices which reach
     * each other, and return the sender lanes */
    const ucp_ep_config_key_t &connect_net_devices()
    {
        skip_without_net_devices();
        sender().connect(&receiver(), get_ep_params());
        if (!has_cross_device_path()) {
            UCS_TEST_SKIP_R("network devices do not reach each other");
        }

        send_recv(sender().ep(), receiver().worker(), receiver().ep(),
                  BUFFER_LENGTH, 1);
        return ucp_ep_config(sender().ep())->key;
    }

    ucs_sys_device_t
    lane_sys_dev(const ucp_ep_config_key_t &key, ucp_lane_index_t lane)
    {
        return sender().ucph()->tl_rscs[key.lanes[lane].rsc_index]
                .tl_rsc.sys_device;
    }

    /* Lanes of the protocol which puts a buffer with the given memory info to
     * the receiver */
    ucp_lane_map_t put_lane_map(const ucp_memory_info_t &mem_info,
                                size_t length = UCS_MBYTE)
    {
        ucp_ep_h ep                          = sender().ep();
        ucp_worker_h worker                  = sender().worker();
        ucp_proto_select_elem_t *select_elem = nullptr;
        ucs::handle<ucp_rkey_h> rkey;
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_param_t select_param;
        ucp_proto_select_t *proto_select;
        ucp_proto_query_attr_t attr;

        if (!is_proto_enabled()) {
            UCS_TEST_SKIP_R("Proto v2 is disabled");
        }

        rkey.reset(get_rkey(ep, m_memh_receiver), ucp_rkey_destroy);
        proto_select = ucp_proto_select_get(worker, ep->cfg_index,
                                            rkey->cfg_index, &rkey_cfg_index);
        ucp_proto_select_param_init(&select_param, UCP_OP_ID_PUT, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        if (proto_select != nullptr) {
            select_elem = ucp_proto_select_lookup_slow(
                    worker, proto_select, 0, ep->cfg_index, rkey_cfg_index,
                    &select_param);
        }

        if ((select_elem == nullptr) ||
            !ucp_proto_select_elem_query(worker, select_elem, length, &attr)) {
            ADD_FAILURE() << "no put protocol";
            return 0;
        }

        return attr.lane_map;
    }

    /* Select the lanes to the worker address of the receiver, also with
     * redirected peer-to-peer traffic switched off */
    void select_lanes_with_and_without_redirect(
            const ucp_unpacked_address_t &address, ucp_ep_config_key_t &key,
            ucp_ep_config_key_t &key_without_redirect)
    {
        select_lanes(sender(), address, key);
        modify_config("TOPO_PCI_P2P_PATH", "direct");
        select_lanes(sender(), address, key_without_redirect);
    }
};

/* The best same-host RMA_BW lane connects different network devices when their
 * peer-to-peer traffic goes through the root complex */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, cross_devices,
           "TOPO_PCI_P2P_PATH=root", "MAX_RMA_RAILS=2")
{
    const ucp_ep_config_key_t &key = connect_net_devices();

    /* The best lane connects different devices */
    ucp_lane_index_t lane = key.rma_bw_lanes[0];
    ASSERT_NE(UCP_NULL_LANE, lane);
    EXPECT_NE(lane_sys_dev(key, lane), key.lanes[lane].dst_sys_dev);
    flush_worker(sender());
}

/* Each device with a lane to another device also has a same-device lane for
 * host memory, and the lanes know the local devices of their remote ends */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, same_device_lanes,
           "TOPO_PCI_P2P_PATH=root", "MAX_RMA_RAILS=2")
{
    const ucp_ep_config_key_t &key = connect_net_devices();
    std::set<ucs_sys_device_t> same_device, cross_device;

    for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
        if (!(key.lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW))) {
            continue;
        }

        EXPECT_EQ(key.lanes[lane].dst_sys_dev,
                  key.lanes[lane].dst_local_sys_dev) << "lane " << int(lane);
        if (lane_sys_dev(key, lane) == key.lanes[lane].dst_sys_dev) {
            same_device.insert(lane_sys_dev(key, lane));
        } else {
            cross_device.insert(lane_sys_dev(key, lane));
        }
    }

    EXPECT_FALSE(cross_device.empty());
    for (ucs_sys_device_t sys_dev : cross_device) {
        EXPECT_TRUE(same_device.count(sys_dev) != 0)
                << "sys_dev " << int(sys_dev);
    }

    flush_worker(sender());
}

/* Host memory moves over the same-device lanes, which do not go through the
 * network, and not over the lanes between different devices */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, host_mem_lanes,
           "TOPO_PCI_P2P_PATH=root", "MAX_RMA_RAILS=2")
{
    const ucp_ep_config_key_t key = connect_net_devices();
    ucp_memory_info_t mem_info;
    ucp_lane_map_t lane_map;
    ucp_lane_index_t lane;

    ucp_memory_info_set_host(&mem_info);
    lane_map = put_lane_map(mem_info);
    ASSERT_NE(ucp_lane_map_t(0), lane_map);
    ucs_for_each_bit(lane, lane_map) {
        EXPECT_EQ(lane_sys_dev(key, lane), key.lanes[lane].dst_sys_dev)
                << "lane " << int(lane);
    }

    flush_worker(sender());
}

/* Memory under the root port of a device with redirected peer-to-peer traffic
 * does not move over lanes whose remote ends are under that root port as well.
 * The buffer is attributed to the network device of a lane to another root
 * port, so that lane is near the buffer and is not dropped as slow. */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, root_port_hairpin_lanes,
           "TOPO_PCI_P2P_PATH=root", "MAX_RMA_RAILS=2")
{
    const ucp_ep_config_key_t key = connect_net_devices();
    ucs_sys_device_t mem_sys_dev  = UCS_SYS_DEVICE_ID_UNKNOWN;
    ucp_memory_info_t mem_info;
    ucp_lane_map_t lane_map;
    ucp_lane_index_t lane;

    for (lane = 0; lane < key.num_lanes; ++lane) {
        if ((key.lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW)) &&
            !ucs_topo_is_same_root_port(lane_sys_dev(key, lane),
                                        key.lanes[lane].dst_local_sys_dev)) {
            mem_sys_dev = lane_sys_dev(key, lane);
            break;
        }
    }

    if (mem_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
        UCS_TEST_SKIP_R("no lane between devices under different root ports");
    }

    ucp_memory_info_set_host(&mem_info);
    mem_info.sys_dev = mem_sys_dev;
    lane_map         = put_lane_map(mem_info);
    ASSERT_NE(ucp_lane_map_t(0), lane_map);
    ucs_for_each_bit(lane, lane_map) {
        EXPECT_FALSE(ucs_topo_is_same_root_port(
                mem_sys_dev, key.lanes[lane].dst_local_sys_dev))
                << "lane " << int(lane);
    }

    flush_worker(sender());
}

/* Remote memory under the root port of a device with redirected peer-to-peer
 * traffic does not move over lanes whose local ends are under that root port
 * as well. The remote key has the distances from the memory to the remote ends
 * of the lanes, and they are near only under its root port. */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, remote_root_port_hairpin_lanes,
           "TOPO_PCI_P2P_PATH=root", "MAX_RMA_RAILS=2")
{
    const ucp_ep_config_key_t key = connect_net_devices();
    ucp_ep_h ep                   = sender().ep();
    ucp_worker_h worker           = sender().worker();
    ucs_sys_device_t mem_sys_dev  = UCS_SYS_DEVICE_ID_UNKNOWN;
    ucs_sys_dev_distance_t lanes_distance[UCP_MAX_LANES];
    ucp_proto_select_elem_t *select_elem;
    ucp_worker_cfg_index_t rkey_cfg_index;
    ucp_rkey_config_key_t rkey_config_key;
    ucp_proto_select_param_t select_param;
    ucp_rkey_config_t *rkey_config;
    ucp_proto_query_attr_t attr;
    ucp_memory_info_t mem_info;
    ucs::handle<ucp_rkey_h> rkey;
    ucp_lane_index_t lane;

    if (!is_proto_enabled()) {
        UCS_TEST_SKIP_R("Proto v2 is disabled");
    }

    /* The memory is under the root port of the remote end of a lane between
     * root ports, so lanes from another root port reach it */
    for (lane = 0; lane < key.num_lanes; ++lane) {
        if ((key.lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW)) &&
            !ucs_topo_is_same_root_port(lane_sys_dev(key, lane),
                                        key.lanes[lane].dst_local_sys_dev)) {
            mem_sys_dev = key.lanes[lane].dst_local_sys_dev;
            break;
        }
    }

    if (mem_sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
        UCS_TEST_SKIP_R("no lane between devices under different root ports");
    }

    /* Far, but not slow enough to be dropped */
    for (lane = 0; lane < key.num_lanes; ++lane) {
        lanes_distance[lane] = ucs_topo_default_distance;
        if (!ucs_topo_is_same_root_port(mem_sys_dev,
                                        key.lanes[lane].dst_local_sys_dev)) {
            lanes_distance[lane].bandwidth = 20 * UCS_GBYTE;
        }
    }

    rkey.reset(get_rkey(ep, m_memh_receiver), ucp_rkey_destroy);
    rkey_config_key         = ucp_worker_rkey_config(worker,
                                                     rkey->cfg_index)->key;
    rkey_config_key.sys_dev = mem_sys_dev;
    ASSERT_UCS_OK(ucp_worker_rkey_config_get(worker, &rkey_config_key,
                                             lanes_distance, &rkey_cfg_index));

    ucp_memory_info_set_host(&mem_info);
    ucp_proto_select_param_init(&select_param, UCP_OP_ID_PUT, 0, 0,
                                UCP_DATATYPE_CONTIG, &mem_info, 1);
    rkey_config = ucp_worker_rkey_config(worker, rkey_cfg_index);
    select_elem = ucp_proto_select_lookup_slow(worker,
                                               &rkey_config->proto_select, 0,
                                               ep->cfg_index, rkey_cfg_index,
                                               &select_param);
    ASSERT_NE(nullptr, select_elem);
    ASSERT_TRUE(ucp_proto_select_elem_query(worker, select_elem, UCS_MBYTE,
                                            &attr));
    ASSERT_NE(ucp_lane_map_t(0), attr.lane_map);
    ucs_for_each_bit(lane, attr.lane_map) {
        EXPECT_FALSE(ucs_topo_is_same_root_port(mem_sys_dev,
                                                lane_sys_dev(key, lane)))
                << "lane " << int(lane);
    }

    flush_worker(sender());
}

/* A peer of an older release selects the lanes as without redirected
 * peer-to-peer traffic, so both peers select the same lanes */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, older_peer, "TOPO_PCI_P2P_PATH=root")
{
    unpacked_address remote(receiver().worker());
    ucp_ep_config_key_t key, key_without_redirect;

    skip_without_net_devices();
    remote.unpack(sender().worker());
    remote.address.dst_version = UCP_MIN_DST_VERSION_WIREUP_P2P_REDIRECT - 1;
    select_lanes_with_and_without_redirect(remote.address, key,
                                           key_without_redirect);
    EXPECT_TRUE(ucp_ep_config_is_equal(&key_without_redirect, &key));
}

/* Protocols v1 use every RMA_BW lane for any memory, so they select the lanes
 * as without redirected peer-to-peer traffic */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, proto_v1, "TOPO_PCI_P2P_PATH=root",
           "PROTO_ENABLE=n")
{
    unpacked_address remote(receiver().worker());
    ucp_ep_config_key_t key, key_without_redirect;

    skip_without_net_devices();
    remote.unpack(sender().worker());
    select_lanes_with_and_without_redirect(remote.address, key,
                                           key_without_redirect);
    EXPECT_TRUE(ucp_ep_config_is_equal(&key_without_redirect, &key));
}

/* A remote network device with the address of a local device and another system
 * device, e.g. an IB port with the same LID on another fabric with the same
 * subnet prefix, is not that local device, so no lane loops back through it */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, same_address_other_device,
           "TOPO_PCI_P2P_PATH=root")
{
    ucp_context_h context = sender().ucph();
    unpacked_address remote(receiver().worker());
    ucp_ep_config_key_t key, key_without_redirect;
    std::vector<ucs_sys_device_t> sys_devs;
    ucp_address_entry_t *ae;
    ucp_rsc_index_t rsc_index;

    skip_without_net_devices();
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        const uct_tl_resource_desc_t &tl_rsc =
                context->tl_rscs[rsc_index].tl_rsc;
        if ((tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) &&
            (std::find(sys_devs.begin(), sys_devs.end(), tl_rsc.sys_device) ==
             sys_devs.end())) {
            sys_devs.push_back(tl_rsc.sys_device);
        }
    }

    /* Each network device of the receiver gets the system device of the next
     * one */
    remote.unpack(sender().worker());
    ucp_unpacked_address_for_each(ae, &remote.address) {
        auto it = std::find(sys_devs.begin(), sys_devs.end(), ae->sys_dev);
        if (it != sys_devs.end()) {
            ae->sys_dev = sys_devs[(it - sys_devs.begin() + 1) %
                                   sys_devs.size()];
        }
    }

    select_lanes_with_and_without_redirect(remote.address, key,
                                           key_without_redirect);
    EXPECT_TRUE(ucp_ep_config_is_equal(&key_without_redirect, &key));
}

/* Network devices on system devices shared by several network devices of a
 * transport, e.g. the ports of a multi-port PCI function, are selected as
 * without redirected peer-to-peer traffic */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, shared_system_devices,
           "TOPO_PCI_P2P_PATH=root")
{
    ucp_context_h context = sender().ucph();
    unpacked_address remote(receiver().worker());
    ucp_ep_config_key_t key, key_without_redirect;
    ucp_rsc_index_t rsc_index;

    skip_without_net_devices();
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        const uct_tl_resource_desc_t &tl_rsc =
                context->tl_rscs[rsc_index].tl_rsc;
        if ((tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) &&
            (tl_rsc.sys_device < UCP_MAX_SYS_DEVICES)) {
            context->shared_net_sys_dev_map |= UCS_BIT(tl_rsc.sys_device);
        }
    }

    remote.unpack(sender().worker());
    select_lanes_with_and_without_redirect(remote.address, key,
                                           key_without_redirect);
    EXPECT_TRUE(ucp_ep_config_is_equal(&key_without_redirect, &key));
}

/* The same-device lanes of a device use its best transport, also when the
 * bandwidth of the peer is low, e.g. limited by the distance to the GPU of the
 * process. The transports of a device have the same bandwidth and latency, so
 * the best one has the lowest overhead. */
UCS_TEST_P(test_ucp_wireup_p2p_redirect, same_device_lane_transport,
           "TOPO_PCI_P2P_PATH=root")
{
    /* Below 15 GB/s: scaling it by the loopback ratio would make the
     * transports of a device tie on every path */
    constexpr double remote_bw = 10e9;
    ucp_context_h context      = sender().ucph();
    unpacked_address remote(receiver().worker());
    std::map<ucs_sys_device_t, double> min_overhead;
    std::map<ucs_sys_device_t, unsigned> num_tls;
    unsigned num_same_device_lanes = 0;
    ucp_address_entry_t *ae;
    ucp_rsc_index_t rsc_index;

    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        const uct_tl_resource_desc_t &tl_rsc =
                context->tl_rscs[rsc_index].tl_rsc;
        const uct_iface_attr_t *attr =
                ucp_worker_iface_get_attr(sender().worker(), rsc_index);
        if ((tl_rsc.dev_type != UCT_DEVICE_TYPE_NET) ||
            !(attr->cap.flags & UCT_IFACE_FLAG_PUT_ZCOPY)) {
            continue;
        }

        auto result = min_overhead.emplace(tl_rsc.sys_device, attr->overhead);
        result.first->second = std::min(result.first->second, attr->overhead);
        ++num_tls[tl_rsc.sys_device];
    }

    if (std::none_of(num_tls.begin(), num_tls.end(),
                     [](const std::pair<const ucs_sys_device_t, unsigned> &d) {
                         return d.second > 1;
                     })) {
        UCS_TEST_SKIP_R("no network device with two RMA_BW transports");
    }

    connect_net_devices();
    remote.unpack(sender().worker());
    ucp_unpacked_address_for_each(ae, &remote.address) {
        ae->iface_attr.bandwidth = remote_bw;
    }

    ucp_ep_config_key_t key;
    select_lanes(sender(), remote.address, key);
    for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
        rsc_index = key.lanes[lane].rsc_index;
        const uct_tl_resource_desc_t &tl_rsc =
                context->tl_rscs[rsc_index].tl_rsc;
        if (!(key.lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW)) ||
            (tl_rsc.sys_device != key.lanes[lane].dst_local_sys_dev)) {
            continue;
        }

        const uct_iface_attr_t *attr =
                ucp_worker_iface_get_attr(sender().worker(), rsc_index);
        EXPECT_LE(attr->overhead, min_overhead[tl_rsc.sys_device])
                << "lane " << int(lane) << " " << tl_rsc.tl_name << "/"
                << tl_rsc.dev_name;
        ++num_same_device_lanes;
    }

    EXPECT_GT(num_same_device_lanes, 0u);
    flush_worker(sender());
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_p2p_redirect, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_p2p_redirect, rcv, "rc_v")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_p2p_redirect, rc, "rc")

class test_ucp_wireup_fallback_amo : public test_ucp_wireup {
protected:
    void init() {
        size_t device_atomics_cnt = 0;

        test_ucp_wireup::init();

        for (ucp_rsc_index_t idx = 0; idx < sender().ucph()->num_tls; ++idx) {
            uct_iface_attr_t *attr = ucp_worker_iface_get_attr(sender().worker(),
                                                               idx);
            if (attr->cap.flags & UCT_IFACE_FLAG_ATOMIC_DEVICE) {
                device_atomics_cnt++;
            }
        }
        bool device_atomics_supported = !UCS_STATIC_BITMAP_IS_ZERO(
                sender().worker()->atomic_tls);

        test_ucp_wireup::cleanup();

        if (!device_atomics_supported || !device_atomics_cnt) {
            UCS_TEST_SKIP_R("there are no TLs that support device atomics");
        }
    }

    void cleanup() {
        /* do nothing */
    }

    bool use_device_amo(ucp_ep_h ep) {
        ucp_ep_config_t *ep_config = ucp_ep_config(ep);

        for (ucp_lane_index_t lane = 0; lane < UCP_MAX_LANES; ++lane) {
            if (ep_config->key.amo_lanes[lane] != UCP_NULL_LANE) {
                return (ucp_ep_get_iface_attr(ep, lane)->cap.flags &
                        UCT_IFACE_FLAG_ATOMIC_DEVICE);
            }
        }

        return false;
    }

    size_t get_min_max_num_eps(ucp_ep_h ep) {
        unsigned long min_max_num_eps = UCS_ULUNITS_INF;

        for (ucp_lane_index_t lane = 0; lane < ucp_ep_num_lanes(ep); lane++) {
            uct_iface_attr_t *iface_attr = ucp_ep_get_iface_attr(ep, lane);

            if (iface_attr->max_num_eps < min_max_num_eps) {
                min_max_num_eps = iface_attr->max_num_eps;
            }
        }

        return min_max_num_eps;
    }

    size_t test_wireup_fallback_amo(const std::vector<std::string> &tls,
                                    size_t est_num_eps, bool should_use_device_amo) {
        unsigned long min_max_num_eps = UCS_ULUNITS_INF;

        UCS_TEST_MESSAGE << "Testing " << est_num_eps << " number of EPs";
        modify_config("NUM_EPS", ucs::to_string(est_num_eps).c_str());

        // Create new entity and add to to the end of vector
        // (thus it will be receiver without any connections)
        create_entity(false);

        ucp_test_param params = GetParam();
        for (std::vector<std::string>::const_iterator i = tls.begin();
             i != tls.end(); ++i) {
            params.transports.clear();
            params.transports.push_back(*i);
            create_entity(true, params);
            sender().connect(&receiver(), get_ep_params());

            EXPECT_EQ(should_use_device_amo, use_device_amo(sender().ep()));

            size_t max_num_eps = get_min_max_num_eps(sender().ep());
            if (max_num_eps < min_max_num_eps) {
                min_max_num_eps = max_num_eps;
            }
        }

        test_ucp_wireup::cleanup();

        return min_max_num_eps;
    }

public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_wireup::get_test_variants(variants, UCP_FEATURE_AMO32 |
                                           UCP_FEATURE_AMO64);
    }
};

class test_ucp_wireup_amo : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        UCS_STATIC_ASSERT((sizeof(elem_type) == sizeof(uint32_t)) ||
                          (sizeof(elem_type) == sizeof(uint64_t)));
        uint64_t amo_features = (sizeof(elem_type) == sizeof(uint32_t)) ?
                                UCP_FEATURE_AMO32 : UCP_FEATURE_AMO64;
        test_ucp_wireup::get_test_variants(variants, amo_features);
    }

protected:
    ucp_rkey_h get_rkey(const entity &e) {
        if (&sender() == &e) {
            return test_ucp_wireup::get_rkey(e.ep(), m_memh_receiver);
        } else if (&receiver() == &e) {
            return test_ucp_wireup::get_rkey(e.ep(), m_memh_sender);
        }

        return NULL;
    }

    void add_rkey(ucp_rkey_h rkey) {
        ASSERT_NE((ucp_rkey_h)NULL, rkey);
        m_rkeys.push_back(ucs::handle<ucp_rkey_h>(rkey, ucp_rkey_destroy));
    }

    void fill_send_data() {
        m_send_data[0] = ucs_generate_uuid(0);
    }

    static void flush_cb(void *req, ucs_status_t status, void *user_data) {
        test_ucp_wireup_amo *test = (test_ucp_wireup_amo*)user_data;

        ASSERT_UCS_OK(status);
        test->rkeys_cleanup();
        test->memhs_cleanup();
    }
};

UCS_TEST_P(test_ucp_wireup_amo, relese_key_after_flush) {
    fill_send_data();
    clear_recv_data();

    sender().connect(&receiver(), get_ep_params());

    ucp_rkey_h rkey = get_rkey(sender());
    add_rkey(rkey);

    ucp_request_param_t param;
    std::vector<void *> reqs(2); // AMO and flush
    param.op_attr_mask  = UCP_OP_ATTR_FIELD_DATATYPE;
    param.datatype      = ucp_dt_make_contig(sizeof(elem_type));
    reqs[0]             = ucp_atomic_op_nbx(sender().ep(), UCP_ATOMIC_OP_ADD,
                                            &m_send_data[0], 1,
                                            (uint64_t)&m_recv_data[0], rkey,
                                            &param);
    param.op_attr_mask  = UCP_OP_ATTR_FIELD_CALLBACK |
                          UCP_OP_ATTR_FIELD_USER_DATA;
    param.cb.send       = flush_cb;
    param.user_data     = this;
    reqs[1]             = ucp_ep_flush_nbx(sender().ep(), &param);
    ucs_status_t status = requests_wait(reqs);
    ASSERT_UCS_OK(status);
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_wireup_amo)

static void test_ucp_wireup_failover_err_cb(void *arg, ucp_ep_h ep,
                                            ucs_status_t status)
{
}

UCS_TEST_P(test_ucp_wireup_fallback_amo, failover_no_device_amo)
{
    ucp_ep_params_t params = get_ep_params();
    ucp_mem_map_params_t map_params;
    ucp_request_param_t req_param;
    ucp_mem_h memh;
    ucp_rkey_h rkey;
    void *req;
    void *flush_req;
    ucs_status_t status;

    params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                             UCP_EP_PARAM_FIELD_ERR_HANDLER;
    params.err_mode        = UCP_ERR_HANDLING_MODE_FAILOVER;
    params.err_handler.cb  = test_ucp_wireup_failover_err_cb;
    params.err_handler.arg = NULL;

    create_entity(false);
    create_entity(true);
    sender().connect(&receiver(), params);
    EXPECT_FALSE(use_device_amo(sender().ep()));

    m_send_data[0] = 1;
    clear_recv_data();

    map_params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS |
                            UCP_MEM_MAP_PARAM_FIELD_LENGTH |
                            UCP_MEM_MAP_PARAM_FIELD_FLAGS;
    map_params.address    = &m_recv_data[0];
    map_params.length     = m_recv_data.size() * sizeof(m_recv_data[0]);
    map_params.flags      = 0;
    status                = ucp_mem_map(receiver().ucph(), &map_params, &memh);
    ASSERT_UCS_OK(status);
    m_memh_receiver.reset(memh, unmap_memh, receiver().ucph());

    rkey = get_rkey(sender().ep(), m_memh_receiver);
    m_rkeys.push_back(ucs::handle<ucp_rkey_h>(rkey, ucp_rkey_destroy));

    {
        scoped_log_handler slh(wrap_errors_logger);

        req_param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
        req_param.datatype     = ucp_dt_make_contig(sizeof(m_send_data[0]));
        req                    = ucp_atomic_op_nbx(sender().ep(),
                                                   UCP_ATOMIC_OP_ADD,
                                                   &m_send_data[0], 1,
                                                   (uint64_t)&m_recv_data[0],
                                                   rkey, &req_param);
        status                 = request_wait(req);
        if (status == UCS_OK) {
            /* Post completes locally; flush waits for the remote atomic. */
            flush_req = sender().flush_ep_nb();
            status    = request_wait(flush_req);
        }
    }

    if (status == UCS_OK) {
        EXPECT_EQ(m_send_data[0], m_recv_data[0]);
    }

    test_ucp_wireup::cleanup();
    EXPECT_EQ(UCS_OK, status);
}

UCS_TEST_P(test_ucp_wireup_fallback_amo, different_amo_types) {
    std::vector<std::string> tls;

    /* the 1st peer support RC only (device atomics) */
    tls.push_back("rc");
    /* the 2nd peer support RC and SHM (device and CPU atomics) */
    tls.push_back("rc,shm");

    size_t min_max_num_eps = test_wireup_fallback_amo(tls, 1, 1);
    test_wireup_fallback_amo(tls, min_max_num_eps + 1, 0);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_fallback_amo,
                              shm_rc, "shm,rc_x,rc_v")


/* NOTE: this fixture is NOT inherited from test_ucp_wireup, because we want to
 * create our own entities.
 */
class test_ucp_wireup_asymmetric : public ucp_test {
public:
    test_ucp_wireup_asymmetric() {
        if (get_variant_value()) {
            modify_config("ADDRESS_VERSION", "v2");
        }
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant_with_value(variants, UCP_FEATURE_TAG, 0, "");
        add_variant_with_value(variants, UCP_FEATURE_TAG, 1, "addr_v2");
    }

protected:
    void tag_sendrecv(size_t size) {
        std::string send_data(size, 's');
        std::string recv_data(size, 'x');

        ucs_status_ptr_t sreq = ucp_tag_send_nb(
                        sender().ep(0), &send_data[0], size,
                        ucp_dt_make_contig(1), 1,
                        (ucp_send_callback_t)ucs_empty_function);
        ucs_status_ptr_t rreq = ucp_tag_recv_nb(
                        receiver().worker(), &recv_data[0], size,
                        ucp_dt_make_contig(1), 1, 1,
                        (ucp_tag_recv_callback_t)ucs_empty_function);
        request_wait(sreq);
        request_wait(rreq);

        EXPECT_EQ(send_data, recv_data);
    }
};


/*
 * Force asymmetric configuration by different PPN settings
 */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_asymmetric, different_ppn_connect,
                     is_self())
{
    {
        modify_config("NUM_PPN", ucs::to_string(1).c_str());
        create_entity();
    }

    {
        modify_config("NUM_PPN", ucs::to_string(128).c_str());
        create_entity();
    }

    sender().connect(&receiver(), get_ep_params());
    receiver().connect(&sender(), get_ep_params());

    ucp_ep_print_info(sender().ep(), stdout);
    ucp_ep_print_info(receiver().ep(), stdout);

    tag_sendrecv(1);
    tag_sendrecv(100000);
    tag_sendrecv(1000000);
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_wireup_asymmetric)


class test_ucp_wireup_asymmetric_ib : public test_ucp_wireup_asymmetric {
protected:
    virtual void init() {
        static const char *ibdev_sysfs_dir = "/sys/class/infiniband";

        DIR *dir = opendir(ibdev_sysfs_dir);
        if (dir == NULL) {
            UCS_TEST_SKIP_R(std::string(ibdev_sysfs_dir) + " not found");
        }

        for (;;) {
            struct dirent *entry = readdir(dir);
            if (entry == NULL) {
                break;
            }

            if (entry->d_name[0] == '.') {
                continue;
            }

            m_ib_devices.push_back(entry->d_name);
        }

        closedir(dir);
    }

    /* Generate a pci_bw configuration string for IB devices, which assigns
     * the speed ai+b for device i.
     */
    std::string pci_bw_config(int a, int b) {
        std::string config_str;
        for (size_t i = 0; i < m_ib_devices.size(); ++i) {
            config_str += m_ib_devices[i] + ":" +
                            ucs::to_string((a * i) + b) + "Gbps";
            if (i != (m_ib_devices.size() - 1)) {
                config_str += ",";
            }
        }
        return config_str;
    }

    std::vector<std::string> m_ib_devices;
};

/*
 * Force asymmetric configuration by different PCI_BW settings
 */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_asymmetric_ib, different_pci_bw_connect,
                     is_self())
{
    /* Enable cross-dev connection */
    /* coverity[tainted_string_argument] */
    ucs::scoped_setenv path_mtu_env("UCX_RC_PATH_MTU", "1024");

    {
        std::string config_str = pci_bw_config(20, 20);
        UCS_TEST_MESSAGE << "creating sender: " << config_str;
        /* coverity[tainted_string_argument] */
        ucs::scoped_setenv pci_bw_env("UCX_IB_PCI_BW", config_str.c_str());
        create_entity();
    }

    {
        std::string config_str = pci_bw_config(-20, m_ib_devices.size() * 20);
        UCS_TEST_MESSAGE << "creating receiver: " << config_str;
        /* coverity[tainted_string_argument] */
        ucs::scoped_setenv pci_bw_env("UCX_IB_PCI_BW", config_str.c_str());
        create_entity();
    }

    sender().connect(&receiver(), get_ep_params());
    receiver().connect(&sender(), get_ep_params());

    ucp_ep_print_info(sender().ep(), stdout);
    ucp_ep_print_info(receiver().ep(), stdout);

    tag_sendrecv(1);
    tag_sendrecv(100000);
    tag_sendrecv(1000000);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_asymmetric_ib, rcv, "rc_v")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_asymmetric_ib, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_asymmetric_ib, ib, "ib")

/* Same-host peers with different network devices, whose peer-to-peer traffic
 * goes through the root complex */
class test_ucp_wireup_p2p_redirect_asymmetric :
        public test_ucp_wireup_asymmetric {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_TAG);
    }

protected:
    virtual void init()
    {
        /* The tests create the entities */
        test_base::init();
        modify_config("TOPO_PCI_P2P_PATH", "root");
        /* With one path per device, the lanes of the peer with more devices
         * can leave one of its devices out of its wireup request */
        modify_config("IB_NUM_PATHS", "1", SETENV_IF_NOT_EXIST);
    }

    static std::string
    read_port_attr(const std::string &port_dir, const std::string &attr)
    {
        std::ifstream file(port_dir + "/" + attr);
        std::string value;

        std::getline(file, value);
        return value;
    }

    /* The devices on the fabric with the most devices. UCX considers IB ports
     * with the same subnet prefix reachable, but separate fabrics on one host
     * (e.g. compute and storage) may both use the default prefix, so tell them
     * apart by the SM LID too, and skip if two ports of a fabric have the same
     * LID, so they are on different fabrics after all. */
    static std::vector<std::string>
    one_fabric(const std::vector<std::string> &devices)
    {
        std::map<std::string, std::vector<std::string>> fabric_devices;
        std::set<std::string> lids;

        for (const auto &device : devices) {
            size_t colon = device.find(':');
            std::string port_dir, fabric;

            if (colon != std::string::npos) {
                port_dir = "/sys/class/infiniband/" + device.substr(0, colon) +
                           "/ports/" + device.substr(colon + 1);
            }

            if (!port_dir.empty() &&
                (read_port_attr(port_dir, "link_layer") == "InfiniBand")) {
                /* The subnet prefix is the first 64 bits of GID 0 */
                fabric = read_port_attr(port_dir, "gids/0").substr(0, 19) +
                         " sm_lid " + read_port_attr(port_dir, "sm_lid");
            }

            fabric_devices[fabric].push_back(device);
        }

        auto largest = std::max_element(
                fabric_devices.begin(), fabric_devices.end(),
                [](const std::pair<const std::string,
                                   std::vector<std::string>> &a,
                   const std::pair<const std::string,
                                   std::vector<std::string>> &b) {
                    return a.second.size() < b.second.size();
                });
        if (largest == fabric_devices.end()) {
            return {};
        }

        for (const auto &device : largest->second) {
            size_t colon = device.find(':');
            if (largest->first.empty() || (colon == std::string::npos)) {
                continue;
            }

            if (!lids.insert(read_port_attr("/sys/class/infiniband/" +
                                                    device.substr(0, colon) +
                                                    "/ports/" +
                                                    device.substr(colon + 1),
                                            "lid"))
                         .second) {
                UCS_TEST_SKIP_R("IB ports with the same LID, on different "
                                "fabrics");
            }
        }

        return largest->second;
    }

    /* Network devices of one fabric for RMA_BW lanes, with a system device per
     * device */
    std::vector<std::string> net_devices(size_t min_devices = 3)
    {
        entity &e             = *create_entity();
        ucp_context_h context = e.ucph();
        std::map<ucs_sys_device_t, std::string> devices;
        std::vector<std::string> result;
        ucp_rsc_index_t i;

        UCP_TL_BITMAP_FOR_EACH_BIT(i, &context->tl_bitmap) {
            const uct_tl_resource_desc_t &tl_rsc = context->tl_rscs[i].tl_rsc;
            if ((tl_rsc.dev_type != UCT_DEVICE_TYPE_NET) ||
                !(ucp_worker_iface_get_attr(e.worker(), i)->cap.flags &
                  UCT_IFACE_FLAG_PUT_ZCOPY)) {
                continue;
            }

            auto device = devices.emplace(tl_rsc.sys_device, tl_rsc.dev_name);
            if (device.first->second != tl_rsc.dev_name) {
                UCS_TEST_SKIP_R("network devices share a system device");
            }

            skip_p2p_redirect_left_out(context, tl_rsc.sys_device);
        }

        m_entities.clear();
        for (const auto &device : devices) {
            result.push_back(device.second);
        }

        result = one_fabric(result);
        if (result.size() < min_devices) {
            UCS_TEST_SKIP_R("less than " + ucs::to_string(min_devices) +
                            " network devices");
        }

        return result;
    }

    /* IB PCI bandwidths that grow with the index of the device, or fall. They
     * are below the link rate of most ports, and within the ratio of the slow
     * lanes. */
    static std::string pci_bw_config(const std::vector<std::string> &devices,
                                     bool falling)
    {
        std::string config;

        for (size_t i = 0; i < devices.size(); ++i) {
            size_t rank = falling ? (devices.size() - 1 - i) : i;
            config += (config.empty() ? "" : ",") +
                      devices[i].substr(0, devices[i].find(':')) + ":" +
                      ucs::to_string(60 + (8 * rank)) + "Gbps";
        }

        return config;
    }

    entity &create_entity_with(const std::vector<std::string> &devices,
                               const std::string &pci_bw = "")
    {
        std::unique_ptr<ucs::scoped_setenv> pci_bw_env;
        std::string config;

        for (const auto &device : devices) {
            config += (config.empty() ? "" : ",") + device;
        }

        UCS_TEST_MESSAGE << "creating entity with " << config << " "
                         << pci_bw;
        modify_config("NET_DEVICES", config.c_str());
        if (!pci_bw.empty()) {
            /* coverity[tainted_string_argument] */
            pci_bw_env.reset(new ucs::scoped_setenv("UCX_IB_PCI_BW",
                                                    pci_bw.c_str()));
        }

        return *create_entity();
    }

    /* Local and remote system devices of the RMA_BW lanes, swapped if
     * requested to compare with the lanes of the peer */
    static std::multiset<std::pair<int, int>>
    rma_bw_lane_devs(ucp_context_h context, const ucp_ep_config_key_t &key,
                     bool swap)
    {
        std::multiset<std::pair<int, int>> result;

        for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
            if (!(key.lanes[lane].lane_types & UCS_BIT(UCP_LANE_TYPE_RMA_BW))) {
                continue;
            }

            const int local  = context->tl_rscs[key.lanes[lane].rsc_index]
                                       .tl_rsc.sys_device;
            const int remote = key.lanes[lane].dst_sys_dev;
            result.emplace(swap ? remote : local, swap ? local : remote);
        }

        return result;
    }

    static std::multiset<std::pair<int, int>>
    rma_bw_lane_devs(const entity &e, bool swap)
    {
        return rma_bw_lane_devs(e.ucph(), ucp_ep_config(e.ep())->key, swap);
    }

    /* An entity selects its lanes again from the address of a wireup request
     * of the peer, which has only the transports of the peer lanes, as the
     * responder of a connection does */
    void check_request_address(entity &e, const entity &peer)
    {
        unpacked_address request_address(peer.worker());
        ucp_ep_config_key_t request_key;
        ucp_tl_bitmap_t tl_bitmap;

        ucp_ep_get_tl_bitmap(&ucp_ep_config(peer.ep())->key, &tl_bitmap);
        request_address.unpack(e.worker(), tl_bitmap);
        select_lanes(e, request_address.address, request_key);
        EXPECT_EQ(rma_bw_lane_devs(e, false),
                  rma_bw_lane_devs(e.ucph(), request_key, false));
    }

    /* Connect two entities, the first one first, transfer data, and check that
     * they selected mirrored lanes, whichever of them responded */
    void connect_and_check(entity &first, entity &second)
    {
        first.connect(&second, get_ep_params());
        second.connect(&first, get_ep_params());
        ucp_ep_print_info(first.ep(), stdout);
        ucp_ep_print_info(second.ep(), stdout);

        tag_sendrecv(first, second, UCS_MBYTE);
        tag_sendrecv(second, first, UCS_MBYTE);

        auto devs = rma_bw_lane_devs(first, false);
        EXPECT_FALSE(devs.empty());
        EXPECT_EQ(devs, rma_bw_lane_devs(second, true));
        check_request_address(first, second);
        check_request_address(second, first);
    }

    void tag_sendrecv(entity &sender, entity &receiver, size_t size)
    {
        std::string send_data(size, 's');
        std::string recv_data(size, 'x');
        ucp_request_param_t param = {};

        void *sreq = ucp_tag_send_nbx(sender.ep(), &send_data[0], size, 1,
                                      &param);
        void *rreq = ucp_tag_recv_nbx(receiver.worker(), &recv_data[0], size,
                                      1, 1, &param);
        request_wait(sreq);
        request_wait(rreq);
        EXPECT_EQ(send_data, recv_data);
    }

    /* Mark the system device of a network device as shared by several network
     * devices, as for a port of a multi-port PCI function */
    static void mark_shared_sys_dev(entity &e, const std::string &device)
    {
        ucp_context_h context = e.ucph();
        ucp_rsc_index_t i;

        UCP_TL_BITMAP_FOR_EACH_BIT(i, &context->tl_bitmap) {
            const uct_tl_resource_desc_t &tl_rsc = context->tl_rscs[i].tl_rsc;
            if (device == tl_rsc.dev_name) {
                ASSERT_LT(tl_rsc.sys_device, UCP_MAX_SYS_DEVICES);
                context->shared_net_sys_dev_map |= UCS_BIT(tl_rsc.sys_device);
            }
        }
    }
};

/* The peer with fewer devices connects first */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_p2p_redirect_asymmetric, subset_first,
                     is_self())
{
    std::vector<std::string> devices = net_devices();
    entity &subset = create_entity_with({devices[1], devices[2]});

    connect_and_check(subset, create_entity_with(devices));
}

UCS_TEST_SKIP_COND_P(test_ucp_wireup_p2p_redirect_asymmetric, subset_second,
                     is_self())
{
    std::vector<std::string> devices = net_devices();
    entity &all = create_entity_with(devices);

    connect_and_check(all, create_entity_with({devices[1], devices[2]}));
}

UCS_TEST_SKIP_COND_P(test_ucp_wireup_p2p_redirect_asymmetric, overlap,
                     is_self())
{
    std::vector<std::string> devices = net_devices();
    entity &first = create_entity_with({devices[0], devices[1]});

    connect_and_check(first, create_entity_with({devices[1], devices[2]}));
}

/* A device on a system device shared by several network devices is left out of
 * the handling of redirected traffic by both peers, and the other devices are
 * not, so the lanes still match */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_p2p_redirect_asymmetric,
                     shared_system_device, is_self())
{
    std::vector<std::string> devices = net_devices();

    entity &first  = create_entity_with(devices);
    entity &second = create_entity_with({devices[0], devices[1]});

    mark_shared_sys_dev(first, devices[1]);
    mark_shared_sys_dev(second, devices[1]);
    connect_and_check(first, second);
}

/* The same-device lanes of all the devices do not fit in the endpoint, so both
 * peers must stop at the same device. With opposite PCI bandwidths, the peers
 * select the lanes between different devices in different orders. */
UCS_TEST_SKIP_COND_P(test_ucp_wireup_p2p_redirect_asymmetric, lanes_limit,
                     is_self())
{
    std::vector<std::string> devices = net_devices(2);
    /* The lanes between different devices fit, and with the same-device ones
     * they exceed the limit, also if one device already loops back */
    unsigned num_paths = (UCP_MAX_LANES / ((2 * devices.size()) - 1)) + 1;

    if ((devices.size() * num_paths) >= UCP_MAX_LANES) {
        UCS_TEST_SKIP_R("too many network devices");
    }

    modify_config("IB_NUM_PATHS", ucs::to_string(num_paths).c_str(),
                  SETENV_IF_NOT_EXIST);
    entity &first  = create_entity_with(devices,
                                        pci_bw_config(devices, false));
    entity &second = create_entity_with(devices,
                                        pci_bw_config(devices, true));

    connect_and_check(first, second);
    if (ucp_ep_num_lanes(first.ep()) < UCP_MAX_LANES) {
        UCS_TEST_SKIP_R("the lanes do not reach the limit");
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_p2p_redirect_asymmetric, rcx,
                              "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_p2p_redirect_asymmetric, rcv,
                              "rc_v")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_p2p_redirect_asymmetric, shm_rc,
                              "shm,rc")

class test_ucp_wireup_keepalive : public test_ucp_wireup {
public:
    test_ucp_wireup_keepalive() {
        m_env.push_back(new ucs::scoped_setenv("UCX_TCP_KEEPIDLE", "inf"));
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_wireup::get_test_variants(variants, UCP_FEATURE_TAG);
    }

    ucp_ep_params_t get_ep_params() {
        ucp_ep_params_t params = test_ucp_wireup::get_ep_params();

        params.field_mask     |= UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                                 UCP_EP_PARAM_FIELD_ERR_HANDLER;
        params.err_mode        = UCP_ERR_HANDLING_MODE_PEER;
        params.err_handler.cb  = reinterpret_cast<ucp_err_handler_cb_t>
                                 (ucs_empty_function);
        params.err_handler.arg = reinterpret_cast<void*>(this);

        return params;
    }

    void init() {
        test_ucp_wireup::init();

        sender().connect(&receiver(), get_ep_params());
        receiver().connect(&sender(), get_ep_params());
    }

protected:
    ucs::ptr_vector<ucs::scoped_setenv> m_env;
};

/* test if EP has non-empty keepalive lanes mask */
UCS_TEST_P(test_ucp_wireup_keepalive, attr) {
    if (!sender().has_lane_with_caps(UCT_IFACE_FLAG_EP_CHECK)) {
        UCS_TEST_SKIP_R("Unsupported");
    }

    ucp_ep_config_t *ep_config = ucp_ep_config(sender().ep());
    EXPECT_NE(UCP_NULL_LANE, ep_config->key.keepalive_lane);
}

/* The lanes of a configuration stay unset after a failed wireup, until the
 * scheduled endpoint failure runs */
UCS_TEST_P(test_ucp_wireup_keepalive, lane_without_uct_ep,
           "KEEPALIVE_INTERVAL=0.1s")
{
    ucp_worker_h worker = sender().worker();
    ucp_ep_h ep         = sender().ep();
    ucp_lane_index_t lane;
    size_t round_count;
    uct_ep_h uct_ep;

    send_recv(ep, receiver().worker(), receiver().ep(), 1, 1);
    flush_worker(sender());

    lane = ucp_ep_config(ep)->key.keepalive_lane;
    if (lane == UCP_NULL_LANE) {
        UCS_TEST_SKIP_R("no keepalive lane");
    }

    {
        ucs::scoped_async_lock lock(worker->async);
        uct_ep = ucp_ep_get_lane(ep, lane);
        ucp_ep_set_lane(ep, lane, NULL);
    }

    /* The round in progress may have already passed the endpoint */
    round_count = worker->keepalive.round_count + 2;
    wait_for_cond(
            [&]() { return worker->keepalive.round_count >= round_count; },
            [&]() { progress(); });
    EXPECT_GE(worker->keepalive.round_count, round_count);

    {
        ucs::scoped_async_lock lock(worker->async);
        ucp_ep_set_lane(ep, lane, uct_ep);
    }

    send_recv(ep, receiver().worker(), receiver().ep(), 1, 1);
    flush_worker(sender());
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_wireup_keepalive)

class test_ucp_address_v2 : public test_ucp_wireup {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | WORKER_ADDR_V2, "tag");
        add_variant_with_value(variants, UCP_FEATURE_TAG,
                               TEST_TAG | WORKER_ADDR_V2 | UNIFIED_MODE,
                               "tag,unified");
    }

    void check_fp_values(double unpacked, double original)
    {
        double max_error = original / pow(2, _UCS_FP8_MANTISSA_BITS);
        EXPECT_NEAR(original, unpacked, max_error);
    }

    const uct_iface_attr_t *get_iface_attr(const ucp_address_entry_t *ae)
    {
        ucp_worker_h worker   = sender().worker();
        ucp_context_h context = worker->context;
        ucp_rsc_index_t rsc_index;
        uct_iface_is_reachable_params_t params;

        params.field_mask  = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                             UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR |
                             UCT_IFACE_IS_REACHABLE_FIELD_SCOPE;
        params.device_addr = ae->dev_addr;
        params.iface_addr  = ae->iface_addr;
        params.scope       = UCT_IFACE_REACHABILITY_SCOPE_DEVICE;

        UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
            auto wiface = ucp_worker_iface(worker, rsc_index);

            /* Compare resources by md_index, transport name, and device */
            if ((context->tl_rscs[rsc_index].md_index == ae->md_index) &&
                (context->tl_rscs[rsc_index].tl_name_csum ==
                 ae->tl_name_csum) &&
                uct_iface_is_reachable_v2(wiface->iface, &params)) {
                return &wiface->attr;
            }
        }

        return nullptr;
    }
};

// On some systems TCP has very low BW and high latency, which would be
// unpacked by min/max values of the corresponding fp8 types
UCS_TEST_SKIP_COND_P(test_ucp_address_v2, pack_iface_attrs,
                     has_transport("tcp")) {
    ucs_status_t status;
    size_t size;
    void *buffer;

    ucp_worker_h worker = sender().worker();

    status = ucp_address_pack(worker, NULL, &ucp_tl_bitmap_max,
                              UCP_ADDRESS_PACK_FLAGS_ALL, UCP_OBJECT_VERSION_V2,
                              NULL, UINT_MAX, &size, &buffer);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(buffer != NULL);

    ucp_unpacked_address unpacked_address;
    status = ucp_address_unpack(worker, buffer, UCP_ADDRESS_PACK_FLAGS_ALL,
                                &unpacked_address);
    if (status != UCS_OK) {
        ucs_free(buffer);
        ASSERT_UCS_OK(status);
    }

    EXPECT_EQ(UCP_OBJECT_VERSION_V2, unpacked_address.addr_version);

    const ucp_address_entry_t *ae;
    ucp_unpacked_address_for_each(ae, &unpacked_address) {
        auto attr = get_iface_attr(ae);
        ASSERT_NE(nullptr, attr);

        // Segment size is packed as a multiplicator of
        // UCP_ADDRESS_IFACE_SEG_SIZE_FACTOR, thus the unpacked value may be
        // smaller than the original value by up to 64 bytes.
        EXPECT_LT(ucp_address_iface_seg_size(attr) - ae->iface_attr.seg_size,
                  UCP_ADDRESS_IFACE_SEG_SIZE_FACTOR);
        check_fp_values(ae->iface_attr.overhead, attr->overhead);
        check_fp_values(ae->iface_attr.lat_ovh,
                        ucp_tl_iface_latency(worker->context, &attr->latency));
        check_fp_values(
                ae->iface_attr.bandwidth,
                ucp_tl_iface_bandwidth(worker->context, &attr->bandwidth));
    }

    ucs_free(unpacked_address.address_list);
    ucs_free(buffer);
}

UCS_TEST_SKIP_COND_P(test_ucp_address_v2, diff_seg_sizes,
                     get_variant_value() & UNIFIED_MODE,
                     "RNDV_THRESH=inf") {
    const unsigned size  = ucs_max(UCS_KBYTE, ucs::rand() % BUFFER_LENGTH);
    std::string str_size = ucs::to_string(size);

    UCS_TEST_MESSAGE << "seg_size " << size;

    m_env.push_back(new ucs::scoped_setenv("UCX_IB_SEG_SIZE", str_size.c_str()));
    m_env.push_back(new ucs::scoped_setenv("UCX_MM_SEG_SIZE", str_size.c_str()));
    m_env.push_back(new ucs::scoped_setenv("UCX_SELF_SEG_SIZE", str_size.c_str()));
    m_env.push_back(new ucs::scoped_setenv("UCX_SCOPY_SEG_SIZE", str_size.c_str()));

    entity *e = create_entity(true);

    e->connect(&receiver(), get_ep_params());
    receiver().connect(e, get_ep_params());

    send_recv(e->ep(), receiver().worker(), receiver().ep(), size, 1);
    send_recv(receiver().ep(), e->worker(), e->ep(), size, 1);
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_address_v2)


static uint64_t wireup_aux_local_iface_flags(int has_cm, int err_mode_peer)
{
    uint64_t flags = UCT_IFACE_FLAG_AM_BCOPY |
                     UCT_IFACE_FLAG_PENDING;

    if (!has_cm) {
        flags |= UCT_IFACE_FLAG_CONNECT_TO_IFACE;
    }

    if (err_mode_peer) {
        flags |= UCT_IFACE_FLAG_ERRHANDLE_PEER_FAILURE;
    }

    return flags;
}

static uint64_t wireup_aux_remote_iface_flags(int has_cm, int require_cb_async)
{
    uint64_t flags = UCP_ADDR_IFACE_FLAG_AM_SYNC;

    if (!has_cm) {
        flags |= UCP_ADDR_IFACE_FLAG_CONNECT_TO_IFACE;
        if (require_cb_async) {
            flags |= UCP_ADDR_IFACE_FLAG_CB_ASYNC;
        }
    }

    return flags;
}


class wireup_lane {
public:
    wireup_lane(ucp_worker_h worker, ucp_ep_h ep, ucp_lane_index_t lane,
                ucp_rsc_index_t rsc_index,
                const ucp_ep_config_key_t *key,
                const ucp_unpacked_address_t *remote_address,
                uct_ep_h uct_ep = NULL) :
        m_worker(worker), m_ep(ep), m_lane(lane), m_rsc_index(rsc_index),
        m_key(key), m_uct_ep(uct_ep), m_tl_rsc(NULL), m_attrs(NULL),
        m_address_entry(NULL)
    {
        if (m_rsc_index == UCP_NULL_RESOURCE) {
            return;
        }

        m_tl_rsc = &m_worker->context->tl_rscs[m_rsc_index];
        m_attrs  = ucp_worker_iface_get_attr(m_worker, m_rsc_index);
        m_address_entry = get_connected_address_entry(remote_address);
    }

    int is_valid() const
    {
        return m_rsc_index != UCP_NULL_RESOURCE;
    }

    operator int() const
    {
        return (int)m_lane;
    }

    const char* tl_name() const
    {
        return m_tl_rsc->tl_rsc.tl_name;
    }

    ucp_rsc_index_t rsc_index() const
    {
        return m_rsc_index;
    }

    size_t seg_size() const
    {
        return ucs_min(ucp_address_iface_seg_size(m_attrs),
                       (m_address_entry == NULL) ?
                       0 : m_address_entry->iface_attr.seg_size);
    }

    int is_local_aux_capable() const
    {
        uint64_t flags = wireup_aux_local_iface_flags(
                ucp_ep_config_key_has_cm_lane(m_key),
                m_key->err_mode == UCP_ERR_HANDLING_MODE_PEER);

        return ucs_test_all_flags(m_attrs->cap.flags, flags);
    }

    int is_remote_aux_capable(int require_cb_async = 1) const
    {
        uint64_t flags = wireup_aux_remote_iface_flags(
                ucp_ep_config_key_has_cm_lane(m_key), require_cb_async);

        return (m_address_entry != NULL) &&
               ucs_test_all_flags(m_address_entry->iface_attr.flags,
                                  flags);
    }

    int is_p2p() const
    {
        return ucp_ep_is_lane_p2p(m_ep, m_lane);
    }

    int is_p2p_transport() const
    {
        return ucp_worker_is_tl_p2p(m_worker, m_rsc_index) &&
               !ucp_worker_is_tl_device(m_worker, m_rsc_index);
    }

private:
    wireup_lane(const wireup_lane&);
    wireup_lane& operator=(const wireup_lane&);

    const ucp_address_entry_t*
    get_connected_address_entry(const ucp_unpacked_address_t *remote_address) const
    {
        const ucp_address_entry_t *address_entry;
        const ucp_address_entry_t *matched_address_entry = NULL;
        const ucp_ep_config_key_lane_t *key_lane = &m_key->lanes[m_lane];

        ucp_unpacked_address_for_each(address_entry, remote_address) {
            if (m_tl_rsc->tl_name_csum != address_entry->tl_name_csum) {
                continue;
            }

            if ((m_uct_ep != NULL) &&
                is_uct_ep_connected(m_uct_ep, address_entry)) {
                return address_entry;
            }

            if ((m_uct_ep == NULL) &&
                ucp_wireup_is_lane_connected(m_ep, m_lane, address_entry)) {
                return address_entry;
            }

            if (m_uct_ep != NULL) {
                continue;
            }

            if ((key_lane->dst_md_index == address_entry->md_index) &&
                (key_lane->dst_sys_dev == address_entry->sys_dev)) {
                matched_address_entry = address_entry;
            }
        }

        return matched_address_entry;
    }

    static int is_uct_ep_connected(uct_ep_h uct_ep,
                                   const ucp_address_entry_t *address_entry)
    {
        uct_ep_is_connected_params_t params = {};
        uint64_t field_mask;

        if ((address_entry->dev_addr == NULL) ||
            (address_entry->iface_addr == NULL)) {
            return 0;
        }

        params.device_addr = address_entry->dev_addr;
        params.iface_addr  = address_entry->iface_addr;
        params.field_mask  = UCT_EP_IS_CONNECTED_FIELD_DEVICE_ADDR |
                             UCT_EP_IS_CONNECTED_FIELD_IFACE_ADDR;

        if (address_entry->num_ep_addrs == 0) {
            /* coverity[var_deref_model] */
            return uct_ep_is_connected(uct_ep, &params);
        }

        field_mask = params.field_mask | UCT_EP_IS_CONNECTED_FIELD_EP_ADDR;
        for (unsigned i = 0; i < address_entry->num_ep_addrs; ++i) {
            if (address_entry->ep_addrs[i].addr == NULL) {
                continue;
            }

            params.field_mask = field_mask;
            params.ep_addr    = address_entry->ep_addrs[i].addr;

            if (uct_ep_is_connected(uct_ep, &params)) {
                return 1;
            }
        }

        return 0;
    }

    ucp_worker_h m_worker;
    ucp_ep_h m_ep;
    ucp_lane_index_t m_lane;
    ucp_rsc_index_t m_rsc_index;
    const ucp_ep_config_key_t *m_key;
    uct_ep_h m_uct_ep;
    const ucp_tl_resource_desc_t *m_tl_rsc;
    uct_iface_attr_t *m_attrs;
    const ucp_address_entry_t *m_address_entry;
};


static std::ostream& operator<<(std::ostream& os, const wireup_lane& lane)
{
    return os << lane.tl_name() << " (lane " << (int)lane
              << ", rsc_index " << (int)lane.rsc_index()
              << ", seg_size=" << lane.seg_size()
              << ", local_aux=" << lane.is_local_aux_capable()
              << ", remote_aux_async=" << lane.is_remote_aux_capable(1)
              << ", remote_aux=" << lane.is_remote_aux_capable(0)
              << ", p2p_transport=" << lane.is_p2p_transport()
              << ", p2p=" << lane.is_p2p() << ")";
}


class test_ucp_wireup_msg_lane : public test_ucp_wireup {
public:
    struct aux_candidate_info {
        aux_candidate_info(int require_cb_async = 0) :
            max_seg_size(0), max_rsc_index(UCP_NULL_RESOURCE),
            max_addr_index(0), require_cb_async(require_cb_async)
        {
        }

        int is_found() const
        {
            return max_rsc_index != UCP_NULL_RESOURCE;
        }

        size_t max_seg_size;
        ucp_rsc_index_t max_rsc_index;
        unsigned max_addr_index;
        int require_cb_async;
    };

    test_ucp_wireup_msg_lane()
    {
        modify_config("ADDRESS_VERSION", "v2");
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_wireup::get_test_variants(variants,
                                           UCP_FEATURE_TAG    |
                                           UCP_FEATURE_RMA    |
                                           UCP_FEATURE_STREAM |
                                           UCP_FEATURE_AM     |
                                           UCP_FEATURE_AMO32  |
                                           UCP_FEATURE_AMO64,
                                           true);
    }

    static uct_ep_h get_wireup_msg_ep(ucp_ep_h ep, ucp_lane_index_t lane)
    {
        uct_ep_h uct_ep             = ucp_ep_get_lane(ep, lane);
        ucp_wireup_ep_t *wireup_ep = (uct_ep == NULL) ? NULL :
                                     ucp_wireup_ep(uct_ep);

        return (wireup_ep == NULL) ? uct_ep :
                                     ucp_wireup_ep_get_msg_ep(wireup_ep);
    }

    static ucp_rsc_index_t get_wireup_msg_rsc_index(
            ucp_ep_h ep, ucp_lane_index_t lane, const ucp_ep_config_key_t *key)
    {
        uct_ep_h uct_ep             = ucp_ep_get_lane(ep, lane);
        ucp_wireup_ep_t *wireup_ep = (uct_ep == NULL) ? NULL :
                                     ucp_wireup_ep(uct_ep);

        return (wireup_ep == NULL) ? key->lanes[lane].rsc_index :
                                     ucp_wireup_ep_get_msg_rsc_index(wireup_ep);
    }

    static int is_aux_candidate(ucp_worker_h worker, ucp_ep_h ep,
                                unsigned ep_init_flags,
                                ucp_rsc_index_t rsc_index,
                                const ucp_address_entry_t *address_entry,
                                int require_cb_async, size_t *seg_size)
    {
        ucp_context_h context = worker->context;
        const ucp_tl_resource_desc_t *tl_rsc;
        const uct_md_attr_v2_t *md_attr;
        const uct_iface_attr_t *attrs;
        int has_cm;

        tl_rsc  = &context->tl_rscs[rsc_index];
        md_attr = &context->tl_mds[tl_rsc->md_index].attr;
        attrs   = ucp_worker_iface_get_attr(worker, rsc_index);
        has_cm  = ucp_ep_init_flags_has_cm(ep_init_flags);

        if (!context->config.ext.memtype_copy_enable &&
            (md_attr->flags & UCT_MD_FLAG_IPC_MEMTYPE_COPY) &&
            (md_attr->access_mem_types & ~UCS_BIT(UCS_MEMORY_TYPE_HOST))) {
            return 0;
        }

        if (!ucs_test_all_flags(attrs->cap.flags,
                                wireup_aux_local_iface_flags(
                                        has_cm,
                                        ep_init_flags &
                                        UCP_EP_INIT_ERR_MODE_PEER_FAILURE))) {
            return 0;
        }

        if (!ucs_test_all_flags(address_entry->iface_attr.flags,
                                wireup_aux_remote_iface_flags(
                                        has_cm, require_cb_async))) {
            return 0;
        }

        if (!ucp_wireup_is_reachable(ep, ep_init_flags, rsc_index,
                                     address_entry, NULL, 0)) {
            return 0;
        }

        *seg_size = ucs_min(ucp_address_iface_seg_size(attrs),
                            address_entry->iface_attr.seg_size);
        return *seg_size > 0;
    }

    static aux_candidate_info find_max_aux_candidate(
            ucp_worker_h worker, ucp_ep_h ep, unsigned ep_init_flags,
            const ucp_unpacked_address_t *remote_address,
            int require_cb_async)
    {
        aux_candidate_info result(require_cb_async);
        const ucp_address_entry_t *address_entry;
        ucp_context_h context = worker->context;
        ucp_rsc_index_t rsc_index;
        unsigned addr_index;
        size_t seg_size;

        UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
            ucp_unpacked_address_for_each(address_entry, remote_address) {
                addr_index = ucp_unpacked_address_index(remote_address,
                                                        address_entry);
                if (!is_aux_candidate(worker, ep, ep_init_flags, rsc_index,
                                      address_entry, require_cb_async,
                                      &seg_size)) {
                    continue;
                }

                UCS_TEST_MESSAGE << "  Wireup AUX candidate: "
                                 << context->tl_rscs[rsc_index].tl_rsc.tl_name
                                 << " (rsc_index " << (int)rsc_index
                                 << ", addr_index " << addr_index
                                 << ", seg_size=" << seg_size
                                 << ", require_cb_async="
                                 << require_cb_async << ")";

                if (!result.is_found() || (seg_size > result.max_seg_size)) {
                    result.max_seg_size   = seg_size;
                    result.max_rsc_index  = rsc_index;
                    result.max_addr_index = addr_index;
                }
            }
        }

        return result;
    }

    static size_t find_max_aux_lane_seg_size(
            ucp_worker_h worker, ucp_ep_h ep,
            const ucp_ep_config_key_t *key,
            const ucp_unpacked_address_t *remote_address)
    {
        size_t max_seg_size = 0;
        ucp_lane_index_t lane;

        for (lane = 0; lane < key->num_lanes; ++lane) {
            ucp_rsc_index_t rsc_index = key->lanes[lane].rsc_index;
            if (rsc_index == UCP_NULL_RESOURCE) {
                continue;
            }

            wireup_lane lane_info(worker, ep, lane, rsc_index, key,
                                  remote_address);
            if (!lane_info.is_local_aux_capable() ||
                !lane_info.is_remote_aux_capable()) {
                continue;
            }

            UCS_TEST_MESSAGE << "  Wireup AUX lane candidate: " << lane_info;
            max_seg_size = ucs_max(max_seg_size, lane_info.seg_size());
        }

        return max_seg_size;
    }

};

/* Test that AUX transport selection picks the highest non-zero effective
 * seg_size among reachable candidates. */
UCS_TEST_P(test_ucp_wireup_msg_lane, select_aux_transport_highest_seg_size) {
    entity *e = create_entity(true);
    ucp_ep_params_t ep_params = get_ep_params();
    unsigned ep_init_flags    = ucp_ep_init_flags(e->worker(), &ep_params);
    e->connect(&receiver(), ep_params);

    unpacked_address remote_address(receiver().worker());
    remote_address.unpack(e->worker());

    aux_candidate_info aux_info = find_max_aux_candidate(
            e->worker(), e->ep(), ep_init_flags, &remote_address.address, 1);
    if (!aux_info.is_found()) {
        aux_info = find_max_aux_candidate(e->worker(), e->ep(), ep_init_flags,
                                          &remote_address.address, 0);
    }

    if (!aux_info.is_found()) {
        UCS_TEST_SKIP_R("No AUX candidate");
    }

    const uct_iface_attr_t *attrs = ucp_worker_iface_get_attr(
            e->worker(), aux_info.max_rsc_index);
    size_t local_seg_size = ucp_address_iface_seg_size(attrs);
    ASSERT_GT(local_seg_size, 1ul);
    ASSERT_LT(aux_info.max_addr_index, remote_address.address.address_count);

    ucp_address_entry_t address_list[2];
    address_list[0] = remote_address.address.address_list[
            aux_info.max_addr_index];
    address_list[1] = address_list[0];
    address_list[0].iface_attr.seg_size = local_seg_size / 2;
    address_list[1].iface_attr.seg_size = local_seg_size;

    ucp_unpacked_address_t test_address = remote_address.address;
    test_address.address_count = ucs_static_array_size(address_list);
    test_address.address_list  = address_list;

    ucp_tl_bitmap_t tl_bitmap;
    UCS_STATIC_BITMAP_RESET_ALL(&tl_bitmap);
    UCS_STATIC_BITMAP_SET(&tl_bitmap, aux_info.max_rsc_index);

    ucp_wireup_select_info_t select_info = {};
    ucs_status_t status = ucp_wireup_select_aux_transport(
            e->ep(), ep_init_flags, tl_bitmap, &test_address, UINT64_MAX,
            UINT64_MAX, &select_info);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(aux_info.max_rsc_index, select_info.rsc_index);
    EXPECT_EQ(1u, select_info.addr_index);
    EXPECT_EQ((double)local_seg_size, select_info.score);
}

/* Test that wireup msg transport selects the highest seg_size among eligible
 * endpoint lanes. */
UCS_TEST_P(test_ucp_wireup_msg_lane, select_highest_seg_size_lane) {
    entity *e = create_entity(true);
    ucp_ep_params_t ep_params = get_ep_params();
    e->connect(&receiver(), ep_params);

    const ucp_ep_config_t *config = ucp_ep_config(e->ep());
    if (config->key.wireup_msg_lane == UCP_NULL_LANE) {
        UCS_TEST_SKIP_R("No wireup_msg_lane selected");
    }

    ucp_lane_index_t wireup_msg_lane = config->key.wireup_msg_lane;
    uct_ep_h wireup_msg_ep = get_wireup_msg_ep(e->ep(), wireup_msg_lane);
    ucp_rsc_index_t wireup_rsc_index =
            get_wireup_msg_rsc_index(e->ep(), wireup_msg_lane, &config->key);
    unpacked_address remote_address(receiver().worker());
    remote_address.unpack(e->worker());
    wireup_lane wireup_info(e->worker(), e->ep(), wireup_msg_lane,
                            wireup_rsc_index, &config->key,
                            &remote_address.address, wireup_msg_ep);

    UCS_TEST_MESSAGE << "Selected wireup message transport: " << wireup_info;

    size_t max_aux_seg_size = find_max_aux_lane_seg_size(
            e->worker(), e->ep(), &config->key, &remote_address.address);

    if (max_aux_seg_size > 0) {
        EXPECT_TRUE(wireup_info.is_local_aux_capable())
            << "Wireup transport " << wireup_info.tl_name()
            << " does not satisfy local AUX criteria";
        EXPECT_TRUE(wireup_info.is_remote_aux_capable())
            << "Wireup transport " << wireup_info.tl_name()
            << " does not satisfy remote AUX criteria";
        EXPECT_EQ(wireup_info.seg_size(), max_aux_seg_size)
            << "Wireup transport " << wireup_info.tl_name()
            << " (seg_size=" << wireup_info.seg_size()
            << ") does not have the maximum available AUX lane seg_size ("
            << max_aux_seg_size << ")";
    } else {
        /* ucp_wireup_select_wireup_msg_lane() falls back to a p2p-capable
         * transport, which is distinct from the final p2p lane bitmap. */
        EXPECT_TRUE(wireup_info.is_p2p_transport())
            << "Expected wireup transport " << wireup_info.tl_name()
            << " to fallback to a p2p-capable transport when no endpoint lane "
               "satisfies the AUX criteria";
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_msg_lane, all, "^sm")

/*
 * Without the registration cache CMA outscores RC, which pays for memory
 * registration, so it is selected first, although it is much slower than RC.
 * The address of a wireup request has only the transports of the peer lanes,
 * and the lanes selected from it must be the same as from the worker address,
 * so CMA must not take a lane slot even when it is selected first.
 */
class test_ucp_wireup_bw_lanes : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_TAG | UCP_FEATURE_RMA);
    }

protected:
    void init() override
    {
        /* Proto v1 selects at most MAX_RNDV_RAILS RMA BW lanes */
        modify_config("PROTO_ENABLE", "n");
        modify_config("RCACHE_ENABLE", "n");
        modify_config("MAX_RNDV_RAILS", "2");
        modify_config("IB_NUM_PATHS", "2", SETENV_IF_NOT_EXIST);
        /* CMA outscores RC and is too slow for it on any device */
        modify_config("IB_MEM_REG_OVERHEAD", "10ms", SETENV_IF_NOT_EXIST);
        modify_config("CMA_BW", "50MBs", SETENV_IF_NOT_EXIST);
        ucp_test::init();

        if (!has_resource(sender(), "cma") ||
            (!has_resource(sender(), "rc_mlx5") &&
             !has_resource(sender(), "rc_verbs"))) {
            UCS_TEST_SKIP_R("cma and rc are required");
        }
    }

    static unsigned num_rma_bw_lanes(const ucp_ep_config_key_t &key)
    {
        unsigned num_lanes = 0;

        while ((num_lanes < UCP_MAX_LANES) &&
               (key.rma_bw_lanes[num_lanes] != UCP_NULL_LANE)) {
            ++num_lanes;
        }

        return num_lanes;
    }

    /* The transport, device and path of a lane */
    static std::string
    lane_str(entity &e, const ucp_ep_config_key_t &key, ucp_lane_index_t lane)
    {
        const uct_tl_resource_desc_t &rsc =
                e.ucph()->tl_rscs[key.lanes[lane].rsc_index].tl_rsc;
        std::stringstream ss;

        ss << rsc.tl_name << "/" << rsc.dev_name << "."
           << static_cast<unsigned>(key.lanes[lane].path_index);
        return ss.str();
    }

    /* The lanes of a key, for failure messages */
    static std::string lanes_str(entity &e, const ucp_ep_config_key_t &key)
    {
        std::string result;

        for (ucp_lane_index_t lane = 0; lane < key.num_lanes; ++lane) {
            result += " " + lane_str(e, key, lane);
        }

        return result;
    }

    /* The RMA BW lanes of a key, in any order */
    static std::multiset<std::string>
    rma_bw_lanes(entity &e, const ucp_ep_config_key_t &key)
    {
        std::multiset<std::string> result;

        for (unsigned i = 0; i < num_rma_bw_lanes(key); ++i) {
            result.insert(lane_str(e, key, key.rma_bw_lanes[i]));
        }

        return result;
    }

    /* A peer with the registration cache, so it prefers RC to CMA */
    entity &create_rcache_peer()
    {
        modify_config("RCACHE_ENABLE", "try");
        entity &peer = *create_entity();
        if (peer.ucph()->rcache == NULL) {
            UCS_TEST_SKIP_R("registration cache is not available");
        }

        return peer;
    }
};

UCS_TEST_P(test_ucp_wireup_bw_lanes, request_address) {
    unpacked_address sender_address(sender().worker());
    unpacked_address receiver_address(receiver().worker());
    unpacked_address request_address(receiver().worker());
    ucp_ep_config_key_t receiver_key, full_key, request_key;
    ucp_tl_bitmap_t tl_bitmap;

    sender_address.unpack(receiver().worker());
    receiver_address.unpack(sender().worker());
    select_lanes(receiver(), sender_address.address, receiver_key);
    select_lanes(sender(), receiver_address.address, full_key);

    /* Pack the transports of the receiver lanes, as a wireup request does. The
     * request also has the aux transport, which cannot be an RMA BW lane */
    ucp_ep_get_tl_bitmap(&receiver_key, &tl_bitmap);
    request_address.unpack(sender().worker(), tl_bitmap);
    select_lanes(sender(), request_address.address, request_key);

    /* CMA is too slow, so the lanes are selected again without it, and both
     * RMA BW lanes are on RC */
    const std::multiset<std::string> lanes = rma_bw_lanes(sender(), full_key);
    EXPECT_EQ(2u, lanes.size()) << "lanes:" << lanes_str(sender(), full_key);
    EXPECT_TRUE(std::none_of(lanes.begin(), lanes.end(),
                             [](const std::string &lane) {
                                 return lane.find("cma/") == 0;
                             }))
            << "lanes:" << lanes_str(sender(), full_key);
    EXPECT_TRUE(ucp_ep_config_is_equal(&full_key, &request_key))
            << "full address lanes:" << lanes_str(sender(), full_key)
            << ", request address lanes:" << lanes_str(sender(), request_key);
}

/* With the registration cache the peer prefers RC to CMA, so it selects RC
 * first, while the sender selects CMA first. Both must still select the same
 * RMA BW lanes, from the worker address and from the wireup request address */
UCS_TEST_P(test_ucp_wireup_bw_lanes, rcache_peer) {
    entity &peer = create_rcache_peer();
    unpacked_address sender_address(sender().worker());
    unpacked_address peer_address(peer.worker());
    unpacked_address request_address(sender().worker());
    ucp_ep_config_key_t sender_key, peer_key, request_key;
    ucp_tl_bitmap_t tl_bitmap;

    sender_address.unpack(peer.worker());
    peer_address.unpack(sender().worker());
    select_lanes(sender(), peer_address.address, sender_key);
    select_lanes(peer, sender_address.address, peer_key);

    /* The peer selects its lanes again from the sender wireup request */
    ucp_ep_get_tl_bitmap(&sender_key, &tl_bitmap);
    request_address.unpack(peer.worker(), tl_bitmap);
    select_lanes(peer, request_address.address, request_key);

    EXPECT_EQ(rma_bw_lanes(sender(), sender_key), rma_bw_lanes(peer, peer_key));
    EXPECT_EQ(rma_bw_lanes(sender(), sender_key),
              rma_bw_lanes(peer, request_key));
}

/* The sender and the peer connect to each other, as ucx_perftest does with the
 * registration cache only on the client, and must get the same RMA BW lanes */
UCS_TEST_P(test_ucp_wireup_bw_lanes, rcache_peer_connect) {
    entity &peer = create_rcache_peer();

    sender().connect(&peer, get_ep_params());
    peer.connect(&sender(), get_ep_params());
    flush_workers();

    EXPECT_EQ(rma_bw_lanes(sender(), ucp_ep_config(sender().ep())->key),
              rma_bw_lanes(peer, ucp_ep_config(peer.ep())->key));
}

UCS_TEST_P(test_ucp_wireup_bw_lanes, older_peer) {
    unpacked_address receiver_address(receiver().worker());
    ucp_ep_config_key_t key;

    receiver_address.unpack(sender().worker());
    receiver_address.address.dst_version =
            UCP_MIN_DST_VERSION_WIREUP_SKIP_SLOW_LANES - 1;
    select_lanes(sender(), receiver_address.address, key);

    /* With an older peer CMA still takes a lane slot and is dropped */
    EXPECT_EQ(1u, num_rma_bw_lanes(key))
            << "lanes:" << lanes_str(sender(), key);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_bw_lanes, cma_rcx,
                              "posix,sysv,cma,rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_bw_lanes, cma_rcv,
                              "posix,sysv,cma,rc_v")

class test_ucp_wireup_separate_am_lane : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_AM | UCP_FEATURE_RMA);
    }

protected:
    void init() override
    {
        /* Select an RMA BW lane for the RMA API, without rendezvous. */
        modify_config("PROTO_ENABLE", "y");
        modify_config("MAX_RNDV_RAILS", "0");
        modify_config("MAX_RMA_RAILS", "1");
        modify_config("IB_NUM_PATHS", "1", SETENV_IF_NOT_EXIST);
        ucp_test::init();

        /* Keep only the device of the AM lane, so that the RMA BW lane can
         * only share it or use another path of it */
        const std::string am_device = am_lane_device();
        m_entities.clear();
        modify_config("NET_DEVICES", am_device);
        ucp_test::init();
    }

    std::string am_lane_device()
    {
        unpacked_address receiver_address(receiver().worker());
        ucp_ep_config_key_t key;

        receiver_address.unpack(sender().worker());
        select_lanes(sender(), receiver_address.address, key);
        EXPECT_NE(UCP_NULL_LANE, key.am_lane);
        return sender().ucph()->tl_rscs[key.lanes[key.am_lane].rsc_index]
                .tl_rsc.dev_name;
    }

    static void
    check_am_lane_separation(const ucp_ep_config_key_t &key,
                             bool expect_separate)
    {
        ASSERT_NE(UCP_NULL_LANE, key.am_lane);
        ASSERT_NE(UCP_NULL_LANE, key.rma_bw_lanes[0]);
        EXPECT_EQ(expect_separate, key.am_lane != key.rma_bw_lanes[0])
                << "am_lane=" << static_cast<unsigned>(key.am_lane)
                << " rma_bw_lane="
                << static_cast<unsigned>(key.rma_bw_lanes[0]);
    }

    void check_am_lane_separation(bool expect_separate)
    {
        unpacked_address receiver_address(receiver().worker());
        ucp_ep_config_key_t key;

        receiver_address.unpack(sender().worker());
        select_lanes(sender(), receiver_address.address, key);
        check_am_lane_separation(key, expect_separate);
    }

    void check_connect()
    {
        sender().connect(&receiver(), get_ep_params());
        receiver().connect(&sender(), get_ep_params());
        flush_workers();
        check_am_lane_separation(ucp_ep_config(sender().ep())->key, true);
        check_am_lane_separation(ucp_ep_config(receiver().ep())->key, true);
    }
};

UCS_TEST_P(test_ucp_wireup_separate_am_lane, auto_mode,
           "AM_LANE_MODE=auto")
{
    check_am_lane_separation(false);
}

UCS_TEST_P(test_ucp_wireup_separate_am_lane, dedicated,
           "AM_LANE_MODE=dedicated")
{
    check_am_lane_separation(true);
}

UCS_TEST_P(test_ucp_wireup_separate_am_lane, dedicated_connect,
           "AM_LANE_MODE=dedicated")
{
    check_connect();
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_separate_am_lane, rcx, "rc_x")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_wireup_separate_am_lane, rcv, "rc_v")

class test_ucp_reconfig_connect_remote : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant> &variants)
    {
        add_variant(variants, UCP_FEATURE_RMA);
    }

    void init() override
    {
        if (!is_proto_enabled()) {
            UCS_TEST_SKIP_R("Proto v2 is disabled");
        }

        modify_config("PROTOS", "^put*");
        ucp_test::init();
    }
};

/*
 * This test excludes all put protocols to force proto_reconfig for put
 * operations and verifies the request completes with UCS_ERR_CANCELED rather
 * than hanging.
 */
UCS_TEST_P(test_ucp_reconfig_connect_remote, put_canceled)
{
    ucs::watchdog_set(ucs::WATCHDOG_TEST, 30.0);
    scoped_log_handler slh(wrap_errors_logger);

    sender().connect(&receiver(), get_ep_params());
    if (!is_loopback()) {
        receiver().connect(&sender(), get_ep_params());
    }

    static const size_t size = 4096;
    std::vector<uint8_t> sendbuf(size, 0xab);
    mapped_buffer recvbuf(size, receiver());
    ucs::handle<ucp_rkey_h> rkey;
    recvbuf.rkey(sender(), rkey);

    ucp_request_param_t param = {};
    auto sreq                 = ucp_put_nbx(sender().ep(), sendbuf.data(), size,
                                            (uintptr_t)recvbuf.ptr(),
                                            rkey.get(), &param);
    ucs_status_t status       = request_wait(sreq);
    EXPECT_EQ(UCS_ERR_CANCELED, status);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_reconfig_connect_remote, tcp, "tcp")


/* The token sections of a LANES_ADDR message are parsed before the addresses,
 * so a malformed section must be rejected rather than shift the addresses. */
class test_ucp_wireup_token_section : public ucs::test {
protected:
    /* One length byte per lane, followed by the tokens themselves */
    static std::vector<uint8_t>
    make_section(const std::vector<uint8_t> &lengths)
    {
        std::vector<uint8_t> section(lengths);

        for (std::vector<uint8_t>::const_iterator it = lengths.begin();
             it != lengths.end(); ++it) {
            section.insert(section.end(), *it, 0xab);
        }

        return section;
    }

    static const ucp_lane_map_t THREE_LANES;
};

const ucp_lane_map_t test_ucp_wireup_token_section::THREE_LANES =
        UCS_BIT(0) | UCS_BIT(3) | UCS_BIT(5);

UCS_TEST_F(test_ucp_wireup_token_section, skip) {
    std::vector<uint8_t> section = make_section({4, 0, 7});
    size_t consumed;

    /* The address follows the section, so extra bytes must be left alone */
    section.push_back(0xff);

    ASSERT_UCS_OK(ucp_wireup_skip_token_section(THREE_LANES, &section[0],
                                                section.size(), &consumed));
    EXPECT_EQ(section.size() - 1, consumed);

    /* Without lanes there is no section at all */
    ASSERT_UCS_OK(ucp_wireup_skip_token_section(0, &section[0], section.size(),
                                                &consumed));
    EXPECT_EQ(0ul, consumed);

    /* Empty tokens: one zero length per lane, which is what the wire carries
     * until tokens are exchanged */
    section = make_section({0, 0, 0});
    section.push_back(0xff);
    ASSERT_UCS_OK(ucp_wireup_skip_token_section(THREE_LANES, &section[0],
                                                section.size(), &consumed));
    EXPECT_EQ(3ul, consumed);
}

UCS_TEST_F(test_ucp_wireup_token_section, skip_truncated) {
    std::vector<uint8_t> section = make_section({4, 0, 7});
    size_t consumed;

    /* Cut in the length array, and then in the tokens themselves */
    EXPECT_EQ(UCS_ERR_MESSAGE_TRUNCATED,
              ucp_wireup_skip_token_section(THREE_LANES, &section[0], 2,
                                            &consumed));
    EXPECT_EQ(UCS_ERR_MESSAGE_TRUNCATED,
              ucp_wireup_skip_token_section(THREE_LANES, &section[0],
                                            section.size() - 1, &consumed));
}

/* lengths[] follows set-bit order, not lane index. 0, 3, 5 must not be
 * stored in slots 0, 1, 2. */
UCS_TEST_F(test_ucp_wireup_token_section, read_lanes) {
    std::vector<uint8_t> section = make_section({4, 0, 7});
    ucp_wireup_lane_token_t slots[UCP_MAX_LANES] = {};
    const uint8_t *tokens;
    size_t consumed;

    section.push_back(0xff);
    ASSERT_UCS_OK(ucp_wireup_read_token_section(THREE_LANES, &section[0],
                                                section.size(), &consumed,
                                                slots));
    EXPECT_EQ(section.size() - 1, consumed);

    tokens = &section[3];
    EXPECT_EQ(4, slots[0].len);
    EXPECT_EQ(tokens, static_cast<const uint8_t*>(slots[0].token));
    EXPECT_EQ(0, slots[3].len);
    EXPECT_EQ(nullptr, slots[3].token);
    EXPECT_EQ(7, slots[5].len);
    EXPECT_EQ(tokens + 4, static_cast<const uint8_t*>(slots[5].token));
    EXPECT_EQ(0, slots[1].len);
    EXPECT_EQ(nullptr, slots[1].token);
}
