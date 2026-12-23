/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2015. ALL RIGHTS RESERVED.
* Copyright (C) UT-Battelle, LLC. 2016.  ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include "test_ucp_memheap.h"
#include "test_ucp_wireup.h"

extern "C" {
#include <ucp/core/ucp_types.h> /* for atomic mode */
#include <ucp/core/ucp_ep.inl>
#include <ucp/core/ucp_mm.h>
#include <ucp/wireup/wireup_cm.h>
}

template <typename T>
class test_ucp_atomic : public test_ucp_memheap {
public:
    /* Test variants */
    enum {
        ATOMIC_MODE = UCS_MASK(2),
        ODP         = UCS_BIT(2)
    };

    static void get_test_variants(std::vector<ucp_test_variant>& variants,
                                  int variant, const std::string& name)
    {
        uint64_t features = (sizeof(T) == sizeof(uint32_t)) ?
                            UCP_FEATURE_AMO32 : UCP_FEATURE_AMO64;
        add_variant_with_value(variants, features, variant | UCP_ATOMIC_MODE_CPU, "cpu" + name);
        add_variant_with_value(variants, features, variant | UCP_ATOMIC_MODE_DEVICE, "device" + name);
        add_variant_with_value(variants, features, variant | UCP_ATOMIC_MODE_GUESS, "guess" + name);

        /* Do not force using device atomics when testing ODP, since some
         * configurations do not support it. Allow a fallback to SW emulation
         * in this case.
         */
        add_variant_with_value(variants, features, variant | UCP_ATOMIC_MODE_GUESS | ODP, "guess/odp");
    }

    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        get_test_variants(variants, 0, "");
    }

    struct send_func_data {
        ucp_atomic_op_t   op;
        ucs_memory_type_t send_mem_type;
        ucs_memory_type_t recv_mem_type;
    };

    void post(size_t size, void *expected_data, ucp_mem_h memh,
              void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        const send_func_data* data = (send_func_data*)arg;
        T value                    = (T)ucs::rand() * (T)ucs::rand();
        T prev;
        T result;

        mem_buffer::copy_to(expected_data, &value, sizeof(T),
                            data->send_mem_type);
        mem_buffer::copy_from(&prev, target_ptr, sizeof(T),
                              data->recv_mem_type);
        result = atomic_op_result(data->op, value, prev, 0);

        ucp_request_param_t param;
        param.op_attr_mask = 0;
        ucs_status_t status = do_atomic(data->op, size, target_ptr, rkey,
                                        expected_data, param);
        ASSERT_UCS_OK(status);
        mem_buffer::copy_to(expected_data, &result, sizeof(T),
                            data->send_mem_type);
    }

    void misaligned_post(size_t size, void *expected_data, ucp_mem_h memh,
                         void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        const send_func_data* data = (send_func_data*)arg;
        T value = 0;

        /* remote should not change */
        mem_buffer::copy_between(expected_data, target_ptr, sizeof(T),
                                 data->send_mem_type, data->recv_mem_type);

        ucp_request_param_t param;
        param.op_attr_mask  = 0;
        ucs_status_t status = do_atomic(*(ucp_atomic_op_t*)arg, size,
                                        UCS_PTR_BYTE_OFFSET(target_ptr, 1),
                                        rkey, &value, param);
        EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
    }

    void fetch(size_t size, void *expected_data, ucp_mem_h memh,
               void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        const send_func_data* data = (send_func_data*)arg;
        T value                    = (T)ucs::rand() * (T)ucs::rand();
        T prev;
        T reply_data;
        T result;

        mem_buffer::copy_to(expected_data, &value, sizeof(T),
                            data->send_mem_type);
        mem_buffer::copy_from(&prev, target_ptr, sizeof(T),
                              data->recv_mem_type);
        reply_data = ((data->op == UCP_ATOMIC_OP_CSWAP) && (ucs::rand() % 2)) ?
                     prev : /* cswap success */
                     ((T)ucs::rand() * (T)ucs::rand());
        result = atomic_op_result(data->op, value, prev, reply_data);

        ucp_request_param_t param;
        param.op_attr_mask = UCP_OP_ATTR_FIELD_REPLY_BUFFER;
        param.reply_buffer = &reply_data;

        ucs_status_t status = do_atomic(data->op, size, target_ptr, rkey,
                                        expected_data, param);
        ASSERT_UCS_OK(status);
        mem_buffer::copy_to(expected_data, &result, sizeof(T),
                            data->send_mem_type);

        EXPECT_EQ(prev, reply_data); /* expect the previous value */
    }

protected:
    static const uint64_t POST_ATOMIC_OPS  = UCS_BIT(UCP_ATOMIC_OP_ADD) |
                                             UCS_BIT(UCP_ATOMIC_OP_AND) |
                                             UCS_BIT(UCP_ATOMIC_OP_OR)  |
                                             UCS_BIT(UCP_ATOMIC_OP_XOR);
    static const uint64_t FETCH_ATOMIC_OPS = POST_ATOMIC_OPS             |
                                             UCS_BIT(UCP_ATOMIC_OP_SWAP) |
                                             UCS_BIT(UCP_ATOMIC_OP_CSWAP);

    virtual void init() {
        int atomic_mode = get_variant_value() & ATOMIC_MODE;
        int odp         = get_variant_value() & ODP;
        const char *atomic_mode_cfg =
                        (atomic_mode == UCP_ATOMIC_MODE_CPU)    ? "cpu" :
                        (atomic_mode == UCP_ATOMIC_MODE_DEVICE) ? "device" :
                        (atomic_mode == UCP_ATOMIC_MODE_GUESS)  ? "guess" :
                        "";
        modify_config("ATOMIC_MODE", atomic_mode_cfg);

        if (odp) {
            modify_config("REG_NONBLOCK_MEM_TYPES", "host");
            modify_config("IB_MLX5_DEVX_OBJECTS", "", SETENV_IF_NOT_EXIST);
        }
        test_ucp_memheap::init();

        if (odp && !(check_amo_odp_supported(sender(), UCS_MEMORY_TYPE_HOST))) {
            cleanup();
            UCS_TEST_SKIP_R("No AMO lanes with ODP support");
        }
    }

    static unsigned default_num_iters() {
        return ucs_max(32000 / ucs::test_time_multiplier(), 1);
    }

    void test(send_func_t send_func, uint64_t op_mask,
              unsigned num_iters = default_num_iters()) {
        test_mem_types(send_func, num_iters, op_mask, true);
        test_mem_types(send_func, num_iters, op_mask, false);
    }

    ucs_status_t do_atomic(ucp_atomic_op_t op, size_t size, void *target_ptr,
                           ucp_rkey_h rkey, void *value,
                           ucp_request_param_t &param)
    {
        param.op_attr_mask |= UCP_OP_ATTR_FIELD_DATATYPE;
        param.datatype      = ucp_dt_make_contig(sizeof(T));

        EXPECT_EQ(sizeof(T), size);
        ucs_status_ptr_t status_ptr = ucp_atomic_op_nbx(
                sender().ep(), op, value, 1, (uintptr_t)target_ptr,
                rkey, &param);
        return request_wait(status_ptr);
    }

private:
    bool check_amo_odp_supported(const entity &e, ucs_memory_type_t mem_type)
    {
        const ucp_ep_config_key_t *key = &ucp_ep_config(e.ep())->key;
        ucp_lane_index_t lane;

        for (lane = 0; key->amo_lanes[lane] != UCP_NULL_LANE; ++lane) {
            if (ucp_ep_md_attr(e.ep(), lane)->reg_nonblock_mem_types &
                UCS_BIT(mem_type)) {
                return true;
            }
        }

        return false;
    }

    static T atomic_op_result(ucp_atomic_op_t op, T x, T y, T z) {
        switch (op) {
        case UCP_ATOMIC_OP_ADD:
            return x + y;
        case UCP_ATOMIC_OP_SWAP:
            return x;
        case UCP_ATOMIC_OP_CSWAP:
            return (x == y) ? z : y;
        case UCP_ATOMIC_OP_AND:
            return x & y;
        case UCP_ATOMIC_OP_OR:
            return x | y;
        case UCP_ATOMIC_OP_XOR:
            return x ^ y;
        default:
            return 0;
        }
    }

    static std::string opcode_name(ucp_atomic_op_t op) {
        switch (op) {
        case UCP_ATOMIC_OP_ADD:
            return "ADD";
        case UCP_ATOMIC_OP_SWAP:
            return "SWAP";
        case UCP_ATOMIC_OP_CSWAP:
            return "CSWAP";
        case UCP_ATOMIC_OP_AND:
            return "AND";
        case UCP_ATOMIC_OP_OR:
            return "OR";
        case UCP_ATOMIC_OP_XOR:
            return "XOR";
        default:
            return 0;
        }
    }

    void test_mem_types(send_func_t send_func, unsigned num_iters,
                        uint64_t op_mask, int is_ep_flush) {
        const int atomic_mode                                     =
                get_variant_value() & ATOMIC_MODE;
        const std::vector<std::vector<ucs_memory_type_t> >& pairs =
                ucs::supported_mem_type_pairs();

        for (size_t i = 0; i < pairs.size(); ++i) {
            ucs_memory_type_t send_mem_type = pairs[i][0], recv_mem_type = pairs[i][1];
            if (!UCP_MEM_IS_HOST(send_mem_type) || !UCP_MEM_IS_HOST(recv_mem_type)) {
                /* Memory type atomics are fully supported only with new protocols */
                if (!is_proto_enabled()) {
                    continue;
                }

                /* ODP is currently tested only for host memory */
                if (get_variant_value() & ODP) {
                    continue;
                }

                static const std::string tls[] = {"ud_v", "ud_x", "rc_v", "tcp",
                                                  "srd"};
                /* Target memory type atomics emulation not supported yet */
                if (((atomic_mode == UCP_ATOMIC_MODE_CPU) ||
                     has_any_transport(tls, ucs_static_array_size(tls))) &&
                    !UCP_MEM_IS_HOST(recv_mem_type)) {
                    continue;
                }

                /* GPU-direct to managed not supported */
                if ((atomic_mode != UCP_ATOMIC_MODE_CPU) &&
                    UCP_MEM_IS_CUDA_MANAGED(recv_mem_type)) {
                    continue;
                }

                /* GPU-direct required for destination CUDA */
                if (UCP_MEM_IS_CUDA(recv_mem_type) &&
                    !check_reg_mem_types(sender(), recv_mem_type)) {
                    continue;
                }
            }

            test_all_opcodes(send_func, num_iters, op_mask, is_ep_flush,
                             send_mem_type, recv_mem_type);
        }
    }

    void test_all_opcodes(send_func_t send_func, unsigned num_iters,
                          uint64_t op_mask, int is_ep_flush,
                          ucs_memory_type_t send_mem_type,
                          ucs_memory_type_t recv_mem_type) {
        ucs::detail::message_stream ms("INFO");

        ms << ucs_memory_type_names[send_mem_type] << "->" <<
              ucs_memory_type_names[recv_mem_type] << " ";

        unsigned op_value;
        ucs_for_each_bit(op_value, op_mask) {
            send_func_data data;
            data.op            = static_cast<ucp_atomic_op_t>(op_value);
            data.send_mem_type = send_mem_type;
            data.recv_mem_type = recv_mem_type;

            ms << opcode_name(data.op) << " ";
            test_xfer(send_func, sizeof(T), num_iters, sizeof(T),
                      send_mem_type, recv_mem_type, 0,
                      is_ep_flush, 0, &data);
        }
    }
};

class test_ucp_atomic32 : public test_ucp_atomic<uint32_t> {
};

UCS_TEST_P(test_ucp_atomic32, post) {
    test(static_cast<send_func_t>(&test_ucp_atomic32::post), POST_ATOMIC_OPS);
}

UCS_TEST_P(test_ucp_atomic32, fetch) {
    test(static_cast<send_func_t>(&test_ucp_atomic32::fetch), FETCH_ATOMIC_OPS);
}

UCP_INSTANTIATE_TEST_CASE_GPU_AWARE(test_ucp_atomic32)

class test_ucp_atomic64 : public test_ucp_atomic<uint64_t> {
public:
    void reject(size_t size, void *expected_data, ucp_mem_h memh,
                void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        const auto mem_type = *static_cast<ucs_memory_type_t*>(arg);
        const ucs_status_t expected_status = is_proto_enabled() ?
                UCS_ERR_CANCELED : UCS_ERR_UNSUPPORTED;
        uint64_t value           = 1;
        uint64_t reply           = 0;
        ucp_request_param_t param = {};
        const scoped_log_handler slh(hide_errors_logger);
        void *req;

        ASSERT_EQ(sizeof(value), size);
        ASSERT_EQ(mem_type, rkey->mem_type);
        mem_buffer::copy_from(expected_data, target_ptr, size, mem_type);

        param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE;
        param.datatype     = ucp_dt_make_contig(size);
        req = ucp_atomic_op_nbx(sender().ep(), UCP_ATOMIC_OP_ADD, &value, 1,
                                (uintptr_t)target_ptr, rkey, &param);
        ASSERT_EQ(expected_status, request_wait(req));

        param.op_attr_mask |= UCP_OP_ATTR_FIELD_REPLY_BUFFER;
        param.reply_buffer  = &reply;
        req = ucp_atomic_op_nbx(sender().ep(), UCP_ATOMIC_OP_ADD, &value, 1,
                                (uintptr_t)target_ptr, rkey, &param);
        ASSERT_EQ(expected_status, request_wait(req));
        EXPECT_EQ(0u, reply);
        EXPECT_FALSE(sender().ep()->flags & UCP_EP_FLAG_FAILED);
    }
};

UCS_TEST_P(test_ucp_atomic64, post) {
    test(static_cast<send_func_t>(&test_ucp_atomic64::post), POST_ATOMIC_OPS);
}

UCS_TEST_P(test_ucp_atomic64, fetch) {
    test(static_cast<send_func_t>(&test_ucp_atomic64::fetch), FETCH_ATOMIC_OPS);
}

UCS_TEST_P(test_ucp_atomic64, cpu_mode_non_cpu_target)
{
    const ucp_context_h context = receiver().ucph();
    uint64_t detect_mem_types   = 0;
    bool tested                = false;

    if ((get_variant_value() & ATOMIC_MODE) != UCP_ATOMIC_MODE_CPU) {
        UCS_TEST_SKIP_R("not cpu atomic mode");
    }

    for (ucp_md_index_t i = 0; i < context->num_mem_type_detect_mds; ++i) {
        detect_mem_types |= context->tl_mds[
                context->mem_type_detect_mds[i]].attr.detect_mem_types;
    }

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        if (UCP_MEM_IS_ACCESSIBLE_FROM_CPU(mem_type) ||
            !(detect_mem_types & UCS_BIT(mem_type))) {
            continue;
        }

        test_xfer(static_cast<send_func_t>(&test_ucp_atomic64::reject),
                  sizeof(uint64_t), 1, sizeof(uint64_t), UCS_MEMORY_TYPE_HOST,
                  mem_type, 0, true, false, &mem_type);
        tested = true;
        if (HasFailure()) {
            return;
        }
    }

    if (!tested) {
        UCS_TEST_SKIP_R("no detectable CPU-inaccessible memory is available");
    }
}


#if ENABLE_PARAMS_CHECK
UCS_TEST_P(test_ucp_atomic32, misaligned_post) {
    {
        /* Test that unaligned addresses generate error */
        scoped_log_handler slh(hide_errors_logger);
        test(static_cast<send_func_t>(&test_ucp_atomic32::misaligned_post),
             UCS_BIT(UCP_ATOMIC_OP_ADD), 1);
    }
}

UCS_TEST_P(test_ucp_atomic64, misaligned_post) {
    {
        /* Test that unaligned addresses generate error */
        scoped_log_handler slh(hide_errors_logger);
        test(static_cast<send_func_t>(&test_ucp_atomic64::misaligned_post),
             UCS_BIT(UCP_ATOMIC_OP_ADD), 1);
    }
}
#endif

UCP_INSTANTIATE_TEST_CASE_GPU_AWARE(test_ucp_atomic64)

class test_ucp_atomic64_basic : public test_ucp_atomic<uint64_t> {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        for (unsigned proto = 0; proto < 2; ++proto) {
            for (unsigned addr = 0; addr < 2; ++addr) {
                add_variant_with_value(
                        variants, UCP_FEATURE_AMO64_BASIC,
                        UCP_ATOMIC_MODE_GUESS | (proto << 3) | (addr << 4),
                        "proto_" + ucs::to_string(proto + 1) + "/addr_" +
                        ucs::to_string(addr + 1));
            }
        }
    }

    void basic(size_t size, void *expected_data, ucp_mem_h memh,
               void *target_ptr, ucp_rkey_h rkey, void *arg)
    {
        const auto mem_type = *static_cast<ucs_memory_type_t*>(arg);
        uint64_t value      = 1;
        uint64_t reply      = 0;
        uint64_t prev;
        ucp_request_param_t param = {};

        ASSERT_EQ(sizeof(value), size);
        ASSERT_EQ(mem_type, rkey->mem_type);
        if (has_transport("rc_v") && !is_proto_enabled() &&
            !(get_variant_ctx_params().features & UCP_FEATURE_AMO32)) {
            ASSERT_EQ(UCP_RKEY_BASIC_PROTO, rkey->cache.amo_proto_index);
        }

        mem_buffer::copy_from(&prev, target_ptr, size, mem_type);
        ASSERT_UCS_OK(do_atomic(UCP_ATOMIC_OP_ADD, size, target_ptr,
                                rkey, &value, param));
        flush_ep(sender());

        param.op_attr_mask |= UCP_OP_ATTR_FIELD_REPLY_BUFFER;
        param.reply_buffer  = &reply;
        ASSERT_UCS_OK(do_atomic(UCP_ATOMIC_OP_ADD, size, target_ptr,
                                rkey, &value, param));
        EXPECT_EQ(prev + 1, reply);

        value = prev + 2;
        reply = prev + 3;
        ASSERT_UCS_OK(do_atomic(UCP_ATOMIC_OP_CSWAP, size, target_ptr,
                                rkey, &value, param));
        EXPECT_EQ(prev + 2, reply);
        value = prev + 2;
        reply = prev + 4;
        ASSERT_UCS_OK(do_atomic(UCP_ATOMIC_OP_CSWAP, size, target_ptr,
                                rkey, &value, param));
        EXPECT_EQ(prev + 3, reply);
        value = prev + 3;
        memcpy(expected_data, &value, size);
    }

    void test_rejected_ops()
    {
        mapped_buffer target(sizeof(uint64_t), receiver());
        auto rkey = target.rkey(sender());
        uint64_t value = 1, reply = 0, prev;
        ucp_request_param_t param = {};
        const scoped_log_handler slh(hide_errors_logger);
        memcpy(&prev, target.ptr(), sizeof(prev));
        for (bool fetch : {false, true}) {
            param.op_attr_mask = fetch ? UCP_OP_ATTR_FIELD_REPLY_BUFFER : 0;
            param.reply_buffer = &reply;
            for (auto op : {UCP_ATOMIC_OP_AND, UCP_ATOMIC_OP_OR,
                            UCP_ATOMIC_OP_XOR, UCP_ATOMIC_OP_SWAP}) {
                EXPECT_EQ(UCS_ERR_INVALID_PARAM,
                          do_atomic(op, sizeof(value), target.ptr(),
                                    rkey.get(), &value, param));
            }
        }
        EXPECT_EQ(0u, reply);
        EXPECT_EQ(0, memcmp(&prev, target.ptr(), sizeof(prev)));
    }

protected:
    void init() override
    {
        modify_config("PROTO_ENABLE", (get_variant_value() & UCS_BIT(3)) ?
                                      "y" : "n");
        modify_config("ADDRESS_VERSION", (get_variant_value() & UCS_BIT(4)) ?
                                        "v2" : "v1");
        if (has_transport("rc_v") &&
            (get_variant_ctx_params().features == UCP_FEATURE_AMO64_BASIC)) {
            modify_config("PROTOS", "^amo/*/sw");
        }
        test_ucp_atomic<uint64_t>::init();
        const auto requested = get_variant_ctx_params().features;
        const auto expected  = (requested & UCP_FEATURE_AMO64) ?
                               (requested & ~UCP_FEATURE_AMO64_BASIC) :
                               requested;
        for (auto e : {&sender(), &receiver()}) {
            ASSERT_EQ(expected, e->ucph()->config.features);
        }
        flush_ep(sender());
    }

    void check_hardware_amo()
    {
        for (auto e : {&sender(), &receiver()}) {
            bool supported = false;
            for (unsigned i = 0; i < e->worker()->num_ifaces; ++i) {
                const auto &attr = e->worker()->ifaces[i]->attr;
                supported |= ucs_test_all_flags(attr.cap.atomic64.op_flags,
                                                UCP_ATOMIC64_BASIC_OP_MASK) &&
                             ucs_test_all_flags(attr.cap.atomic64.fop_flags,
                                                UCP_ATOMIC64_BASIC_FOP_MASK);
            }
            if (!supported) {
                UCS_TEST_SKIP_R("rc_verbs lacks basic 64-bit atomics");
            }
        }

        const auto key  = &ucp_ep_config(sender().ep())->key;
        const auto lane = key->amo_lanes[0];
        if (lane == UCP_NULL_LANE) {
            UCS_TEST_ABORT("no hardware atomic lane selected");
        }
        EXPECT_STREQ("rc_verbs",
                     ucp_ep_get_tl_rsc(sender().ep(), lane)->tl_name);
    }

    void test_basic(ucs_memory_type_t mem_type)
    {
        test_xfer(static_cast<send_func_t>(&test_ucp_atomic64_basic::basic),
                  sizeof(uint64_t), 2, sizeof(uint64_t), UCS_MEMORY_TYPE_HOST,
                  mem_type, 0, true, false, &mem_type);
    }
};

UCS_TEST_P(test_ucp_atomic64_basic, required_flags)
{
    ucp_context_t context = {};
    ucp_tl_iface_atomic_flags_t atomic;
    for (unsigned i = 0; i < 8; ++i) {
        context.config.features = ((i & 1) ? UCP_FEATURE_AMO32 : 0) |
                                  ((i & 2) ? UCP_FEATURE_AMO64 : 0) |
                                  ((i & 4) ? UCP_FEATURE_AMO64_BASIC : 0);
        ucp_context_uct_atomic_iface_flags(&context, &atomic);
        EXPECT_EQ((i & 1) ? UCP_ATOMIC_OP_MASK : 0, atomic.atomic32.op_flags);
        EXPECT_EQ((i & 1) ? UCP_ATOMIC_FOP_MASK : 0, atomic.atomic32.fop_flags);
        EXPECT_EQ((i & 2) ? UCP_ATOMIC_OP_MASK :
                  ((i & 4) ? UCP_ATOMIC64_BASIC_OP_MASK : 0),
                  atomic.atomic64.op_flags);
        EXPECT_EQ((i & 2) ? UCP_ATOMIC_FOP_MASK :
                  ((i & 4) ? UCP_ATOMIC64_BASIC_FOP_MASK : 0),
                  atomic.atomic64.fop_flags);
    }
}

UCS_TEST_P(test_ucp_atomic64_basic, host)
{
    if (has_transport("rc_v")) {
        check_hardware_amo();
        if (HasFailure()) {
            return;
        }
    }
    test_basic(UCS_MEMORY_TYPE_HOST);
}

UCS_TEST_SKIP_COND_P(test_ucp_atomic64_basic, cuda,
                     !mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA))
{
    if (!has_transport("rc_v")) {
        UCS_TEST_SKIP_R("rc_verbs is required");
    }
    check_hardware_amo();
    if (HasFailure()) {
        return;
    }
    for (auto e : {&sender(), &receiver()}) {
        bool supported = false;
        for (unsigned i = 0; i < e->worker()->num_ifaces; ++i) {
            const auto rsc = e->worker()->ifaces[i]->rsc_index;
            const auto md  = e->ucph()->tl_rscs[rsc].md_index;
            supported |= UCS_STATIC_BITMAP_GET(e->worker()->atomic_tls, rsc) &&
                    (e->ucph()->reg_md_map[UCS_MEMORY_TYPE_CUDA] & UCS_BIT(md));
        }
        if (!supported) {
            UCS_TEST_SKIP_R("CUDA registration on atomic MD is not supported");
        }
    }
    test_basic(UCS_MEMORY_TYPE_CUDA);
}

UCS_TEST_SKIP_COND_P(test_ucp_atomic64_basic, unsupported_ops,
                     !ENABLE_PARAMS_CHECK)
{
    test_rejected_ops();
}

UCS_TEST_P(test_ucp_atomic64_basic, unified, "UNIFIED_MODE=y")
{
    if (has_transport("rc_v")) {
        check_hardware_amo();
        if (HasFailure()) {
            return;
        }
    }
    test_basic(UCS_MEMORY_TYPE_HOST);
}

UCS_TEST_P(test_ucp_atomic64_basic, address_capabilities, "UNIFIED_MODE=n")
{
    enum { ATOMIC64_NONE, ATOMIC64_BASIC, ATOMIC64_FULL };
    auto worker = sender().worker();
    const auto version = worker->context->config.ext.worker_addr_version;
    for (bool full32 : {false, true}) {
        for (auto mode : {ATOMIC64_NONE, ATOMIC64_BASIC, ATOMIC64_FULL}) {
            const bool full64  = mode == ATOMIC64_FULL;
            const bool basic64 = mode == ATOMIC64_BASIC;
            for (bool cm_address : {false, true}) {
                std::vector<uct_iface_attr_t> saved_attrs;
                const auto saved_atomics = worker->atomic_tls;
                for (unsigned i = 0; i < worker->num_ifaces; ++i) {
                    auto wiface = worker->ifaces[i];
                    saved_attrs.push_back(wiface->attr);
                    wiface->attr.cap.atomic32 =
                            {full32 ? UCP_ATOMIC_OP_MASK : 0,
                             full32 ? UCP_ATOMIC_FOP_MASK : 0};
                    wiface->attr.cap.atomic64 = {
                            full64 ? UCP_ATOMIC_OP_MASK :
                                    basic64 ? UCP_ATOMIC64_BASIC_OP_MASK : 0,
                            full64 ? UCP_ATOMIC_FOP_MASK :
                                    basic64 ? UCP_ATOMIC64_BASIC_FOP_MASK : 0};
                    UCS_STATIC_BITMAP_SET(&worker->atomic_tls,
                                          wiface->rsc_index);
                }

                void *buffer;
                size_t length;
                const unsigned flags = cm_address ?
                        ucp_cm_address_pack_flags(worker) :
                        ucp_worker_default_address_pack_flags(worker);
                const auto status = ucp_address_pack(
                        worker, NULL, &ucp_tl_bitmap_max, flags, version, NULL,
                        UINT_MAX, &length, &buffer);
                for (unsigned i = 0; i < worker->num_ifaces; ++i) {
                    worker->ifaces[i]->attr = saved_attrs[i];
                }
                worker->atomic_tls = saved_atomics;
                ASSERT_UCS_OK(status);
                const ucs::handle<void*> packed(buffer, ucs_free);
                ucp_unpacked_address_t unpacked;
                ucp_ep_config_key_t key;
                ASSERT_UCS_OK(ucp_address_unpack(worker, buffer, flags,
                                                 &unpacked));
                const ucs::handle<void*> entries(unpacked.address_list,
                                                 ucs_free);
                ASSERT_GT(unpacked.address_count, 0u);
                for (unsigned i = 0; i < unpacked.address_count; ++i) {
                    const auto &atomic =
                            unpacked.address_list[i].iface_attr.atomic;
                    EXPECT_EQ(full32 ? UCP_ATOMIC_OP_MASK : 0,
                              atomic.atomic32.op_flags);
                    EXPECT_EQ(full32 ? UCP_ATOMIC_FOP_MASK : 0,
                              atomic.atomic32.fop_flags);
                    EXPECT_EQ(full64 ? UCP_ATOMIC_OP_MASK :
                              (basic64 ? UCP_ATOMIC64_BASIC_OP_MASK : 0),
                              atomic.atomic64.op_flags);
                    EXPECT_EQ(full64 ? UCP_ATOMIC_FOP_MASK :
                              (basic64 ? UCP_ATOMIC64_BASIC_FOP_MASK : 0),
                              atomic.atomic64.fop_flags);
                }
                if (!full32 && basic64 && !cm_address &&
                    has_transport("rc_v")) {
                    for (bool supported : {true, false}) {
                        for (unsigned i = 0; i < worker->num_ifaces; ++i) {
                            auto wiface = worker->ifaces[i];
                            wiface->attr.cap.atomic64 = {
                                    UCP_ATOMIC64_BASIC_OP_MASK,
                                    supported ? UCP_ATOMIC64_BASIC_FOP_MASK :
                                                UCS_BIT(UCT_ATOMIC_OP_ADD)};
                            UCS_STATIC_BITMAP_SET(&worker->atomic_tls,
                                                  wiface->rsc_index);
                        }
                        select_lanes(sender(), unpacked, key);
                        for (unsigned i = 0; i < worker->num_ifaces; ++i) {
                            worker->ifaces[i]->attr = saved_attrs[i];
                        }
                        worker->atomic_tls = saved_atomics;
                        ASSERT_FALSE(HasFailure());
                        EXPECT_EQ(supported,
                                  key.amo_lanes[0] != UCP_NULL_LANE);
                    }
                }
            }
        }
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_atomic64_basic, tcp, "tcp")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_atomic64_basic, rc, "rc_v")

class test_ucp_atomic64_basic_full : public test_ucp_atomic64_basic {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants)
    {
        test_ucp_atomic64_basic::get_test_variants(variants);
        auto mixed_variants = variants;
        for (auto &variant : variants) {
            variant.ctx_params.features |= UCP_FEATURE_AMO32 |
                                           UCP_FEATURE_AMO64;
        }
        for (auto &variant : mixed_variants) {
            variant.ctx_params.features |= UCP_FEATURE_AMO32;
            variant.values[0].name += "/amo32_basic";
            variants.push_back(variant);
        }
    }
};

UCS_TEST_P(test_ucp_atomic64_basic_full, full64)
{
    if (!(get_variant_ctx_params().features & UCP_FEATURE_AMO64)) {
        test_basic(UCS_MEMORY_TYPE_HOST);
        if (ENABLE_PARAMS_CHECK && !HasFailure()) {
            test_rejected_ops();
        }
        return;
    }
    send_func_data data = {UCP_ATOMIC_OP_AND, UCS_MEMORY_TYPE_HOST,
                          UCS_MEMORY_TYPE_HOST};
    test_xfer(static_cast<send_func_t>(&test_ucp_atomic64_basic_full::fetch),
              sizeof(uint64_t), 2, sizeof(uint64_t), UCS_MEMORY_TYPE_HOST,
              UCS_MEMORY_TYPE_HOST, 0, true, false, &data);
}

UCS_TEST_P(test_ucp_atomic64_basic_full, full32)
{
    uint32_t value = 1, reply = 0, prev;
    mapped_buffer target(sizeof(value), receiver());
    auto rkey = target.rkey(sender());
    memcpy(&prev, target.ptr(), sizeof(prev));
    ucp_request_param_t param = {};
    param.op_attr_mask = UCP_OP_ATTR_FIELD_DATATYPE |
                         UCP_OP_ATTR_FIELD_REPLY_BUFFER;
    param.datatype     = ucp_dt_make_contig(sizeof(value));
    param.reply_buffer = &reply;
    ASSERT_UCS_OK(request_wait(ucp_atomic_op_nbx(
            sender().ep(), UCP_ATOMIC_OP_ADD, &value, 1,
            (uintptr_t)target.ptr(), rkey.get(), &param)));
    EXPECT_EQ(prev, reply);
    value += prev;
    EXPECT_EQ(0, memcmp(&value, target.ptr(), sizeof(value)));
}

UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_atomic64_basic_full,
                                        tcp, "tcp")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_atomic64_basic_full,
                                        rc, "rc_v")
