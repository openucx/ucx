/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include "ucp_test.h"

#include <common/test.h>
#include <common/mem_buffer.h>
#include <cstring>
#include <unordered_map>
#include <memory>

extern "C" {
#include <ucp/core/ucp_rkey.h>
#include <ucp/dt/datatype_iter.inl>
#include <ucp/proto/proto.h>
#include <ucp/proto/proto_debug.h>
#include <ucp/proto/proto_perf.h>
#include <ucp/proto/proto_init.h>
#include <ucp/rndv/proto_rndv.h>
#include <ucs/datastruct/linear_func.h>
#include <ucp/proto/proto_select.inl>
#include <ucp/core/ucp_worker.inl>
#include <ucp/core/ucp_ep.inl>
#include <uct/base/uct_iface.h>
#include <uct/base/uct_md.h>
#include <uct/api/v2/uct_v2.h>
}

class test_ucp_proto : public ucp_test {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant(variants, UCP_FEATURE_TAG | UCP_FEATURE_RMA);
    }

protected:
    void do_mem_reg(ucp_datatype_iter_t *dt_iter, ucp_md_map_t md_map);

    ucp_md_map_t get_md_map(ucs_memory_type_t mem_type);

    void test_dt_iter_mem_reg(ucs_memory_type_t mem_type, size_t size,
                              ucp_md_map_t md_map);

    virtual void init() {
        modify_config("PROTO_ENABLE", "y");
        /* Redirected peer-to-peer traffic separates the protocol estimation
         * of remote keys on same-host endpoints */
        modify_config("TOPO_PCI_P2P_PATH", "direct");
        ucp_test::init();
        sender().connect(&receiver(), get_ep_params());
    }

    ucp_context_h context() {
        return sender().ucph();
    }

    ucp_worker_h worker() {
        return sender().worker();
    }

    static ucp_rkey_config_key_t create_rkey_config_key(ucp_md_map_t md_map);

    static size_t count_rkey_configs_with_flag(ucp_worker_h worker,
                                                uint8_t flag)
    {
        ucp_rkey_config_t **rkey_config_p;
        size_t count = 0;

        ucs_array_for_each(rkey_config_p, &worker->rkey_config) {
            count += !!((*rkey_config_p)->key.flags & flag);
        }

        return count;
    }

    bool has_cuda_net_md()
    {
        ucp_context_h context = this->context();
        ucp_md_map_t cuda_md_map = context->reg_md_map[UCS_MEMORY_TYPE_CUDA] &
                                    context->cache_md_map[UCS_MEMORY_TYPE_CUDA];
        ucp_rsc_index_t rsc_index;

        for (rsc_index = 0; rsc_index < context->num_tls; ++rsc_index) {
            const ucp_tl_resource_desc_t *rsc = &context->tl_rscs[rsc_index];

            if ((cuda_md_map & UCS_BIT(rsc->md_index)) &&
                (rsc->tl_rsc.dev_type == UCT_DEVICE_TYPE_NET)) {
                return true;
            }
        }

        return false;
    }

    void require_cuda_memory()
    {
        if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA memory is not supported");
        }
    }

    void require_cuda_net_md()
    {
        require_cuda_memory();
        if (!has_cuda_net_md()) {
            UCS_TEST_SKIP_R("No network memory domain can register CUDA memory");
        }
    }

    void require_cuda_rndv_support()
    {
        require_cuda_memory();
        if (!sender().is_rndv_supported()) {
            UCS_TEST_SKIP_R("RNDV is not supported");
        }
    }

    const ucp_proto_threshold_elem_t *
    select_tag_send_protocol(ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST,
                             size_t msg_length = UCS_MBYTE)
    {
        ucp_worker_cfg_index_t ep_cfg_index = sender().ep()->cfg_index;
        ucp_proto_select_param_t select_param;
        ucp_memory_info_t mem_info = {
            .type    = static_cast<uint8_t>(mem_type),
            .sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        ucp_proto_select_elem_t *select_elem;
        ucp_proto_select_t *proto_select;

        ucp_proto_select_param_init(&select_param, UCP_OP_ID_TAG_SEND, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        proto_select = &ucs_array_elem(&worker()->ep_config,
                                       ep_cfg_index).proto_select;
        select_elem  = ucp_proto_select_lookup_slow(
                worker(), proto_select, 0, ep_cfg_index,
                UCP_WORKER_CFG_INDEX_NULL, &select_param);
        if (select_elem == nullptr) {
            ADD_FAILURE() << "tag send protocol was not selected";
            return nullptr;
        }

        return ucp_proto_thresholds_search_slow(select_elem->thresholds,
                                                msg_length);
    }

    void lookup_tag_send_protocol(
            ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST)
    {
        ASSERT_NE(nullptr, select_tag_send_protocol(mem_type));
    }

    const ucp_proto_threshold_elem_t *
    select_rndv_ppln_frag_protocol(uint8_t rndv_op_flag,
                                   ucs_memory_type_t mem_type =
                                           UCS_MEMORY_TYPE_HOST)
    {
        ucp_worker_cfg_index_t ep_cfg_index = sender().ep()->cfg_index;
        ucp_rkey_config_key_t rkey_config_key = create_rkey_config_key(0);
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_param_t select_param;
        ucs_status_t status;
        ucp_proto_select_key_t frag_key;
        ucp_proto_select_key_t legacy_frag_key;
        ucp_proto_select_key_t unrelated_frag_key;
        ucp_memory_info_t mem_info = {
            .type    = static_cast<uint8_t>(mem_type),
            .sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        khiter_t khiter;

        rkey_config_key.ep_cfg_index = ep_cfg_index;
        rkey_config_key.mem_type     = mem_type;
        status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                            &rkey_cfg_index);
        EXPECT_UCS_OK(status);
        if (status != UCS_OK) {
            return nullptr;
        }
        auto proto_select =
                &ucp_worker_rkey_config(worker(), rkey_cfg_index)->proto_select;

        ucp_proto_select_param_init(
                &select_param, UCP_OP_ID_RNDV_RECV, 0,
                rndv_op_flag | UCP_PROTO_SELECT_OP_FLAG_RESUME,
                UCP_DATATYPE_CONTIG, &mem_info, 1);
        static_cast<void>(ucp_proto_select_lookup_slow(
                worker(), proto_select, 1, ep_cfg_index, rkey_cfg_index,
                &select_param));

        frag_key.param             = select_param;
        frag_key.param.op_id_flags = UCP_OP_ID_RNDV_RECV |
                                     UCP_PROTO_SELECT_OP_FLAG_PPLN_FRAG |
                                     rndv_op_flag;
        frag_key.param.op_attr     = ucp_proto_select_op_attr_pack(
                UCP_OP_ATTR_FLAG_MULTI_SEND, UCP_PROTO_SELECT_OP_ATTR_MASK);
        legacy_frag_key            = frag_key;
        legacy_frag_key.param.op_id_flags &= ~rndv_op_flag;
        unrelated_frag_key = frag_key;
        unrelated_frag_key.param.op_id_flags |= UCP_PROTO_SELECT_OP_FLAG_RESUME;

        auto has_key = [proto_select](const ucp_proto_select_key_t &key) {
            return kh_get(ucp_proto_select_hash, proto_select->hash, key.u64) !=
                   kh_end(proto_select->hash);
        };
        if (!has_key(frag_key) && !has_key(legacy_frag_key)) {
            ADD_FAILURE() << "rndv pipeline fragment key was not created";
            return nullptr;
        }

        EXPECT_TRUE(has_key(frag_key));
        EXPECT_FALSE(has_key(unrelated_frag_key));
        if (!has_key(frag_key)) {
            return nullptr;
        }

        khiter = kh_get(ucp_proto_select_hash, proto_select->hash, frag_key.u64);
        return ucp_proto_thresholds_search_slow(
                kh_value(proto_select->hash, khiter).thresholds, UCS_MBYTE);
    }

    const ucp_proto_threshold_elem_t *
    select_rndv_send_protocol(uint8_t rndv_op_flag,
                              ucs_memory_type_t local_mem_type,
                              ucs_memory_type_t remote_mem_type)
    {
        ucp_worker_cfg_index_t ep_cfg_index = sender().ep()->cfg_index;
        ucp_rkey_config_key_t rkey_config_key = create_rkey_config_key(0);
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_param_t select_param;
        ucp_memory_info_t mem_info = {
            .type    = static_cast<uint8_t>(local_mem_type),
            .sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        const ucp_proto_select_elem_t *select_elem;
        ucp_proto_select_t *proto_select;
        ucs_status_t status;

        rkey_config_key.ep_cfg_index = ep_cfg_index;
        rkey_config_key.mem_type     = remote_mem_type;
        status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                            &rkey_cfg_index);
        EXPECT_UCS_OK(status);
        if (status != UCS_OK) {
            return nullptr;
        }

        proto_select =
                &ucp_worker_rkey_config(worker(), rkey_cfg_index)->proto_select;
        ucp_proto_select_param_init(&select_param, UCP_OP_ID_RNDV_SEND, 0,
                                    rndv_op_flag, UCP_DATATYPE_CONTIG,
                                    &mem_info, 1);
        select_elem = ucp_proto_select_lookup_slow(
                worker(), proto_select, 1, ep_cfg_index, rkey_cfg_index,
                &select_param);
        if (select_elem == nullptr) {
            ADD_FAILURE() << "rndv send protocol was not selected";
            return nullptr;
        }

        return ucp_proto_thresholds_search_slow(select_elem->thresholds,
                                                UCS_MBYTE);
    }

    void check_rndv_ppln_preserves_op_flag(
            uint8_t rndv_op_flag,
            ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST)
    {
        EXPECT_NE(nullptr, select_rndv_ppln_frag_protocol(rndv_op_flag,
                                                          mem_type));
    }

    std::string proto_config_info(const ucp_proto_config_t *proto_config,
                                  size_t msg_length = UCS_MBYTE)
    {
        ucs_string_buffer_t strb;
        std::string info;

        ucs_string_buffer_init(&strb);
        ucp_proto_config_info_str(worker(), proto_config, msg_length, &strb);
        info = ucs_string_buffer_cstr(&strb);
        ucs_string_buffer_cleanup(&strb);

        return info;
    }

    std::string threshold_protocol_info(
            const ucp_proto_threshold_elem_t *threshold,
            size_t msg_length = UCS_MBYTE)
    {
        return proto_config_info(&threshold->proto_config, msg_length);
    }

    std::string tag_send_protocol_info(
            ucs_memory_type_t mem_type = UCS_MEMORY_TYPE_HOST,
            size_t msg_length = UCS_MBYTE)
    {
        const ucp_proto_threshold_elem_t *threshold =
                select_tag_send_protocol(mem_type, msg_length);

        if (threshold == nullptr) {
            return std::string();
        }

        return threshold_protocol_info(threshold, msg_length);
    }

    ucp_md_map_t init_dummy_host_memh_iter(ucp_mem_dummy_handle_t *handle,
                                           ucp_datatype_iter_t *dt_iter,
                                           ucp_proto_select_key_t *base,
                                           uint32_t op_flags = 0)
    {
        const ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_HOST,
                                            UCS_SYS_DEVICE_ID_UNKNOWN,
                                            UCS_MEM_FLAG_REGISTRABLE};
        ucp_md_map_t full_md_map;

        *handle                = {};
        *dt_iter               = {};
        *base                  = {};
        handle->memh.context   = context();
        handle->memh.mem_type  = UCS_MEMORY_TYPE_HOST;
        handle->memh.mem_flags = mem_info.flags;
        full_md_map            = ucp_memh_missing_md_map(
                context(), &handle->memh,
                context()->reg_md_map[UCS_MEMORY_TYPE_HOST]);
        if (full_md_map == 0) {
            return 0;
        }

        ucp_proto_select_param_init(&base->param, UCP_OP_ID_RNDV_RECV, op_flags,
                                    0, UCP_DATATYPE_CONTIG, &mem_info, 1);
        dt_iter->dt_class         = UCP_DATATYPE_CONTIG;
        dt_iter->mem_info         = mem_info;
        dt_iter->type.contig.memh = &handle->memh;
        ucp_memh_set_md_map(context(), &handle->memh, full_md_map);
        return full_md_map;
    }
};

class test_ucp_proto_rndv_force_cuda : public test_ucp_proto {
};

class test_ucp_proto_rma_rndv : public test_ucp_proto {
protected:
    void init() override
    {
        modify_config("PROTOS", "put/rndv,get/rndv,rndv/*");
        test_ucp_proto::init();
    }

    const ucp_proto_config_t *select_rma_rndv_remote_proto_config(
            ucp_operation_id_t op_id, bool registered = false)
    {
        ucp_worker_cfg_index_t ep_cfg_index = sender().ep()->cfg_index;
        ucp_rkey_config_key_t rkey_config_key = create_rkey_config_key(0);
        ucp_worker_cfg_index_t rkey_cfg_index;
        ucp_proto_select_param_t select_param;
        ucp_memory_info_t mem_info = {
            .type    = UCS_MEMORY_TYPE_CUDA,
            .sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        const ucp_proto_select_elem_t *select_elem;
        const ucp_proto_threshold_elem_t *thresh;
        const ucp_proto_rndv_ctrl_priv_t *rpriv;
        ucp_proto_select_t *proto_select;
        ucs_status_t status;

        rkey_config_key.ep_cfg_index = ep_cfg_index;
        rkey_config_key.mem_type     = UCS_MEMORY_TYPE_CUDA;
        status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                            &rkey_cfg_index);
        EXPECT_EQ(UCS_OK, status);
        if (status != UCS_OK) {
            return nullptr;
        }
        proto_select =
                &ucp_worker_rkey_config(worker(), rkey_cfg_index)->proto_select;
        ucp_proto_select_param_init(&select_param, op_id, 0, 0,
                                    UCP_DATATYPE_CONTIG, &mem_info, 1);
        if (registered) {
            select_param.op_attr |= UCP_PROTO_SELECT_OP_ATTR_REGISTERED;
        }
        select_elem = ucp_proto_select_lookup_slow(
                worker(), proto_select, 0, ep_cfg_index, rkey_cfg_index,
                &select_param);
        if (select_elem == nullptr) {
            UCS_TEST_SKIP_R("RMA/RNDV protocol is not supported");
        }

        thresh = ucp_proto_thresholds_search_slow(select_elem->thresholds,
                                                  UCS_MBYTE);
        EXPECT_STREQ((op_id == UCP_OP_ID_PUT) ? "put/rndv" : "get/rndv",
                     thresh->proto_config.proto->name);
        if (std::strcmp(thresh->proto_config.proto->name,
                        (op_id == UCP_OP_ID_PUT) ? "put/rndv" :
                                                   "get/rndv") != 0) {
            return nullptr;
        }
        rpriv = static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
                thresh->proto_config.priv);
        return &rpriv->remote_proto_config;
    }

    void check_rma_rndv_remote_proto_config(ucp_operation_id_t op_id,
                                             uint8_t expected_flags)
    {
        const ucp_proto_config_t *remote_proto_config =
                select_rma_rndv_remote_proto_config(op_id);
        ucp_proto_select_key_t key = {};
        ucp_proto_select_t *proto_select;

        ASSERT_NE(nullptr, remote_proto_config);
        EXPECT_EQ(UCP_OP_ID_RNDV_RECV | expected_flags,
                  remote_proto_config->select_param.op_id_flags);
        EXPECT_FALSE(ucp_proto_select_param_is_registered(
                             &remote_proto_config->select_param));

        EXPECT_EQ(0, count_rkey_configs_with_flag(
                             worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION));
        if (op_id == UCP_OP_ID_PUT) {
            return;
        }

        key.param    = remote_proto_config->select_param;
        proto_select = &ucp_worker_rkey_config(
                                worker(), remote_proto_config->rkey_cfg_index)
                                ->proto_select;
        EXPECT_NE(kh_end(proto_select->hash),
                  kh_get(ucp_proto_select_hash, proto_select->hash, key.u64));
    }
};

class test_ucp_proto_am_rndv : public test_ucp_proto {
public:
    static void get_test_variants(std::vector<ucp_test_variant>& variants) {
        add_variant(variants, UCP_FEATURE_AM);
    }

protected:
    const ucp_proto_config_t *select_am_rndv_remote_proto_config(
            uint8_t op_flags)
    {
        ucp_worker_cfg_index_t ep_cfg_index = sender().ep()->cfg_index;
        ucp_proto_select_param_t select_param;
        ucp_memory_info_t mem_info = {
            .type    = UCS_MEMORY_TYPE_CUDA,
            .sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN,
            .flags   = UCS_MEM_FLAG_REGISTRABLE
        };
        const ucp_proto_select_elem_t *select_elem;
        const ucp_proto_threshold_elem_t *thresh;
        const ucp_proto_rndv_ctrl_priv_t *rpriv;
        ucp_proto_select_t *proto_select;

        proto_select = &ucs_array_elem(&worker()->ep_config,
                                       ep_cfg_index).proto_select;
        ucp_proto_select_param_init(&select_param, UCP_OP_ID_AM_SEND, 0,
                                    op_flags, UCP_DATATYPE_CONTIG, &mem_info,
                                    1);
        select_elem = ucp_proto_select_lookup_slow(
                worker(), proto_select, 0, ep_cfg_index,
                UCP_WORKER_CFG_INDEX_NULL, &select_param);
        EXPECT_NE(nullptr, select_elem);
        if (select_elem == nullptr) {
            return nullptr;
        }

        thresh = ucp_proto_thresholds_search_slow(select_elem->thresholds,
                                                  UCS_MBYTE);
        EXPECT_NE(nullptr, thresh);
        if (thresh == nullptr) {
            return nullptr;
        }

        EXPECT_STREQ("am/rndv", thresh->proto_config.proto->name);
        if (std::strcmp(thresh->proto_config.proto->name, "am/rndv") != 0) {
            return nullptr;
        }

        rpriv = static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
                thresh->proto_config.priv);
        return &rpriv->remote_proto_config;
    }

    void check_am_rndv_remote_proto_config(uint8_t op_flags,
                                           uint8_t expected_flags)
    {
        const ucp_proto_config_t *remote_proto_config =
                select_am_rndv_remote_proto_config(op_flags);

        ASSERT_NE(nullptr, remote_proto_config);
        EXPECT_EQ(UCP_OP_ID_RNDV_RECV | expected_flags,
                  remote_proto_config->select_param.op_id_flags);
        EXPECT_EQ(0, count_rkey_configs_with_flag(
                             worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION));
    }
};

ucp_md_map_t test_ucp_proto::get_md_map(ucs_memory_type_t mem_type)
{
    return context()->reg_md_map[mem_type] &
    /* ucp_datatype_iter_mem_reg() always goes directly to registration cache */
           context()->cache_md_map[mem_type];
}

void test_ucp_proto::do_mem_reg(ucp_datatype_iter_t *dt_iter,
                                ucp_md_map_t md_map)
{
    ucp_datatype_iter_mem_reg(context(), dt_iter, md_map, UCT_MD_MEM_ACCESS_ALL,
                              UCP_DT_MASK_ALL);
    ucp_datatype_iter_mem_dereg(dt_iter, UCP_DT_MASK_ALL);
}

void test_ucp_proto::test_dt_iter_mem_reg(ucs_memory_type_t mem_type,
                                          size_t size, ucp_md_map_t md_map)
{
    const double test_time_sec = 1.0;
    mem_buffer buffer(size, mem_type);

    ucp_datatype_iter_t dt_iter;
    uint8_t sg_count;
    /* Pass empty param argument to disable memh initialization */
    ucp_request_param_t param = {};

    ucp_datatype_iter_init(context(), buffer.ptr(), size, UCP_DATATYPE_CONTIG,
                           size, 1, &dt_iter, &sg_count, &param);

    ucs_time_t start_time = ucs_get_time();
    ucs_time_t deadline   = start_time + ucs_time_from_sec(test_time_sec);
    ucs_time_t end_time   = start_time;
    unsigned count        = 0;
    do {
        do_mem_reg(&dt_iter, md_map);
        ++count;
        if ((count % 8) == 0) {
            end_time = ucs_get_time();
        }
    } while (end_time < deadline);

    char memunits_str[32];
    UCS_TEST_MESSAGE << ucs_memory_type_names[mem_type] << " "
                     << ucs_memunits_to_str(size, memunits_str,
                                            sizeof(memunits_str))
                     << " md_map 0x" << std::hex << md_map << std::dec
                     << " registration time: "
                     << (ucs_time_to_nsec(end_time - start_time) / count)
                     << " nsec";
}

ucp_rkey_config_key_t
test_ucp_proto::create_rkey_config_key(ucp_md_map_t md_map)
{
    ucp_rkey_config_key_t rkey_config_key;

    rkey_config_key.ep_cfg_index       = 0;
    rkey_config_key.md_map             = md_map;
    rkey_config_key.mem_type           = UCS_MEMORY_TYPE_HOST;
    rkey_config_key.sys_dev            = UCS_SYS_DEVICE_ID_UNKNOWN;
    rkey_config_key.unreachable_md_map = 0;
    rkey_config_key.flags              = 0;

    return rkey_config_key;
}

UCS_TEST_P(test_ucp_proto, rkey_config_stable_after_growth)
{
    ucp_rkey_config_key_t key = create_rkey_config_key(0);
    ucp_worker_cfg_index_t first_index, cfg_index;
    ucp_rkey_config_t **old_buffer;
    ucp_rkey_config_t *first_config;

    key.ep_cfg_index = sender().ep()->cfg_index;
    ASSERT_UCS_OK(
            ucp_worker_rkey_config_get(worker(), &key, NULL, &first_index));
    first_config = ucp_worker_rkey_config(worker(), first_index);
    old_buffer   = ucs_array_begin(&worker()->rkey_config);

    /* Grow past the initial reserve using the production path only */
    for (key.md_map = 1; key.md_map <= 64; ++key.md_map) {
        ASSERT_UCS_OK(
                ucp_worker_rkey_config_get(worker(), &key, NULL, &cfg_index));
    }

    ASSERT_NE(old_buffer, ucs_array_begin(&worker()->rkey_config));
    EXPECT_EQ(first_config, ucp_worker_rkey_config(worker(), first_index));
}

UCS_TEST_P(test_ucp_proto, registration_select_key, "RCACHE_ENABLE=n")
{
    const uint32_t op_flags = UCP_OP_ATTR_FLAG_FAST_CMPL |
                              UCP_OP_ATTR_FLAG_MULTI_SEND;
    ucp_proto_select_key_t base, registered, partial;
    ucp_mem_dummy_handle_t handle;
    ucp_datatype_iter_t dt_iter;
    ucp_md_map_t full_md_map;

    ASSERT_EQ(nullptr, context()->rcache);

    full_md_map = init_dummy_host_memh_iter(&handle, &dt_iter, &base, op_flags);
    if (full_md_map == 0) {
        UCS_TEST_SKIP_R("No registrable host memory domain");
    }

    registered = base;
    partial    = base;
    ucp_proto_select_param_set_registered(&registered.param, context(),
                                          &dt_iter);

    ucp_memh_set_md_map(context(), &handle.memh,
                        full_md_map & ~UCS_BIT(ucs_ffs64(full_md_map)));
    ucp_proto_select_param_set_registered(&partial.param, context(), &dt_iter);

    EXPECT_NE(base.u64, registered.u64);
    EXPECT_EQ(base.u64, partial.u64);
    EXPECT_FALSE(ucp_proto_select_param_is_registered(&base.param));
    EXPECT_TRUE(ucp_proto_select_param_is_registered(&registered.param));
    EXPECT_FALSE(ucp_proto_select_param_is_registered(&partial.param));
    EXPECT_EQ(op_flags, ucp_proto_select_op_attr_unpack(base.param.op_attr));
    EXPECT_EQ(op_flags,
              ucp_proto_select_op_attr_unpack(registered.param.op_attr));
}

UCS_TEST_P(test_ucp_proto, registration_select_key_with_rcache,
           "RCACHE_ENABLE=y")
{
    ucp_proto_select_key_t base, with_memh;
    ucp_mem_dummy_handle_t handle;
    ucp_datatype_iter_t dt_iter;

    if (context()->rcache == nullptr) {
        UCS_TEST_SKIP_R("Registration cache is unavailable");
    }

    if (init_dummy_host_memh_iter(&handle, &dt_iter, &base) == 0) {
        UCS_TEST_SKIP_R("No registrable host memory domain");
    }

    with_memh = base;
    ucp_proto_select_param_set_registered(&with_memh.param, context(),
                                          &dt_iter);

    EXPECT_EQ(base.u64, with_memh.u64);
    EXPECT_FALSE(ucp_proto_select_param_is_registered(&with_memh.param));
}

UCS_TEST_P(test_ucp_proto, zero_length_memh_select_key, "RCACHE_ENABLE=n")
{
    const ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_HOST,
                                        UCS_SYS_DEVICE_ID_UNKNOWN,
                                        UCS_MEM_FLAG_REGISTRABLE};
    ucp_proto_select_key_t key       = {};
    ucp_datatype_iter_t dt_iter      = {};
    ucp_mem_h memh                   = sender().mem_map(nullptr, 0);

    ASSERT_EQ(nullptr, context()->rcache);
    ASSERT_TRUE(ucp_memh_is_zero_length(memh));
    EXPECT_EQ(nullptr, memh->context);

    ucp_proto_select_param_init(&key.param, UCP_OP_ID_RNDV_RECV, 0, 0,
                                UCP_DATATYPE_CONTIG, &mem_info, 1);
    dt_iter.dt_class         = UCP_DATATYPE_CONTIG;
    dt_iter.type.contig.memh = memh;
    ucp_proto_select_param_set_registered(&key.param, context(), &dt_iter);
    EXPECT_FALSE(ucp_proto_select_param_is_registered(&key.param));

    sender().mem_unmap(memh);
}

UCS_TEST_P(test_ucp_proto, registered_memory_model_cost, "RCACHE_ENABLE=n")
{
    ucp_proto_common_init_params_t params = {};
    ucp_proto_select_param_t select_param;
    const ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_HOST,
                                        UCS_SYS_DEVICE_ID_UNKNOWN,
                                        UCS_MEM_FLAG_REGISTRABLE};
    ucp_md_index_t md_index;

    ASSERT_EQ(nullptr, context()->rcache);
    for (md_index = 0; md_index < context()->num_mds; ++md_index) {
        if (!ucs_linear_func_is_zero(context()->tl_mds[md_index].attr.reg_cost,
                                     UCP_PROTO_PERF_EPSILON)) {
            break;
        }
    }
    if (md_index == context()->num_mds) {
        UCS_TEST_SKIP_R("No memory domain has registration cost");
    }

    ucp_proto_select_param_init(&select_param, UCP_OP_ID_RNDV_RECV, 0, 0,
                                UCP_DATATYPE_CONTIG, &mem_info, 1);
    params.super.worker       = worker();
    params.super.select_param = &select_param;

    auto check_cost = [&](uint8_t attr, uint64_t init_flags,
                          ucp_proto_perf_factor_id_t factor, bool expect_cost) {
        ucp_proto_perf_t *raw_perf;

        select_param.op_attr = attr;
        params.flags         = init_flags;
        ASSERT_UCS_OK(ucp_proto_perf_create("memreg test", &raw_perf));
        std::unique_ptr<ucp_proto_perf_t, decltype(&ucp_proto_perf_destroy)>
                perf(raw_perf, &ucp_proto_perf_destroy);
        ASSERT_UCS_OK(ucp_proto_init_add_memreg_time(
                &params, UCS_BIT(md_index), factor, "memory registration",
                1, UCS_KBYTE, perf.get()));
        if (!expect_cost) {
            EXPECT_TRUE(ucp_proto_perf_is_empty(perf.get()));
            return;
        }

        const auto *segment = ucp_proto_perf_find_segment_lb(perf.get(), 1);
        ASSERT_NE(nullptr, segment);
        EXPECT_FALSE(ucs_linear_func_is_zero(
                ucp_proto_perf_segment_func(segment, factor),
                UCP_PROTO_PERF_EPSILON));
    };

    check_cost(0, 0, UCP_PROTO_PERF_FACTOR_LOCAL_CPU, true);
    check_cost(UCP_PROTO_SELECT_OP_ATTR_REGISTERED, 0,
               UCP_PROTO_PERF_FACTOR_LOCAL_CPU, false);
    check_cost(0, UCP_PROTO_COMMON_INIT_FLAG_REGISTERED_BUFFER,
               UCP_PROTO_PERF_FACTOR_LOCAL_CPU, false);
    check_cost(0, 0, UCP_PROTO_PERF_FACTOR_REMOTE_CPU, true);
    check_cost(UCP_PROTO_SELECT_OP_ATTR_REGISTERED, 0,
               UCP_PROTO_PERF_FACTOR_REMOTE_CPU, true);
    check_cost(0, UCP_PROTO_COMMON_INIT_FLAG_REGISTERED_BUFFER,
               UCP_PROTO_PERF_FACTOR_REMOTE_CPU, true);
}

UCS_TEST_P(test_ucp_proto, dump_protocols) {
    ucp_proto_select_param_t select_param;
    ucs_string_buffer_t strb;

    select_param.op_id_flags   = UCP_OP_ID_TAG_SEND;
    select_param.op_attr       = 0;
    select_param.dt_class      = UCP_DATATYPE_CONTIG;
    select_param.mem_type      = UCS_MEMORY_TYPE_HOST;
    select_param.sys_dev       = UCS_SYS_DEVICE_ID_UNKNOWN;
    select_param.sg_count      = 1;
    select_param.op.mem_flags  = UCS_MEM_FLAG_REGISTRABLE;
    select_param.op.padding[1] = 0;

    ucs_string_buffer_init(&strb);
    ucp_proto_select_param_str(&select_param, ucp_operation_names, &strb);
    UCS_TEST_MESSAGE << ucs_string_buffer_cstr(&strb);
    ucs_string_buffer_cleanup(&strb);

    ucp_worker_h worker                   = sender().worker();
    ucp_worker_cfg_index_t ep_cfg_index   = sender().ep()->cfg_index;
    ucp_worker_cfg_index_t rkey_cfg_index = UCP_WORKER_CFG_INDEX_NULL;

    auto proto_select = &ucs_array_elem(&worker->ep_config,
                                        ep_cfg_index).proto_select;
    auto select_elem  = ucp_proto_select_lookup(worker, proto_select,
                                                ep_cfg_index, rkey_cfg_index,
                                                &select_param, 0);
    EXPECT_NE(nullptr, select_elem);

    ucp_ep_print_info(sender().ep(), stdout);
}

UCS_TEST_P(test_ucp_proto, ep_config_proto_init_on_send)
{
    static constexpr ucp_tag_t tag = 0xdeadbeef;
    ucp_request_param_t param      = {};
    uint64_t send_data             = 0x0123456789abcdef;
    uint64_t recv_data             = 0;
    ucp_ep_config_t *ep_config;
    void *send_req, *recv_req;

    recv_req = ucp_tag_recv_nbx(receiver().worker(), &recv_data,
                                sizeof(recv_data), tag, UINT64_MAX, &param);

    ep_config = &ucs_array_elem(&worker()->ep_config, sender().ep()->cfg_index);
    EXPECT_FALSE(ep_config->proto_init_flags &
                 UCP_EP_PROTO_SHORT_INITIALIZED);

    /* No protocol can be cached while the initialization flag is clear */
    send_req = ucp_tag_send_nbx(sender().ep(), &send_data, sizeof(send_data),
                                tag, &param);

    /* Expect short-circuit path initialization to be done after first send */
    EXPECT_TRUE(ep_config->proto_init_flags & UCP_EP_PROTO_SHORT_INITIALIZED);

    ASSERT_UCS_OK(requests_wait({send_req, recv_req}));
    EXPECT_EQ(send_data, recv_data);
}

UCS_TEST_P(test_ucp_proto, rkey_config) {
    ucp_rkey_config_key_t rkey_config_key = create_rkey_config_key(0);
    ucs_status_t status;

    /* similar configurations should return same index */
    ucp_worker_cfg_index_t cfg_index1;
    status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                        &cfg_index1);
    ASSERT_UCS_OK(status);

    ucp_worker_cfg_index_t cfg_index2;
    status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                        &cfg_index2);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(static_cast<int>(cfg_index1), static_cast<int>(cfg_index2));

    rkey_config_key = create_rkey_config_key(1);

    /* different configuration should return different index */
    ucp_worker_cfg_index_t cfg_index3;
    status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                        &cfg_index3);
    ASSERT_UCS_OK(status);

    EXPECT_NE(static_cast<int>(cfg_index1), static_cast<int>(cfg_index3));

    rkey_config_key = create_rkey_config_key(0);
    rkey_config_key.flags = UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION;

    ucp_worker_cfg_index_t cfg_index4;
    status = ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                        &cfg_index4);
    ASSERT_UCS_OK(status);
    EXPECT_NE(static_cast<int>(cfg_index1), static_cast<int>(cfg_index4));
}

UCS_TEST_P(test_ucp_proto_rndv_force_cuda,
           rndv_force_cuda_pipeline_selects_attached_path,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y")
{
    const ucp_proto_threshold_elem_t *threshold;
    std::string info;

    require_cuda_net_md();

    threshold = select_tag_send_protocol(UCS_MEMORY_TYPE_CUDA, UCS_MBYTE);
    ASSERT_NE(nullptr, threshold);
    ASSERT_STREQ("tag/rndv", threshold->proto_config.proto->name);
    EXPECT_EQ(UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV,
              static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
                      threshold->proto_config.priv)->remote_op_flags);
    EXPECT_GT(count_rkey_configs_with_flag(
                      worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION),
              0);

    info = tag_send_protocol_info(UCS_MEMORY_TYPE_CUDA, UCS_MBYTE);
    EXPECT_NE(std::string::npos, info.find("rendezvous pipeline")) << info;
    EXPECT_NE(std::string::npos, info.find("cuda_copy")) << info;
    EXPECT_NE(std::string::npos, info.find("copy to attached")) << info;
    EXPECT_NE(std::string::npos, info.find("frag host")) << info;
}

UCS_TEST_P(test_ucp_proto_rndv_force_cuda,
           rndv_default_cuda_preserves_rkey_identity)
{
    const ucp_proto_threshold_elem_t *threshold;

    require_cuda_rndv_support();

    EXPECT_EQ(0, count_rkey_configs_with_flag(
                         worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION));

    threshold = select_tag_send_protocol(UCS_MEMORY_TYPE_CUDA, UCS_MBYTE);
    ASSERT_NE(nullptr, threshold);
    ASSERT_STREQ("tag/rndv", threshold->proto_config.proto->name);
    EXPECT_EQ(0, static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
                         threshold->proto_config.priv)->remote_op_flags);

    EXPECT_EQ(0, count_rkey_configs_with_flag(
                         worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION));
}

UCS_TEST_P(test_ucp_proto_rndv_force_cuda,
           rndv_force_cuda_skips_untagged_fragment,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y")
{
    const ucp_proto_threshold_elem_t *threshold;
    std::string info;

    require_cuda_rndv_support();

    threshold = select_rndv_ppln_frag_protocol(0, UCS_MEMORY_TYPE_CUDA);
    ASSERT_NE(nullptr, threshold);
    info = threshold_protocol_info(threshold, UCS_MBYTE);
    EXPECT_EQ(std::string::npos, info.find("copy to attached")) << info;
}

UCS_TEST_P(test_ucp_proto_rndv_force_cuda,
           rndv_force_cuda_send_child_uses_tag_provenance,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y")
{
    const ucp_proto_threshold_elem_t *threshold;
    std::string info;

    require_cuda_net_md();

    threshold = select_rndv_send_protocol(UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV,
                                          UCS_MEMORY_TYPE_CUDA,
                                          UCS_MEMORY_TYPE_HOST);
    ASSERT_NE(nullptr, threshold);
    info = threshold_protocol_info(threshold, UCS_MBYTE);
    if (info.find("stub protocol") != std::string::npos) {
        UCS_TEST_SKIP_R("CUDA staging RNDV send protocol is not supported");
    }

    EXPECT_NE(std::string::npos, info.find("rndv_send(tag-rndv)")) << info;
    EXPECT_NE(std::string::npos, info.find("pipeline cuda_copy")) << info;
    EXPECT_NE(std::string::npos, info.find("frag host")) << info;

    threshold = select_rndv_send_protocol(0, UCS_MEMORY_TYPE_CUDA,
                                          UCS_MEMORY_TYPE_HOST);
    ASSERT_NE(nullptr, threshold);
    info = threshold_protocol_info(threshold, UCS_MBYTE);
    EXPECT_EQ(std::string::npos, info.find("rndv_send(tag-rndv)")) << info;
}

UCS_TEST_P(test_ucp_proto, rndv_ppln_preserves_tag_rndv_op_flag)
{
    check_rndv_ppln_preserves_op_flag(UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV);
}

UCS_TEST_P(test_ucp_proto, rndv_rts_opcode_maps_to_tag_rndv_op_flags)
{
    EXPECT_EQ(UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV,
              ucp_proto_rndv_rts_tag_op_flags(UCP_RNDV_RTS_TAG_OK));
    EXPECT_EQ(0, ucp_proto_rndv_rts_tag_op_flags(UCP_RNDV_RTS_AM));
    EXPECT_EQ(0, ucp_proto_rndv_rts_tag_op_flags(UCP_RNDV_RTS_RMA));
}

UCS_TEST_P(test_ucp_proto, worker_print_info_rkey)
{
    ucp_rkey_config_key_t rkey_config_key = create_rkey_config_key(0);

    ucp_worker_cfg_index_t cfg_index;
    ucs_status_t status = ucp_worker_rkey_config_get(worker(), &rkey_config_key,
                                                     NULL, &cfg_index);
    ASSERT_UCS_OK(status);

    ucp_worker_print_info(worker(), stdout);
}

UCS_TEST_P(test_ucp_proto_rndv_force_cuda,
           rndv_force_explicit_scheme_disables_forced_path,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y",
           "RNDV_SCHEME=get_zcopy")
{
    std::string info;

    require_cuda_rndv_support();

    EXPECT_EQ(0, count_rkey_configs_with_flag(
                         worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION));
    info = tag_send_protocol_info(UCS_MEMORY_TYPE_CUDA, UCS_MBYTE);
    EXPECT_EQ(std::string::npos, info.find("rendezvous pipeline")) << info;
    EXPECT_EQ(std::string::npos, info.find("copy to attached")) << info;
    EXPECT_EQ(0, count_rkey_configs_with_flag(
                         worker(), UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION));
}

UCS_TEST_P(test_ucp_proto_rma_rndv,
           rma_default_remote_model_preserves_legacy_key)
{
    require_cuda_rndv_support();

    check_rma_rndv_remote_proto_config(UCP_OP_ID_PUT, 0);
    check_rma_rndv_remote_proto_config(UCP_OP_ID_GET, 0);
}

UCS_TEST_P(test_ucp_proto_rma_rndv, rma_get_registered_remote_model)
{
    require_cuda_rndv_support();

    const ucp_proto_config_t *remote_proto_config =
            select_rma_rndv_remote_proto_config(UCP_OP_ID_GET, true);
    ASSERT_NE(nullptr, remote_proto_config);
    EXPECT_TRUE(ucp_proto_select_param_is_registered(
                        &remote_proto_config->select_param));
}

UCS_TEST_P(test_ucp_proto_rma_rndv,
           rma_force_remote_model_remains_untagged,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y")
{
    require_cuda_rndv_support();

    check_rma_rndv_remote_proto_config(UCP_OP_ID_PUT, 0);
    check_rma_rndv_remote_proto_config(UCP_OP_ID_GET, 0);
}

UCS_TEST_P(test_ucp_proto_rma_rndv,
           rma_explicit_scheme_disables_force_provenance,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y",
           "RNDV_SCHEME=get_zcopy")
{
    require_cuda_rndv_support();

    check_rma_rndv_remote_proto_config(UCP_OP_ID_PUT, 0);
    check_rma_rndv_remote_proto_config(UCP_OP_ID_GET, 0);
}

UCS_TEST_P(test_ucp_proto_am_rndv,
           am_default_remote_model_preserves_legacy_key)
{
    require_cuda_rndv_support();

    check_am_rndv_remote_proto_config(0, 0);
}

UCS_TEST_P(test_ucp_proto_am_rndv,
           am_force_remote_model_remains_untagged,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y")
{
    require_cuda_rndv_support();

    check_am_rndv_remote_proto_config(0, 0);
}

UCS_TEST_P(test_ucp_proto_am_rndv,
           am_explicit_scheme_disables_force_provenance,
           "RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE=y",
           "RNDV_SCHEME=get_zcopy",
           /* Keep the zero-copy lanes when the NIC is far from the GPU */
           "MULTI_LANE_MAX_RATIO=inf")
{
    require_cuda_rndv_support();

    check_am_rndv_remote_proto_config(0, 0);
}

UCS_TEST_P(test_ucp_proto, dt_iter_mem_reg)
{
    static const size_t buffer_size = 8192;

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        ucp_md_map_t md_map = get_md_map(mem_type);
        if (md_map == 0) {
            UCS_TEST_MESSAGE << "No memory domains can register "
                             << ucs_memory_type_names[mem_type] << " memory";
            continue;
        }

        test_dt_iter_mem_reg(mem_type, buffer_size, md_map);
    }
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_proto)
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto, shm_ipc,
                                        "shm,cuda_ipc,rocm_ipc")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto_rndv_force_cuda, shm_ib,
                                        "shm,ib")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto_rma_rndv, ib, "ib")
UCP_INSTANTIATE_TEST_CASE_TLS_GPU_AWARE(test_ucp_proto_am_rndv, shm_ib, "shm,ib")


class test_ucp_proto_cuda_async_short : public test_ucp_proto {
protected:
    class scoped_md_copy_attrs {
    public:
        scoped_md_copy_attrs(uct_md_attr_v2_t *md_attr, uint64_t mem_types) :
            m_md_attr(md_attr),
            m_orig_mem_types(md_attr->stream_ordered_mem_types),
            m_orig_required_flags(md_attr->required_mem_flags)
        {
            m_md_attr->stream_ordered_mem_types = mem_types;
        }

        ~scoped_md_copy_attrs()
        {
            m_md_attr->stream_ordered_mem_types = m_orig_mem_types;
            m_md_attr->required_mem_flags       = m_orig_required_flags;
        }

        void set_required_flags(uint8_t flags)
        {
            m_md_attr->required_mem_flags = flags;
        }

    private:
        uct_md_attr_v2_t *m_md_attr;
        uint64_t m_orig_mem_types;
        uint8_t m_orig_required_flags;
    };

    class scoped_short_copy_counter {
    public:
        scoped_short_copy_counter(uct_iface_h iface) :
            m_iface(iface), m_count(0)
        {
            if (m_active != nullptr) {
                UCS_TEST_ABORT("A short-copy counter is already active");
            }
            m_mock.setup(&m_iface->ops.ep_get_short, get_short);
            m_mock.setup(&m_iface->ops.ep_put_short, put_short);
            m_active = this;
        }

        ~scoped_short_copy_counter()
        {
            m_active = nullptr;
        }

        unsigned count() const
        {
            return m_count;
        }

    private:
        static ucs_status_t get_short(uct_ep_h ep, void *buffer,
                                      unsigned length, uint64_t remote_addr,
                                      uct_rkey_t rkey)
        {
            ++m_active->m_count;
            return m_active->m_mock.orig_func(
                    &m_active->m_iface->ops.ep_get_short, ep, buffer, length,
                    remote_addr, rkey);
        }

        static ucs_status_t put_short(uct_ep_h ep, const void *buffer,
                                      unsigned length, uint64_t remote_addr,
                                      uct_rkey_t rkey)
        {
            ++m_active->m_count;
            return m_active->m_mock.orig_func(
                    &m_active->m_iface->ops.ep_put_short, ep, buffer, length,
                    remote_addr, rkey);
        }

        uct_iface_h m_iface;
        unsigned m_count;
        ucs::mock m_mock;
        static scoped_short_copy_counter *m_active;
    };

    class scoped_copy_perf_counter {
    public:
        scoped_copy_perf_counter(uct_iface_h cuda_iface,
                                 uct_iface_h managed_iface) :
            m_ifaces{ucs_derived_of(cuda_iface, uct_base_iface_t),
                     ucs_derived_of(managed_iface, uct_base_iface_t)},
            m_counts{0, 0}
        {
            if ((m_active != nullptr) || (m_ifaces[0] == m_ifaces[1])) {
                UCS_TEST_ABORT("Copy performance counter requires distinct "
                               "interfaces and no active counter");
            }

            for (unsigned i = 0; i < 2; ++i) {
                m_orig_ops[i] = m_ifaces[i]->internal_ops;
                m_ops[i]      = *m_orig_ops[i];
                m_mock.setup(&m_ops[i].iface_estimate_perf, estimate_perf);
            }

            m_active = this;
            for (unsigned i = 0; i < 2; ++i) {
                m_ifaces[i]->internal_ops = &m_ops[i];
            }
        }

        ~scoped_copy_perf_counter()
        {
            for (unsigned i = 0; i < 2; ++i) {
                m_ifaces[i]->internal_ops = m_orig_ops[i];
            }
            m_active = nullptr;
        }

        unsigned cuda_count() const
        {
            return m_counts[0];
        }
        unsigned managed_count() const
        {
            return m_counts[1];
        }

    private:
        static ucs_status_t
        estimate_perf(uct_iface_h iface, uct_perf_attr_t *perf_attr)
        {
            unsigned i = (iface == &m_active->m_ifaces[0]->super) ? 0 : 1;

            ucs_assert(iface == &m_active->m_ifaces[i]->super);
            ++m_active->m_counts[i];
            return m_active->m_mock.orig_func(
                    &m_active->m_ops[i].iface_estimate_perf, iface, perf_attr);
        }

        uct_base_iface_t *m_ifaces[2];
        uct_iface_internal_ops_t *m_orig_ops[2];
        uct_iface_internal_ops_t m_ops[2];
        unsigned m_counts[2];
        ucs::mock m_mock;
        static scoped_copy_perf_counter *m_active;
    };


    void get_mem_type_eps(ucp_ep_h &cuda_ep, ucp_ep_h &managed_ep,
                          ucp_lane_index_t &cuda_lane,
                          ucp_lane_index_t &managed_lane)
    {
        cuda_ep    = worker()->mem_type_ep[UCS_MEMORY_TYPE_CUDA];
        managed_ep = worker()->mem_type_ep[UCS_MEMORY_TYPE_CUDA_MANAGED];
        if ((cuda_ep == nullptr) || (managed_ep == nullptr)) {
            UCS_TEST_SKIP_R("CUDA memory-type endpoints are unavailable");
        }

        cuda_lane    = ucp_ep_config(cuda_ep)->key.rma_lanes[0];
        managed_lane = ucp_ep_config(managed_ep)->key.rma_lanes[0];
    }

    void get_short_copy_eps(ucp_ep_h &cuda_ep, ucp_ep_h &managed_ep,
                            ucp_lane_index_t &cuda_lane,
                            ucp_lane_index_t &managed_lane)
    {
        get_mem_type_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
        if (ucp_ep_md_index(cuda_ep, cuda_lane) ==
            ucp_ep_md_index(managed_ep, managed_lane)) {
            UCS_TEST_SKIP_R("CUDA endpoint did not select a distinct GDR MD");
        }
    }

    void test_unknown_short_copy(ucp_ep_h ep, ucp_lane_index_t gdr_lane,
                                 uint8_t mem_flags)
    {
        if (!mem_buffer::cuda_mem_is_gdr_capable()) {
            UCS_TEST_SKIP_R("CUDA allocation does not support GDR pinning");
        }

        ucs_memtype_cache_global_create();
        if (ucs_memtype_cache_global_instance == nullptr) {
            UCS_TEST_SKIP_R("Event-driven memory type cache is unavailable");
        }

        size_t length    = 1024;
        size_t alignment = ucs_max(length,
                                   ucp_ep_md_attr(ep, gdr_lane)->reg_alignment);
        mem_buffer allocation(2 * alignment, UCS_MEMORY_TYPE_CUDA);
        void *address = ucs_align_up_pow2_ptr(allocation.ptr(), alignment);
        std::vector<char> source(length), result(length);
        mem_buffer::pattern_fill(source.data(), length, 0x12345);
        mem_buffer::copy_to(address, source.data(), length,
                            UCS_MEMORY_TYPE_CUDA);

        /* Exercise routing with ordinary CUDA memory and injected metadata. */
        ucs_memtype_cache_update(address, length, UCS_MEMORY_TYPE_CUDA_MANAGED,
                                 UCS_SYS_DEVICE_ID_UNKNOWN, mem_flags);
        ucs::handle<void*> remove_cache(
                address,
                [](void *p, void *size) {
                    ucs_memtype_cache_remove(p, *static_cast<size_t*>(size));
                },
                &length);
        ucp_memory_info_t detected;
        ucp_memory_detect(context(), address, length, &detected);
        ASSERT_EQ(mem_flags, detected.flags);

        scoped_short_copy_counter counter(ucp_ep_get_lane(ep, gdr_lane)->iface);
        ucp_mem_type_pack(worker(), result.data(), address, length,
                          UCS_MEMORY_TYPE_CUDA_MANAGED, nullptr);
        EXPECT_EQ(1u, counter.count());
        EXPECT_EQ(0, std::memcmp(source.data(), result.data(), length));

        mem_buffer::memset(address, length, 0, UCS_MEMORY_TYPE_CUDA);
        ucp_mem_type_unpack(worker(), address, source.data(), length,
                            UCS_MEMORY_TYPE_CUDA_MANAGED, nullptr);
        EXPECT_EQ(2u, counter.count());
        EXPECT_TRUE(mem_buffer::compare(source.data(), address, length,
                                        UCS_MEMORY_TYPE_CUDA));
    }

    void test_async_short_copy(ucs_memory_type_t type, bool enabled)
    {
        if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
            UCS_TEST_SKIP_R("CUDA async allocation is unavailable");
        }

        ucp_ep_h cuda_ep, managed_ep;
        ucp_lane_index_t cuda_lane, managed_lane;

        get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
        const auto *gdr_attr = ucp_ep_md_attr(cuda_ep, cuda_lane);
        if (enabled && !(gdr_attr->stream_ordered_mem_types & UCS_BIT(type))) {
            UCS_TEST_SKIP_R("Async GDRCopy is unavailable");
        }

        constexpr size_t length = 1024;
        scoped_async_cuda_buffer buffer(length);
        ucp_memory_info_t mem_info;

        ucp_memory_detect(context(), buffer.ptr(), length, &mem_info);
        ASSERT_EQ(type, mem_info.type);
        ASSERT_TRUE(mem_info.flags & UCS_MEM_FLAG_STREAM_ORDERED);
        if (type == UCS_MEMORY_TYPE_CUDA_MANAGED) {
            EXPECT_FALSE(mem_info.flags &
                         (UCS_MEM_FLAG_REGISTRABLE | UCS_MEM_FLAG_GDR_CAPABLE));
        }

        std::vector<char> source(length), result(length);
        mem_buffer::pattern_fill(source.data(), length, 0x12345);

        scoped_short_copy_counter counter(
                ucp_ep_get_lane(cuda_ep, cuda_lane)->iface);
        ucp_mem_type_unpack(worker(), buffer.ptr(), source.data(), length, type,
                            &mem_info);
        EXPECT_EQ(enabled ? 1u : 0u, counter.count());
        EXPECT_TRUE(mem_buffer::compare(source.data(), buffer.ptr(), length,
                                        UCS_MEMORY_TYPE_CUDA));

        ucp_mem_type_pack(worker(), result.data(), buffer.ptr(), length, type,
                          nullptr);
        EXPECT_EQ(enabled ? 2u : 0u, counter.count());
        EXPECT_EQ(0, std::memcmp(source.data(), result.data(), length));
    }

    void test_short_copy_perf(const ucp_memory_info_t &remote_mem_info,
                              unsigned expected_cuda_count,
                              unsigned expected_managed_count)
    {
        ucp_ep_h cuda_ep, managed_ep;
        ucp_lane_index_t cuda_lane, managed_lane;
        ucp_proto_perf_t *perf;
        ucp_memory_info_t host_mem_info = {UCS_MEMORY_TYPE_HOST,
                                           UCS_SYS_DEVICE_ID_UNKNOWN, 0};

        get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
        scoped_copy_perf_counter counter(
                ucp_ep_get_lane(cuda_ep, cuda_lane)->iface,
                ucp_ep_get_lane(managed_ep, managed_lane)->iface);

        ASSERT_UCS_OK(ucp_proto_perf_create("short copy", &perf));
        ASSERT_UCS_OK(ucp_proto_init_add_buffer_copy_time(
                worker(), "remote copy", &host_mem_info, &remote_mem_info,
                UCT_EP_OP_PUT_SHORT, 0, 1024, 0, perf));
        ucp_proto_perf_destroy(perf);

        EXPECT_EQ(expected_cuda_count, counter.cuda_count());
        EXPECT_EQ(expected_managed_count, counter.managed_count());
    }
};

test_ucp_proto_cuda_async_short::scoped_short_copy_counter
        *test_ucp_proto_cuda_async_short::scoped_short_copy_counter::m_active =
                nullptr;

test_ucp_proto_cuda_async_short::scoped_copy_perf_counter
        *test_ucp_proto_cuda_async_short::scoped_copy_perf_counter::m_active =
                nullptr;

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_short_route) {
    ucp_ep_h cuda_ep, managed_ep;
    ucp_lane_index_t cuda_lane, managed_lane, lane;
    ucp_memory_info_t mem_info = {UCS_MEMORY_TYPE_CUDA_MANAGED,
                                  UCS_SYS_DEVICE_ID_UNKNOWN,
                                  UCS_MEM_FLAG_STREAM_ORDERED};
    get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
    auto *attr = &context()->tl_mds[ucp_ep_md_index(cuda_ep, cuda_lane)].attr;
    scoped_md_copy_attrs attrs(attr, 0);

    auto select = [&](uct_ep_operation_t op) {
        return ucp_worker_stream_ordered_ep_for_short(worker(), &mem_info, op,
                                                      &lane);
    };
    auto probe  = [&](uct_ep_operation_t op) {
        return ucp_worker_probe_stream_ordered_short(
                worker(), static_cast<ucs_memory_type_t>(mem_info.type), op,
                &lane);
    };

    const uint64_t unsupported_types[] = {0, UCS_BIT(UCS_MEMORY_TYPE_ROCM),
                                          UCS_BIT(UCS_MEMORY_TYPE_CUDA)};
    for (auto mem_types : unsupported_types) {
        attr->stream_ordered_mem_types = mem_types;
        for (auto op : {UCT_EP_OP_GET_SHORT, UCT_EP_OP_PUT_SHORT}) {
            EXPECT_EQ(nullptr, select(op));
            EXPECT_EQ(nullptr, probe(op));
        }
    }
    attr->stream_ordered_mem_types = UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED);
    for (auto op : {UCT_EP_OP_GET_SHORT, UCT_EP_OP_PUT_SHORT}) {
        EXPECT_EQ(cuda_ep, select(op));
        EXPECT_EQ(cuda_lane, lane);
    }
    attrs.set_required_flags(UCS_MEM_FLAG_GDR_CAPABLE |
                             UCS_MEM_FLAG_REGISTRABLE);
    for (auto op : {UCT_EP_OP_GET_SHORT, UCT_EP_OP_PUT_SHORT}) {
        EXPECT_EQ(cuda_ep, probe(op));
        EXPECT_EQ(cuda_lane, lane);
    }
    EXPECT_EQ(nullptr, select(UCT_EP_OP_GET_SHORT));
    mem_info.flags |= UCS_MEM_FLAG_REGISTRABLE;
    EXPECT_EQ(cuda_ep, select(UCT_EP_OP_GET_SHORT));
    mem_info.flags = 0;
    EXPECT_EQ(nullptr, select(UCT_EP_OP_GET_SHORT));
    mem_info.flags = UCS_MEM_FLAG_STREAM_ORDERED;
    mem_info.type  = UCS_MEMORY_TYPE_HOST;
    EXPECT_EQ(nullptr, select(UCT_EP_OP_GET_SHORT));
    mem_info.type                   = UCS_MEMORY_TYPE_CUDA;
    attr->stream_ordered_mem_types |= UCS_BIT(UCS_MEMORY_TYPE_CUDA);
    EXPECT_EQ(nullptr, select(UCT_EP_OP_GET_ZCOPY));
    attrs.set_required_flags(UCS_MEM_FLAG_GDR_CAPABLE);
    auto *iface_attr = ucp_ep_get_iface_attr(cuda_ep, cuda_lane);
    auto orig_caps   = iface_attr->cap.flags;
    ucs::handle<uct_iface_attr_t*> restore(
            iface_attr,
            [](uct_iface_attr_t *p, void *saved) {
                p->cap.flags = *static_cast<uint64_t*>(saved);
            },
            &orig_caps);
    iface_attr->cap.flags &= ~UCT_IFACE_FLAG_GET_SHORT;
    EXPECT_EQ(nullptr, select(UCT_EP_OP_GET_SHORT));
    EXPECT_EQ(cuda_ep, select(UCT_EP_OP_PUT_SHORT));
    EXPECT_EQ(nullptr, probe(UCT_EP_OP_GET_SHORT));
    EXPECT_EQ(cuda_ep, probe(UCT_EP_OP_PUT_SHORT));
    EXPECT_EQ(nullptr, probe(UCT_EP_OP_GET_ZCOPY));
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_short_unaligned_registration,
           "GDR_COPY_RCACHE?=no") {
    ucp_ep_h cuda_ep, managed_ep;
    ucp_lane_index_t cuda_lane, managed_lane;
    get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
    if (!mem_buffer::cuda_mem_is_gdr_capable()) {
        UCS_TEST_SKIP_R("CUDA allocation does not support GDR pinning");
    }

    size_t length    = 1024;
    size_t alignment = ucp_ep_md_attr(cuda_ep, cuda_lane)->reg_alignment;
    ASSERT_GT(alignment, 1u);
    mem_buffer allocation(2 * alignment, UCS_MEMORY_TYPE_CUDA);
    void *address = UCS_PTR_BYTE_OFFSET(ucs_align_up_pow2_ptr(allocation.ptr(),
                                                              alignment),
                                        1);
    std::vector<char> source(length), result(length);
    mem_buffer::pattern_fill(source.data(), length, 0x12345);
    mem_buffer::copy_to(address, source.data(), length, UCS_MEMORY_TYPE_CUDA);

    scoped_short_copy_counter counter(
            ucp_ep_get_lane(cuda_ep, cuda_lane)->iface);
    ucp_mem_type_pack(worker(), result.data(), address, length,
                      UCS_MEMORY_TYPE_CUDA, nullptr);
    EXPECT_EQ(1u, counter.count());
    EXPECT_EQ(0, std::memcmp(source.data(), result.data(), length));

    mem_buffer::memset(address, length, 0, UCS_MEMORY_TYPE_CUDA);
    ucp_mem_type_unpack(worker(), address, source.data(), length,
                        UCS_MEMORY_TYPE_CUDA, nullptr);
    EXPECT_EQ(2u, counter.count());
    EXPECT_TRUE(mem_buffer::compare(source.data(), address, length,
                                    UCS_MEMORY_TYPE_CUDA));
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_probe_required_flags,
           "MEMTYPE_CACHE=y") {
    ucp_ep_h cuda_ep, managed_ep;
    ucp_lane_index_t cuda_lane, managed_lane;
    get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
    auto *attr = &context()->tl_mds[ucp_ep_md_index(cuda_ep, cuda_lane)].attr;
    scoped_md_copy_attrs attrs(attr, UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED));
    attrs.set_required_flags(UCS_MEM_FLAG_GDR_CAPABLE |
                             UCS_MEM_FLAG_REGISTRABLE);
    test_unknown_short_copy(cuda_ep, cuda_lane,
                            UCS_MEM_FLAG_STREAM_ORDERED |
                                    UCS_MEM_FLAG_REGISTRABLE);
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_probe_reselect,
           "MEMTYPE_CACHE=y") {
    ucp_ep_h cuda_ep, managed_ep;
    ucp_lane_index_t cuda_lane, managed_lane;
    get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
    auto *key    = &ucp_ep_config(cuda_ep)->key;
    auto copy_md = ucp_ep_md_index(managed_ep, managed_lane);
    auto *gdr_md = &context()->tl_mds[ucp_ep_md_index(cuda_ep, cuda_lane)].attr;
    auto *copy_md_attr = &context()->tl_mds[copy_md].attr;
    scoped_md_copy_attrs gdr_attrs(gdr_md,
                                   UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED));
    scoped_md_copy_attrs copy_attrs(copy_md_attr,
                                    UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED));
    copy_attrs.set_required_flags(UCS_MEM_FLAG_REGISTRABLE);
    unsigned i;
    for (i = 0; key->rma_lanes[i] != UCP_NULL_LANE; ++i) {
        if (ucp_ep_md_index(cuda_ep, key->rma_lanes[i]) == copy_md) {
            break;
        }
    }
    ASSERT_NE(UCP_NULL_LANE, key->rma_lanes[i]);
    std::vector<ucp_lane_index_t> orig_lanes(
            key->rma_lanes,
            key->rma_lanes + ucs_static_array_size(key->rma_lanes));
    ucs::handle<ucp_ep_config_key_t*> restore_lanes(
            key,
            [](ucp_ep_config_key_t *p, void *saved) {
                auto &lanes = *static_cast<std::vector<ucp_lane_index_t>*>(
                        saved);
                std::memcpy(p->rma_lanes, lanes.data(),
                            lanes.size() * sizeof(lanes[0]));
            },
            &orig_lanes);
    std::swap(key->rma_lanes[0], key->rma_lanes[i]);
    test_unknown_short_copy(cuda_ep, cuda_lane, UCS_MEM_FLAG_STREAM_ORDERED);
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_short_perf) {
    ucp_ep_h cuda_ep, managed_ep;
    ucp_lane_index_t cuda_lane, managed_lane;
    get_short_copy_eps(cuda_ep, managed_ep, cuda_lane, managed_lane);
    auto *attr = &context()->tl_mds[ucp_ep_md_index(cuda_ep, cuda_lane)].attr;
    scoped_md_copy_attrs attrs(attr, UCS_BIT(UCS_MEMORY_TYPE_CUDA));
    ucp_memory_info_t info = {UCS_MEMORY_TYPE_CUDA, UCS_SYS_DEVICE_ID_UNKNOWN,
                              0};
    // Retain the baseline first-lane estimate, even without GDR_CAPABLE.
    test_short_copy_perf(info, 1, 0);
    info.type  = UCS_MEMORY_TYPE_CUDA_MANAGED;
    info.flags = UCS_MEM_FLAG_STREAM_ORDERED;
    test_short_copy_perf(info, 0, 1);
    attr->stream_ordered_mem_types |= UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED);
    test_short_copy_perf(info, 1, 0);
    info.flags = 0;
    test_short_copy_perf(info, 0, 1);
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_short_copy,
           "CUDA_COPY_ASYNC_MEM_TYPE?=cuda-managed",
           "GDR_COPY_CUDA_ASYNC?=yes") {
    test_async_short_copy(UCS_MEMORY_TYPE_CUDA_MANAGED, true);
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_short_copy_explicit_cuda,
           "CUDA_COPY_ASYNC_MEM_TYPE?=cuda", "GDR_COPY_RCACHE?=no",
           "GDR_COPY_CUDA_ASYNC?=yes") {
    test_async_short_copy(UCS_MEMORY_TYPE_CUDA, true);
}

UCS_TEST_P(test_ucp_proto_cuda_async_short, cuda_async_short_copy_disabled,
           "CUDA_COPY_ASYNC_MEM_TYPE?=cuda-managed",
           "GDR_COPY_CUDA_ASYNC?=no") {
    test_async_short_copy(UCS_MEMORY_TYPE_CUDA_MANAGED, false);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_cuda_async_short, tcp_gdr_short,
                              "tcp,cuda_copy,gdr_copy")

class test_ucp_proto_cuda_async_non_reg : public test_ucp_proto {
protected:
    /* Async CUDA memory that is CUDA_MANAGED but not registrable. Verifies UCP
     * keeps it off the IB/HCA MDs at the registration and protocol layers. */
    class scoped_reg_md_map {
    public:
        scoped_reg_md_map(ucp_context_h context, ucs_memory_type_t mem_type,
                          ucp_md_map_t md_map) :
            m_context(context),
            m_mem_type(mem_type),
            m_orig_reg_md_map(context->reg_md_map[mem_type])
        {
            context->reg_md_map[mem_type] = m_orig_reg_md_map | md_map;
        }

        ~scoped_reg_md_map()
        {
            m_context->reg_md_map[m_mem_type] = m_orig_reg_md_map;
        }

    private:
        ucp_context_h m_context;
        ucs_memory_type_t m_mem_type;
        ucp_md_map_t m_orig_reg_md_map;
    };

    static ucp_md_map_t
    get_required_mem_flags_md_map(ucp_context_h context,
                                  ucs_memory_type_t mem_type,
                                  uint8_t mem_flags);

    static const ucp_proto_config_t *
    get_rma_get_rndv_remote_proto_config(
            const ucp_proto_select_elem_t *select_elem, size_t length);

    const ucp_proto_config_t *
    select_get_rndv_remote_proto_config(ucp_proto_select_t *proto_select,
                                        ucp_worker_cfg_index_t ep_cfg_index,
                                        ucp_worker_cfg_index_t rkey_cfg_index,
                                        const ucp_memory_info_t *mem_info,
                                        size_t length);
};

ucp_md_map_t test_ucp_proto_cuda_async_non_reg::get_required_mem_flags_md_map(
        ucp_context_h context, ucs_memory_type_t mem_type, uint8_t mem_flags)
{
    ucp_md_map_t md_map = context->reg_md_map[mem_type] &
                          context->cache_md_map[mem_type];
    ucp_md_map_t result = 0;
    ucp_md_index_t md_index;

    ucs_for_each_bit(md_index, md_map) {
        if (context->tl_mds[md_index].attr.required_mem_flags & mem_flags) {
            result |= UCS_BIT(md_index);
        }
    }

    return result;
}

const ucp_proto_config_t *
test_ucp_proto_cuda_async_non_reg::get_rma_get_rndv_remote_proto_config(
        const ucp_proto_select_elem_t *select_elem, size_t length)
{
    const ucp_proto_threshold_elem_t *thresh =
            ucp_proto_thresholds_search_slow(select_elem->thresholds, length);
    const ucp_proto_config_t *proto_config = &thresh->proto_config;
    const ucp_proto_rndv_ctrl_priv_t *rpriv;

    if (std::strcmp(proto_config->proto->name, "get/rndv") != 0) {
        return nullptr;
    }

    rpriv = static_cast<const ucp_proto_rndv_ctrl_priv_t*>(
            proto_config->priv);
    return &rpriv->remote_proto_config;
}

const ucp_proto_config_t *
test_ucp_proto_cuda_async_non_reg::select_get_rndv_remote_proto_config(
        ucp_proto_select_t *proto_select, ucp_worker_cfg_index_t ep_cfg_index,
        ucp_worker_cfg_index_t rkey_cfg_index,
        const ucp_memory_info_t *mem_info, size_t length)
{
    ucp_proto_select_param_t select_param;
    const ucp_proto_select_elem_t *select_elem;

    ucp_proto_select_param_init(&select_param, UCP_OP_ID_GET, 0, 0,
                                UCP_DATATYPE_CONTIG, mem_info, 1);
    select_elem = ucp_proto_select_lookup_slow(worker(), proto_select, 0,
                                               ep_cfg_index, rkey_cfg_index,
                                               &select_param);
    if (select_elem == nullptr) {
        return nullptr;
    }

    return get_rma_get_rndv_remote_proto_config(select_elem, length);
}

UCS_TEST_P(test_ucp_proto_cuda_async_non_reg, cuda_async_registrable_filter)
{
    constexpr size_t buffer_size  = 8192;
    ucp_request_param_t param     = {};
    uct_md_mem_attr_t v1_mem_attr = {};
    int v1_queried                = 0;
    ucp_md_map_t hca_md_map;
    ucp_datatype_iter_t dt_iter;
    ucs_memory_type_t mem_type;
    ucs_status_t status;
    ucp_md_index_t i, md_index;
    uint8_t sg_count;

    if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("CUDA async allocation is not supported");
    }

    scoped_async_cuda_buffer buffer(buffer_size);

    for (i = 0; i < context()->num_mem_type_detect_mds; ++i) {
        md_index               = context()->mem_type_detect_mds[i];
        v1_mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE;
        status = uct_md_mem_query(context()->tl_mds[md_index].md, buffer.ptr(),
                                  buffer_size, &v1_mem_attr);
        if ((status == UCS_OK) &&
            ((v1_mem_attr.mem_type == UCS_MEMORY_TYPE_CUDA) ||
             (v1_mem_attr.mem_type == UCS_MEMORY_TYPE_CUDA_MANAGED))) {
            v1_queried = 1;
            break;
        }
    }
    ASSERT_TRUE(v1_queried);

    ASSERT_UCS_OK(ucp_datatype_iter_init(context(), buffer.ptr(), buffer_size,
                                         UCP_DATATYPE_CONTIG, buffer_size, 1,
                                         &dt_iter, &sg_count, &param));

    mem_type = static_cast<ucs_memory_type_t>(dt_iter.mem_info.type);
    if (mem_type != UCS_MEMORY_TYPE_CUDA_MANAGED) {
        UCS_TEST_SKIP_R("CUDA async memory is not classified as CUDA managed");
    }

    hca_md_map = get_required_mem_flags_md_map(context(), UCS_MEMORY_TYPE_CUDA,
                                               UCS_MEM_FLAG_REGISTRABLE);
    hca_md_map &= context()->cache_md_map[mem_type];
    if (hca_md_map == 0) {
        UCS_TEST_SKIP_R("no CUDA-registering IB/HCA MDs");
    }

    /* Precondition: the async CUDA buffer is detected as non-registrable. */
    ASSERT_EQ(0, dt_iter.mem_info.flags & UCS_MEM_FLAG_REGISTRABLE);

    /* Even with the IB/HCA MDs force-enabled, the REGISTRABLE filter must keep
     * them out of memh->md_map. */
    scoped_reg_md_map reg_md_map(context(), mem_type, hca_md_map);
    status = ucp_datatype_iter_mem_reg(context(), &dt_iter, hca_md_map,
                                       UCT_MD_MEM_ACCESS_RMA, UCP_DT_MASK_ALL);
    ASSERT_UCS_OK(status);
    ASSERT_NE(nullptr, dt_iter.type.contig.memh);
    EXPECT_EQ(static_cast<ucp_md_map_t>(0),
              dt_iter.type.contig.memh->md_map & hca_md_map);
    ucp_datatype_iter_mem_dereg(&dt_iter, UCP_DT_MASK_ALL);
}

/* Remove the GET zcopy protocol, which replaces GET/RNDV on registrable
 * memory, so that GET/RNDV is always selected */
UCS_TEST_P(test_ucp_proto_cuda_async_non_reg,
           cuda_async_rndv_get_zcopy_proto_filter, "RNDV_THRESH=0",
           "RNDV_SCHEME=get_zcopy", "PROTOS=^get/zcopy")
{
    /* Keep the real CUDA allocation small, but inspect a large protocol range
     * where RMA GET/RNDV is selected. */
    constexpr size_t buffer_size = 8192;
    constexpr size_t select_size = UCS_GBYTE;
    ucp_request_param_t param    = {};
    ucp_datatype_iter_t dt_iter;
    ucp_memory_info_t mem_info;
    const ucp_ep_config_t *ep_config;
    ucp_proto_select_t *proto_select;
    const uct_iface_attr_t *iface_attr;
    ucp_worker_cfg_index_t ep_cfg_index, rkey_cfg_index;
    ucp_md_map_t hca_md_map, lane_md_map, rkey_md_map;
    ucp_lane_index_t lane;
    ucp_md_index_t md_index;
    uint8_t sg_count;
    const ucp_proto_config_t *no_flag_remote_proto_config;
    const ucp_proto_config_t *can_reg_remote_proto_config;

    if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("CUDA async allocation is not supported");
    }

    scoped_async_cuda_buffer buffer(buffer_size);

    ASSERT_UCS_OK(ucp_datatype_iter_init(context(), buffer.ptr(), buffer_size,
                                         UCP_DATATYPE_CONTIG, buffer_size, 1,
                                         &dt_iter, &sg_count, &param));

    mem_info = dt_iter.mem_info;
    if (mem_info.type != UCS_MEMORY_TYPE_CUDA_MANAGED) {
        UCS_TEST_SKIP_R("CUDA async memory is not classified as CUDA managed");
    }

    hca_md_map = get_required_mem_flags_md_map(context(), UCS_MEMORY_TYPE_CUDA,
                                               UCS_MEM_FLAG_REGISTRABLE);
    hca_md_map &= context()->cache_md_map[mem_info.type];
    if (hca_md_map == 0) {
        UCS_TEST_SKIP_R("no CUDA-registering IB/HCA MDs");
    }

    ep_config   = &ucs_array_elem(&worker()->ep_config,
                                  sender().ep()->cfg_index);
    lane_md_map = 0;
    rkey_md_map = 0;
    for (lane = 0; lane < ep_config->key.num_lanes; ++lane) {
        md_index = context()->tl_rscs[
                ep_config->key.lanes[lane].rsc_index].md_index;
        iface_attr = ucp_worker_iface_get_attr(
                worker(), ep_config->key.lanes[lane].rsc_index);
        if ((hca_md_map & UCS_BIT(md_index)) &&
            (context()->tl_mds[md_index].attr.flags & UCT_MD_FLAG_NEED_RKEY) &&
            (iface_attr->cap.flags & UCT_IFACE_FLAG_GET_ZCOPY)) {
            lane_md_map |= UCS_BIT(md_index);
            rkey_md_map |= UCS_BIT(ep_config->key.lanes[lane].dst_md_index);
        }
    }

    if (lane_md_map == 0) {
        UCS_TEST_SKIP_R("no endpoint lanes support IB/HCA get zcopy");
    }

    ASSERT_EQ(0, mem_info.flags & UCS_MEM_FLAG_REGISTRABLE);

    ep_cfg_index = sender().ep()->cfg_index;

    ucp_rkey_config_key_t rkey_config_key = create_rkey_config_key(rkey_md_map);
    rkey_config_key.ep_cfg_index = ep_cfg_index;
    ASSERT_UCS_OK(ucp_worker_rkey_config_get(worker(), &rkey_config_key, NULL,
                                             &rkey_cfg_index));

    proto_select =
            &ucs_array_elem(&worker()->ep_config, ep_cfg_index).proto_select;

    scoped_reg_md_map reg_md_map(context(),
                                 static_cast<ucs_memory_type_t>(mem_info.type),
                                 lane_md_map);

    /* Select the GET/RNDV proto twice, toggling only REGISTRABLE, and check
     * that direct GET zcopy is selected only for registrable memory. */
    no_flag_remote_proto_config = select_get_rndv_remote_proto_config(
            proto_select, ep_cfg_index, rkey_cfg_index, &mem_info, select_size);
    ASSERT_NE(nullptr, no_flag_remote_proto_config);

    mem_info.flags |= UCS_MEM_FLAG_REGISTRABLE;
    can_reg_remote_proto_config = select_get_rndv_remote_proto_config(
            proto_select, ep_cfg_index, rkey_cfg_index, &mem_info, select_size);
    ASSERT_NE(nullptr, can_reg_remote_proto_config);

    EXPECT_STRNE("rndv/get/zcopy",
                 no_flag_remote_proto_config->proto->name);
    EXPECT_STREQ("rndv/get/zcopy",
                 can_reg_remote_proto_config->proto->name);
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_cuda_async_non_reg, rcx,
                              "rc_x,cuda_copy")
UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_proto_cuda_async_non_reg, rcv,
                              "rc_v,cuda_copy")

class test_ucp_proto_cpu_accessible : public test_ucp_proto {
};

/* CPU-accessible memory is packed by memcpy, so small messages have to select
 * an eager protocol, as for host memory */
UCS_TEST_P(test_ucp_proto_cpu_accessible, small_msg_eager)
{
    const ucp_proto_threshold_elem_t *thresh;
    unsigned mem_type;

    ucs_memory_type_for_each(mem_type) {
        if ((mem_type == UCS_MEMORY_TYPE_HOST) ||
            !(UCS_MEMORY_TYPES_CPU_ACCESSIBLE & UCS_BIT(mem_type))) {
            continue;
        }

        thresh = select_tag_send_protocol(
                static_cast<ucs_memory_type_t>(mem_type), 1);
        ASSERT_NE(nullptr, thresh);
        EXPECT_EQ(0, strncmp("egr/", thresh->proto_config.proto->name, 4))
                << ucs_memory_type_names[mem_type] << ": "
                << thresh->proto_config.proto->name;
    }
}

UCP_INSTANTIATE_TEST_CASE(test_ucp_proto_cpu_accessible)

class test_perf_node : public test_ucp_proto {
};

UCS_TEST_P(test_perf_node, basic)
{
    static const std::string nullstr = "(null)";

    EXPECT_EQ(nullstr, ucp_proto_perf_node_name(NULL));
    EXPECT_EQ(nullstr, ucp_proto_perf_node_desc(NULL));

    ucp_proto_perf_node_t *n1 = ucp_proto_perf_node_new_data("n1", "node%d", 1);
    ASSERT_NE(nullptr, n1);
    EXPECT_EQ(std::string("n1"), ucp_proto_perf_node_name(n1));
    EXPECT_EQ(std::string("node1"), ucp_proto_perf_node_desc(n1));

    ucp_proto_perf_node_t *n2 = ucp_proto_perf_node_new_select("n2", 0,
                                                               "node%d", 2);
    ASSERT_NE(nullptr, n2);
    EXPECT_EQ(std::string("n2"), ucp_proto_perf_node_name(n2));
    EXPECT_EQ(std::string("node2"), ucp_proto_perf_node_desc(n2));

    ucp_proto_perf_node_t *n3 = ucp_proto_perf_node_new_data("n3", "node%d", 3);
    ASSERT_NE(nullptr, n3);
    EXPECT_EQ(std::string("n3"), ucp_proto_perf_node_name(n3));
    EXPECT_EQ(std::string("node3"), ucp_proto_perf_node_desc(n3));

    ucp_proto_perf_node_add_data(n3, "zero", UCS_LINEAR_FUNC_ZERO);
    ucp_proto_perf_node_add_data(n3, "one", ucs_linear_func_make(0, 1));
    ucp_proto_perf_node_add_scalar(n3, "lat", 1e-6);
    ucp_proto_perf_node_add_bandwidth(n3, "bw", UCS_MBYTE);

    /* NULL child is ignored */
    ucp_proto_perf_node_add_child(n1, NULL);
    ucp_proto_perf_node_add_child(n2, NULL);

    ucp_proto_perf_node_t *tmp = NULL;
    ucp_proto_perf_node_own_child(n1, &tmp);

    /* NULL parent is ignored */
    ucp_proto_perf_node_add_child(NULL, n1);
    ucp_proto_perf_node_add_child(NULL, n2);
    ucp_proto_perf_node_add_child(NULL, NULL);

    /* NULL owner should remove extra ref */
    ucp_proto_perf_node_t *n2_ref = n2;
    ucp_proto_perf_node_ref(n2_ref);
    ucp_proto_perf_node_own_child(NULL, &n2_ref);
    EXPECT_EQ(nullptr, n2_ref);

    /* NULL node is ignored */
    ucp_proto_perf_node_add_data(NULL, "ignored", UCS_LINEAR_FUNC_ZERO);
    ucp_proto_perf_node_add_scalar(NULL, "ignored", 1.0);

    /* n1 -> n2 -> n3 */
    ucp_proto_perf_node_own_child(n2, &n3); /* Dropped extra ref to n3 */
    ucp_proto_perf_node_add_child(n1, n2);  /* Have 2 references to n2 */

    ucp_proto_perf_node_deref(&n2); /* n3 should still be alive */
    EXPECT_EQ(nullptr, n2);
    EXPECT_EQ(std::string("node3"), ucp_proto_perf_node_desc(n3));

    ucp_proto_perf_node_deref(&n1); /* Release n1,n2,n3 */
    EXPECT_EQ(nullptr, n1);
}

UCS_TEST_P(test_perf_node, replace_node)
{
    ucp_proto_perf_node_t *parent1 = ucp_proto_perf_node_new_data("parent1", "");
    ucp_proto_perf_node_t *child1 = ucp_proto_perf_node_new_data("child1", "");
    ucp_proto_perf_node_t *child2 = ucp_proto_perf_node_new_data("child2", "");

    ucp_proto_perf_node_add_child(parent1, child1);
    ucp_proto_perf_node_add_child(parent1, child2);
    EXPECT_EQ(child1, ucp_proto_perf_node_get_child(parent1, 0));
    EXPECT_EQ(child2, ucp_proto_perf_node_get_child(parent1, 1));

    ucp_proto_perf_node_t *parent2 = ucp_proto_perf_node_new_data("parent2", "");
    ucp_proto_perf_node_t *parent2_ptr = parent2;
    ASSERT_NE(parent2_ptr, parent1);

    ucp_proto_perf_node_replace(&parent1, &parent2);

    /* parent2 variable should be set to NULL */
    EXPECT_EQ(nullptr, parent2);

    /* parent1 variable should be set to parent2 */
    EXPECT_EQ(parent2_ptr, parent1);

    /* Children should be reassigned */
    EXPECT_EQ(child1, ucp_proto_perf_node_get_child(parent2_ptr, 0));
    EXPECT_EQ(child2, ucp_proto_perf_node_get_child(parent2_ptr, 1));

    ucp_proto_perf_node_deref(&parent1);
    ucp_proto_perf_node_deref(&child1);
    ucp_proto_perf_node_deref(&child2);
}


UCS_TEST_P(test_perf_node, replace_null)
{
    /* Replacing NULL with NULL is a no-op */
    {
        ucp_proto_perf_node_t *n1 = nullptr;
        ucp_proto_perf_node_t *n2 = nullptr;
        ucp_proto_perf_node_replace(&n1, &n2);
    }

    /* Replacing a node by NULL should release the node (without leaks) */
    {
        ucp_proto_perf_node_t *parent1 = ucp_proto_perf_node_new_data("parent1", "");
        ucp_proto_perf_node_t *child1 = ucp_proto_perf_node_new_data("child1", "");
        ucp_proto_perf_node_t *child2 = ucp_proto_perf_node_new_data("child2", "");
        ucp_proto_perf_node_own_child(parent1, &child1);
        ucp_proto_perf_node_own_child(parent1, &child2);

        ucp_proto_perf_node_t *null_node = nullptr;
        ucp_proto_perf_node_replace(&parent1, &null_node);
        EXPECT_EQ(nullptr, parent1);
    }

    /* Replacing a NULL should swap variables */
    {
        ucp_proto_perf_node_t *node = ucp_proto_perf_node_new_data("node", "");
        ucp_proto_perf_node_t *null_node = nullptr;
        ucp_proto_perf_node_replace(&null_node, &node);
        EXPECT_EQ(nullptr, node);
        EXPECT_NE(nullptr, null_node);
        ucp_proto_perf_node_deref(&null_node);
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_perf_node, all, "all")

static std::ostream &operator<<(std::ostream &os, const ucp_proto_perf_t *perf)
{
    ucs_string_buffer_t strb = UCS_STRING_BUFFER_INITIALIZER;
    ucp_proto_perf_str(perf, &strb);
    auto &ret = os << ucs_string_buffer_cstr(&strb);
    ucs_string_buffer_cleanup(&strb);
    return ret;
}

static std::ostream &
operator<<(std::ostream &os, const ucp_proto_flat_perf_t *flat_perf)
{
    ucs_string_buffer_t strb = UCS_STRING_BUFFER_INITIALIZER;
    ucp_proto_flat_perf_str(flat_perf, &strb);
    auto &ret = os << ucs_string_buffer_cstr(&strb);
    ucs_string_buffer_cleanup(&strb);
    return ret;
}

static std::ostream &operator<<(std::ostream &os, const ucs_linear_func_t &func)
{
    char buffer[128];

    ucs_snprintf_safe(buffer, sizeof(buffer), UCP_PROTO_PERF_FUNC_FMT,
                      UCP_PROTO_PERF_FUNC_ARG(&func));
    return os << buffer;
}

class test_proto_perf : public ucs::test {
public:
    using perf_ptr_t         = std::shared_ptr<ucp_proto_perf_t>;
    using flat_perf_ptr_t    = std::shared_ptr<ucp_proto_flat_perf_t>;
    using perf_factors_map_t = std::unordered_map<int, ucs_linear_func_t>;
protected:
    virtual void cleanup() override
    {
        m_envelope_flat_perf.reset();
        m_sum_flat_perf.reset();
        m_perf.reset();
    }

    static perf_ptr_t create()
    {
        ucp_proto_perf_t *perf;
        ASSERT_UCS_OK(ucp_proto_perf_create("test", &perf));
        return make_perf_ptr(perf);
    }

    perf_ptr_t aggregate(const std::vector<perf_ptr_t> &perfs)
    {
        std::vector<ucp_proto_perf_t*> perfs_ptr_vec;
        std::transform(perfs.begin(), perfs.end(),
                       std::back_inserter(perfs_ptr_vec),
                       [](const perf_ptr_t &p) { return p.get(); });

        ucp_proto_perf_t *perf;
        ASSERT_UCS_OK(ucp_proto_perf_aggregate("aggregate",
                                               perfs_ptr_vec.data(),
                                               perfs_ptr_vec.size(), &perf));
        return make_perf_ptr(perf);
    }

    static void add_funcs(const perf_ptr_t &perf, size_t start, size_t end,
                          const perf_factors_map_t &factors)
    {
        ucp_proto_perf_factors_t perf_factors =
                UCP_PROTO_PERF_FACTORS_INITIALIZER;
        ucp_proto_perf_node_t *perf_node;

        for (auto &f : factors) {
            perf_factors[f.first] = f.second;
        }

        perf_node = ucp_proto_perf_node_new_data("test", "");
        ASSERT_UCS_OK(ucp_proto_perf_add_funcs(perf.get(), start, end,
                                               perf_factors, perf_node, NULL));
    }

    static void add_func(const perf_ptr_t &perf, size_t start, size_t end,
                         ucp_proto_perf_factor_id_t factor_id,
                         ucs_linear_func_t func)
    {
        add_funcs(perf, start, end, {{factor_id, func}});
    }

    void add_func(size_t start, size_t end,
                  ucp_proto_perf_factor_id_t factor_id, ucs_linear_func_t func)
    {
        add_func(m_perf, start, end, factor_id, func);
    }

    static ucp_proto_perf_segment_t *
    find_lb(const perf_ptr_t &perf, size_t start)
    {
        return ucp_proto_perf_find_segment_lb(perf.get(), start);
    }

    static const ucp_proto_flat_perf_range_t *
    find_lb(const flat_perf_ptr_t &flat_perf, size_t start)
    {
        return ucp_proto_flat_perf_find_lb(flat_perf.get(), start);
    }

    void expect_empty_range(size_t start, size_t end) const
    {
        expect_perf_empty_range(m_perf, start, end);
        expect_perf_empty_range(m_sum_flat_perf, start, end);
        expect_perf_empty_range(m_envelope_flat_perf, start, end);
    }

    void expect_perf(size_t start, size_t end,
                     const perf_factors_map_t &factors) const
    {
        ASSERT_FALSE(ucp_proto_perf_is_empty(m_perf.get()));

        const ucp_proto_perf_segment_t *seg = find_lb(m_perf, start);
        ASSERT_NE(nullptr, seg) << "start=" << start;

        EXPECT_GE(start, ucp_proto_perf_segment_start(seg));
        EXPECT_LE(end, ucp_proto_perf_segment_end(seg));

        int factor_id = UCP_PROTO_PERF_FACTOR_LOCAL_CPU;
        for (; factor_id < UCP_PROTO_PERF_FACTOR_LAST; ++factor_id) {
            ucs_linear_func_t expected_func = UCS_LINEAR_FUNC_ZERO;
            auto entry                      = factors.find(factor_id);
            if (entry != std::end(factors)) {
                expected_func = entry->second;
            }

            auto segment_func = ucp_proto_perf_segment_func(
                    seg, (ucp_proto_perf_factor_id_t)factor_id);
            EXPECT_TRUE(
                    ucs_linear_func_is_equal(expected_func, segment_func, 1e-9))
                    << "start=" << start << " end=" << end
                    << " factor_id=" << factor_id
                    << " expected_func=" << expected_func
                    << " segment_func=" << segment_func;
        }

        expect_flat_perf(start, end, factors);
    }

    void make_flat_perf()
    {
        ucp_proto_flat_perf_t *envelope_perf, *sum_perf;

        ASSERT_NE(m_perf.get(), nullptr) << "Perf should be initialized";
        ASSERT_UCS_OK(ucp_proto_perf_envelope(m_perf.get(), 0, &envelope_perf));
        ASSERT_UCS_OK(ucp_proto_perf_sum(m_perf.get(), &sum_perf));

        m_envelope_flat_perf = make_flat_perf_ptr(envelope_perf);
        m_sum_flat_perf      = make_flat_perf_ptr(sum_perf);
    }

    static ucs_linear_func_t perf_func(double overhead_nsec, double bw_mbs)
    {
        return {overhead_nsec * 1e-9, 1.0 / (bw_mbs * UCS_MBYTE)};
    }

    void print_perf() const
    {
        UCS_TEST_MESSAGE << "perf:     " << m_perf.get();
        UCS_TEST_MESSAGE << "envelope: " << m_envelope_flat_perf.get();
        UCS_TEST_MESSAGE << "sum:      " << m_sum_flat_perf.get();
    }

    static perf_ptr_t make_perf_ptr(ucp_proto_perf_t *perf)
    {
        return {perf, ucp_proto_perf_destroy};
    }

private:
    static size_t get_start(ucp_proto_perf_segment_t *seg)
    {
        return ucp_proto_perf_segment_start(seg);
    }

    static size_t get_start(const ucp_proto_flat_perf_range_t *range)
    {
        return range->start;
    }

    template<typename PerfPtrType>
    void expect_perf_empty_range(const PerfPtrType &perf, size_t start,
                                 size_t end) const
    {
        ASSERT_NE(perf.get(), nullptr);
        auto *seg = find_lb(perf, start);

        EXPECT_TRUE((seg == nullptr) || (end < get_start(seg)))
                << "perf=" << perf.get() << " start=" << start
                << " end=" << end;
    }

    void expect_flat_range(const flat_perf_ptr_t &flat_perf, size_t start,
                           size_t end, ucs_linear_func_t exp_func) const
    {
        auto *range     = find_lb(flat_perf, start);
        size_t midpoint = start + (end - start) / 2;

        std::stringstream info;
        info << "expected=[" << start << ", " << end << ", " << exp_func
             << "] actual=[" << range->start << ", " << range->end << ", "
             << range->value << "]";

        EXPECT_NE(range, nullptr) << info.str();
        EXPECT_GE(start, range->start) << info.str();
        EXPECT_LE(end, range->end) << info.str();

        // Cannot compare functions directly since on big sizes (e.g. SIZE_MAX)
        // small latency difference can be overhelmed by floating point math
        // innacurracy after addition with huge BW*SIZE_MAX.
        for (size_t point : {start, midpoint, end}) {
            double expected_result = ucs_linear_func_apply(exp_func, point);
            double range_result = ucs_linear_func_apply(range->value, point);
            EXPECT_NEAR(expected_result, range_result, 10e-9) << info.str();
        }
    }

    void expect_envelope_flat_perf(size_t start, size_t end,
                                   const perf_factors_map_t &factors) const
    {
        ucp_proto_perf_envelope_t envelope = UCS_ARRAY_DYNAMIC_INITIALIZER;
        ucp_proto_perf_envelope_elem_t *envelope_elem;
        std::vector<ucs_linear_func_t> factors_vec;

        for (const auto &factor : factors) {
            if (factor.first == UCP_PROTO_PERF_FACTOR_LATENCY) {
                // Latency shouldn't be considered during envelope building
                factors_vec.emplace_back(UCS_LINEAR_FUNC_ZERO);
            } else {
                factors_vec.emplace_back(factor.second);
            }
        }
        ASSERT_FALSE(factors_vec.empty());

        ASSERT_UCS_OK(ucp_proto_perf_envelope_make(&factors_vec.front(),
                                                   factors_vec.size(), start,
                                                   end, 0, &envelope));

        ucs_array_for_each(envelope_elem, &envelope) {
            ucs_assert(envelope_elem != NULL); /* For coverity */
            expect_flat_range(m_envelope_flat_perf, start,
                              envelope_elem->max_length,
                              factors_vec[envelope_elem->index]);
            start = envelope_elem->max_length + 1;
        }

        ucs_array_cleanup_dynamic(&envelope);
    }

    void expect_sum_flat_perf(size_t start, size_t end,
                              const perf_factors_map_t &factors) const
    {
        ucs_linear_func_t expected_func = UCS_LINEAR_FUNC_ZERO;
        for (const auto &factor : factors) {
            ucs_linear_func_add_inplace(&expected_func, factor.second);
        }

        expect_flat_range(m_sum_flat_perf, start, end, expected_func);
    }

    void expect_flat_perf(size_t start, size_t end,
                          const perf_factors_map_t &factors) const
    {
        // Reduce testing range to `max_envelope_check_size` since precise
        // testing of big sizes is impossible due to floating point loss
        if (start > max_envelope_check_size) {
            return;
        }
        end = std::min(end, max_envelope_check_size);

        expect_envelope_flat_perf(start, end, factors);
        expect_sum_flat_perf(start, end, factors);
    }

    static flat_perf_ptr_t make_flat_perf_ptr(ucp_proto_flat_perf_t *flat_perf)
    {
        return {flat_perf, ucp_proto_flat_perf_destroy};
    }

protected:
    static const size_t            max_envelope_check_size;
    static const ucs_linear_func_t local_tl_func;
    static const ucs_linear_func_t remote_tl_func;
    static const ucs_linear_func_t local_cpu_func;
    flat_perf_ptr_t                m_envelope_flat_perf;
    flat_perf_ptr_t                m_sum_flat_perf;
    perf_ptr_t                     m_perf;
};

const ucs_linear_func_t test_proto_perf::local_tl_func  = perf_func(10, 1000);
const ucs_linear_func_t test_proto_perf::remote_tl_func = perf_func(20, 2000);
const ucs_linear_func_t test_proto_perf::local_cpu_func = perf_func(30, 3000);
const size_t test_proto_perf::max_envelope_check_size   = UCS_GBYTE;

UCS_TEST_F(test_proto_perf, empty)
{
    m_perf = create();

    make_flat_perf();
    print_perf();

    expect_empty_range(0, SIZE_MAX);

    ASSERT_TRUE(ucp_proto_perf_is_empty(m_perf.get()));
}

UCS_TEST_F(test_proto_perf, single_func)
{
    m_perf = create();
    add_func(1000, 1999, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);

    make_flat_perf();
    print_perf();

    expect_empty_range(0, 999);
    expect_perf(1000, 1999, {{UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_empty_range(2000, SIZE_MAX);
}

UCS_TEST_F(test_proto_perf, to_inf) {
    /*
     *  0    172                   SIZE_MAX
     *  |     |                       |
     *  |     +------ local_tl -------+
     *  |                             |
     *  |                             |
     *  +----------- local_cpu -------+
     */
    m_perf = create();
    add_func(172, SIZE_MAX, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);
    add_func(0, SIZE_MAX, UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func);

    make_flat_perf();
    print_perf();

    expect_perf(0, 171, {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func}});
    expect_perf(172, SIZE_MAX,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func},
                 {UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func}});
}

UCS_TEST_F(test_proto_perf, intersect_first)
{
    /*
     * 500   1000          1999    3000          3999  4999
     *  |     |              |      |              |    |
     *  +-----+-- local_tl --+      +- remote_tl --+    |
     *        |                                         |
     *        |                                         |
     *        +------ local_cpu ------------------------+
     */
    m_perf = create();
    add_func(500, 1999, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);
    add_func(3000, 3999, UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_func);
    add_func(1000, 4999, UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func);

    make_flat_perf();
    print_perf();

    expect_empty_range(0, 499);
    expect_perf(500, 999, {{UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_perf(1000, 1999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func},
                 {UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_perf(2000, 2999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func}});
    expect_perf(3000, 3999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func},
                 {UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_func}});
    expect_perf(4000, 4999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func}});
    expect_empty_range(5000, SIZE_MAX);
}

UCS_TEST_F(test_proto_perf, intersect_last)
{
    /*
     * 500   1000         1999    3000  3499    3999
     *  |     |             |      |      |       |
     *  |     +- local_tl +-+      +- remote_tl --+
     *  |                                  |
     *  |                                  |
     *  +----- local_cpu ------------------+
     */
    m_perf = create();
    add_func(1000, 1999, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);
    add_func(3000, 3999, UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_func);
    add_func(500, 3499, UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func);

    make_flat_perf();
    print_perf();

    expect_empty_range(0, 499);
    expect_perf(500, 999, {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func}});
    expect_perf(1000, 1999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func},
                 {UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_perf(2000, 2999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func}});
    expect_perf(3000, 3499,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func},
                 {UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_func}});
    expect_perf(3500, 3999,
                {{UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_func}});
    expect_empty_range(4000, SIZE_MAX);
}

UCS_TEST_F(test_proto_perf, intersect_middle)
{
    /*
     * 500   1000                  1999   2999
     *  |     |                      |     |
     *  +-----+------ local_tl ------+-----+
     *        |                      |
     *        |                      |
     *        +------ local_cpu -----+
     */
    m_perf = create();
    add_func(500, 2999, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);
    add_func(1000, 1999, UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func);

    make_flat_perf();
    print_perf();

    expect_empty_range(0, 499);
    expect_perf(500, 999, {{UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_perf(1000, 1999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func},
                 {UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_perf(2000, 2999, {{UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_empty_range(3000, SIZE_MAX);
}

UCS_TEST_F(test_proto_perf, agg2)
{
    /*
     * 500   1000                  1999   2999
     *  |     |                      |     |
     *  +-----+------ local_tl ------+-----+
     *        |                      |
     *        |                      |
     *        +------ local_cpu -----+
     */
    perf_ptr_t perf1 = create();
    add_func(perf1, 500, 2999, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);
    UCS_TEST_MESSAGE << perf1.get();

    perf_ptr_t perf2 = create();
    add_func(perf2, 1000, 1999, UCP_PROTO_PERF_FACTOR_LOCAL_CPU,
             local_cpu_func);
    UCS_TEST_MESSAGE << perf2.get();

    m_perf = aggregate({std::move(perf1), std::move(perf2)});

    make_flat_perf();
    print_perf();

    expect_empty_range(0, 999);
    expect_perf(1000, 1999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU, local_cpu_func},
                 {UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_empty_range(2000, SIZE_MAX);
}

UCS_TEST_F(test_proto_perf, agg3)
{
    /*
     * 500   1000  1200              1999       2999
     *  |     |      |                 |          |
     *  +-----+------+---1.local_tl ---+----------+
     *        |      |                 |          |
     *        |      |                 |          |
     *        +------+--2.local_cpu1 --+          |
     *               |                            |
     *               |                            |
     *               +--3.local_cpu2 -------------+
     *
     */
    perf_ptr_t perf1 = create();
    add_func(perf1, 500, 2999, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func);
    UCS_TEST_MESSAGE << perf1.get();

    perf_ptr_t perf2 = create();
    add_func(perf2, 1000, 1999, UCP_PROTO_PERF_FACTOR_LOCAL_CPU,
             local_cpu_func);
    UCS_TEST_MESSAGE << perf2.get();

    perf_ptr_t perf3 = create();
    add_func(perf3, 1200, 2999, UCP_PROTO_PERF_FACTOR_LOCAL_CPU,
             local_cpu_func);
    UCS_TEST_MESSAGE << perf3.get();

    m_perf = aggregate({std::move(perf1), std::move(perf2), std::move(perf3)});

    make_flat_perf();
    print_perf();

    expect_empty_range(0, 1199);
    expect_perf(1200, 1999,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_CPU,
                  ucs_linear_func_add(local_cpu_func, local_cpu_func)},
                 {UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_func}});
    expect_empty_range(2000, SIZE_MAX);
}

UCS_TEST_F(test_proto_perf, envelope_intersect) {
    size_t overhead_per_byte = 10;
    size_t fixed_overhead    = 1000;
    auto local_tl_factor     = ucs_linear_func_make(0, overhead_per_byte);
    auto remote_tl_factor    = ucs_linear_func_make(fixed_overhead, 0);

    /*
     * Case for testing intersection of two factors:
     *           //
     * envelope //
     *         //
     * _______//
     * -------+-----------------------------
     *       /                   REMOTE_TL
     *      /
     *     / LOCAL_TL
     */
    m_perf = create();
    add_func(0, SIZE_MAX, UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_factor);
    add_func(0, SIZE_MAX, UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_factor);

    make_flat_perf();
    print_perf();

    expect_perf(0, SIZE_MAX,
                {{UCP_PROTO_PERF_FACTOR_LOCAL_TL, local_tl_factor},
                 {UCP_PROTO_PERF_FACTOR_REMOTE_TL, remote_tl_factor}});

    // `fixed_overhead` should be divisible by `overhead_per_byte` to have
    // accurate intersection point
    ASSERT_GE(fixed_overhead, overhead_per_byte);
    ASSERT_EQ(fixed_overhead % overhead_per_byte, 0);
    auto intersection     = fixed_overhead / overhead_per_byte;
    auto *remote_tl_range = find_lb(m_envelope_flat_perf, intersection);
    auto *local_tl_range  = find_lb(m_envelope_flat_perf, intersection + 1);

    ASSERT_NE(remote_tl_range, nullptr);
    ASSERT_NE(local_tl_range, nullptr);

    ASSERT_TRUE(ucs_linear_func_is_equal(remote_tl_factor,
                                         remote_tl_range->value, 1e-9));
    ASSERT_TRUE(ucs_linear_func_is_equal(local_tl_factor,
                                         local_tl_range->value, 1e-9));
}

class test_proto_perf_random : public test_proto_perf {
protected:
    // Generate a random perf structure
    static perf_ptr_t generate_random_perf(unsigned max_segments);

private:
    // Generate a random ascending sequence of numbers, ending with SIZE_MAX
    static std::vector<size_t> generate_random_sequence(unsigned length);
};

std::vector<size_t>
test_proto_perf_random::generate_random_sequence(unsigned length)
{
    std::vector<size_t> sequence;
    size_t value = 0;
    std::generate_n(std::back_inserter(sequence), length, [&value]() {
        value += ucs::rand_range(10000) + 1;
        return value;
    });
    sequence.emplace_back(SIZE_MAX);
    return sequence;
}

test_proto_perf::perf_ptr_t
test_proto_perf_random::generate_random_perf(unsigned max_segments)
{
    perf_ptr_t perf = create();
    size_t start    = 0;
    auto points     = generate_random_sequence(max_segments);
    for (auto point : points) {
        if (ucs::rand_range(4) > 0) {
            size_t num_factors = ucs::rand_range(UCP_PROTO_PERF_FACTOR_LAST);
            perf_factors_map_t factors_map;
            for (int i = 0; i < num_factors; ++i) {
                auto factor_id   = ucs::rand_range(UCP_PROTO_PERF_FACTOR_LAST);
                /* Avoid setting 0 BW since it can cause INF estimated time */
                auto factor_func = perf_func(1.0 * ucs::rand_range(4),
                                             1000.0 * (ucs::rand_range(4) + 1));
                factors_map.emplace(factor_id, factor_func);
            }
            add_funcs(perf, start, point, factors_map);
        }
        start = point + 1;
    }
    return perf;
}

class test_proto_perf_remote : public test_proto_perf_random {
protected:
    static perf_ptr_t create_remote(perf_ptr_t perf)
    {
        ucp_proto_perf_t *remote_perf;
        ASSERT_UCS_OK(ucp_proto_perf_remote(perf.get(), &remote_perf));
        return test_proto_perf::make_perf_ptr(remote_perf);
    }
};

UCS_TEST_F(test_proto_perf_remote, compare_with_local) {
    using factor_id_t = ucp_proto_perf_factor_id_t;
    std::vector<std::pair<factor_id_t, factor_id_t>> convert_map = {
        {UCP_PROTO_PERF_FACTOR_LOCAL_CPU, UCP_PROTO_PERF_FACTOR_REMOTE_CPU},
        {UCP_PROTO_PERF_FACTOR_LOCAL_TL, UCP_PROTO_PERF_FACTOR_REMOTE_TL},
        {UCP_PROTO_PERF_FACTOR_LOCAL_MTYPE_COPY,
         UCP_PROTO_PERF_FACTOR_REMOTE_MTYPE_COPY},
        {UCP_PROTO_PERF_FACTOR_LATENCY, UCP_PROTO_PERF_FACTOR_LATENCY},
        {UCP_PROTO_PERF_FACTOR_REMOTE_MTYPE_COPY,
         UCP_PROTO_PERF_FACTOR_LOCAL_MTYPE_COPY},
        {UCP_PROTO_PERF_FACTOR_REMOTE_TL, UCP_PROTO_PERF_FACTOR_LOCAL_TL},
        {UCP_PROTO_PERF_FACTOR_REMOTE_CPU, UCP_PROTO_PERF_FACTOR_LOCAL_CPU},
    };
    m_perf                 = generate_random_perf(100);
    perf_ptr_t remote_perf = create_remote(m_perf);

    std::vector<const ucp_proto_perf_segment_t*> segments, remote_segments;
    const ucp_proto_perf_segment_t *seg, *rseg;
    size_t seg_start, seg_end;
    ucp_proto_perf_segment_foreach_range(seg, seg_start, seg_end, m_perf.get(),
                                         0, SIZE_MAX) {
        segments.emplace_back(seg);
    }
    ucp_proto_perf_segment_foreach_range(seg, seg_start, seg_end,
                                         remote_perf.get(), 0, SIZE_MAX) {
        remote_segments.emplace_back(seg);
    }

    ASSERT_EQ(segments.size(), remote_segments.size());
    for (size_t seg_idx = 0; seg_idx < segments.size(); ++seg_idx) {
        rseg = remote_segments[seg_idx];
        seg  = segments[seg_idx];
        for (const auto &convert_pair : convert_map) {
            auto func  = ucp_proto_perf_segment_func(seg, convert_pair.first);
            auto rfunc = ucp_proto_perf_segment_func(rseg, convert_pair.second);
            ASSERT_TRUE(ucs_linear_func_is_equal(func, rfunc, 1e-9));
        }
    }
}

class test_proto_perf_aggregate : public test_proto_perf_random {
protected:
    // Test aggregation of random collection of perf structures, by sampling
    // the result at specific points
    void test_random_funcs(unsigned num_perfs, unsigned num_segments);

private:
    // Collect points of sampling based on perf structure segments
    static std::vector<size_t> get_sample_points(const perf_ptr_t &perf);

    // Calculate the expected aggregation result at a given point. If the
    // expected result is undefined, return nullptr.
    std::unique_ptr<perf_factors_map_t>
    expected_aggregate_result(const std::vector<perf_ptr_t> &perfs,
                              size_t point);
};

std::vector<size_t>
test_proto_perf_aggregate::get_sample_points(const perf_ptr_t &perf)
{
    std::vector<size_t> points;

    auto seg = find_lb(perf, 0);
    while (seg != NULL) {
        auto start = ucp_proto_perf_segment_start(seg);
        auto end   = ucp_proto_perf_segment_end(seg);
        points.push_back(start);
        points.push_back(end);
        points.push_back((start + end) / 2);
        if (start > 0) {
            points.push_back(start - 1);
        }
        if (end == SIZE_MAX) {
            break;
        }

        points.push_back(end + 1);
        seg = find_lb(perf, end + 1);
    }

    return points;
}

std::unique_ptr<test_proto_perf::perf_factors_map_t>
test_proto_perf_aggregate::expected_aggregate_result(
        const std::vector<perf_ptr_t> &perfs, size_t point)
{
    perf_factors_map_t agg;
    for (const auto &perf : perfs) {
        ucp_proto_perf_segment_t *seg = find_lb(perf, point);
        if ((seg == NULL) || (point < ucp_proto_perf_segment_start(seg))) {
            return nullptr; // Point not found in one of the perf objects
        }

        for (int factor_id = 0; factor_id < UCP_PROTO_PERF_FACTOR_LAST;
             ++factor_id) {
            auto func = ucp_proto_perf_segment_func(
                    seg, (ucp_proto_perf_factor_id_t)factor_id);
            if (!ucs_linear_func_is_zero(func, UCP_PROTO_PERF_EPSILON)) {
                if (agg.find(factor_id) == agg.end()) {
                    agg[factor_id] = func;
                } else {
                    ucs_linear_func_add_inplace(&agg[factor_id], func);
                }
            }
        }
    }

    return std::unique_ptr<perf_factors_map_t>(
            new perf_factors_map_t(std::move(agg)));
}

void test_proto_perf_aggregate::test_random_funcs(unsigned num_perfs,
                                                  unsigned num_segments)
{
    std::vector<perf_ptr_t> perfs;
    std::generate_n(std::back_inserter(perfs), num_perfs,
                    [num_segments]() -> perf_ptr_t {
                        return generate_random_perf(num_segments);
                    });

    std::set<size_t> sample_points;
    for (const auto &perf : perfs) {
        auto perf_points = get_sample_points(perf);
        std::copy(perf_points.begin(), perf_points.end(),
                  std::inserter(sample_points, sample_points.begin()));
    }

    m_perf = aggregate(perfs);

    make_flat_perf();

    for (auto point : sample_points) {
        auto expected_result = expected_aggregate_result(perfs, point);
        if (expected_result) {
            expect_perf(point, point, *expected_result.get());
        } else {
            expect_empty_range(point, point);
        }
    }

    if (testing::Test::HasFailure()) {
        for (size_t i = 0; i < perfs.size(); ++i) {
            UCS_TEST_MESSAGE << "perf " << i << ": " << perfs[i].get();
        }
        UCS_TEST_MESSAGE << "result:";
        print_perf();
    }

    m_perf.reset();
}

UCS_TEST_F(test_proto_perf_aggregate, random)
{
    for (int iter = 0; (iter < (1000 / ucs::test_time_multiplier())) &&
                       !::testing::Test::HasFailure();
         ++iter) {
        test_random_funcs(10, 10);
    }
}
