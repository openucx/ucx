/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include "ucp_test.h"
#include "test_ucp_wireup.h"
#include <ucp/core/ucp_context.h>

extern "C" {
#include <ucp/wireup/address.h>
}

#include <numeric>
#include <vector>

class test_ucp_tl : public test_ucp_context {
protected:
    virtual void init()
    {
        test_base::init(); /* Skip entities creation, tests create their own */
    }

    void check_resources(unsigned num_devices)
    {
        ucp_unpacked_address_t unpacked_address;
        ucs_status_t status;
        size_t size;
        void *buffer;

        create_entity();

        /* One resource per self device */
        ucp_worker_h worker = sender().worker();
        EXPECT_EQ(num_devices, worker->context->num_tls);

        /* Pack the address directly: with UCP_FEATURE_WAKEUP, an endpoint
         * needs send completion events, which self does not have */
        const ucp_object_version_t addr_version =
                worker->context->config.ext.worker_addr_version;
        ASSERT_UCS_OK(ucp_address_pack(worker, NULL, &ucp_tl_bitmap_max,
                                       UCP_ADDRESS_PACK_FLAGS_ALL, addr_version,
                                       NULL, UINT_MAX, &size, &buffer));

        status = ucp_address_unpack(worker, buffer, UCP_ADDRESS_PACK_FLAGS_ALL,
                                    &unpacked_address);
        ucs_free(buffer);
        ASSERT_UCS_OK(status);

        /* One address entry per resource */
        EXPECT_EQ(worker->context->num_tls, unpacked_address.address_count);
        ucs_free(unpacked_address.address_list);
    }

    /* Remote device index of each unpacked address entry */
    std::vector<ucp_rsc_index_t> unpacked_dev_indices(ucp_worker_h worker)
    {
        std::vector<ucp_rsc_index_t> dev_indices;
        ucp_unpacked_address_t unpacked_address;
        const ucp_address_entry_t *ae;
        ucs_status_t status;
        size_t size;
        void *buffer;

        const ucp_object_version_t addr_version =
                worker->context->config.ext.worker_addr_version;
        status = ucp_address_pack(worker, NULL, &ucp_tl_bitmap_max,
                                  UCP_ADDRESS_PACK_FLAGS_ALL, addr_version,
                                  NULL, UINT_MAX, &size, &buffer);
        EXPECT_UCS_OK(status);
        if (status != UCS_OK) {
            return dev_indices;
        }

        status = ucp_address_unpack(worker, buffer, UCP_ADDRESS_PACK_FLAGS_ALL,
                                    &unpacked_address);
        ucs_free(buffer);
        EXPECT_UCS_OK(status);
        if (status != UCS_OK) {
            return dev_indices;
        }

        ucp_unpacked_address_for_each(ae, &unpacked_address) {
            dev_indices.push_back(ae->dev_index);
        }

        ucs_free(unpacked_address.address_list);
        return dev_indices;
    }
};

UCS_TEST_P(test_ucp_tl, check_ucp_tl, "SELF_NUM_DEVICES?=50")
{
    check_resources(50);
}

UCS_TEST_P(test_ucp_tl, check_ucp_tl_max)
{
    modify_config("SELF_NUM_DEVICES", ucs::to_string(UCP_MAX_RESOURCES),
                  SETENV_IF_NOT_EXIST);
    check_resources(UCP_MAX_RESOURCES);
}

/* Devices of the same MD sharing a dev_index, like TCP interfaces on the same
 * NIC, must be packed as separate devices to keep their own device address */
UCS_TEST_P(test_ucp_tl, pack_shared_dev_index, "SELF_NUM_DEVICES?=2")
{
    ucs_sys_bus_id_t bus_id = {0xffff, 0xab, 0, 0};
    ucs_sys_device_t sys_dev;

    create_entity();
    ucp_context_h context = sender().ucph();
    ASSERT_EQ(2u, context->num_tls);
    ASSERT_EQ(context->tl_rscs[0].md_index, context->tl_rscs[1].md_index);
    ASSERT_STRNE(context->tl_rscs[0].tl_rsc.dev_name,
                 context->tl_rscs[1].tl_rsc.dev_name);

    context->tl_rscs[1].dev_index = context->tl_rscs[0].dev_index;

    std::vector<ucp_rsc_index_t> dev_indices =
            unpacked_dev_indices(sender().worker());
    ASSERT_EQ(2ul, dev_indices.size());
    EXPECT_NE(dev_indices[0], dev_indices[1]);

    /* The remote side still counts devices with the same sys_dev as one */
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
    context->tl_rscs[0].tl_rsc.sys_device = sys_dev;
    context->tl_rscs[1].tl_rsc.sys_device = sys_dev;

    dev_indices = unpacked_dev_indices(sender().worker());
    ASSERT_EQ(2ul, dev_indices.size());
    EXPECT_EQ(dev_indices[0], dev_indices[1]);
}

UCS_TEST_P(test_ucp_tl, check_ucp_tl_exceeds_limit)
{
    ucp_context_h ucph;
    ucs_status_t status;

    modify_config("SELF_NUM_DEVICES", ucs::to_string(UCP_MAX_RESOURCES + 1),
                  SETENV_IF_NOT_EXIST);

    {
        const scoped_log_handler slh(hide_errors_logger);
        status = ucp_init(&get_variant_ctx_params(), m_ucp_config, &ucph);
    }

    EXPECT_EQ(UCS_ERR_EXCEEDS_LIMIT, status);
    if (status == UCS_OK) {
        ucp_cleanup(ucph);
    }
}

UCS_TEST_P(test_ucp_tl, fixed_dest_hint, "FIXED_DEST=auto")
{
    auto params           = GetParam();
    auto &ctx_params      = params.variant.ctx_params;
    const auto fixed_dest = [&]() {
        return create_entity(false, params)->ucph()->config.ext.fixed_dest;
    };

    ctx_params.perf_hints = UCS_PERF_HINT_FIXED_DEST;
    EXPECT_EQ(UCS_CONFIG_OFF, fixed_dest());

    ctx_params.field_mask |= UCP_PARAM_FIELD_PERF_HINTS;
    EXPECT_EQ(UCS_CONFIG_ON, fixed_dest());

    modify_config("FIXED_DEST", "n");
    EXPECT_EQ(UCS_CONFIG_OFF, fixed_dest());

    ctx_params.perf_hints = 0;
    modify_config("FIXED_DEST", "auto");
    EXPECT_EQ(UCS_CONFIG_OFF, fixed_dest());

    modify_config("FIXED_DEST", "y");
    EXPECT_EQ(UCS_CONFIG_ON, fixed_dest());
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_tl, self, "self");

class test_ucp_dc_latency : public test_ucp_tl {
};

UCS_TEST_P(test_ucp_dc_latency, fixed_dest, "FIXED_DEST=auto",
           "DC_MLX5_DCI_FULL_HANDSHAKE?=try")
{
    const char *key = "DC_MLX5_FULL_HANDSHAKE_LATENCY";
    auto params     = GetParam();
    bool has_fhs    = false;

    ASSERT_UCS_OK(ucp_config_modify(m_ucp_config, key, "0ns"));
    const auto baseline = create_entity()->worker();

    ASSERT_UCS_OK(ucp_config_modify(m_ucp_config, key, "1us"));
    const auto regular = create_entity()->worker();

    params.variant.ctx_params.field_mask |= UCP_PARAM_FIELD_PERF_HINTS;
    params.variant.ctx_params.perf_hints  = UCS_PERF_HINT_FIXED_DEST;
    const auto fixed = create_entity(false, params)->worker();

    ASSERT_EQ(baseline->num_ifaces, regular->num_ifaces);
    ASSERT_EQ(baseline->num_ifaces, fixed->num_ifaces);
    for (unsigned i = 0; i < baseline->num_ifaces; ++i) {
        const double base_latency    = baseline->ifaces[i]->attr.latency.c;
        const double regular_latency = regular->ifaces[i]->attr.latency.c;

        EXPECT_DOUBLE_EQ(base_latency, fixed->ifaces[i]->attr.latency.c);
        if (regular_latency != base_latency) {
            EXPECT_DOUBLE_EQ(base_latency + 1e-6, regular_latency);
            has_fhs = true;
        }
    }

    if (!has_fhs) {
        UCS_TEST_SKIP_R("No DC interface uses full handshake");
    }
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_dc_latency, dc_mlx5, "dc_mlx5")

class test_ucp_dc_selection : public test_ucp_tl {
protected:
    void init() override
    {
        test_ucp_tl::init();

        /* Detect full handshake without relying on the hint or lane choice. */
        const auto baseline = create_entity()->worker();

        if (!has_resource(sender(), "dc_mlx5")) {
            UCS_TEST_SKIP_R("No DC resource");
        }

        ASSERT_UCS_OK(ucp_config_modify(m_ucp_config,
                                        "DC_MLX5_FULL_HANDSHAKE_LATENCY",
                                        "140ns"));

        const auto worker = create_entity()->worker();

        ASSERT_EQ(baseline->num_ifaces, worker->num_ifaces);
        for (unsigned i = 0; i < worker->num_ifaces; ++i) {
            const auto iface = worker->ifaces[i];
            const auto &rsc  = worker->context->tl_rscs[iface->rsc_index];

            if ((strcmp(rsc.tl_rsc.tl_name, "dc_mlx5") == 0) &&
                (iface->attr.latency.c > baseline->ifaces[i]->attr.latency.c)) {
                modify_config("NET_DEVICES", rsc.tl_rsc.dev_name);
                return;
            }
        }

        UCS_TEST_SKIP_R("No DC interface uses full handshake");
    }

    void check_am_lane(const ucp_test_param &params, const char *expected)
    {
        m_entities.clear();
        auto &local = *create_entity(false, params);

        if (!has_resource(local, "rc_mlx5")) {
            UCS_TEST_SKIP_R("No RC on the full-handshake port");
        }

        unpacked_address remote(create_entity(false, params)->worker());
        ucp_ep_config_key_t key;

        remote.unpack(local.worker());
        select_lanes(local, remote.address, key);
        ASSERT_NE(UCP_NULL_LANE, key.am_lane);

        const auto index = key.lanes[key.am_lane].rsc_index;

        EXPECT_STREQ(expected, local.ucph()->tl_rscs[index].tl_rsc.tl_name);
    }
};

/* At 64 endpoints RC adds 64 ns and DC adds 60 ns before full handshake.
 * Address v1 preserves this difference without FP8 rounding. */
UCS_TEST_P(test_ucp_dc_selection, fixed_dest, "NUM_EPS=64", "NUM_PPN=32",
           "FIXED_DEST=n", "UNIFIED_MODE=n", "ADDRESS_VERSION=v1",
           "DC_MLX5_DCI_FULL_HANDSHAKE?=try",
           "DC_MLX5_FULL_HANDSHAKE_LATENCY?=0ns")
{
    auto params = GetParam();

    modify_config("FIXED_DEST", "auto");
    check_am_lane(params, "rc_mlx5");

    params.variant.ctx_params.field_mask |= UCP_PARAM_FIELD_PERF_HINTS;
    params.variant.ctx_params.perf_hints  = UCS_PERF_HINT_FIXED_DEST;
    check_am_lane(params, "dc_mlx5");

    modify_config("FIXED_DEST", "n");
    check_am_lane(params, "rc_mlx5");
}

UCP_INSTANTIATE_TEST_CASE_TLS(test_ucp_dc_selection, rc_dc, "rc_x,dc_x")

class test_ucp_tl_bitmap : public ucs::test {
protected:
    virtual void init()
    {
        UCS_STATIC_BITMAP_RESET_ALL(&m_tl_bitmap);
    }

    /* Indices visited by UCP_TL_BITMAP_FOR_EACH_BIT, which must end the
     * iteration at UCP_MAX_RESOURCES */
    std::vector<ucp_rsc_index_t> visited_bits() const
    {
        std::vector<ucp_rsc_index_t> bits;
        ucp_rsc_index_t rsc_index;

        UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &m_tl_bitmap) {
            bits.push_back(rsc_index);
        }

        EXPECT_EQ(UCP_MAX_RESOURCES, rsc_index);
        return bits;
    }

    ucp_tl_bitmap_t m_tl_bitmap;
};

UCS_TEST_F(test_ucp_tl_bitmap, min_max_values) {
    /* No bits are set in the min bitmap */
    EXPECT_TRUE(ucs_bitmap_bits_is_equal(
            UCS_STATIC_BITMAP_BITS_CARGS(&m_tl_bitmap),
            UCS_STATIC_BITMAP_BITS_CARGS(&ucp_tl_bitmap_min)));

    /* Exactly the valid resource indices are set in the max bitmap */
    for (unsigned rsc_index = 0; rsc_index < UCP_MAX_RESOURCES; ++rsc_index) {
        UCS_STATIC_BITMAP_SET(&m_tl_bitmap, rsc_index);
    }

    EXPECT_TRUE(ucs_bitmap_bits_is_equal(
            UCS_STATIC_BITMAP_BITS_CARGS(&m_tl_bitmap),
            UCS_STATIC_BITMAP_BITS_CARGS(&ucp_tl_bitmap_max)));
}

UCS_TEST_F(test_ucp_tl_bitmap, empty) {
    EXPECT_TRUE(visited_bits().empty());
}

UCS_TEST_F(test_ucp_tl_bitmap, set_bits) {
    /* Set bits at word boundaries and the last valid index */
    const std::vector<ucp_rsc_index_t> expected_visited_bits =
            {0, 63, 64, 128, UCP_MAX_RESOURCES - 1};

    for (auto rsc_index : expected_visited_bits) {
        UCS_STATIC_BITMAP_SET(&m_tl_bitmap, rsc_index);
    }

    EXPECT_EQ(expected_visited_bits, visited_bits());
}

UCS_TEST_F(test_ucp_tl_bitmap, max) {
    std::vector<ucp_rsc_index_t> expected_visited_bits(UCP_MAX_RESOURCES);

    /* Fill the expected_visited_bits vector with the valid resource indices
     * [0, 1, 2, ..., (UCP_MAX_RESOURCES - 1)] */
    std::iota(expected_visited_bits.begin(), expected_visited_bits.end(), 0);

    m_tl_bitmap = ucp_tl_bitmap_max;
    EXPECT_EQ(expected_visited_bits, visited_bits());
}

/* Bit UCP_MAX_RESOURCES exists only because the bitmap is rounded up to words */
UCS_TEST_F(test_ucp_tl_bitmap, rounding_bit) {
    UCS_STATIC_BITMAP_SET(&m_tl_bitmap, UCP_MAX_RESOURCES);
    EXPECT_TRUE(visited_bits().empty());
}
