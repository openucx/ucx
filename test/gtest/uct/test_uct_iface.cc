/**
 * Copyright (c) 2025-2026, NVIDIA CORPORATION. All rights reserved.
 *
 * See file LICENSE for terms.
 */

extern "C" {
#include <uct/api/uct.h>
}
#include "uct_test.h"

#include <climits>


class test_uct_iface : public uct_test {
protected:
    void init()
    {
        uct_test::init();
        m_entities.push_back(uct_test::create_entity(0));
    }

    entity &get_entity()
    {
        return *m_entities.front();
    }

    void test_is_reachable();

    /* cuda_ipc cannot open memory handles exported by the same process, so it
     * reports such peers as unreachable unless same process communication is
     * explicitly enabled. TCP reports same-host IPv6 addresses of a VRF with
     * disabled IPv6 as unreachable. */
    virtual bool expected_reachability() const
    {
        return !has_cuda_ipc() && !m_entities.at(0).tcp_vrf_drops_loopback();
    }
};

void test_uct_iface::test_is_reachable()
{
    const auto &iface_attr = get_entity().iface_attr();
    auto iface             = get_entity().iface();
    uct_iface_is_reachable_params_t params;
    ucs_status_t status;

    std::string dev_addr(ucs_max(iface_attr.device_addr_len, 4096), '\0');
    std::string iface_addr(ucs_max(iface_attr.iface_addr_len, 4096), '\0');

    char info_str[256];
    unsigned affinity;
    params.field_mask         = UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR |
                                UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR |
                                UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING |
                                UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING_LENGTH |
                                UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR_LENGTH |
                                UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR_LENGTH |
                                UCT_IFACE_IS_REACHABLE_FIELD_AFFINITY;
    params.info_string        = info_str;
    params.info_string_length = sizeof(info_str);
    params.device_addr        = (uct_device_addr_t*)&dev_addr[0];
    params.device_addr_length = iface_attr.device_addr_len;
    params.iface_addr         = (uct_iface_addr_t*)&iface_addr[0];
    params.iface_addr_length  = iface_attr.iface_addr_len;
    params.affinity           = &affinity;

    status = uct_iface_get_device_address(iface,
                                          (uct_device_addr_t*)&dev_addr[0]);
    ASSERT_UCS_OK(status);

    status = uct_iface_get_address(iface, (uct_iface_addr_t*)&iface_addr[0]);
    ASSERT_UCS_OK(status);

    affinity          = UINT_MAX;
    bool is_reachable = uct_iface_is_reachable_v2(iface, &params);
    EXPECT_EQ(expected_reachability(), is_reachable);
    if (!expected_reachability() && has_cuda_ipc()) {
        EXPECT_EQ(std::string("same process"), std::string(info_str));
    }

    /* Only IB based transports report an affinity, checked by the IB tests */
    if (!is_reachable || !(has_ib() || has_transport("gga_mlx5") ||
                           has_transport("rc_gda"))) {
        EXPECT_EQ(UINT_MAX, affinity);
    }

    // Allocate corrupted address buffers, make it larger than the correct
    // buffer size in case the corrupted data indicates a larger address length
    // Some random buffers could still be reachable, so we fail if too many of
    // them are reachable.
    params.device_addr_length = dev_addr.size();
    params.iface_addr_length  = iface_addr.size();
    bool found_unreachable    = false;
    for (int i = 0; i < 100; ++i) {
        std::generate(dev_addr.begin(), dev_addr.end(), ucs::rand);
        std::generate(iface_addr.begin(), iface_addr.end(), ucs::rand);

        // Corrupted device and iface address should not be reachable, and should
        // provide the reason in the info string, and leave the affinity
        affinity     = UINT_MAX;
        is_reachable = uct_iface_is_reachable_v2(iface, &params);
        if (!is_reachable) {
            EXPECT_EQ(UINT_MAX, affinity);
            if (i < 3) {
                // Print only first 3 info strings to not flood the output
                UCS_TEST_MESSAGE << info_str;
            }
            ASSERT_FALSE(std::string(info_str).empty());
            found_unreachable = true;
        }
    }

    EXPECT_TRUE(found_unreachable);
}

UCS_TEST_P(test_uct_iface, is_reachable)
{
    test_is_reachable();
}

UCT_INSTANTIATE_TEST_CASE(test_uct_iface)
_UCT_INSTANTIATE_TEST_CASE(test_uct_iface, rc_gda)

class test_uct_iface_same_process : public test_uct_iface {
protected:
    void init() override
    {
        modify_config("CUDA_IPC_ENABLE_SAME_PROCESS", "y");
        test_uct_iface::init();
    }

    bool expected_reachability() const override
    {
        return true;
    }
};

UCS_TEST_P(test_uct_iface_same_process, is_reachable)
{
    test_is_reachable();
}

_UCT_INSTANTIATE_TEST_CASE(test_uct_iface_same_process, cuda_ipc)
