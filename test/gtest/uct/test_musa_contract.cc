/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>

#include <ucs/sys/topo/base/topo.h>
#include <uct/musa/base/musa_base.h>

class test_musa_contract : public ucs::test {
};

UCS_TEST_F(test_musa_contract, device_mapping)
{
    const unsigned count = uct_musa_base_get_device_count();
    ucs_sys_device_t previous_sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;

    if (count == 0) {
        UCS_TEST_SKIP_R("no MUSA device");
    }

    for (unsigned i = 0; i < count; ++i) {
        const ucs_sys_device_t sys_dev = uct_musa_base_get_sys_dev(i);

        ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, sys_dev);
        EXPECT_EQ(UCS_TOPO_DEVICE_CLASS_ACC,
                  ucs_topo_sys_device_get_class(sys_dev));
        EXPECT_EQ("GPU" + std::to_string(i),
                  ucs_topo_sys_device_get_name(sys_dev));
        EXPECT_EQ(static_cast<int>(i),
                  uct_musa_base_get_device_by_sys_dev(sys_dev));

        if (previous_sys_dev != UCS_SYS_DEVICE_ID_UNKNOWN) {
            EXPECT_NE(previous_sys_dev, sys_dev);
        }
        previous_sys_dev = sys_dev;
    }
}

UCS_TEST_F(test_musa_contract, rejects_unknown_and_non_musa_devices)
{
    ucs_sys_device_t non_musa_sys_dev;
    ucs_sys_bus_id_t non_musa_bus_id;

    ASSERT_TRUE(ucs_topo_parse_bus_id("fffb:00:00.0", &non_musa_bus_id));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
            &non_musa_bus_id, 100, &non_musa_sys_dev));
    EXPECT_EQ(-1, uct_musa_base_get_device_by_sys_dev(non_musa_sys_dev));
    EXPECT_EQ(-1, uct_musa_base_get_device_by_sys_dev(
                         UCS_SYS_DEVICE_ID_UNKNOWN));
}

UCS_TEST_F(test_musa_contract, rejects_out_of_range_device)
{
    EXPECT_EQ(UCS_SYS_DEVICE_ID_UNKNOWN,
              uct_musa_base_get_sys_dev(uct_musa_base_get_device_count()));
}
