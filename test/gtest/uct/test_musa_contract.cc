/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>

#include <ucs/sys/topo/base/topo.h>
#include <uct/musa/base/musa_base.h>

#include <unistd.h>

class test_musa_contract : public ucs::test {
};

UCS_TEST_F(test_musa_contract, rejects_foreign_device_with_user_value)
{
    ucs_sys_device_t non_musa_sys_dev;
    ucs_sys_bus_id_t non_musa_bus_id;

    if ((access("/sys/module/mtgpu", F_OK) != 0) ||
        (access("/dev/dri", F_OK) != 0)) {
        UCS_TEST_SKIP_R("MUSA driver or device path is unavailable");
    }

    if (uct_musa_base_get_sys_dev(0) == UCS_SYS_DEVICE_ID_UNKNOWN) {
        UCS_TEST_SKIP_R("no MUSA device");
    }

    ASSERT_TRUE(ucs_topo_parse_bus_id("fffb:00:00.0", &non_musa_bus_id));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
            &non_musa_bus_id, 100, &non_musa_sys_dev));
    EXPECT_EQ(-1, uct_musa_base_get_device_by_sys_dev(non_musa_sys_dev));
    EXPECT_EQ(-1, uct_musa_base_get_device_by_sys_dev(
                         UCS_SYS_DEVICE_ID_UNKNOWN));
}
