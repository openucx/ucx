/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>

#include <ucs/sys/topo/base/topo.h>
#include <uct/musa/base/musa_base.h>
#include <musa_runtime_api.h>

class test_musa_contract : public ucs::test {
};

UCS_TEST_F(test_musa_contract, parse_pci_bus_id_with_function)
{
    ucs_sys_bus_id_t bus_id;

    ASSERT_TRUE(uct_musa_parse_pci_bus_id("0000:3b:00.2", &bus_id));
    EXPECT_EQ(0, bus_id.domain);
    EXPECT_EQ(0x3b, bus_id.bus);
    EXPECT_EQ(0, bus_id.slot);
    EXPECT_EQ(2, bus_id.function);
}

UCS_TEST_F(test_musa_contract, reject_invalid_pci_bus_id)
{
    ucs_sys_bus_id_t bus_id;

    EXPECT_FALSE(uct_musa_parse_pci_bus_id("0000:3b:00", &bus_id));
    EXPECT_FALSE(uct_musa_parse_pci_bus_id("0000:3b:00.0.trailing", &bus_id));
    EXPECT_FALSE(uct_musa_parse_pci_bus_id("0000:3b:20.0", &bus_id));
    EXPECT_FALSE(uct_musa_parse_pci_bus_id("0000:3b:00.8", &bus_id));
}

UCS_TEST_F(test_musa_contract, pci_device_round_trip)
{
    unsigned count;
    if (uct_musa_base_get_device_count(&count) != UCS_OK) {
        UCS_TEST_SKIP_R("no MUSA device");
    }

    for (unsigned i = 0; i < count; ++i) {
        char bdf[32];
        ucs_sys_device_t expected, sys_dev;
        int device = -1;

        ASSERT_EQ(musaSuccess, musaDeviceGetPCIBusId(bdf, sizeof(bdf), i));
        ASSERT_UCS_OK(ucs_topo_find_device_by_bdf_name(bdf, &expected));
        ASSERT_UCS_OK(uct_musa_base_get_sys_dev(i, &sys_dev));
        EXPECT_EQ(expected, sys_dev);
        ASSERT_UCS_OK(uct_musa_base_get_device_by_sys_dev(sys_dev, &device));
        EXPECT_EQ(static_cast<int>(i), device);
        EXPECT_EQ("GPU" + std::to_string(i),
                  ucs_topo_sys_device_get_name(sys_dev));
    }
}

UCS_TEST_F(test_musa_contract, get_device_by_sys_dev_rejects_unknown)
{
    int device = -1;

    /* Devices whose bus id / topology lookup failed are stored as
     * UCS_SYS_DEVICE_ID_UNKNOWN, so the lookup must reject UNKNOWN explicitly
     * instead of returning an arbitrary such device. */
    EXPECT_NE(UCS_OK,
              uct_musa_base_get_device_by_sys_dev(UCS_SYS_DEVICE_ID_UNKNOWN,
                                                  &device));
}

UCS_TEST_F(test_musa_contract, lookup_device_by_sys_dev_rejects_unknown)
{
    /* Device 0 could not be mapped to a system device, as can happen when
     * its bus id / topology lookup fails. */
    const ucs_sys_device_t sys_devices[] = {UCS_SYS_DEVICE_ID_UNKNOWN, 10};
    int device = -1;

    EXPECT_EQ(UCS_ERR_NO_DEVICE,
              uct_musa_lookup_device_by_sys_dev(sys_devices, 2,
                                                UCS_SYS_DEVICE_ID_UNKNOWN,
                                                &device));
}

UCS_TEST_F(test_musa_contract, lookup_device_by_sys_dev_finds_mapped)
{
    const ucs_sys_device_t sys_devices[] = {UCS_SYS_DEVICE_ID_UNKNOWN, 10};
    int device = -1;

    ASSERT_UCS_OK(uct_musa_lookup_device_by_sys_dev(sys_devices, 2, 10,
                                                    &device));
    EXPECT_EQ(1, device);

    /* A sys_dev which does not belong to any device is not found. */
    EXPECT_EQ(UCS_ERR_NO_DEVICE,
              uct_musa_lookup_device_by_sys_dev(sys_devices, 2, 11, &device));
}
