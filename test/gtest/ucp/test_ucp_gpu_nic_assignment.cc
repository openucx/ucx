/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>
#include <ucp/core/ucp_gpu_nic_assignment.h>
#include <ucs/sys/compiler.h>

#include <cstring>
#include <string>
#include <vector>

class test_ucp_gpu_nic_assignment : public ucs::test {
public:
    test_ucp_gpu_nic_assignment() :
        m_groups(), m_assignment(), m_topo_state(nullptr)
    {
    }

    virtual void init()
    {
        ucs::test::init();
        m_topo_state = ucs_topo_extract_state();
        ASSERT_NE(nullptr, m_topo_state);
    }

    virtual void cleanup()
    {
        ucp_gpu_nic_assignment_release(&m_assignment);
        ucs_topo_release_groups(&m_groups);
        if (m_topo_state != nullptr) {
            ucs_topo_restore_state(m_topo_state);
        }
        ucs::test::cleanup();
    }

protected:
    struct topology_shape_t {
        size_t num_groups;
        size_t num_gpus_per_group;
        size_t num_nics_per_group;
        size_t num_gpu_devices;
        size_t num_nic_ports;

        size_t num_gpus() const noexcept
        {
            return num_groups * num_gpus_per_group;
        }

        size_t num_nics() const noexcept
        {
            return num_groups * num_nics_per_group;
        }

        size_t first_nic_port_sys_dev() const noexcept
        {
            return num_gpus() * num_gpu_devices;
        }

        size_t num_sys_devs() const noexcept
        {
            return first_nic_port_sys_dev() + (num_nics() * num_nic_ports);
        }
    };

    static ucs_sys_device_t gpu_sys_dev(const topology_shape_t &config,
                                        size_t gpu_idx,
                                        size_t gpu_device_idx) noexcept
    {
        return static_cast<ucs_sys_device_t>(
                (gpu_idx * config.num_gpu_devices) + gpu_device_idx);
    }

    static ucs_sys_device_t nic_port_sys_dev(const topology_shape_t &config,
                                             size_t nic_idx,
                                             size_t port_idx) noexcept
    {
        return static_cast<ucs_sys_device_t>(config.first_nic_port_sys_dev() +
                                             (nic_idx * config.num_nic_ports) +
                                             port_idx);
    }

    void build_groups(const topology_shape_t &config)
    {
        ucs_topo_group_t *group;
        ucs_topo_group_element_t *gpu;
        ucs_topo_group_element_t *nic;

        ucs_topo_release_groups(&m_groups);
        ucs_array_init_dynamic(&m_groups);

        for (size_t group_idx = 0; group_idx < config.num_groups; ++group_idx) {
            group = ucs_array_append(&m_groups,
                                     FAIL() << "Failed to append group");
            ucs_topo_init_group(group);

            for (size_t local_idx = 0; local_idx < config.num_gpus_per_group;
                 ++local_idx) {
                gpu = ucs_array_append(&group->gpus,
                                       FAIL() << "Failed to append GPU");
                std::memset(gpu, 0, sizeof(*gpu));
                const size_t gpu_idx = (group_idx * config.num_gpus_per_group) +
                                       local_idx;
                gpu->num_sys_devs    = config.num_gpu_devices;

                for (size_t gpu_device_idx = 0;
                     gpu_device_idx < config.num_gpu_devices;
                     ++gpu_device_idx) {
                    gpu->sys_devs[gpu_device_idx] = gpu_sys_dev(config, gpu_idx,
                                                                gpu_device_idx);
                }
            }

            for (size_t local_idx = 0; local_idx < config.num_nics_per_group;
                 ++local_idx) {
                nic = ucs_array_append(&group->nics,
                                       FAIL() << "Failed to append NIC");
                std::memset(nic, 0, sizeof(*nic));
                const size_t nic_idx = (group_idx * config.num_nics_per_group) +
                                       local_idx;
                nic->num_sys_devs    = config.num_nic_ports;

                for (size_t port_idx = 0; port_idx < config.num_nic_ports;
                     ++port_idx) {
                    nic->sys_devs[port_idx] = nic_port_sys_dev(config, nic_idx,
                                                               port_idx);
                }
            }
        }
    }

    /* A device on a PCI domain that the host does not have, registered with
     * a user value (like a GPU the process can use) or without one (like a
     * GPU hidden by CUDA_VISIBLE_DEVICES) */
    static ucs_sys_device_t register_device(uint8_t bus, uintptr_t user_value)
    {
        const ucs_sys_bus_id_t bus_id = {0xfffa, bus, 0x1f, 0};
        ucs_sys_device_t sys_dev      = UCS_SYS_DEVICE_ID_UNKNOWN;

        if (user_value == UCS_SYS_DEVICE_USER_VALUE_EMPTY) {
            ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
        } else {
            ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                    &bus_id, user_value, &sys_dev));
        }

        return sys_dev;
    }

    void build_group(const std::vector<ucs_sys_device_t> &gpus,
                     const std::vector<ucs_sys_device_t> &nics)
    {
        ucs_topo_group_element_t *element;
        ucs_topo_group_t *group;

        ucs_topo_release_groups(&m_groups);
        ucs_array_init_dynamic(&m_groups);
        group = ucs_array_append(&m_groups, FAIL() << "Failed to append group");
        ucs_topo_init_group(group);

        for (auto gpu : gpus) {
            element = ucs_array_append(&group->gpus,
                                       FAIL() << "Failed to append GPU");
            std::memset(element, 0, sizeof(*element));
            element->sys_devs[0]  = gpu;
            element->num_sys_devs = 1;
        }

        for (auto nic : nics) {
            element = ucs_array_append(&group->nics,
                                       FAIL() << "Failed to append NIC");
            std::memset(element, 0, sizeof(*element));
            element->sys_devs[0]  = nic;
            element->num_sys_devs = 1;
        }
    }

    size_t find_gpus_without_nics(std::string &gpus) const
    {
        UCS_STRING_BUFFER_ONSTACK(strb, 512);
        size_t num_gpus;

        num_gpus = ucp_gpu_nic_assignment_find_gpus_without_nics(&m_assignment,
                                                                 &m_groups,
                                                                 &strb);
        gpus     = ucs_string_buffer_cstr(&strb);
        return num_gpus;
    }

    void build_assignment(ucp_gpu_nic_assignment_mode_t mode)
    {
        ucs_status_t status;

        ucp_gpu_nic_assignment_release(&m_assignment);
        status = ucp_gpu_nic_assignment_build(&m_groups, mode, &m_assignment);
        ASSERT_UCS_OK(status);

        /* Unknown device lookup */
        EXPECT_EQ(nullptr,
                  ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                UCS_SYS_DEVICE_ID_UNKNOWN));
        /* Valid ungrouped or non-gpu device lookup */
        EXPECT_EQ(nullptr,
                  ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                UCS_SYS_DEVICE_ID_UNKNOWN - 1));
    }

    void check_gpu_device_aliases(const topology_shape_t &config)
    {
        for (size_t gpu_idx = 0; gpu_idx < config.num_gpus(); ++gpu_idx) {
            size_t gpu_device_idx = 0;
            const ucs_sys_device_bitmap_t *expected_bitmap =
                    ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                  gpu_sys_dev(config, gpu_idx,
                                                              gpu_device_idx));
            ASSERT_NE(nullptr, expected_bitmap);

            /* Devices under the same GPU share the exact assignment bitmap. */
            for (gpu_device_idx = 1; gpu_device_idx < config.num_gpu_devices;
                 ++gpu_device_idx) {
                const ucs_sys_device_bitmap_t *actual_bitmap =
                        ucp_gpu_nic_assignment_lookup(
                                &m_assignment,
                                gpu_sys_dev(config, gpu_idx, gpu_device_idx));
                EXPECT_EQ(expected_bitmap, actual_bitmap);
            }
        }
    }

    void check_nic_owners(const topology_shape_t &config,
                          const std::vector<size_t> &expected_owners)
    {
        /* Validate the expected owners vector. */
        ASSERT_EQ(config.num_nics(), expected_owners.size());
        for (size_t owner_idx = 0; owner_idx < expected_owners.size();
             ++owner_idx) {
            ASSERT_LT(expected_owners[owner_idx], config.num_gpus());
        }

        /* Expected number of assigned NIC ports per physical GPU. */
        std::vector<size_t> expected_port_counts(config.num_gpus(), 0);

        /* Verify that each NIC has exactly one expected physical GPU owner. */
        for (size_t nic_idx = 0; nic_idx < config.num_nics(); ++nic_idx) {
            const size_t expected_owner = expected_owners[nic_idx];
            size_t actual_owner         = config.num_gpus();

            expected_port_counts[expected_owner] += config.num_nic_ports;

            for (size_t gpu_idx = 0; gpu_idx < config.num_gpus(); ++gpu_idx) {
                const ucs_sys_device_bitmap_t *nic_sys_dev_bitmap =
                        ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                      gpu_sys_dev(config,
                                                                  gpu_idx, 0));
                ASSERT_NE(nullptr, nic_sys_dev_bitmap);

                size_t port_idx         = 0;
                const bool gpu_owns_nic = ucp_gpu_nic_bitmap_get(
                        nic_sys_dev_bitmap,
                        nic_port_sys_dev(config, nic_idx, port_idx));

                /* All ports of a NIC must have the same owner. */
                for (port_idx = 1; port_idx < config.num_nic_ports;
                     ++port_idx) {
                    EXPECT_EQ(gpu_owns_nic,
                              ucp_gpu_nic_bitmap_get(
                                      nic_sys_dev_bitmap,
                                      nic_port_sys_dev(config, nic_idx,
                                                       port_idx)));
                }

                if (gpu_owns_nic) {
                    EXPECT_EQ(config.num_gpus(), actual_owner);
                    actual_owner = gpu_idx;
                }

                EXPECT_EQ(gpu_idx == expected_owner, gpu_owns_nic);
                EXPECT_FALSE(ucp_gpu_nic_bitmap_get(nic_sys_dev_bitmap,
                                                    UCS_SYS_DEVICE_ID_UNKNOWN));
            }

            EXPECT_EQ(expected_owner, actual_owner);
        }

        /* Verify each GPU has the expected number of assigned ports. */
        for (size_t gpu_idx = 0; gpu_idx < config.num_gpus(); ++gpu_idx) {
            const ucs_sys_device_bitmap_t *nic_sys_dev_bitmap =
                    ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                  gpu_sys_dev(config, gpu_idx,
                                                              0));
            ASSERT_NE(nullptr, nic_sys_dev_bitmap);
            EXPECT_EQ(expected_port_counts[gpu_idx],
                      static_cast<size_t>(
                              UCS_STATIC_BITMAP_POPCOUNT(*nic_sys_dev_bitmap)));
        }
    }

    void check_nic_shared(const topology_shape_t &config)
    {
        /* Verify that each GPU owns all ports of every NIC in its group. */
        for (size_t group_idx = 0; group_idx < config.num_groups; ++group_idx) {
            const size_t first_nic_idx = group_idx * config.num_nics_per_group;
            const size_t end_nic_idx   = first_nic_idx +
                                         config.num_nics_per_group;

            for (size_t local_idx = 0; local_idx < config.num_gpus_per_group;
                 ++local_idx) {
                const size_t gpu_idx = (group_idx * config.num_gpus_per_group) +
                                       local_idx;
                const ucs_sys_device_bitmap_t *nic_sys_dev_bitmap =
                        ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                      gpu_sys_dev(config,
                                                                  gpu_idx, 0));
                ASSERT_NE(nullptr, nic_sys_dev_bitmap);

                for (size_t nic_idx = 0; nic_idx < config.num_nics();
                     ++nic_idx) {
                    const bool same_group = (nic_idx >= first_nic_idx) &&
                                            (nic_idx < end_nic_idx);

                    for (size_t port_idx = 0; port_idx < config.num_nic_ports;
                         ++port_idx) {
                        EXPECT_EQ(same_group,
                                  ucp_gpu_nic_bitmap_get(
                                          nic_sys_dev_bitmap,
                                          nic_port_sys_dev(config, nic_idx,
                                                           port_idx)));
                    }
                }

                EXPECT_EQ(config.num_nics_per_group * config.num_nic_ports,
                          static_cast<size_t>(UCS_STATIC_BITMAP_POPCOUNT(
                                  *nic_sys_dev_bitmap)));
            }
        }
    }

    void check_assignment(const topology_shape_t &config,
                          ucp_gpu_nic_assignment_mode_t mode,
                          const std::vector<size_t> &expected_owners)
    {
        ASSERT_NE(config.num_groups, 0);
        ASSERT_NE(config.num_nic_ports, 0);
        ASSERT_NE(config.num_gpu_devices, 0);

        ASSERT_LE(config.num_gpu_devices, UCS_TOPO_MAX_SYS_DEVS_PER_ELEMENT);
        ASSERT_LE(config.num_nic_ports, UCS_TOPO_MAX_SYS_DEVS_PER_ELEMENT);

        /* Leave (UCS_SYS_DEVICE_ID_UNKNOWN - 1) unmapped for the ungrouped lookup. */
        ASSERT_LE(config.num_sys_devs(), UCS_SYS_DEVICE_ID_COUNT - 1);

        build_groups(config);
        build_assignment(mode);

        if (config.num_gpus() == 0) {
            ASSERT_TRUE(expected_owners.empty());
            EXPECT_EQ(nullptr, m_assignment.nic_sys_dev_bitmaps);
            EXPECT_EQ(0ul, m_assignment.num_bitmaps);
        } else {
            check_gpu_device_aliases(config);
            if (mode == UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED) {
                ASSERT_TRUE(expected_owners.empty());
                check_nic_shared(config);
            } else {
                check_nic_owners(config, expected_owners);
            }
        }
    }

    void check_assignment(size_t num_groups, size_t num_gpus_per_group,
                          size_t num_nics_per_group,
                          ucp_gpu_nic_assignment_mode_t mode,
                          const std::vector<size_t> &expected_owners)
    {
        topology_shape_t config;

        config.num_groups         = num_groups;
        config.num_gpus_per_group = num_gpus_per_group;
        config.num_nics_per_group = num_nics_per_group;

        /* Each GPU may appear as two devices if MPS MLOPart is enabled. */
        for (size_t num_gpu_devices = 1; num_gpu_devices <= 2;
             ++num_gpu_devices) {
            /* Each NIC may appear as two ports if dual-port mode is enabled. */
            for (size_t num_nic_ports = 1; num_nic_ports <= 2;
                 ++num_nic_ports) {
                config.num_gpu_devices = num_gpu_devices;
                config.num_nic_ports   = num_nic_ports;
                check_assignment(config, mode, expected_owners);
            }
        }
    }

private:
    ucs_topo_groups_t m_groups;
    ucp_gpu_nic_assignment_t m_assignment;
    ucs_global_state_t *m_topo_state;
};

UCS_TEST_F(test_ucp_gpu_nic_assignment, no_nics) {
    check_assignment(2, 3, 0, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP, {});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, no_gpus) {
    check_assignment(2, 0, 3, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP, {});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, flip_divisible) {
    /* Number of NICs is divisible by the number of GPUs. */
    check_assignment(3, 2, 4, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                     {0, 1, 1, 0, /**/
                      2, 3, 3, 2, /**/
                      4, 5, 5, 4});
    check_assignment(2, 3, 6, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                     {0, 1, 2, 2, 1, 0, /**/
                      3, 4, 5, 5, 4, 3});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, flip_not_divisible) {
    check_assignment(2, 2, 5, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                     {0, 1, 1, 0, 0, /**/
                      2, 3, 3, 2, 2});
    check_assignment(2, 3, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                     {0, 1, /**/
                      3, 4});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, round_robin_divisible) {
    check_assignment(3, 2, 4, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, 0, 1, /**/
                      2, 3, 2, 3, /**/
                      4, 5, 4, 5});
    check_assignment(2, 3, 6, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, 2, 0, 1, 2, /**/
                      3, 4, 5, 3, 4, 5});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, round_robin_not_divisible) {
    check_assignment(2, 2, 5, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, 0, 1, 0, /**/
                      2, 3, 2, 3, 2});
    check_assignment(2, 3, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, /**/
                      3, 4});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, shared) {
    check_assignment(3, 2, 4, UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED, {});
    /* More GPUs than NICs. */
    check_assignment(2, 3, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED, {});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, gpus_without_nics) {
    const ucs_sys_device_t gpu0 = register_device(0xf0, 0);
    const ucs_sys_device_t gpu1 = register_device(0xf1, 1);
    const ucs_sys_device_t nic0 =
            register_device(0xf2, UCS_SYS_DEVICE_USER_VALUE_EMPTY);
    const ucs_sys_device_t nic1 =
            register_device(0xf3, UCS_SYS_DEVICE_USER_VALUE_EMPTY);
    std::string gpus;

    /* flip gives the only NIC to the first GPU */
    build_group({gpu0, gpu1}, {nic0});
    build_assignment(UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP);
    EXPECT_EQ(1u, find_gpus_without_nics(gpus));
    EXPECT_NE(std::string::npos, gpus.find(ucs_topo_sys_device_get_name(gpu1)))
            << gpus;
    EXPECT_EQ(std::string::npos, gpus.find(ucs_topo_sys_device_get_name(gpu0)))
            << gpus;

    build_group({gpu0, gpu1}, {nic0, nic1});
    build_assignment(UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP);
    EXPECT_EQ(0u, find_gpus_without_nics(gpus)) << gpus;

    /* shared leaves a GPU without NICs only in a group without NICs */
    build_group({gpu0, gpu1}, {nic0});
    build_assignment(UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED);
    EXPECT_EQ(0u, find_gpus_without_nics(gpus)) << gpus;

    build_group({gpu0, gpu1}, {});
    build_assignment(UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED);
    EXPECT_EQ(2u, find_gpus_without_nics(gpus)) << gpus;
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, hidden_gpus_without_nics) {
    const ucs_sys_device_t visible = register_device(0xf4, 2);
    const ucs_sys_device_t hidden =
            register_device(0xf5, UCS_SYS_DEVICE_USER_VALUE_EMPTY);
    const ucs_sys_device_t nic =
            register_device(0xf6, UCS_SYS_DEVICE_USER_VALUE_EMPTY);
    std::string gpus;

    build_group({visible, hidden}, {nic});
    build_assignment(UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP);
    EXPECT_EQ(0u, find_gpus_without_nics(gpus)) << gpus;

    build_group({hidden, visible}, {nic});
    build_assignment(UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP);
    EXPECT_EQ(1u, find_gpus_without_nics(gpus));
    EXPECT_NE(std::string::npos,
              gpus.find(ucs_topo_sys_device_get_name(visible)))
            << gpus;
}
