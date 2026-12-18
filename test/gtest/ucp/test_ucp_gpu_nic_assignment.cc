/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>
#include <ucp/core/ucp_gpu_nic_assignment.h>

#include <cstdint>
#include <cstring>
#include <vector>

/* Expected owner of a function that every GPU of its group owns */
static const size_t shared_owner = SIZE_MAX;

class test_ucp_gpu_nic_assignment : public ucs::test {
public:
    test_ucp_gpu_nic_assignment() : m_groups(), m_assignment()
    {
    }

    virtual void cleanup()
    {
        ucp_gpu_nic_assignment_release(&m_assignment);
        ucs_topo_release_groups(&m_groups);
        ucs::test::cleanup();
    }

protected:
    struct group_shape_t {
        size_t              num_gpus;
        /* Number of PCI functions of each NIC */
        std::vector<size_t> nic_functions;
    };

    /* Appends an element with num_sys_devs consecutive sys_devs */
    static void append_element(ucs_topo_group_element_array_t *elements,
                               size_t num_sys_devs, size_t &sys_dev)
    {
        ucs_topo_group_element_t *element = ucs_array_append(
                elements, FAIL() << "Failed to append element");

        ASSERT_LE(num_sys_devs, UCS_TOPO_MAX_SYS_DEVS_PER_ELEMENT);
        std::memset(element, 0, sizeof(*element));
        element->num_sys_devs = num_sys_devs;
        for (size_t i = 0; i < num_sys_devs; ++i) {
            element->sys_devs[i] = static_cast<ucs_sys_device_t>(sys_dev++);
        }
    }

    void build_groups(const std::vector<group_shape_t> &groups,
                      size_t num_gpu_devices)
    {
        size_t sys_dev = 0;
        ucs_topo_group_t *group;

        ucs_topo_release_groups(&m_groups);
        ucs_array_init_dynamic(&m_groups);

        for (const group_shape_t &group_shape : groups) {
            group = ucs_array_append(&m_groups,
                                     FAIL() << "Failed to append group");
            ucs_topo_init_group(group);

            for (size_t gpu_idx = 0; gpu_idx < group_shape.num_gpus;
                 ++gpu_idx) {
                append_element(&group->gpus, num_gpu_devices, sys_dev);
            }

            for (const size_t num_functions : group_shape.nic_functions) {
                append_element(&group->nics, num_functions, sys_dev);
            }
        }

        /* Leave (UCS_SYS_DEVICE_ID_UNKNOWN - 1) unmapped for the ungrouped lookup. */
        ASSERT_LE(sys_dev, UCS_SYS_DEVICE_ID_COUNT - 1);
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

    /* Check the functions assigned to each GPU. expected_owners has the global
     * index of the GPU that owns each function, in the order of the groups and
     * their NICs. shared_owner, or an empty expected_owners, means every GPU of
     * the function's group owns it. */
    void check_owners(const std::vector<size_t> &expected_owners) const
    {
        std::vector<const ucs_topo_group_element_t*> gpus;
        std::vector<ucs_sys_device_bitmap_t> expected_bitmaps;
        size_t function_idx = 0;
        const ucs_topo_group_t *group;
        const ucs_topo_group_element_t *element;
        const ucs_sys_device_t *sys_dev;

        ucs_array_for_each(group, &m_groups) {
            const size_t first_gpu_idx = gpus.size();

            ucs_array_for_each(element, &group->gpus) {
                gpus.push_back(element);
            }
            expected_bitmaps.resize(gpus.size());

            ucs_array_for_each(element, &group->nics) {
                ucs_carray_for_each(sys_dev, element->sys_devs,
                                    element->num_sys_devs) {
                    const size_t owner = expected_owners.empty() ?
                                                 shared_owner :
                                                 expected_owners.at(
                                                         function_idx);

                    if (owner != shared_owner) {
                        UCS_STATIC_BITMAP_SET(&expected_bitmaps.at(owner),
                                              *sys_dev);
                    } else {
                        for (size_t gpu_idx = first_gpu_idx;
                             gpu_idx < gpus.size(); ++gpu_idx) {
                            UCS_STATIC_BITMAP_SET(&expected_bitmaps[gpu_idx],
                                                  *sys_dev);
                        }
                    }

                    ++function_idx;
                }
            }
        }

        for (size_t gpu_idx = 0; gpu_idx < gpus.size(); ++gpu_idx) {
            const ucs_sys_device_bitmap_t *bitmap =
                    ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                  gpus[gpu_idx]->sys_devs[0]);
            ASSERT_NE(nullptr, bitmap) << "gpu " << gpu_idx;
            EXPECT_EQ(0, std::memcmp(bitmap, &expected_bitmaps[gpu_idx],
                                     sizeof(*bitmap)))
                    << "gpu " << gpu_idx;

            /* Devices under the same GPU share the exact assignment bitmap. */
            ucs_carray_for_each(sys_dev, gpus[gpu_idx]->sys_devs,
                                gpus[gpu_idx]->num_sys_devs) {
                EXPECT_EQ(bitmap, ucp_gpu_nic_assignment_lookup(&m_assignment,
                                                                *sys_dev));
            }
        }

        EXPECT_EQ(gpus.size(), m_assignment.num_bitmaps);
        EXPECT_EQ(gpus.empty(), m_assignment.nic_sys_dev_bitmaps == nullptr);
        if (!expected_owners.empty()) {
            EXPECT_EQ(expected_owners.size(), function_idx);
        }
    }

    /* Check the owner of each function of the groups */
    void check_groups_assignment(const std::vector<group_shape_t> &groups,
                                 ucp_gpu_nic_assignment_mode_t mode,
                                 const std::vector<size_t> &expected_owners)
    {
        /* Each GPU may appear as two devices if MPS MLOPart is enabled. */
        for (size_t num_gpu_devices = 1; num_gpu_devices <= 2;
             ++num_gpu_devices) {
            build_groups(groups, num_gpu_devices);
            build_assignment(mode);
            check_owners(expected_owners);
        }
    }

    /* Check the owner of each function of groups of the same shape, with
     * NICs of num_nic_functions functions */
    void check_function_assignment(size_t num_groups, size_t num_gpus_per_group,
                                   size_t num_nics_per_group,
                                   size_t num_nic_functions,
                                   ucp_gpu_nic_assignment_mode_t mode,
                                   const std::vector<size_t> &expected_owners)
    {
        const group_shape_t group = {num_gpus_per_group,
                                     std::vector<size_t>(num_nics_per_group,
                                                         num_nic_functions)};

        check_groups_assignment(std::vector<group_shape_t>(num_groups, group),
                                mode, expected_owners);
    }

    /* Check the owner of each NIC, which owns all functions of the NIC */
    void check_assignment(size_t num_groups, size_t num_gpus_per_group,
                          size_t num_nics_per_group,
                          ucp_gpu_nic_assignment_mode_t mode,
                          const std::vector<size_t> &expected_owners)
    {
        /* Each NIC may have two functions, e.g. a dual-function NIC. */
        for (size_t num_nic_functions = 1; num_nic_functions <= 2;
             ++num_nic_functions) {
            std::vector<size_t> expected_function_owners;

            for (auto owner : expected_owners) {
                expected_function_owners.insert(expected_function_owners.end(),
                                                num_nic_functions, owner);
            }

            check_function_assignment(num_groups, num_gpus_per_group,
                                      num_nics_per_group, num_nic_functions,
                                      mode, expected_function_owners);
        }
    }

private:
    ucs_topo_groups_t m_groups;
    ucp_gpu_nic_assignment_t m_assignment;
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
    /* As many NICs as GPUs: assign whole NICs, not functions */
    check_assignment(2, 2, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                     {0, 1, /**/
                      2, 3});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, flip_not_divisible) {
    check_assignment(2, 2, 5, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                     {0, 1, 1, 0, 0, /**/
                      2, 3, 3, 2, 2});
    /* Fewer NICs than GPUs: assign single functions */
    check_function_assignment(2, 3, 2, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                              {0, 1, 2, 2, /**/
                               3, 4, 5, 5});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, round_robin_divisible) {
    check_assignment(3, 2, 4, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, 0, 1, /**/
                      2, 3, 2, 3, /**/
                      4, 5, 4, 5});
    check_assignment(2, 3, 6, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, 2, 0, 1, 2, /**/
                      3, 4, 5, 3, 4, 5});
    /* As many NICs as GPUs: assign whole NICs, not functions */
    check_assignment(2, 2, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, /**/
                      2, 3});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, round_robin_not_divisible) {
    check_assignment(2, 2, 5, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                     {0, 1, 0, 1, 0, /**/
                      2, 3, 2, 3, 2});
    /* Fewer NICs than GPUs: assign single functions */
    check_function_assignment(2, 3, 2, 2,
                              UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                              {0, 1, 2, 0, /**/
                               3, 4, 5, 3});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, shared) {
    check_assignment(3, 2, 4, UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED, {});
    /* More GPUs than NICs. */
    check_assignment(2, 3, 2, UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED, {});
}

UCS_TEST_F(test_ucp_gpu_nic_assignment, mixed_group_units) {
    /* Each group chooses its own unit */
    const std::vector<group_shape_t> groups = {
            {2, {1, 1, 1}}, /* nic */
            {2, {2, 1}},    /* nic, NICs with different function counts */
            {2, {2}},       /* function */
            {3, {2, 1}},    /* function, NICs with different function counts */
            {3, {1, 1}},    /* shared: fewer functions than GPUs */
            {2, {1}}};      /* shared: one single-function NIC */

    check_groups_assignment(groups, UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,
                            {0, 1, 1, /**/
                             2, 2, 3, /**/
                             4, 5, /**/
                             6, 7, 8, /**/
                             shared_owner, shared_owner, /**/
                             shared_owner});
    check_groups_assignment(groups, UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,
                            {0, 1, 0, /**/
                             2, 2, 3, /**/
                             4, 5, /**/
                             6, 7, 8, /**/
                             shared_owner, shared_owner, /**/
                             shared_owner});
}
