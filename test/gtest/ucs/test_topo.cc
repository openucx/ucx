/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#include <common/test.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <ftw.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

extern "C" {
#include <ucs/algorithm/qsort_r.h>
#include <ucs/memory/numa.h>
#include <ucs/sys/math.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/topo/base/topo_int.h>
}

static std::string get_sysfs_device_path(const std::string &bdf)
{
    std::string symlink = "/sys/bus/pci/devices/" + bdf;
    char resolved[PATH_MAX];
    if (realpath(symlink.c_str(), resolved)) {
        return std::string(resolved);
    } else {
        return ""; // Not found or invalid BDF
    }
}

// Find two PCI devices under different PCI root complexes
static bool
find_pci_devices_on_different_roots(std::string &bdf1, std::string &bdf2)
{
    static const std::string root_prefix = "/sys/devices/pci";
    std::string root1;
    struct dirent *entry;
    DIR *dir;

    dir = opendir("/sys/bus/pci/devices");
    if (dir == NULL) {
        return false;
    }

    while ((entry = readdir(dir)) != NULL) {
        auto path = get_sysfs_device_path(entry->d_name);
        if (path.compare(0, root_prefix.size(), root_prefix) != 0) {
            continue;
        }

        auto root = path.substr(0, path.find('/', root_prefix.size()));
        if (root1.empty()) {
            root1 = root;
            bdf1  = entry->d_name;
        } else if (root != root1) {
            bdf2 = entry->d_name;
            break;
        }
    }

    closedir(dir);
    return !bdf2.empty();
}

static ucs_status_t topo_test_distance_a(ucs_sys_device_t, ucs_sys_device_t,
                                         ucs_sys_dev_distance_t *distance)
{
    distance->latency   = 11e-9;
    distance->bandwidth = ucs_topo_default_distance.bandwidth;
    return UCS_OK;
}

static ucs_status_t topo_test_distance_b(ucs_sys_device_t, ucs_sys_device_t,
                                         ucs_sys_dev_distance_t *distance)
{
    distance->latency   = 22e-9;
    distance->bandwidth = ucs_topo_default_distance.bandwidth;
    return UCS_OK;
}

static void
topo_test_mem_dist(ucs_sys_device_t, ucs_sys_dev_distance_t *distance)
{
    *distance = ucs_topo_default_distance;
}

static void
topo_test_mem_dist_cpuset(ucs_sys_device_t, const ucs_cpu_set_t *,
                          ucs_sys_dev_distance_t *distance)
{
    *distance = ucs_topo_default_distance;
}

static int topo_test_sys_device_cmp(const void *elem1, const void *elem2,
                                    void *UCS_V_UNUSED arg)
{
    const auto sys_dev1 = *static_cast<const ucs_sys_device_t*>(elem1);
    const auto sys_dev2 = *static_cast<const ucs_sys_device_t*>(elem2);

    return ucs_topo_sys_device_cmp(sys_dev1, sys_dev2);
}

class test_topo : public ucs::test {
protected:
    std::vector<std::string> m_hcas, m_gpus, m_dmas;
    ucs_global_state_t *m_topo_state;

    ucs_sys_device_t
    register_device(const std::string &name, const std::string &bdf)
    {
        auto path = get_sysfs_device_path(bdf);
        return ucs_topo_get_sysfs_dev(name.c_str(), path.c_str(), 0);
    }

    // Register a device, abort the test if it cannot be registered
    ucs_sys_device_t
    register_device_checked(const std::string &name, const std::string &bdf)
    {
        auto sys_dev = register_device(name, bdf);
        if (sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
            UCS_TEST_ABORT("failed to register device " << name << " (" << bdf
                                                        << ")");
        }

        return sys_dev;
    }

    void read_pcie_devices();

    // Find a sibling DMA engine for a GPU
    void get_siblings(const std::string &hca_bdf, std::string &gpu_bdf,
                      std::string &dma_bdf)
    {
        std::string hca_path = get_sysfs_device_path(hca_bdf);
        for (const auto &gpu : m_gpus) {
            std::string gpu_path = get_sysfs_device_path(gpu);

            for (const auto &dma : m_dmas) {
                auto gpu_dev = register_device_checked("gpu0", gpu);

                ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(gpu_dev));

                auto hca_dev = register_device_checked("hca0", hca_bdf);

                auto dma_dev = register_device_checked("dma", dma);

                ASSERT_UCS_OK(
                        ucs_topo_sys_device_set_sys_dev_aux(hca_dev, dma_dev));
                bool is_sibling = ucs_topo_is_sibling(hca_dev, gpu_dev);

                ucs_topo_cleanup();
                ucs_topo_init();

                if (is_sibling) {
                    gpu_bdf = gpu;
                    dma_bdf = dma;
                    return;
                }
            }
        }
    }

    // Read the PCIe devices, skip the test if there are not enough of them
    void require_pcie_devices(size_t min_hcas)
    {
        read_pcie_devices();
        if ((m_hcas.size() < min_hcas) || m_gpus.empty() || m_dmas.empty()) {
            UCS_TEST_SKIP_R("Not enough HCA, GPU and DMA PCIe device");
        }
    }

    // MLOPart aliases: the same BDF with distinct user values. Appends mem_dev
    // and its (num_mems - 1) aliases to mems
    void register_mem_aliases(ucs_sys_device_t mem_dev, int num_mems,
                              std::vector<ucs_sys_device_t> &mems)
    {
        ucs_sys_bus_id_t bus_id;

        ASSERT_UCS_OK(ucs_topo_get_device_bus_id(mem_dev, &bus_id));
        mems.push_back(mem_dev);

        for (int i = 1; i < num_mems; ++i) {
            ucs_sys_device_t alias;
            ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(
                    &bus_id, i, &alias));
            ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, alias);
            mems.push_back(alias);
        }
    }

    // Register the first num_planes HCAs as the planes of a multiplane NIC
    void register_planes(int num_planes, std::vector<ucs_sys_device_t> &planes)
    {
        for (int i = 0; i < num_planes; ++i) {
            auto name = "plane" + std::to_string(i);
            planes.push_back(register_device_checked(name, m_hcas[i]));
        }
    }

    // Same as require_pcie_devices(), and find a GPU and a sibling DMA engine
    // for the first HCA, skip the test if there is none
    void get_siblings_or_skip(size_t min_hcas, std::string &gpu_bdf,
                              std::string &dma_bdf)
    {
        require_pcie_devices(min_hcas);
        get_siblings(m_hcas[0], gpu_bdf, dma_bdf);
        if (dma_bdf.empty()) {
            UCS_TEST_SKIP_R("No sibling DMA device found");
        }
    }

public:
    virtual void init()
    {
        ucs::test::init();
        m_topo_state = ucs_topo_extract_state();
    }

    virtual void cleanup()
    {
        ucs_topo_restore_state(m_topo_state);
        ucs::test::cleanup();
    }
};

UCS_TEST_F(test_topo, find_device_by_bus_id) {
    ucs_status_t status;
    ucs_sys_device_t dev1;
    ucs_sys_device_t dev2;
    ucs_sys_bus_id_t dummy_bus_id;
    ucs_sys_bus_id_t bus_id1;
    ucs_sys_bus_id_t bus_id2;

    dummy_bus_id.domain   = 0xffff;
    dummy_bus_id.bus      = 0xff;
    dummy_bus_id.slot     = 0xff;
    dummy_bus_id.function = 1;

    status = ucs_topo_find_device_by_bus_id(&dummy_bus_id, &dev1);
    ASSERT_UCS_OK(status);
    EXPECT_LE(dev1, UCS_SYS_DEVICE_ID_MAX);
    status = ucs_topo_sys_device_set_name(dev1, "test_bus_id_1", 10);
    ASSERT_UCS_OK(status);

    status = ucs_topo_get_device_bus_id(dev1, &bus_id1);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(bus_id1.domain, dummy_bus_id.domain);
    EXPECT_EQ(bus_id1.bus, dummy_bus_id.bus);
    EXPECT_EQ(bus_id1.slot, dummy_bus_id.slot);
    EXPECT_EQ(bus_id1.function, dummy_bus_id.function);

    dummy_bus_id.function = 2;

    status = ucs_topo_find_device_by_bus_id(&dummy_bus_id, &dev2);
    ASSERT_UCS_OK(status);
    EXPECT_EQ((unsigned)dev1 + 1, dev2);
    EXPECT_LE(dev2, UCS_SYS_DEVICE_ID_MAX);
    status = ucs_topo_sys_device_set_name(dev2, "test_bus_id_2", 10);
    ASSERT_UCS_OK(status);

    status = ucs_topo_get_device_bus_id(dev2, &bus_id2);
    ASSERT_UCS_OK(status);

    EXPECT_EQ(bus_id2.domain, dummy_bus_id.domain);
    EXPECT_EQ(bus_id2.bus, dummy_bus_id.bus);
    EXPECT_EQ(bus_id2.slot, dummy_bus_id.slot);
    EXPECT_EQ(bus_id2.function, dummy_bus_id.function);

    EXPECT_GE(ucs_topo_num_devices(), 2);
}

UCS_TEST_F(test_topo, sys_device_cmp) {
    static const uintptr_t user_value1 = 17;
    static const uintptr_t user_value2 = 42;
    const ucs_sys_bus_id_t bus_id1     = {0, 1, 2, 0};
    const ucs_sys_bus_id_t bus_id2     = {0, 2, 2, 0};
    ucs_sys_device_t dev1, dev1_alias1, dev1_alias2, dev2, dev2_alias1;

    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id1, &dev1));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id2, &dev2));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(&bus_id1,
                                                                user_value1,
                                                                &dev1_alias1));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(&bus_id1,
                                                                user_value2,
                                                                &dev1_alias2));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(&bus_id2,
                                                                user_value1,
                                                                &dev2_alias1));

    /* Identical devices compare equal; BDF is the primary key. */
    EXPECT_EQ(0, ucs_topo_sys_device_cmp(dev1, dev1));
    EXPECT_LT(ucs_topo_sys_device_cmp(dev1, dev2), 0);
    EXPECT_GT(ucs_topo_sys_device_cmp(dev2, dev1), 0);
    EXPECT_LT(ucs_topo_sys_device_cmp(dev1_alias2, dev2_alias1), 0);
    EXPECT_GT(ucs_topo_sys_device_cmp(dev2_alias1, dev1_alias2), 0);

    /* User value breaks BDF ties; the empty value sorts last. */
    EXPECT_LT(ucs_topo_sys_device_cmp(dev1_alias1, dev1_alias2), 0);
    EXPECT_GT(ucs_topo_sys_device_cmp(dev1_alias2, dev1_alias1), 0);
    EXPECT_LT(ucs_topo_sys_device_cmp(dev1_alias2, dev1), 0);
    EXPECT_LT(ucs_topo_sys_device_cmp(dev2_alias1, dev2), 0);

    /* Validate sorting order. */
    std::vector<ucs_sys_device_t> sys_devs = {dev2, dev1, dev2_alias1,
                                              dev1_alias2, dev1_alias1};

    ucs_qsort_r(sys_devs.data(), sys_devs.size(), sizeof(sys_devs[0]),
                topo_test_sys_device_cmp, NULL);

    const std::vector<ucs_sys_device_t> expected = {dev1_alias1, dev1_alias2,
                                                    dev1, dev2_alias1, dev2};
    EXPECT_EQ(expected, sys_devs);
}

UCS_TEST_F(test_topo, pci_id_equal) {
    const ucs_sys_pci_id_t pci_id0 = {0x15b3, 0x101b};
    const ucs_sys_pci_id_t pci_id1 = {0x15b3, 0x101b};
    const ucs_sys_pci_id_t pci_id2 = {0xabcd, 0x101b};
    const ucs_sys_pci_id_t pci_id3 = {0x15b3, 0xabcd};
    const ucs_sys_pci_id_t pci_id4 = {0xdead, 0xbeef};

    EXPECT_TRUE(ucs_topo_pci_id_equal(&pci_id0, &pci_id0));
    EXPECT_TRUE(ucs_topo_pci_id_equal(&pci_id0, &pci_id1));
    EXPECT_FALSE(ucs_topo_pci_id_equal(&pci_id0, &pci_id2));
    EXPECT_FALSE(ucs_topo_pci_id_equal(&pci_id0, &pci_id3));
    EXPECT_FALSE(ucs_topo_pci_id_equal(&pci_id0, &pci_id4));
}

UCS_TEST_F(test_topo, pci_id) {
    static const char *pci_devices_path = "/sys/bus/pci/devices";
    long expected_pf_vendor             = UCS_SYS_PCI_ID_VALUE_UNDEFINED;
    long expected_pf_device             = UCS_SYS_PCI_ID_VALUE_UNDEFINED;
    std::string bdf, pf_path;
    long expected_vendor, expected_device;
    ucs_sys_device_t sys_dev;
    ucs_sys_pci_id_t pci_id;
    struct dirent *entry;
    DIR *dir;

    dir = opendir(pci_devices_path);
    if (dir == NULL) {
        UCS_TEST_SKIP_R("PCI devices sysfs directory is unavailable");
    }

    /* Find a device with a valid vendor and device ID.
     * Prefer a VF, so that the PCI identifiers of its PF are checked too. */
    while ((entry = readdir(dir)) != NULL) {
        const std::string sysfs_path = std::string(pci_devices_path) + "/" +
                                       entry->d_name;
        long vendor, device;

        if ((ucs_read_file_number(&vendor, 1, "%s/vendor",
                                  sysfs_path.c_str()) != UCS_OK) ||
            (ucs_read_file_number(&device, 1, "%s/device",
                                  sysfs_path.c_str()) != UCS_OK)) {
            continue;
        }

        const bool is_vf = access((sysfs_path + "/physfn").c_str(), F_OK) == 0;
        if (bdf.empty() || is_vf) {
            bdf             = entry->d_name;
            expected_vendor = vendor;
            expected_device = device;
        }

        if (is_vf) {
            break;
        }
    }

    closedir(dir);
    if (bdf.empty()) {
        UCS_TEST_SKIP_R("No PCI device with vendor and device IDs found");
    }

    sys_dev = register_device_checked("pci_device", bdf);
    pci_id = ucs_topo_sys_device_get_pci_id(sys_dev);
    EXPECT_EQ(expected_vendor, pci_id.vendor);
    EXPECT_EQ(expected_device, pci_id.device);

    /* A VF also has the PCI identifiers of its PF, and a PF has none */
    pf_path = std::string(pci_devices_path) + "/" + bdf + "/physfn";
    if (access(pf_path.c_str(), F_OK) == 0) {
        ASSERT_UCS_OK(ucs_read_file_number(&expected_pf_vendor, 1, "%s/vendor",
                                           pf_path.c_str()));
        ASSERT_UCS_OK(ucs_read_file_number(&expected_pf_device, 1, "%s/device",
                                           pf_path.c_str()));
    }

    pci_id = ucs_topo_sys_device_get_pf_pci_id(sys_dev);
    EXPECT_EQ(expected_pf_vendor, pci_id.vendor);
    EXPECT_EQ(expected_pf_device, pci_id.device);
}

UCS_TEST_F(test_topo, pci_id_nonexistent_bdf) {
    static const char *bdf = "ffff:ff:ff.1";
    ucs_sys_device_t sys_dev;
    ucs_sys_pci_id_t pci_id;

    /* NOTE: Nonexistent BDF is still registered as a sys_dev */
    ASSERT_UCS_OK(ucs_topo_find_device_by_bdf_name(bdf, &sys_dev));
    ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, sys_dev);

    pci_id = ucs_topo_sys_device_get_pci_id(sys_dev);
    EXPECT_EQ(UCS_SYS_PCI_ID_VALUE_UNDEFINED, pci_id.vendor);
    EXPECT_EQ(UCS_SYS_PCI_ID_VALUE_UNDEFINED, pci_id.device);
}

UCS_TEST_F(test_topo, pci_id_unknown_sys_dev) {
    const ucs_sys_pci_id_t pci_id = ucs_topo_sys_device_get_pci_id(
            UCS_SYS_DEVICE_ID_UNKNOWN);

    EXPECT_EQ(UCS_SYS_PCI_ID_VALUE_UNDEFINED, pci_id.vendor);
    EXPECT_EQ(UCS_SYS_PCI_ID_VALUE_UNDEFINED, pci_id.device);
}

UCS_TEST_F(test_topo, pci_id_invalid_sys_dev) {
    const unsigned num_devices = ucs_topo_num_devices();

    ASSERT_LT(num_devices, UCS_SYS_DEVICE_ID_UNKNOWN);
    const ucs_sys_pci_id_t pci_id = ucs_topo_sys_device_get_pci_id(
            static_cast<ucs_sys_device_t>(num_devices));
    EXPECT_EQ(UCS_SYS_PCI_ID_VALUE_UNDEFINED, pci_id.vendor);
    EXPECT_EQ(UCS_SYS_PCI_ID_VALUE_UNDEFINED, pci_id.device);
}

UCS_TEST_F(test_topo, device_flags) {
    const unsigned num_devices = ucs_topo_num_devices();
    ucs_sys_device_t sys_dev, other_sys_dev;
    ucs_sys_bus_id_t bus_id;

    bus_id.domain   = 0xf1a6;
    bus_id.bus      = 0x01;
    bus_id.slot     = 0x1f;
    bus_id.function = 0;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
    bus_id.function = 1;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &other_sys_dev));

    EXPECT_EQ(0u, ucs_topo_sys_device_get_flags(sys_dev));

    ASSERT_UCS_OK(
            ucs_topo_sys_device_add_flags(sys_dev, UCS_TOPO_DEVICE_FLAG_DPU));
    EXPECT_EQ(static_cast<unsigned>(UCS_TOPO_DEVICE_FLAG_DPU),
              ucs_topo_sys_device_get_flags(sys_dev));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_flags(other_sys_dev));

    /* Adding no flags keeps the existing ones */
    ASSERT_UCS_OK(ucs_topo_sys_device_add_flags(sys_dev, 0));
    EXPECT_EQ(static_cast<unsigned>(UCS_TOPO_DEVICE_FLAG_DPU),
              ucs_topo_sys_device_get_flags(sys_dev));

    ASSERT_LT(num_devices + 2, UCS_SYS_DEVICE_ID_UNKNOWN);
    const auto invalid_sys_dev = static_cast<ucs_sys_device_t>(num_devices + 2);

    EXPECT_EQ(0u, ucs_topo_sys_device_get_flags(UCS_SYS_DEVICE_ID_UNKNOWN));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_flags(invalid_sys_dev));

    {
        const scoped_log_handler slh(hide_errors_logger);

        EXPECT_EQ(UCS_ERR_INVALID_PARAM,
                  ucs_topo_sys_device_add_flags(UCS_SYS_DEVICE_ID_UNKNOWN,
                                                UCS_TOPO_DEVICE_FLAG_DPU));
        EXPECT_EQ(UCS_ERR_INVALID_PARAM,
                  ucs_topo_sys_device_add_flags(invalid_sys_dev,
                                                UCS_TOPO_DEVICE_FLAG_DPU));
    }
}

UCS_TEST_F(test_topo, device_class) {
    const unsigned num_devices = ucs_topo_num_devices();
    ucs_sys_device_t sys_dev, other_sys_dev;
    ucs_sys_bus_id_t bus_id;

    bus_id.domain   = 0xc1a5;
    bus_id.bus      = 0x01;
    bus_id.slot     = 0x1f;
    bus_id.function = 0;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));
    bus_id.function = 1;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &other_sys_dev));

    EXPECT_EQ(UCS_TOPO_DEVICE_CLASS_UNKNOWN,
              ucs_topo_sys_device_get_class(sys_dev));

    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(sys_dev, UCS_TOPO_DEVICE_CLASS_ACC));
    EXPECT_EQ(UCS_TOPO_DEVICE_CLASS_ACC,
              ucs_topo_sys_device_get_class(sys_dev));
    EXPECT_EQ(UCS_TOPO_DEVICE_CLASS_UNKNOWN,
              ucs_topo_sys_device_get_class(other_sys_dev));

    ASSERT_LT(num_devices + 2, UCS_SYS_DEVICE_ID_UNKNOWN);
    const auto invalid_sys_dev = static_cast<ucs_sys_device_t>(num_devices + 2);

    EXPECT_EQ(UCS_TOPO_DEVICE_CLASS_UNKNOWN,
              ucs_topo_sys_device_get_class(UCS_SYS_DEVICE_ID_UNKNOWN));
    EXPECT_EQ(UCS_TOPO_DEVICE_CLASS_UNKNOWN,
              ucs_topo_sys_device_get_class(invalid_sys_dev));
}

UCS_TEST_F(test_topo, find_device_by_bus_id_and_user_value) {
    static const uintptr_t user_value1 = 17;
    static const uintptr_t user_value2 = 42;
    ucs_global_state_t *state;
    ucs_sys_device_t dev1, dev2, dev1_again, dev2_again;
    ucs_sys_device_t bdf_dev, bdf_dev_again;
    ucs_sys_bus_id_t dummy_bus_id;
    ucs_sys_bus_id_t bus_id1;
    ucs_sys_bus_id_t bus_id2;
    ucs_sys_dev_distance_t distance;
    ucs_status_t status;

    dummy_bus_id.domain   = 0x0001;
    dummy_bus_id.bus      = 0x23;
    dummy_bus_id.slot     = 0x04;
    dummy_bus_id.function = 0;

    status = ucs_topo_find_device_by_bus_id_and_user_value(&dummy_bus_id,
                                                           user_value1, &dev1);
    ASSERT_UCS_OK(status);
    EXPECT_LE(dev1, UCS_SYS_DEVICE_ID_MAX);

    status = ucs_topo_find_device_by_bus_id_and_user_value(&dummy_bus_id,
                                                           user_value1,
                                                           &dev1_again);
    ASSERT_UCS_OK(status);
    EXPECT_EQ(dev1, dev1_again);

    status = ucs_topo_find_device_by_bus_id_and_user_value(&dummy_bus_id,
                                                           user_value2, &dev2);
    ASSERT_UCS_OK(status);
    EXPECT_NE(dev1, dev2);

    status = ucs_topo_find_device_by_bus_id(&dummy_bus_id, &bdf_dev);
    ASSERT_UCS_OK(status);
    EXPECT_NE(dev1, bdf_dev);
    EXPECT_NE(dev2, bdf_dev);

    EXPECT_EQ(user_value1, ucs_topo_sys_device_get_user_value(dev1));
    EXPECT_EQ(user_value2, ucs_topo_sys_device_get_user_value(dev2));
    EXPECT_EQ(UCS_SYS_DEVICE_USER_VALUE_EMPTY,
              ucs_topo_sys_device_get_user_value(bdf_dev));

    status = ucs_topo_get_device_bus_id(dev1, &bus_id1);
    ASSERT_UCS_OK(status);
    status = ucs_topo_get_device_bus_id(dev2, &bus_id2);
    ASSERT_UCS_OK(status);
    EXPECT_EQ(bus_id1.domain, bus_id2.domain);
    EXPECT_EQ(bus_id1.bus, bus_id2.bus);
    EXPECT_EQ(bus_id1.slot, bus_id2.slot);
    EXPECT_EQ(bus_id1.function, bus_id2.function);

    status = ucs_topo_get_distance(dev1, dev2, &distance);
    ASSERT_UCS_OK(status);
    EXPECT_NEAR(distance.latency, 0.0, 1e-9);

    state = ucs_topo_extract_state();
    ASSERT_TRUE(state != NULL);
    ucs_topo_restore_state(state);

    status = ucs_topo_find_device_by_bus_id(&dummy_bus_id, &bdf_dev_again);
    ASSERT_UCS_OK(status);
    EXPECT_EQ(bdf_dev, bdf_dev_again);
    EXPECT_NE(dev1, bdf_dev_again);
    EXPECT_NE(dev2, bdf_dev_again);

    status = ucs_topo_find_device_by_bus_id_and_user_value(&dummy_bus_id,
                                                           user_value1,
                                                           &dev1_again);
    ASSERT_UCS_OK(status);
    EXPECT_EQ(dev1, dev1_again);

    status = ucs_topo_find_device_by_bus_id_and_user_value(&dummy_bus_id,
                                                           user_value2,
                                                           &dev2_again);
    ASSERT_UCS_OK(status);
    EXPECT_EQ(dev2, dev2_again);

    {
        scoped_log_handler slh(hide_errors_logger);

        status = ucs_topo_find_device_by_bus_id_and_user_value(
                &dummy_bus_id, UCS_SYS_DEVICE_USER_VALUE_EMPTY, &dev2_again);
        EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
    }
}

UCS_TEST_F(test_topo, get_distance) {
    ucs_status_t status;
    ucs_sys_dev_distance_t distance;

    status = ucs_topo_get_distance(UCS_SYS_DEVICE_ID_UNKNOWN,
                                   UCS_SYS_DEVICE_ID_UNKNOWN, &distance);
    ASSERT_EQ(UCS_OK, status);
    EXPECT_NEAR(distance.latency, 0.0, 1e-9);

    char buf[128];
    UCS_TEST_MESSAGE << "distance: "
                     << ucs_topo_distance_str(&distance, buf, sizeof(buf));
}

UCS_TEST_F(test_topo, get_distance_invalid_sys_dev) {
    ucs_sys_dev_distance_t distance;
    ucs_sys_device_t sys_dev;
    ucs_sys_bus_id_t bus_id;

    bus_id.domain   = 0xf1a8;
    bus_id.bus      = 0x03;
    bus_id.slot     = 0x1d;
    bus_id.function = 0;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));

    const unsigned num_devices = ucs_topo_num_devices();
    ASSERT_LT(num_devices, UCS_SYS_DEVICE_ID_UNKNOWN);
    const auto invalid_sys_dev = static_cast<ucs_sys_device_t>(num_devices);

    ASSERT_UCS_OK(ucs_topo_get_distance(sys_dev, invalid_sys_dev, &distance));
    EXPECT_EQ(ucs_topo_default_distance.latency, distance.latency);
    EXPECT_EQ(ucs_topo_default_distance.bandwidth, distance.bandwidth);

    ASSERT_UCS_OK(ucs_topo_get_distance(invalid_sys_dev, sys_dev, &distance));
    EXPECT_EQ(ucs_topo_default_distance.latency, distance.latency);
    EXPECT_EQ(ucs_topo_default_distance.bandwidth, distance.bandwidth);
}

UCS_TEST_F(test_topo, get_distance_no_sysfs_entry) {
    ucs_sys_device_t sys_dev1, sys_dev2;
    ucs_sys_dev_distance_t distance;
    ucs_sys_bus_id_t bus_id;

    /* Fake bus ids have no sysfs entry, so the sysfs path lookup fails */
    bus_id.domain   = 0xf1a7;
    bus_id.bus      = 0x02;
    bus_id.slot     = 0x1e;
    bus_id.function = 0;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev1));
    bus_id.function = 1;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev2));

    const ucs::scoped_log_level enable_debug(UCS_LOG_LEVEL_DEBUG);
    ASSERT_UCS_OK(ucs_topo_get_distance(sys_dev1, sys_dev2, &distance));
    EXPECT_EQ(ucs_topo_default_distance.latency, distance.latency);
    EXPECT_EQ(ucs_topo_default_distance.bandwidth, distance.bandwidth);
}

UCS_TEST_F(test_topo, pf_pci_id_no_sysfs_entry) {
    ucs_sys_device_t sys_dev;
    ucs_sys_bus_id_t bus_id;
    ucs_sys_pci_id_t pci_id;

    /* A fake bus id has no sysfs entry, so it has no physical function */
    bus_id.domain   = 0xf1a7;
    bus_id.bus      = 0x04;
    bus_id.slot     = 0x1c;
    bus_id.function = 0;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));

    pci_id = ucs_topo_sys_device_get_pf_pci_id(sys_dev);
    EXPECT_EQ(0, pci_id.vendor);
    EXPECT_EQ(0, pci_id.device);

    pci_id = ucs_topo_sys_device_get_pf_pci_id(UCS_SYS_DEVICE_ID_UNKNOWN);
    EXPECT_EQ(0, pci_id.vendor);
    EXPECT_EQ(0, pci_id.device);
}

UCS_TEST_F(test_topo, get_distance_pci_devices) {
    static constexpr int num_iters = 1000;
    ucs_time_t distance_time       = 0;
    ucs_time_t realpath_time       = 0;
    ucs_sys_dev_distance_t distance, restored_distance;
    ucs_time_t start_time;
    ucs_sys_device_t sys_dev1, sys_dev2;
    ucs_global_state_t *state;
    std::string bdf1, bdf2;
    char path[PATH_MAX];

    if (!find_pci_devices_on_different_roots(bdf1, bdf2)) {
        UCS_TEST_SKIP_R("No PCI devices under different PCI roots");
    }

    sys_dev1 = register_device_checked("pci_dev1", bdf1);
    sys_dev2 = register_device_checked("pci_dev2", bdf2);

    /* Devices under different PCI roots are at node or system distance */
    ASSERT_UCS_OK(ucs_topo_get_distance(sys_dev1, sys_dev2, &distance));
    EXPECT_LT(distance.bandwidth, ucs_topo_default_distance.bandwidth);

    state = ucs_topo_extract_state();
    ASSERT_TRUE(state != NULL);
    ucs_topo_restore_state(state);

    ASSERT_UCS_OK(
            ucs_topo_get_distance(sys_dev1, sys_dev2, &restored_distance));
    EXPECT_EQ(distance.latency, restored_distance.latency);
    EXPECT_EQ(distance.bandwidth, restored_distance.bandwidth);

    const std::string link_path = "/sys/bus/pci/devices/" + bdf1;
    for (int retry = 0; retry < (ucs::perf_retry_count + 1); ++retry) {
        start_time = ucs_get_time();
        for (int i = 0; i < num_iters; ++i) {
            ASSERT_UCS_OK(ucs_topo_get_distance(sys_dev1, sys_dev2, &distance));
        }
        distance_time = ucs_get_time() - start_time;

        start_time = ucs_get_time();
        for (int i = 0; i < num_iters; ++i) {
            ASSERT_TRUE(realpath(link_path.c_str(), path) != NULL);
        }
        realpath_time = ucs_get_time() - start_time;

        UCS_TEST_MESSAGE << bdf1 << " <-> " << bdf2 << ": distance query "
                         << ucs_time_to_nsec(distance_time) / num_iters
                         << " nsec, realpath "
                         << ucs_time_to_nsec(realpath_time) / num_iters
                         << " nsec";

        if (!ucs::perf_retry_count) {
            UCS_TEST_MESSAGE << "not validating performance";
            return; /* Success */
        } else if (distance_time < realpath_time) {
            return; /* Success */
        } else {
            ucs::safe_sleep(ucs::perf_retry_interval);
        }
    }

    /* Protocol selection queries the distance of every lane it considers */
    EXPECT_LT(distance_time, realpath_time)
            << "distance query resolves sysfs paths";
}

UCS_TEST_F(test_topo, provider_push_pop) {
    ucs_sys_dev_distance_t dist;
    const ucs_sys_topo_ops_t ops_a = {
        .get_distance                   = topo_test_distance_a,
        .get_memory_distance            = topo_test_mem_dist,
        .get_memory_distance_for_cpuset = topo_test_mem_dist_cpuset,
    };
    const ucs_sys_topo_ops_t ops_b = {
        .get_distance                   = topo_test_distance_b,
        .get_memory_distance            = topo_test_mem_dist,
        .get_memory_distance_for_cpuset = topo_test_mem_dist_cpuset,
    };

    ASSERT_UCS_OK(ucs_sys_topo_provider_push(&ops_a));
    ASSERT_UCS_OK(ucs_topo_get_distance(UCS_SYS_DEVICE_ID_UNKNOWN,
                                        UCS_SYS_DEVICE_ID_UNKNOWN, &dist));
    EXPECT_NEAR(dist.latency, 11e-9, 1e-12);

    /* The most recently pushed provider takes precedence */
    ASSERT_UCS_OK(ucs_sys_topo_provider_push(&ops_b));
    ASSERT_UCS_OK(ucs_topo_get_distance(UCS_SYS_DEVICE_ID_UNKNOWN,
                                        UCS_SYS_DEVICE_ID_UNKNOWN, &dist));
    EXPECT_NEAR(dist.latency, 22e-9, 1e-12);

    /* Popping restores the previously pushed provider */
    ucs_sys_topo_provider_pop();
    ASSERT_UCS_OK(ucs_topo_get_distance(UCS_SYS_DEVICE_ID_UNKNOWN,
                                        UCS_SYS_DEVICE_ID_UNKNOWN, &dist));
    EXPECT_NEAR(dist.latency, 11e-9, 1e-12);

    /* After the last pop the override is gone and the configured provider
     * (default/sysfs) returns the default distance for unknown devices */
    ucs_sys_topo_provider_pop();
    ASSERT_UCS_OK(ucs_topo_get_distance(UCS_SYS_DEVICE_ID_UNKNOWN,
                                        UCS_SYS_DEVICE_ID_UNKNOWN, &dist));
    EXPECT_NEAR(dist.latency, 0.0, 1e-12);
}

UCS_TEST_F(test_topo, print_info) {
    // Restore the state to print the info
    ucs_topo_restore_state(m_topo_state);
    ucs_topo_print_info(stdout);
    // Extract the state again
    m_topo_state = ucs_topo_extract_state();
}

UCS_TEST_F(test_topo, bdf_name) {
    static const char *bdf_name = "0002:8f:5c.0";
    static const char *dev_name = "test_bdf_name";

    ucs_sys_device_t sys_dev    = UCS_SYS_DEVICE_ID_UNKNOWN;

    ucs_status_t status = ucs_topo_find_device_by_bdf_name(bdf_name, &sys_dev);
    ASSERT_UCS_OK(status);
    ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, sys_dev);

    status = ucs_topo_sys_device_set_name(sys_dev, dev_name, 10);
    ASSERT_UCS_OK(status);

    const char *result_name = ucs_topo_sys_device_get_name(sys_dev);
    ASSERT_UCS_OK(status);
    EXPECT_EQ(std::string(dev_name), std::string(result_name));
    UCS_TEST_MESSAGE << "name: " << result_name;

    char name_buffer[UCS_SYS_BDF_NAME_MAX];
    const char *found_name = ucs_topo_sys_device_bdf_name(sys_dev, name_buffer,
                                                          sizeof(name_buffer));
    ASSERT_UCS_OK(status);
    EXPECT_EQ(std::string(bdf_name), std::string(found_name));
}

UCS_TEST_F(test_topo, bdf_name_zero_domain) {
    static const char *bdf_name = "0000:8f:5c.0";
    ucs_sys_device_t sys_dev    = UCS_SYS_DEVICE_ID_UNKNOWN;

    const char *short_bdf = strchr(bdf_name, ':') + 1;
    ucs_status_t status = ucs_topo_find_device_by_bdf_name(short_bdf, &sys_dev);
    ASSERT_UCS_OK(status);
    ASSERT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, sys_dev);
    status = ucs_topo_sys_device_set_name(sys_dev, "test_bdf_name_zd", 10);
    ASSERT_UCS_OK(status);

    char name_buffer[UCS_SYS_BDF_NAME_MAX];
    const char *found_name = ucs_topo_sys_device_bdf_name(sys_dev, name_buffer,
                                                          sizeof(name_buffer));
    ASSERT_UCS_OK(status);
    EXPECT_EQ(std::string(bdf_name), std::string(found_name));
}

UCS_TEST_F(test_topo, bdf_name_invalid) {
    ucs_sys_device_t sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
    ucs_status_t status;

    status = ucs_topo_find_device_by_bdf_name("0000:8f:5c!0", &sys_dev);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);

    status = ucs_topo_find_device_by_bdf_name("0000:8t:5c.0", &sys_dev);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);

    status = ucs_topo_find_device_by_bdf_name("5c.0", &sys_dev);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);

    status = ucs_topo_find_device_by_bdf_name("1:2:3", &sys_dev);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
}

UCS_TEST_F(test_topo, device_bdf_ordinal) {
    ucs_sys_device_t acc_hi, acc_lo, acc_mid, acc_new, net_dev;
    ucs_sys_bus_id_t bus_id;

    bus_id.domain   = 0xfeed;
    bus_id.slot     = 0x1f;
    bus_id.function = 0;

    /* Register three ACC devices in non-monotonic bus id order, so the
     * registration/sys_dev order differs from the bus id order. */
    bus_id.bus = 0x20;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_hi));
    bus_id.bus = 0x10;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_lo));
    bus_id.bus = 0x18;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_mid));

    /* A device of another class with the smallest bus id must not affect the
     * ACC ordinals. */
    bus_id.bus = 0x01;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &net_dev));

    /* Without an assigned class, the device has no ordinal. */
    EXPECT_EQ(UCS_SYS_DEVICE_ORDINAL_INVALID,
              ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo));

    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(acc_hi, UCS_TOPO_DEVICE_CLASS_ACC));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(acc_lo, UCS_TOPO_DEVICE_CLASS_ACC));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(acc_mid, UCS_TOPO_DEVICE_CLASS_ACC));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(net_dev, UCS_TOPO_DEVICE_CLASS_NET));

    {
        const scoped_log_handler slh(hide_errors_logger);

        EXPECT_EQ(UCS_ERR_INVALID_PARAM,
                  ucs_topo_sys_device_set_class(acc_hi,
                                                UCS_TOPO_DEVICE_CLASS_LAST));
    }

    /* Ordinals follow the bus id (BDF) order within the ACC class, regardless
     * of registration order. */
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo));
    EXPECT_EQ(1u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_mid));
    EXPECT_EQ(2u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_hi));

    /* The device in a different class is ranked within its own class. */
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(net_dev));

    /* The queries above cache the ordinals. Registering and classifying a new
     * device must invalidate those caches: every existing ACC device shifts up 
     * by one rather than returning a stale value. */
    bus_id.bus = 0x08;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_new));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(acc_new, UCS_TOPO_DEVICE_CLASS_ACC));

    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_new));
    EXPECT_EQ(1u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo));
    EXPECT_EQ(2u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_mid));
    EXPECT_EQ(3u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_hi));

    /* The NET device stays ranked within its own class after invalidation. */
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(net_dev));

    /* An unknown system device has no ordinal. */
    EXPECT_EQ(UCS_SYS_DEVICE_ORDINAL_INVALID,
              ucs_topo_sys_device_get_bdf_class_ordinal(
                      UCS_SYS_DEVICE_ID_UNKNOWN));
}

UCS_TEST_F(test_topo, device_bdf_ordinal_incomplete_class) {
    ucs_sys_device_t acc_dev, acc_new, net_dev, isolated_acc_dev;
    ucs_global_state_t *state;
    ucs_sys_bus_id_t bus_id;

    bus_id.domain   = 0xfefc;
    bus_id.slot     = 0x1f;
    bus_id.function = 0;

    bus_id.bus = 0x20;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_dev));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(acc_dev, UCS_TOPO_DEVICE_CLASS_ACC));

    bus_id.bus = 0x30;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &net_dev));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(net_dev, UCS_TOPO_DEVICE_CLASS_NET));

    /* Cache both class ordinals before marking the ACC class incomplete. */
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_dev));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(net_dev));

    {
        const scoped_log_handler slh(hide_errors_logger);

        EXPECT_EQ(UCS_ERR_INVALID_PARAM,
                  ucs_topo_device_class_mark_incomplete(
                          UCS_TOPO_DEVICE_CLASS_UNKNOWN));
        EXPECT_EQ(UCS_ERR_INVALID_PARAM, ucs_topo_device_class_mark_incomplete(
                                                 UCS_TOPO_DEVICE_CLASS_LAST));
    }

    EXPECT_FALSE(
            ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_ACC));

    ASSERT_UCS_OK(
            ucs_topo_device_class_mark_incomplete(UCS_TOPO_DEVICE_CLASS_ACC));

    EXPECT_TRUE(ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_ACC));
    EXPECT_FALSE(
            ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_NET));
    EXPECT_EQ(UCS_SYS_DEVICE_ORDINAL_INVALID,
              ucs_topo_sys_device_get_bdf_class_ordinal(acc_dev));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(net_dev));

    /* Class changes must not make ordinals available again. */
    bus_id.bus = 0x10;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_new));
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_class(acc_new, UCS_TOPO_DEVICE_CLASS_ACC));
    EXPECT_EQ(UCS_SYS_DEVICE_ORDINAL_INVALID,
              ucs_topo_sys_device_get_bdf_class_ordinal(acc_new));

    /* Extracted topology state must include and isolate class availability. */
    state = ucs_topo_extract_state();
    ASSERT_TRUE(state != NULL);
    EXPECT_FALSE(
            ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_ACC));

    bus_id.bus = 0x40;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &isolated_acc_dev));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_class(isolated_acc_dev,
                                                UCS_TOPO_DEVICE_CLASS_ACC));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(isolated_acc_dev));

    ucs_topo_restore_state(state);

    EXPECT_TRUE(ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_ACC));
    EXPECT_EQ(UCS_SYS_DEVICE_ORDINAL_INVALID,
              ucs_topo_sys_device_get_bdf_class_ordinal(acc_dev));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(net_dev));
}

UCS_TEST_F(test_topo, device_bdf_ordinal_aliases) {
    static const uintptr_t user_value1    = 17;
    static const uintptr_t user_value2    = 42;
    static const uintptr_t user_value_net = 99;
    ucs_sys_device_t net_same_bdf, acc_lo_alias1, acc_lo_alias2, acc_lo_bdf,
            acc_hi_alias;
    ucs_sys_bus_id_t bus_id;

    bus_id.domain   = 0xfefd;
    bus_id.bus      = 0x10;
    bus_id.slot     = 0x1f;
    bus_id.function = 0;

    /* Same BDF, different class, registered first: must not hide the ACC BDF. */
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(&bus_id,
                                                                user_value_net,
                                                                &net_same_bdf));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_class(net_same_bdf,
                                                UCS_TOPO_DEVICE_CLASS_NET));

    ASSERT_UCS_OK(
            ucs_topo_find_device_by_bus_id_and_user_value(&bus_id, user_value1,
                                                          &acc_lo_alias1));
    ASSERT_UCS_OK(
            ucs_topo_find_device_by_bus_id_and_user_value(&bus_id, user_value2,
                                                          &acc_lo_alias2));

    bus_id.bus = 0x20;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(&bus_id,
                                                                user_value1,
                                                                &acc_hi_alias));

    ASSERT_UCS_OK(ucs_topo_sys_device_set_class(acc_lo_alias1,
                                                UCS_TOPO_DEVICE_CLASS_ACC));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_class(acc_lo_alias2,
                                                UCS_TOPO_DEVICE_CLASS_ACC));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_class(acc_hi_alias,
                                                UCS_TOPO_DEVICE_CLASS_ACC));

    EXPECT_NE(acc_lo_alias1, acc_lo_alias2);
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo_alias1));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo_alias2));
    EXPECT_EQ(1u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_hi_alias));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(net_same_bdf));

    /* Adding a BDF-only record invalidates the cached ordinal, but does not
     * add another physical device. */
    bus_id.bus = 0x10;
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &acc_lo_bdf));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_class(acc_lo_bdf,
                                                UCS_TOPO_DEVICE_CLASS_ACC));

    EXPECT_NE(acc_lo_alias1, acc_lo_bdf);
    EXPECT_NE(acc_lo_alias2, acc_lo_bdf);
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo_bdf));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo_alias1));
    EXPECT_EQ(0u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_lo_alias2));
    EXPECT_EQ(1u, ucs_topo_sys_device_get_bdf_class_ordinal(acc_hi_alias));
}

static std::vector<ucs_numa_node_t> get_online_numa_nodes()
{
    std::vector<ucs_numa_node_t> nodes;
    DIR *dir = opendir(UCS_SYS_FS_SYSTEM_PATH "/node");
    struct dirent *entry;

    if (dir == NULL) {
        goto out;
    }

    while ((entry = readdir(dir)) != NULL) {
        static const char node_prefix[] = "node";
        char *endptr;
        std::string distance_path;
        long node;

        if (strncmp(entry->d_name, node_prefix, sizeof(node_prefix) - 1)) {
            continue;
        }

        node = strtol(entry->d_name + sizeof(node_prefix) - 1, &endptr, 10);
        if ((*endptr != '\0') || (node < 0) ||
            (node > std::numeric_limits<ucs_numa_node_t>::max())) {
            continue;
        }

        distance_path = std::string(UCS_SYS_FS_SYSTEM_PATH "/node/") +
                        entry->d_name + "/distance";
        if (access(distance_path.c_str(), R_OK) == 0) {
            nodes.push_back(static_cast<ucs_numa_node_t>(node));
        }
    }

    closedir(dir);

out:
    if (nodes.empty()) {
        nodes.push_back(UCS_NUMA_NODE_DEFAULT);
    } else {
        std::sort(nodes.begin(), nodes.end());
    }

    return nodes;
}

UCS_TEST_F(test_topo, numa_distance) {
    auto nodes = get_online_numa_nodes();

    for (auto node1 : nodes) {
        for (auto node2 : nodes) {
            UCS_TEST_MESSAGE << "Test distance: node" << node1 << " to node"
                             << node2;
            if (node1 == node2) {
                EXPECT_EQ(ucs_numa_distance(node1, node2), 10);
            } else {
                EXPECT_EQ(ucs_numa_distance(node1, node2),
                          ucs_numa_distance(node2, node1));
            }
            
            EXPECT_LE(ucs_numa_distance(node1, node1),
                      ucs_numa_distance(node1, node2));
        }
    }
}

// Scan and classify PCI devices
void test_topo::read_pcie_devices()
{
    const char *path = "/sys/bus/pci/devices";

    DIR *dir = opendir(path);
    if (!dir) {
        perror("opendir failed");
        return;
    }

    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr) {
        if ((entry->d_type != DT_DIR) && (entry->d_type != DT_LNK)) {
            continue;
        }

        std::string bdf        = entry->d_name;
        std::string class_path = std::string(path) + "/" + bdf + "/class";

        std::ifstream class_file(class_path.c_str());
        if (!class_file.is_open()) {
            continue;
        }

        std::string class_code;
        class_file >> class_code;
        class_file.close();

        std::string gpu_class = "0x030200";
        std::string hca_class = "0x020700";
        std::string dma_class = "0x080100";

        // Only keep GPUs, HCAs and their DMA PF
        if ((class_code != hca_class) && (class_code != gpu_class) &&
            (class_code != dma_class)) {
            continue;
        }

        if (class_code == hca_class) {
            m_hcas.push_back(bdf);
        } else if (class_code == gpu_class) {
            m_gpus.push_back(bdf);
        } else {
            m_dmas.push_back(bdf);
        }

        UCS_TEST_MESSAGE << "bdf=" << bdf << " class=" << class_code;
    }

    closedir(dir);
}

UCS_TEST_F(test_topo, sibling_error) {
    scoped_log_handler slh(hide_errors_logger);
    ASSERT_EQ(UCS_ERR_INVALID_PARAM, ucs_topo_sys_device_set_sys_dev_aux(1, 0));
    ASSERT_EQ(UCS_ERR_INVALID_PARAM, ucs_topo_sys_device_enable_aux_path(1));
    ASSERT_TRUE(ucs_topo_is_reachable(1, 0));
}

UCS_TEST_F(test_topo, sibling) {
    constexpr int count = 3;

    require_pcie_devices(count);

    std::string sibling_gpu, sibling_dma;
    get_siblings(m_hcas[0], sibling_gpu, sibling_dma);

    std::vector<ucs_sys_device_t> hca_devs;
    for (int i = 0; i < count; ++i) {
        hca_devs.push_back(register_device_checked("hca" + std::to_string(i),
                                                   m_hcas[i]));
    }

    auto dma = m_dmas[0];
    auto gpu = m_gpus[0];
    if (!sibling_dma.empty()) {
        dma = sibling_dma;
        gpu = std::move(sibling_gpu);
        UCS_TEST_MESSAGE << "Found sibling "
                         << "dma=" << dma << " gpu=" << gpu;
    }

    auto dma_dev = register_device_checked("dma", dma);
    auto gpu_dev = register_device_checked("gpu0", gpu);

    // Link DMA with its HCA
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(hca_devs[0], dma_dev));
    // Link fake DMA with its HCA
    ASSERT_UCS_OK(
            ucs_topo_sys_device_set_sys_dev_aux(hca_devs[1], hca_devs[1]));

    // Associate GPU with HCA
    ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(gpu_dev));

    ASSERT_TRUE(ucs_topo_is_reachable(hca_devs[0], gpu_dev));
    // Reachable as there is no auxiliary capability (cuda_ipc)
    ASSERT_TRUE(ucs_topo_is_reachable(hca_devs[2], gpu_dev));
    ASSERT_FALSE(ucs_topo_is_sibling(hca_devs[1], gpu_dev));
    ASSERT_FALSE(ucs_topo_is_sibling(hca_devs[2], gpu_dev));

    if (!sibling_dma.empty()) {
        ASSERT_FALSE(ucs_topo_is_reachable(hca_devs[1], gpu_dev));
        ASSERT_TRUE(ucs_topo_is_sibling(hca_devs[0], gpu_dev));
    } else {
        ASSERT_TRUE(ucs_topo_is_reachable(hca_devs[1], gpu_dev));
        ASSERT_FALSE(ucs_topo_is_sibling(hca_devs[0], gpu_dev));
        ASSERT_FALSE(ucs_topo_is_sibling(gpu_dev, hca_devs[0]));
    }
}

// Multiple GPUs with same HCA sibling can be seen with MPS MLOPart
UCS_TEST_F(test_topo, sibling_multiple_memory_devices) {
    std::string sibling_gpu, sibling_dma;
    get_siblings_or_skip(1, sibling_gpu, sibling_dma);

    auto hca_dev  = register_device_checked("hca0", m_hcas[0]);
    auto dma_dev  = register_device_checked("dma", sibling_dma);
    auto gpu_dev0 = register_device_checked("gpu0", sibling_gpu);

    std::vector<ucs_sys_device_t> gpu_devs;
    register_mem_aliases(gpu_dev0, 3, gpu_devs);
    ASSERT_EQ(3u, gpu_devs.size());
    auto gpu_dev1 = gpu_devs[1];
    auto gpu_dev2 = gpu_devs[2];

    ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(gpu_dev0));
    ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(gpu_dev1));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(hca_dev, dma_dev));

    auto expect_sibling = [hca_dev](ucs_sys_device_t gpu_dev) {
        EXPECT_TRUE(ucs_topo_device_has_sibling(gpu_dev));
        EXPECT_TRUE(ucs_topo_is_reachable(hca_dev, gpu_dev));
        EXPECT_TRUE(ucs_topo_is_sibling(hca_dev, gpu_dev));
    };

    expect_sibling(gpu_dev0);
    expect_sibling(gpu_dev1);

    // Another memory alias, enabled after the auxiliary device was set
    ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(gpu_dev2));

    expect_sibling(gpu_dev0);
    expect_sibling(gpu_dev1);
    expect_sibling(gpu_dev2);
}

// Multiple network devices sharing a single auxiliary device, with multiple
// memory devices behind it.
class test_topo_multi_dev_sibling : public test_topo {
protected:
    static constexpr int num_planes = 3;
    static constexpr int num_mems   = 2;

    // Test both registration orders: memory devices first (matched by
    // set_sys_dev_aux), or network devices first (matched by enable_aux_path)
    void run_test(bool mem_first)
    {
        std::string sibling_gpu, sibling_dma;
        get_siblings_or_skip(num_planes + 1, sibling_gpu, sibling_dma);

        // Memory devices: the same GPU BDF with distinct user values
        std::vector<ucs_sys_device_t> mems;
        auto gpu_dev = register_device_checked("gpu0", sibling_gpu);
        register_mem_aliases(gpu_dev, num_mems, mems);

        auto dma_dev = register_device_checked("dma", sibling_dma);

        if (mem_first) {
            for (auto mem : mems) {
                ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(mem));
            }
        }

        // All planes report the same auxiliary device
        std::vector<ucs_sys_device_t> planes;
        register_planes(num_planes, planes);
        for (auto plane : planes) {
            ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(plane, dma_dev));
        }

        // A device whose auxiliary device is not behind the GPU's bridge
        auto other = register_device_checked("other", m_hcas[num_planes]);
        ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(other, other));

        if (!mem_first) {
            for (auto mem : mems) {
                ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(mem));
            }
        }

        // Every memory device is matched with every plane, and vice versa
        for (auto mem : mems) {
            EXPECT_TRUE(ucs_topo_device_has_sibling(mem));
            for (auto plane : planes) {
                EXPECT_TRUE(ucs_topo_is_sibling(plane, mem));
                EXPECT_TRUE(ucs_topo_is_reachable(plane, mem));
            }
        }

        for (auto plane : planes) {
            EXPECT_TRUE(ucs_topo_device_has_sibling(plane));
        }

        // Skip if the other HCA happens to be behind the GPU's bridge as well
        if (ucs_topo_is_sibling(other, mems[0])) {
            UCS_TEST_SKIP_R("Other HCA is behind the GPU bridge");
        }

        EXPECT_FALSE(ucs_topo_device_has_sibling(other));
        for (auto mem : mems) {
            EXPECT_FALSE(ucs_topo_is_sibling(other, mem));
            EXPECT_FALSE(ucs_topo_is_reachable(other, mem));
        }
    }
};

UCS_TEST_F(test_topo_multi_dev_sibling, mem_first)
{
    run_test(true);
}

UCS_TEST_F(test_topo_multi_dev_sibling, devs_first)
{
    run_test(false);
}

// A pairing must not outlive the role or the auxiliary device it was made for
UCS_TEST_F(test_topo_multi_dev_sibling, stale_siblings)
{
    std::string sibling_gpu, sibling_dma;
    get_siblings_or_skip(2, sibling_gpu, sibling_dma);

    auto gpu_dev = register_device_checked("gpu0", sibling_gpu);
    auto dma_dev = register_device_checked("dma", sibling_dma);
    std::vector<ucs_sys_device_t> planes;
    register_planes(1, planes);
    auto plane = planes[0];

    // An auxiliary device which is not behind the GPU's bridge. This depends
    // on the PCIe topology of the machine.
    auto other = register_device_checked("other", m_hcas[1]);
    ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(gpu_dev));
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(other, other));
    if (ucs_topo_is_sibling(other, gpu_dev)) {
        UCS_TEST_SKIP_R("Other HCA is behind the GPU bridge");
    }

    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(plane, dma_dev));
    ASSERT_TRUE(ucs_topo_is_sibling(plane, gpu_dev));

    // Setting the same auxiliary device again keeps the pairing
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(plane, dma_dev));
    EXPECT_TRUE(ucs_topo_is_sibling(plane, gpu_dev));

    // Role flip DEV -> MEM: the memory device forgets the former DEV
    ASSERT_UCS_OK(ucs_topo_sys_device_enable_aux_path(plane));
    EXPECT_FALSE(ucs_topo_is_sibling(plane, gpu_dev));
    EXPECT_FALSE(ucs_topo_device_has_sibling(gpu_dev));

    // Role flip MEM -> DEV pairs it again
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(plane, dma_dev));
    EXPECT_TRUE(ucs_topo_is_sibling(plane, gpu_dev));
    EXPECT_TRUE(ucs_topo_device_has_sibling(gpu_dev));

    // Moving the device to another auxiliary device drops the old pairing
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(plane, other));
    EXPECT_FALSE(ucs_topo_is_sibling(plane, gpu_dev));
    EXPECT_FALSE(ucs_topo_device_has_sibling(plane));
    EXPECT_FALSE(ucs_topo_device_has_sibling(gpu_dev));
}

UCS_TEST_F(test_topo, pci_p2p_path_config) {
    const ucs_sys_bus_id_t bus_id = {0xffff, 0xff, 0x1f, 7};
    ucs_sys_device_t sys_dev;

    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id, &sys_dev));

    /* The device is not found in sysfs */
    modify_config("TOPO_PCI_P2P_PATH", "auto");
    EXPECT_FALSE(ucs_topo_sys_device_is_p2p_redirected(sys_dev));

    modify_config("TOPO_PCI_P2P_PATH", "root");
    EXPECT_TRUE(ucs_topo_sys_device_is_p2p_redirected(sys_dev));
    EXPECT_FALSE(
            ucs_topo_sys_device_is_p2p_redirected(UCS_SYS_DEVICE_ID_UNKNOWN));
    /* The device itself counts as under its root port */
    EXPECT_TRUE(ucs_topo_is_p2p_redirected(sys_dev, sys_dev));

    /* The override does not change the detected value */
    modify_config("TOPO_PCI_P2P_PATH", "auto");
    EXPECT_FALSE(ucs_topo_sys_device_is_p2p_redirected(sys_dev));

    modify_config("TOPO_PCI_P2P_PATH", "direct");
    EXPECT_FALSE(ucs_topo_sys_device_is_p2p_redirected(sys_dev));
}

UCS_TEST_F(test_topo, same_root_port) {
    const ucs_sys_bus_id_t bus_id1 = {0xffff, 0xff, 0x1f, 5};
    const ucs_sys_bus_id_t bus_id2 = {0xffff, 0xff, 0x1f, 6};
    ucs_sys_device_t sys_dev1, sys_dev2;

    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id1, &sys_dev1));
    ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&bus_id2, &sys_dev2));

    EXPECT_TRUE(ucs_topo_is_same_root_port(sys_dev1, sys_dev1));
    /* The devices are not found in sysfs */
    EXPECT_FALSE(ucs_topo_is_same_root_port(sys_dev1, sys_dev2));
    EXPECT_FALSE(ucs_topo_is_same_root_port(sys_dev1,
                                            UCS_SYS_DEVICE_ID_UNKNOWN));
}

/* Find a PCI device of the host behind a root port, skip the test if none */
static void find_pci_device_behind_root_port(std::string &bdf,
                                             std::string &path)
{
    struct dirent *entry;
    DIR *dir;

    dir = opendir("/sys/bus/pci/devices");
    if (dir == NULL) {
        UCS_TEST_SKIP_R("PCI devices sysfs directory is unavailable");
    }

    /* The bus ID has a 16-bit domain, so skip devices with wider domains, such
     * as Intel VMD domains */
    while ((entry = readdir(dir)) != NULL) {
        path = get_sysfs_device_path(entry->d_name);
        if (path.empty() ||
            (strchr(entry->d_name, ':') != (entry->d_name + 4))) {
            continue;
        }

        if (ucs_topo_sysfs_get_root_port(path.c_str()) !=
            UCS_TOPO_ROOT_PORT_NONE) {
            bdf = entry->d_name;
            break;
        }
    }

    closedir(dir);
    if (bdf.empty()) {
        UCS_TEST_SKIP_R("no PCI device behind a root port");
    }
}

/* Two system devices of one PCI device of the host, and one not in sysfs */
class test_topo_pci_device : public test_topo {
protected:
    virtual void init()
    {
        const ucs_sys_bus_id_t fake_bus_id = {0xffff, 0xff, 0x1f, 4};
        ucs_sys_bus_id_t bus_id;

        /* Skip before test_topo::init(), whose state cleanup() restores only
         * after a successful init() */
        find_pci_device_behind_root_port(m_bdf, m_path);

        test_topo::init();
        ASSERT_UCS_OK(ucs_topo_find_device_by_bdf_name(m_bdf.c_str(),
                                                       &m_sys_dev));
        ASSERT_UCS_OK(ucs_topo_get_device_bus_id(m_sys_dev, &bus_id));
        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id_and_user_value(&bus_id, 1,
                                                                    &m_alias));
        ASSERT_UCS_OK(ucs_topo_find_device_by_bus_id(&fake_bus_id, &m_fake));
        ASSERT_NE(m_sys_dev, m_alias);
    }

    std::string m_bdf, m_path;
    ucs_sys_device_t m_sys_dev, m_alias, m_fake;
};

UCS_TEST_F(test_topo_pci_device, p2p_redirect) {
    bool is_redirected;

    EXPECT_TRUE(ucs_topo_is_same_root_port(m_sys_dev, m_alias));
    EXPECT_FALSE(ucs_topo_is_same_root_port(m_sys_dev, m_fake));

    /* The memory of the same PCI device is under the same root port */
    modify_config("TOPO_PCI_P2P_PATH", "root");
    EXPECT_TRUE(ucs_topo_is_p2p_redirected(m_sys_dev, m_alias));
    EXPECT_FALSE(ucs_topo_is_p2p_redirected(m_sys_dev, m_fake));
    EXPECT_FALSE(ucs_topo_is_p2p_redirected(m_fake, m_sys_dev));
    EXPECT_FALSE(
            ucs_topo_is_p2p_redirected(m_sys_dev, UCS_SYS_DEVICE_ID_UNKNOWN));

    modify_config("TOPO_PCI_P2P_PATH", "direct");
    EXPECT_FALSE(ucs_topo_is_p2p_redirected(m_sys_dev, m_alias));

    /* Under the same root port, the check of the device decides */
    modify_config("TOPO_PCI_P2P_PATH", "auto");
    is_redirected = ucs_topo_sysfs_is_p2p_redirected("/sys/bus/pci/devices",
                                                     m_path.c_str());
    EXPECT_EQ(is_redirected,
              ucs_topo_sys_device_is_p2p_redirected(m_sys_dev) != 0)
            << m_bdf;
    EXPECT_EQ(is_redirected,
              ucs_topo_is_p2p_redirected(m_sys_dev, m_alias) != 0)
            << m_bdf;
}

UCS_TEST_F(test_topo_pci_device, direct_nic) {
    modify_config("TOPO_PCI_P2P_PATH", "root");
    EXPECT_TRUE(ucs_topo_sys_device_is_p2p_redirected(m_sys_dev));
    EXPECT_TRUE(ucs_topo_is_p2p_redirected(m_sys_dev, m_alias));

    /* A Direct NIC accesses the memory directly */
    ASSERT_UCS_OK(ucs_topo_sys_device_set_sys_dev_aux(m_sys_dev, m_fake));
    EXPECT_FALSE(ucs_topo_sys_device_is_p2p_redirected(m_sys_dev));
    EXPECT_FALSE(ucs_topo_is_p2p_redirected(m_sys_dev, m_alias));
    EXPECT_TRUE(ucs_topo_is_p2p_redirected(m_alias, m_sys_dev));
}

/* A fake sysfs tree with the PCI devices and their IOMMU groups */
class test_topo_p2p_redirect : public ucs::test {
protected:
    static constexpr unsigned PCI_CLASS_BRIDGE      = 0x060400;
    static constexpr unsigned PCI_CLASS_GPU         = 0x030200;
    static constexpr unsigned PCI_CLASS_ACCELERATOR = 0x120000;
    static constexpr unsigned PCI_CLASS_NIC         = 0x020700;
    static constexpr unsigned PCI_CLASS_NVME        = 0x010802;
    static constexpr int NO_IOMMU_GROUP             = -1;

    virtual void init()
    {
        std::string root = std::string(ucs_get_tmpdir()) + "/ucx_topo.XXXXXX";
        char resolved[PATH_MAX];

        ucs::test::init();
        if (mkdtemp(&root[0]) == nullptr) {
            UCS_TEST_ABORT("mkdtemp(" << root << ") failed: "
                                      << strerror(errno));
        }

        /* cleanup() is not called if init() fails */
        m_root = root;
        try {
            if (realpath(root.c_str(), resolved) == nullptr) {
                UCS_TEST_ABORT("realpath(" << root << ") failed: "
                                           << strerror(errno));
            }

            m_root = resolved;
            for (const auto &dir : {"/devices", "/devices/pci0000:00", "/bus",
                                    "/bus/pci", "/bus/pci/devices", "/kernel",
                                    "/kernel/iommu_groups"}) {
                make_dir(m_root + dir);
            }
        } catch (...) {
            remove_root();
            throw;
        }
    }

    virtual void cleanup()
    {
        remove_root();
        ucs::test::cleanup();
    }

    /* Create a sysfs device directory under a parent device, and its link in
     * the directory of the PCI devices */
    std::string add_device(const std::string &parent, const std::string &bdf,
                           unsigned pci_class, int iommu_group = NO_IOMMU_GROUP)
    {
        std::string path = parent + "/" + bdf;

        make_dir(path);
        set_class(path, pci_class);
        if (iommu_group != NO_IOMMU_GROUP) {
            /* The group can already exist */
            EXPECT_TRUE((mkdir(group_path(iommu_group).c_str(), 0755) == 0) ||
                        (errno == EEXIST))
                    << group_path(iommu_group);
            EXPECT_EQ(0, symlink(group_path(iommu_group).c_str(),
                                 (path + "/iommu_group").c_str()));
        }

        EXPECT_EQ(0, symlink(path.c_str(), (pci_dir() + "/" + bdf).c_str()))
                << bdf;
        return path;
    }

    /* Create a bridge with its range of buses */
    std::string add_bridge(const std::string &parent, const std::string &bdf,
                           int first_bus, int last_bus,
                           int iommu_group = NO_IOMMU_GROUP)
    {
        std::string path = add_device(parent, bdf, PCI_CLASS_BRIDGE,
                                      iommu_group);

        write_file(path + "/secondary_bus_number",
                   std::to_string(first_bus) + "\n");
        write_file(path + "/subordinate_bus_number",
                   std::to_string(last_bus) + "\n");
        return path;
    }

    /*
     * Root port 0000:00:01.0 with a switch which connects m_peer (a GPU by
     * default) and m_nic, and root port 0000:00:02.0 with m_other_nic right
     * under it.
     */
    void add_topology(int peer_iommu_group, int nic_iommu_group)
    {
        m_root_port          = add_bridge(host_bridge(), "0000:00:01.0", 1, 4);
        std::string upstream = add_bridge(m_root_port, "0000:01:00.0", 2, 4);

        m_peer      = add_device(add_bridge(upstream, "0000:02:00.0", 3, 3),
                                 "0000:03:00.0", PCI_CLASS_GPU,
                                 peer_iommu_group);
        m_nic       = add_device(add_bridge(upstream, "0000:02:01.0", 4, 4),
                                 "0000:04:00.0", PCI_CLASS_NIC,
                                 nic_iommu_group);
        m_other_nic = add_device(add_bridge(host_bridge(), "0000:00:02.0", 5,
                                            5),
                                 "0000:05:00.0", PCI_CLASS_NIC);
    }

    std::string host_bridge() const
    {
        return m_root + "/devices/pci0000:00";
    }

    std::string pci_dir() const
    {
        return m_root + "/bus/pci/devices";
    }

    void set_class(const std::string &dev_path, unsigned pci_class)
    {
        char class_str[16];

        snprintf(class_str, sizeof(class_str), "0x%06x\n", pci_class);
        write_file(dev_path + "/class", class_str);
    }

    void set_domain_type(int iommu_group, const std::string &type)
    {
        write_file(group_path(iommu_group) + "/type", type + "\n");
    }

    bool is_redirected(const std::string &dev_path) const
    {
        return ucs_topo_sysfs_is_p2p_redirected(pci_dir().c_str(),
                                                dev_path.c_str());
    }

    static void make_dir(const std::string &path)
    {
        if (mkdir(path.c_str(), 0755) != 0) {
            UCS_TEST_ABORT("mkdir(" << path << ") failed: " << strerror(errno));
        }
    }

    std::string m_root_port, m_peer, m_nic, m_other_nic;

private:
    static int
    remove_path(const char *path, const struct stat *, int, struct FTW *)
    {
        return remove(path);
    }

    void remove_root()
    {
        nftw(m_root.c_str(), remove_path, 16, FTW_DEPTH | FTW_PHYS);
    }

    std::string group_path(int iommu_group) const
    {
        return m_root + "/kernel/iommu_groups/" + std::to_string(iommu_group);
    }

    void write_file(const std::string &path, const std::string &contents)
    {
        std::ofstream file(path);

        file << contents;
        EXPECT_TRUE(file.good()) << path;
    }

    std::string m_root;
};

UCS_TEST_F(test_topo_p2p_redirect, acs_isolation) {
    add_topology(1, 2);
    set_domain_type(1, "identity");
    set_domain_type(2, "identity");

    /* Separate IOMMU groups mean ACS redirect, even without translation */
    EXPECT_TRUE(is_redirected(m_nic));
    EXPECT_TRUE(is_redirected(m_peer));
    /* No other device under its root port */
    EXPECT_FALSE(is_redirected(m_other_nic));
}

UCS_TEST_F(test_topo_p2p_redirect, translation) {
    add_topology(1, 1);

    /* Without the domain type, on older kernels, assume no translation */
    EXPECT_FALSE(is_redirected(m_nic));

    for (const auto &type : {"DMA", "DMA-FQ"}) {
        set_domain_type(1, type);
        EXPECT_TRUE(is_redirected(m_nic)) << type;
    }

    for (const auto &type : {"identity", "unknown"}) {
        set_domain_type(1, type);
        EXPECT_FALSE(is_redirected(m_nic)) << type;
    }
}

UCS_TEST_F(test_topo_p2p_redirect, no_iommu) {
    add_topology(NO_IOMMU_GROUP, NO_IOMMU_GROUP);

    EXPECT_FALSE(is_redirected(m_nic));
}

UCS_TEST_F(test_topo_p2p_redirect, any_peer) {
    add_topology(1, 2);

    for (unsigned pci_class : {PCI_CLASS_GPU, PCI_CLASS_ACCELERATOR,
                               PCI_CLASS_NIC, PCI_CLASS_NVME}) {
        set_class(m_peer, pci_class);
        EXPECT_TRUE(is_redirected(m_nic)) << std::hex << pci_class;
    }
}

UCS_TEST_F(test_topo_p2p_redirect, not_peers) {
    std::string root_port = add_bridge(host_bridge(), "0000:00:01.0", 1, 6, 1);
    std::string upstream  = add_bridge(root_port, "0000:01:00.0", 2, 6, 2);
    std::string port      = add_bridge(upstream, "0000:02:00.0", 3, 4, 3);
    std::string nic       = add_device(port, "0000:03:00.0", PCI_CLASS_NIC, 4);
    std::string vmd_bridge;

    /* Another function and a virtual function of the NIC under its port, a
     * switch port without a device, and a device of a wider domain, e.g. of
     * Intel VMD, whose truncated bus ID would be under the root port. All of
     * them are in other IOMMU groups. */
    add_device(port, "0000:03:00.1", PCI_CLASS_GPU, 5);
    add_device(port, "0000:04:00.1", PCI_CLASS_NIC, 6);
    add_bridge(upstream, "0000:02:01.0", 5, 5, 7);
    vmd_bridge = add_bridge(upstream, "0000:02:02.0", 6, 6, 8);
    add_device(vmd_bridge, "10000:05:00.0", PCI_CLASS_GPU, 9);

    EXPECT_FALSE(is_redirected(nic));

    /* A device under the root port in another domain is not a peer either */
    add_device(add_bridge(upstream, "0001:02:03.0", 7, 7, 10), "0001:03:00.0",
               PCI_CLASS_GPU, 11);
    EXPECT_FALSE(is_redirected(nic));
}

UCS_TEST_F(test_topo_p2p_redirect, root_port) {
    add_topology(1, 2);

    /* Bus IDs of the root ports 0000:00:01.0 and 0000:00:02.0 */
    EXPECT_EQ(0x100, ucs_topo_sysfs_get_root_port(m_nic.c_str()));
    EXPECT_EQ(0x100, ucs_topo_sysfs_get_root_port(m_peer.c_str()));
    EXPECT_EQ(0x200, ucs_topo_sysfs_get_root_port(m_other_nic.c_str()));

    /* The host bridge and the root port itself are not behind a root port */
    for (const auto &path : {host_bridge(), m_root_port}) {
        EXPECT_EQ(UCS_TOPO_ROOT_PORT_NONE,
                  ucs_topo_sysfs_get_root_port(path.c_str()))
                << path;
    }
}

class test_topo_pci_bw : public ucs::test {
protected:
    void init() override
    {
        char path[PATH_MAX];

        ucs::test::init();
        ucs_snprintf_safe(path, sizeof(path), "%s/ucx_pci_bw_XXXXXX",
                          ucs_get_tmpdir());
        ASSERT_NE(nullptr, mkdtemp(path));
        m_path = path;
        ASSERT_EQ(0, mkdir((m_path + "/pf").c_str(), S_IRWXU));
        ASSERT_EQ(0, mkdir((m_path + "/vf").c_str(), S_IRWXU));
    }

    void cleanup() override
    {
        if (!m_path.empty()) {
            unlink((m_path + "/vf/physfn").c_str());
            for (const auto &device : {"pf", "vf"}) {
                const std::string path = m_path + "/" + device;

                unlink((path + "/current_link_width").c_str());
                unlink((path + "/current_link_speed").c_str());
                unlink((path + "/vendor").c_str());
                unlink((path + "/device").c_str());
                rmdir(path.c_str());
            }
            rmdir(m_path.c_str());
        }
        ucs::test::cleanup();
    }

    std::string m_path;
};

UCS_TEST_F(test_topo_pci_bw, virtual_function)
{
    const std::string pf_path = m_path + "/pf";
    const std::string vf_path = m_path + "/vf";
    double expected_bw, virtual_function_bw;

    std::ofstream(pf_path + "/current_link_width") << "16\n";
    std::ofstream(pf_path + "/current_link_speed") << "16.0 GT/s\n";
    std::ofstream(vf_path + "/current_link_width") << "0\n";
    std::ofstream(vf_path + "/current_link_speed") << "Unknown speed\n";

    expected_bw = ucs_topo_get_pci_bw("pf", pf_path.c_str());
    ASSERT_GT(expected_bw, 0.0);
    ASSERT_LT(expected_bw, UCS_INFINITY);
    EXPECT_EQ(UCS_INFINITY, ucs_topo_get_pci_bw("vf", vf_path.c_str()));
    EXPECT_EQ(UCS_INFINITY, ucs_topo_get_pci_bw("missing", nullptr));

    ASSERT_EQ(0, symlink("../pf", (vf_path + "/physfn").c_str()));
    EXPECT_DOUBLE_EQ(expected_bw,
                     ucs_topo_get_pci_bw("vf", vf_path.c_str()));

    std::ofstream(vf_path + "/current_link_width") << "8\n";
    std::ofstream(vf_path + "/current_link_speed") << "8.0 GT/s\n";
    EXPECT_DOUBLE_EQ(expected_bw,
                     ucs_topo_get_pci_bw("vf", vf_path.c_str()));

    ASSERT_EQ(0, unlink((vf_path + "/physfn").c_str()));
    virtual_function_bw = ucs_topo_get_pci_bw("vf", vf_path.c_str());
    ASSERT_GT(virtual_function_bw, 0.0);
    ASSERT_LT(virtual_function_bw, expected_bw);
    ASSERT_EQ(0, symlink("../missing", (vf_path + "/physfn").c_str()));
    EXPECT_DOUBLE_EQ(virtual_function_bw,
                     ucs_topo_get_pci_bw("vf", vf_path.c_str()));
}

UCS_TEST_F(test_topo_pci_bw, pf_pci_id)
{
    const std::string vf_path = m_path + "/vf";
    ucs_sys_pci_id_t pci_id;

    std::ofstream(m_path + "/pf/vendor") << "0x15b3\n";
    std::ofstream(m_path + "/pf/device") << "0x1025\n";

    pci_id = ucs_topo_get_sysfs_pf_pci_id("vf", vf_path.c_str());
    EXPECT_EQ(0, pci_id.vendor);
    EXPECT_EQ(0, pci_id.device);

    ASSERT_EQ(0, symlink("../pf", (vf_path + "/physfn").c_str()));
    pci_id = ucs_topo_get_sysfs_pf_pci_id("vf", vf_path.c_str());
    EXPECT_EQ(0x15b3, pci_id.vendor);
    EXPECT_EQ(0x1025, pci_id.device);

    ASSERT_EQ(0, unlink((vf_path + "/physfn").c_str()));
    ASSERT_EQ(0, symlink("../missing", (vf_path + "/physfn").c_str()));
    pci_id = ucs_topo_get_sysfs_pf_pci_id("vf", vf_path.c_str());
    EXPECT_EQ(0, pci_id.vendor);
    EXPECT_EQ(0, pci_id.device);

    pci_id = ucs_topo_get_sysfs_pf_pci_id("missing", nullptr);
    EXPECT_EQ(0, pci_id.vendor);
    EXPECT_EQ(0, pci_id.device);
}
