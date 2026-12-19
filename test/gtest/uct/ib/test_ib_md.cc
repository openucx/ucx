/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) Advanced Micro Devices, Inc. 2016 - 2017. ALL RIGHTS RESERVED.
* See file LICENSE for terms.
*/

#include <infiniband/verbs.h>
#include <uct/api/uct.h>
#include <uct/api/v2/uct_v2.h>
#include <ucs/time/time.h>
extern "C" {
#include <uct/ib/base/ib_md.h>
}
#ifdef HAVE_MLX5_DV
#include <uct/ib/mlx5/ib_mlx5.h>
#endif

#include <common/test.h>
#include <common/mem_buffer.h>
#include <uct/test_md.h>

class test_ib_md : public test_md
{
protected:
    void init() override;
    const uct_ib_md_t &ib_md() const;
    void ib_md_umr_check(void *rkey_buffer, bool amo_access,
                         size_t size = 8192, bool aligned = false);
    bool has_ksm() const;
    bool has_atomic_ksm() const;

    bool has_devx() const
    {
#if HAVE_DEVX
        return ((ib_md().dev.flags & UCT_IB_DEVICE_FLAG_MLX5_PRM) &&
                (ucs_derived_of(md(), uct_ib_mlx5_md_t)->flags &
                 UCT_IB_MLX5_MD_FLAG_DEVX));
#else
        return 0;
#endif
    }

    ucs_status_t reg_smkey_pack(void *buffer, size_t size, uct_ib_mem_t **memh,
                                uct_rkey_t *rkey_p = NULL);
    void check_smkeys(uct_rkey_t rkey1, uct_rkey_t rkey2);

    void test_mkey_pack_mt(bool invalidate);
    void test_mkey_pack_mt_internal(unsigned access_mask, bool invalidate);
    void test_smkey_reg_atomic(void);

private:
#ifdef HAVE_MLX5_DV
    uint32_t m_mlx5_flags = 0;
#endif
    void check_mlx5_mr(uct_ib_mem_t *ib_memh, bool is_expected_to_have_atomic,
                       bool is_expected_to_have_auxiliary_key);
};

TEST(test_ib_md_relaxed_order_policy, auto_mem_types)
{
    uint64_t all_mem_types  = UCS_MASK(UCS_MEMORY_TYPE_LAST);
    uint64_t cuda_mem_types = UCS_BIT(UCS_MEMORY_TYPE_CUDA) |
                              UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED);

    EXPECT_EQ(all_mem_types,
              uct_ib_md_relaxed_order_auto_mem_types(UCS_CPU_VENDOR_AMD,
                                                     UCS_CPU_MODEL_AMD_ROME));
    EXPECT_EQ(cuda_mem_types,
              uct_ib_md_relaxed_order_auto_mem_types(
                      UCS_CPU_VENDOR_INTEL,
                      UCS_CPU_MODEL_INTEL_EMERALD_RAPIDS));
    EXPECT_EQ(0ul,
              uct_ib_md_relaxed_order_auto_mem_types(
                      UCS_CPU_VENDOR_INTEL, UCS_CPU_MODEL_INTEL_ICELAKE));
}

TEST(test_ib_md_relaxed_order_policy, strict_order_mr_mem_type)
{
    uct_md_mem_reg_params_t params = {};
    uct_ib_md_t md                 = {};

    md.relaxed_order_mem_types = UCS_BIT(UCS_MEMORY_TYPE_CUDA);

    EXPECT_FALSE(uct_ib_md_is_strict_order_mr_required(&md, NULL));
    EXPECT_FALSE(uct_ib_md_is_strict_order_mr_required(&md, &params));

    params.field_mask = UCT_MD_MEM_REG_FIELD_MEM_TYPE;
    params.mem_type   = UCS_MEMORY_TYPE_CUDA;
    EXPECT_TRUE(uct_ib_md_is_strict_order_mr_required(&md, &params));

    params.mem_type = UCS_MEMORY_TYPE_HOST;
    EXPECT_FALSE(uct_ib_md_is_strict_order_mr_required(&md, &params));

    params.mem_type = UCS_MEMORY_TYPE_CUDA;
    EXPECT_TRUE(uct_ib_md_is_strict_order_mr_required(&md, &params));

    params.mem_type = UCS_MEMORY_TYPE_RDMA;
    EXPECT_FALSE(uct_ib_md_is_strict_order_mr_required(&md, &params));

    params.mem_type = UCS_MEMORY_TYPE_HOST;
    EXPECT_FALSE(uct_ib_md_is_strict_order_mr_required(&md, &params));

    md.relaxed_order_required = 1;
    params.mem_type           = UCS_MEMORY_TYPE_CUDA;
    EXPECT_FALSE(uct_ib_md_is_strict_order_mr_required(&md, &params));
}

TEST(test_ib_md_device_spec, match)
{
    struct spec_test {
        ucs_sys_pci_id_t pci_id;
        ucs_sys_pci_id_t pf_pci_id;
        const char       *fw_ver;
        const char       *name;
        uint8_t          priority;
        bool             dpu;
    };
    static constexpr ucs_sys_pci_id_t mlx5_vf = {0x15b3, 0x101e};

    static const spec_test tests[] = {
        {mlx5_vf, {}, "26.47.1026", "ConnectX-6 LX VF", 45, false},
        {mlx5_vf, {}, "28.48.1000", "ConnectX-7 VF", 70, false},
        {mlx5_vf, {}, "40.50.0446", "ConnectX-8 VF", 80, false},
        {mlx5_vf, {}, "82.48.1688", "ConnectX-9 VF", 90, false},
        {mlx5_vf, {}, "24.43.2402", "BlueField 2 VF", 61, true},
        {mlx5_vf, {}, "32.43.2402", "BlueField 3 VF", 61, true},
        {mlx5_vf, {}, "22.47.1026", "ConnectX-6 DX VF", 60, false},
        {mlx5_vf, {}, "99.48.1000", "MLX5 VF", 60, false},
        {mlx5_vf, {}, "820.1.0", "MLX5 VF", 60, false},
        {mlx5_vf, {}, "", "MLX5 VF", 60, false},
        {{0x15b3, 0x1021}, {}, "82.48.1688", "ConnectX-7", 70, false},
        /* A VF whose PF is visible gets the entry of the PF */
        {mlx5_vf, {0x15b3, 0xa2df}, "82.48.1688", "BlueField 4", 61, true},
        {mlx5_vf, {0x15b3, 0x1025}, "82.48.1688", "ConnectX-9", 90, false},
        {mlx5_vf, {0x15b3, 0x1027}, "99.0.1000", "ConnectX-10", 100, false},
        {mlx5_vf, {0x15b3, 0xffff}, "28.48.1000", "ConnectX-7 VF", 70, false},
        /* Only the generic VF PCI id looks up the PF */
        {{0x15b3, 0x1014}, {0x15b3, 0x1013}, "", "ConnectX-4", 29, false}
    };

    uct_ib_device_spec_t custom = {"custom", {0x15b3, 0x101e}, 0, 1};
    uct_ib_md_t md              = {};
    char *fw_ver                = IBV_DEV_ATTR(&md.dev, fw_ver);
    const size_t fw_ver_size    = sizeof(IBV_DEV_ATTR(&md.dev, fw_ver));

    for (const auto &test : tests) {
        md.dev.pci_id    = test.pci_id;
        md.dev.pf_pci_id = test.pf_pci_id;
        ucs_strncpy_zero(fw_ver, test.fw_ver, fw_ver_size);

        const auto *spec = uct_ib_device_spec(&md.dev);
        EXPECT_STREQ(test.name, spec->name)
                << "fw_ver=" << test.fw_ver
                << " pf_device=" << test.pf_pci_id.device;
        EXPECT_EQ(test.priority, spec->priority) << test.name;
        EXPECT_EQ(test.dpu, (spec->flags & UCT_IB_DEVICE_FLAG_DPU) != 0)
                << test.name;
    }

    /* A custom spec wins over the PF entry and a matching firmware entry */
    md.dev.pci_id    = custom.pci_id;
    md.dev.pf_pci_id = {0x15b3, 0x1025};
    ucs_strncpy_zero(fw_ver, "82.48.1688", fw_ver_size);
    md.custom_devices.specs = &custom;
    md.custom_devices.count = 1;
    EXPECT_EQ(&custom, uct_ib_device_spec(&md.dev));
}

void test_ib_md::init() {
    test_md::init();

#ifdef HAVE_MLX5_DV
    /* Save mlx5 IB md flags because failed atomic registration will modify it */
    if (ib_md().dev.flags & UCT_IB_DEVICE_FLAG_MLX5_PRM) {
        m_mlx5_flags = ucs_derived_of(md(), uct_ib_mlx5_md_t)->flags;
    }
#endif
}

const uct_ib_md_t &test_ib_md::ib_md() const {
    return *ucs_derived_of(md(), uct_ib_md_t);
}

void test_ib_md::check_mlx5_mr(uct_ib_mem_t *ib_memh,
                               bool is_expected_to_have_atomic,
                               bool is_expected_to_have_auxiliary_key)
{
#if HAVE_DEVX
    if (!has_devx()) {
        return;
    }

    uct_ib_mlx5_devx_mem_t *memh = ucs_derived_of(ib_memh,
                                                  uct_ib_mlx5_devx_mem_t);
    if (is_expected_to_have_atomic) {
        EXPECT_NE(nullptr, memh->atomic_dvmr);
    } else {
        EXPECT_EQ(nullptr, memh->atomic_dvmr);
    }

    if (is_expected_to_have_atomic || is_expected_to_have_auxiliary_key) {
        EXPECT_NE(UCT_IB_INVALID_MKEY, memh->atomic_rkey);
    } else {
        EXPECT_EQ(UCT_IB_INVALID_MKEY, memh->atomic_rkey);
    }

    EXPECT_EQ(nullptr, memh->smkey_mr);
#endif
}

/*
 * Test that ib md does not create umr region if
 * UCT_MD_MEM_ACCESS_REMOTE_ATOMIC is not set
 */
void test_ib_md::ib_md_umr_check(void *rkey_buffer, bool amo_access,
                                 size_t size, bool aligned)
{
    ucs_status_t status;
    size_t alloc_size;
    bool has_strict_mr;
    void *buffer;
    int ret;

    if (amo_access && (IBV_DEV_ATTR(&ib_md().dev, vendor_part_id) < 4123)) { /* <CX6 */
        UCS_TEST_SKIP_R("HW does not support atomic indirect MR");
    }

    if (ucs_get_phys_mem_size() < size * 8) {
        UCS_TEST_SKIP_R("not enough physical memory");
    }
    if (ucs_get_memfree_size() < size * 4) {
        UCS_TEST_SKIP_R("not enough free memory");
    }

    buffer     = NULL;
    alloc_size = size;
    if (aligned) {
        ret = ucs_posix_memalign(&buffer, alloc_size, alloc_size, "test_umr");
        ASSERT_TRUE(ret == 0);
    } else {
        status = ucs_mmap_alloc(&alloc_size, &buffer, 0, "test_umr");
        ASSERT_UCS_OK(status);
    }

    uct_mem_h memh;
    status = uct_md_mem_reg(md(), buffer, size,
                            amo_access ? UCT_MD_MEM_ACCESS_REMOTE_ATOMIC :
                                         UCT_MD_MEM_ACCESS_RMA,
                            &memh);
    ASSERT_UCS_OK(status, << " buffer=" << buffer << " size=" << size);
    ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);

    uct_ib_mem_t *ib_memh = (uct_ib_mem_t *)memh;

    if (amo_access) {
        EXPECT_TRUE(ib_memh->flags & UCT_IB_MEM_ACCESS_REMOTE_ATOMIC);
    } else {
        EXPECT_FALSE(ib_memh->flags & UCT_IB_MEM_ACCESS_REMOTE_ATOMIC);
    }

    has_strict_mr = uct_ib_md_is_relaxed_order(&ib_md()) &&
                    !ib_md().relaxed_order_required;
    check_mlx5_mr(ib_memh, false, has_strict_mr);

    status = uct_md_mkey_pack(md(), memh, rkey_buffer);
    EXPECT_UCS_OK(status);

    status = uct_md_mkey_pack(md(), memh, rkey_buffer);
    EXPECT_UCS_OK(status);
    check_mlx5_mr(ib_memh, (amo_access && has_atomic_ksm()) || has_strict_mr,
                  has_strict_mr);

    status = uct_md_mem_dereg(md(), memh);
    EXPECT_UCS_OK(status);

    if (aligned) {
        ucs_free(buffer);
    } else {
        ucs_mmap_free(buffer, alloc_size);
    }
}

bool test_ib_md::has_ksm() const {
#if HAVE_DEVX
    return m_mlx5_flags & UCT_IB_MLX5_MD_FLAG_KSM;
#else
    return false;
#endif
}

bool test_ib_md::has_atomic_ksm() const {
#if HAVE_DEVX
    return has_ksm() &&
           (m_mlx5_flags & UCT_IB_MLX5_MD_FLAG_INDIRECT_ATOMICS) &&
           ib_md().config.enable_indirect_atomic;
#else
    return false;
#endif
}

UCS_TEST_P(test_ib_md, ib_md_umr_ksm) {
    std::string rkey_buffer(md_attr().rkey_packed_size, '\0');
    ib_md_umr_check(&rkey_buffer[0], has_atomic_ksm(),
                    UCT_IB_MD_MAX_MR_SIZE + 0x1000);
}

UCS_TEST_P(test_ib_md, relaxed_order, "IB_PCI_RELAXED_ORDERING=try") {
    std::string rkey_buffer(md_attr().rkey_packed_size, '\0');

    ib_md_umr_check(&rkey_buffer[0], false);
    ib_md_umr_check(&rkey_buffer[0], true);
}

UCS_TEST_P(test_ib_md, relaxed_order_yes,
           "IB_PCI_RELAXED_ORDERING=yes")
{
    if (!has_atomic_ksm()) {
        UCS_TEST_SKIP_R("atomic KSM is required");
    }

    EXPECT_TRUE(ib_md().relaxed_order_required);

    std::string rkey_buffer(md_attr().rkey_packed_size, '\0');
    ib_md_umr_check(&rkey_buffer[0], false);
    ib_md_umr_check(&rkey_buffer[0], true);
}

UCS_TEST_P(test_ib_md, relaxed_order_required_config) {
    uct_ib_md_config_t *md_config;

    ASSERT_UCS_OK(uct_config_modify(m_md_config, "IB_PCI_RELAXED_ORDERING",
                                    "yes"));
    md_config = ucs_derived_of((uct_md_config_t*)m_md_config,
                               uct_ib_md_config_t);
    EXPECT_EQ(UCS_YES, md_config->mr_relaxed_order);
    EXPECT_TRUE(uct_ib_md_is_relaxed_order_required(md_config, 0));

    ASSERT_UCS_OK(uct_config_modify(m_md_config, "IB_PCI_RELAXED_ORDERING",
                                    "auto"));
    EXPECT_EQ(UCS_AUTO, md_config->mr_relaxed_order);
    EXPECT_FALSE(uct_ib_md_is_relaxed_order_required(md_config, 0));
    EXPECT_TRUE(uct_ib_md_is_relaxed_order_required(md_config, 1));

    {
        scoped_log_handler slh(hide_errors_logger);
        EXPECT_EQ(UCS_ERR_INVALID_PARAM,
                  uct_config_modify(m_md_config, "IB_PCI_RELAXED_ORDERING",
                                    "only"));
    }
}

UCS_TEST_P(test_ib_md, aligned) {
    std::string rkey_buffer(md_attr().rkey_packed_size, '\0');
    size_t size = RUNNING_ON_VALGRIND ? 8192 : UCT_IB_MD_MAX_MR_SIZE;
    ib_md_umr_check(&rkey_buffer[0], true, size, true);
}

UCS_TEST_P(test_ib_md, relaxed_order_no_devx, "IB_MLX5_DEVX=no",
           "IB_PCI_RELAXED_ORDERING=try")
{
    if (!(ib_md().dev.flags & UCT_IB_DEVICE_FLAG_MLX5_PRM) ||
        (IBV_ACCESS_RELAXED_ORDERING == 0)) {
        UCS_TEST_SKIP_R("requires mlx5 relaxed ordering");
    }

    uint64_t buffer = 0;

    EXPECT_EQ(0, uct_ib_md_get_atomic_mr_id(
                         ucs_derived_of(md(), uct_ib_md_t)));

    uct_mem_h memh;
    ASSERT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_ALL, &buffer, sizeof(buffer), &memh));
    EXPECT_TRUE(static_cast<uct_ib_mem_t*>(memh)->flags &
                UCT_IB_MEM_STRICT_ORDER_MR);

    std::vector<uint8_t> packed(md_attr().rkey_packed_size);
    uct_rkey_bundle_t bundle;
    ucs_status_t status = uct_md_mkey_pack(md(), memh, packed.data());
    EXPECT_UCS_OK(status);
    if (status == UCS_OK) {
        status = uct_rkey_unpack(md()->component, packed.data(), &bundle);
        EXPECT_UCS_OK(status);
        if (status == UCS_OK) {
            EXPECT_NE(uct_ib_md_direct_rkey(bundle.rkey),
                      uct_ib_md_atomic_rkey(bundle.rkey));
            EXPECT_UCS_OK(uct_rkey_release(md()->component, &bundle));
        }
    }
    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh));
}

ucs_status_t test_ib_md::reg_smkey_pack(void *buffer, size_t size,
                                        uct_ib_mem_t **memh, uct_rkey_t *rkey_p)
{
    std::string rkey_buffer(md_attr().rkey_packed_size, '\0');
    uct_rkey_bundle_t bundle;

    ucs_status_t status = uct_md_mem_reg(md(), buffer, size,
                                         UCT_MD_MEM_ACCESS_ALL |
                                                 UCT_MD_MEM_SYMMETRIC_RKEY,
                                         (void**)memh);
    if (status != UCS_OK) {
        return status;
    }

    status = uct_md_mkey_pack(md(), *memh, &rkey_buffer[0]);
    if ((status == UCS_OK) && (rkey_p != NULL)) {
        status = uct_rkey_unpack(md()->component, &rkey_buffer[0], &bundle);
        if (status == UCS_OK) {
            *rkey_p = bundle.rkey;
            status  = uct_rkey_release(md()->component, &bundle);
        }
    }

    return status;
}

// Symmetric keys properties for the generic IB transport
void test_ib_md::check_smkeys(uct_rkey_t rkey1, uct_rkey_t rkey2)
{
    EXPECT_NE(UCT_IB_INVALID_MKEY, uct_ib_md_atomic_rkey(rkey1));
    EXPECT_NE(UCT_IB_INVALID_MKEY, uct_ib_md_direct_rkey(rkey1));
    EXPECT_NE(UCT_IB_INVALID_MKEY, uct_ib_md_atomic_rkey(rkey2));
    EXPECT_NE(UCT_IB_INVALID_MKEY, uct_ib_md_direct_rkey(rkey2));
    EXPECT_EQ(uct_ib_md_atomic_rkey(rkey1) - uct_ib_md_direct_rkey(rkey1),
              uct_ib_md_atomic_rkey(rkey2) - uct_ib_md_direct_rkey(rkey2));
}

void test_ib_md::test_smkey_reg_atomic(void)
{
    static const size_t size = 8192;
    void *buffer;
    uct_ib_mem_t *memh1, *memh2, *memh3;
    uct_rkey_t rkey1, rkey2, rkey3;

    if (ib_md().mkey_by_name_reserve.size == 0) {
        UCS_TEST_SKIP_R("HW does not allow symmetric rkey");
    }

    ASSERT_EQ(0, ucs_posix_memalign(&buffer, size, size, "smkey_reg_atomic"));
    ASSERT_UCS_OK(reg_smkey_pack(buffer, size, &memh1, &rkey1));
    ASSERT_UCS_OK(reg_smkey_pack(buffer, size, &memh2, &rkey2));
    ASSERT_UCS_OK(reg_smkey_pack(buffer, size, &memh3, &rkey3));

    check_smkeys(rkey1, rkey2);
    check_smkeys(rkey2, rkey3);

    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh1));
    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh2));
    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh3));
    ucs_mmap_free(buffer, size);
}

void test_ib_md::test_mkey_pack_mt_internal(unsigned access_mask,
                                            bool invalidate)
{
    constexpr size_t size = UCS_MBYTE;
    unsigned pack_flags, dereg_flags;
    void *buffer;
    uct_mem_h memh;

    if (!check_invalidate_support(access_mask)) {
        UCS_TEST_SKIP_R("mkey invalidation isn't supported");
    }

    if (!has_ksm()) {
        UCS_TEST_SKIP_R("KSM is required for MT registration");
    }

    buffer = ucs_malloc(size, "mkey_pack_mt");
    ASSERT_NE(buffer, nullptr) << "Allocation failed";

    if (invalidate) {
        pack_flags  = UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA;
        dereg_flags = UCT_MD_MEM_DEREG_FLAG_INVALIDATE;
    } else {
        pack_flags = dereg_flags = 0;
    }

    ASSERT_UCS_OK(reg_mem(access_mask, buffer, size, &memh));

    uct_ib_mem_t *ib_memh = (uct_ib_mem_t*)memh;
    EXPECT_TRUE(ib_memh->flags & UCT_IB_MEM_MULTITHREADED);

    std::vector<uint8_t> rkey(md_attr().rkey_packed_size);
    uct_md_mkey_pack_params_t pack_params;
    pack_params.field_mask = UCT_MD_MKEY_PACK_FIELD_FLAGS;
    pack_params.flags      = pack_flags;
    ASSERT_UCS_OK(uct_md_mkey_pack_v2(md(), memh, buffer, size,
                                      &pack_params, rkey.data()));

    uct_md_mem_dereg_params_t params;
    params.field_mask  = UCT_MD_MEM_DEREG_FIELD_MEMH |
                         UCT_MD_MEM_DEREG_FIELD_COMPLETION |
                         UCT_MD_MEM_DEREG_FIELD_FLAGS;
    params.memh        = memh;
    params.flags       = dereg_flags;
    comp().comp.func   = dereg_cb;
    comp().comp.count  = 1;
    comp().comp.status = UCS_OK;
    comp().self        = this;
    params.comp        = &comp().comp;
    ASSERT_UCS_OK(uct_md_mem_dereg_v2(md(), &params));

    ucs_free(buffer);
}

void test_ib_md::test_mkey_pack_mt(bool invalidate)
{
    test_mkey_pack_mt_internal(UCT_MD_MEM_ACCESS_REMOTE_ATOMIC, invalidate);
    test_mkey_pack_mt_internal(UCT_MD_MEM_ACCESS_RMA, invalidate);
    test_mkey_pack_mt_internal(UCT_MD_MEM_ACCESS_ALL, invalidate);
}

UCS_TEST_P(test_ib_md, pack_mkey_mt, "IB_REG_MT_THRESH=128K",
           "IB_REG_MT_CHUNK=128K")
{
    test_mkey_pack_mt(false);
}

UCS_TEST_P(test_ib_md, pack_mkey_mt_invalidate, "IB_REG_MT_THRESH=128K",
           "IB_REG_MT_CHUNK=128K")
{
    test_mkey_pack_mt(true);
}

UCS_TEST_P(test_ib_md, smkey_reg_atomic)
{
    test_smkey_reg_atomic();
}

UCS_TEST_P(test_ib_md, smkey_reg_atomic_mt, "IB_REG_MT_THRESH=1k",
           "IB_REG_MT_CHUNK=1k")
{
    test_smkey_reg_atomic();
}

UCS_TEST_P(test_ib_md, cuda_async_mem_reg_fails)
{
    constexpr size_t size              = 8192;
    uct_md_mem_attr_v2_t mem_attr      = {};
    uct_md_mem_reg_params_t reg_params = {};
    std::vector<test_md_param> cuda_mds;
    ucs::handle<uct_md_config_t*> cuda_md_config;
    ucs::handle<uct_md_h> cuda_md;
    uct_mem_h memh;
    ucs_status_t status;

    if (!mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("CUDA async allocation is not supported");
    }

    if (md_attr().reg_nonblock_mem_types &
        (UCS_BIT(UCS_MEMORY_TYPE_CUDA) |
         UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED))) {
        UCS_TEST_SKIP_R("IB MD supports ODP registration for CUDA memory");
    }

    cuda_mds = enum_mds("cuda_cpy");
    if (cuda_mds.empty()) {
        UCS_TEST_SKIP_R("cuda_cpy MD is not available");
    }

    scoped_async_cuda_buffer buffer(size);

    UCS_TEST_CREATE_HANDLE(uct_md_config_t*, cuda_md_config,
                           (void (*)(uct_md_config_t*))uct_config_release,
                           uct_md_config_read, cuda_mds[0].component, NULL,
                           NULL);
    UCS_TEST_CREATE_HANDLE(uct_md_h, cuda_md, uct_md_close, uct_md_open,
                           cuda_mds[0].component, cuda_mds[0].md_name.c_str(),
                           cuda_md_config);

    mem_attr.field_mask = UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE |
                          UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS;
    ASSERT_UCS_OK(uct_md_mem_query_v2(cuda_md, buffer.ptr(), size, &mem_attr));
    if (mem_attr.mem_type != UCS_MEMORY_TYPE_CUDA_MANAGED) {
        UCS_TEST_SKIP_R("CUDA async memory is not classified as CUDA managed");
    }

    ASSERT_EQ(0, mem_attr.mem_flags & UCS_MEM_FLAG_REGISTRABLE);

    reg_params.field_mask = UCT_MD_MEM_REG_FIELD_FLAGS;
    reg_params.flags = UCT_MD_MEM_ACCESS_RMA | UCT_MD_MEM_FLAG_HIDE_ERRORS;

    status = uct_md_mem_reg_v2(md(), buffer.ptr(), size, &reg_params, &memh);
    if (status == UCS_OK) {
        EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh));
    }

    ASSERT_NE(UCS_OK, status);
}

UCS_TEST_P(test_ib_md, mt_fail, "IB_REG_MT_THRESH=128K", "IB_REG_MT_CHUNK=16K")
{
    size_t size             = UCS_MBYTE;
    const size_t align_mask = (2 * ucs_get_page_size()) - 1;
    size_t lower_size       = ((size / 3)) & ~align_mask;
    size_t upper_size       = (size / 2) & ~align_mask;
    void *start, *mid, *last;
    uct_mem_h memh;

    if (!has_ksm()) {
        UCS_TEST_SKIP_R("KSM is required for MT registration");
    }

    auto mmap_anon = [](void *ptr, size_t size) {
        ptr = mmap(ptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS |
                           ((ptr != nullptr) ? MAP_FIXED : 0),
                   -1, 0);
        return (ptr != MAP_FAILED) ? ptr : nullptr;
    };

    /* Find an available VMA */
    start = mmap_anon(nullptr, size);
    ASSERT_NE(nullptr, start);
    mid  = UCS_PTR_BYTE_OFFSET(start, lower_size);
    last = UCS_PTR_BYTE_OFFSET(start, size - upper_size);
    ASSERT_EQ(0, munmap(mid, size - upper_size - lower_size));

    /* Trigger MT registration failure */
    scoped_log_handler wrap_err(wrap_errors_logger);
    EXPECT_NE(UCS_OK, reg_mem(UCT_MD_MEM_ACCESS_RMA, start, size, &memh));

    /* Fill the hole with the middle VMA */
    /* coverity[pass_freed_arg] */
    mid = mmap_anon(mid, size - upper_size - lower_size);
    EXPECT_NE(nullptr, mid);

    /* Trigger a successful MT registration */
    EXPECT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_RMA, start, size, &memh));
    EXPECT_TRUE(((uct_ib_mem_t*)memh)->flags & UCT_IB_MEM_MULTITHREADED);

    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh));

    if (mid != nullptr) {
        /* coverity[incorrect_free] */
        munmap(mid, size - upper_size - lower_size);
    }
    if (start != nullptr) {
        munmap(start, lower_size);
        munmap(last, upper_size);
    }
}

_UCT_MD_INSTANTIATE_TEST_CASE(test_ib_md, ib)

class test_ib_md_non_blocking : public test_md_non_blocking {
};

UCS_TEST_P(test_ib_md_non_blocking, reg_advise_odp_no_devx, "IB_MLX5_DEVX=no")
{
    test_nb_reg_advise();
}

UCS_TEST_P(test_ib_md_non_blocking, reg_odp_no_devx, "IB_MLX5_DEVX=no")
{
    test_nb_reg();
}

_UCT_MD_INSTANTIATE_TEST_CASE(test_ib_md_non_blocking, ib)
