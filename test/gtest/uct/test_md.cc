/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
* Copyright (C) Advanced Micro Devices, Inc. 2016 - 2017. ALL RIGHTS RESERVED.
* Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
* Copyright (C) SambaNova Systems, 2026. ALL RIGHTS RESERVED.
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "test_md.h"

#include <common/mem_buffer.h>

#include <uct/api/uct.h>
#include <uct/api/v2/uct_v2.h>
extern "C" {
#include <ucs/time/time.h>
#include <ucs/sys/ptr_arith.h>
#include <ucs/sys/sys.h>
#include <ucs/sys/string.h>
#include <ucs/arch/bitops.h>
#include <ucs/arch/atomic.h>
#include <ucs/memory/memtype_cache.h>
#if HAVE_IB
#include <uct/ib/base/ib_md.h>
#endif
#if HAVE_CUDA && HAVE_GDR_COPY
#include <uct/cuda/gdr_copy/gdr_copy_md.h>
#include <cuda.h>
#endif
}
#include <sys/resource.h>
#include <dlfcn.h>
#include <net/if_arp.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <net/if.h>


#define UCT_MD_INSTANTIATE_TEST_CASE(_test_case) \
    UCS_PP_FOREACH(_UCT_MD_INSTANTIATE_TEST_CASE, _test_case, \
                   knem, \
                   cma, \
                   posix, \
                   sysv, \
                   xpmem, \
                   cuda_cpy, \
                   cuda_ipc, \
                   rocm_cpy, \
                   rocm_ipc, \
                   musa_cpy, \
                   ze_cpy, \
                   ib, \
                   rdu, \
                   ugni, \
                   gdr_copy, \
                   sockcm, \
                   rdmacm \
                   )

void* test_md::alloc_thread(void *arg)
{
    volatile int *stop_flag = (int*)arg;

    while (!*stop_flag) {
        int count = ucs::rand() % 100;
        ucs::ptr_vector<void> buffers;
        for (int i = 0; i < count; ++i) {
            // allocate via malloc(), because ptr_vector<void>::release()
            // method specialization uses free() to release a memory obtained
            // for an element
            buffers.push_back(malloc(ucs::rand() % (256 * UCS_KBYTE)));
        }
    }
    return NULL;
}

ucs_status_t test_md::reg_mem(unsigned flags, void *address, size_t length,
                              uct_mem_h *memh_p, ucs_memory_type_t mem_type)
{
    /* Register memory respecting MD reg_alignment */
    ucs_align_ptr_range(&address, &length, md_attr().reg_alignment);

    uct_md_mem_reg_params_t reg_params;

    reg_params.field_mask = UCT_MD_MEM_REG_FIELD_FLAGS |
                            UCT_MD_MEM_REG_FIELD_MEM_TYPE;
    reg_params.flags      = flags;
    reg_params.mem_type   = mem_type;

    return uct_md_mem_reg_v2(md(), address, length, &reg_params, memh_p);
}

void test_md::test_reg_mem(unsigned access_mask,
                           unsigned invalidate_flag)
{
    static const size_t size = 1 * UCS_MBYTE;

    uct_mem_h memh;
    void *ptr;
    ucs_status_t status;
    uct_md_mem_dereg_params_t params;

    if ((access_mask & UCT_MD_MEM_ACCESS_REMOTE_ATOMIC) && is_bf_arm()) {
        UCS_TEST_MESSAGE << "FIXME: AMO reg key bug on BF device, skipping";
        return;
    }

    ptr    = malloc(size);
    status = reg_mem(access_mask, ptr, size, &memh);
    ASSERT_UCS_OK(status);

    comp().comp.func   = dereg_cb;
    comp().comp.count  = 1;
    comp().comp.status = UCS_OK;
    comp().self        = this;
    params.memh        = memh;
    params.flags       = UCT_MD_MEM_DEREG_FLAG_INVALIDATE;
    params.comp        = &comp().comp;

    if (!check_invalidate_support(access_mask)) {
        params.field_mask = UCT_MD_MEM_DEREG_FIELD_COMPLETION |
                            UCT_MD_MEM_DEREG_FIELD_FLAGS |
                            UCT_MD_MEM_DEREG_FIELD_MEMH;
        status            = uct_md_mem_dereg_v2(md(), &params);
        ASSERT_UCS_STATUS_EQ(UCS_ERR_UNSUPPORTED, status);

        params.field_mask = UCT_MD_MEM_DEREG_FIELD_MEMH;
        status            = uct_md_mem_dereg_v2(md(), &params);
    } else {
        params.field_mask = UCT_MD_MEM_DEREG_FIELD_COMPLETION;
        status            = uct_md_mem_dereg_v2(md(), &params);
        ASSERT_UCS_STATUS_EQ(UCS_ERR_INVALID_PARAM, status);

        params.field_mask = UCT_MD_MEM_DEREG_FIELD_COMPLETION |
                            UCT_MD_MEM_DEREG_FIELD_FLAGS;
        status            = uct_md_mem_dereg_v2(md(), &params);
        ASSERT_UCS_STATUS_EQ(UCS_ERR_INVALID_PARAM, status);

        params.field_mask = UCT_MD_MEM_DEREG_FIELD_MEMH |
                            UCT_MD_MEM_DEREG_FIELD_FLAGS;
        status            = uct_md_mem_dereg_v2(md(), &params);
        ASSERT_UCS_STATUS_EQ(UCS_ERR_INVALID_PARAM, status);

        params.field_mask = UCT_MD_MEM_DEREG_FIELD_MEMH |
                            UCT_MD_MEM_DEREG_FIELD_COMPLETION |
                            UCT_MD_MEM_DEREG_FIELD_FLAGS;
        status            = uct_md_mem_dereg_v2(md(), &params);
        ASSERT_UCS_STATUS_EQ(UCS_ERR_INVALID_PARAM, status);

        std::vector<uint8_t> rkey(md_attr().rkey_packed_size);
        uct_md_mkey_pack_params_t pack_params;
        pack_params.field_mask = UCT_MD_MKEY_PACK_FIELD_FLAGS;
        pack_params.flags      = invalidate_flag;
        status = uct_md_mkey_pack_v2(md(), memh, ptr, size, &pack_params,
                                     rkey.data());
        EXPECT_UCS_OK(status);

        status = uct_md_mem_dereg_v2(md(), &params);
    }

    EXPECT_UCS_OK(status);
    free(ptr);
}


std::vector<test_md_param> test_md::enum_mds(const std::string& cmpt_name) {

    std::vector<md_resource> md_resources = enum_md_resources();

    std::vector<test_md_param> result;
    for (std::vector<md_resource>::iterator iter = md_resources.begin();
         iter != md_resources.end(); ++iter) {
        if (iter->cmpt_attr.name == cmpt_name) {
            result.push_back(test_md_param());
            result.back().component = iter->cmpt;
            result.back().md_name   = iter->rsc_desc.md_name;
        }
    }

    return result;
}

test_md::test_md()
{
    UCS_TEST_CREATE_HANDLE(uct_md_config_t*, m_md_config,
                           (void (*)(uct_md_config_t*))uct_config_release,
                           uct_md_config_read, GetParam().component, NULL, NULL);
    memset(&m_md_attr, 0, sizeof(m_md_attr));
    /* coverity[uninit_member] */
}

bool test_md::check_invalidate_support(unsigned reg_flags) const
{
    return (reg_flags & md_flags_remote_rma) ?
           check_caps(UCT_MD_FLAG_INVALIDATE_RMA) :
           (reg_flags & UCT_MD_MEM_ACCESS_REMOTE_ATOMIC) ?
           check_caps(UCT_MD_FLAG_INVALIDATE_AMO) : false;
};

bool test_md::is_bf_arm() const
{
    if ((ucs_arch_get_cpu_model() == UCS_CPU_MODEL_ARM_AARCH64) &&
        (std::string("ib") == md_attr().component_name)) {
#if HAVE_IB
        uct_ib_md_t *ib_md = (uct_ib_md_t*)md();
        if (ib_md->dev.pci_id.device == 0xa2d6) {
            // BlueField 2
            return true;
        }
#endif
    }

    return false;
}

void test_md::open_md(ucs::handle<uct_md_h> &md) const
{
    UCS_TEST_CREATE_HANDLE(uct_md_h, md, uct_md_close, uct_md_open,
                           GetParam().component, GetParam().md_name.c_str(),
                           m_md_config);
}

void test_md::init()
{
    ucs::test_base::init();
    ASSERT_NO_FATAL_FAILURE(open_md(m_md));

    m_md_attr.field_mask = UCT_MD_ATTR_FIELD_ALL;
    ucs_status_t status  = uct_md_query_v2(m_md, &m_md_attr);
    ASSERT_UCS_OK(status);

    check_skip_test();
}

void test_md::cleanup()
{
    m_md.reset();
    ucs::test_base::cleanup();
}

void test_md::modify_config(const std::string& name, const std::string& value,
                            modify_config_mode_t mode)
{
    ucs_status_t status = uct_config_modify(m_md_config, name.c_str(), value.c_str());
    if (status == UCS_ERR_NO_ELEM) {
        return ucs::test_base::modify_config(name, value, mode);
    } else {
        ASSERT_UCS_OK(status);
    }
}

bool test_md::check_caps(uint64_t flags) const
{
    return ((md() == nullptr) || ucs_test_all_flags(m_md_attr.flags, flags));
}

bool test_md::check_reg_mem_type(ucs_memory_type_t mem_type)
{
    return ((md() == nullptr) || (check_caps(UCT_MD_FLAG_REG) &&
                (m_md_attr.reg_mem_types & UCS_BIT(mem_type))));
}

bool test_md::check_alloc_mem_type(ucs_memory_type_t mem_type)
{
    return ((md() == nullptr) || (check_caps(UCT_MD_FLAG_ALLOC) &&
                (m_md_attr.alloc_mem_types & UCS_BIT(mem_type))));
}

/* The MD advertises dmabuf export per memory type, but the device can still
 * refuse it, as it does under an MPS MLOPart device */
bool test_md::check_dmabuf_export(ucs_memory_type_t mem_type)
{
    bool exported;

    if (!(m_md_attr.dmabuf_mem_types & UCS_BIT(mem_type)) ||
        !mem_buffer::is_mem_type_supported(mem_type)) {
        return false;
    }

    return (mem_buffer::query_dmabuf_export(md(), mem_type, &exported) ==
            UCS_OK) && exported;
}

/* Under an MPS MLOPart device the driver allocates no GDR capable memory and
 * refuses to export it as a dmabuf, which is what leaves it unregistrable.
 * Gate on that driver property rather than on the flag the guarded tests
 * assert, so a regression in the registrability detection fails them instead
 * of skipping them. */
bool test_md::check_registrable(ucs_memory_type_t mem_type)
{
    /* Skip conditions are evaluated before the memory domain is opened, and
     * again from init() once it is */
    if (md() == nullptr) {
        return true;
    }

    if (!(m_md_attr.access_mem_types & UCS_BIT(mem_type)) ||
        !mem_buffer::is_mem_type_supported(mem_type)) {
        return false;
    }

    return (mem_type != UCS_MEMORY_TYPE_CUDA) ||
           mem_buffer::cuda_mem_is_gdr_capable();
}

void test_md::alloc_memory(void **address, size_t size, char *fill_buffer,
                           ucs_memory_type_t mem_type)
{
    *address = mem_buffer::allocate(size, mem_type);
    if (fill_buffer) {
        mem_buffer::copy_to(*address, fill_buffer, size, mem_type);
    }
}

void test_md::check_memory(void *address, void *expect, size_t size,
                           ucs_memory_type_t mem_type)
{
    EXPECT_TRUE(mem_buffer::compare(expect, address, size, mem_type));
}

void test_md::check_mem_query_exact_range(void *address, size_t length)
{
    uct_md_mem_attr_t mem_attr;

    mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_BASE_ADDRESS |
                          UCT_MD_MEM_ATTR_FIELD_ALLOC_LENGTH;
    ASSERT_UCS_OK(uct_md_mem_query(md(), address, length, &mem_attr));

    EXPECT_EQ(address, mem_attr.base_address);
    EXPECT_EQ(length, mem_attr.alloc_length);
}

void test_md::free_memory(void *address, ucs_memory_type_t mem_type)
{
    mem_buffer::release(address, mem_type);
}

bool test_md::is_device_detected(ucs_memory_type_t mem_type)
{
    return (mem_type != UCS_MEMORY_TYPE_ROCM) &&
           (mem_type != UCS_MEMORY_TYPE_ROCM_MANAGED) &&
           (mem_type != UCS_MEMORY_TYPE_CUDA_MANAGED) &&
           (mem_type != UCS_MEMORY_TYPE_ZE_HOST) &&
           (mem_type != UCS_MEMORY_TYPE_ZE_DEVICE) &&
           (mem_type != UCS_MEMORY_TYPE_ZE_MANAGED);
}

void test_md::dereg_cb(uct_completion_t *comp)
{
    test_md_comp_t *md_comp = ucs_container_of(comp, test_md_comp_t, comp);

    md_comp->self->m_comp_count++;
}

UCS_TEST_SKIP_COND_P(test_md, rkey_ptr, !check_caps(UCT_MD_FLAG_RKEY_PTR)) {
    uct_md_h md_ref                       = md();
    uct_md_mkey_pack_params_t pack_params = {};
    void *ptr                             = nullptr;
    size_t size;
    void *rkey_buffer;
    ucs_status_t status;
    unsigned *rva, *lva;
    uct_allocated_memory_t mem;
    uct_rkey_bundle_t rkey_bundle;
    unsigned mt;
    uct_mem_h memh;
    ucs_memory_type_t mem_type;

    /* allocate rkey buffer once for all iterations */
    rkey_buffer = malloc(md_attr().rkey_packed_size);
    if (rkey_buffer == nullptr) {
        GTEST_FAIL();
    }

    ucs_for_each_bit(mt, md_attr().reg_mem_types | md_attr().alloc_mem_types) {
        ucs_assert(mt < UCS_MEMORY_TYPE_LAST); /* for coverity */
        UCS_TEST_MESSAGE << "rkey_ptr test for memory type "
                         << ucs_memory_type_names[mt];
        mem_type = static_cast<ucs_memory_type_t>(mt);
        size     = sizeof(unsigned) * UCS_MBYTE;
        if (check_alloc_mem_type(mem_type)) {
            // allocate registered memory using md alloc
            uct_alloc_method_t method = UCT_ALLOC_METHOD_MD;
            uct_mem_alloc_params_t params;

            rva               = nullptr;
            params.field_mask = UCT_MEM_ALLOC_PARAM_FIELD_FLAGS |
                                UCT_MEM_ALLOC_PARAM_FIELD_ADDRESS |
                                UCT_MEM_ALLOC_PARAM_FIELD_MEM_TYPE |
                                UCT_MEM_ALLOC_PARAM_FIELD_MDS |
                                UCT_MEM_ALLOC_PARAM_FIELD_NAME;
            params.flags      = UCT_MD_MEM_ACCESS_ALL;
            params.name       = "test";
            params.mem_type   = mem_type;
            params.mds.mds    = &md_ref;
            params.mds.count  = 1;
            params.address    = (void*)rva;
            status            = uct_mem_alloc(size, &method, 1, &params, &mem);
            ASSERT_UCS_OK(status);
            EXPECT_LE(sizeof(unsigned) * UCS_MBYTE, mem.length);
            size = mem.length;
            rva  = static_cast<unsigned*>(mem.address);
            memh = mem.memh;
        } else {
            // allocate memory using system allocator and register it
            alloc_memory(&ptr, size, nullptr, mem_type);
            rva = static_cast<unsigned *>(ptr);
            ASSERT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_ALL, ptr, size, &memh,
                                  mem_type));
        }

        // pack
        status = uct_md_mkey_pack_v2(md(), memh, rva, size, &pack_params,
                                     rkey_buffer);
        ASSERT_UCS_OK(status);
        // unpack
        status = uct_rkey_unpack(GetParam().component, rkey_buffer, &rkey_bundle);
        ASSERT_UCS_OK(status);
        // get direct ptr
        status = uct_rkey_ptr(GetParam().component, &rkey_bundle, (uintptr_t)rva,
                              (void **)&lva);
        ASSERT_UCS_OK(status);

        const size_t nelems = size / sizeof(unsigned);
        std::vector<unsigned> host(nelems);
        // check_direct_access read
        for (size_t i = 0; i < nelems; ++i) {
            host[i] = static_cast<unsigned>(i);
        }

        mem_buffer::copy_to(rva, host.data(), size, mem_type);
        EXPECT_TRUE(mem_buffer::compare(host.data(), lva, size,
                                        UCS_MEMORY_TYPE_HOST, mem_type));
        // check_direct_access write
        for (size_t i = 0; i < nelems; ++i) {
            host[i] = static_cast<unsigned>(nelems - i);
        }

        mem_buffer::copy_to(lva, host.data(), size, mem_type);
        EXPECT_TRUE(mem_buffer::compare(host.data(), rva, size,
                                        UCS_MEMORY_TYPE_HOST, mem_type));

        if (check_alloc_mem_type(mem_type)) {
            uct_mem_free(&mem);
        } else {
            EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh));
            free_memory(ptr, mem_type);
        }

        uct_rkey_release(GetParam().component, &rkey_bundle);
    }

    free(rkey_buffer);
}

static ucs_log_func_rc_t
ignore_alloc_failure_log_handler(const char *file, unsigned line,
                                 const char *function, ucs_log_level_t level,
                                 const ucs_log_component_config_t *comp_conf,
                                 const char *message, va_list ap)
{
    const std::vector<std::string> err_logs =
            {"failed to allocate", "exceeds maximal supported size"};

    for (const auto &err_log : err_logs) {
        if (std::string(message).find(err_log) != std::string::npos) {
            /* Ignore no resource errors */
            return UCS_LOG_FUNC_RC_STOP;
        }
    }

    return UCS_LOG_FUNC_RC_CONTINUE;
}

UCS_TEST_SKIP_COND_P(test_md, alloc,
                     !check_caps(UCT_MD_FLAG_ALLOC)) {
    const unsigned iterations     = 300;
    uct_md_h md_ref               = md();
    uct_alloc_method_t method     = UCT_ALLOC_METHOD_MD;
    unsigned num_alloc_failures   = 0;
    const auto max_alloc          = md_attr().max_alloc;
    auto max_size                 = ucs_max(max_alloc / 8,
                                            ucs_min(max_alloc, 1024));

    std::vector<char> key(md_attr().rkey_packed_size);
    size_t size, orig_size;
    ucs_status_t status;
    void *address;
    unsigned mem_type;
    double timeout;
    ucs_time_t deadline;
    uct_allocated_memory_t mem;
    uct_mem_alloc_params_t alloc_params;
    uct_md_mkey_pack_params_t pack_params;

    alloc_params.field_mask = UCT_MEM_ALLOC_PARAM_FIELD_FLAGS |
                              UCT_MEM_ALLOC_PARAM_FIELD_ADDRESS |
                              UCT_MEM_ALLOC_PARAM_FIELD_MEM_TYPE |
                              UCT_MEM_ALLOC_PARAM_FIELD_MDS |
                              UCT_MEM_ALLOC_PARAM_FIELD_NAME;
    alloc_params.flags      = UCT_MD_MEM_ACCESS_ALL;
    alloc_params.name       = "test";
    alloc_params.mds.mds    = &md_ref;
    alloc_params.mds.count  = 1;

    /* We want to test memory leak for both atomic_rkey and indirect_rkey */
    pack_params.field_mask = UCT_MD_MKEY_PACK_FIELD_FLAGS;
    pack_params.flags      = UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA |
                             UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO;

    max_size               = ucs_min(max_size, 63356);
    max_size               = ucs_align_down_pow2(max_size, sizeof(size_t));

    ucs_for_each_bit(mem_type, md_attr().alloc_mem_types) {
        /* Other processes on the host may hold all device memory for a while */
        timeout  = (mem_type == UCS_MEMORY_TYPE_RDMA) ? 30.0 : 0.0;
        deadline = ucs_get_time() + ucs_time_from_sec(timeout);
        for (unsigned i = 0; i < iterations; ++i) {
            size = orig_size = ucs::rand() % max_size;
            if (size == 0) {
                continue;
            }

            address               = NULL;
            alloc_params.address  = address;
            alloc_params.mem_type = (ucs_memory_type_t)mem_type;

            ucs_log_push_handler(ignore_alloc_failure_log_handler);
            for (;;) {
                status = uct_mem_alloc(size, &method, 1, &alloc_params, &mem);
                if ((status != UCS_ERR_NO_MEMORY) ||
                    (ucs_get_time() >= deadline)) {
                    break;
                }

                usleep(ucs::rand_range(10000));
            }
            ucs_log_pop_handler();

            if (status == UCS_ERR_NO_MEMORY) {
                num_alloc_failures++;
                continue;
            }

            EXPECT_GT(mem.length, 0ul);
            address = mem.address;
            size    = mem.length;

            ASSERT_UCS_OK(status);
            EXPECT_GE(size, orig_size);
            EXPECT_TRUE(address != NULL);
            EXPECT_TRUE(mem.memh != UCT_MEM_HANDLE_NULL);

            if (mem_type == UCS_MEMORY_TYPE_HOST) {
                memset(address, 0xBB, size);
            }

            if (md_attr().rkey_packed_size != 0) {
                status = uct_md_mkey_pack_v2(md(), mem.memh, address, size,
                                             &pack_params, key.data());
                ASSERT_UCS_OK(status);
            }

            uct_mem_free(&mem);
        }

        EXPECT_LT((double)num_alloc_failures / iterations, 0.5)
                << "Too many OUT_OF_RESOURCE failures";
    }
}

UCS_TEST_P(test_md, mem_type_detect_mds) {
    const size_t buffer_size = 1024;
    size_t slice_offset;
    size_t slice_length;
    ucs_status_t status;
    int alloc_mem_type;
    void *address;

    if (!md_attr().detect_mem_types) {
        UCS_TEST_SKIP_R("MD can't detect any memory types");
    }

    ucs_for_each_bit(alloc_mem_type, md_attr().detect_mem_types) {
        ucs_assert(alloc_mem_type < UCS_MEMORY_TYPE_LAST); /* for coverity */

        alloc_memory(&address, buffer_size, NULL,
                     static_cast<ucs_memory_type_t>(alloc_mem_type));

        /* test legacy detect_memory_type API */
        ucs_memory_type_t detected_mem_type;
        status = uct_md_detect_memory_type(md(), address, buffer_size,
                                           &detected_mem_type);
        ASSERT_UCS_OK(status);
        EXPECT_EQ(alloc_mem_type, detected_mem_type);

        /* test mem_query API */
        uct_md_mem_attr_t mem_attr;
        mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE     |
                              UCT_MD_MEM_ATTR_FIELD_SYS_DEV      |
                              UCT_MD_MEM_ATTR_FIELD_BASE_ADDRESS |
                              UCT_MD_MEM_ATTR_FIELD_ALLOC_LENGTH;

        for (unsigned i = 0; i < 300; i++) {
            slice_offset = ucs::rand() % buffer_size;
            slice_length = ucs::rand() % buffer_size;

            if (slice_length == 0) {
                continue;
            }

            status = uct_md_mem_query(md(),
                                      UCS_PTR_BYTE_OFFSET(address,
                                                          slice_offset),
                                      slice_length, &mem_attr);
            ASSERT_UCS_OK(status);
            EXPECT_EQ(alloc_mem_type, mem_attr.mem_type);
            if ((alloc_mem_type == UCS_MEMORY_TYPE_CUDA) ||
                (alloc_mem_type == UCS_MEMORY_TYPE_ROCM) ||
                (alloc_mem_type == UCS_MEMORY_TYPE_ZE_HOST) ||
                (alloc_mem_type == UCS_MEMORY_TYPE_ZE_DEVICE) ||
                (alloc_mem_type == UCS_MEMORY_TYPE_ZE_MANAGED) ||
                (alloc_mem_type == UCS_MEMORY_TYPE_RDU)) {
                /* ROCm HSA may round sizeInBytes up to a page, and the test
                 * allocates RDU buffers with extra space */
                if ((alloc_mem_type == UCS_MEMORY_TYPE_ROCM) ||
                    (alloc_mem_type == UCS_MEMORY_TYPE_RDU)) {
                    EXPECT_GE(mem_attr.alloc_length, buffer_size);
                } else {
                    EXPECT_EQ(buffer_size, mem_attr.alloc_length);
                }
                EXPECT_EQ(address, mem_attr.base_address);
            } else {
                EXPECT_EQ(slice_length, mem_attr.alloc_length);
                EXPECT_EQ(UCS_PTR_BYTE_OFFSET(address, slice_offset),
                          mem_attr.base_address);
            }
        }

        /* print memory type and dev name */
        mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_SYS_DEV;
        status = uct_md_mem_query(md(), address, buffer_size, &mem_attr);
        ASSERT_UCS_OK(status);

        const char *dev_name = ucs_topo_sys_device_get_name(mem_attr.sys_dev);
        UCS_TEST_MESSAGE << ucs_memory_type_names[alloc_mem_type] << ": "
                         << "sys_dev[" << static_cast<int>(mem_attr.sys_dev)
                         << "] (" << dev_name << ")";

        free_memory(address, static_cast<ucs_memory_type_t>(alloc_mem_type));
    }
}

UCS_TEST_P(test_md, query_stream_ordered_mem_types) {
    uct_md_attr_v2_t attr = {};

    attr.field_mask               = UCT_MD_ATTR_FIELD_FLAGS;
    attr.stream_ordered_mem_types = UINT64_MAX;
    ASSERT_UCS_OK(uct_md_query_v2(md(), &attr));
    EXPECT_EQ(UINT64_MAX, attr.stream_ordered_mem_types);

    attr.field_mask = UCT_MD_ATTR_FIELD_STREAM_ORDERED_MEM_TYPES;
    ASSERT_UCS_OK(uct_md_query_v2(md(), &attr));
    EXPECT_EQ(md_attr().stream_ordered_mem_types,
              attr.stream_ordered_mem_types);
}

UCS_TEST_P(test_md, mem_query) {
    ASSERT_GT(md_attr().reg_alignment, 0);

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        if (!(md_attr().detect_mem_types & UCS_BIT(mem_type))) {
            continue;
        }

        mem_buffer mem_buf(4 * UCS_KBYTE, mem_type);
        uct_md_mem_attr_t mem_attr = {};

        mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE |
                              UCT_MD_MEM_ATTR_FIELD_SYS_DEV;
        ucs_status_t status = uct_md_mem_query(md(), mem_buf.ptr(),
                                               mem_buf.size(), &mem_attr);
        ASSERT_UCS_OK(status);
        EXPECT_EQ(mem_type, mem_attr.mem_type);
        if (is_device_detected(mem_attr.mem_type)) {
            EXPECT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, mem_attr.sys_dev);
        }

        UCS_TEST_MESSAGE << ucs_memory_type_names[mem_type] << ": "
                         << ucs_topo_sys_device_get_name(mem_attr.sys_dev);
    }
}

UCS_TEST_P(test_md, sys_device) {
    uct_tl_resource_desc_t *tl_resources;
    unsigned num_tl_resources;

    ucs_status_t status = uct_md_query_tl_resources(md(), &tl_resources,
                                                    &num_tl_resources);
    ASSERT_UCS_OK(status);

    for (unsigned i = 0; i < num_tl_resources; ++i) {
        const char *sysdev_name = ucs_topo_sys_device_get_name(
                tl_resources[i].sys_device);
        ASSERT_TRUE(sysdev_name != NULL);
        UCS_TEST_MESSAGE << tl_resources[i].dev_name << ": " << sysdev_name;

        /* Expect 0 latency and infinite bandwidth within same device */
        ucs_sys_dev_distance_t distance;
        status = ucs_topo_get_distance(tl_resources[i].sys_device,
                                       tl_resources[i].sys_device, &distance);
        ASSERT_UCS_OK(status);
        EXPECT_NEAR(distance.latency, 0, 1e-9);
        EXPECT_GT(distance.bandwidth, 1e12);

        /* Expect real device detection on IB transports */
        if (!strcmp(md_attr().component_name, "ib")) {
            EXPECT_NE(UCS_SYS_DEVICE_ID_UNKNOWN, tl_resources[i].sys_device);
        }
    }

    uct_release_tl_resource_list(tl_resources);
}

UCS_TEST_SKIP_COND_P(test_md, reg,
                     !check_caps(UCT_MD_FLAG_REG)) {
    size_t size;
    ucs_status_t status;
    void *address;
    uct_mem_h memh;

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        if (!(md_attr().reg_mem_types & UCS_BIT(mem_type))) {
            UCS_TEST_MESSAGE << mem_buffer::mem_type_name(mem_type) << " memory "
                             << "registration is not supported by "
                             << GetParam().md_name;
            continue;
        }

        for (unsigned i = 0; i < 300; ++i) {
            size = ucs::rand() % 65536;
            if (size == 0) {
                continue;
            }

            std::vector<char> fill_buffer(size, 0);
            ucs::fill_random(fill_buffer);

            alloc_memory(&address, size, &fill_buffer[0], mem_type);

            status = reg_mem(UCT_MD_MEM_ACCESS_ALL, address, size, &memh,
                             mem_type);

            ASSERT_UCS_OK(status);
            ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);
            check_memory(address, &fill_buffer[0], size, mem_type);

            status = uct_md_mem_dereg(md(), memh);
            ASSERT_UCS_OK(status);
            check_memory(address, &fill_buffer[0], size, mem_type);

            free_memory(address, mem_type);

        }
    }
}

UCS_TEST_SKIP_COND_P(test_md, reg_perf,
                     !check_caps(UCT_MD_FLAG_REG)) {
    static const unsigned count = 10000;
    ucs_status_t status;
    void *ptr;

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        if (!(md_attr().reg_mem_types & UCS_BIT(mem_type))) {
            UCS_TEST_MESSAGE << mem_buffer::mem_type_name(mem_type) << " memory "
                             << " registration is not supported by "
                             << GetParam().md_name;
            continue;
        }
        for (size_t size = 4 * UCS_KBYTE; size <= 4 * UCS_MBYTE; size *= 2) {
            alloc_memory(&ptr, size, NULL, mem_type);

            ucs_time_t start_time = ucs_get_time();
            ucs_time_t end_time = start_time;

            unsigned n = 0;
            while (n < count) {
                uct_mem_h memh;
                status = reg_mem(UCT_MD_MEM_ACCESS_ALL, ptr, size, &memh,
                                 mem_type);
                ASSERT_UCS_OK(status);
                ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);

                status = uct_md_mem_dereg(md(), memh);
                ASSERT_UCS_OK(status);

                ++n;
                end_time = ucs_get_time();

                if (end_time - start_time > ucs_time_from_sec(1.0)) {
                    break;
                }
            }

            UCS_TEST_MESSAGE << GetParam().md_name << ": Registration time for " <<
                ucs_memory_type_names[mem_type] << " memory " << size << " bytes: " <<
                long(ucs_time_to_nsec(end_time - start_time) / n) << " ns";

            free_memory(ptr, mem_type);
        }
    }
}

void test_md::test_reg_advise(size_t size, size_t advise_size,
                              size_t advice_offset, bool check_non_blocking)
{
    ssize_t vmpin_before, vmpin_after;
    ucs_status_t status;
    void *address;
    uct_mem_h memh;

    if (check_non_blocking) {
        if (!(md_attr().reg_nonblock_mem_types & UCS_BIT(UCS_MEMORY_TYPE_HOST))) {
            UCS_TEST_SKIP_R("MD does not support non-blocking registration");
        }

        vmpin_before = ucs::get_proc_self_status_field("VmPin");
        ASSERT_NE(vmpin_before, -1);
    }

    address = malloc(size);
    ASSERT_TRUE(address != NULL);

    status = uct_md_mem_reg(md(), address, size,
                            UCT_MD_MEM_FLAG_NONBLOCK|UCT_MD_MEM_ACCESS_ALL,
                            &memh);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);
    if (check_non_blocking) {
        vmpin_after = ucs::get_proc_self_status_field("VmPin");
        ASSERT_EQ(vmpin_before, vmpin_after);
    }

    if (advise_size) {
        status = uct_md_mem_advise(md(), memh,
                                   UCS_PTR_BYTE_OFFSET(address, advice_offset),
                                   advise_size, UCT_MADV_WILLNEED);
        EXPECT_UCS_OK(status);
    }

    status = uct_md_mem_dereg(md(), memh);
    EXPECT_UCS_OK(status);
    free(address);
}

UCS_TEST_SKIP_COND_P(test_md, reg_advise,
                     !check_caps(UCT_MD_FLAG_REG | UCT_MD_FLAG_ADVISE))
{
    test_reg_advise(128 * UCS_MBYTE, 32 * UCS_KBYTE, 7);
}

void test_md::test_alloc_advise(ucs_memory_type_t mem_type)
{
    constexpr size_t orig_size          = 128 * UCS_MBYTE;
    constexpr size_t advise_size        = 32 * UCS_KBYTE;
    constexpr uct_alloc_method_t method = UCT_ALLOC_METHOD_MD;
    void *address                       = NULL;
    uct_md_h md_ref                     = md();
    size_t size;
    ucs_status_t status;
    uct_allocated_memory_t mem;
    uct_mem_alloc_params_t params;

    params.field_mask = UCT_MEM_ALLOC_PARAM_FIELD_FLAGS |
                        UCT_MEM_ALLOC_PARAM_FIELD_ADDRESS |
                        UCT_MEM_ALLOC_PARAM_FIELD_MEM_TYPE |
                        UCT_MEM_ALLOC_PARAM_FIELD_MDS |
                        UCT_MEM_ALLOC_PARAM_FIELD_NAME;
    params.flags      = UCT_MD_MEM_FLAG_NONBLOCK | UCT_MD_MEM_ACCESS_ALL;
    params.name       = "test";
    params.mem_type   = mem_type;
    params.address    = address;
    params.mds.mds    = &md_ref;
    params.mds.count  = 1;

    status  = uct_mem_alloc(orig_size, &method, 1, &params, &mem);
    address = mem.address;
    size    = mem.length;
    ASSERT_UCS_OK(status);
    EXPECT_GE(size, orig_size);
    EXPECT_TRUE(address != NULL);
    EXPECT_TRUE(mem.memh != UCT_MEM_HANDLE_NULL);

    status = uct_md_mem_advise(md(), mem.memh, (char*)address + 7, advise_size,
                               UCT_MADV_WILLNEED);
    EXPECT_UCS_OK(status);

    memset(address, 0xBB, size);
    uct_mem_free(&mem);
}

UCS_TEST_SKIP_COND_P(test_md, alloc_advise,
                     !check_caps(UCT_MD_FLAG_ALLOC | UCT_MD_FLAG_ADVISE))
{
    uint64_t mem_types = md_attr().alloc_mem_types & md_attr().access_mem_types;
    uint32_t mem_type;

    ucs_for_each_bit(mem_type, mem_types) {
        test_alloc_advise(static_cast<ucs_memory_type_t>(mem_type));
    }
}

/*
 * reproduce issue #1284, main thread is registering memory while another thread
 * allocates and releases memory.
 */
UCS_TEST_SKIP_COND_P(test_md, reg_multi_thread,
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST)) {
    ucs_status_t status;
    pthread_t thread_id;
    int stop_flag = 0;
    pthread_create(&thread_id, NULL, alloc_thread, &stop_flag);

    ucs_time_t start_time = ucs_get_time();
    while (ucs_get_time() - start_time < ucs_time_from_sec(0.5)) {
        const size_t size = (ucs::rand() % 65536) + 1;

        void *buffer = malloc(size);
        ASSERT_TRUE(buffer != NULL);

        uct_mem_h memh;
        status = uct_md_mem_reg(md(), buffer, size,
                                UCT_MD_MEM_FLAG_NONBLOCK|
                                UCT_MD_MEM_ACCESS_ALL,
                                &memh);
        ASSERT_UCS_OK(status, << " buffer=" << buffer << " size=" << size);
        ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);

        sched_yield();

        status = uct_md_mem_dereg(md(), memh);
        EXPECT_UCS_OK(status);
        free(buffer);
    }

    stop_flag = 1;
    pthread_join(thread_id, NULL);
}

UCS_TEST_P(test_md, sockaddr_accessibility) {
    ucs_sock_addr_t sock_addr;
    struct ifaddrs *ifaddr, *ifa;

    /* currently we don't have MDs with deprecated capability */
    ASSERT_FALSE(check_caps(UCT_MD_FLAG_SOCKADDR));
    ASSERT_NE(NULL, uintptr_t(md()));
    ASSERT_TRUE(getifaddrs(&ifaddr) != -1);
    /* go through a linked list of available interfaces */
    for (ifa = ifaddr; ifa != NULL; ifa = ifa->ifa_next) {
        if (!ucs::is_interface_usable(ifa)) {
            continue;
        }

        sock_addr.addr = ifa->ifa_addr;
        UCS_TEST_MESSAGE << "Testing " << ifa->ifa_name << " with "
                         << ucs::sockaddr_to_str(ifa->ifa_addr);
        ASSERT_FALSE(uct_md_is_sockaddr_accessible(md(), &sock_addr,
                                                   UCT_SOCKADDR_ACC_LOCAL));
        ASSERT_FALSE(uct_md_is_sockaddr_accessible(md(), &sock_addr,
                                                   UCT_SOCKADDR_ACC_REMOTE));
    }
    freeifaddrs(ifaddr);
}

/* This test registers region N times and later deregs it N/2 times and
 * invalidates N/2 times - mix multiple dereg and invalidate calls.
 * Guarantee that all packed keys are unique. */
UCS_TEST_SKIP_COND_P(test_md, invalidate,
                     !check_caps(UCT_MD_FLAG_INVALIDATE) ||
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST))
{
    static const size_t size       = 1 * UCS_MBYTE;
    const int limit                = 64;
    static const unsigned md_flags = UCT_MD_MEM_ACCESS_REMOTE_PUT |
                                     UCT_MD_MEM_ACCESS_REMOTE_GET;
    std::vector<uct_mem_h> memhs;
    std::set<uint64_t> keys_set;
    uct_mem_h memh;
    void *ptr;
    size_t mem_reg_count; /* how many mem_reg operations to apply */
    size_t iter;
    ucs_status_t status;
    uct_md_mem_dereg_params_t dereg_params;
    uct_md_mkey_pack_params_t pack_params;
    uint64_t key;

    comp().comp.func        = dereg_cb;
    comp().comp.status      = UCS_OK;
    comp().self             = this;
    ptr                     = malloc(size);
    dereg_params.field_mask = UCT_MD_MEM_DEREG_FIELD_FLAGS |
                              UCT_MD_MEM_DEREG_FIELD_MEMH |
                              UCT_MD_MEM_DEREG_FIELD_COMPLETION;
    dereg_params.comp       = &comp().comp;
    pack_params.field_mask  = UCT_MD_MKEY_PACK_FIELD_FLAGS;
    pack_params.flags       = UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA;

    for (mem_reg_count = 1; mem_reg_count < limit; mem_reg_count++) {
        comp().comp.count = (mem_reg_count + 1) / 2;
        m_comp_count = 0;

        status = reg_mem(md_flags, ptr, size, &memh);
        ASSERT_UCS_OK(status);
        memhs.push_back(memh);

        status = uct_md_mkey_pack_v2(md(), memh, ptr, size, &pack_params, &key);
        ASSERT_UCS_OK(status);

        bool is_unique = keys_set.insert(key).second;
        ASSERT_TRUE(is_unique) << keys_set.size()
                               << "-th key is not unique";

        for (iter = 1; iter < mem_reg_count; iter++) {
            status = reg_mem(md_flags, ptr, size, &memh);
            ASSERT_UCS_OK(status);
            memhs.push_back(memh);

            status = uct_md_mkey_pack_v2(md(), memh, ptr, size, &pack_params,
                                         &key);
            ASSERT_UCS_OK(status);
        }

        /* mix dereg and dereg(invalidate) operations */
        for (iter = 0; iter < mem_reg_count; iter++) {
            memh = memhs.back();
            /* on half of iteration invalidate handle, make sure that in
             * last iteration dereg will be called with invalidation, so
             * completion will be called on last iteration only */
            ASSERT_EQ(0, m_comp_count);
            if ((iter & 1) != (mem_reg_count & 1)) {
                dereg_params.flags = UCT_MD_MEM_DEREG_FLAG_INVALIDATE;
            } else {
                dereg_params.flags = 0;
            }

            dereg_params.memh = memh;
            status            = uct_md_mem_dereg_v2(md(), &dereg_params);
            ASSERT_UCS_OK(status);
            memhs.pop_back();
        }

        ASSERT_TRUE(memhs.empty());
        EXPECT_EQ(1, m_comp_count);
    }

    free(ptr);
}

UCS_TEST_SKIP_COND_P(test_md, reg_bad_arg,
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST) ||
                     !ENABLE_PARAMS_CHECK)
{
    uct_mem_h memh;
    ucs_status_t status;

    status = reg_mem(UCT_MD_MEM_FLAG_HIDE_ERRORS, NULL, 0, &memh);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);

    status = reg_mem(UCT_MD_MEM_FLAG_HIDE_ERRORS | UCT_MD_MEM_FLAG_FIXED, NULL,
                     0, &memh);
    EXPECT_EQ(UCS_ERR_INVALID_PARAM, status);
}

UCS_TEST_SKIP_COND_P(test_md, dereg_bad_arg,
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST) ||
                     !ENABLE_PARAMS_CHECK)
{
    test_reg_mem(md_flags_remote_rma, UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA);
    test_reg_mem(UCT_MD_MEM_ACCESS_REMOTE_ATOMIC,
                 UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA);
}

UCS_TEST_SKIP_COND_P(test_md, dereg_bad_arg_with_ro,
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST) ||
                     !ENABLE_PARAMS_CHECK,
                     "IB_PCI_RELAXED_ORDERING?=try")
{
    test_reg_mem(md_flags_remote_rma, UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA);
    test_reg_mem(UCT_MD_MEM_ACCESS_REMOTE_ATOMIC,
                 UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA);
}

UCS_TEST_SKIP_COND_P(test_md, exported_mkey,
                     !check_caps(UCT_MD_FLAG_EXPORTED_MKEY))
{
    size_t size   = ucs::rand() % UCS_MBYTE;
    void *address = NULL;
    uct_mem_h export_memh;
    ucs_status_t status;

    status = ucs_mmap_alloc(&size, &address, 0, "test_md_exp_mkey");
    ASSERT_UCS_OK(status);

    UCS_TEST_MESSAGE << "allocated " << address << " of size " << size;

    status = reg_mem(UCT_MD_MEM_ACCESS_ALL, address, size, &export_memh);
    ASSERT_UCS_OK(status);

    std::vector<uint8_t> mkey_buffer(md_attr().exported_mkey_packed_size);
    uct_md_mkey_pack_params_t pack_params;
    pack_params.field_mask = UCT_MD_MKEY_PACK_FIELD_FLAGS;
    pack_params.flags      = UCT_MD_MKEY_PACK_FLAG_EXPORT;
    status = uct_md_mkey_pack_v2(md(), export_memh, address, size, &pack_params,
                                 mkey_buffer.data());
    ASSERT_UCS_OK(status);

    uct_md_mem_dereg_params_t dereg_params;
    dereg_params.field_mask = UCT_MD_MEM_DEREG_FIELD_MEMH;
    dereg_params.memh       = export_memh;
    status                  = uct_md_mem_dereg_v2(md(), &dereg_params);
    ASSERT_UCS_OK(status);

    status = ucs_mmap_free(address, size);
    ASSERT_UCS_OK(status);
}

UCS_TEST_SKIP_COND_P(test_md, rkey_compare_params_check,
                     !check_caps(UCT_MD_FLAG_NEED_RKEY))
{
    uct_rkey_compare_params_t params = {};
    ucs_status_t status;
    int result;

    status = uct_rkey_compare(GetParam().component, 0, 0, &params, NULL);
    ASSERT_UCS_STATUS_EQ(UCS_ERR_INVALID_PARAM, status);

    params.field_mask = UCS_BIT(0);
    status = uct_rkey_compare(GetParam().component, 0, 0, &params, &result);
    ASSERT_UCS_STATUS_EQ(UCS_ERR_INVALID_PARAM, status);
}

// SM case is covered by XPMEM which has registration capability
UCS_TEST_SKIP_COND_P(test_md, rkey_compare,
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST))
{
    size_t size                      = 4096;
    void *address                    = NULL;
    uct_rkey_compare_params_t params = {};
    std::vector<uint8_t> rkey_buffer1(md_attr().rkey_packed_size + 1);
    std::vector<uint8_t> rkey_buffer2(md_attr().rkey_packed_size + 1);
    uct_rkey_bundle_t b1, b2;
    uct_mem_h memh1, memh2;
    int result1, result2;

    ASSERT_UCS_OK(
            ucs_mmap_alloc(&size, &address, 0, "test_rkey_compare_equal"));
    ASSERT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_ALL, address, size, &memh1));
    ASSERT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_ALL, address, size, &memh2));
    ASSERT_UCS_OK(uct_md_mkey_pack(md(), memh1, &rkey_buffer1[0]));
    ASSERT_UCS_OK(uct_md_mkey_pack(md(), memh2, &rkey_buffer2[0]));

    ASSERT_UCS_OK(uct_rkey_unpack(GetParam().component, &rkey_buffer1[0], &b1));
    ASSERT_UCS_OK(uct_rkey_unpack(GetParam().component, &rkey_buffer2[0], &b2));

    EXPECT_UCS_OK(uct_rkey_compare(GetParam().component, b1.rkey, b1.rkey,
                                   &params, &result1));
    EXPECT_EQ(0, result1);

    EXPECT_UCS_OK(uct_rkey_compare(GetParam().component, b1.rkey, b2.rkey,
                                   &params, &result1));
    EXPECT_UCS_OK(uct_rkey_compare(GetParam().component, b2.rkey, b1.rkey,
                                   &params, &result2));
    EXPECT_EQ(0, result1 + result2);

    uct_rkey_release(GetParam().component, &b1);
    uct_rkey_release(GetParam().component, &b2);
    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh2));
    EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh1));
    EXPECT_UCS_OK(ucs_mmap_free(address, size));
}

UCS_TEST_SKIP_COND_P(test_md, mkey_pack_all_bytes,
                     !check_caps(UCT_MD_FLAG_REG | UCT_MD_FLAG_NEED_RKEY))
{
    const size_t size                     = 4096;
    const size_t rkey_size                = md_attr().rkey_packed_size;
    uct_md_mkey_pack_params_t pack_params = {};
    uct_mem_h memh;
    void *address;

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        if (!(md_attr().reg_mem_types & UCS_BIT(mem_type))) {
            continue;
        }

        /* The buffers differ in every byte, to detect a byte which packing
         * does not write, and have one more byte to detect a write past the
         * packed key */
        std::vector<uint8_t> rkey_buffer1(rkey_size + 1, 0x00);
        std::vector<uint8_t> rkey_buffer2(rkey_size + 1, 0xff);

        alloc_memory(&address, size, NULL, mem_type);
        ASSERT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_ALL, address, size, &memh,
                              mem_type));
        ASSERT_UCS_OK(uct_md_mkey_pack_v2(md(), memh, address, size,
                                          &pack_params, &rkey_buffer1[0]));
        ASSERT_UCS_OK(uct_md_mkey_pack_v2(md(), memh, address, size,
                                          &pack_params, &rkey_buffer2[0]));

        EXPECT_EQ(0, memcmp(&rkey_buffer1[0], &rkey_buffer2[0], rkey_size))
                << mem_buffer::mem_type_name(mem_type);
        EXPECT_EQ(0x00, rkey_buffer1[rkey_size]);
        EXPECT_EQ(0xff, rkey_buffer2[rkey_size]);
        /* A byte copied from uninitialized memory is equal in both buffers */
        EXPECT_FALSE(VALGRIND_CHECK_MEM_IS_DEFINED(&rkey_buffer1[0],
                                                   rkey_size));

        EXPECT_UCS_OK(uct_md_mem_dereg(md(), memh));
        free_memory(address, mem_type);
    }
}

class test_rdu_md : public test_md {
protected:
    /* Remove the 1 MB memory type cache entry a test added at an address */
    static void memtype_cache_remove_mbyte(void *address)
    {
        ucs_memtype_cache_remove(address, UCS_MBYTE);
    }
};

/*
 * RDU memory which the memory type cache does not know, such as memory mapped
 * by the runtime rather than allocated through the hooked rdu_malloc(), must
 * not be added to the cache by mem_query: no release event would remove it,
 * so later memory at the same address would be detected as RDU memory.
 */
UCS_TEST_P(test_rdu_md, rdu_mem_query_uncached_not_added) {
    const size_t size = UCS_MBYTE;
    ucs_memory_info_t mem_info;

    if (!mem_buffer::is_rdu_supported()) {
        UCS_TEST_SKIP_R("RDU memory is not supported");
    }

    ucs_memtype_cache_global_create();
    if (ucs_memtype_cache_global_instance == NULL) {
        UCS_TEST_SKIP_R("memory type cache is disabled");
    }

    void *buffer = mem_buffer::allocate_rdu(size,
                                            mem_buffer::rdu_mem_kind::HBM);
    /* Make the memory unknown to the cache, as if the hooks had not seen it */
    ucs_memtype_cache_remove(buffer, size);

    uct_md_mem_attr_t mem_attr = {};
    mem_attr.field_mask        = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE;
    EXPECT_UCS_OK(uct_md_mem_query(md(), buffer, size, &mem_attr));
    EXPECT_EQ(UCS_MEMORY_TYPE_RDU, mem_attr.mem_type);
    EXPECT_NE(UCS_OK, ucs_memtype_cache_lookup(buffer, size, &mem_info))
            << "memory type " << ucs_memory_type_names[mem_info.type];

    mem_buffer::release(buffer, UCS_MEMORY_TYPE_RDU);
}

/*
 * The RDU memory domain must advertise the same dma-buf memory types for the
 * whole process: UCP copies them when a context is created, so a change after
 * a dma-buf query would make contexts register RDU memory differently.
 */
UCS_TEST_P(test_rdu_md, rdu_dmabuf_mem_types_fixed) {
    const size_t size            = UCS_MBYTE;
    uct_md_attr_v2_t attr_before = {}, attr_after = {};

    if (!mem_buffer::is_rdu_supported()) {
        UCS_TEST_SKIP_R("RDU memory is not supported");
    }

    attr_before.field_mask = UCT_MD_ATTR_FIELD_DMABUF_MEM_TYPES;
    ASSERT_UCS_OK(uct_md_query_v2(md(), &attr_before));

    {
        mem_buffer mem_buf(size, UCS_MEMORY_TYPE_RDU);
        uct_md_mem_attr_t mem_attr = {};

        mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_DMABUF_FD |
                              UCT_MD_MEM_ATTR_FIELD_DMABUF_OFFSET;
        EXPECT_UCS_OK(uct_md_mem_query(md(), mem_buf.ptr(), size, &mem_attr));
        if (mem_attr.dmabuf_fd != UCT_DMABUF_FD_INVALID) {
            close(mem_attr.dmabuf_fd);
        }
    }

    attr_after.field_mask = UCT_MD_ATTR_FIELD_DMABUF_MEM_TYPES;
    ASSERT_UCS_OK(uct_md_query_v2(md(), &attr_after));
    EXPECT_EQ(attr_before.dmabuf_mem_types, attr_after.dmabuf_mem_types);
}

/*
 * mem_query marks only the part of a cached region which belongs to the RDU
 * allocation as RDU memory: the cache may merge neighbouring regions into one.
 */
UCS_TEST_P(test_rdu_md, rdu_mem_query_bounded_update) {
    const size_t size = UCS_MBYTE;
    ucs_memory_info_t mem_info;

    if (!mem_buffer::is_rdu_supported()) {
        UCS_TEST_SKIP_R("RDU memory is not supported");
    }

    ucs_memtype_cache_global_create();
    if (ucs_memtype_cache_global_instance == NULL) {
        UCS_TEST_SKIP_R("memory type cache is disabled");
    }

    mem_buffer mem_buf(size, UCS_MEMORY_TYPE_RDU);
    void *buffer = mem_buf.ptr();

    /* The runtime may round the allocation up */
    uct_md_mem_attr_t mem_attr = {};
    mem_attr.field_mask        = UCT_MD_MEM_ATTR_FIELD_ALLOC_LENGTH;
    ASSERT_UCS_OK(uct_md_mem_query(md(), buffer, size, &mem_attr));
    void *tail = UCS_PTR_BYTE_OFFSET(buffer, mem_attr.alloc_length);

    /* One unknown region covering the allocation and 1 MB past it; the part
     * past the allocation is removed again when the test ends */
    ucs_memtype_cache_update(buffer, mem_attr.alloc_length + UCS_MBYTE,
                             UCS_MEMORY_TYPE_UNKNOWN, UCS_SYS_DEVICE_ID_UNKNOWN,
                             0);
    ucs::handle<void*> tail_entry(tail, memtype_cache_remove_mbyte);

    mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE;
    EXPECT_UCS_OK(uct_md_mem_query(md(), buffer, size, &mem_attr));

    ASSERT_UCS_OK(ucs_memtype_cache_lookup(buffer, size, &mem_info));
    EXPECT_EQ(UCS_MEMORY_TYPE_RDU, mem_info.type)
            << "allocation: memory type "
            << ucs_memory_type_names[mem_info.type];
    ASSERT_UCS_OK(ucs_memtype_cache_lookup(tail, UCS_MBYTE, &mem_info));
    EXPECT_EQ(UCS_MEMORY_TYPE_UNKNOWN, mem_info.type)
            << "past the allocation: memory type "
            << ucs_memory_type_names[mem_info.type];
}

_UCT_MD_INSTANTIATE_TEST_CASE(test_rdu_md, rdu)

UCT_MD_INSTANTIATE_TEST_CASE(test_md)

class test_md_fork : private ucs::clear_dontcopy_regions, public test_md {
};

UCS_TEST_SKIP_COND_P(test_md_fork, fork,
                     !check_reg_mem_type(UCS_MEMORY_TYPE_HOST),
                     "RCACHE_CHECK_PFN=1")
{
    static size_t REG_SIZE = 100;
    ucs_status_t status;
    int child_status;
    uct_mem_h memh;
    char *page = NULL;
    pid_t pid;

    EXPECT_EQ(0, posix_memalign((void **)&page, ucs_get_page_size(), REG_SIZE));
    memset(page, 42, REG_SIZE);

    status = uct_md_mem_reg(md(), page, REG_SIZE, UCT_MD_MEM_ACCESS_ALL, &memh);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);

    /* dereg can keep the region pinned in the registration cache */
    status = uct_md_mem_dereg(md(), memh);
    EXPECT_UCS_OK(status);

    pid = fork();
    if (pid == 0) {
        char buf[REG_SIZE];
        memset(buf, 42, REG_SIZE);
       /* Touch the page in the child and exit without running leak checks,
        * which report false leaks for parent threads missing in the child */
        _exit((memcmp(page, buf, REG_SIZE) == 0) ? 0 : 1);
    }

    EXPECT_NE(-1, pid);
    memset(page, 42, REG_SIZE);

    /* verify that rcache was flushed before fork()
     * PFN failure will be triggered otherwise */
    status = uct_md_mem_reg(md(), page, REG_SIZE, UCT_MD_MEM_ACCESS_ALL, &memh);
    ASSERT_UCS_OK(status);
    ASSERT_TRUE(memh != UCT_MEM_HANDLE_NULL);

    status = uct_md_mem_dereg(md(), memh);
    EXPECT_UCS_OK(status);

    ASSERT_EQ(pid, waitpid(pid, &child_status, 0));
    EXPECT_TRUE(WIFEXITED(child_status)) << ucs::exit_status_info(child_status);

    if (!RUNNING_ON_VALGRIND) {
        /* Under valgrind, leaks are possible due to early exit,
         * so don't expect an exit status of 0
         */
        EXPECT_EQ(0, WEXITSTATUS(child_status)) <<
                ucs::exit_status_info(child_status);
    }

    free(page);
}

UCT_MD_INSTANTIATE_TEST_CASE(test_md_fork)

class test_md_memlock_limit : public test_md {
protected:
    void init() override
    {
        ucs::test_base::init();
        check_skip_test();

        if (getrlimit(RLIMIT_MEMLOCK, &m_previous_limit) != 0) {
            UCS_TEST_SKIP_R("Cannot get the previous memlock limit");
        }
        const struct rlimit new_limit = {1, m_previous_limit.rlim_max};
        if (setrlimit(RLIMIT_MEMLOCK, &new_limit) != 0) {
            UCS_TEST_SKIP_R("Cannot set the new memlock limit");
        }
    }

    void cleanup() override
    {
        if (setrlimit(RLIMIT_MEMLOCK, &m_previous_limit) != 0) {
            UCS_TEST_ABORT("Failed to restore memlock limit. "
                           "Can cause other tests failures!");
        }
        test_md::cleanup();
    }

    struct rlimit m_previous_limit;
};

UCS_TEST_P(test_md_memlock_limit, md_open)
{
    open_md(m_md);
}

UCT_MD_INSTANTIATE_TEST_CASE(test_md_memlock_limit)

UCS_TEST_SKIP_COND_P(test_md_non_blocking, reg_advise,
                     !check_caps(UCT_MD_FLAG_REG | UCT_MD_FLAG_ADVISE))
{
    test_nb_reg_advise();
}

UCS_TEST_SKIP_COND_P(test_md_non_blocking, reg,
                     !check_caps(UCT_MD_FLAG_REG))
{
    test_nb_reg();
}

UCT_MD_INSTANTIATE_TEST_CASE(test_md_non_blocking)

class test_md_dmabuf : public test_md {
};

UCS_TEST_P(test_md_dmabuf, mem_query_dmabuf)
{
    if ((md_attr().dmabuf_mem_types & md_attr().access_mem_types) == 0) {
        UCS_TEST_SKIP_R("MD does not expose dmabuf memory query");
    }

    const size_t size      = ucs_get_page_size();
    const size_t offsets[] = {0, 128};
    size_t tested          = 0;

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        const bool dmabuf_expected = !!(md_attr().dmabuf_mem_types &
                                        UCS_BIT(mem_type));

        if (!mem_buffer::is_mem_type_supported(mem_type) ||
            !(md_attr().access_mem_types & UCS_BIT(mem_type))) {
            UCS_TEST_MESSAGE << "skipping " << ucs_memory_type_names[mem_type]
                             << " (unsupported on system or MD)";
            continue;
        }

        /* Only an MPS MLOPart device may refuse an export the MD advertises;
         * anywhere else a refusal is a genuine failure of the dmabuf path */
        if (dmabuf_expected && (mem_type == UCS_MEMORY_TYPE_CUDA) &&
            !mem_buffer::cuda_mem_is_gdr_capable() &&
            !check_dmabuf_export(mem_type)) {
            UCS_TEST_MESSAGE << "skipping " << ucs_memory_type_names[mem_type]
                             << " (device refuses dmabuf export)";
            continue;
        }

        mem_buffer mem_buf(size, mem_type);

        if (!dmabuf_expected) {
            /* Memory type without dmabuf export: verify the negative and
             * error paths at offset 0. */
            uct_md_mem_attr_t mem_attr = {};

            mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE |
                                  UCT_MD_MEM_ATTR_FIELD_DMABUF_FD |
                                  UCT_MD_MEM_ATTR_FIELD_DMABUF_OFFSET;

            ucs_status_t status = uct_md_mem_query(md(), mem_buf.ptr(),
                                                   mem_buf.size(), &mem_attr);
            if (md_attr().detect_mem_types & UCS_BIT(mem_type)) {
                /* A memory type the MD detects must be queryable even when
                 * a dmabuf fd is requested for it */
                ASSERT_UCS_OK(status, << " mem_type="
                                      << ucs_memory_type_names[mem_type]);
                EXPECT_EQ(mem_type, mem_attr.mem_type);
                EXPECT_EQ(UCT_DMABUF_FD_INVALID, mem_attr.dmabuf_fd);
            } else if (status == UCS_OK) {
                /* MDs may report a valid memory type without a dmabuf fd */
                EXPECT_EQ(UCT_DMABUF_FD_INVALID, mem_attr.dmabuf_fd);
            } else {
                EXPECT_TRUE((status == UCS_ERR_UNSUPPORTED) ||
                            (status == UCS_ERR_INVALID_ADDR))
                        << "status=" << ucs_status_string(status);
            }
            continue;
        }

        for (size_t offset : offsets) {
            uct_md_mem_attr_t mem_attr = {};
            void *query_ptr = UCS_PTR_BYTE_OFFSET(mem_buf.ptr(), offset);

            mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE |
                                  UCT_MD_MEM_ATTR_FIELD_BASE_ADDRESS |
                                  UCT_MD_MEM_ATTR_FIELD_DMABUF_FD |
                                  UCT_MD_MEM_ATTR_FIELD_DMABUF_OFFSET;

            ucs_status_t status = uct_md_mem_query(md(), query_ptr,
                                                   size - offset, &mem_attr);
            ASSERT_UCS_OK(status);

            EXPECT_EQ(mem_type, mem_attr.mem_type);
            EXPECT_EQ(mem_buf.ptr(), mem_attr.base_address);
            EXPECT_EQ((off_t)offset, mem_attr.dmabuf_offset);
            EXPECT_GE(mem_attr.dmabuf_fd, 0);
            close(mem_attr.dmabuf_fd);
        }

        ++tested;
    }

    if (tested == 0) {
        UCS_TEST_SKIP_R("MD does not expose dmabuf for any supported memory "
                        "type");
    }
}

/* MDs which only detect memory and export it as dma-buf for other MDs */
UCS_TEST_P(test_md_dmabuf, mem_query_dmabuf_export) {
    const size_t size      = 4 * ucs_get_page_size();
    const size_t offsets[] = {0, 128, ucs_get_page_size() + 64};
    size_t tested          = 0;

    for (auto mem_type : mem_buffer::supported_mem_types()) {
        if (!(md_attr().dmabuf_mem_types & md_attr().detect_mem_types &
              ~md_attr().access_mem_types & UCS_BIT(mem_type))) {
            continue;
        }

        mem_buffer mem_buf(size, mem_type);

        for (size_t offset : offsets) {
            uct_md_mem_attr_t mem_attr = {};
            void *query_ptr = UCS_PTR_BYTE_OFFSET(mem_buf.ptr(), offset);
            size_t length   = size - offset;

            mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_MEM_TYPE |
                                  UCT_MD_MEM_ATTR_FIELD_BASE_ADDRESS |
                                  UCT_MD_MEM_ATTR_FIELD_ALLOC_LENGTH |
                                  UCT_MD_MEM_ATTR_FIELD_DMABUF_FD |
                                  UCT_MD_MEM_ATTR_FIELD_DMABUF_OFFSET;

            ASSERT_UCS_OK(uct_md_mem_query(md(), query_ptr, length, &mem_attr));
            EXPECT_EQ(mem_type, mem_attr.mem_type);
            EXPECT_EQ(mem_buf.ptr(), mem_attr.base_address);
            EXPECT_GE(mem_attr.alloc_length, size);

            ASSERT_GE(mem_attr.dmabuf_fd, 0);

            /* The exported dma-buf covers the queried range */
            off_t dmabuf_size = lseek(mem_attr.dmabuf_fd, 0, SEEK_END);
            EXPECT_GE(dmabuf_size, (off_t)(mem_attr.dmabuf_offset + length));
            close(mem_attr.dmabuf_fd);
        }

        ++tested;
    }

    if (tested == 0) {
        UCS_TEST_SKIP_R("MD does not export dmabuf for detected memory types");
    }
}

UCT_MD_INSTANTIATE_TEST_CASE(test_md_dmabuf)

class test_rocm_copy : public test_md {
};

UCS_TEST_P(test_rocm_copy, dmabuf_disable, "ROCM_COPY_DMABUF=no")
{
    if (!(md_attr().access_mem_types & UCS_BIT(UCS_MEMORY_TYPE_ROCM)) ||
        !mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_ROCM)) {
        UCS_TEST_SKIP_R("ROCm memory is not supported");
    }

    const size_t size   = ucs_get_page_size();
    const size_t offset = 128;
    mem_buffer mem_buf(size, UCS_MEMORY_TYPE_ROCM);
    uct_md_mem_attr_t mem_attr = {};
    void *query_ptr            = UCS_PTR_BYTE_OFFSET(mem_buf.ptr(), offset);

    mem_attr.field_mask = UCT_MD_MEM_ATTR_FIELD_DMABUF_FD |
                          UCT_MD_MEM_ATTR_FIELD_DMABUF_OFFSET;
    ASSERT_UCS_OK(uct_md_mem_query(md(), query_ptr, size - offset, &mem_attr));
    EXPECT_EQ(UCT_DMABUF_FD_INVALID, mem_attr.dmabuf_fd);
    EXPECT_EQ(0ul, mem_attr.dmabuf_offset);
}

_UCT_MD_INSTANTIATE_TEST_CASE(test_rocm_copy, rocm_cpy)

class test_cuda : public test_md
{
};

UCS_TEST_P(test_cuda, sparse_regions)
{
    static size_t size = 65536;
    static size_t count = 5;
    void *ptr[count];

    if (!(md_attr().cache_mem_types & md_attr().reg_mem_types &
          UCS_BIT(UCS_MEMORY_TYPE_CUDA))) {
        UCS_TEST_SKIP_R("not caching CUDA registration");
    }

    if (!mem_buffer::is_mem_type_supported(UCS_MEMORY_TYPE_CUDA)) {
        UCS_TEST_SKIP_R("CUDA is not supported");
    }

    /* create contiguous CUDA registrations list */
    for (int i = 0; i < count; i++) {
        alloc_memory(&ptr[i], size, NULL, UCS_MEMORY_TYPE_CUDA);

        UCS_TEST_MESSAGE << GetParam().md_name << " " << i << " " << ptr[i];

        if ((i > 0) && (UCS_PTR_BYTE_OFFSET(ptr[i - 1], size) != ptr[i])) {
            for (int j = 0; j < i; j++) {
                free_memory(ptr[j], UCS_MEMORY_TYPE_CUDA);
            }
            UCS_TEST_SKIP_R("failed to create contiguous CUDA registrations list");
        }
    }

    /* make CUDA registrations list sparse */
    for (int i = 1; i < count; i++) {
        if ((i & 1) == 0) {
            free_memory(ptr[i], UCS_MEMORY_TYPE_CUDA);
        }
    }

    std::vector<uint8_t> rkey(md_attr().rkey_packed_size + 1);
    uct_md_mkey_pack_params_t params = {};
    uct_mem_h memh;

    ASSERT_UCS_OK(reg_mem(UCT_MD_MEM_ACCESS_ALL, ptr[0], size * count, &memh));

    for (int i = 0; i < count; i++) {
        if ((i & 1) == 1) {
            ASSERT_UCS_OK(uct_md_mkey_pack_v2(md(), memh, ptr[i], size,
                                              &params, &rkey[0]));
        }
    }

    ASSERT_UCS_OK(uct_md_mem_dereg(md(), memh));

    for (int i = 0; i < count; i++) {
        if ((i & 1) == 1) {
            free_memory(ptr[i], UCS_MEMORY_TYPE_CUDA);
        }
    }
}

UCT_MD_INSTANTIATE_TEST_CASE(test_cuda)

#if HAVE_CUDA && HAVE_GDR_COPY

class test_gdr_copy : public test_md {
protected:
    static constexpr size_t REG_SIZE = 65536;

    ucs_status_t register_mem()
    {
        void *address = NULL;
        uct_mem_h memh;
        ucs_status_t status;

        alloc_memory(&address, REG_SIZE, NULL, UCS_MEMORY_TYPE_CUDA);
        status = reg_mem(UCT_MD_MEM_ACCESS_ALL, address, REG_SIZE, &memh);
        if (status == UCS_OK) {
            (void)uct_md_mem_dereg(md(), memh);
        }

        free_memory(address, UCS_MEMORY_TYPE_CUDA);
        return status;
    }

    ucs_status_t register_async_mem()
    {
        mem_buffer buffer(REG_SIZE, UCS_MEMORY_TYPE_CUDA,
                          mem_buffer::alloc_mode::ASYNC);
        uct_mem_h memh;
        ucs_status_t status;

        status = reg_mem(UCT_MD_MEM_ACCESS_ALL, buffer.ptr(), REG_SIZE, &memh);
        if (status == UCS_OK) {
            (void)uct_md_mem_dereg(md(), memh);
        }

        return status;
    }
};

#if HAVE_DECL_GDR_PIN_BUFFER_V2

/* The driver refuses to pin memory it did not allocate as GPUDirect RDMA
 * capable, which is the case for every allocation under an MPS MLOPart
 * device */
UCS_TEST_SKIP_COND_P(test_gdr_copy, gdr_copy_reg_cuda_default_pin,
                     !check_caps(UCT_MD_FLAG_REG) ||
                             !mem_buffer::cuda_mem_is_gdr_capable(),
                     "GDR_COPY_USE_PCIE?=auto")
{
    ASSERT_UCS_OK(register_mem());
}

UCS_TEST_SKIP_COND_P(test_gdr_copy, gdr_copy_reg_cuda_pcie_pin,
                     !mem_buffer::cuda_gpu_has_c2c() ||
                             !check_caps(UCT_MD_FLAG_REG) ||
                             !mem_buffer::cuda_mem_is_gdr_capable(),
                     "GDR_COPY_USE_PCIE?=yes")
{
    ASSERT_UCS_OK(register_mem());
}

UCS_TEST_SKIP_COND_P(test_gdr_copy, gdr_copy_reg_cuda_pcie_pin_fail,
                     mem_buffer::cuda_gpu_has_c2c() ||
                             !check_caps(UCT_MD_FLAG_REG),
                     "GDR_COPY_USE_PCIE?=yes")
{
    scoped_log_handler slh(wrap_errors_logger);
    ASSERT_UCS_STATUS_EQ(UCS_ERR_IO_ERROR, register_mem());
}

UCS_TEST_SKIP_COND_P(test_gdr_copy, gdr_copy_reg_cuda_try_pcie_pin,
                     !check_caps(UCT_MD_FLAG_REG) ||
                             !mem_buffer::cuda_mem_is_gdr_capable(),
                     "GDR_COPY_USE_PCIE=try")
{
    ASSERT_UCS_OK(register_mem());
}

#endif /* HAVE_DECL_GDR_PIN_BUFFER_V2 */

UCS_TEST_SKIP_COND_P(test_gdr_copy, hide_registration_error,
                     !check_caps(UCT_MD_FLAG_REG), "GDR_COPY_RCACHE?=no") {
    void *address;
    ucs::handle<void*> buffer;

    const int ret = posix_memalign(&address, REG_SIZE, REG_SIZE);
    if (ret == 0) {
        buffer.reset(address, free);
    }

    ASSERT_EQ(0, ret);

    for (unsigned flags : {0u, unsigned(UCT_MD_MEM_FLAG_HIDE_ERRORS)}) {
        ucs_status_t status;

        m_errors.clear();
        {
            scoped_log_handler slh(hide_errors_logger);
            uct_mem_h memh;

            status = reg_mem(UCT_MD_MEM_ACCESS_ALL | flags, address, REG_SIZE,
                             &memh);
        }
        ASSERT_UCS_STATUS_EQ(UCS_ERR_IO_ERROR, status);
        if (flags == 0) {
            EXPECT_GT(m_errors.size(), 0u);
        } else {
            EXPECT_EQ(0u, m_errors.size());
        }
    }
}

UCS_TEST_SKIP_COND_P(test_gdr_copy, cuda_async_qualification,
                     !check_caps(UCT_MD_FLAG_REG), "GDR_COPY_CUDA_ASYNC?=yes") {
    using detect_func_t = int (*)(gdr_t);
    Dl_info plugin_info;
    int expected = 0;

    ASSERT_NE(0, dladdr(reinterpret_cast<void*>(md()->ops->mem_reg),
                        &plugin_info));
    ucs::handle<void*> plugin(dlopen(plugin_info.dli_fname,
                                     RTLD_LAZY | RTLD_NOLOAD),
                              [](void *handle) {
                                  if (handle != nullptr) {
                                      dlclose(handle);
                                  }
                              });
    ASSERT_NE(nullptr, plugin.get());
    auto detect = reinterpret_cast<detect_func_t>(
            dlsym(plugin.get(), "uct_gdr_copy_cuda_async_detect"));
    ASSERT_NE(nullptr, detect);

#if HAVE_DECL_GDR_GET_ATTRIBUTE && HAVE_DECL_GDR_ATTR_USING_DMA_BUF_MMAP
    using version_func_t   = void (*)(int*, int*);
    using attribute_func_t = int (*)(gdr_t, gdr_attr_t, int*);
    auto version           = reinterpret_cast<version_func_t>(
            dlsym(plugin.get(), "gdr_runtime_get_version"));
    auto attribute         = reinterpret_cast<attribute_func_t>(
            dlsym(plugin.get(), "gdr_get_attribute"));
    int major, minor, backend, driver;

    ASSERT_NE(nullptr, version);
    version(&major, &minor);
    if (((major > 2) || ((major == 2) && (minor >= 6))) &&
        (attribute != nullptr) &&
        (cuDriverGetVersion(&driver) == CUDA_SUCCESS) &&
        (driver >= UCT_GDR_COPY_CUDA_ASYNC_MIN_DRIVER_VERSION) &&
        (attribute(ucs_derived_of(md(), uct_gdr_copy_md_t)->gdrcpy_ctx,
                   GDR_ATTR_USING_DMA_BUF_MMAP, &backend) == 0)) {
        expected = !!backend;
    }
#endif

    EXPECT_EQ(expected,
              detect(ucs_derived_of(md(), uct_gdr_copy_md_t)->gdrcpy_ctx));
    const uint64_t async_mem_types = UCS_BIT(UCS_MEMORY_TYPE_CUDA) |
                                     UCS_BIT(UCS_MEMORY_TYPE_CUDA_MANAGED);
    EXPECT_EQ(expected ? async_mem_types : 0,
              md_attr().stream_ordered_mem_types);
}

UCS_TEST_SKIP_COND_P(test_gdr_copy, cuda_async_disabled,
                     !check_caps(UCT_MD_FLAG_REG), "GDR_COPY_CUDA_ASYNC?=no") {
    EXPECT_EQ(0u, md_attr().stream_ordered_mem_types);
}

#if HAVE_DECL_GDR_PIN_BUFFER_V2

/* Pinning goes through nvidia_p2p_get_pages, so memory which is not GPUDirect
 * RDMA capable must never be offered to this memory domain */
UCS_TEST_P(test_gdr_copy, gdr_copy_requires_gdr_capable)
{
    EXPECT_TRUE(md_attr().required_mem_flags & UCS_MEM_FLAG_GDR_CAPABLE);
}

UCS_TEST_SKIP_COND_P(
        test_gdr_copy, gdr_copy_reg_async_cuda,
        !check_caps(UCT_MD_FLAG_REG) ||
                !mem_buffer::is_async_supported(UCS_MEMORY_TYPE_CUDA),
        "GDR_COPY_CUDA_ASYNC?=yes") {
    if (md_attr().stream_ordered_mem_types & UCS_BIT(UCS_MEMORY_TYPE_CUDA)) {
        ASSERT_UCS_OK(register_async_mem());
    } else {
        scoped_log_handler slh(wrap_errors_logger);
        ASSERT_UCS_STATUS_EQ(UCS_ERR_IO_ERROR, register_async_mem());
    }
}

#endif /* HAVE_DECL_GDR_PIN_BUFFER_V2 */

_UCT_MD_INSTANTIATE_TEST_CASE(test_gdr_copy, gdr_copy)

#endif /* HAVE_CUDA && HAVE_GDR_COPY */
