/**
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#include <common/test.h>

extern "C" {
#include <ucm/api/ucm.h>
#include <ucm/util/replace.h>
}

#include <dlfcn.h>
#include <set>
#include <string>
#include <vector>


/*
 * Tests of ucm_install_hooks() failing part way through a table. Each test
 * hooks its own two targets from libucm_hook_test_target.so: the first one
 * installs, the second one fails, then the installation is called again.
 * Hooks stay installed for the rest of the process, so every test runs once.
 */
class install_hooks : public ucs::test {
protected:
    using target_func_t = int (*)(int value);

    /* Targets, in the order they are defined in ucm_hook_test_target.c */
    enum {
        BISTRO_DECODE_1,
        BISTRO_DECODE_2,
        BISTRO_WRITTEN_1,
        BISTRO_WRITTEN_2,
        RELOC_UNWRITTEN_1,
        RELOC_UNWRITTEN_2,
        NUM_TARGETS
    };

    virtual void init()
    {
        ucs::test::init();

#if !defined(__x86_64__)
        UCS_TEST_SKIP_R("the hook targets are x86_64 assembly");
#endif

        if (!s_ran_tests.insert(test_name()).second) {
            UCS_TEST_SKIP_R("hooks installed by an earlier run stay installed");
        }

        m_target_lib = dlopen(lib_path("libucm_hook_test_target.so").c_str(),
                              RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
        ASSERT_TRUE(m_target_lib != NULL) << dlerror();

        m_early_caller_lib = open_lib("libucm_hook_test_caller_early.so");

        for (auto &count : s_hook_calls) {
            count = 0;
        }
        s_patch_count      = 0;
        s_fail_func        = NULL;
        s_fail_after_patch = false;
    }

    virtual void cleanup()
    {
        for (void *lib : m_libs) {
            dlclose(lib);
        }

        if (m_target_lib != NULL) {
            dlclose(m_target_lib);
        }

        ucs::test::cleanup();
    }

    static std::string test_name()
    {
        return ::testing::UnitTest::GetInstance()->current_test_info()->name();
    }

    static std::string lib_path(const std::string &name)
    {
        return std::string(GTEST_UCM_HOOK_LIB_DIR) + "/" + name;
    }

    void *open_lib(const std::string &name)
    {
        void *lib = dlopen(lib_path(name).c_str(), RTLD_NOW | RTLD_NODELETE);

        EXPECT_TRUE(lib != NULL) << dlerror();
        if (lib != NULL) {
            m_libs.push_back(lib);
        }
        return lib;
    }

    static target_func_t get_func(void *lib, const std::string &symbol)
    {
        void *func = dlsym(lib, symbol.c_str());

        EXPECT_TRUE(func != NULL) << symbol << ": " << dlerror();
        return reinterpret_cast<target_func_t>(func);
    }

    /* The table hooks two targets */
    template<int Index1, int Index2>
    static ucm_hook_func_t *hook_table(const char *symbol1, const char *symbol2)
    {
        static ucm_hook_func_t funcs[] =
                {{{symbol1, reinterpret_cast<void*>(hook<Index1>)},
                  reinterpret_cast<void**>(&s_orig[Index1])},
                 {{symbol2, reinterpret_cast<void*>(hook<Index2>)},
                  reinterpret_cast<void**>(&s_orig[Index2])},
                 {{NULL, NULL}, NULL}};

        return funcs;
    }

    /* Resolve the original functions before installation, as an application
     * calling through dlsym does */
    void resolve_targets(ucm_hook_func_t *funcs, int index)
    {
        for (int i = 0; i < 2; ++i) {
            s_orig[index + i] = get_func(m_target_lib, funcs[i].patch.symbol);
        }
    }

    /* Call @a func once and check its result and how often its hook ran */
    static void check_call(target_func_t func, int index, int value,
                           unsigned expected_calls)
    {
        unsigned calls = s_hook_calls[index];

        ASSERT_TRUE(func != NULL);
        EXPECT_EQ(value, func(1));
        EXPECT_EQ(calls + expected_calls, s_hook_calls[index]);
    }

    /* Fail installing s_fail_func, before or after really patching it */
    static ucs_status_t failing_patch(ucm_hook_func_t *func, void *func_ptr,
                                      ucm_mmap_hook_mode_t mode)
    {
        ucs_status_t status;

        ++s_patch_count;
        if ((func == s_fail_func) && !s_fail_after_patch) {
            return UCS_ERR_IO_ERROR;
        }

        status = ucm_hook_func_patch(func, func_ptr, mode);
        if ((func == s_fail_func) && (status == UCS_OK)) {
            return UCS_ERR_IO_ERROR;
        }

        return status;
    }

    static ucs_status_t install(ucm_hook_func_t *funcs,
                                ucm_mmap_hook_mode_t mode,
                                ucm_hook_state_t *state)
    {
        return ucm_install_hooks_patch(funcs, "test", mode, UCS_BIT(mode),
                                       state, failing_patch);
    }

    /* Installing again after a failure returns the same error and patches
     * nothing */
    static void check_retry(ucm_hook_func_t *funcs, ucm_mmap_hook_mode_t mode,
                            ucm_hook_state_t *state, ucs_status_t first_status)
    {
        unsigned patch_count = s_patch_count;

        EXPECT_EQ(first_status, install(funcs, mode, state));
        EXPECT_EQ(patch_count, s_patch_count);
        EXPECT_EQ(0ul, state->installed_modes & UCS_BIT(mode));
    }

    void *m_target_lib       = NULL;
    void *m_early_caller_lib = NULL;
    std::vector<void*> m_libs;

    static target_func_t s_orig[NUM_TARGETS];
    static unsigned s_hook_calls[NUM_TARGETS];
    static ucm_hook_func_t *s_fail_func;
    static bool s_fail_after_patch;
    static unsigned s_patch_count;
    static std::set<std::string> s_ran_tests;

private:
    /* Count the calls, to check that a patched target runs its hook once */
    template<int Index> static int hook(int value)
    {
        ++s_hook_calls[Index];
        return s_orig[Index](value);
    }
};

install_hooks::target_func_t install_hooks::s_orig[NUM_TARGETS];
unsigned install_hooks::s_hook_calls[NUM_TARGETS];
ucm_hook_func_t *install_hooks::s_fail_func = NULL;
bool install_hooks::s_fail_after_patch      = false;
unsigned install_hooks::s_patch_count       = 0;
std::set<std::string> install_hooks::s_ran_tests;


UCS_TEST_F(install_hooks, bistro_undecodable_prologue) {
    ucm_hook_func_t *funcs = hook_table<BISTRO_DECODE_1, BISTRO_DECODE_2>(
            "ucm_hook_test_bistro_decode_1", "ucm_hook_test_bistro_decode_2");
    ucm_hook_state_t state = {};
    target_func_t func1, func2;
    ucs_status_t status;

    resolve_targets(funcs, BISTRO_DECODE_1);
    func1 = s_orig[BISTRO_DECODE_1];
    func2 = s_orig[BISTRO_DECODE_2];

    /* The real patcher cannot relocate the prologue of the second target */
    status = ucm_install_hooks(funcs, "test", UCM_MMAP_HOOK_BISTRO,
                               UCS_BIT(UCM_MMAP_HOOK_BISTRO), &state);
    EXPECT_EQ(UCS_ERR_UNSUPPORTED, status);
    check_retry(funcs, UCM_MMAP_HOOK_BISTRO, &state, status);

    check_call(func1, BISTRO_DECODE_1, 12, 1);
    check_call(func2, BISTRO_DECODE_2, 13, 0);
}

UCS_TEST_F(install_hooks, bistro_error_after_patch) {
    ucm_hook_func_t *funcs = hook_table<BISTRO_WRITTEN_1, BISTRO_WRITTEN_2>(
            "ucm_hook_test_bistro_written_1", "ucm_hook_test_bistro_written_2");
    ucm_hook_state_t state = {};
    target_func_t func1, func2;
    ucs_status_t status;

    resolve_targets(funcs, BISTRO_WRITTEN_1);
    func1              = s_orig[BISTRO_WRITTEN_1];
    func2              = s_orig[BISTRO_WRITTEN_2];
    s_fail_func        = &funcs[1];
    s_fail_after_patch = true;

    status = install(funcs, UCM_MMAP_HOOK_BISTRO, &state);
    EXPECT_EQ(UCS_ERR_IO_ERROR, status);
    check_retry(funcs, UCM_MMAP_HOOK_BISTRO, &state, status);

    /* The failed entry was patched, and it is not patched a second time */
    check_call(func1, BISTRO_WRITTEN_1, 22, 1);
    check_call(func2, BISTRO_WRITTEN_2, 23, 1);
}

UCS_TEST_F(install_hooks, reloc_error_before_patch) {
    ucm_hook_func_t *funcs = hook_table<RELOC_UNWRITTEN_1, RELOC_UNWRITTEN_2>(
            "ucm_hook_test_reloc_unwritten_1",
            "ucm_hook_test_reloc_unwritten_2");
    const char *call1      = "ucm_hook_test_call_reloc_unwritten_1";
    const char *call2      = "ucm_hook_test_call_reloc_unwritten_2";
    ucm_hook_state_t state = {};
    ucs_status_t status;
    void *lib;

    resolve_targets(funcs, RELOC_UNWRITTEN_1);
    s_fail_func = &funcs[1];

    status = install(funcs, UCM_MMAP_HOOK_RELOC, &state);
    EXPECT_EQ(UCS_ERR_IO_ERROR, status);
    check_retry(funcs, UCM_MMAP_HOOK_RELOC, &state, status);

    /* The library loaded before the installation */
    check_call(get_func(m_early_caller_lib, call1), RELOC_UNWRITTEN_1, 42, 1);
    check_call(get_func(m_early_caller_lib, call2), RELOC_UNWRITTEN_2, 43, 0);

    /* A library loaded after it gets the installed relocation, and not the
     * failed one */
    lib = open_lib("libucm_hook_test_caller_late.so");
    ASSERT_TRUE(lib != NULL);
    check_call(get_func(lib, call1), RELOC_UNWRITTEN_1, 42, 1);
    check_call(get_func(lib, call2), RELOC_UNWRITTEN_2, 43, 0);
    check_call(get_func(m_early_caller_lib, call1), RELOC_UNWRITTEN_1, 42, 1);
}
