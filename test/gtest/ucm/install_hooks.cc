/**
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <common/test.h>

extern "C" {
#include <ucm/api/ucm.h>
#include <ucm/util/replace.h>
}


/*
 * Tests of the installation state kept by ucm_install_hooks(). A fake patch
 * function counts its calls and can fail one entry, so nothing is patched.
 */
class install_hooks : public ucs::test {
protected:
    static const unsigned NUM_FUNCS = 3;

    static void replacement()
    {
    }

    virtual void init()
    {
        ucs::test::init();
        s_patch_count = 0;
        s_fail_func   = NULL;
    }

    ucs_status_t install(ucm_mmap_hook_mode_t mode)
    {
        return ucm_install_hooks_patch(m_funcs, "test", mode, UCS_BIT(mode),
                                       &m_state, fake_patch);
    }

    bool installed(ucm_mmap_hook_mode_t mode) const
    {
        return m_state.installed_modes & UCS_BIT(mode);
    }

    /* The second entry fails. A retry returns the saved error without calling
     * the patch function, even though the entry would now install. */
    void test_failure_not_retried(ucm_mmap_hook_mode_t mode)
    {
        s_fail_func = &m_funcs[1];
        EXPECT_EQ(UCS_ERR_IO_ERROR, install(mode));
        EXPECT_EQ(2u, s_patch_count);

        s_fail_func = NULL;
        EXPECT_EQ(UCS_ERR_IO_ERROR, install(mode));
        EXPECT_EQ(2u, s_patch_count);
        EXPECT_FALSE(installed(mode));
    }

    void test_installed_not_patched_again(ucm_mmap_hook_mode_t mode)
    {
        EXPECT_UCS_OK(install(mode));
        EXPECT_EQ(NUM_FUNCS, s_patch_count);

        EXPECT_UCS_OK(install(mode));
        EXPECT_EQ(NUM_FUNCS, s_patch_count);
        EXPECT_TRUE(installed(mode));
    }

    static unsigned s_patch_count;
    static ucm_hook_func_t *s_fail_func;

    /* Symbols that ucm_reloc_get_orig() resolves; they are never patched */
    ucm_hook_func_t m_funcs[NUM_FUNCS + 1] =
            {{{"getpid", reinterpret_cast<void*>(replacement)}, NULL},
             {{"getppid", reinterpret_cast<void*>(replacement)}, NULL},
             {{"getuid", reinterpret_cast<void*>(replacement)}, NULL},
             {{NULL, NULL}, NULL}};
    ucm_hook_state_t m_state = {};

private:
    static ucs_status_t
    fake_patch(ucm_hook_func_t *func, void *func_ptr, ucm_mmap_hook_mode_t mode)
    {
        ++s_patch_count;
        return (func == s_fail_func) ? UCS_ERR_IO_ERROR : UCS_OK;
    }
};

const unsigned install_hooks::NUM_FUNCS;
unsigned install_hooks::s_patch_count       = 0;
ucm_hook_func_t *install_hooks::s_fail_func = NULL;


UCS_TEST_F(install_hooks, reloc_failure_not_retried) {
    test_failure_not_retried(UCM_MMAP_HOOK_RELOC);
}

UCS_TEST_F(install_hooks, reloc_installed_not_patched_again) {
    test_installed_not_patched_again(UCM_MMAP_HOOK_RELOC);
}

#if UCM_BISTRO_HOOKS
UCS_TEST_F(install_hooks, bistro_failure_not_retried) {
    test_failure_not_retried(UCM_MMAP_HOOK_BISTRO);
}

UCS_TEST_F(install_hooks, bistro_installed_not_patched_again) {
    test_installed_not_patched_again(UCM_MMAP_HOOK_BISTRO);
}

/* The rocm order: a failed bistro does not prevent reloc on the same state,
 * and does not become installed or retried after reloc installs */
UCS_TEST_F(install_hooks, bistro_failure_then_reloc) {
    s_fail_func = &m_funcs[1];
    EXPECT_EQ(UCS_ERR_IO_ERROR, install(UCM_MMAP_HOOK_BISTRO));
    EXPECT_EQ(2u, s_patch_count);

    s_fail_func = NULL;
    EXPECT_UCS_OK(install(UCM_MMAP_HOOK_RELOC));
    EXPECT_EQ(2u + NUM_FUNCS, s_patch_count);
    EXPECT_TRUE(installed(UCM_MMAP_HOOK_RELOC));
    EXPECT_FALSE(installed(UCM_MMAP_HOOK_BISTRO));

    EXPECT_EQ(UCS_ERR_IO_ERROR, install(UCM_MMAP_HOOK_BISTRO));
    EXPECT_EQ(2u + NUM_FUNCS, s_patch_count);
}
#endif
