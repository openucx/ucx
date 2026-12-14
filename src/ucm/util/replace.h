/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2017. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2026. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */


#ifndef UCM_UTIL_REPLACE_H_
#define UCM_UTIL_REPLACE_H_

#include <ucm/bistro/bistro.h>
#include <ucm/mmap/mmap.h>
#include <ucm/util/log.h>
#include <ucm/util/reloc.h>
#include <ucs/datastruct/list.h>
#include <ucs/sys/compiler_def.h>
#include <ucs/sys/preprocessor.h>
#include <ucs/type/status.h>
#include <pthread.h>

extern pthread_mutex_t ucm_reloc_get_orig_lock;
extern pthread_t volatile ucm_reloc_get_orig_thread;

/**
 * Define a replacement function to a memory-mapping function call, which calls
 * the event handler, and if event handler returns error code - calls the original
 * function.
 */

/* Due to CUDA API redefinition we have to create proxy macro to eliminate
 * redefinition of internal function names */
#define UCM_DEFINE_REPLACE_FUNC(_name, _rettype, _fail_val, ...) \
    _UCM_DEFINE_REPLACE_FUNC(ucm_override_##_name, ucm_##_name, _rettype, _fail_val, __VA_ARGS__)

#define _UCM_DEFINE_REPLACE_FUNC(_over_name, _ucm_name, _rettype, _fail_val, ...) \
    \
    /* Define a symbol which goes to the replacement - in case we are loaded first */ \
    _rettype _over_name(UCS_FUNC_DEFINE_ARGS(__VA_ARGS__)) \
    { \
        _rettype res; \
        UCM_BISTRO_PROLOGUE; \
        ucm_trace("%s()", __func__); \
        \
        if (ucs_unlikely(ucm_reloc_get_orig_thread == pthread_self())) { \
            return (_rettype)_fail_val; \
        } \
        res = _ucm_name(UCS_FUNC_PASS_ARGS(__VA_ARGS__)); \
        UCM_BISTRO_EPILOGUE; \
        return res; \
    }

#define UCM_DEFINE_DLSYM_FUNC(_name, _rettype, ...) \
    _UCM_DEFINE_DLSYM_FUNC(_name, ucm_orig_##_name, ucm_override_##_name, \
                           _rettype, __VA_ARGS__)


#define _UCM_DEFINE_DLSYM_FUNC(_name, _orig_name, _over_name, _rettype, ...) \
    _rettype _over_name(UCS_FUNC_DEFINE_ARGS(__VA_ARGS__)); \
    \
    /* Call the original function using dlsym(RTLD_NEXT) */ \
    _rettype _orig_name(UCS_FUNC_DEFINE_ARGS(__VA_ARGS__)) \
    { \
        typedef _rettype (*func_ptr_t) (__VA_ARGS__); \
        static func_ptr_t orig_func_ptr = NULL; \
        \
        ucm_trace("%s()", __func__); \
        \
        if (ucs_unlikely(orig_func_ptr == NULL)) { \
            pthread_mutex_lock(&ucm_reloc_get_orig_lock); \
            ucm_reloc_get_orig_thread = pthread_self(); \
            orig_func_ptr = (func_ptr_t)ucm_reloc_get_orig(UCS_PP_QUOTE(_name), \
                                                           _over_name); \
            ucm_reloc_get_orig_thread = (pthread_t)-1; \
            pthread_mutex_unlock(&ucm_reloc_get_orig_lock); \
        } \
        return orig_func_ptr(UCS_FUNC_PASS_ARGS(__VA_ARGS__)); \
    }

#define UCM_DEFINE_REPLACE_DLSYM_FUNC(_name, _rettype, _fail_val, ...) \
    _UCM_DEFINE_DLSYM_FUNC(_name, ucm_orig_##_name, ucm_override_##_name, \
                           _rettype, __VA_ARGS__) \
    _UCM_DEFINE_REPLACE_FUNC(ucm_override_##_name, ucm_##_name, \
                             _rettype, _fail_val, __VA_ARGS__)

/**
 * Defines the following:
 *  - ucm_orig_##_name##_dlsym - calls original function by symbol lookup
 *  - ucm_orig_##_name         - function pointer, initialized by default to
 *                               ucm_orig_##_name##_dlsym
 *  - ucm_override_##_name     - calls ucm_##_name
 */
#define UCM_DEFINE_REPLACE_DLSYM_PTR_FUNC(_name, _rettype, _fail_val, ...) \
    _UCM_DEFINE_DLSYM_FUNC(_name, ucm_orig_##_name##_dlsym, \
                           ucm_override_##_name, _rettype, __VA_ARGS__) \
    \
    _rettype (*ucm_orig_##_name)(UCS_FUNC_DEFINE_ARGS(__VA_ARGS__)) = \
        ucm_orig_##_name##_dlsym; \
    \
    _UCM_DEFINE_REPLACE_FUNC(ucm_override_##_name, ucm_##_name, \
                             _rettype, _fail_val, __VA_ARGS__)

#define UCM_DEFINE_SYSCALL_FUNC(_name, _rettype, _syscall_id, ...) \
    /* Call syscall */ \
    _rettype ucm_orig_##_name(UCS_FUNC_DEFINE_ARGS(__VA_ARGS__)) \
    { \
        return (_rettype)syscall(_syscall_id, UCS_FUNC_PASS_ARGS(__VA_ARGS__)); \
    }

#if UCM_BISTRO_HOOKS
#  define UCM_DEFINE_SELECT_FUNC(_name, _rettype, _syscall_id, ...) \
    _UCM_DEFINE_DLSYM_FUNC(_name, ucm_orig_##_name##_dlsym, \
                           ucm_override_##_name, _rettype, __VA_ARGS__) \
    UCM_DEFINE_SYSCALL_FUNC(_name##_syscall, _rettype, _syscall_id, __VA_ARGS__) \
    _rettype ucm_orig_##_name(UCS_FUNC_DEFINE_ARGS(__VA_ARGS__)) \
    { \
        return (ucm_mmap_hook_mode() == UCM_MMAP_HOOK_BISTRO) ? \
               ucm_orig_##_name##_syscall(UCS_FUNC_PASS_ARGS(__VA_ARGS__)) : \
               ucm_orig_##_name##_dlsym(UCS_FUNC_PASS_ARGS(__VA_ARGS__)); \
    }
#else
#  define UCM_DEFINE_SELECT_FUNC(_name, _rettype, _syscall_id, ...) \
    UCM_DEFINE_DLSYM_FUNC(_name, _rettype, __VA_ARGS__)
#endif


typedef struct {
    ucm_reloc_patch_t patch;
    void              **orig_func_ptr;
} ucm_hook_func_t;


#define UCM_HOOK_FUNC_ENTRY(_func) \
    { \
        {#_func, ucm_override_##_func}, (void**)&ucm_orig_##_func \
    }


/* Installation state of one table of hook functions */
typedef struct {
    /* Bitmap of modes installed for every loaded symbol of the table */
    uint64_t     installed_modes;
    /* First failure of each mode. Once set, the mode is never retried: the
     * failing entry, and the entries before it, may already be patched, and
     * patching an entry again is not safe. */
    ucs_status_t status[UCM_MMAP_HOOK_LAST];
} ucm_hook_state_t;


/* Install one hook function in @a mode, @a func_ptr is the hooked symbol */
typedef ucs_status_t (*ucm_hook_patch_func_t)(ucm_hook_func_t *func,
                                              void *func_ptr,
                                              ucm_mmap_hook_mode_t mode);


static UCS_F_MAYBE_UNUSED ucs_status_t ucm_hook_patch_default(
        ucm_hook_func_t *func, void *func_ptr, ucm_mmap_hook_mode_t mode)
{
    if (mode == UCM_MMAP_HOOK_BISTRO) {
        return ucm_bistro_patch(func_ptr, func->patch.value, func->patch.symbol,
                                func->orig_func_ptr, NULL);
    }

    return ucm_reloc_modify(&func->patch);
}


/* Same as ucm_install_hooks(), but install every entry with @a patch_func */
static UCS_F_MAYBE_UNUSED ucs_status_t ucm_install_hooks_patch(
        ucm_hook_func_t *funcs, const char *name, ucm_mmap_hook_mode_t mode,
        uint64_t hook_modes, ucm_hook_state_t *state,
        ucm_hook_patch_func_t patch_func)
{
    ucm_hook_func_t *func;
    ucs_status_t status;
    void *func_ptr;
    int count;

    ucm_assert((mode == UCM_MMAP_HOOK_BISTRO) || (mode == UCM_MMAP_HOOK_RELOC));

    if (state->installed_modes & UCS_BIT(mode)) {
        return UCS_OK;
    }

    if (state->status[mode] != UCS_OK) {
        ucm_debug("%s memory hooks mode %s failed before, not retrying", name,
                  ucm_mmap_hook_modes[mode]);
        return state->status[mode];
    }

    if (!(hook_modes & UCS_BIT(mode))) {
        ucm_debug("%s memory hooks mode %s is disabled", name,
                  ucm_mmap_hook_modes[mode]);
        return UCS_OK;
    }

    count = 0;
    for (func = funcs; func->patch.symbol != NULL; ++func) {
        func_ptr = ucm_reloc_get_orig(func->patch.symbol, func->patch.value);
        if (func_ptr == NULL) {
            continue;
        }

        status = patch_func(func, func_ptr, mode);
        if (status != UCS_OK) {
            ucm_diag("failed to install %s hook for '%s', %d already installed",
                     ucm_mmap_hook_modes[mode], func->patch.symbol, count);
            state->status[mode] = status;
            return status;
        }

        ucm_debug("installed %s hook for '%s'", ucm_mmap_hook_modes[mode],
                  func->patch.symbol);
        ++count;
    }

    state->installed_modes |= UCS_BIT(mode);
    ucm_info("%s memory hooks mode %s: installed %d hooks", name,
             ucm_mmap_hook_modes[mode], count);
    return UCS_OK;
}


/* Install @a mode (bistro or reloc) for every loaded symbol in @a funcs.
 * Defined static in the header so it compiles into each loadable module
 * (libucm_cuda/libucm_rocm) and resolves the intercepted symbols in that
 * module's context, like ucm_reloc_get_orig().
 * The caller must serialize calls with the same @a state. */
static UCS_F_MAYBE_UNUSED ucs_status_t ucm_install_hooks(
        ucm_hook_func_t *funcs, const char *name, ucm_mmap_hook_mode_t mode,
        uint64_t hook_modes, ucm_hook_state_t *state)
{
    return ucm_install_hooks_patch(funcs, name, mode, hook_modes, state,
                                   ucm_hook_patch_default);
}

#endif
