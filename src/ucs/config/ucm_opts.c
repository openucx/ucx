/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2018. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "parser.h"

#include <ucm/api/ucm.h>
#include <ucm/util/log.h>
#include <ucm/util/sys.h>
#include <ucm/mmap/mmap.h>
#include <ucs/sys/compiler.h>


#define UCM_CONFIG_PREFIX   "MEM_"

static const char *ucm_module_unload_prevent_modes[] = {
    [UCM_UNLOAD_PREVENT_MODE_LAZY] = "lazy",
    [UCM_UNLOAD_PREVENT_MODE_NOW]  = "now",
    [UCM_UNLOAD_PREVENT_MODE_NONE] = "none",
    [UCM_UNLOAD_PREVENT_MODE_LAST] = NULL
};

static ucs_config_field_t ucm_global_config_table[] = {
  {"LOG_LEVEL", "warn",
   "Logging level for memory events", ucs_offsetof(ucm_global_config_t, log_level),
   UCS_CONFIG_TYPE_ENUM(ucm_log_level_names)},

  {"ALLOC_ALIGN", "16",
   "Minimal alignment of allocated blocks",
   ucs_offsetof(ucm_global_config_t, alloc_alignment), UCS_CONFIG_TYPE_MEMUNITS},

  {"EVENTS", "yes",
   "Enable memory events",
   ucs_offsetof(ucm_global_config_t, enable_events), UCS_CONFIG_TYPE_BOOL},

  {"MMAP_HOOK_MODE", UCM_DEFAULT_HOOK_MODE_STR,
   "MMAP hook mode\n"
   " none   - Don't set mmap hooks.\n"
   " reloc  - Use ELF relocation table to set hooks."
#if UCM_BISTRO_HOOKS
   "\n bistro - Use binary instrumentation to set hooks."
#endif
   ,ucs_offsetof(ucm_global_config_t, mmap_hook_mode),
                 UCS_CONFIG_TYPE_ENUM(ucm_mmap_hook_modes)},

  {"MALLOC_HOOKS", "yes",
   "Enable using glibc malloc hooks",
   ucs_offsetof(ucm_global_config_t, enable_malloc_hooks),
   UCS_CONFIG_TYPE_BOOL},

  {"MALLOC_RELOC", "yes",
   "Enable installing malloc symbols in the relocation table.\n"
   "This is unsafe and off by default, because sometimes glibc\n"
   "calls malloc/free without going through the relocation table,\n"
   "which would use the original implementation and not ours.",
   ucs_offsetof(ucm_global_config_t, enable_malloc_reloc), UCS_CONFIG_TYPE_BOOL},

  {"CUDA_HOOK_MODE",
#if UCM_BISTRO_HOOKS
   UCM_MMAP_HOOK_BISTRO_STR,
#else
   UCM_MMAP_HOOK_RELOC_STR,
#endif
   "Cuda memory hook modes. A combination of:\n"
   " none   - Don't set Cuda hooks.\n"
   " reloc  - Use ELF relocation table to set hooks. In this mode, if any\n"
   "          part of the application is linked with Cuda runtime statically,\n"
   "          some memory events may be missed and not reported."
#if UCM_BISTRO_HOOKS
   "\n bistro - Use binary instrumentation to set hooks. In this mode, it's\n"
   "            possible to intercept calls from the Cuda runtime library to\n"
   "            Cuda driver APIs, so memory events are reported properly even\n"
   "            for statically-linked applications."
#endif
   ,ucs_offsetof(ucm_global_config_t, cuda_hook_modes),
                 UCS_CONFIG_TYPE_BITMAP(ucm_mmap_hook_modes)},

  {"CUDA_RELOC", "yes",
   "The configuration parameter replaced by UCX_MEM_CUDA_HOOK_MODE",
   UCS_CONFIG_DEPRECATED_FIELD_OFFSET, UCS_CONFIG_TYPE_DEPRECATED},

  {"ROCM_HOOK_MODE",
#if UCM_BISTRO_HOOKS
   UCM_MMAP_HOOK_BISTRO_STR "," UCM_MMAP_HOOK_RELOC_STR,
#else
   UCM_MMAP_HOOK_RELOC_STR,
#endif
   "ROCm memory hook modes. A combination of:\n"
   " none   - Don't set ROCm hooks.\n"
   " reloc  - Use ELF relocation table to set hooks. In this mode, if a caller\n"
   "          resolves the HSA memory APIs via dlopen/dlsym rather than the GOT,\n"
   "          its allocations may be missed and reported as host memory."
#if UCM_BISTRO_HOOKS
   "\n bistro - Use binary instrumentation to set hooks. In this mode, calls\n"
   "            into the HSA runtime are intercepted regardless of how the symbol\n"
   "            was resolved, so device allocations are reported properly."
#endif
   ,ucs_offsetof(ucm_global_config_t, rocm_hook_modes),
                 UCS_CONFIG_TYPE_BITMAP(ucm_mmap_hook_modes)},

  {"ZE_HOOK_MODE", UCM_MMAP_HOOK_RELOC_STR,
   "Level Zero memory hook modes. A combination of:\n"
   " none   - Don't set Level Zero hooks.\n"
   " reloc  - Use ELF relocation table to set hooks. In this mode, if a\n"
   "          caller resolves the Level Zero memory APIs via dlopen/dlsym\n"
   "          rather than the GOT, its allocations are missed and reported\n"
   "          as host memory."
#if UCM_BISTRO_HOOKS
   "\n bistro - Use binary instrumentation to set hooks, which also\n"
   "          intercepts callers that resolve the memory APIs via dlsym.\n"
   "          A patched function starts with a jump instead of its endbr64\n"
   "          landing pad, so this mode is incompatible with enforced\n"
   "          user-space indirect branch tracking (CET IBT). If a required\n"
   "          hook fails, installation reports an error and does not fall\n"
   "          back to reloc. Hooks already installed remain active."
#endif
   "\nWith none, or if installation fails, memory type event registration\n"
   "fails: the process-wide memory type cache is not created, and the\n"
   "registration cache follows UCX_RCACHE_ENABLE.",
   ucs_offsetof(ucm_global_config_t, ze_hook_modes),
   UCS_CONFIG_TYPE_BITMAP(ucm_mmap_hook_modes)},

  {"DYNAMIC_MMAP_THRESH", "yes",
   "Enable dynamic mmap threshold: for every released block, the\n"
   "mmap threshold is adjusted upward to the size of the size of\n"
   "the block, and trim threshold is adjust to twice the size of\n"
   "the dynamic mmap threshold.\n"
   "Note: dynamic mmap threshold is disabled when running on valgrind.",
   ucs_offsetof(ucm_global_config_t, enable_dynamic_mmap_thresh),
   UCS_CONFIG_TYPE_BOOL},

  {"DLOPEN_PROCESS_RPATH", "yes",
   "Process RPATH section of caller module during dynamic libraries opening.",
   ucs_offsetof(ucm_global_config_t, dlopen_process_rpath),
   UCS_CONFIG_TYPE_BOOL},

  {"MODULE_UNLOAD_PREVENT_MODE", "lazy",
   "Module unload prevention mode\n"
   " lazy - use RTLD_LAZY flag to add reference to module.\n"
   " now  - use RTLD_NOW flag to add reference to module.\n"
   " none - don't prevent module unload, use it for debug purposes only.",
   ucs_offsetof(ucm_global_config_t, module_unload_prevent_mode),
   UCS_CONFIG_TYPE_ENUM(ucm_module_unload_prevent_modes)},

  {"BISTRO_FORCE_FAR_JUMP", "n",
   "Force far jump when applying bistro patches. Used for testing purpose.",
   ucs_offsetof(ucm_global_config_t, bistro_force_far_jump),
   UCS_CONFIG_TYPE_BOOL},

  {"BISTRO_GRACE_DURATION", "50ms",
   "Grace period duration to wait for existing code flows to complete when\n"
   "applying bistro patches. This allows threads currently executing patched\n"
   "code to finish before the patch is applied.",
   ucs_offsetof(ucm_global_config_t, bistro_grace_duration),
   UCS_CONFIG_TYPE_TIME},

  {NULL}
};

UCS_CONFIG_DECLARE_TABLE(ucm_global_config_table, "UCM", UCM_CONFIG_PREFIX,
                         ucm_global_config_t)

void ucs_init_ucm_opts()
{
    ucm_global_config_t ucm_opts;

    UCS_CONFIG_ADD_TABLE(ucm_global_config_table, &ucs_config_global_list);

    (void)ucs_config_parser_fill_opts(&ucm_opts,
                                      UCS_CONFIG_GET_TABLE(
                                              ucm_global_config_table),
                                      UCS_DEFAULT_ENV_PREFIX, 0);
    ucm_set_global_opts(&ucm_opts);
}

void ucs_cleanup_ucm_opts()
{
    UCS_CONFIG_REMOVE_TABLE(ucm_global_config_table);
}
