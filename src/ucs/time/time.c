/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <ucs/time/time.h>
#include <ucs/debug/log.h>
#include <ucs/debug/assert.h>
#include <ucs/sys/process_state.h>


static double clocks_per_sec = -42.0;

static void ucs_cpu_clocks_per_sec_update(void)
{
    clocks_per_sec = ucs_arch_get_clocks_per_sec();
    ucs_debug("arch clock frequency: %.2f Hz", clocks_per_sec);
}

/* The clock frequency is detected again by the next user, since the process
 * may be restored from a checkpoint on a host with another CPU. Threads which
 * do not hold the process state keep reading the clock in the meantime, so the
 * previous frequency stays valid until the new one replaces it. */
static void ucs_cpu_clocks_per_sec_detect(void)
{
#if defined(__x86_64__)
    ucs_x86_init_tsc_freq();
#endif
    ucs_cpu_clocks_per_sec_update();
}

static ucs_process_state_handler_t ucs_cpu_clocks_process_state_handler = {
    .init = ucs_cpu_clocks_per_sec_detect
};

void ucs_init_cpu_clocks_per_sec()
{
    ucs_cpu_clocks_per_sec_update();
    ucs_process_state_register(&ucs_cpu_clocks_process_state_handler);
}

void ucs_cleanup_cpu_clocks_per_sec()
{
    ucs_process_state_unregister(&ucs_cpu_clocks_process_state_handler);
}

double ucs_get_cpu_clocks_per_sec()
{
    ucs_assert(clocks_per_sec > 0.0);
    return clocks_per_sec;
}
