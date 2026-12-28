/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifndef UCS_CONFIG_H_
#define UCS_CONFIG_H_

#include "types.h"

#include <ucs/stats/stats_fwd.h>
#include <ucs/type/status.h>
#include <ucs/sys/compiler_def.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucs/arch/global_opts.h>
#include <stddef.h>
#include <stdio.h>

BEGIN_C_DECLS

/** @file global_opts.h */

#define UCS_GLOBAL_OPTS_WARN_UNUSED_CONFIG    "WARN_UNUSED_ENV_VARS"

/**
 * UCS global options.
 */
typedef struct {

    /* Log level above which log messages will be printed for default component */
    ucs_log_component_config_t log_component;

    /* Log file */
    char                       *log_file;

    /* Maximal log file size */
    size_t                     log_file_size;

    /* Maximal backup log files count that could be created by log infrastructure */
    unsigned                   log_file_rotate;

    /* Size of log buffer for one message */
    size_t                     log_buffer_size;

    /* Maximal amount of packet data to print per packet */
    size_t                     log_data_size;

    /* Enable ucs_print() output */
    int                        log_print_enable;

    /* Enable FIFO behavior for memory pool, instead of LIFO. Useful for
     * debugging because object pointers are not recycled. */
    int                        mpool_fifo;

    /* Handle errors mode */
    uint64_t                   handle_errors;

    /* Error signals */
    UCS_CONFIG_ARRAY_FIELD(int, signals) error_signals;

    /* If not empty, send mail notifications to that address in case of error */
    char                       *error_mail_to;

    /* Footer for error report mail notification */
    char                       *error_mail_footer;

    /* If not NULL, attach gdb to the process in case of error */
    char                       *gdb_command;

    /* Signal number which causes to enter debug mode */
    unsigned                   debug_signo;

    /* Log level to trigger error handling */
    ucs_log_level_t            log_level_trigger;

    /* Issue warning about UCX_ env vars which were not used by config parser */
    int                        warn_unused_env_vars;

    /** Memtype cache */
    ucs_ternary_auto_value_t   enable_memtype_cache;

    /* Destination for statistics: udp:host:port / file:path / stdout
     */
    char                       *stats_dest;

    /* Trigger to dump statistics */
    char                       *stats_trigger;

    /* Named pipe file path for tuning.
     */
    char                       *tuning_path;

    /* Number of performance stall loops to perform */
    size_t                     perf_stall_loops;

    /* Signal number used by async handler (for signal mode) */
    unsigned                   async_signo;

    /* Destination for detailed memory tracking results: none / stdout / stderr
     */
    char                       *memtrack_dest;

    /* Memory limit handled by memtrack to abort application */
    size_t                     memtrack_limit;

    /* Profiling mode */
    uint64_t                   profile_mode;

    /* Profiling output file name */
    char                       *profile_file;

    /* Limit for profiling log size */
    size_t                     profile_log_size;

    /* Counters to be included in statistics summary */
    ucs_config_names_array_t   stats_filter;

    /* statistics format options */
    ucs_stats_formats_t        stats_format;

    /* Topology detection modules to use */
    ucs_config_names_array_t   topo_prio;

    /* Assumed path of PCIe peer-to-peer traffic between PCI devices under the
       same root port: detect it, or assume one path for all devices */
    ucs_topo_pci_p2p_path_t    topo_pci_p2p_path;

    /* Enable VFS monitoring */
    int                        vfs_enable;

    /* Listening UNIX socket path of the VFS daemon */
    char                       *vfs_sock_path;

    /* registration cache checks if physical pages are not moved */
    unsigned                   rcache_check_pfn;

    /* directory for loadable modules */
    char                       *module_dir;

    /* log level for module loader code */
    ucs_log_level_t            module_log_level;

    /* which modules to load */
    ucs_config_allow_list_t    modules;

    /* additional directories to search for loadable plugin modules */
    ucs_config_names_array_t   plugin_path;

    /* arch-specific global options */
    ucs_arch_global_opts_t     arch;

    /* Enable affinity for virtual monitoring filesystem service thread */
    int                        vfs_thread_affinity;

    /* Boundary thresholds for the size distribution of registered cache
       regions. Intermediate thresholds are power-of-2 numbers between these
       values. */
    size_t                     rcache_stat_min;
    size_t                     rcache_stat_max;

    /* Kernel route and host address cache TTL in seconds; 0 disables it.
       Global options are parsed before the CPU clock is initialized, so the
       time cannot be stored in clock units. */
    double                     netlink_route_cache_ttl;

    /* Timeout in seconds to wait for each reply message of a netlink request */
    double                     netlink_timeout;

    /* Estimated latency and bandwidth between devices according to distance
       within the sysfs device tree */
    struct {
        /* Connection traversing PCIe as well as a PCIe Host Bridge */
        ucs_sys_dev_distance_t phb;
        /* Connection traversing PCIe as well as the interconnect between PCIe
           Host Bridges within a NUMA node */
        ucs_sys_dev_distance_t node;
        /* Connection traversing PCIe as well as the SMP interconnect between
           NUMA nodes */
        ucs_sys_dev_distance_t sys;
    } dist;
} ucs_global_opts_t;


extern ucs_global_opts_t ucs_global_opts;

void ucs_global_opts_init(void);
void ucs_global_opts_cleanup(void);
ucs_status_t ucs_global_opts_set_value(const char *name, const char *value);
ucs_status_t ucs_global_opts_get_value(const char *name, char *value,
                                       size_t max);
ucs_status_t ucs_global_opts_clone(void *dst);
void ucs_global_opts_release(void);
void ucs_global_opts_print(FILE *stream, ucs_config_print_flags_t print_flags);

/**
 * Check if a field is read-only.
 *
 * @param name Field name to check.
 * @return     1 if the field is read-only, 0 otherwise.
 */
int ucs_global_opts_is_read_only(const char *name);

END_C_DECLS

#endif
