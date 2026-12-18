/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 * Copyright (C) ARM Ltd. 2016.  ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2023.  ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "ucp_context.h"
#include "ucp_gpu_nic_assignment.h"
#include "ucp_request.h"
#include "ucp_tl_info.h"

#include <ucs/config/parser.h>
#include <ucs/algorithm/qsort_r.h>
#include <ucs/algorithm/crc.h>
#include <ucs/arch/atomic.h>
#include <ucs/arch/cpu.h>
#include <ucs/datastruct/mpool.inl>
#include <ucs/datastruct/queue.h>
#include <ucs/datastruct/string_set.h>
#include <ucs/debug/log.h>
#include <ucs/debug/debug_int.h>
#include <ucs/sys/compiler.h>
#include <ucs/sys/math.h>
#include <ucs/sys/string.h>
#include <ucs/sys/topo/base/topo.h>
#include <ucs/type/init_once.h>
#include <ucs/vfs/base/vfs_cb.h>
#include <ucs/vfs/base/vfs_obj.h>
#include <string.h>
#include <dlfcn.h>


#define UCP_RSC_CONFIG_ALL    "all"

#define UCP_AM_HANDLER_FOREACH(_macro) \
    _macro(UCP_AM_ID_WIREUP) \
    _macro(UCP_AM_ID_EAGER_ONLY) \
    _macro(UCP_AM_ID_EAGER_FIRST) \
    _macro(UCP_AM_ID_EAGER_MIDDLE) \
    _macro(UCP_AM_ID_EAGER_SYNC_ONLY) \
    _macro(UCP_AM_ID_EAGER_SYNC_FIRST) \
    _macro(UCP_AM_ID_EAGER_SYNC_ACK) \
    _macro(UCP_AM_ID_RNDV_RTS) \
    _macro(UCP_AM_ID_RNDV_ATS) \
    _macro(UCP_AM_ID_RNDV_RTR) \
    _macro(UCP_AM_ID_RNDV_DATA) \
    _macro(UCP_AM_ID_OFFLOAD_SYNC_ACK) \
    _macro(UCP_AM_ID_STREAM_DATA) \
    _macro(UCP_AM_ID_RNDV_ATP) \
    _macro(UCP_AM_ID_PUT) \
    _macro(UCP_AM_ID_GET_REQ) \
    _macro(UCP_AM_ID_GET_REP) \
    _macro(UCP_AM_ID_ATOMIC_REQ) \
    _macro(UCP_AM_ID_ATOMIC_REP) \
    _macro(UCP_AM_ID_CMPL) \
    _macro(UCP_AM_ID_AM_SINGLE) \
    _macro(UCP_AM_ID_AM_FIRST) \
    _macro(UCP_AM_ID_AM_MIDDLE) \
    _macro(UCP_AM_ID_AM_SINGLE_REPLY) \
    _macro(UCP_AM_ID_AM_FIRST_PSN) \
    _macro(UCP_AM_ID_AM_MIDDLE_PSN)

#define UCP_AM_HANDLER_DECL(_id) extern ucp_am_handler_t ucp_am_handler_##_id;

#define UCP_AM_HANDLER_ENTRY(_id) [_id] = &ucp_am_handler_##_id,

#define UCP_CPU_EST_BCOPY_BW_DEFAULT         (7000 * UCS_MBYTE)
#define UCP_CPU_EST_BCOPY_BW_DEFAULT_PROTOV1 (5800 * UCS_MBYTE)
#define UCP_CPU_EST_BCOPY_BW_AMD_PROTOV1     (5008 * UCS_MBYTE)

#define UCP_TL_AUX_SUFFIX    "aux"
#define UCP_TL_AUX(_tl_name) _tl_name ":" UCP_TL_AUX_SUFFIX

/* Factor to multiply with in order to get infinite latency */
#define UCP_CONTEXT_INFINITE_LAT_FACTOR 100

typedef enum ucp_transports_list_search_result {
    UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY             = UCS_BIT(0),
    UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_MAIN         = UCS_BIT(1),
    UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_ALIAS        = UCS_BIT(2),
    UCP_TRANSPORTS_LIST_SEARCH_RESULT_TL_AND_AUX_IN_ALIAS = UCS_BIT(3)
} ucp_transports_list_search_result_t;


/* Declare all am handlers */
UCP_AM_HANDLER_FOREACH(UCP_AM_HANDLER_DECL)

ucp_am_handler_t *ucp_am_handlers[UCP_AM_ID_LAST] = {
    UCP_AM_HANDLER_FOREACH(UCP_AM_HANDLER_ENTRY)
};

static const char *ucp_atomic_modes[] = {
    [UCP_ATOMIC_MODE_CPU]    = "cpu",
    [UCP_ATOMIC_MODE_DEVICE] = "device",
    [UCP_ATOMIC_MODE_GUESS]  = "guess",
    [UCP_ATOMIC_MODE_LAST]   = NULL,
};

static const char *ucp_fence_modes[] = {
    [UCP_FENCE_MODE_WEAK]     = "weak",
    [UCP_FENCE_MODE_STRONG]   = "strong",
    [UCP_FENCE_MODE_AUTO]     = "auto",
    [UCP_FENCE_MODE_EP_BASED] = "ep_based",
    [UCP_FENCE_MODE_LAST]     = NULL
};

static const char *ucp_am_lane_modes[] = {
    [UCP_AM_LANE_MODE_AUTO]      = "auto",
    [UCP_AM_LANE_MODE_DEDICATED] = "dedicated",
    [UCP_AM_LANE_MODE_LAST]      = NULL
};

static const char *ucp_failover_modes[] = {
    [UCP_FAILOVER_MODE_AUTO]  = "auto",
    [UCP_FAILOVER_MODE_SW]    = "sw",
    [UCP_FAILOVER_MODE_TOKEN] = "token",
    [UCP_FAILOVER_MODE_LAST]  = NULL
};

static const char *ucp_gpu_nic_assignment_modes[] = {
    [UCP_GPU_NIC_ASSIGNMENT_MODE_AUTO]        = "auto",
    [UCP_GPU_NIC_ASSIGNMENT_MODE_OFF]         = "off",
    [UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP]        = "flip",
    [UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN] = "round_robin",
    [UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED]      = "shared",
    [UCP_GPU_NIC_ASSIGNMENT_MODE_LAST]        = NULL
};

enum {
    UCP_RAILS_AUTO,
    UCP_RAILS_LAST
};

static const char *ucp_rails_auto_names[] = {
    [UCP_RAILS_AUTO] = "auto",
    [UCP_RAILS_LAST] = NULL
};

#define UCP_CONFIG_TYPE_RAILS \
    UCS_CONFIG_TYPE_KEY_VALUE( \
            UCS_CONFIG_TYPE_UINT_ENUM(ucp_rails_auto_names), \
            {"default", "limit for buffers that 'assigned' doesn't cover", \
             ucs_offsetof(ucp_max_rails_t, max_lanes)}, \
            {"assigned", \
             "limit for GPU buffers whose GPU has NICs assigned by " \
             "UCX_GPU_NIC_ASSIGNMENT_MODE; 'auto' lifts the limit, so these " \
             "buffers use every lane left after the assignment removes the " \
             "lanes on other NICs", \
             ucs_offsetof(ucp_max_rails_t, max_assigned_lanes)}, \
            {NULL})

static const char *ucp_rndv_modes[] = {
    [UCP_RNDV_MODE_AUTO]         = "auto",
    [UCP_RNDV_MODE_GET_ZCOPY]    = "get_zcopy",
    [UCP_RNDV_MODE_PUT_ZCOPY]    = "put_zcopy",
    [UCP_RNDV_MODE_GET_PIPELINE] = "get_ppln",
    [UCP_RNDV_MODE_PUT_PIPELINE] = "put_ppln",
    [UCP_RNDV_MODE_AM]           = "am",
    [UCP_RNDV_MODE_RKEY_PTR]     = "rkey_ptr",
    [UCP_RNDV_MODE_LAST]         = NULL,
};

static size_t ucp_rndv_frag_default_sizes[] = {
    [UCS_MEMORY_TYPE_HOST]         = 512 * UCS_KBYTE,
    [UCS_MEMORY_TYPE_CUDA]         = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_CUDA_MANAGED] = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_ROCM]         = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_ROCM_MANAGED] = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_RDMA]         = 0,
    [UCS_MEMORY_TYPE_ZE_HOST]      = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_ZE_DEVICE]    = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_ZE_MANAGED]   = 4 * UCS_MBYTE,
    [UCS_MEMORY_TYPE_LAST]         = 0
};

static size_t ucp_rndv_frag_default_num_elems[] = {
    [UCS_MEMORY_TYPE_HOST]         = 128,
    [UCS_MEMORY_TYPE_CUDA]         = 128,
    [UCS_MEMORY_TYPE_CUDA_MANAGED] = 128,
    [UCS_MEMORY_TYPE_ROCM]         = 128,
    [UCS_MEMORY_TYPE_ROCM_MANAGED] = 128,
    [UCS_MEMORY_TYPE_RDMA]         = 0,
    [UCS_MEMORY_TYPE_ZE_HOST]      = 128,
    [UCS_MEMORY_TYPE_ZE_DEVICE]    = 128,
    [UCS_MEMORY_TYPE_ZE_MANAGED]   = 128,
    [UCS_MEMORY_TYPE_LAST]         = 0
};

const char *ucp_object_versions[] = {
    [UCP_OBJECT_VERSION_V1]   = "v1",
    [UCP_OBJECT_VERSION_V2]   = "v2",
    [UCP_OBJECT_VERSION_LAST] = NULL
};

const char *ucp_extra_op_attr_flags_names[] = {
    [UCP_OP_ATTR_INDEX(UCP_OP_ATTR_FLAG_NO_IMM_CMPL)]    = "no_imm_cmpl",
    [UCP_OP_ATTR_INDEX(UCP_OP_ATTR_FLAG_FAST_CMPL)]      = "fast_cmpl",
    [UCP_OP_ATTR_INDEX(UCP_OP_ATTR_FLAG_FORCE_IMM_CMPL)] = "force_imm_cmpl",
    [UCP_OP_ATTR_INDEX(UCP_OP_ATTR_FLAG_MULTI_SEND)]     = "multi_send",
    NULL
};

static UCS_CONFIG_DEFINE_ARRAY(memunit_sizes, sizeof(size_t),
                               UCS_CONFIG_TYPE_MEMUNITS);

static ucs_config_field_t ucp_context_config_table[] = {
  {"SELECT_DISTANCE_MD", "cuda_cpy",
   "MD whose distance is queried when evaluating transport selection score",
   ucs_offsetof(ucp_context_config_t, select_distance_md), UCS_CONFIG_TYPE_STRING},

  {"MEMTYPE_REG_WHOLE_ALLOC_TYPES", "cuda,rocm",
   "Memory types which have whole allocations registered.\n"
   "Allowed memory types: cuda, rocm, rocm-managed, ze-host, ze-device, ze-managed",
   ucs_offsetof(ucp_context_config_t, reg_whole_alloc_bitmap),
   UCS_CONFIG_TYPE_BITMAP(ucs_memory_type_names)},

  {"RNDV_MEMTYPE_DIRECT_SIZE", "inf",
   "Maximum size for mem type direct in rendezvous protocol\n",
   ucs_offsetof(ucp_context_config_t, rndv_memtype_direct_size),
   UCS_CONFIG_TYPE_MEMUNITS},

  {"BCOPY_THRESH", "auto",
   "Threshold for switching from short to bcopy protocol",
   ucs_offsetof(ucp_context_config_t, bcopy_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"RNDV_THRESH", UCS_VALUE_AUTO_STR,
   "Threshold for switching from eager to rendezvous protocol", 0,
    UCS_CONFIG_TYPE_KEY_VALUE(UCS_CONFIG_TYPE_MEMUNITS,
        {"intra", "threshold for intra-node communication",
         ucs_offsetof(ucp_context_config_t, rndv_intra_thresh)},
        {"inter", "threshold for inter-node communication",
         ucs_offsetof(ucp_context_config_t, rndv_inter_thresh)},
        {NULL}
  )},

  {"RNDV_SEND_NBR_THRESH", "256k",
   "Threshold for switching from eager to rendezvous protocol in ucp_tag_send_nbr().\n"
   "Relevant only if UCX_RNDV_THRESH is set to \"auto\".",
   ucs_offsetof(ucp_context_config_t, rndv_send_nbr_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"RNDV_THRESH_FALLBACK", "inf",
   "Message size to start using the rendezvous protocol in case the calculated threshold\n"
   "is zero or negative",
   ucs_offsetof(ucp_context_config_t, rndv_thresh_fallback), UCS_CONFIG_TYPE_MEMUNITS},

  {"RNDV_PERF_DIFF", "1",
   "The percentage allowed for performance difference between rendezvous and "
   "the eager_zcopy protocol",
   ucs_offsetof(ucp_context_config_t, rndv_perf_diff), UCS_CONFIG_TYPE_DOUBLE},

  {"MULTI_LANE_MAX_RATIO", "4",
   "Maximal allowed ratio between slowest and fastest lane in a multi-lane\n"
   "protocol. Lanes slower than the specified ratio will not be used.",
   ucs_offsetof(ucp_context_config_t, multi_lane_max_ratio), UCS_CONFIG_TYPE_DOUBLE},

  {"MULTI_PATH_RATIO", "auto",
   "Bandwidth efficiency ratio when more than one path per device is used.\n"
   "This value represents the fraction of bandwidth taken by each connection\n"
   "on the same device. A value of 'auto' means that fraction is calculated\n"
   "based on the maximal number of paths supported by the device.",
   ucs_offsetof(ucp_context_config_t, multi_path_ratio),
   UCS_CONFIG_TYPE_POS_DOUBLE},

  {"HOST_MEM_DEVICE_LANES", "n",
   "Guarantee device API lanes over transports which can also access host\n"
   "memory (e.g. network transports). If disabled, fewer resources are\n"
   "allocated.",
   ucs_offsetof(ucp_context_config_t, host_mem_device_lanes),
   UCS_CONFIG_TYPE_BOOL},

  {"MAX_EAGER_LANES", NULL, "",
   ucs_offsetof(ucp_context_config_t, max_eager_lanes), UCS_CONFIG_TYPE_UINT},

  {"MAX_EAGER_RAILS", "1",
   "Maximal number of devices on which an eager operation may be executed in parallel",
   ucs_offsetof(ucp_context_config_t, max_eager_lanes), UCS_CONFIG_TYPE_UINT},

  {"MAX_RNDV_LANES", NULL, "",
   ucs_offsetof(ucp_context_config_t, max_rndv_rails), UCP_CONFIG_TYPE_RAILS},

  {"MAX_RNDV_RAILS", "2,assigned:auto",
   "Maximal number of devices on which a rendezvous operation may be executed in parallel",
   ucs_offsetof(ucp_context_config_t, max_rndv_rails), UCP_CONFIG_TYPE_RAILS},

  {"MAX_RMA_LANES", NULL, "",
   ucs_offsetof(ucp_context_config_t, max_rma_rails), UCP_CONFIG_TYPE_RAILS},

  {"MAX_RMA_RAILS", "1,assigned:auto",
   "Maximal number of devices on which a RMA operation may be executed in parallel",
   ucs_offsetof(ucp_context_config_t, max_rma_rails), UCP_CONFIG_TYPE_RAILS},

  {"AM_LANE_MODE", "auto",
   "Controls whether the active-message lane is separated from high-bandwidth\n"
   "RMA operations, including large PUT, GET, and rendezvous transfers. A\n"
   "dedicated lane avoids head-of-line blocking of active messages behind RMA\n"
   "operations, but may create an additional transport endpoint. Must be set\n"
   "to the same value on all connected processes, and left to the default when\n"
   "connecting to UCX versions without this option.\n"
   " auto      - use a dedicated lane only on transports where transmit\n"
   "             progress can depend on an unrelated receive completion.\n"
   " dedicated - always use a dedicated lane when the tag-matching or\n"
   "             active-message API is requested.",
   ucs_offsetof(ucp_context_config_t, am_lane_mode),
   UCS_CONFIG_TYPE_ENUM(ucp_am_lane_modes)},

  {"MIN_RNDV_CHUNK_SIZE", "16k",
   "Minimum chunk size to split the message sent with rendezvous protocol on\n"
   "multiple rails. Must be greater than 0.",
   ucs_offsetof(ucp_context_config_t, min_rndv_chunk_size), UCS_CONFIG_TYPE_MEMUNITS},

  {"MIN_RMA_CHUNK_SIZE", "8k",
   "Minimum chunk size to split the message sent with RMA protocol on\n"
   "multiple rails. Must be greater than 0.",
   ucs_offsetof(ucp_context_config_t, min_rma_chunk_size), UCS_CONFIG_TYPE_MEMUNITS},

  {"RMA_ZCOPY_MAX_SEG_SIZE", "auto",
   "Max size of a segment for rma/rndv zcopy.",
   ucs_offsetof(ucp_context_config_t, rma_zcopy_max_seg_size), UCS_CONFIG_TYPE_MEMUNITS},

  {"RNDV_SCHEME", "auto",
   "Communication scheme in RNDV protocol.\n"
   " get_zcopy - use get_zcopy scheme in RNDV protocol.\n"
   " put_zcopy - use put_zcopy scheme in RNDV protocol.\n"
   " get_ppln  - use pipelined get_zcopy scheme in RNDV protocol.\n"
   " put_ppln  - use pipelined put_zcopy scheme in RNDV protocol.\n"
   " rkey_ptr  - use rkey_ptr in RNDV protocol.\n"
   " am        - use active message scheme in RNDV protocol.\n"
   " auto      - runtime automatically chooses optimal scheme to use.",
   ucs_offsetof(ucp_context_config_t, rndv_mode), UCS_CONFIG_TYPE_ENUM(ucp_rndv_modes)},

  {"RKEY_PTR_SEG_SIZE", "512k",
   "Segment size that is used to perform data transfer when doing RKEY PTR progress",
   ucs_offsetof(ucp_context_config_t, rkey_ptr_seg_size), UCS_CONFIG_TYPE_MEMUNITS},

  {"ZCOPY_THRESH", "auto",
   "Threshold for switching from buffer copy to zero copy protocol",
   ucs_offsetof(ucp_context_config_t, zcopy_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"BCOPY_BW", "auto",
   "Estimation of buffer copy bandwidth",
   ucs_offsetof(ucp_context_config_t, bcopy_bw), UCS_CONFIG_TYPE_BW},

  {"ATOMIC_MODE", "guess",
   "Atomic operations synchronization mode.\n"
   " cpu    - atomic operations are consistent with respect to the CPU.\n"
   " device - atomic operations are performed on one of the transport devices,\n"
   "          and there is guarantee of consistency with respect to the CPU."
   " guess  - atomic operations mode is configured based on underlying\n"
   "          transport capabilities. If one of active transports supports\n"
   "          the DEVICE atomic mode, the DEVICE mode is selected.\n"
   "          Otherwise the CPU mode is selected.",
   ucs_offsetof(ucp_context_config_t, atomic_mode), UCS_CONFIG_TYPE_ENUM(ucp_atomic_modes)},

  {"ADDRESS_DEBUG_INFO",
#if ENABLE_DEBUG_DATA
   "y",
#else
   "n",
#endif
   "Add debugging information to worker address.",
   ucs_offsetof(ucp_context_config_t, address_debug_info), UCS_CONFIG_TYPE_BOOL},

  {"MAX_WORKER_NAME", NULL, "",
   ucs_offsetof(ucp_context_config_t, max_worker_address_name),
   UCS_CONFIG_TYPE_UINT},

  {"MAX_WORKER_ADDRESS_NAME", UCS_PP_MAKE_STRING(UCP_WORKER_ADDRESS_NAME_MAX),
   "Maximal length of worker address name. Sent to remote peer as part of\n"
   "worker address if UCX_ADDRESS_DEBUG_INFO is set to 'yes'",
   ucs_offsetof(ucp_context_config_t, max_worker_address_name),
   UCS_CONFIG_TYPE_UINT},

  {"USE_MT_MUTEX", "n", "Use mutex for multithreading support in UCP.\n"
   "n      - Not use mutex for multithreading support in UCP (use spinlock by default).\n"
   "y      - Use mutex for multithreading support in UCP.",
   ucs_offsetof(ucp_context_config_t, use_mt_mutex), UCS_CONFIG_TYPE_BOOL},

  {"ADAPTIVE_PROGRESS", "y",
   "Enable adaptive progress mechanism, which turns on polling only on active\n"
   "transport interfaces.",
   ucs_offsetof(ucp_context_config_t, adaptive_progress), UCS_CONFIG_TYPE_BOOL},

  {"SEG_SIZE", "8192",
   "Size of a segment in the worker preregistered memory pool.",
   ucs_offsetof(ucp_context_config_t, seg_size), UCS_CONFIG_TYPE_MEMUNITS},

  {"TM_THRESH", "1024", /* TODO: calculate automatically */
   "Threshold for using tag matching offload capabilities.\n"
   "Smaller buffers will not be posted to the transport.",
   ucs_offsetof(ucp_context_config_t, tm_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"TM_MAX_BB_SIZE", "1024", /* TODO: calculate automatically */
   "Maximal size for posting \"bounce buffer\" (UCX internal preregistered memory) for\n"
   "tag offload receives. When message arrives, it is copied into the user buffer (similar\n"
   "to eager protocol). The size values has to be equal or less than segment size.\n"
   "Also the value has to be bigger than UCX_TM_THRESH to take an effect." ,
   ucs_offsetof(ucp_context_config_t, tm_max_bb_size), UCS_CONFIG_TYPE_MEMUNITS},

  {"TM_FORCE_THRESH", "8192", /* TODO: calculate automatically */
   "Threshold for forcing tag matching offload mode. Every tag receive operation\n"
   "with buffer bigger than this threshold would force offloading of all uncompleted\n"
   "non-offloaded receive operations to the transport (e. g. operations with\n"
   "buffers below the UCX_TM_THRESH value). Offloading may be unsuccessful in certain\n"
   "cases (non-contig buffer, or sender wildcard).",
   ucs_offsetof(ucp_context_config_t, tm_force_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"TM_SW_RNDV", "n",
   "Use software rendezvous protocol even when tag matching offload is enabled.\n"
   "In this case tag matching offload will be used for messages sent with eager\n"
   "protocol only. If the value is set to \"try\", the rendezvous protocol is\n"
   "selected automatically according to the performance characteristics.",
   ucs_offsetof(ucp_context_config_t, tm_sw_rndv), UCS_CONFIG_TYPE_TERNARY},

  {"NUM_EPS", "auto",
   "An optimization hint of how many endpoints would be created on this context.\n"
   "Does not affect semantics, but only transport selection criteria and the\n"
   "resulting performance.\n"
   " If set to a value different from \"auto\" it will override the value passed\n"
   "to ucp_init()",
   ucs_offsetof(ucp_context_config_t, estimated_num_eps), UCS_CONFIG_TYPE_ULUNITS},

  {"NUM_PPN", "auto",
   "An optimization hint for the number of processes expected to be launched\n"
   "on a single node. Does not affect semantics, only transport selection criteria\n"
   "and the resulting performance.",
   ucs_offsetof(ucp_context_config_t, estimated_num_ppn), UCS_CONFIG_TYPE_ULUNITS},

  {"RNDV_FRAG_MEM_TYPE", NULL, "",
   ucs_offsetof(ucp_context_config_t, rndv_frag_mem_types),
   UCS_CONFIG_TYPE_BITMAP(ucs_memory_type_names)},

  {"RNDV_FRAG_MEM_TYPES", "host,cuda",
   "Memory types of fragments used for RNDV pipeline protocol.\n"
   "Allowed memory types are: host, cuda, rocm, ze-host, ze-device",
   ucs_offsetof(ucp_context_config_t, rndv_frag_mem_types),
   UCS_CONFIG_TYPE_BITMAP(ucs_memory_type_names)},

  {"MEMTYPE_COPY_ENABLE", "y",
   "Allows memory type copies. This option influences protocol selection.\n",
   ucs_offsetof(ucp_context_config_t, memtype_copy_enable), UCS_CONFIG_TYPE_BOOL},

  {"RNDV_PIPELINE_SEND_THRESH", "inf",
   "RNDV size threshold to enable sender side pipeline for mem type",
   ucs_offsetof(ucp_context_config_t, rndv_pipeline_send_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"RNDV_PIPELINE_SHM_ENABLE", "y",
   "Use two stage pipeline rendezvous protocol for intra-node GPU to GPU transfers",
   ucs_offsetof(ucp_context_config_t, rndv_shm_ppln_enable), UCS_CONFIG_TYPE_BOOL},

  {"RNDV_PIPELINE_SHM_CUDA_STAGING_FORCE", "n",
   "Prefer the copy-to-attached host-staged path for intra-node\n"
   "CUDA-to-CUDA tag rendezvous only when RNDV_SCHEME is auto\n"
   "and the pipeline is enabled and available. AM rdnv and RMA rdnv\n"
   "are not forced. This parameter is a temporary workaround\n"
   "and may be removed in future releases.\n"
   "Other rendezvous protocols remain as fallback.",
   ucs_offsetof(ucp_context_config_t, rndv_shm_cuda_staging_force),
   UCS_CONFIG_TYPE_BOOL},

  {"RNDV_PIPELINE_ERROR_HANDLING", "n",
   "Allow using error handling protocol in the rendezvous pipeline protocol\n"
   "even if invalidation workflow isn't supported",
   ucs_offsetof(ucp_context_config_t, rndv_errh_ppln_enable), UCS_CONFIG_TYPE_BOOL},

  {"RNDV_FRAG_WORKER_MAX_MEM", "auto",
   "Maximum amount of memory a worker may use for rendezvous staging\n"
   "fragments. Both \"auto\" and \"inf\" mean no limit. This setting has no\n"
   "effect when PROTO_ENABLE=n. The same limit is applied independently to\n"
   "each fragment memory type, and per device when available. It is\n"
   "converted to a fragment count using RNDV_FRAG_SIZE. When the limit is\n"
   "reached, further fragment requests are queued until fragments are\n"
   "released. The limit is at least two fragments. See also\n"
   "RNDV_FRAG_RTR_RATIO",
   ucs_offsetof(ucp_context_config_t, rndv_frag_worker_max_mem),
   UCS_CONFIG_TYPE_MEMUNITS},

  {"RNDV_FRAG_RTR_RATIO", "0.8",
   "Fraction of RNDV_FRAG_WORKER_MAX_MEM which fragments posted to receive\n"
   "data (RTR) may use at once, in the range (0, 1). The rest is kept for\n"
   "the put/get operations which move the data, so that they can always\n"
   "make progress: an RTR fragment is released only when the peer's data\n"
   "arrives, and the peer needs a fragment of its own to send it, so\n"
   "without a reserve both peers could wait for each other forever",
   ucs_offsetof(ucp_context_config_t, rndv_frag_rtr_ratio),
   UCS_CONFIG_TYPE_POS_DOUBLE},

  {"FLUSH_WORKER_EPS", "y",
   "Enable flushing the worker by flushing its endpoints. Allows completing\n"
   "the flush operation in a bounded time even if there are new requests on\n"
   "another thread, or incoming active messages, but consumes more resources.",
   ucs_offsetof(ucp_context_config_t, flush_worker_eps), UCS_CONFIG_TYPE_BOOL},

  {"FENCE_MODE", "auto",
   "Fence mode used in ucp_worker_fence routine.\n"
   " weak     - use weak fence mode.\n"
   " strong   - use strong fence mode.\n"
   " auto     - automatically detect fence mode.\n"
   " ep_based - use endpoint-based fence mode.",
   ucs_offsetof(ucp_context_config_t, fence_mode),
   UCS_CONFIG_TYPE_ENUM(ucp_fence_modes)},

  {"UNIFIED_MODE", "n",
   "Enable various optimizations intended for homogeneous environment.\n"
   "Enabling this mode implies that the local transport resources/devices\n"
   "of all entities which connect to each other are the same.",
   ucs_offsetof(ucp_context_config_t, unified_mode), UCS_CONFIG_TYPE_BOOL},

  {"CM_USE_ALL_DEVICES", "y",
   "When creating client/server endpoints, use all available devices.\n"
   "If disabled, use only the one device on which the connection\n"
   "establishment is done",
   ucs_offsetof(ucp_context_config_t, cm_use_all_devices), UCS_CONFIG_TYPE_BOOL},

  {"LISTENER_BACKLOG", "auto",
   "'auto' means that each transport would use its maximal allowed value.\n"
   "If a value larger than what a transport supports is set, the backlog value\n"
   "would be cut to that maximal value.",
   ucs_offsetof(ucp_context_config_t, listener_backlog), UCS_CONFIG_TYPE_ULUNITS},

  {"PROTO_ENABLE", "y",
   "Enable new protocol selection logic",
   ucs_offsetof(ucp_context_config_t, proto_enable), UCS_CONFIG_TYPE_BOOL},

  {"PROTO_REQUEST_RESET", "n",
   "Experimental: forces reset of pending request when an endpoint has been\n"
   "connected, useful for testing purposes only",
   ucs_offsetof(ucp_context_config_t, proto_request_reset), UCS_CONFIG_TYPE_BOOL},

  {"KEEPALIVE_INTERVAL", "20s",
   "Time interval between keepalive rounds. Must be non-zero value.",
   ucs_offsetof(ucp_context_config_t, keepalive_interval),
   UCS_CONFIG_TYPE_TIME_UNITS},

  {"KEEPALIVE_NUM_EPS", "128",
   "Maximal number of endpoints to check on every keepalive round\n"
   "(inf - check all endpoints on every round, must be greater than 0)",
   ucs_offsetof(ucp_context_config_t, keepalive_num_eps), UCS_CONFIG_TYPE_UINT},

  {"RECOVERY_RETRIES", "inf",
   "Maximum number of recovery rounds before a partially failed endpoint\n"
   "is declared fully failed (inf - retry indefinitely while an\n"
   "alternative path for recovery remains, must be greater than 0).\n"
   "An endpoint with no alternative path for recovery fails immediately.\n"
   "Each round occurs after UCX_KEEPALIVE_INTERVAL.\n"
   "Applies only to endpoints created with UCP_ERR_HANDLING_MODE_FAILOVER.",
   ucs_offsetof(ucp_context_config_t, recovery_retries),
   UCS_CONFIG_TYPE_UINT},

  {"FAILOVER_MODE", "auto",
   "Failover method for endpoints created with\n"
   "UCP_ERR_HANDLING_MODE_FAILOVER.\n"
   " auto  - auto selected recovery protocol. Transport selection is\n"
   "         unchanged. Selects software PSN when UCX_IB_INDIRECT_ATOMIC\n"
   "         is enabled.\n"
   " sw    - force software PSN based recovery protocol. Transport\n"
   "         selection is unchanged.\n"
   " token - force token based retransmits. Transports that do not support\n"
   "         the required capabilities are disabled. Rejected when\n"
   "         UCX_IB_INDIRECT_ATOMIC is enabled.",
   ucs_offsetof(ucp_context_config_t, failover_mode),
   UCS_CONFIG_TYPE_ENUM(ucp_failover_modes)},

  {"DYNAMIC_TL_SWITCH_INTERVAL", "inf",
   "Time interval between dynamic transport switching rounds. Must be\n"
   "non-zero value. use 'inf' to disable this feature.",
   ucs_offsetof(ucp_context_config_t, dynamic_tl_switch_interval),
   UCS_CONFIG_TYPE_TIME_UNITS},

  {"DYNAMIC_TL_PROGRESS_FACTOR", "10",
   "Number of usage tracker rounds performed for each progress operation. Must be\n"
   "non-zero value.",
   ucs_offsetof(ucp_context_config_t, dynamic_tl_progress_factor),
   UCS_CONFIG_TYPE_UINT},

  {"RESOLVE_REMOTE_EP_ID", "auto",
   "Defines whether resolving remote endpoint ID is required or not when\n"
   "creating a local endpoint. 'auto' means resolving remote endpoint ID only\n"
   "in case of error handling and keepalive enabled.",
   ucs_offsetof(ucp_context_config_t, resolve_remote_ep_id),
   UCS_CONFIG_TYPE_ON_OFF_AUTO},

  {"PROTO_INDIRECT_ID", "auto",
   "Enable indirect IDs to object pointers (endpoint, request) in wire protocols.\n"
   "A value of 'auto' means to enable only if error handling is enabled on the\n"
   "endpoint.",
   ucs_offsetof(ucp_context_config_t, proto_indirect_id), UCS_CONFIG_TYPE_ON_OFF_AUTO},

  {"RNDV_PUT_FORCE_FLUSH", "n",
   "When using rendezvous put protocol, force using a flush operation to ensure\n"
   "remote data delivery before sending ATP message.\n"
   "If flush mode is not forced, and the underlying transport supports both active\n"
   "messages and put operations, the protocol will do {put,fence,ATP} on the same\n"
   "lane without waiting for remote completion.",
   ucs_offsetof(ucp_context_config_t, rndv_put_force_flush), UCS_CONFIG_TYPE_BOOL},

  {"PROTO_EMULATION_ENABLE", "y",
   "When set to 'no', emulation protocols for put and get are disabled. If no native\n"
   "zero-copy RMA protocol exist for the memory type pair, RMA requests will be\n"
   "cancelled.",
   ucs_offsetof(ucp_context_config_t, proto_emulation_enable), UCS_CONFIG_TYPE_BOOL},

  {"SA_DATA_VERSION", "v2",
   "Defines the minimal header version the client will use for establishing\n"
   "client/server connection",
   ucs_offsetof(ucp_context_config_t, sa_client_min_hdr_version),
   UCS_CONFIG_TYPE_ENUM(ucp_object_versions)},

  {"RKEY_MPOOL_MAX_MD", "2",
   "Maximum number of UCP rkey MDs which can be unpacked into memory pool\n"
   "element. UCP rkeys containing larger number of MDs will be unpacked to\n"
   "dynamically allocated memory.",
   ucs_offsetof(ucp_context_config_t, rkey_mpool_max_md), UCS_CONFIG_TYPE_INT},

  {"ADDRESS_VERSION", "v1",
   "Defines UCP worker address format obtained with ucp_worker_get_address() or\n"
   "ucp_worker_query() routines.",
   ucs_offsetof(ucp_context_config_t, worker_addr_version),
   UCS_CONFIG_TYPE_ENUM(ucp_object_versions)},

  {"PROTO_INFO", "auto",
   "Enable printing protocols information. The value is interpreted as follows:\n"
   " 'y'          : Print information for all protocols\n"
   " 'n'          : Do not print any protocol information\n"
   " 'auto'       : Print information when UCX_LOG_LEVEL is 'debug' or higher\n"
   " 'used'       : Print information for used protocols\n"
   " glob_pattern : Print information for operations matching the glob pattern.\n"
   "                For example: '*tag*gpu*', '*put*fast*host*'",
   ucs_offsetof(ucp_context_config_t, proto_info), UCS_CONFIG_TYPE_STRING},

  {"RNDV_ALIGN_THRESH", "64kB",
   "If the rendezvous payload size is larger than this value, it could be split\n"
   "in order to optimize memory alignment",
   ucs_offsetof(ucp_context_config_t, rndv_align_thresh), UCS_CONFIG_TYPE_MEMUNITS},

  {"PROTO_INFO_DIR", "",
   "If non-empty, protocol selection information files will be written to this\n"
   "directory.",
   ucs_offsetof(ucp_context_config_t, proto_info_dir), UCS_CONFIG_TYPE_STRING},

  {"REG_NONBLOCK_MEM_TYPES", "",
   "Perform only non-blocking memory registration for these memory types.\n"
   "Non-blocking registration means that the page registration may be\n"
   "deferred until it is accessed by the CPU or a transport.",
   ucs_offsetof(ucp_context_config_t, reg_nb_mem_types),
   UCS_CONFIG_TYPE_BITMAP(ucs_memory_type_names)},

  {"REG_NONBLOCK_FALLBACK", "y",
   "Allow fallback to blocking memory registration if no MDs supporting non-blocking\n"
   "registration.",
   ucs_offsetof(ucp_context_config_t, reg_nb_fallback), UCS_CONFIG_TYPE_BOOL},

  {"PREFER_OFFLOAD", "y",
   "Prefer transports capable of remote memory access for RMA and AMO operations.\n"
   "The value is interpreted as follows:\n"
   " 'y' : Prefer transports with native RMA/AMO support (if available)\n"
   " 'n' : Select RMA/AMO lanes according to performance charasteristics",
   ucs_offsetof(ucp_context_config_t, prefer_offload), UCS_CONFIG_TYPE_BOOL},

  {"PROTO_OVERHEAD", "single:5ns,multi:10ns,rndv_offload:40ns,rndv_rtr:40ns,"
                     "rndv_rts:275ns,sw:40ns,rkey_ptr:0",
   "Protocol overhead", 0,
    UCS_CONFIG_TYPE_KEY_VALUE(UCS_CONFIG_TYPE_TIME,
        {"single", "overhead of single-lane protocol",
         ucs_offsetof(ucp_context_config_t, proto_overhead_single)},
        {"multi", "overhead of managing multiple lanes",
         ucs_offsetof(ucp_context_config_t, proto_overhead_multi)},
        {"rndv_offload", "overhead of rendezvous offload protocol",
         ucs_offsetof(ucp_context_config_t, proto_overhead_rndv_offload)},
        {"rndv_rtr", "overhead of rendezvous RTR protocol",
         ucs_offsetof(ucp_context_config_t, proto_overhead_rndv_rtr)},
        {"rndv_rts", "overhead of rendezvous RTS protocol",
         ucs_offsetof(ucp_context_config_t, proto_overhead_rndv_rts)},
        {"sw", "overhead of software emulation protocol",
         ucs_offsetof(ucp_context_config_t, proto_overhead_sw)},
        {"rkey_ptr", "overhead of the protocol copying from mapped remote "
                     "memory",
         ucs_offsetof(ucp_context_config_t, proto_overhead_rkey_ptr)},
        {NULL}
  )},

  {"GVA_ENABLE", "off",
   "Enable Global VA infrastructure. Setting to 'auto' will try to enable, "
   "but if error handling enabled will disable",
   ucs_offsetof(ucp_context_config_t, gva_enable), UCS_CONFIG_TYPE_ON_OFF_AUTO},

  {"GVA_MLOCK", "y",
   "Lock memory with mlock() when using global VA MR",
   ucs_offsetof(ucp_context_config_t, gva_mlock), UCS_CONFIG_TYPE_BOOL},

  {"GVA_PREFETCH", "y",
   "Prefetch memory when using global VA MR",
   ucs_offsetof(ucp_context_config_t, gva_prefetch), UCS_CONFIG_TYPE_BOOL},

  {"EXTRA_OP_ATTR_FLAGS", "",
   "Additional send/receive operation flags that are added for each request"
   "in addition to what is set explicitly by the user. \n"
   "Possible values are: no_imm_cmpl, fast_cmpl, force_imm_cmpl, multi_send.",
   ucs_offsetof(ucp_context_config_t, extra_op_attr_flags),
   UCS_CONFIG_TYPE_BITMAP(ucp_extra_op_attr_flags_names)},

  {"MAX_PRIORITY_EPS", "20",
   "Max number of prioritized endpoints. Does not affect semantics,\n"
   "but only transport selection criteria and resulting performance.",
   ucs_offsetof(ucp_context_config_t, max_priority_eps),
   UCS_CONFIG_TYPE_UINT},

  {"WIREUP_VIA_AM_LANE", "n",
   "Use AM lane to send wireup messages",
   ucs_offsetof(ucp_context_config_t, wireup_via_am_lane),
   UCS_CONFIG_TYPE_BOOL},

  {"CONNECT_ALL_TO_ALL", "n",
   "Establish connections between all pairs of local and remote devices that\n"
   "are reachable through the transport layer.",
   ucs_offsetof(ucp_context_config_t, connect_all_to_all),
   UCS_CONFIG_TYPE_BOOL},

  {"GPU_NIC_ASSIGNMENT_MODE", "auto",
   "Assign NICs to GPUs within each topology group, and restrict the lanes\n"
   "for a GPU's memory to the NICs assigned to that GPU.\n"
   "Only protocol lanes are restricted, not the NICs the memory is\n"
   "registered on, which UCX_MAX_HCA_PER_GPU controls independently.\n"
   "The first Active Message lane is not restricted.\n"
   "UCX_SINGLE_NET_DEVICE=y is not supported while an assignment is active.\n"
   "All ports of a NIC are assigned together, and all GPUs with the same PCI\n"
   "address are assigned together (e.g. MLOPart partitions of a GPU).\n"
   "NICs without memory registration and DPUs are skipped during assignment.\n"
   "NICs excluded by UCX_NET_DEVICES or UCX_TLS are ignored.\n"
   "The 'flip', 'round_robin' and 'shared' modes apply on any hardware.\n"
   "With 'flip' and 'round_robin', a group with fewer NICs than GPUs leaves\n"
   "some GPUs without any NICs.\n"
   " - auto        : use 'flip' on hardware with a known GPU-NIC topology,\n"
   "                 otherwise 'off'.\n"
   " - off         : do not assign; select lanes from all NICs.\n"
   " - flip        : assign each NIC to a single GPU, walking the N GPUs of\n"
   "                 the group forward then backward:\n"
   "                 0, 1, .., N-1, N-1, .., 1, 0, 0, 1, ..\n"
   " - round_robin : assign each NIC to a single GPU, walking the N GPUs of\n"
   "                 the group in ascending order:\n"
   "                 0, 1, .., N-1, 0, 1, .., N-1, 0, ..\n"
   " - shared      : assign all NICs of a group to every GPU of that group.",
   ucs_offsetof(ucp_context_config_t, gpu_nic_assignment_mode),
   UCS_CONFIG_TYPE_ENUM(ucp_gpu_nic_assignment_modes)},

  {"GPU_NIC_ASSIGNMENT_GROUP_BY", "auto",
   "Topology grouping criterion used by UCX_GPU_NIC_ASSIGNMENT_MODE.\n"
   " - auto       : use 'pci_switch' on x86_64, otherwise 'numa'.\n"
   " - numa       : one group per NUMA node.\n"
   " - pci_switch : every GPU uses the deepest PCIe switch it shares with\n"
   "                a NIC, and GPUs using the same PCIe switch share a group.\n"
   "                A NIC joins the group of the deepest such PCIe switch\n"
   "                above it. GPUs sharing no PCIe switch with a NIC, GPUs\n"
   "                whose group got no NIC, and NICs below none of these\n"
   "                PCIe switches, are grouped by NUMA node.",
   ucs_offsetof(ucp_context_config_t, gpu_nic_assignment_group_by),
   UCS_CONFIG_TYPE_ENUM(ucs_topo_group_by_names)},

  {"SINGLE_NET_DEVICE", "n",
   "Restrict each protocol's lanes to one network device.\n"
   "The device is picked among the closest eligible network devices using \n"
   "the NODE_LOCAL_ID hint.",
   ucs_offsetof(ucp_context_config_t, proto_use_single_net_device),
   UCS_CONFIG_TYPE_BOOL},

  {"MAX_HCA_PER_GPU", "inf",
   "Maximum number of HCAs to register GPU memory on.\n"
   " - inf  : register on all HCAs (default).\n"
   " - auto : register only on HCAs closest to the GPU.\n"
   " - <N>  : register on up to N closest HCAs.",
   ucs_offsetof(ucp_context_config_t, max_hca_per_gpu),
   UCS_CONFIG_TYPE_ULUNITS},

  {"NODE_LOCAL_ID", "auto",
   "An optimization hint for the local identifier on a single node.\n"
   " 'auto' : derive the id from the requesting device's ordinal among the\n"
   "          devices of its class (e.g. the local GPU index). Devices with no\n"
   "          such ordinal (e.g. host memory) fall back to 0.\n"
   " <N>    : use the given id for all selections, overrides the value passed \n"
   "          through ucp_params_t.node_local_id\n",
   ucs_offsetof(ucp_context_config_t, node_local_id), UCS_CONFIG_TYPE_ULUNITS},

  {"PRINT_TRANSPORT_TABLES", "auto",
   "Print tables of available transports/devices and per-endpoint lane\n"
   "configuration during initialization. The value is interpreted as follows:\n"
   " 'y'    : Always print the tables\n"
   " 'n'    : Never print the tables\n"
   " 'auto' : Print the tables when UCX_LOG_LEVEL is 'debug' or higher",
   ucs_offsetof(ucp_context_config_t, print_transport_tables),
   UCS_CONFIG_TYPE_ON_OFF_AUTO},

  {NULL}
};

static ucs_config_field_t ucp_config_table[] = {
  {"NET_DEVICES", UCP_RSC_CONFIG_ALL,
   "Specifies which network device(s) to use. The order is not meaningful.\n",
   ucs_offsetof(ucp_config_t, devices[UCT_DEVICE_TYPE_NET]), UCS_CONFIG_TYPE_ALLOW_LIST_WITH_RANGES},

  {"SHM_DEVICES", UCP_RSC_CONFIG_ALL,
   "Specifies which intra-node device(s) to use. The order is not meaningful.\n",
   ucs_offsetof(ucp_config_t, devices[UCT_DEVICE_TYPE_SHM]), UCS_CONFIG_TYPE_ALLOW_LIST_WITH_RANGES},

  {"ACC_DEVICES", UCP_RSC_CONFIG_ALL,
   "Specifies which accelerator device(s) to use. The order is not meaningful.\n",
   ucs_offsetof(ucp_config_t, devices[UCT_DEVICE_TYPE_ACC]), UCS_CONFIG_TYPE_ALLOW_LIST_WITH_RANGES},

  {"SELF_DEVICES", UCP_RSC_CONFIG_ALL,
   "Specifies which loop-back device(s) to use. The order is not meaningful.\n",
   ucs_offsetof(ucp_config_t, devices[UCT_DEVICE_TYPE_SELF]), UCS_CONFIG_TYPE_ALLOW_LIST_WITH_RANGES},

  {"TLS", UCP_RSC_CONFIG_ALL,
   "Comma-separated list of transports to use. The order is not meaningful.\n"
   " - all     : use all the available transports.\n"
   " - sm/shm  : all shared memory transports (mm, cma, knem).\n"
   " - mm      : shared memory transports - only memory mappers.\n"
   " - ugni    : ugni_smsg and ugni_rdma (uses ugni_udt for bootstrap).\n"
   " - ib      : all infiniband transports (rc/rc_mlx5, ud/ud_mlx5, dc_mlx5, srd).\n"
   " - rc_v    : rc verbs (uses ud for bootstrap).\n"
   " - rc_x    : rc with accelerated verbs (uses ud_mlx5 for bootstrap).\n"
   " - rc      : rc_v and rc_x (preferably if available).\n"
   " - ud_v    : ud verbs.\n"
   " - ud_x    : ud with accelerated verbs.\n"
   " - ud      : ud_v and ud_x (preferably if available).\n"
   " - srd     : EFA srd reliable transport.\n"
   " - dc/dc_x : dc with accelerated verbs.\n"
   " - tcp     : sockets over TCP/IP.\n"
   " - cuda    : CUDA (NVIDIA GPU) memory support.\n"
   " - rocm    : ROCm (AMD GPU) memory support.\n"
   " - ze      : ZE (Intel GPU) memory support.\n"
   " Using a \\ prefix before a transport name treats it as an explicit transport name\n"
   " and disables aliasing.",
   ucs_offsetof(ucp_config_t, tls), UCS_CONFIG_TYPE_ALLOW_LIST},

  {"PROTOS", UCP_RSC_CONFIG_ALL,
   "Comma-separated list of glob patterns specifying protocols to use.\n"
   "The order is not meaningful.\n"
   "Each expression in the list may contain any of the following wildcard:\n"
   "  *     - matches any number of any characters including none.\n"
   "  ?     - matches any single character.\n"
   "  [abc] - matches one character given in the bracket.\n"
   "  [a-z] - matches one character from the range given in the bracket.",
   ucs_offsetof(ucp_config_t, protos), UCS_CONFIG_TYPE_ALLOW_LIST},

  {"ALLOC_PRIO", "md:sysv,md:posix,thp,md:*,mmap,heap",
   "Priority of memory allocation methods. Each item in the list can be either\n"
   "an allocation method (huge, thp, mmap, libc) or md:<NAME> which means to use the\n"
   "specified memory domain for allocation. NAME can be either a UCT component\n"
   "name, or a wildcard - '*' - which is equivalent to all UCT components.",
   ucs_offsetof(ucp_config_t, alloc_prio), UCS_CONFIG_TYPE_STRING_ARRAY},

  {"RNDV_FRAG_SIZE", "host:512K,cuda:4M",
   "Comma-separated list of memory types and associated fragment sizes.\n"
   "The memory types in the list is used for rendezvous bounce buffers.",
   ucs_offsetof(ucp_config_t, rndv_frag_sizes), UCS_CONFIG_TYPE_STRING_ARRAY},

  {"RNDV_FRAG_ALLOC_COUNT", "host:128,cuda:128",
   "Comma separated list of memory pool allocation granularity per memory type.",
   ucs_offsetof(ucp_config_t, rndv_frag_elems), UCS_CONFIG_TYPE_STRING_ARRAY},

  {"SOCKADDR_TLS_PRIORITY", "rdmacm,tcp,sockcm",
   "Priority of sockaddr transports for client/server connection establishment.\n"
   "The '*' wildcard expands to all the available sockaddr transports.",
   ucs_offsetof(ucp_config_t, sockaddr_cm_tls), UCS_CONFIG_TYPE_STRING_ARRAY},

  {"SOCKADDR_AUX_TLS", "",
   "The configuration parameter is deprecated. UCX_TLS should be used to\n"
   "specify the transport for client/server connection establishment.",
   UCS_CONFIG_DEPRECATED_FIELD_OFFSET, UCS_CONFIG_TYPE_DEPRECATED},

  {"WARN_INVALID_CONFIG", "y",
   "Issue a warning in case of invalid device and/or transport configuration.",
   ucs_offsetof(ucp_config_t, warn_invalid_config), UCS_CONFIG_TYPE_BOOL},

  {"RX_MPOOL_SIZES", "64,1kb",
   "List of worker mpool sizes separated by comma. The values must be power of 2\n"
   "Values larger than the maximum UCT transport segment size will be ignored.\n"
   "These pools are used for UCP AM and unexpected TAG messages. When assigning\n"
   "pool sizes, note that the data may be stored with some header.",
   ucs_offsetof(ucp_config_t, mpool_sizes), UCS_CONFIG_TYPE_ARRAY(memunit_sizes)},

  {"RCACHE_ENABLE", "try", "Use user space memory registration cache.",
   ucs_offsetof(ucp_config_t, enable_rcache), UCS_CONFIG_TYPE_TERNARY},

  {"", "RCACHE_PURGE_ON_FORK=y;RCACHE_MEM_PRIO=500;", NULL,
   ucs_offsetof(ucp_config_t, rcache_config),
   UCS_CONFIG_TYPE_TABLE(ucs_config_rcache_table)},

  {"", "", NULL,
   ucs_offsetof(ucp_config_t, ctx),
   UCS_CONFIG_TYPE_TABLE(ucp_context_config_table)},

  {"MAX_COMPONENT_MDS", "16",
   "Maximum number of memory domains per component to use.",
   ucs_offsetof(ucp_config_t, max_component_mds), UCS_CONFIG_TYPE_ULUNITS},

  {NULL}
};
UCS_CONFIG_DECLARE_TABLE(ucp_config_table, "UCP context", NULL, ucp_config_t)

static ucp_tl_alias_t ucp_tl_aliases[] = {
  { "mm",    { "posix", "sysv", "xpmem", NULL } }, /* for backward compatibility */
  { "sm",    { "posix", "sysv", "xpmem", "knem", "cma", NULL } },
  { "shm",   { "posix", "sysv", "xpmem", "knem", "cma", NULL } },
  { "ib",    { "rc_verbs", "ud_verbs", "rc_mlx5", "ud_mlx5", "dc_mlx5",
               "gga_mlx5", UCP_TL_AUX("ud_mlx5"), UCP_TL_AUX("ud_verbs"),
               "srd", "rc_gda", NULL } },
  { "ud_v",  { "ud_verbs", NULL } },
  { "ud_x",  { "ud_mlx5", NULL } },
  { "ud",    { "ud_mlx5", "ud_verbs", NULL } },
  { "rc_v",  { "rc_verbs", UCP_TL_AUX("ud_verbs"), NULL } },
  { "rc_x",  { "rc_mlx5", UCP_TL_AUX("ud_mlx5"), NULL } },
  { "rc",    { "rc_mlx5", UCP_TL_AUX("ud_mlx5"), "rc_verbs",
               UCP_TL_AUX("ud_verbs"), NULL } },
  { "dc",    { "dc_mlx5", UCP_TL_AUX("ud_mlx5"), NULL } },
  { "dc_x",  { "dc_mlx5", UCP_TL_AUX("ud_mlx5"), NULL } },
  { "ugni",  { "ugni_smsg", UCP_TL_AUX("ugni_udt"), "ugni_rdma", NULL } },
  { "cuda",  { "cuda_copy", "cuda_ipc", "gdr_copy", NULL } },
  { "rocm",  { "rocm_copy", "rocm_ipc", NULL } },
  { "ze",    { "ze_copy", "ze_ipc", "ze_gdr", NULL } },
  { "gaudi", { "gaudi_gdr", NULL } },
  { "gga",   { "gga_mlx5", NULL } },
  { NULL }
};


const char *ucp_feature_str[] = {
    [ucs_ilog2(UCP_FEATURE_TAG)]    = "UCP_FEATURE_TAG",
    [ucs_ilog2(UCP_FEATURE_RMA)]    = "UCP_FEATURE_RMA",
    [ucs_ilog2(UCP_FEATURE_AMO32)]  = "UCP_FEATURE_AMO32",
    [ucs_ilog2(UCP_FEATURE_AMO64)]  = "UCP_FEATURE_AMO64",
    [ucs_ilog2(UCP_FEATURE_WAKEUP)] = "UCP_FEATURE_WAKEUP",
    [ucs_ilog2(UCP_FEATURE_STREAM)] = "UCP_FEATURE_STREAM",
    [ucs_ilog2(UCP_FEATURE_AM)]     = "UCP_FEATURE_AM",
    [ucs_ilog2(UCP_FEATURE_DEVICE)] = "UCP_FEATURE_DEVICE",
    NULL
};


/* All valid resource indices, without the bits added by rounding up to words */
const ucp_tl_bitmap_t ucp_tl_bitmap_max = {{UINT64_MAX, UINT64_MAX, UINT64_MAX,
                                            UCS_MASK(UCP_MAX_RESOURCES %
                                                     UCS_BITMAP_BITS_IN_WORD)}};
const ucp_tl_bitmap_t ucp_tl_bitmap_min = {{0}};


static void ucp_load_uct_components(void)
{
    static ucs_init_once_t init_once = UCS_INIT_ONCE_INITIALIZER;
    uct_component_h *components;
    unsigned num_components;
    ucs_status_t status;

    UCS_INIT_ONCE(&init_once) {
        status = uct_query_components(&components, &num_components);
        if (status == UCS_OK) {
            uct_release_component_list(components);
        } else {
            ucs_warn("failed to query UCT components: %s",
                     ucs_status_string(status));
        }
    }
}

ucs_status_t ucp_config_read(const char *env_prefix, const char *filename,
                             ucp_config_t **config_p)
{
    unsigned full_prefix_len = sizeof(UCS_DEFAULT_ENV_PREFIX);
    unsigned env_prefix_len  = 0;
    ucp_config_t *config;
    ucs_status_t status;

    config = ucs_malloc(sizeof(*config), "ucp config");
    if (config == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err;
    }

    if (env_prefix != NULL) {
        env_prefix_len   = strlen(env_prefix);
        /* Extra one byte for underscore _ character */
        full_prefix_len += env_prefix_len + 1;
    }

    config->env_prefix = ucs_malloc(full_prefix_len, "ucp config");
    if (config->env_prefix == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_config;
    }

    if (env_prefix_len != 0) {
        ucs_snprintf_zero(config->env_prefix, full_prefix_len, "%s_%s",
                          env_prefix, UCS_DEFAULT_ENV_PREFIX);
    } else {
        ucs_snprintf_zero(config->env_prefix, full_prefix_len, "%s",
                          UCS_DEFAULT_ENV_PREFIX);
    }

    status = ucs_config_parser_fill_opts(config,
                                         UCS_CONFIG_GET_TABLE(ucp_config_table),
                                         config->env_prefix, 0);
    if (status != UCS_OK) {
        goto err_free_prefix;
    }

    ucs_list_head_init(&config->cached_key_list);
    /* Load UCT components to populate ucs_config_global_list with UCT
     * configuration options */
    ucp_load_uct_components();

    *config_p = config;
    return UCS_OK;

err_free_prefix:
    ucs_free(config->env_prefix);
err_free_config:
    ucs_free(config);
err:
    return status;
}

static void ucp_cached_key_release(ucs_config_cached_key_t *key_val)
{
    ucs_assert(key_val != NULL);

    ucs_free(key_val->key);
    ucs_free(key_val->value);
    ucs_free(key_val);
}

static void ucp_cached_key_list_release(ucs_list_link_t *list)
{
    ucs_config_cached_key_t *key_val;

    while (!ucs_list_is_empty(list)) {
        key_val = ucs_list_extract_head(list, typeof(*key_val), list);
        ucp_cached_key_release(key_val);
    }
}

static ucs_status_t
ucp_config_cached_key_add(ucs_list_link_t *list,
                          const char *key, const char *value)
{
    ucs_config_cached_key_t *cached_key;

    cached_key = ucs_malloc(sizeof(*cached_key), "cached config key/value");
    if (cached_key == NULL) {
        goto err;
    }

    cached_key->key   = ucs_strdup(key, "cached config key");
    cached_key->value = ucs_strdup(value, "cached config value");
    cached_key->used  = 0;
    if ((cached_key->key == NULL) || (cached_key->value == NULL)) {
        goto err_free_key;
    }

    ucs_list_add_tail(list, &cached_key->list);
    return UCS_OK;

err_free_key:
    ucp_cached_key_release(cached_key);
err:
    return UCS_ERR_NO_MEMORY;
}

void ucp_config_release(ucp_config_t *config)
{
    ucp_cached_key_list_release(&config->cached_key_list);
    ucs_config_parser_release_opts(config, ucp_config_table);
    ucs_free(config->env_prefix);
    ucs_free(config);
}

ucs_status_t ucp_config_modify_internal(ucp_config_t *config, const char *name,
                                        const char *value)
{
    return ucs_config_parser_set_value(config, ucp_config_table, NULL, name,
                                       value);
}

ucs_status_t ucp_config_modify(ucp_config_t *config, const char *name,
                               const char *value)
{
    ucs_status_t status;

    status = ucp_config_modify_internal(config, name, value);
    if (status != UCS_ERR_NO_ELEM) {
        return status;
    }

    if (ucs_global_opts_is_read_only(name)) {
        ucs_debug("'%s' global configuration is read-only", name);
        return UCS_ERR_INVALID_PARAM;
    }

    status = ucs_global_opts_set_value(name, value);
    if (status != UCS_ERR_NO_ELEM) {
        return status;
    }

    if (!ucs_config_global_list_has_field(name)) {
        ucs_debug("'%s' configuration is invalid", name);
        return UCS_ERR_INVALID_PARAM;
    }

    return ucp_config_cached_key_add(&config->cached_key_list, name, value);
}

static
void ucp_config_print_cached_uct(const ucp_config_t *config, FILE *stream,
                                 const char *title,
                                 ucs_config_print_flags_t flags)
{
    ucs_config_cached_key_t *key_val;

    if (flags & UCS_CONFIG_PRINT_HEADER) {
        fprintf(stream, "\n");
        fprintf(stream, "#\n");
        fprintf(stream, "# Cached UCT %s\n", title);
        fprintf(stream, "#\n");
        fprintf(stream, "\n");
    }

    if (flags & UCS_CONFIG_PRINT_CONFIG) {
        ucs_list_for_each(key_val, &config->cached_key_list, list) {
            fprintf(stream, "%s=%s\n", key_val->key, key_val->value);
        }
    }

    if (flags & UCS_CONFIG_PRINT_HEADER) {
        fprintf(stream, "\n");
    }
}

void ucp_config_print(const ucp_config_t *config, FILE *stream,
                      const char *title, ucs_config_print_flags_t print_flags)
{
    ucs_config_parser_print_opts(stream, title, config, ucp_config_table, NULL,
                                 UCS_DEFAULT_ENV_PREFIX, print_flags, NULL);
    ucp_config_print_cached_uct(config, stream, title, print_flags);
}

void ucp_apply_uct_config_list(ucp_context_h context, void *config)
{
    ucs_config_cached_key_t *key_val;
    ucs_status_t status;

    ucs_list_for_each(key_val, &context->cached_key_list, list) {
        status = uct_config_modify(config, key_val->key, key_val->value);
        if (status == UCS_OK) {
            ucs_debug("apply UCT configuration %s=%s", key_val->key,
                      key_val->value);
            key_val->used = 1;
        }
    }
}

/* Search str in the array. If str_suffix is specified, search for
 * 'str:str_suffix' string.
 * @return bitmap of indexes in which the string appears in the array.
 */
static uint64_t ucp_str_array_search(const char **array, unsigned array_len,
                                     const char *str, const char *str_suffix)
{
    const size_t len = strlen(str);
    uint64_t result;
    const char *p;
    int i;

    result = 0;
    for (i = 0; i < array_len; ++i) {
        if (str_suffix == NULL) {
            if (!strcmp(array[i], str)) {
                result |= UCS_BIT(i);
            }
        } else if (!strncmp(array[i], str, len)) {
            p = array[i] + len;
            if ((*p == ':') && !strcmp(p + 1, str_suffix)) {
                result |= UCS_BIT(i);
            }
        }
    }

    return result;
}

static unsigned ucp_tl_alias_count(ucp_tl_alias_t *alias)
{
    unsigned count;
    for (count = 0; alias->tls[count] != NULL; ++count);
    return count;
}

static int ucp_tls_array_is_present(const char **tls, unsigned count,
                                    const char *tl_name, const char *str_suffix,
                                    uint64_t *tl_cfg_mask)
{
    uint64_t mask;

    mask          = ucp_str_array_search(tls, count, tl_name, str_suffix);
    *tl_cfg_mask |= mask;
    return (mask != 0);
}

static int
ucp_config_is_tl_name_present(const ucs_config_names_array_t *tl_array,
                              const char *tl_name, int is_alias,
                              const char *str_suffix, uint64_t *tl_cfg_mask)
{
    char strict_name[UCT_TL_NAME_MAX + 1];

    snprintf(strict_name, sizeof(strict_name), "\\%s", tl_name);

    return /* strict name, with leading \\ */
            (!is_alias &&
             (ucp_tls_array_is_present((const char**)tl_array->names,
                                       tl_array->count, strict_name, str_suffix,
                                       tl_cfg_mask))) ||
            /* plain transport name */
            (ucp_tls_array_is_present((const char**)tl_array->names,
                                      tl_array->count, tl_name, str_suffix,
                                      tl_cfg_mask));
}

static void
ucp_get_dev_basename(const char *dev_name, char *dev_basename_p, size_t max)
{
    const char *delimiter = strchr(dev_name, ':');
    size_t basename_len;

    if (delimiter != NULL) {
        basename_len = UCS_PTR_BYTE_DIFF(dev_name, delimiter);
        ucs_assertv(basename_len < max, "basename_len=%zu max=%zu",
                    basename_len, max);

        ucs_strncpy_zero(dev_basename_p, dev_name, basename_len + 1);
    } else {
        dev_basename_p[0] = '\0';
    }
}

/* go over the device list from the user and check (against the available resources)
 * which can be satisfied */
static int
ucp_is_resource_in_device_list(const uct_tl_resource_desc_t *resource,
                               const ucs_config_allow_list_t *devices,
                               uint64_t *dev_cfg_mask,
                               uct_device_type_t dev_type)
{
    const ucs_config_names_array_t *dev_array = &devices[dev_type].array;
    const ucs_config_allow_list_mode_t mode   = devices[dev_type].mode;
    char dev_basename[UCT_DEVICE_NAME_MAX];
    uint64_t found_dev_mask, exclusive_mask;

    /* In ALLOW_ALL mode, all devices are enabled */
    if (mode == UCS_CONFIG_ALLOW_LIST_ALLOW_ALL) {
        return 1;
    }

    ucs_assert_always(dev_array->count <= 64); /* Using uint64_t bitmap */

    /* search for the full device name */
    found_dev_mask = ucp_str_array_search((const char**)dev_array->names,
                                          dev_array->count, resource->dev_name,
                                          NULL);

    /* for network devices, also search for the base name (before the delimiter) */
    if (dev_type == UCT_DEVICE_TYPE_NET) {
        ucp_get_dev_basename(resource->dev_name, dev_basename,
                             sizeof(dev_basename));
        if (!ucs_string_is_empty(dev_basename)) {
            found_dev_mask |=
                    ucp_str_array_search((const char**)dev_array->names,
                                         dev_array->count, dev_basename, NULL);
        }
    }

    /* warn if we got new device which appears more than once */
    exclusive_mask = found_dev_mask & ~(*dev_cfg_mask);
    if (exclusive_mask && !ucs_is_pow2(exclusive_mask)) {
        ucs_warn("device '%s' is specified multiple times",
                 dev_array->names[ucs_ilog2(exclusive_mask)]);
    }

    *dev_cfg_mask |= found_dev_mask;

    return (mode == UCS_CONFIG_ALLOW_LIST_NEGATE) ? !found_dev_mask :
                                                    !!found_dev_mask;
}

static int ucp_tls_alias_is_present(ucp_tl_alias_t *alias, const char *tl_name,
                                    const char *str_suffix)
{
    unsigned tl_alias_count = ucp_tl_alias_count(alias);
    uint64_t dummy_mask     = 0;

    return ucp_tls_array_is_present(alias->tls, tl_alias_count, tl_name,
                                    str_suffix, &dummy_mask);
}

static uint8_t
ucp_transports_list_search(const char *tl_name,
                           const ucs_config_names_array_t *tl_array,
                           uint64_t *tl_cfg_mask)
{
    uint8_t search_result = 0;
    uint64_t tmp_tl_cfg_mask;
    ucp_tl_alias_t *alias;
    int tl_in_alias, tl_aux_in_alias;

    if (ucp_config_is_tl_name_present(tl_array, tl_name, 0, NULL,
                                      tl_cfg_mask)) {
        /* UCX_TLS=[^]tl_name */
        search_result |= UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY;
    }

    if (ucp_config_is_tl_name_present(tl_array, tl_name, 0, UCP_TL_AUX_SUFFIX,
                                      tl_cfg_mask)) {
        /* UCX_TLS=[^]tl_name:aux */
        search_result |= UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_MAIN;
    }

    for (alias = ucp_tl_aliases; alias->alias != NULL; ++alias) {
        tmp_tl_cfg_mask = 0;
        if (ucp_config_is_tl_name_present(tl_array, alias->alias, 1, NULL,
                                          &tmp_tl_cfg_mask)) {
            tl_in_alias = ucp_tls_alias_is_present(alias, tl_name, NULL);
            if (tl_in_alias) {
                /* alias={tl_name}, UCX_TLS=[^]alias */
                *tl_cfg_mask  |= tmp_tl_cfg_mask;
                search_result |= UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY;
            }

            tl_aux_in_alias = ucp_tls_alias_is_present(alias, tl_name,
                                                       UCP_TL_AUX_SUFFIX);
            if (tl_aux_in_alias) {
                /* alias={tl_name:aux}, UCX_TLS=[^]alias */
                *tl_cfg_mask  |= tmp_tl_cfg_mask;
                search_result |= UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_ALIAS;
            }

            if (tl_in_alias && tl_aux_in_alias) {
                /* alias={tl_name, tl_name:aux}, UCX_TLS=[^]alias */
                search_result |= 
                          UCP_TRANSPORTS_LIST_SEARCH_RESULT_TL_AND_AUX_IN_ALIAS;
            }
        }

        tmp_tl_cfg_mask = 0;
        if (ucp_config_is_tl_name_present(tl_array, alias->alias, 1,
                                          UCP_TL_AUX_SUFFIX,
                                          &tmp_tl_cfg_mask)) {
            if (ucp_tls_alias_is_present(alias, tl_name, NULL)) {
                /* alias={tl_name}, UCX_TLS=[^]alias:aux */
                *tl_cfg_mask  |= tmp_tl_cfg_mask;
                search_result |= UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_MAIN;
            }
        }
    }

    return search_result;
}

static int
ucp_is_resource_in_transports_list(const char *tl_name,
                                   const ucs_config_allow_list_t *allow_list,
                                   const ucs_string_set_t *aux_tls,
                                   uint8_t *rsc_flags, uint64_t *tl_cfg_mask)
{
    uint8_t search_result;

    if (allow_list->mode == UCS_CONFIG_ALLOW_LIST_ALLOW_ALL) {
        return 1;
    }

    ucs_assert(allow_list->array.count > 0);
    search_result = ucp_transports_list_search(tl_name, &allow_list->array,
                                               tl_cfg_mask);

    if (allow_list->mode == UCS_CONFIG_ALLOW_LIST_ALLOW) {
        /* Enable the transport, if UCX_TLS=tl_name, or alias={tl_name} and
         * UCX_TLS=alias. */
        if (search_result & UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY) {
            return 1;
        }

        /* Enable the transport as an auxiliary, if UCX_TLS=tl_name:aux, or
         * alias={tl_name} and UCX_TLS=alias:aux, or alias={tl_name:aux} and
         * UCX_TLS=alias. */
        if (search_result & (UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_MAIN |
                             UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_ALIAS)) {
            *rsc_flags |= UCP_TL_RSC_FLAG_AUX;
            return 1;
        }

        return 0;
    }

    if (!ucs_string_set_contains(aux_tls, tl_name)) {
        /* Disable the transport which is not used as an auxiliary, if
         * UCX_TLS=^tl_name, or alias={tl_name} and UCX_TLS=^alias. */
        return !(search_result & UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY);
    }

    /* A transport that can be used as an auxiliary is disabled by
     * including it in the deny list in one of the following ways:
     *  - UCX_TLS=^tl_name,tl_name:aux
     *  - UCX_TLS=^alias,alias:aux where alias={tl_name}
     *  - UCX_TLS=^alias where alias={tl_name,tl_name:aux} */
    if (ucs_test_all_flags(search_result,
                           UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY |
                           UCP_TRANSPORTS_LIST_SEARCH_RESULT_AUX_IN_MAIN) ||
        search_result & UCP_TRANSPORTS_LIST_SEARCH_RESULT_TL_AND_AUX_IN_ALIAS) {
        return 0;
    }

    /* If alias1={tl_name1, tl_name2:aux} and alias2={tl_name2}, then
     * UCX_TLS=^tl_name2 or UCX_TLS=^alias2 should not break the usage of
     * tl_name1 keeping tl_name2 enabled as auxiliary transport. */
    if (search_result & UCP_TRANSPORTS_LIST_SEARCH_RESULT_PRIMARY) {
        *rsc_flags |= UCP_TL_RSC_FLAG_AUX;
    }

    /* Enable the transport, if it is not in the deny list, or if it is only
     * presented as an auxiliary transport in the deny list. */
    return 1;
}

static int ucp_is_resource_enabled(const uct_tl_resource_desc_t *resource,
                                   const ucp_config_t *config,
                                   const ucs_string_set_t *aux_tls,
                                   uint8_t *rsc_flags, uint64_t dev_cfg_masks[],
                                   uint64_t *tl_cfg_mask)
{
    int device_enabled, tl_enabled;

    /* Find the enabled devices */
    device_enabled = ucp_is_resource_in_device_list(
            resource, config->devices, &dev_cfg_masks[resource->dev_type],
            resource->dev_type);

    /* Find the enabled UCTs */
    *rsc_flags = 0;
    tl_enabled = ucp_is_resource_in_transports_list(resource->tl_name,
                                                    &config->tls, aux_tls,
                                                    rsc_flags, tl_cfg_mask);

    ucs_trace(UCT_TL_RESOURCE_DESC_FMT " is %sabled",
              UCT_TL_RESOURCE_DESC_ARG(resource),
              (device_enabled && tl_enabled) ? "en" : "dis");
    return device_enabled && tl_enabled;
}

static int ucp_tl_resource_is_same_device(const uct_tl_resource_desc_t *resource1,
                                          const uct_tl_resource_desc_t *resource2)
{
    return !strcmp(resource1->dev_name, resource2->dev_name) ||
           ((resource1->sys_device != UCS_SYS_DEVICE_ID_UNKNOWN) &&
           (resource1->sys_device == resource2->sys_device));
}

static ucs_status_t
ucp_add_tl_resource(ucp_context_h context, ucp_md_index_t md_index,
                    const uct_tl_resource_desc_t *resource, uint8_t rsc_flags)
{
    ucp_tl_md_t *md = &context->tl_mds[md_index];
    ucp_rsc_index_t dev_index, i;

    if (context->num_tls >= UCP_MAX_RESOURCES) {
        ucs_error("exceeded transports/devices limit (up to %d are supported)",
                  UCP_MAX_RESOURCES);
        return UCS_ERR_EXCEEDS_LIMIT;
    }

    if ((resource->sys_device != UCS_SYS_DEVICE_ID_UNKNOWN) &&
        (resource->sys_device >= UCP_MAX_SYS_DEVICES)) {
        ucs_diag(UCT_TL_RESOURCE_DESC_FMT
                 " system device is %d, which exceeds the maximal "
                 "supported (%d), system locality may be ignored",
                 UCT_TL_RESOURCE_DESC_ARG(resource), resource->sys_device,
                 UCP_MAX_SYS_DEVICES);
    }

    context->tl_rscs[context->num_tls].tl_rsc       = *resource;
    context->tl_rscs[context->num_tls].md_index     = md_index;
    context->tl_rscs[context->num_tls].tl_name_csum = ucs_crc16_string(
            resource->tl_name);
    context->tl_rscs[context->num_tls].flags        = rsc_flags;

    dev_index = 0;
    for (i = 0; i < context->num_tls; ++i) {
        if (ucp_tl_resource_is_same_device(&context->tl_rscs[i].tl_rsc,
                                           resource)) {
            dev_index = context->tl_rscs[i].dev_index;
            break;
        } else {
            dev_index = ucs_max(context->tl_rscs[i].dev_index + 1, dev_index);
        }
    }
    context->tl_rscs[context->num_tls].dev_index = dev_index;

    if (resource->sys_device < UCP_MAX_SYS_DEVICES) {
        md->sys_dev_map |= UCS_BIT(resource->sys_device);
    }

    ++context->num_tls;

    return UCS_OK;
}

static ucs_status_t
ucp_add_tl_resources(ucp_context_h context, ucp_md_index_t md_index,
                     const ucp_config_t *config,
                     const ucs_string_set_t *aux_tls, unsigned *num_resources_p,
                     ucs_string_set_t avail_devices[],
                     ucs_string_set_t *avail_tls, uint64_t dev_cfg_masks[],
                     uint64_t *tl_cfg_mask, ucp_tl_info_array_t *all_rscs)
{
    ucp_tl_md_t *md                 = &context->tl_mds[md_index];
    ucp_tl_info_entry_t *added_rscs = NULL;
    unsigned num_tl_resources, all_rscs_prev_len;
    uct_tl_resource_desc_t *tl_resources;
    ucp_tl_resource_desc_t *tmp;
    ucs_status_t status;
    uint8_t rsc_flags;
    unsigned i;

    *num_resources_p = 0;

    /* check what are the available uct resources */
    status = uct_md_query_tl_resources(md->md, &tl_resources, &num_tl_resources);
    if (status != UCS_OK) {
        ucs_error("Failed to query resources: %s", ucs_status_string(status));
        goto out;
    }

    if (num_tl_resources == 0) {
        ucs_debug("No tl resources found for md %s", md->rsc.md_name);
        goto free_resources;
    }

    /* Collect the full (pre-filter) resource list for the transport tables */
    if (ucp_context_print_transport_tables_enabled(context)) {
        all_rscs_prev_len = ucs_array_length(all_rscs);
        if (ucs_array_reserve(all_rscs, all_rscs_prev_len + num_tl_resources) !=
            UCS_OK) {
            ucs_warn("failed to allocate transport info entries, "
                     "table will be incomplete");
        } else {
            ucs_array_set_length(all_rscs,
                                 all_rscs_prev_len + num_tl_resources);
            added_rscs = &ucs_array_elem(all_rscs, all_rscs_prev_len);
            for (i = 0; i < num_tl_resources; ++i) {
                added_rscs[i].rsc        = tl_resources[i];
                added_rscs[i].cmpt_index = md->cmpt_index;
                added_rscs[i].enabled    = 0;
            }
        }
    }

    tmp = ucs_realloc(context->tl_rscs,
                      sizeof(*context->tl_rscs) *
                      (context->num_tls + num_tl_resources),
                      "ucp resources");
    if (tmp == NULL) {
        ucs_error("Failed to allocate resources");
        status = UCS_ERR_NO_MEMORY;
        goto free_resources;
    }

    /* print configuration */
    for (i = 0; i < config->tls.array.count; ++i) {
        ucs_trace("allowed transport %u : '%s'", i, config->tls.array.names[i]);
    }

    /* copy only the resources enabled by user configuration */
    context->tl_rscs = tmp;
    for (i = 0; i < num_tl_resources; ++i) {
        ucs_string_set_addf(&avail_devices[tl_resources[i].dev_type],
                            "'%s'(%s)", tl_resources[i].dev_name,
                            context->tl_cmpts[md->cmpt_index].attr.name);
        ucs_string_set_add(avail_tls, tl_resources[i].tl_name);

        if (!ucp_is_resource_enabled(&tl_resources[i], config, aux_tls,
                                     &rsc_flags, dev_cfg_masks, tl_cfg_mask)) {
            continue;
        }

        status = ucp_add_tl_resource(context, md_index, &tl_resources[i],
                                     rsc_flags);
        if (status != UCS_OK) {
            goto free_resources;
        }

        ++(*num_resources_p);

        if (added_rscs != NULL) {
            added_rscs[i].enabled = 1;
        }
    }

    status = UCS_OK;
free_resources:
    uct_release_tl_resource_list(tl_resources);
out:
    return status;
}

static void ucp_get_aliases_set(ucs_string_set_t *avail_tls)
{
    ucp_tl_alias_t *alias;
    const char **tl_name;

    for (alias = ucp_tl_aliases; alias->alias != NULL; ++alias) {
        for (tl_name = alias->tls; *tl_name != NULL; ++tl_name) {
            if (ucs_string_set_contains(avail_tls, *tl_name)) {
                ucs_string_set_add(avail_tls, alias->alias);
                break;
            }
        }
    }
}

static void ucp_report_unavailable(const ucs_config_names_array_t* cfg,
                                   uint64_t mask, const char *title1,
                                   const char *title2,
                                   const ucs_string_set_t *avail_names)
{
    UCS_STRING_BUFFER_ONSTACK(avail_strb,   256);
    UCS_STRING_BUFFER_ONSTACK(unavail_strb, 256);
    unsigned i;
    int found;

    found = 0;
    for (i = 0; i < cfg->count; i++) {
        if (!(mask & UCS_BIT(i)) && strcmp(cfg->names[i], UCP_RSC_CONFIG_ALL) &&
            !ucs_string_set_contains(avail_names, cfg->names[i])) {
            ucs_string_buffer_appendf(&unavail_strb, "%s'%s'",
                                      found++ ? "," : "",
                                      cfg->names[i]);
        }
    }

    if (found) {
        ucs_string_set_print_sorted(avail_names, &avail_strb, ", ");
        ucs_warn("%s%s%s %s %s not available, please use one or more of: %s",
                 title1, title2,
                 (found > 1) ? "s" : "",
                 ucs_string_buffer_cstr(&unavail_strb),
                 (found > 1) ? "are" : "is",
                 ucs_string_buffer_cstr(&avail_strb));
    }
}

const char * ucp_find_tl_name_by_csum(ucp_context_t *context, uint16_t tl_name_csum)
{
    ucp_tl_resource_desc_t *rsc;

    for (rsc = context->tl_rscs; rsc < context->tl_rscs + context->num_tls; ++rsc) {
        if (rsc->tl_name_csum == tl_name_csum) {
            return rsc->tl_rsc.tl_name;
        }
    }
    return NULL;
}

static ucs_status_t ucp_check_tl_names(ucp_context_t *context)
{
    ucp_tl_resource_desc_t *rsc;
    const char *tl_name;

    /* Make sure there we don't have two different transports with same checksum. */
    for (rsc = context->tl_rscs; rsc < context->tl_rscs + context->num_tls; ++rsc) {
        tl_name = ucp_find_tl_name_by_csum(context, rsc->tl_name_csum);
        if ((tl_name != NULL) && strcmp(rsc->tl_rsc.tl_name, tl_name)) {
            ucs_error("Transports '%s' and '%s' have same checksum (0x%x), "
                      "please rename one of them to avoid collision",
                      rsc->tl_rsc.tl_name, tl_name, rsc->tl_name_csum);
            return UCS_ERR_ALREADY_EXISTS;
        }
    }
    return UCS_OK;
}

const char *ucp_tl_bitmap_str(ucp_context_h context,
                              const ucp_tl_bitmap_t *tl_bitmap, char *str,
                              size_t max_str_len)
{
    ucp_rsc_index_t i;
    char *p, *endp;

    p    = str;
    endp = str + max_str_len;

    UCP_TL_BITMAP_FOR_EACH_BIT(i, tl_bitmap) {
        ucs_snprintf_zero(p, endp - p, "%s ",
                          context->tl_rscs[i].tl_rsc.tl_name);
        p += strlen(p);
    }

    return str;
}

static void ucp_free_resources(ucp_context_t *context)
{
    ucp_rsc_index_t i;

    ucs_free(context->tl_rscs);
    for (i = 0; i < context->num_mds; ++i) {
        if (context->tl_mds[i].gva_mr != NULL) {
            uct_md_mem_dereg(context->tl_mds[i].md, context->tl_mds[i].gva_mr);
        }
        uct_md_close(context->tl_mds[i].md);
    }
    ucs_free(context->tl_mds);
    ucs_free(context->tl_cmpts);
}

static ucs_status_t ucp_check_resource_config(const ucp_config_t *config)
{
    if (ucs_config_are_all_allow_lists_empty(config->devices,
                                             UCT_DEVICE_TYPE_LAST)) {
        ucs_error(
                "The device lists are empty. Please specify the devices you "
                "would like to use "
                "or omit the UCX_*_DEVICES so that the default will be used.");
        return UCS_ERR_NO_ELEM;
    }

    if (ucs_config_is_allow_list_empty(&config->tls)) {
        ucs_error("The TLs list is empty. Please specify the transports you "
                  "would like to allow/forbid "
                  "or omit the UCX_TLS so that the default will be used.");
        return UCS_ERR_NO_ELEM;
    }

    return UCS_OK;
}

static ucs_status_t ucp_fill_tl_md(ucp_context_h context,
                                   ucp_rsc_index_t cmpt_index,
                                   const uct_md_resource_desc_t *md_rsc,
                                   ucp_tl_md_t *tl_md)
{
    uct_md_config_t *md_config;
    ucs_status_t status;

    /* Initialize tl_md structure */
    tl_md->cmpt_index  = cmpt_index;
    tl_md->rsc         = *md_rsc;
    tl_md->sys_dev_map = 0;

    /* Read MD configuration */
    status = uct_md_config_read(context->tl_cmpts[cmpt_index].cmpt, NULL, NULL,
                                &md_config);
    if (status != UCS_OK) {
        return status;
    }

    ucp_apply_uct_config_list(context, md_config);

    status = uct_md_open(context->tl_cmpts[cmpt_index].cmpt, md_rsc->md_name,
                         md_config, &tl_md->md);
    uct_config_release(md_config);
    if (status != UCS_OK) {
        return status;
    }

    VALGRIND_MAKE_MEM_UNDEFINED(&tl_md->attr, sizeof(tl_md->attr));
    tl_md->attr.field_mask = UCT_MD_ATTR_FIELD_ALL;
    /* Save MD attributes */
    status                 = uct_md_query_v2(tl_md->md, &tl_md->attr);
    if (status != UCS_OK) {
        uct_md_close(tl_md->md);
        return status;
    }

    tl_md->pack_flags_mask = (tl_md->attr.flags & UCT_MD_FLAG_INVALIDATE_RMA) ?
                             UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA : 0;
    return UCS_OK;
}

static void ucp_resource_config_array_str(const ucs_config_names_array_t *array,
                                          const char *title, char *buf, size_t max)
{
    char *p, *endp;
    unsigned i;

    if (ucp_str_array_search((const char**)array->names, array->count,
                             UCP_RSC_CONFIG_ALL, NULL)) {
        strncpy(buf, "", max);
        return;
    }

    p    = buf;
    endp = buf + max;

    if (strlen(title)) {
        snprintf(p, endp - p, "%s:", title);
        p += strlen(p);
    }

    for (i = 0; i < array->count; ++i) {
        snprintf(p, endp - p, "%s%c", array->names[i],
                  (i == array->count - 1) ? ' ' : ',');
        p += strlen(p);
    }
}

static void ucp_resource_config_str(const ucp_config_t *config, char *buf,
                                    size_t max)
{
    int dev_type_idx;
    char *p, *endp, *devs_p;

    p    = buf;
    endp = buf + max;

    ucp_resource_config_array_str(&config->tls.array, "", p, endp - p);

    if (strlen(p)) {
        p += strlen(p);
        snprintf(p, endp - p, "on ");
        p += strlen(p);
    }

    devs_p = p;
    for (dev_type_idx = 0; dev_type_idx < UCT_DEVICE_TYPE_LAST; ++dev_type_idx) {
        ucp_resource_config_array_str(&config->devices[dev_type_idx].array,
                                      uct_device_type_names[dev_type_idx], p,
                                      endp - p);
        p += strlen(p);
    }

    if (devs_p == p) {
        snprintf(p, endp - p, "all devices");
    }
}

static void ucp_fill_sockaddr_cms_prio_list(ucp_context_h context,
                                            const char **sockaddr_cm_names,
                                            ucp_rsc_index_t num_sockaddr_cms)
{
    ucp_tl_bitmap_t cm_cmpts_bitmap = context->config.cm_cmpts_bitmap;
    ucp_tl_bitmap_t cm_cmpts_bitmap_safe;
    ucp_rsc_index_t cmpt_idx, cm_idx;

    memset(&context->config.cm_cmpt_idxs, UCP_NULL_RESOURCE, UCP_MAX_RESOURCES);
    context->config.num_cm_cmpts = 0;

    /* Parse the sockaddr CMs priority list */
    for (cm_idx = 0; cm_idx < num_sockaddr_cms; ++cm_idx) {
        /* go over the priority list and find the CM's cm_idx in the
         * sockaddr CMs bitmap. Save the cmpt_idx for the client/server usage
         * later */
        cm_cmpts_bitmap_safe = cm_cmpts_bitmap;
        UCP_TL_BITMAP_FOR_EACH_BIT(cmpt_idx, &cm_cmpts_bitmap_safe) {
            if (!strcmp(sockaddr_cm_names[cm_idx], "*") ||
                !strncmp(sockaddr_cm_names[cm_idx],
                         context->tl_cmpts[cmpt_idx].attr.name,
                         UCT_COMPONENT_NAME_MAX)) {
                context->config.cm_cmpt_idxs[context->config.num_cm_cmpts++] = cmpt_idx;
                UCS_STATIC_BITMAP_RESET(&cm_cmpts_bitmap, cmpt_idx);
            }
        }
    }
}

static void
ucp_fill_sockaddr_prio_list(ucp_context_h context, const ucp_config_t *config)
{
    const char **sockaddr_tl_names = (const char**)config->sockaddr_cm_tls.cm_tls;
    unsigned num_sockaddr_tls      = config->sockaddr_cm_tls.count;

    /* Check if a list of sockaddr transports/CMs has valid length */
    if (num_sockaddr_tls > UCP_MAX_RESOURCES) {
        ucs_warn("sockaddr transports or connection managers list is too long, "
                 "only first %d entries will be used", UCP_MAX_RESOURCES);
        num_sockaddr_tls = UCP_MAX_RESOURCES;
    }

    ucp_fill_sockaddr_cms_prio_list(context, sockaddr_tl_names,
                                    num_sockaddr_tls);
}

static ucs_status_t ucp_check_resources(ucp_context_h context,
                                        const ucp_config_t *config)
{
    char info_str[128];
    ucp_rsc_index_t tl_id;
    ucp_tl_resource_desc_t *resource;
    unsigned num_usable_tls;

    /* Error check: Make sure there is at least one transport that is not
     * auxiliary */
    num_usable_tls = 0;
    for (tl_id = 0; tl_id < context->num_tls; ++tl_id) {
        ucs_assert(context->tl_rscs != NULL);
        resource = &context->tl_rscs[tl_id];
        if ((resource->tl_rsc.dev_type != UCT_DEVICE_TYPE_ACC) &&
            !(resource->flags & UCP_TL_RSC_FLAG_AUX)) {
            num_usable_tls++;
        }
    }

    if (num_usable_tls == 0) {
        ucp_resource_config_str(config, info_str, sizeof(info_str));
        ucs_error("no usable transports/devices (asked %s)", info_str);
        return UCS_ERR_NO_DEVICE;
    }

    return ucp_check_tl_names(context);
}

static ucs_status_t
ucp_add_component_resources(ucp_context_h context, ucp_rsc_index_t cmpt_index,
                            ucs_string_set_t avail_devices[],
                            ucs_string_set_t *avail_tls,
                            uint64_t dev_cfg_masks[], uint64_t *tl_cfg_mask,
                            const ucp_config_t *config,
                            const ucs_string_set_t *aux_tls,
                            ucp_tl_info_array_t *all_rscs)
{
    const ucp_tl_cmpt_t *tl_cmpt = &context->tl_cmpts[cmpt_index];
    size_t avail_mds             = config->max_component_mds;
    uct_component_attr_t uct_component_attr;
    unsigned num_tl_resources;
    ucs_status_t status;
    const uct_md_attr_v2_t *md_attr;
    unsigned md_index;
    uint64_t detect_mem_type_mask;
    uint64_t alloc_mem_type_mask;
    unsigned i;

    /* List memory domain resources */
    uct_component_attr.field_mask   = UCT_COMPONENT_ATTR_FIELD_MD_RESOURCES |
                                      UCT_COMPONENT_ATTR_FIELD_NAME;
    uct_component_attr.md_resources =
                    ucs_alloca(tl_cmpt->attr.md_resource_count *
                               sizeof(*uct_component_attr.md_resources));
    status = uct_component_query(tl_cmpt->cmpt, &uct_component_attr);
    if (status != UCS_OK) {
        goto out;
    }

    /* Open all memory domains */
    detect_mem_type_mask = UCS_BIT(UCS_MEMORY_TYPE_HOST);
    alloc_mem_type_mask  = UCS_BIT(UCS_MEMORY_TYPE_HOST);
    for (i = 0; i < tl_cmpt->attr.md_resource_count; ++i) {
        if (avail_mds == 0) {
            ucs_debug("only first %zu domains kept for component %s with %u "
                      "memory domains resources",
                      config->max_component_mds, uct_component_attr.name,
                      tl_cmpt->attr.md_resource_count);
            break;
        }

        md_index = context->num_mds;
        md_attr  = &context->tl_mds[md_index].attr;

        status = ucp_fill_tl_md(context, cmpt_index,
                                &uct_component_attr.md_resources[i],
                                &context->tl_mds[md_index]);
        if (status != UCS_OK) {
            continue;
        }

        /* Add communication resources of each MD */
        status = ucp_add_tl_resources(context, md_index, config, aux_tls,
                                      &num_tl_resources, avail_devices,
                                      avail_tls, dev_cfg_masks, tl_cfg_mask,
                                      all_rscs);
        if (status != UCS_OK) {
            uct_md_close(context->tl_mds[md_index].md);
            goto out;
        }

        if (num_tl_resources == 0) {
            /* If the MD does not have transport resources (device or sockaddr),
             * don't use it */
            ucs_debug("closing md %s because it has no selected transport resources",
                      context->tl_mds[md_index].rsc.md_name);
            uct_md_close(context->tl_mds[md_index].md);
            continue;
        }

        avail_mds--;

        /* List of detect memory type MDs */
        if (~detect_mem_type_mask & md_attr->detect_mem_types) {
            context->mem_type_detect_mds[context->num_mem_type_detect_mds] = md_index;
            ++context->num_mem_type_detect_mds;
        }

        detect_mem_type_mask |= md_attr->detect_mem_types;
        alloc_mem_type_mask  |= md_attr->alloc_mem_types;

        ++context->num_mds;
    }

    context->supported_mem_type_mask |= (detect_mem_type_mask |
                                         alloc_mem_type_mask);

    status = UCS_OK;
out:
    return status;
}

static ucs_status_t ucp_fill_aux_tls(ucs_string_set_t *aux_tls)
{
    ucp_tl_alias_t *alias;
    const char **alias_tl;
    const char *p;
    char buf[32];
    ucs_status_t status;

    for (alias = ucp_tl_aliases; alias->alias != NULL; ++alias) {
        for (alias_tl = alias->tls; *alias_tl != NULL; ++alias_tl) {
            p = strrchr(*alias_tl, ':');
            if ((p == NULL) || strcmp(p + 1, UCP_TL_AUX_SUFFIX)) {
                continue;
            }

            ucs_strncpy_safe(buf, *alias_tl, p - *alias_tl + 1);
            status = ucs_string_set_add(aux_tls, buf);
            if (status != UCS_OK) {
                return status;
            }
        }
    }

    return UCS_OK;
}

static void
ucp_update_memtype_md_map(uint64_t mem_types_map, ucs_memory_type_t mem_type,
                          ucp_md_index_t md_index, ucp_md_map_t *md_map_p)
{
    if (mem_types_map & UCS_BIT(mem_type)) {
        *md_map_p |= UCS_BIT(md_index);
    }
}

/* Returns the MDs that are part of the fallback mechanism */
static ucp_md_map_t ucp_fill_fallback_reg_nonblock_mds(ucp_context_h context)
{
    ucp_md_map_t md_map = 0;
    ucp_rsc_index_t tl_idx;

    for (tl_idx = 0; tl_idx < context->num_tls; tl_idx++) {
        if (context->tl_rscs[tl_idx].tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) {
            /* Find all memory domains with at least one network device. */
            md_map |= UCS_BIT(context->tl_rscs[tl_idx].md_index);
        }
    }

    return (md_map == 0) ? ~md_map : md_map;
}

typedef struct ucp_reg_select_md {
    ucp_md_index_t         md_index;
    const char             *name;
    ucs_sys_dev_distance_t distance;
} ucp_reg_select_md_t;

static int
ucp_reg_select_md_cmp(const void *pa, const void *pb, void *UCS_V_UNUSED arg)
{
    const ucp_reg_select_md_t *a = pa;
    const ucp_reg_select_md_t *b = pb;
    int cmp;

    cmp = ucs_topo_distance_cmp(&a->distance, &b->distance);
    if (cmp != 0) {
        return cmp;
    }

    return strcmp(a->name, b->name);
}

/* Returns the system devices that belong to the memory domain */
static ucp_sys_dev_map_t
ucp_context_md_sys_dev_map(ucp_context_h context, ucp_md_index_t md_index)
{
    ucp_sys_dev_map_t sys_dev_map = 0;
    const ucp_tl_resource_desc_t *rsc;

    ucs_carray_for_each(rsc, context->tl_rscs, context->num_tls) {
        if (rsc->md_index != md_index) {
            continue;
        }

        if (rsc->tl_rsc.sys_device >= UCP_MAX_SYS_DEVICES) {
            continue;
        }

        /* TODO: rc_gda has the gpu in the sys_dev_map so we need to skip it.
         * This should be fixed in the tl. */
        if (strncmp(rsc->tl_rsc.dev_name, "cuda", 4) == 0) {
            continue;
        }

        sys_dev_map |= UCS_BIT(rsc->tl_rsc.sys_device);
    }

    return sys_dev_map;
}

ucp_md_map_t ucp_context_select_reg_mds(ucp_context_h context,
                                        ucp_md_map_t md_map,
                                        ucs_sys_device_t mem_sys_dev)
{
    const ucp_context_config_t *config = &context->config.ext;
    unsigned count                     = 0;
    ucp_reg_select_md_t select_mds[UCP_MAX_MDS];
    ucs_sys_dev_distance_t distance, best;
    ucp_md_map_t net_md_map, result;
    ucp_sys_dev_map_t sys_dev_map;
    ucs_sys_device_t sys_dev;
    unsigned select_count, i;
    ucp_md_index_t md_index;
    int reachable;

    if (ucp_reg_devices_mode(config->max_hca_per_gpu) == UCP_REG_DEVICES_ALL) {
        return md_map;
    }

    net_md_map = ucp_context_get_net_md_map(context);
    result     = md_map & ~net_md_map;

    ucs_for_each_bit(md_index, md_map & net_md_map) {
        sys_dev_map    = ucp_context_md_sys_dev_map(context, md_index);
        best.latency   = UCS_INFINITY;
        best.bandwidth = 0;
        reachable      = 1;

        ucs_for_each_bit(sys_dev, sys_dev_map) {
            ucs_assert(sys_dev != mem_sys_dev);
            if (!ucs_topo_is_reachable(sys_dev, mem_sys_dev)) {
                /* Consistent with ucp_memh_sys_dev_reachable: skip the
                 * entire MD if any of its ports is unreachable */
                reachable = 0;
                break;
            }
            if ((ucs_topo_get_distance(mem_sys_dev, sys_dev, &distance) ==
                 UCS_OK) &&
                (ucs_topo_distance_cmp(&distance, &best) < 0)) {
                best = distance;
            }
        }

        if (!reachable) {
            continue;
        }

        select_mds[count].md_index = md_index;
        select_mds[count].name     = context->tl_mds[md_index].rsc.md_name;
        select_mds[count].distance = best;
        ucs_trace("reg_select: mem_sys_dev=%d md[%d]=%s lat=%.2e bw=%.2e",
                  mem_sys_dev, md_index, select_mds[count].name,
                  best.latency, best.bandwidth);
        count++;
    }

    if (count == 0) {
        return result;
    }

    ucs_qsort_r(select_mds, count, sizeof(select_mds[0]),
                ucp_reg_select_md_cmp, NULL);

    switch (ucp_reg_devices_mode(config->max_hca_per_gpu)) {
    case UCP_REG_DEVICES_CLOSEST:
        select_count = count;
        for (i = 1; i < count; i++) {
            if (ucs_topo_distance_cmp(&select_mds[i].distance,
                                      &select_mds[0].distance) != 0) {
                select_count = i;
                break;
            }
        }
        break;
    case UCP_REG_DEVICES_LIMIT:
        select_count = ucs_min(ucp_reg_devices_count(config->max_hca_per_gpu),
                               count);
        break;
    default:
        ucs_assertv(0, "invalid reg_devices_mode=%d, max_hca_per_gpu=%lu",
                    ucp_reg_devices_mode(config->max_hca_per_gpu),
                    config->max_hca_per_gpu);
        return 0;
    }

    for (i = 0; i < select_count; i++) {
        result |= UCS_BIT(select_mds[i].md_index);
    }

    return result;
}

ucp_md_map_t ucp_context_get_net_md_map(ucp_context_h context)
{
    ucp_md_map_t net_md_map = 0;
    ucp_rsc_index_t tl_idx;

    for (tl_idx = 0; tl_idx < context->num_tls; ++tl_idx) {
        if (context->tl_rscs[tl_idx].tl_rsc.dev_type == UCT_DEVICE_TYPE_NET) {
            net_md_map |= UCS_BIT(context->tl_rscs[tl_idx].md_index);
        }
    }

    return net_md_map;
}

/* Returns the MDs in md_map that have a system device in device_bitmap */
static ucp_md_map_t
ucp_context_get_sys_devs_md_map(ucp_context_h context, ucp_md_map_t md_map,
                                const ucs_sys_device_bitmap_t *device_bitmap)
{
    ucp_md_map_t matching_md_map = 0;
    ucp_sys_dev_map_t sys_dev_map;
    ucs_sys_device_t sys_dev;
    ucp_md_index_t md_index;

    ucs_for_each_bit(md_index, md_map) {
        sys_dev_map = ucp_context_md_sys_dev_map(context, md_index);
        ucs_for_each_bit(sys_dev, sys_dev_map) {
            if (ucp_gpu_nic_bitmap_get(device_bitmap, sys_dev)) {
                matching_md_map |= UCS_BIT(md_index);
                break;
            }
        }
    }

    return matching_md_map;
}

static void ucp_fill_resources_reg_md_map_update(ucp_context_h context)
{
    UCS_STRING_BUFFER_ONSTACK(strb, 256);
    ucp_md_map_t reg_block_md_map;
    ucp_md_map_t reg_nonblock_md_map;
    ucp_md_map_t fallback_reg_nonblock_md_map;
    ucs_memory_type_t mem_type;
    ucp_md_index_t md_index;
    const uct_md_attr_v2_t *md_attr;

    for (md_index = 0; md_index < context->num_mds; ++md_index) {
        md_attr = &context->tl_mds[md_index].attr;
        if (md_attr->flags & UCT_MD_FLAG_EXPORTED_MKEY) {
            context->export_md_map |= UCS_BIT(md_index);
        }

        if (md_attr->flags & UCT_MD_FLAG_REG_DMABUF) {
            context->dmabuf_reg_md_map |= UCS_BIT(md_index);
        }
    }

    fallback_reg_nonblock_md_map = ucp_fill_fallback_reg_nonblock_mds(context);

    ucs_memory_type_for_each(mem_type) {
        reg_block_md_map    = 0;
        reg_nonblock_md_map = 0;
        for (md_index = 0; md_index < context->num_mds; ++md_index) {
            md_attr = &context->tl_mds[md_index].attr;
            if (md_attr->dmabuf_mem_types & UCS_BIT(mem_type)) {
                /* In case of multiple providers, take the first one */
                if (context->dmabuf_mds[mem_type] == UCP_NULL_RESOURCE) {
                    context->dmabuf_mds[mem_type] = md_index;
                }
            }

            if (!(md_attr->flags & UCT_MD_FLAG_REG)) {
                continue;
            }

            ucp_update_memtype_md_map(
                    md_attr->reg_nonblock_mem_types, mem_type,
                    md_index, &reg_nonblock_md_map);
            ucp_update_memtype_md_map(
                    md_attr->reg_mem_types, mem_type, md_index,
                    &reg_block_md_map);
            ucp_update_memtype_md_map(
                    md_attr->cache_mem_types, mem_type, md_index,
                    &context->cache_md_map[mem_type]);

            if (context->config.ext.gva_enable != UCS_CONFIG_OFF) {
                ucp_update_memtype_md_map(
                        md_attr->gva_mem_types, mem_type, md_index,
                        &context->gva_md_map[mem_type]);
            }
        }

        /* Keep map of MDs supporting blocking registration if non-blocking
         * registration is requested for the given memory type. In some cases
         * blocking registration maybe required anyway (e.g. internal staging
         * buffers for rndv pipeline protocols). */
        context->reg_block_md_map[mem_type] = reg_block_md_map;

        if (context->config.ext.reg_nb_fallback &&
            ((reg_nonblock_md_map & fallback_reg_nonblock_md_map) == 0)) {
            /* Fallback to blocking registration if no MD supports non-blocking
             * registration */
            reg_nonblock_md_map = reg_block_md_map;
        }

        if (context->config.ext.reg_nb_mem_types & UCS_BIT(mem_type)) {
            context->reg_md_map[mem_type] = reg_nonblock_md_map;
        } else {
            context->reg_md_map[mem_type] = reg_block_md_map;
        }

        /* If we have a dmabuf provider for a memory type, it means we can
         * register memory of this type with any md that supports dmabuf
         * registration. */
        if (context->dmabuf_mds[mem_type] != UCP_NULL_RESOURCE) {
            context->reg_md_map[mem_type] |= context->dmabuf_reg_md_map;
        }

        if (context->reg_md_map[mem_type] == 0) {
            ucs_debug("no memory domain supports registering %s memory",
                      ucs_memory_type_names[mem_type]);
            continue;
        }

        ucs_string_buffer_reset(&strb);
        ucs_for_each_bit(md_index, context->reg_md_map[mem_type]) {
            ucs_string_buffer_appendf(&strb, "%s, ",
                                      context->tl_mds[md_index].rsc.md_name);
        }
        ucs_string_buffer_rtrim(&strb, ", ");

        ucs_debug("register %s memory on: %s", ucs_memory_type_names[mem_type],
                  ucs_string_buffer_cstr(&strb));
    }
}

/* Effective UCX_IB_INDIRECT_ATOMIC on a selected IB memory domain. IB MD
 * default and environment, then cached ucp_config_modify() overrides.
 * Returns 0 when no IB domain was selected. */
static int ucp_context_query_ib_indirect_atomic(ucp_context_h context)
{
    int enabled = 1;
    ucp_md_index_t md_index;
    ucp_rsc_index_t cmpt_index;
    uct_md_config_t *md_config;
    ucs_status_t status;
    char value[8];

    for (md_index = 0; md_index < context->num_mds; ++md_index) {
        cmpt_index = context->tl_mds[md_index].cmpt_index;
        if (strcmp(context->tl_cmpts[cmpt_index].attr.name, "ib") != 0) {
            continue;
        }

        status = uct_md_config_read(context->tl_cmpts[cmpt_index].cmpt,
                                    NULL, NULL, &md_config);
        if (status != UCS_OK) {
            return 1;
        }

        ucp_apply_uct_config_list(context, md_config);
        status = uct_config_get(md_config, "INDIRECT_ATOMIC", value,
                                sizeof(value));
        if ((status != UCS_OK) ||
            (ucs_config_sscanf_bool(value, &enabled, NULL) == 0)) {
            enabled = 1;
        }

        uct_config_release(md_config);
        return enabled;
    }

    return 0;
}

/* Indirect atomics have no token replay. */
static ucs_status_t ucp_context_adjust_failover_mode(ucp_context_h context)
{
    int enabled = ucp_context_query_ib_indirect_atomic(context);

    if (!enabled) {
        return UCS_OK;
    }

    if (context->config.ext.failover_mode == UCP_FAILOVER_MODE_TOKEN) {
        ucs_error("UCX_FAILOVER_MODE=token requires "
                  "UCX_IB_INDIRECT_ATOMIC=n");
        return UCS_ERR_INVALID_PARAM;
    } else if (context->config.ext.failover_mode == UCP_FAILOVER_MODE_AUTO) {
        ucs_debug("ib indirect atomic is enabled, failover mode auto "
                  "selects software psn recovery");
        context->config.ext.failover_mode = UCP_FAILOVER_MODE_SW;
    }

    return UCS_OK;
}

static ucs_status_t
ucp_fill_resources(ucp_context_h context, const ucp_config_t *config)
{
    ucp_tl_info_array_t all_rscs = UCS_ARRAY_DYNAMIC_INITIALIZER;
    uint64_t dev_cfg_masks[UCT_DEVICE_TYPE_LAST] = {};
    uint64_t tl_cfg_mask                         = 0;
    ucs_string_set_t avail_devices[UCT_DEVICE_TYPE_LAST];
    ucs_string_set_t avail_tls;
    uct_component_h *uct_components;
    unsigned i, num_uct_components;
    uct_device_type_t dev_type;
    ucs_memory_type_t mem_type;
    ucs_status_t status;
    unsigned max_mds;
    ucs_string_set_t aux_tls;

    context->tl_cmpts                 = NULL;
    context->num_cmpts                = 0;
    context->tl_mds                   = NULL;
    context->num_mds                  = 0;
    context->tl_rscs                  = NULL;
    context->num_tls                  = 0;
    context->supported_mem_type_mask  = 0;
    context->num_mem_type_detect_mds  = 0;
    context->export_md_map            = 0;

    ucs_memory_type_for_each(mem_type) {
        context->reg_md_map[mem_type]           = 0;
        context->reg_block_md_map[mem_type]     = 0;
        context->cache_md_map[mem_type]         = 0;
        context->gva_md_map[mem_type]           = 0;
        context->dmabuf_mds[mem_type]           = UCP_NULL_RESOURCE;
        context->alloc_md[mem_type].md_index    = UCP_NULL_RESOURCE;
        context->alloc_md[mem_type].sys_dev     = UCS_SYS_DEVICE_ID_UNKNOWN;
        context->alloc_md[mem_type].mem_flags   = UCS_MEM_FLAG_REGISTRABLE;
        context->alloc_md[mem_type].initialized = 0;
    }

    ucs_string_set_init(&avail_tls);
    UCS_STATIC_ASSERT(UCT_DEVICE_TYPE_NET == 0);
    for (dev_type = UCT_DEVICE_TYPE_NET; dev_type < UCT_DEVICE_TYPE_LAST; ++dev_type) {
        ucs_string_set_init(&avail_devices[dev_type]);
    }

    ucs_string_set_init(&aux_tls);
    status = ucp_fill_aux_tls(&aux_tls);
    if (status != UCS_OK) {
        goto out_cleanup_avail_devices;
    }

    status = ucp_check_resource_config(config);
    if (status != UCS_OK) {
        goto out_cleanup_avail_devices;
    }

    status = uct_query_components(&uct_components, &num_uct_components);
    if (status != UCS_OK) {
        goto out_cleanup_avail_devices;
    }

    if (num_uct_components > UCP_MAX_RESOURCES) {
        ucs_error("too many components: %u, max: %u", num_uct_components,
                  UCP_MAX_RESOURCES);
        status = UCS_ERR_EXCEEDS_LIMIT;
        goto out_release_components;
    }

    context->num_cmpts = num_uct_components;
    context->tl_cmpts  = ucs_calloc(context->num_cmpts,
                                    sizeof(*context->tl_cmpts), "ucp_tl_cmpts");
    if (context->tl_cmpts == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto out_release_components;
    }

    UCS_STATIC_BITMAP_RESET_ALL(&context->config.cm_cmpts_bitmap);

    max_mds = 0;
    for (i = 0; i < context->num_cmpts; ++i) {
        context->tl_cmpts[i].cmpt = uct_components[i];
        context->tl_cmpts[i].attr.field_mask =
                        UCT_COMPONENT_ATTR_FIELD_NAME              |
                        UCT_COMPONENT_ATTR_FIELD_MD_RESOURCE_COUNT |
                        UCT_COMPONENT_ATTR_FIELD_FLAGS;
        status = uct_component_query(context->tl_cmpts[i].cmpt,
                                     &context->tl_cmpts[i].attr);
        if (status != UCS_OK) {
            goto err_free_resources;
        }

        if (context->tl_cmpts[i].attr.flags & UCT_COMPONENT_FLAG_CM) {
            UCS_STATIC_BITMAP_SET(&context->config.cm_cmpts_bitmap, i);
        }

        max_mds += context->tl_cmpts[i].attr.md_resource_count;
    }

    /* Allocate actual array of MDs */
    context->tl_mds = ucs_calloc(max_mds, sizeof(*context->tl_mds),
                                 "ucp_tl_mds");
    if (context->tl_mds == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_resources;
    }

    /* Collect resources of each component */
    for (i = 0; i < context->num_cmpts; ++i) {
        status = ucp_add_component_resources(context, i, avail_devices,
                                             &avail_tls, dev_cfg_masks,
                                             &tl_cfg_mask, config, &aux_tls,
                                             &all_rscs);
        if (status != UCS_OK) {
            goto err_free_resources;
        }
    }

    ucp_fill_resources_reg_md_map_update(context);

    /* If unified mode is enabled, initialize tl_bitmap to 0.
     * Then the worker will open all available transport resources and will
     * select only the best ones for each particular device.
     */
    UCS_STATIC_BITMAP_MASK(&context->tl_bitmap,
                           config->ctx.unified_mode ? 0 : context->num_tls);

    /* Warn about devices and transports which were specified explicitly in the
     * configuration, but are not available
     */
    if (config->warn_invalid_config) {
        UCS_STATIC_ASSERT(UCT_DEVICE_TYPE_NET == 0);
        for (dev_type = UCT_DEVICE_TYPE_NET; dev_type < UCT_DEVICE_TYPE_LAST; ++dev_type) {
            ucp_report_unavailable(&config->devices[dev_type].array,
                                   dev_cfg_masks[dev_type],
                                   uct_device_type_names[dev_type], " device",
                                   &avail_devices[dev_type]);
        }

        ucp_get_aliases_set(&avail_tls);

        if (config->tls.mode == UCS_CONFIG_ALLOW_LIST_ALLOW) {
            ucp_report_unavailable(&config->tls.array, tl_cfg_mask, "", "transport",
                                   &avail_tls);
        }
    }

    /* Validate context resources */
    status = ucp_check_resources(context, config);
    if (status != UCS_OK) {
        goto err_free_resources;
    }

    ucp_fill_sockaddr_prio_list(context, config);

    ucp_context_log_tl_info(context, &all_rscs);

    status = ucp_context_adjust_failover_mode(context);
    if (status != UCS_OK) {
        goto err_free_resources;
    }

out_release_components:
    ucs_array_cleanup_dynamic(&all_rscs);
    uct_release_component_list(uct_components);
out_cleanup_avail_devices:
    UCS_STATIC_ASSERT(UCT_DEVICE_TYPE_NET == 0);
    for (dev_type = UCT_DEVICE_TYPE_NET; dev_type < UCT_DEVICE_TYPE_LAST; ++dev_type) {
        ucs_string_set_cleanup(&avail_devices[dev_type]);
    }
    ucs_string_set_cleanup(&avail_tls);
    ucs_string_set_cleanup(&aux_tls);
    return status;

err_free_resources:
    ucp_free_resources(context);
    goto out_release_components;
}

static void ucp_apply_params(ucp_context_h context, const ucp_params_t *params,
                             ucp_mt_type_t mt_type)
{
    static uint64_t context_counter = 0;

    context->config.features = UCP_PARAM_FIELD_VALUE(params, features, FEATURES,
                                                     0);
    if (!context->config.features) {
        ucs_warn("empty features set passed to ucp context create");
    }

    context->config.tag_sender_mask = UCP_PARAM_FIELD_VALUE(params,
                                                            tag_sender_mask,
                                                            TAG_SENDER_MASK, 0);

    context->config.request.size = UCP_PARAM_FIELD_VALUE(params, request_size,
                                                         REQUEST_SIZE, 0);

    context->config.request.init = UCP_PARAM_FIELD_VALUE(params, request_init,
                                                         REQUEST_INIT, NULL);

    context->config.request.cleanup = UCP_PARAM_FIELD_VALUE(params,
                                                            request_cleanup,
                                                            REQUEST_CLEANUP, NULL);

    context->config.est_num_eps = UCP_PARAM_FIELD_VALUE(params,
                                                        estimated_num_eps,
                                                        ESTIMATED_NUM_EPS, 1);

    context->config.est_num_ppn = UCP_PARAM_FIELD_VALUE(params,
                                                        estimated_num_ppn,
                                                        ESTIMATED_NUM_PPN, 1);

    context->config.node_local_id = UCP_PARAM_FIELD_VALUE(params, node_local_id,
                                                          NODE_LOCAL_ID,
                                                          UCS_ULUNITS_AUTO);

    if ((params->field_mask & UCP_PARAM_FIELD_MT_WORKERS_SHARED) &&
        params->mt_workers_shared) {
        context->mt_lock.mt_type = mt_type;
    } else {
        context->mt_lock.mt_type = UCP_MT_TYPE_NONE;
    }

    if ((params->field_mask & UCP_PARAM_FIELD_NAME) && (params->name != NULL)) {
        ucs_snprintf_zero(context->name, UCP_ENTITY_NAME_MAX, "%s",
                          params->name);
    } else {
        ucs_snprintf_zero(context->name, UCP_ENTITY_NAME_MAX, "ucp_context_%lu",
                          ucs_atomic_fadd64(&context_counter, 1));
    }
}

static ucs_status_t
ucp_fill_rndv_frag_config(const ucp_context_config_names_t *config,
                          const size_t *default_sizes, size_t *sizes)
{
    const char *mem_type_name, *size_str;
    char config_str[128];
    ucs_status_t status;
    ssize_t mem_type;
    unsigned i;

    ucs_memory_type_for_each(mem_type) {
        sizes[mem_type] = default_sizes[mem_type];
    }

    for (i = 0; i < config->count; ++i) {
        ucs_strncpy_safe(config_str, config->names[i], sizeof(config_str));
        ucs_string_split(config_str, ":", 2, &mem_type_name, &size_str);
        mem_type = ucs_string_find_in_list(mem_type_name, ucs_memory_type_names,
                                           0);
        if (mem_type < 0) {
            ucs_error("invalid memory type specifier: '%s'", mem_type_name);
            return UCS_ERR_INVALID_PARAM;
        }

        ucs_assert(mem_type < UCS_MEMORY_TYPE_LAST);
        status = ucs_str_to_memunits(size_str, &sizes[mem_type]);
        if (status != UCS_OK) {
            ucs_error("failed to parse size configuration: '%s'", size_str);
            return status;
        }
    }

    return UCS_OK;
}

static double ucp_context_get_protov1_memcpy_bw()
{
    return (ucs_arch_get_cpu_vendor() == UCS_CPU_VENDOR_AMD) ?
                   UCP_CPU_EST_BCOPY_BW_AMD_PROTOV1 :
                   UCP_CPU_EST_BCOPY_BW_DEFAULT_PROTOV1;
}

static int
ucp_dynamic_tl_switch_config_valid(const ucp_context_config_t *config)
{
    if (config->dynamic_tl_switch_interval == 0) {
        ucs_error("UCX_DYNAMIC_TL_SWITCH_INTERVAL must be > 0");
        return 0;
    }

    if (config->dynamic_tl_progress_factor == 0) {
        ucs_error("UCX_DYNAMIC_TL_PROGRESS_FACTOR must be > 0");
        return 0;
    }

    return 1;
}

static int ucp_max_rails_config_valid(const char *env_prefix, const char *name,
                                      unsigned max_rails)
{
    UCS_STATIC_ASSERT(UCP_PROTO_MAX_LANES == UCP_MAX_LANES);

    if (max_rails > UCP_MAX_LANES) {
        ucs_error("%s%s %u exceeds the maximal number of lanes %d", env_prefix,
                  name, max_rails, UCP_MAX_LANES);
        return 0;
    }

    return 1;
}

static int ucp_context_resolve_rails(const char *env_prefix, const char *name,
                                     ucp_max_rails_t *rails)
{
    if (UCS_CONFIG_UINT_ENUM_INDEX(rails->max_lanes) == UCP_RAILS_AUTO) {
        ucs_error("%s%s: 'auto' is supported only for 'assigned', set "
                  "'<N>,assigned:auto'",
                  env_prefix, name);
        return 0;
    }

    /* Check the default limit first, so a plain number reports it */
    if (!ucp_max_rails_config_valid(env_prefix, name, rails->max_lanes)) {
        return 0;
    }

    if (UCS_CONFIG_UINT_ENUM_INDEX(rails->max_assigned_lanes) ==
        UCP_RAILS_AUTO) {
        rails->max_assigned_lanes = UCP_MAX_LANES;
    } else if (!ucp_max_rails_config_valid(env_prefix, name,
                                           rails->max_assigned_lanes)) {
        return 0;
    }

    if ((rails->max_assigned_lanes == 0) != (rails->max_lanes == 0)) {
        ucs_error("%s%s: 'default' and 'assigned' must both be 0 or both "
                  "non-zero",
                  env_prefix, name);
        return 0;
    }

    return 1;
}

static ucs_status_t ucp_fill_config(ucp_context_h context,
                                    const ucp_params_t *params,
                                    const ucp_config_t *config)
{
    unsigned i, num_alloc_methods, method;
    const char *method_name;
    ucp_proto_id_t proto_id;
    ucs_status_t status;
    int match;
    ucs_config_cached_key_t *key_val;

    ucp_apply_params(context, params,
                     config->ctx.use_mt_mutex ? UCP_MT_TYPE_MUTEX
                                              : UCP_MT_TYPE_SPINLOCK);

    status = ucs_config_parser_clone_opts(&config->ctx, &context->config.ext,
                                          ucp_context_config_table);
    if (status != UCS_OK) {
        goto err;
    }

    if (context->config.ext.estimated_num_eps != UCS_ULUNITS_AUTO) {
        /* num_eps was set via the env variable. Override current value */
        context->config.est_num_eps = context->config.ext.estimated_num_eps;
    }
    ucs_debug("estimated number of endpoints is %d",
              context->config.est_num_eps);

    if (context->config.ext.estimated_num_ppn != UCS_ULUNITS_AUTO) {
        /* num_ppn was set via the env variable. Override current value */
        context->config.est_num_ppn = context->config.ext.estimated_num_ppn;
    }
    ucs_debug("estimated number of endpoints per node is %d",
              context->config.est_num_ppn);

    if (context->config.ext.node_local_id != UCS_ULUNITS_AUTO) {
        /* node_local_id was set via the env variable. Override current value */
        context->config.node_local_id = context->config.ext.node_local_id;
    }

    if (context->config.node_local_id == UCS_ULUNITS_AUTO) {
        ucs_debug("node local id is auto");
    } else {
        ucs_debug("node local id is %lu", context->config.node_local_id);
    }

    if (UCS_CONFIG_DBL_IS_AUTO(context->config.ext.bcopy_bw)) {
        /* bcopy_bw wasn't set via the env variable. Calculate the value */
        if (context->config.ext.proto_enable) {
            context->config.ext.bcopy_bw = UCP_CPU_EST_BCOPY_BW_DEFAULT;
        } else {
            context->config.ext.bcopy_bw = ucp_context_get_protov1_memcpy_bw();
        }
    }
    ucs_debug("estimated bcopy bandwidth is %f", context->config.ext.bcopy_bw);

    if (config->protos.mode == UCS_CONFIG_ALLOW_LIST_ALLOW_ALL) {
        UCS_STATIC_BITMAP_MASK(&context->proto_bitmap, ucp_protocols_count());
    } else {
        UCS_STATIC_BITMAP_RESET_ALL(&context->proto_bitmap);
        for (proto_id = 0; proto_id < ucp_protocols_count(); ++proto_id) {
            match = ucs_config_names_search(&config->protos.array,
                                            ucp_proto_id_field(proto_id, name));
            if (((config->protos.mode == UCS_CONFIG_ALLOW_LIST_ALLOW) &&
                 (match >= 0)) ||
                ((config->protos.mode == UCS_CONFIG_ALLOW_LIST_NEGATE) &&
                 (match == -1))) {
                UCS_STATIC_BITMAP_SET(&context->proto_bitmap, proto_id);
            }
        }
    }

    if (context->config.ext.min_rndv_chunk_size == 0) {
        ucs_error("minimum chunk size for rendezvous protocol must be greater"
                  " than 0");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_config_ext;
    }

    if (context->config.ext.min_rma_chunk_size == 0) {
        ucs_error("minimum chunk size for RMA protocol must be greater"
                  " than 0");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_config_ext;
    }

    if (!ucp_max_rails_config_valid(config->env_prefix, "MAX_EAGER_RAILS",
                                    context->config.ext.max_eager_lanes) ||
        !ucp_context_resolve_rails(config->env_prefix, "MAX_RNDV_RAILS",
                                   &context->config.ext.max_rndv_rails) ||
        !ucp_context_resolve_rails(config->env_prefix, "MAX_RMA_RAILS",
                                   &context->config.ext.max_rma_rails)) {
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_config_ext;
    }

    /* Save environment prefix to later notify user for unused variables */
    context->config.env_prefix = ucs_strdup(config->env_prefix, "ucp config");
    if (context->config.env_prefix == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_config_ext;
    }

    /* Get allocation alignment from configuration, make sure it's valid */
    if (config->alloc_prio.count == 0) {
        ucs_error("No allocation methods specified - aborting");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_env_prefix;
    }

    num_alloc_methods = config->alloc_prio.count;
    context->config.num_alloc_methods = num_alloc_methods;

    /* Allocate an array to hold the allocation methods configuration */
    context->config.alloc_methods = ucs_calloc(num_alloc_methods,
                                               sizeof(*context->config.alloc_methods),
                                               "ucp_alloc_methods");
    if (context->config.alloc_methods == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_env_prefix;
    }

    /* Parse the allocation methods specified in the configuration */
    for (i = 0; i < num_alloc_methods; ++i) {
        method_name = config->alloc_prio.methods[i];
        if (!strncasecmp(method_name, "md:", 3)) {
            /* If the method name begins with 'md:', treat it as memory domain
             * component name.
             */
            context->config.alloc_methods[i].method = UCT_ALLOC_METHOD_MD;
            ucs_strncpy_zero(context->config.alloc_methods[i].cmpt_name,
                             method_name + 3, UCT_COMPONENT_NAME_MAX);
            ucs_debug("allocation method[%d] is md '%s'", i, method_name + 3);
        } else {
            /* Otherwise, this is specific allocation method name.
             */
            context->config.alloc_methods[i].method = UCT_ALLOC_METHOD_LAST;
            for (method = 0; method < UCT_ALLOC_METHOD_LAST; ++method) {
                if ((method != UCT_ALLOC_METHOD_MD) &&
                    !strcmp(method_name, uct_alloc_method_names[method]))
                {
                    /* Found the allocation method in the internal name list */
                    context->config.alloc_methods[i].method = (uct_alloc_method_t)method;
                    strcpy(context->config.alloc_methods[i].cmpt_name, "");
                    ucs_debug("allocation method[%d] is '%s'", i, method_name);
                    break;
                }
            }
            if (context->config.alloc_methods[i].method == UCT_ALLOC_METHOD_LAST) {
                ucs_error("Invalid allocation method: %s", method_name);
                status = UCS_ERR_INVALID_PARAM;
                goto err_free_alloc_methods;
            }
        }
    }

    status = ucp_fill_rndv_frag_config(&config->rndv_frag_sizes,
                                       ucp_rndv_frag_default_sizes,
                                       context->config.ext.rndv_frag_size);
    if (status != UCS_OK) {
        goto err_free_alloc_methods;
    }

    status = ucp_fill_rndv_frag_config(&config->rndv_frag_elems,
                                       ucp_rndv_frag_default_num_elems,
                                       context->config.ext.rndv_num_frags);
    if (status != UCS_OK) {
        goto err_free_alloc_methods;
    }

    /* Need to check TM_SEG_SIZE value if it is enabled only */
    if (context->config.ext.tm_max_bb_size > context->config.ext.tm_thresh) {
        if (context->config.ext.tm_max_bb_size < sizeof(ucp_request_hdr_t)) {
            /* In case of expected SW RNDV message, the header (ucp_request_hdr_t) is
             * scattered to UCP user buffer. Make sure that bounce buffer is used for
             * messages which can not fit SW RNDV hdr. */
            context->config.ext.tm_max_bb_size = sizeof(ucp_request_hdr_t);
            ucs_info("UCX_TM_MAX_BB_SIZE value: %zu, adjusted to: %zu",
                     context->config.ext.tm_max_bb_size, sizeof(ucp_request_hdr_t));
        }

        if (context->config.ext.tm_max_bb_size > context->config.ext.seg_size) {
            context->config.ext.tm_max_bb_size = context->config.ext.seg_size;
            ucs_info("Wrong UCX_TM_MAX_BB_SIZE value: %zu, adjusted to: %zu",
                     context->config.ext.tm_max_bb_size,
                     context->config.ext.seg_size);
        }
    }

    if (context->config.ext.keepalive_num_eps == 0) {
        ucs_error("UCX_KEEPALIVE_NUM_EPS value must be greater than 0");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_alloc_methods;
    }

    if (context->config.ext.keepalive_interval == 0) {
        ucs_error("UCX_KEEPALIVE_INTERVAL value must be greater than 0");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_alloc_methods;
    }

    if (context->config.ext.recovery_retries == 0) {
        ucs_error("UCX_RECOVERY_RETRIES value must be greater than 0");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_alloc_methods;
    }

    if (UCS_CONFIG_DBL_IS_AUTO(context->config.ext.rndv_frag_rtr_ratio) ||
        !(context->config.ext.rndv_frag_rtr_ratio < 1.0)) {
        ucs_error("UCX_RNDV_FRAG_RTR_RATIO value %g is not in the range "
                  "(0, 1)", context->config.ext.rndv_frag_rtr_ratio);
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_alloc_methods;
    }

    if (!ucp_dynamic_tl_switch_config_valid(&context->config.ext)) {
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_alloc_methods;
    }

    ucs_list_for_each(key_val, &config->cached_key_list, list) {
        status = ucp_config_cached_key_add(&context->cached_key_list,
                                           key_val->key, key_val->value);
        if (status != UCS_OK) {
            goto err_free_key_list;
        }
    }

    context->config.am_mpools.count = config->mpool_sizes.count;
    context->config.am_mpools.sizes = ucs_malloc(sizeof(size_t) *
                                                 config->mpool_sizes.count,
                                                 "am_mpool_sizes");
    if (context->config.am_mpools.sizes == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_free_key_list;
    }
    memcpy(context->config.am_mpools.sizes, config->mpool_sizes.memunits,
           config->mpool_sizes.count * sizeof(size_t));

    if ((context->config.ext.fence_mode == UCP_FENCE_MODE_EP_BASED) &&
        !context->config.ext.proto_enable) {
        ucs_error("UCX_FENCE_MODE=ep_based requires UCX_PROTO_ENABLE=y");
        status = UCS_ERR_INVALID_PARAM;
        goto err_free_am_mpool_sizes;
    } else if (context->config.ext.fence_mode == UCP_FENCE_MODE_AUTO) {
        if ((context->config.ext.max_rma_rails.max_lanes > 1) ||
            context->config.ext.proto_enable) {
            context->config.worker_fence_mode = UCP_FENCE_MODE_STRONG;
        } else {
            context->config.worker_fence_mode = UCP_FENCE_MODE_WEAK;
        }
    } else {
        context->config.worker_fence_mode = context->config.ext.fence_mode;
    }

    context->config.progress_wrapper_enabled =
            ucs_log_is_enabled(UCS_LOG_LEVEL_TRACE_REQ) ||
            ucp_context_usage_tracker_enabled(context);

    context->config.trace_used_proto_selections =
            !strcasecmp(context->config.ext.proto_info, "used");

    return UCS_OK;

err_free_am_mpool_sizes:
    ucs_free(context->config.am_mpools.sizes);
err_free_key_list:
    ucp_cached_key_list_release(&context->cached_key_list);
err_free_alloc_methods:
    ucs_free(context->config.alloc_methods);
err_free_env_prefix:
    ucs_free(context->config.env_prefix);
err_free_config_ext:
    ucs_config_parser_release_opts(&context->config.ext,
                                   ucp_context_config_table);
err:
    return status;
}

static void ucp_free_config(ucp_context_h context)
{
    ucs_free(context->config.am_mpools.sizes);
    ucp_cached_key_list_release(&context->cached_key_list);
    ucs_free(context->config.alloc_methods);
    ucs_free(context->config.env_prefix);
    ucs_config_parser_release_opts(&context->config.ext,
                                   ucp_context_config_table);
}

static void ucp_context_create_vfs(ucp_context_h context)
{
    ucs_vfs_obj_add_dir(NULL, context, "ucp/context/%s", context->name);
    ucs_vfs_obj_add_ro_file(context, ucs_vfs_show_memory_address, NULL, 0,
                            "memory_address");
}

static void
ucp_version_check(unsigned api_major_version, unsigned api_minor_version)
{
    UCS_STRING_BUFFER_ONSTACK(strb, 512);
    unsigned major_version, minor_version, release_number;
    ucs_log_level_t log_level;
    Dl_info dl_info;
    int ret;

    ucp_get_version(&major_version, &minor_version, &release_number);

    if ((major_version == api_major_version) &&
        (minor_version >= api_minor_version)) {
        /* API version is compatible: same major, same or higher minor */
        ucs_string_buffer_appendf(&strb, "Version %s",
                                  ucp_get_version_string());
        log_level = UCS_LOG_LEVEL_INFO;
    } else {
        ucs_string_buffer_appendf(
                &strb,
                "UCP API version is incompatible: required >= %d.%d, actual %s",
                api_major_version, api_minor_version, ucp_get_version_string());
        log_level = UCS_LOG_LEVEL_WARN;
    }

    if (ucs_log_is_enabled(log_level)) {
        ucs_string_buffer_appendf(&strb, " (");

        ret = dladdr(ucp_init_version, &dl_info);
        if (ret != 0) {
            ucs_string_buffer_appendf(&strb, "loaded from %s, ",
                                      dl_info.dli_fname);
        }

        ucs_string_buffer_appendf(&strb, "git branch %s, revision %s)",
                                  UCT_SCM_BRANCH, UCT_SCM_VERSION);
        ucs_log(log_level, "%s", ucs_string_buffer_cstr(&strb));
    }

    ucs_debug("Configured with: %s", UCX_CONFIGURE_FLAGS);
}

static int
ucp_context_is_net_device_assignable(ucp_context_h context,
                                     const ucp_tl_resource_desc_t *rsc)
{
    const uct_tl_resource_desc_t *resource = &rsc->tl_rsc;
    const ucp_tl_md_t *md                  = &context->tl_mds[rsc->md_index];

    if ((resource->dev_type != UCT_DEVICE_TYPE_NET) ||
        (resource->sys_device == UCS_SYS_DEVICE_ID_UNKNOWN)) {
        return 0;
    }

    if (rsc->flags & UCP_TL_RSC_FLAG_AUX) {
        ucs_debug(UCT_TL_RESOURCE_DESC_FMT
                  " is ignored for gpu-nic assignment: auxiliary transport",
                  UCT_TL_RESOURCE_DESC_ARG(resource));
        return 0;
    }

    if (!(md->attr.flags & UCT_MD_FLAG_REG)) {
        ucs_debug(UCT_TL_RESOURCE_DESC_FMT
                  " is ignored for gpu-nic assignment: no memory registration",
                  UCT_TL_RESOURCE_DESC_ARG(resource));
        return 0;
    }

    if (ucs_topo_sys_device_get_flags(resource->sys_device) &
        UCS_TOPO_DEVICE_FLAG_DPU) {
        ucs_debug(UCT_TL_RESOURCE_DESC_FMT
                  " is ignored for gpu-nic assignment: dpu device",
                  UCT_TL_RESOURCE_DESC_ARG(resource));
        return 0;
    }

    ucs_trace(UCT_TL_RESOURCE_DESC_FMT " is used for gpu-nic assignment",
              UCT_TL_RESOURCE_DESC_ARG(resource));
    return 1;
}

static void ucp_context_gpu_nic_assignment_net_device_filter_init(
        ucp_context_h context, ucs_sys_device_bitmap_t *net_device_filter)
{
    const ucp_tl_resource_desc_t *rsc;

    ucs_carray_for_each(rsc, context->tl_rscs, context->num_tls) {
        if (ucp_context_is_net_device_assignable(context, rsc)) {
            UCS_STATIC_BITMAP_SET(net_device_filter, rsc->tl_rsc.sys_device);
        }
    }
}

static ucs_status_t
ucp_context_gpu_nic_assignment_check_config(ucp_context_h context,
                                            ucp_gpu_nic_assignment_mode_t mode)
{
    const char *conflict;

    if (!context->config.ext.proto_enable) {
        conflict = "UCX_PROTO_ENABLE=n";
    } else if (context->config.ext.proto_use_single_net_device) {
        conflict = "UCX_SINGLE_NET_DEVICE=y";
    } else {
        return UCS_OK;
    }

    ucs_error("%s is not supported by gpu-nic assignment mode %s, set "
              "UCX_GPU_NIC_ASSIGNMENT_MODE=off to use it",
              conflict, ucp_gpu_nic_assignment_modes[mode]);
    return UCS_ERR_INVALID_PARAM;
}

/* Handle an error during gpu-nic assignment initialization, when the
 * assignment mode is AUTO then we log and continue without assignment. */
static ucs_status_t
ucp_context_gpu_nic_assignment_unavailable(ucp_context_h context,
                                           ucp_gpu_nic_assignment_mode_t mode,
                                           const char *reason)
{
    if (context->config.ext.gpu_nic_assignment_mode ==
        UCP_GPU_NIC_ASSIGNMENT_MODE_AUTO) {
        ucs_diag("gpu-nic assignment is disabled: %s", reason);
        return UCS_OK;
    }

    ucs_error("%s for gpu-nic assignment mode %s, set "
              "UCX_GPU_NIC_ASSIGNMENT_MODE=off to disable it",
              reason, ucp_gpu_nic_assignment_modes[mode]);
    return UCS_ERR_INVALID_PARAM;
}

/* Logs the assigned NICs that UCX_MAX_HCA_PER_GPU excludes from the
 * registration of each GPU's memory */
static void ucp_context_gpu_nic_assignment_log_reg_policy(ucp_context_h context)
{
    const ucp_md_map_t reg_md_map = context->reg_md_map[UCS_MEMORY_TYPE_CUDA];
    const unsigned num_devices    = ucs_topo_num_devices();
    const ucs_sys_device_bitmap_t *nic_sys_dev_bitmap;
    ucp_md_map_t excluded_md_map, excluded_assigned_md_map;
    char gpu_bdf_name[UCS_SYS_BDF_NAME_MAX];
    ucs_sys_device_t sys_dev;
    ucp_md_index_t md_index;
    unsigned i;

    if (!ucs_log_is_enabled(UCS_LOG_LEVEL_DIAG)) {
        return;
    }

    for (i = 0; i < num_devices; ++i) {
        UCS_STRING_BUFFER_ONSTACK(excluded_nics_strb, 256);

        sys_dev            = (ucs_sys_device_t)i;
        nic_sys_dev_bitmap = ucp_gpu_nic_assignment_lookup(
                context->gpu_nic_assignment, sys_dev);
        if (nic_sys_dev_bitmap == NULL) {
            continue;
        }

        excluded_md_map = reg_md_map & ~ucp_context_select_reg_mds(context,
                                                                   reg_md_map,
                                                                   sys_dev);
        excluded_assigned_md_map = ucp_context_get_sys_devs_md_map(
                context, excluded_md_map, nic_sys_dev_bitmap);
        if (excluded_assigned_md_map == 0) {
            continue;
        }

        ucs_for_each_bit(md_index, excluded_assigned_md_map) {
            ucs_string_buffer_appendf(&excluded_nics_strb, "%s, ",
                                      context->tl_mds[md_index].rsc.md_name);
        }
        ucs_string_buffer_rtrim(&excluded_nics_strb, ", ");

        ucs_diag("nics [%s] are excluded from memory registration while being "
                 "assigned to gpu %s (bdf %s sys_dev %d), consider changing "
                 "the value of UCX_MAX_HCA_PER_GPU",
                 ucs_string_buffer_cstr(&excluded_nics_strb),
                 ucs_topo_sys_device_get_name(sys_dev),
                 ucs_topo_sys_device_bdf_name(sys_dev, gpu_bdf_name,
                                              sizeof(gpu_bdf_name)),
                 sys_dev);
    }
}

static ucs_status_t ucp_context_gpu_nic_assignment_init(ucp_context_h context)
{
    ucp_gpu_nic_assignment_mode_t mode =
            context->config.ext.gpu_nic_assignment_mode;
    ucs_sys_device_bitmap_t net_device_filter =
            UCS_STATIC_BITMAP_ZERO_INITIALIZER;
    ucp_gpu_nic_assignment_t *assignment;
    ucs_topo_groups_t groups;
    ucs_status_t status;

    if (mode == UCP_GPU_NIC_ASSIGNMENT_MODE_AUTO) {
        if (!ucp_gpu_nic_assignment_is_vera_rubin()) {
            ucs_debug("gpu-nic assignment is supported only on vera rubin, "
                      "skipping");
            return UCS_OK;
        }

        mode = UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP;
    } else if (mode == UCP_GPU_NIC_ASSIGNMENT_MODE_OFF) {
        ucs_debug("gpu-nic assignment is disabled by configuration");
        return UCS_OK;
    }

    ucs_debug("gpu-nic assignment mode %s", ucp_gpu_nic_assignment_modes[mode]);

    /* GPUs hidden from this process are missing from the topology groups, so
     * processes with different visible GPUs would not build the same groups */
    if (ucs_topo_device_class_is_incomplete(UCS_TOPO_DEVICE_CLASS_ACC)) {
        return ucp_context_gpu_nic_assignment_unavailable(
                context, mode, "incomplete gpu discovery");
    }

    ucp_context_gpu_nic_assignment_net_device_filter_init(context,
                                                          &net_device_filter);
    if (UCS_STATIC_BITMAP_IS_ZERO(net_device_filter)) {
        return ucp_context_gpu_nic_assignment_unavailable(
                context, mode, "no assignable network devices");
    }

    status = ucs_topo_build_groups(
            &net_device_filter, context->config.ext.gpu_nic_assignment_group_by,
            &groups);
    if (status != UCS_OK) {
        return status;
    }

    if (ucs_array_is_empty(&groups)) {
        ucs_diag("topology groups are empty, skipping gpu-nic assignment");
        goto out_release_groups;
    }

    /* Checked after every case that skips the assignment, so a conflict is
     * reported only when the assignment is about to be built */
    status = ucp_context_gpu_nic_assignment_check_config(context, mode);
    if (status != UCS_OK) {
        goto out_release_groups;
    }

    assignment = ucs_malloc(sizeof(*assignment), "ucp gpu-nic assignment");
    if (assignment == NULL) {
        ucs_error("failed to allocate gpu-nic assignment");
        status = UCS_ERR_NO_MEMORY;
        goto out_release_groups;
    }

    status = ucp_gpu_nic_assignment_build(&groups, mode, assignment);
    if (status != UCS_OK) {
        ucs_free(assignment);
        goto out_release_groups;
    }

    context->gpu_nic_assignment = assignment;
    ucp_context_gpu_nic_assignment_log_reg_policy(context);

out_release_groups:
    ucs_topo_release_groups(&groups);
    return status;
}

static void
ucp_context_gpu_nic_assignment_cleanup(ucp_gpu_nic_assignment_t *assignment)
{
    if (assignment == NULL) {
        return;
    }

    ucp_gpu_nic_assignment_release(assignment);
    ucs_free(assignment);
}

ucs_status_t ucp_init_version(unsigned api_major_version, unsigned api_minor_version,
                              const ucp_params_t *params, const ucp_config_t *config,
                              ucp_context_h *context_p)
{
    ucp_config_t *dfl_config = NULL;
    ucp_context_t *context;
    ucs_status_t status;

    ucp_version_check(api_major_version, api_minor_version);

    if (config == NULL) {
        status = ucp_config_read(NULL, NULL, &dfl_config);
        if (status != UCS_OK) {
            goto err;
        }
        config = dfl_config;
    }

    /* allocate a ucp context */
    context = ucs_calloc(1, sizeof(*context), "ucp context");
    if (context == NULL) {
        status = UCS_ERR_NO_MEMORY;
        goto err_release_dfl_config;
    }

    ucs_list_head_init(&context->cached_key_list);

    status = ucp_fill_config(context, params, config);
    if (status != UCS_OK) {
        goto err_free_ctx;
    }

    /* always init MT lock in context even though it is disabled by user,
     * because we need to use context lock to protect ucp_mem_ and ucp_rkey_
     * routines */
    UCP_THREAD_LOCK_INIT(&context->mt_lock);

    /* fill resources we should use */
    status = ucp_fill_resources(context, config);
    if (status != UCS_OK) {
        goto err_thread_lock_finalize;
    }

    status = ucp_context_gpu_nic_assignment_init(context);
    if (status != UCS_OK) {
        goto err_free_res;
    }

    context->uuid             = ucs_generate_uuid((uintptr_t)context);
    context->next_memh_reg_id = 0;

    if (config->enable_rcache != UCS_NO) {
        status = ucp_mem_rcache_init(context, &config->rcache_config);
        if (status != UCS_OK) {
            if (config->enable_rcache == UCS_YES) {
                ucs_error("could not create UCP registration cache: %s",
                          ucs_status_string(status));
                goto err_cleanup_gpu_nic_assignment;
            } else {
                ucs_diag("could not create UCP registration cache: %s",
                         ucs_status_string(status));
            }
        }
    } else {
        context->rcache = NULL;
        memset(&context->cache_md_map, 0, sizeof(context->cache_md_map));
    }

    if (dfl_config != NULL) {
        ucp_config_release(dfl_config);
    }

    ucp_context_create_vfs(context);

    ucs_debug("created ucp context %s %p [%d mds %d tls] features 0x%" PRIx64
              " tl bitmap " UCT_TL_BITMAP_FMT,
              context->name, context, context->num_mds, context->num_tls,
              context->config.features, UCT_TL_BITMAP_ARG(&context->tl_bitmap));

    *context_p = context;
    return UCS_OK;

err_cleanup_gpu_nic_assignment:
    ucp_context_gpu_nic_assignment_cleanup(context->gpu_nic_assignment);
err_free_res:
    ucp_free_resources(context);
err_thread_lock_finalize:
    UCP_THREAD_LOCK_FINALIZE(&context->mt_lock);
    ucp_free_config(context);
err_free_ctx:
    ucs_free(context);
err_release_dfl_config:
    if (dfl_config != NULL) {
        ucp_config_release(dfl_config);
    }
err:
    return status;
}

void ucp_cleanup(ucp_context_h context)
{
    ucs_vfs_obj_remove(context);
    ucp_mem_rcache_cleanup(context);
    ucp_context_gpu_nic_assignment_cleanup(context->gpu_nic_assignment);
    ucp_free_resources(context);
    ucp_free_config(context);
    UCP_THREAD_LOCK_FINALIZE(&context->mt_lock);
    ucs_free(context);
}

void ucp_dump_payload(ucp_context_h context, char *buffer, size_t max,
                      const void *data, size_t length)
{
    size_t data_size = ucs_global_opts.log_data_size;
    char *p, *endp;
    size_t offset;

    if (data_size == 0) {
        return;
    }

    p    = buffer;
    endp = buffer + max;

    strncat(p, " : ", endp - p);
    p = p + strlen(p);

    offset = 0;
    while ((offset < length) && (offset < data_size) && (p < endp)) {
        snprintf(p, endp - p, "%02x", ((const uint8_t*)data)[offset]);
        p += strlen(p);
        ++offset;
    }
}

void ucp_context_uct_atomic_iface_flags(ucp_context_h context,
                                        ucp_tl_iface_atomic_flags_t *atomic)
{
    if (context->config.features & UCP_FEATURE_AMO32) {
        atomic->atomic32.op_flags  = UCP_ATOMIC_OP_MASK;
        atomic->atomic32.fop_flags = UCP_ATOMIC_FOP_MASK;
    } else {
        atomic->atomic32.op_flags  = 0;
        atomic->atomic32.fop_flags = 0;
    }

    if (context->config.features & UCP_FEATURE_AMO64) {
        atomic->atomic64.op_flags  = UCP_ATOMIC_OP_MASK;
        atomic->atomic64.fop_flags = UCP_ATOMIC_FOP_MASK;
    } else {
        atomic->atomic64.op_flags  = 0;
        atomic->atomic64.fop_flags = 0;
    }
}

ucs_status_t ucp_lib_query(ucp_lib_attr_t *attr)
{
    if (attr->field_mask & UCP_LIB_ATTR_FIELD_MAX_THREAD_LEVEL) {
#if ENABLE_MT
        attr->max_thread_level = UCS_THREAD_MODE_MULTI;
#else
        attr->max_thread_level = UCS_THREAD_MODE_SERIALIZED;
#endif
    }

    return UCS_OK;
}

ucs_status_t ucp_context_query(ucp_context_h context, ucp_context_attr_t *attr)
{
    if (attr->field_mask & UCP_ATTR_FIELD_REQUEST_SIZE) {
        attr->request_size = sizeof(ucp_request_t);
    }

    if (attr->field_mask & UCP_ATTR_FIELD_THREAD_MODE) {
        if (UCP_THREAD_IS_REQUIRED(&context->mt_lock)) {
            attr->thread_mode = UCS_THREAD_MODE_MULTI;
        } else {
            attr->thread_mode = UCS_THREAD_MODE_SINGLE;
        }
    }

    if (attr->field_mask & UCP_ATTR_FIELD_MEMORY_TYPES) {
        attr->memory_types = context->supported_mem_type_mask;
    }

    if (attr->field_mask & UCP_ATTR_FIELD_NAME) {
        ucs_strncpy_safe(attr->name, context->name, UCP_ENTITY_NAME_MAX);
    }

    if (attr->field_mask & UCP_ATTR_FIELD_DEVICE_COUNTER_SIZE) {
        attr->device_counter_size = sizeof(uint64_t);
    }

    return UCS_OK;
}

void ucp_context_print_info(ucp_context_h context, FILE *stream)
{
    ucp_rsc_index_t cmpt_index, md_index, rsc_index;

    fprintf(stream, "#\n");
    fprintf(stream, "# UCP context\n");
    fprintf(stream, "#\n");

    for (cmpt_index = 0; cmpt_index < context->num_cmpts; ++cmpt_index) {
        fprintf(stream, "#     component %-2d :  %s\n",
                cmpt_index, context->tl_cmpts[cmpt_index].attr.name);
    }
    fprintf(stream, "#\n");

    for (md_index = 0; md_index < context->num_mds; ++md_index) {
        fprintf(stream, "#            md %-2d :  component %-2d %s \n",
                md_index, context->tl_mds[md_index].cmpt_index,
                context->tl_mds[md_index].rsc.md_name);
    }

    fprintf(stream, "#\n");

    for (rsc_index = 0; rsc_index < context->num_tls; ++rsc_index) {
        ucp_tl_resource_desc_t *rsc = &context->tl_rscs[rsc_index];
        fprintf(stream,
                "#      resource %-2d :  md %-2d dev %-2d flags "
                "%c- " UCT_TL_RESOURCE_DESC_FMT "\n",
                rsc_index, rsc->md_index, rsc->dev_index,
                (rsc->flags & UCP_TL_RSC_FLAG_AUX) ? 'a' : '-',
                UCT_TL_RESOURCE_DESC_ARG(&rsc->tl_rsc));
    }

    fprintf(stream, "#\n");
}

uct_md_h ucp_context_find_tl_md(ucp_context_h context, const char *md_name)
{
    ucp_rsc_index_t rsc_index;

    for (rsc_index = 0; rsc_index < context->num_mds; ++rsc_index) {
        if (strstr(context->tl_mds[rsc_index].rsc.md_name, md_name)) {
            return context->tl_mds[rsc_index].md;
        }
    }

    return NULL;
}

void ucp_memory_detect_slowpath(ucp_context_h context, const void *address,
                                size_t length, ucs_memory_info_t *mem_info)
{
    uct_md_mem_attr_v2_t mem_attr;
    ucs_status_t status;
    ucp_tl_md_t *tl_md;
    ucp_md_index_t i;

    mem_attr.field_mask = UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE |
                          UCT_MD_MEM_ATTR_V2_FIELD_BASE_ADDRESS |
                          UCT_MD_MEM_ATTR_V2_FIELD_ALLOC_LENGTH |
                          UCT_MD_MEM_ATTR_V2_FIELD_SYS_DEV |
                          UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS;

    for (i = 0; i < context->num_mem_type_detect_mds; ++i) {
        tl_md  = &context->tl_mds[context->mem_type_detect_mds[i]];
        status = uct_md_mem_query_v2(tl_md->md, address, length, &mem_attr);
        if (status != UCS_OK) {
            continue;
        }

        ucs_trace_req("address %p length %zu: md %s detected as type '%s' %s",
                      address, length, tl_md->rsc.md_name,
                      ucs_memory_type_names[mem_attr.mem_type],
                      ucs_topo_sys_device_get_name(mem_attr.sys_dev));
        mem_info->type         = mem_attr.mem_type;
        mem_info->sys_dev      = mem_attr.sys_dev;
        mem_info->base_address = mem_attr.base_address;
        mem_info->alloc_length = mem_attr.alloc_length;
        mem_info->mem_flags    = mem_attr.mem_flags;
        return;
    }

    /* Memory type not detected by any memtype MD - assume it is host memory */
    ucs_trace_req("address %p length %zu: not detected by any md (have: %d), "
                  "assuming host memory",
                  address, length, context->num_mem_type_detect_mds);
    ucs_memory_info_set_host(mem_info);
}

void ucp_context_memaccess_tl_bitmap(ucp_context_h context,
                                     uint64_t mem_type_bitmap,
                                     uint64_t md_reg_flags,
                                     ucp_tl_bitmap_t *tl_bitmap)
{
    uint64_t dmabuf_mem_types = 0;
    const uct_md_attr_v2_t *md_attr;
    ucs_memory_type_t mem_type;
    ucp_rsc_index_t rsc_index;
    ucp_md_index_t md_index;
    uint64_t mem_types;

    ucs_memory_type_for_each(mem_type) {
        if (context->dmabuf_mds[mem_type] != UCP_NULL_RESOURCE) {
            dmabuf_mem_types |= UCS_BIT(mem_type);
        }
    }

    UCS_STATIC_BITMAP_RESET_ALL(tl_bitmap);
    UCP_TL_BITMAP_FOR_EACH_BIT(rsc_index, &context->tl_bitmap) {
        md_index = context->tl_rscs[rsc_index].md_index;
        md_attr  = &context->tl_mds[md_index].attr;
        if (md_attr->flags & md_reg_flags) {
            mem_types = md_attr->reg_mem_types;
            if (md_attr->flags & UCT_MD_FLAG_REG_DMABUF) {
                mem_types |= dmabuf_mem_types;
            }
        } else {
            mem_types = md_attr->access_mem_types;
        }
        if (ucs_test_all_flags(mem_types, mem_type_bitmap)) {
            UCS_STATIC_BITMAP_SET(tl_bitmap, rsc_index);
        }
    }
}

void
ucp_context_dev_tl_bitmap(ucp_context_h context, const char *dev_name,
                          ucp_tl_bitmap_t *tl_bitmap)
{
    ucp_rsc_index_t tl_idx;

    UCS_STATIC_BITMAP_RESET_ALL(tl_bitmap);
    UCP_TL_BITMAP_FOR_EACH_BIT(tl_idx, &context->tl_bitmap) {
        if (strcmp(context->tl_rscs[tl_idx].tl_rsc.dev_name, dev_name)) {
            continue;
        }

        UCS_STATIC_BITMAP_SET(tl_bitmap, tl_idx);
    }
}

void ucp_tl_bitmap_validate(const ucp_tl_bitmap_t *tl_bitmap,
                            const ucp_tl_bitmap_t *tl_bitmap_super)
{
    ucp_tl_bitmap_t b = UCS_STATIC_BITMAP_AND(*tl_bitmap,
                                              UCS_STATIC_BITMAP_NOT(
                                                      *tl_bitmap_super));
    ucs_assert_always(UCS_STATIC_BITMAP_IS_ZERO(b));
}

const char* ucp_context_cm_name(ucp_context_h context, ucp_rsc_index_t cm_idx)
{
    ucs_assert(cm_idx != UCP_NULL_RESOURCE);
    return context->tl_cmpts[context->config.cm_cmpt_idxs[cm_idx]].attr.name;
}

double ucp_tl_iface_latency_with_priority(ucp_context_h context,
                                          const ucs_linear_func_t *latency,
                                          int is_prioritized_ep)
{
    unsigned num_eps = context->config.est_num_eps;

    if (ucp_context_usage_tracker_enabled(context)) {
        if (is_prioritized_ep) {
            /* The number of priority endpoints is limited by
             * max_priority_eps */
            num_eps = ucs_min(num_eps, context->config.ext.max_priority_eps);
        } else if (latency->m > UCP_PROTO_PERF_EPSILON) {
            /* If the transport is not scalable, assume a high number of
             * endpoints */
            num_eps = ucs_max(num_eps, context->config.ext.max_priority_eps *
                                               UCP_CONTEXT_INFINITE_LAT_FACTOR);
        }
    }

    return ucs_linear_func_apply(*latency, num_eps);
}

UCS_F_CTOR void ucp_global_init(void)
{
    UCS_CONFIG_ADD_TABLE(ucp_config_table, &ucs_config_global_list);
    ucp_device_init();
}

UCS_F_DTOR static void ucp_global_cleanup(void)
{
    ucp_device_cleanup();
    UCS_CONFIG_REMOVE_TABLE(ucp_config_table);
}
