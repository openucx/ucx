/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_TYPES_H_
#define UCP_TYPES_H_

#include <ucp/api/ucp.h>
#include <ucs/type/float8.h>
#include <uct/api/uct.h>
#include <ucs/datastruct/static_bitmap.h>
#include <ucs/sys/preprocessor.h>
#include <ucs/sys/math.h>
#include <stdint.h>


/* Typedef by number of bits */
#define UCP_UINT_TYPE(_bits)         typedef UCS_PP_TOKENPASTE3(uint, _bits, _t)


#define UCP_WORKER_ADDRESS_NAME_MAX  32 /* Worker address name for debugging */
#define UCP_MIN_BCOPY                64 /* Minimal size for bcopy */
#define UCP_FEATURE_AMO              (UCP_FEATURE_AMO32|UCP_FEATURE_AMO64)


/* Resources */
#define UCP_MAX_RESOURCES            255
#define UCP_NULL_RESOURCE            ((ucp_rsc_index_t)-1)
typedef uint8_t                      ucp_rsc_index_t;


/* MDs */
#define UCP_MD_INDEX_BITS            64  /* How many bits are in MD index */
typedef ucp_rsc_index_t              ucp_md_index_t;
#define UCP_MAX_MDS                  ((UCP_MD_INDEX_BITS < UCP_MAX_RESOURCES) ? \
                                      UCP_MD_INDEX_BITS : UCP_MAX_RESOURCES)
UCP_UINT_TYPE(UCP_MD_INDEX_BITS)     ucp_md_map_t;


/* Lanes */
#define UCP_MAX_LANES_LEGACY         16
#define UCP_MAX_LANES                64
#define UCP_MAX_FAST_PATH_LANES      5
#define UCP_MAX_FAST_PATH_LANES_MASK UCS_MASK(UCP_MAX_FAST_PATH_LANES)

#define UCP_NULL_LANE                ((ucp_lane_index_t)-1)
typedef uint8_t                      ucp_lane_index_t;
UCP_UINT_TYPE(UCP_MAX_LANES)         ucp_lane_map_t;


/* System devices */
#define UCP_MAX_SYS_DEVICES          64
UCP_UINT_TYPE(UCP_MAX_SYS_DEVICES)   ucp_sys_dev_map_t;


/* Worker configuration index for endpoint and rkey */
typedef uint16_t                     ucp_worker_cfg_index_t;
#define UCP_WORKER_MAX_EP_CONFIG     UINT8_MAX
#define UCP_WORKER_MAX_RKEY_CONFIG   UINT16_MAX
#define UCP_WORKER_CFG_INDEX_NULL    UINT16_MAX


/* Forward declarations */
typedef struct ucp_request            ucp_request_t;
typedef struct ucp_recv_desc          ucp_recv_desc_t;
typedef struct ucp_address_iface_attr ucp_address_iface_attr_t;
typedef struct ucp_address_entry      ucp_address_entry_t;
typedef struct ucp_unpacked_address   ucp_unpacked_address_t;
typedef struct ucp_wireup_ep          ucp_wireup_ep_t;
typedef struct ucp_request_send_proto ucp_request_send_proto_t;
typedef struct ucp_worker_iface       ucp_worker_iface_t;
typedef struct ucp_worker_cm          ucp_worker_cm_t;
typedef struct ucp_amo_proto          ucp_amo_proto_t;
typedef struct ucp_ep_config          ucp_ep_config_t;
typedef struct ucp_ep_config_key      ucp_ep_config_key_t;
typedef struct ucp_rkey_config_key    ucp_rkey_config_key_t;
typedef struct ucp_proto              ucp_proto_t;
typedef struct ucp_mem_desc           ucp_mem_desc_t;
typedef struct ucp_gpu_nic_assignment ucp_gpu_nic_assignment_t;
typedef struct ucp_memory_info        ucp_memory_info_t;


/**
 * UCP TL bitmap
 *
 * Bitmap type for representing which TL resources are in use.
 */
typedef ucs_static_bitmap_s(UCP_MAX_RESOURCES) ucp_tl_bitmap_t;


/**
 * Max possible value of TL bitmap (all valid resource index bits are 1)
 */
extern const ucp_tl_bitmap_t ucp_tl_bitmap_max;


/**
 * Min possible value of TL bitmap (all bits are 0)
 */
extern const ucp_tl_bitmap_t ucp_tl_bitmap_min;


#define UCT_TL_BITMAP_FMT "0x%lx 0x%lx 0x%lx 0x%lx"
#define UCT_TL_BITMAP_ARG(_bitmap) \
    (_bitmap)->bits[0], (_bitmap)->bits[1], (_bitmap)->bits[2], \
            (_bitmap)->bits[3]


/**
 * Perform bitwise AND on a TL bitmap and a negation of a bitmap and return the result
 *
 * @param _bitmap1 First operand
 * @param _bitmap2 Second operand
 *
 * @return A new bitmap, which is the logical AND NOT of the operands
 */
#define UCP_TL_BITMAP_AND_NOT(_bitmap1, _bitmap2) \
    UCS_STATIC_BITMAP_AND(_bitmap1, UCS_STATIC_BITMAP_NOT(_bitmap2))


/**
 * Find the first set bit of a TL bitmap, starting from a given index.
 *
 * Bits from UCP_MAX_RESOURCES and up exist only because the bitmap is rounded
 * up to whole words, so the search stops at UCP_MAX_RESOURCES. This keeps the
 * result within ucp_rsc_index_t.
 *
 * @param tl_bitmap    Search this TL bitmap.
 * @param start_index  First bit index to check.
 *
 * @return Index of the first set bit, or UCP_MAX_RESOURCES if none is set.
 */
static UCS_F_ALWAYS_INLINE ucp_rsc_index_t
ucp_tl_bitmap_ffs(const ucp_tl_bitmap_t *tl_bitmap, size_t start_index)
{
    /* UCP_NULL_RESOURCE must not be a valid resource index */
    UCS_STATIC_ASSERT(UCP_NULL_RESOURCE >= UCP_MAX_RESOURCES);

    return (ucp_rsc_index_t)
            ucs_min(ucs_bitmap_bits_ffs(UCS_STATIC_BITMAP_BITS_CARGS(tl_bitmap),
                                        start_index),
                    (size_t)UCP_MAX_RESOURCES);
}


/**
 * Iterate over the set bits of a TL bitmap.
 *
 * @param _rsc_index  Resource index (ucp_rsc_index_t) of the current bit.
 * @param _tl_bitmap  Pointer to the TL bitmap to iterate over.
 */
#define UCP_TL_BITMAP_FOR_EACH_BIT(_rsc_index, _tl_bitmap) \
    for ((_rsc_index) = ucp_tl_bitmap_ffs(_tl_bitmap, 0); \
         (_rsc_index) < UCP_MAX_RESOURCES; \
         (_rsc_index) = ucp_tl_bitmap_ffs(_tl_bitmap, (_rsc_index) + 1))


#define UCS_FP8_MIN_BW  (512 * UCS_MBYTE)
#define UCS_FP8_MAX_BW  (4 * UCS_TBYTE)
#define UCS_FP8_MIN_LAT UCS_BIT(4)
#define UCS_FP8_MAX_LAT UCS_BIT(17)
#define UCS_FP8_MIN_OVH UCS_BIT(0)
#define UCS_FP8_MAX_OVH UCS_BIT(12)

/* Pack bandwidth as bytes/second, range: 512 MB/s to 4 TB/s */
UCS_FP8_DECLARE_TYPE(BANDWIDTH, UCS_FP8_MIN_BW, UCS_FP8_MAX_BW)


/* Pack latency as nanoseconds, range: 16 nsec to 131 usec */
UCS_FP8_DECLARE_TYPE(LATENCY, UCS_FP8_MIN_LAT, UCS_FP8_MAX_LAT)


/* Pack overhead as nanoseconds, range: 1 nsec to 4 usec */
UCS_FP8_DECLARE_TYPE(OVERHEAD, UCS_FP8_MIN_OVH, UCS_FP8_MAX_OVH)


/**
 * Operation for which protocol is selected
 */
typedef enum {
    UCP_OP_ID_TAG_SEND,
    UCP_OP_ID_TAG_SEND_SYNC,
    UCP_OP_ID_AM_SEND,
    UCP_OP_ID_AM_SEND_REPLY,
    UCP_OP_ID_STREAM_SEND,
    UCP_OP_ID_PUT,
    UCP_OP_ID_GET,
    UCP_OP_ID_AMO_POST,
    UCP_OP_ID_AMO_FETCH,
    UCP_OP_ID_AMO_CSWAP,
    UCP_OP_ID_API_LAST,

    /* Internal rendezvous operations */
    UCP_OP_ID_RNDV_FIRST = UCP_OP_ID_API_LAST,
    UCP_OP_ID_RNDV_SEND  = UCP_OP_ID_RNDV_FIRST,
    UCP_OP_ID_RNDV_RECV,
    UCP_OP_ID_RNDV_RECV_DROP,
    UCP_OP_ID_RNDV_LAST,

    /* Internal key for the single repost protocol instance. */
    UCP_OP_ID_REPOST,

    UCP_OP_ID_LAST
} ucp_operation_id_t;


/**
 * Active message codes
 */
typedef enum {
    UCP_AM_ID_FIRST             =  1, /* First valid AM ID */
    UCP_AM_ID_WIREUP            =  UCP_AM_ID_FIRST, /* Connection establishment */

    UCP_AM_ID_EAGER_ONLY        =  2, /* Single packet eager TAG */
    UCP_AM_ID_EAGER_FIRST       =  3, /* First eager fragment */
    UCP_AM_ID_EAGER_MIDDLE      =  4, /* Middle eager fragment */

    UCP_AM_ID_EAGER_SYNC_ONLY   =  6, /* Single packet eager-sync */
    UCP_AM_ID_EAGER_SYNC_FIRST  =  7, /* First eager-sync fragment */
    UCP_AM_ID_EAGER_SYNC_ACK    =  8, /* Eager-sync acknowledge */

    UCP_AM_ID_RNDV_RTS          =  9, /* Ready-to-Send to init rendezvous */
    UCP_AM_ID_RNDV_ATS          =  10, /* Ack-to-Send after finishing a get operation */
    UCP_AM_ID_RNDV_RTR          =  11, /* Ready-to-Receive rendezvous for a receiver
                                          with a generic datatype */
    UCP_AM_ID_RNDV_DATA         =  12, /* Rndv data fragments when using software
                                          rndv (bcopy) */
    UCP_AM_ID_OFFLOAD_SYNC_ACK  =  14, /* Eager sync ack for tag offload proto */

    UCP_AM_ID_STREAM_DATA       =  15, /* Eager STREAM packet */

    UCP_AM_ID_RNDV_ATP          =  16, /* Ack-to-put complete after finishing a put_zcopy */

    UCP_AM_ID_PUT               =  17, /* Remote memory write */
    UCP_AM_ID_GET_REQ           =  18, /* Remote memory read request */
    UCP_AM_ID_GET_REP           =  19, /* Remote memory read reply */
    UCP_AM_ID_ATOMIC_REQ        =  20, /* Remote memory atomic request */
    UCP_AM_ID_ATOMIC_REP        =  21, /* Remote memory atomic reply */
    UCP_AM_ID_CMPL              =  22, /* Remote memory operation completion */
    UCP_AM_ID_AM_SINGLE         =  23, /* Single fragment user defined AM */
    UCP_AM_ID_AM_FIRST          =  24, /* First fragment of user defined AM */
    UCP_AM_ID_AM_MIDDLE         =  25, /* Middle or last fragment of user
                                          defined AM */
    UCP_AM_ID_AM_SINGLE_REPLY   =  26, /* Single fragment user defined AM
                                          carrying remote ep for reply */
    UCP_AM_ID_AM_FIRST_PSN      =  27, /* First fragment user defined AM
                                          carrying remote ep and PSN for
                                          tracking */
    UCP_AM_ID_AM_MIDDLE_PSN     =  28,
    UCP_AM_ID_LAST
} ucp_am_id_t;


/**
 * Atomic operations mode.
 */
typedef enum {
    UCP_ATOMIC_MODE_CPU,     /* Use CPU-based atomics */
    UCP_ATOMIC_MODE_DEVICE,  /* Use device-based atomics */
    UCP_ATOMIC_MODE_GUESS,   /* If all transports support CPU AMOs only (no DEVICE),
                              * the CPU is selected, otherwise DEVICE is selected */
    UCP_ATOMIC_MODE_LAST
} ucp_atomic_mode_t;


/**
 * Fence mode.
 */
typedef enum {
    UCP_FENCE_MODE_WEAK,     /* Use weak fence mode */
    UCP_FENCE_MODE_STRONG,   /* Use strong fence mode */
    UCP_FENCE_MODE_AUTO,     /* Automatically detect fence mode */
    UCP_FENCE_MODE_EP_BASED, /* Use EP-based fence mode */
    UCP_FENCE_MODE_LAST
} ucp_fence_mode_t;


/**
 * Active-message lane mode.
 */
typedef enum {
    UCP_AM_LANE_MODE_AUTO,      /* Separate based on transport capabilities */
    UCP_AM_LANE_MODE_DEDICATED, /* Always separate from high-bandwidth RMA */
    UCP_AM_LANE_MODE_LAST
} ucp_am_lane_mode_t;


/**
 * Failover method for UCP_ERR_HANDLING_MODE_FAILOVER endpoints.
 */
typedef enum {
    UCP_FAILOVER_MODE_AUTO,  /* Automatic recovery protocol selection */
    UCP_FAILOVER_MODE_SW,    /* Force software PSN recovery */
    UCP_FAILOVER_MODE_TOKEN, /* Token based failover and recovery;
                              * disable unsupported transports */
    UCP_FAILOVER_MODE_LAST
} ucp_failover_mode_t;


/**
 * GPU-to-NIC assignment mode.
 */
typedef enum {
    /** Use flip on hardware with a known GPU-NIC topology, otherwise off */
    UCP_GPU_NIC_ASSIGNMENT_MODE_AUTO,

    /** Do not assign NICs to GPUs, select lanes from all NICs */
    UCP_GPU_NIC_ASSIGNMENT_MODE_OFF,

    /**
     * Assign each NIC, with all of its ports, going forward and then backward
     * across the N GPUs of the group.
     * The group's NICs are assigned to the following GPU indices in order:
     * 0, 1, ..., N-1, N-1, ..., 1, 0, 0, 1, ...
     * This targets architectures where only some of the NICs share a PCIe
     * switch with a local SSD, so that each GPU gets NICs both with and without
     * direct SSD access.
     */
    UCP_GPU_NIC_ASSIGNMENT_MODE_FLIP,

    /**
     * Assign each NIC, with all of its ports, to the N GPUs of the group
     * repeatedly in ascending order.
     * The group's NICs are assigned to the following GPU indices in order:
     * 0, 1, ..., N-1, 0, 1, ..., N-1, 0, 1, ...
     */
    UCP_GPU_NIC_ASSIGNMENT_MODE_ROUND_ROBIN,

    /** Assign every NIC, with all of its ports, to every GPU in the group */
    UCP_GPU_NIC_ASSIGNMENT_MODE_SHARED,

    UCP_GPU_NIC_ASSIGNMENT_MODE_LAST
} ucp_gpu_nic_assignment_mode_t;


/**
 * Communication scheme in RNDV protocol.
 */
typedef enum {
    UCP_RNDV_MODE_AUTO, /* Runtime automatically chooses optimal scheme to use */
    UCP_RNDV_MODE_GET_ZCOPY, /* Use get_zcopy scheme in RNDV protocol */
    UCP_RNDV_MODE_PUT_ZCOPY, /* Use put_zcopy scheme in RNDV protocol */
    UCP_RNDV_MODE_GET_PIPELINE, /* Use pipelined get_zcopy scheme in RNDV protocol */
    UCP_RNDV_MODE_PUT_PIPELINE, /* Use pipelined put_zcopy scheme in RNDV protocol */
    UCP_RNDV_MODE_AM, /* Use active-messages based RNDV protocol */
    UCP_RNDV_MODE_RKEY_PTR, /* Use rkey_ptr in RNDV protocol */
    UCP_RNDV_MODE_LAST
} ucp_rndv_mode_t;


/*
 * Rotation of the start lane between multi-lane RMA requests.
 */
typedef enum {
    UCP_RMA_LANE_ROTATION_NO,   /* Start every request on the first lane */
    UCP_RMA_LANE_ROTATION_YES,  /* Rotate all requests */
    UCP_RMA_LANE_ROTATION_GPU,  /* Rotate requests which write GPU memory */
    UCP_RMA_LANE_ROTATION_AUTO, /* Rotate unless writing host memory over lanes
                                   of more than one device */
    UCP_RMA_LANE_ROTATION_LAST
} ucp_rma_lane_rotation_t;


/* Versions enumeration used for various UCP objects (e.g. ucp worker address,
 * sockaddr data structure, etc).
 */
typedef enum {
    UCP_OBJECT_VERSION_V1,
    UCP_OBJECT_VERSION_V2,
    UCP_OBJECT_VERSION_LAST
} ucp_object_version_t;


/* The dst_version of a peer which does not pack its release version */
#define UCP_VERSION_LEGACY 0


/*
 * Peer release versions (dst_version), ordered by version. A feature below is
 * used with a peer only if dst_version of the peer is at least the given one,
 * so peers of older releases keep working. The release version is packed in
 * 4 bits, so dst_version of a peer more than 7 releases older can be wrong,
 * see ucp_address_unpack_release_version().
 */
enum {
    /* The lane bandwidth includes the local distance */
    UCP_MIN_DST_VERSION_WIREUP_BW_DISTANCE        = 17,
    /* The AM lane is separated from the RMA BW lanes */
    UCP_MIN_DST_VERSION_WIREUP_SEPARATE_AM_LANE   = 17,
    /* Up to UCP_MAX_LANES lanes instead of UCP_MAX_LANES_LEGACY */
    UCP_MIN_DST_VERSION_WIREUP_MAX_LANES          = 18,
    /* No legacy bits in the MD index field of a v1 worker address */
    UCP_MIN_DST_VERSION_ADDRESS_MD_INDEX          = 19,
    /* UCX_CONNECT_ALL_TO_ALL connects all local and remote device pairs */
    UCP_MIN_DST_VERSION_WIREUP_CONNECT_ALL_TO_ALL = 19,
    /* A non-empty remote key always packs the system device */
    UCP_MIN_DST_VERSION_RKEY_SYS_DEV              = 20,
    /* The PSN protocol of multi-fragment AM */
    UCP_MIN_DST_VERSION_AM_PSN                    = 21,
    /* The endpoint recovery */
    UCP_MIN_DST_VERSION_EP_RECOVERY               = 22,
    /* The rendezvous protocols of RMA operations */
    UCP_MIN_DST_VERSION_PROTO_RMA_RNDV            = 22,
    /* The token trailer of the LANES_ADDR messages */
    UCP_MIN_DST_VERSION_WIREUP_ADDR_TOKEN         = 24,
    /* The slow BW lanes are skipped during the pairwise selection */
    UCP_MIN_DST_VERSION_WIREUP_SKIP_SLOW_LANES    = 24
};


/**
 * Active message tracer.
 */
typedef void (*ucp_am_tracer_t)(ucp_worker_h worker, uct_am_trace_type_t type,
                                uint8_t id, const void *data, size_t length,
                                char *buffer, size_t max);


/**
 * Internal callback for UCP requests
 */
typedef void (*ucp_request_callback_t)(ucp_request_t *req);


#endif
