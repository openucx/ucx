/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */


#ifndef UCP_WORKER_H_
#define UCP_WORKER_H_

#include "ucp_ep.h"
#include "ucp_context.h"
#include "ucp_thread.h"
#include "ucp_rkey.h"

#include <ucp/core/ucp_am.h>
#include <ucp/tag/tag_match.h>
#include <ucs/datastruct/mpool.h>
#include <ucs/datastruct/mpool_set.h>
#include <ucs/datastruct/queue_types.h>
#include <ucs/datastruct/strided_alloc.h>
#include <ucs/datastruct/conn_match.h>
#include <ucs/datastruct/ptr_map.h>
#include <ucs/datastruct/usage_tracker.h>
#include <ucs/arch/bitops.h>

#include <ucs/datastruct/array.h>


/* The size of the private buffer in UCT descriptor headroom, which UCP may
 * use for its own needs. This size does not include ucp_recv_desc_t length,
 * because it is common for all cases and protocols (TAG, STREAM). */
#define UCP_WORKER_HEADROOM_PRIV_SIZE 32


#define UCP_WORKER_HEADROOM_SIZE \
    (sizeof(ucp_recv_desc_t) + UCP_WORKER_HEADROOM_PRIV_SIZE)


#define UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED(_worker) \
    ucs_assert(ucs_async_is_blocked(&(_worker)->async))


#if ENABLE_MT

#define UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(_worker) \
    do { \
        if ((_worker)->flags & UCP_WORKER_FLAG_THREAD_MULTI) { \
            UCS_ASYNC_BLOCK(&(_worker)->async); \
        } else if (!((_worker)->flags & UCP_WORKER_FLAG_THREAD_SERIALIZED)) { \
            ucs_assert(ucs_async_check_owner_thread(&(_worker)->async)); \
        } \
    } while (0)


#define UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(_worker) \
    do { \
        if ((_worker)->flags & UCP_WORKER_FLAG_THREAD_MULTI) { \
            UCS_ASYNC_UNBLOCK(&(_worker)->async); \
        } \
    } while (0)


#define UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED_CONDITIONAL(_worker) \
    do { \
        if ((_worker)->flags & UCP_WORKER_FLAG_THREAD_MULTI) { \
            UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED(_worker); \
        } \
    } while (0)

#else

#define UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(_worker)
#define UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(_worker)
#define UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED_CONDITIONAL(_worker)

#endif


/**
 * UCP worker flags
 */
enum {
    /** Internal worker flags start from this bit index, to co-exist with user
     * flags specified when worker is created */
    UCP_WORKER_INTERNAL_FLAGS_SHIFT = 32,

    /** The worker can be accessed from multiple threads at the same time, so
        locking is required */
    UCP_WORKER_FLAG_THREAD_MULTI =
            UCS_BIT(UCP_WORKER_INTERNAL_FLAGS_SHIFT + 0),

    /** The worker can be accessed from multiple threads, but only by one thread
        at a time, so locking is not required, but IO flush may be required.
        This flag is mutually exclusive with UCP_WORKER_FLAG_THREAD_MULTI. */
    UCP_WORKER_FLAG_THREAD_SERIALIZED =
            UCS_BIT(UCP_WORKER_INTERNAL_FLAGS_SHIFT + 1),

    /** Events are edge-triggered */
    UCP_WORKER_FLAG_EDGE_TRIGGERED =
            UCS_BIT(UCP_WORKER_INTERNAL_FLAGS_SHIFT + 2),

    /** Worker event fd is external */
    UCP_WORKER_FLAG_EXTERNAL_EVENT_FD =
            UCS_BIT(UCP_WORKER_INTERNAL_FLAGS_SHIFT + 3),

    /** Indicates that AM mpool was initialized on this worker */
    UCP_WORKER_FLAG_AM_MPOOL_INITIALIZED =
            UCS_BIT(UCP_WORKER_INTERNAL_FLAGS_SHIFT + 4),

    /** Indicates that UCT EP discarding was disabled on this worker */
    UCP_WORKER_FLAG_DISCARD_DISABLED =
            UCS_BIT(UCP_WORKER_INTERNAL_FLAGS_SHIFT + 5)
};


/**
 * UCP iface flags
 */
enum {
    UCP_WORKER_IFACE_FLAG_OFFLOAD_ACTIVATED = UCS_BIT(0), /**< UCP iface receives tag
                                                               offload messages */
    UCP_WORKER_IFACE_FLAG_ON_ARM_LIST       = UCS_BIT(1), /**< UCP iface is an element
                                                               of arm_ifaces list, so
                                                               it needs to be armed
                                                               in ucp_worker_arm(). */
    UCP_WORKER_IFACE_FLAG_ACTIVATE_ARM_BUSY = UCS_BIT(2), /**< When tried to arm the interface
                                                               for activation events, the interface
                                                               is already busy, so need to keep
                                                               checking events for it in the
                                                               main progress loop. */
    UCP_WORKER_IFACE_FLAG_UNUSED            = UCS_BIT(3), /**< There is another UCP iface
                                                               with the same caps, but
                                                               with better performance */
    UCP_WORKER_IFACE_FLAG_PATH_BW_PENDING   = UCS_BIT(4)  /**< Path bandwidth of the
                                                               endpoints is to be
                                                               sampled */
};


/**
 * UCP worker statistics counters
 */
enum {
    /* Total number of received eager messages */
    UCP_WORKER_STAT_TAG_RX_EAGER_MSG,
    UCP_WORKER_STAT_TAG_RX_EAGER_SYNC_MSG,

    /* Total number of  received eager chunks (every message
     * can be split into a bunch of chunks). It is possible that
     * some chunks  of the message arrived unexpectedly and then
     * receive had been posted and the rest arrived expectedly */
    UCP_WORKER_STAT_TAG_RX_EAGER_CHUNK_EXP,
    UCP_WORKER_STAT_TAG_RX_EAGER_CHUNK_UNEXP,

    UCP_WORKER_STAT_RNDV_RX_EXP,
    UCP_WORKER_STAT_RNDV_RX_UNEXP,

    UCP_WORKER_STAT_RNDV_PUT_ZCOPY,
    UCP_WORKER_STAT_RNDV_PUT_MTYPE_ZCOPY,
    UCP_WORKER_STAT_RNDV_GET_ZCOPY,
    UCP_WORKER_STAT_RNDV_RTR,
    UCP_WORKER_STAT_RNDV_RTR_MTYPE,
    UCP_WORKER_STAT_RNDV_RKEY_PTR,
    UCP_WORKER_STAT_RNDV_MTYPE_FC_THROTTLED,

    UCP_WORKER_STAT_LAST
};


/**
 * UCP worker tag offload statistics counters
 */
enum {
    UCP_WORKER_STAT_TAG_OFFLOAD_POSTED,
    UCP_WORKER_STAT_TAG_OFFLOAD_MATCHED,
    UCP_WORKER_STAT_TAG_OFFLOAD_MATCHED_SW_RNDV,
    UCP_WORKER_STAT_TAG_OFFLOAD_CANCELED,
    UCP_WORKER_STAT_TAG_OFFLOAD_BLOCK_TAG_EXCEED,
    UCP_WORKER_STAT_TAG_OFFLOAD_BLOCK_NON_CONTIG,
    UCP_WORKER_STAT_TAG_OFFLOAD_BLOCK_WILDCARD,
    UCP_WORKER_STAT_TAG_OFFLOAD_BLOCK_SW_PEND,
    UCP_WORKER_STAT_TAG_OFFLOAD_BLOCK_NO_IFACE,
    UCP_WORKER_STAT_TAG_OFFLOAD_BLOCK_MEM_REG,
    UCP_WORKER_STAT_TAG_OFFLOAD_RX_UNEXP_EGR,
    UCP_WORKER_STAT_TAG_OFFLOAD_RX_UNEXP_RNDV,
    UCP_WORKER_STAT_TAG_OFFLOAD_RX_UNEXP_SW_RNDV,
    UCP_WORKER_STAT_TAG_OFFLOAD_LAST
};


#define UCP_WORKER_STAT_EAGER_MSG(_worker, _flags) \
    UCS_STATS_UPDATE_COUNTER((_worker)->stats, \
                             ((_flags) & UCP_RECV_DESC_FLAG_EAGER_SYNC) ? \
                             UCP_WORKER_STAT_TAG_RX_EAGER_SYNC_MSG : \
                             UCP_WORKER_STAT_TAG_RX_EAGER_MSG, 1);

#define UCP_WORKER_STAT_EAGER_CHUNK(_worker, _is_exp) \
    UCS_STATS_UPDATE_COUNTER((_worker)->stats, \
                             UCP_WORKER_STAT_TAG_RX_EAGER_CHUNK_##_is_exp, 1);

#define UCP_WORKER_STAT_RNDV(_worker, _is_exp, _value) \
    UCS_STATS_UPDATE_COUNTER((_worker)->stats, UCP_WORKER_STAT_RNDV_##_is_exp, \
                             _value);

#define UCP_WORKER_STAT_TAG_OFFLOAD(_worker, _name) \
    UCS_STATS_UPDATE_COUNTER((_worker)->tm_offload_stats, \
                             UCP_WORKER_STAT_TAG_OFFLOAD_##_name, 1);

#define ucp_worker_mpool_get(_mp) \
    ({ \
        ucp_mem_desc_t *_rdesc = ucs_mpool_get_inline(_mp); \
        if (_rdesc != NULL) { \
            VALGRIND_MAKE_MEM_DEFINED(_rdesc, sizeof(*_rdesc)); \
        } \
        _rdesc; \
    })


/* Hash map to find rkey config index by rkey config key, for fast rkey unpack */
KHASH_TYPE(ucp_worker_rkey_config, ucp_rkey_config_key_t, ucp_worker_cfg_index_t);
typedef khash_t(ucp_worker_rkey_config) ucp_worker_rkey_config_hash_t;


/* Hash map of UCT EPs that are being discarded on UCP Worker */
KHASH_TYPE(ucp_worker_discard_uct_ep_hash, uct_ep_h, ucp_request_t*);
typedef khash_t(ucp_worker_discard_uct_ep_hash) ucp_worker_discard_uct_ep_hash_t;


/* Bandwidth of a lane whose path is not degraded */
#define UCP_EP_PATH_BW_INVALID (-1.0)


/* Operations with separate path bandwidth samples */
typedef enum {
    UCP_EP_PATH_BW_OP_PUT,
    UCP_EP_PATH_BW_OP_GET,
    UCP_EP_PATH_BW_OP_LAST
} ucp_ep_path_bw_op_t;


/* Path samples of one configuration and set of lanes of an endpoint,
 * allocated for endpoints on interfaces which report path events. */
typedef struct {
    ucp_worker_cfg_index_t cfg_index;       /* Configuration of the samples */
    uint32_t               lane_generation; /* Lanes of the samples */
    /* Lane bandwidth of each operation below the path estimate, or
     * UCP_EP_PATH_BW_INVALID if the path is not degraded */
    double                 bandwidth[][UCP_EP_PATH_BW_OP_LAST];
} ucp_ep_path_bw_t;


KHASH_TYPE(ucp_worker_ep_path_bw, ucp_ep_h, ucp_ep_path_bw_t*);


/**
 * Rendezvous fragment pools of a memory type and device. RTR requests use
 * only the shared pool, while PUT/GET requests use the reserved pool first.
 * This keeps fragments for PUT/GET: an RTR fragment is released only when
 * the peer's data arrives, and the peer needs a fragment of its own to send
 * it, so RTR fragments on both peers could otherwise wait for each other.
 */
typedef enum {
    UCP_WORKER_RNDV_FRAG_POOL_SHARED,
    UCP_WORKER_RNDV_FRAG_POOL_RESERVED
} ucp_worker_rndv_frag_pool_t;


typedef struct ucp_worker_mpool_key {
    ucs_memory_type_t mem_type;  /* memory type of the buffer pool */
    ucs_sys_device_t  sys_dev;   /* identifier for the device,
                                    UINT_MAX for default device */
    uint8_t           pool;      /* UCP_WORKER_RNDV_FRAG_POOL_* */
} ucp_worker_mpool_key_t;


/* Hash map to find mpool by mpool key */
/* Pools are allocated separately, since fragments point to their pool and the
 * hash table moves its values when it grows */
KHASH_TYPE(ucp_worker_mpool_hash, ucp_worker_mpool_key_t, ucs_mpool_t*);
typedef khash_t(ucp_worker_mpool_hash) ucp_worker_mpool_hash_t;


typedef struct {
    ucp_ep_h         ep;
    ucs_sys_device_t sys_dev;
} ucp_worker_remote_flush_key_t;


/**
 * Remote memory to be used for device targeted remote flushing.
 */
typedef struct {
    uct_rkey_t uct_rkey;
    uct_ep_t   *uct_ep;
    uint64_t   address;
} ucp_mem_area_t;


/* Hash map to find what remote devices ep needs to flush */
KHASH_TYPE(ucp_worker_remote_flush, ucp_worker_remote_flush_key_t,
           ucp_mem_area_t);


/* EP configurations storage */
UCS_ARRAY_DECLARE_TYPE(ucp_ep_config_arr_t, unsigned, ucp_ep_config_t);


/**
 * UCP worker iface, which encapsulates UCT iface, its attributes and
 * some auxiliary info needed for tag matching offloads.
 */
struct ucp_worker_iface {
    uct_iface_h                   iface;         /* UCT interface */
    uct_iface_attr_t              attr;          /* UCT interface attributes */
    uct_iface_attr_v2_t           attr_v2;       /* UCT interface v2 attributes */
    ucp_worker_h                  worker;        /* The parent worker */
    ucs_list_link_t               arm_list;      /* Element in arm_ifaces list */
    ucp_rsc_index_t               rsc_index;     /* Resource index */
    ucs_sys_dev_distance_t        distance;      /* Distance from given MD */
    int                           event_fd;      /* Event FD, or -1 if undefined */
    unsigned                      activate_count;/* How many times this iface has
                                                    been activated */
    int                           check_events_id;/* Callback id for check_events */
    unsigned                      proxy_recv_count;/* Counts active messages on proxy handler */
    unsigned                      post_count;    /* Counts uncompleted requests which are
                                                    offloaded to the transport */
    uint8_t                       flags;         /* Interface flags */
    uint8_t                       port_speed;    /* Quantized port speed */
};


/**
 * UCP worker CM, which encapsulates UCT CM and its auxiliary info.
 */
struct ucp_worker_cm {
    uct_cm_h                      cm;            /* UCT CM handle */
    uct_cm_attr_t                 attr;          /* UCT CM attributes */
    ucp_rsc_index_t               cmpt_idx;      /* Index of corresponding
                                                    component */
};


UCS_PTR_MAP_TYPE(ep, 1);
UCS_PTR_MAP_TYPE(request, 0);

/* rkey configuration storage */
UCS_ARRAY_DECLARE_TYPE(ucp_rkey_config_arr_t, unsigned, ucp_rkey_config_t*);


/**
 * Rendezvous mtype flow-control operation types.
 * Used as indices into the per-worker pending queue array.
 * PUT and GET share the high-priority queue; RTR uses the low-priority queue.
 */
enum {
    UCP_WORKER_RNDV_FC_OP_PUT  = 0,                          /* GET/PUT (hi prio) */
    UCP_WORKER_RNDV_FC_OP_GET  = UCP_WORKER_RNDV_FC_OP_PUT,  /* Same as PUT */
    UCP_WORKER_RNDV_FC_OP_RTR  = 1,                          /* RTR (lo prio) */
    UCP_WORKER_RNDV_FC_OP_LAST = 2
};


/* The send pipelines of a worker wait if this number of copies to cuda
 * fragments is in progress. The copies have to keep the GPU busy until the next
 * progress: 64 copies of 4 MB take about 0.5 ms on GB200. */
#define UCP_WORKER_RNDV_PPLN_MAX_COPIES 64


/**
 * UCP worker (thread context).
 */
typedef struct ucp_worker {
    uint64_t                         flags;               /* Worker flags */
    ucs_async_context_t              async;               /* Async context for this worker */
    ucp_context_h                    context;             /* Back-reference to UCP context */
    uint64_t                         uuid;                /* Unique ID for wireup */
    uint64_t                         client_id;           /* Worker client id for wireup */
    uct_worker_h                     uct;                 /* UCT worker handle */
    ucs_mpool_t                      req_mp;              /* Memory pool for requests */
    ucs_mpool_t                      rkey_mp;             /* Pool for small memory keys */
    ucp_tl_bitmap_t                  atomic_tls;          /* Which resources can be used for atomics */

    int                              inprogress;
    /* Worker name for tracing and analysis */
    char                             name[UCP_ENTITY_NAME_MAX];
    /* Worker address name composed of host name and process id */
    char                             address_name[UCP_WORKER_ADDRESS_NAME_MAX];

    unsigned                         flush_ops_count;     /* Number of pending operations */
    uint64_t                         fence_seq;           /* Sequence number of
                                                             the last fence */

    int                              event_fd;            /* Allocated (on-demand) event fd for wakeup */
    ucs_sys_event_set_t              *event_set;          /* Allocated UCS event set for wakeup */
    int                              eventfd;             /* Event fd to support signal() calls */
    unsigned                         uct_events;          /* UCT arm events */
    ucs_list_link_t                  arm_ifaces;          /* List of interfaces to arm */
    int                              arm_block_count;     /* If >0, ucp_worker_arm() should return UCS_ERR_BUSY */

    void                             *user_data;          /* User-defined data */
    ucs_strided_alloc_t              ep_alloc;            /* Endpoint allocator */
    ucs_list_link_t                  stream_ready_eps;    /* List of EPs with received stream data */
    unsigned                         num_all_eps;         /* Number of all endpoints (except internal
                                                           * endpoints) */
    ucs_list_link_t                  all_eps;             /* List of all endpoints (except internal
                                                           * endpoints) */
    ucs_list_link_t                  internal_eps;        /* List of internal endpoints */
    ucs_conn_match_ctx_t             conn_match_ctx;      /* Endpoint-to-endpoint matching context */
    ucp_worker_iface_t               **ifaces;            /* Array of pointers to interfaces,
                                                             one for each resource */
    unsigned                         num_ifaces;          /* Number of elements in ifaces array  */
    unsigned                         num_active_ifaces;   /* Number of activated ifaces  */
    ucp_tl_bitmap_t                  scalable_tl_bitmap;  /* Map of scalable tl resources */
    ucp_worker_cm_t                  *cms;                /* Array of CMs, one for each component */
    ucs_mpool_set_t                  am_mps;              /* Memory pool set for AM receives */
    ucs_mpool_t                      reg_mp;              /* Registered memory pool */
    ucp_worker_mpool_hash_t          mpool_hash;          /* Hash table of memory pools */
    ucs_queue_head_t                 rkey_ptr_reqs;       /* Queue of submitted RKEY PTR requests that
                                                           * are in-progress */
    uct_worker_cb_id_t               rkey_ptr_cb_id;      /* RKEY PTR worker callback queue ID */
    ucp_tag_match_t                  tm;                  /* Tag-matching queues and offload info */
    ucp_am_info_t                    am;                  /* Array of AM callbacks and their data */
    uint64_t                         am_message_id;       /* For matching long AMs */
    size_t                           max_am_header;       /* Maximum allowed
                                                             header size used by
                                                             UCP AM */
    ucp_ep_h                         mem_type_ep[UCS_MEMORY_TYPE_LAST]; /* Memory type EPs */

    UCS_STATS_NODE_DECLARE(stats)
    UCS_STATS_NODE_DECLARE(tm_offload_stats)

    ucs_cpu_set_t                    cpu_mask;            /* Save CPU mask for subsequent calls to
                                                             ucp_worker_listen */

    ucp_worker_rkey_config_hash_t    rkey_config_hash;    /* RKEY config key -> index */
    ucp_worker_discard_uct_ep_hash_t discard_uct_ep_hash; /* Hash of discarded UCT EPs */
    UCS_PTR_MAP_T(ep)                ep_map;              /* UCP ep key to ptr
                                                             mapping */
    UCS_PTR_MAP_T(request)           request_map;         /* UCP requests key to
                                                             ptr mapping */
    kh_ucp_worker_remote_flush_t     remote_flush_hash;
    kh_ucp_worker_ep_path_bw_t       ep_path_bw;          /* EP path bandwidth samples */

    ucp_ep_config_arr_t              ep_config; /* EP configurations storage */

    ucp_rkey_config_arr_t            rkey_config; /* Rkey configurations storage */

    struct {
        int                          timerfd;             /* Timer needed to signal to user's fd when
                                                           * the next keepalive round must be done */
        uct_worker_cb_id_t           cb_id;               /* Keepalive callback id */
        ucs_time_t                   last_round;          /* Last round timestamp */
        ucs_list_link_t              *iter;               /* Last EP processed keepalive */
        unsigned                     ep_count;            /* Number of EPs processed in current time slot */
        unsigned                     iter_count;          /* Number of progress iterations to skip,
                                                           * used to minimize call of ucs_get_time */
        size_t                       round_count;         /* Number of rounds done */
    } keepalive;

    struct {
        /* Number of requests to create endpoint */
        uint64_t                     ep_creations;
        /* Number of failed requests to create endpoint */
        uint64_t                     ep_creation_failures;
        /* Number of endpoint closures */
        uint64_t                     ep_closures;
        /* Number of failed endpoints */
        uint64_t                     ep_failures;
    } counters;

    struct {
        /* Pending queues indexed by UCP_WORKER_RNDV_FC_OP_*,
         * ordered by descending priority (GET/PUT = 0, RTR = 1) */
        ucs_queue_head_t             pending_q[UCP_WORKER_RNDV_FC_OP_LAST];
        /* Number of copies to cuda fragments in progress in send pipelines */
        unsigned                     ppln_copies;
    } rndv_mtype_fc;

    struct {
        /* Usage tracker handle */
        ucs_usage_tracker_h          handle;
        /* Number of progress iterations passed so far (used to minimize
         * calls to ucs_get_time) */
        unsigned                     iter_count;
        /* Number of rounds passed so far */
        unsigned                     rounds_count;
        /* Last round timestamp */
        ucs_time_t                   last_round;
    } usage_tracker;

    /* Configuration epoch (generation counter).
     * Incremented after major connectivity changes (e.g. lane failure, port
     * speed change). A matching epoch is stored in @ref ucp_proto_select_t.
     * If epochs differ, the cached config is stale and must be updated. */
    uint64_t                         epoch;
} ucp_worker_t;


ucs_status_t ucp_worker_get_ep_config(ucp_worker_h worker,
                                      const ucp_ep_config_key_t *key,
                                      unsigned ep_init_flags,
                                      ucp_worker_cfg_index_t *cfg_index_p);

ucs_status_t
ucp_worker_add_rkey_config(ucp_worker_h worker,
                           const ucp_rkey_config_key_t *key,
                           const ucs_sys_dev_distance_t *lanes_distance,
                           ucp_worker_cfg_index_t *cfg_index_p);

/**
 * Get the configuration of the same remote key for another endpoint
 * configuration, and add it with the lane distances of @a rkey_cfg_index if
 * it does not exist yet. A lane to a remote device which no lane of
 * @a rkey_cfg_index goes to gets the default distance.
 *
 * @param [in]  worker          UCP worker.
 * @param [in]  rkey_cfg_index  Remote key configuration index.
 * @param [in]  ep_cfg_index    Endpoint configuration index.
 * @param [out] cfg_index_p     Filled with the remote key configuration index
 *                              for @a ep_cfg_index, on success only.
 */
ucs_status_t
ucp_worker_rkey_resolve_ep_config(ucp_worker_h worker,
                                  ucp_worker_cfg_index_t rkey_cfg_index,
                                  ucp_worker_cfg_index_t ep_cfg_index,
                                  ucp_worker_cfg_index_t *cfg_index_p);

ucs_status_t ucp_worker_iface_open(ucp_worker_h worker, ucp_rsc_index_t tl_id,
                                   ucp_worker_iface_t **wiface);

ucs_status_t ucp_worker_iface_init(ucp_worker_h worker, ucp_rsc_index_t tl_id,
                                   ucp_worker_iface_t *wiface);

void ucp_worker_iface_cleanup(ucp_worker_iface_t *wiface);

void ucp_worker_ep_path_bw_cleanup(ucp_ep_h ep);

void ucp_worker_iface_progress_ep(ucp_worker_iface_t *wiface);

void ucp_worker_iface_unprogress_ep(ucp_worker_iface_t *wiface);

void ucp_worker_signal_internal(ucp_worker_h worker);

void ucp_worker_iface_activate(ucp_worker_iface_t *wiface, unsigned uct_flags,
                               const char *reason);

int ucp_worker_iface_is_activated(const ucp_worker_iface_t *wiface);

void ucp_worker_keepalive_add_ep(ucp_ep_h );

/* EP should be removed from worker all_eps prior to call this function */
void ucp_worker_keepalive_remove_ep(ucp_ep_h ep);

/* must be called with async lock held */
int ucp_worker_is_uct_ep_discarding(ucp_worker_h worker, uct_ep_h uct_ep);

/* must be called with async lock held; @a discarded_cb is called only if
 * UCS_INPROGRESS is returned, maybe before the function returns */
ucs_status_t ucp_worker_discard_uct_ep(ucp_ep_h ucp_ep, uct_ep_h uct_ep,
                                       ucp_rsc_index_t rsc_index,
                                       unsigned ep_flush_flags,
                                       uct_pending_purge_callback_t purge_cb,
                                       void *purge_arg,
                                       ucp_send_nbx_callback_t discarded_cb,
                                       void *discarded_cb_arg);

void ucp_worker_vfs_refresh(void *obj);

void ucp_worker_track_ep_usage_always(ucp_request_t *req);

ucs_status_t ucp_worker_discard_uct_ep_pending_cb(uct_pending_req_t *self);

unsigned ucp_worker_discard_uct_ep_progress(void *arg);


ucs_status_t ucp_worker_iface_estimate_perf(const ucp_worker_iface_t *wiface,
                                            uct_perf_attr_t *perf_attr);


void ucp_worker_iface_add_bandwidth(uct_ppn_bandwidth_t *ppn_bandwidth,
                                    double bandwidth);


/* must be called with async lock held */
static UCS_F_ALWAYS_INLINE void
ucp_worker_flush_ops_count_add(ucp_worker_h worker, int count)
{
    long flush_ops_count = (long)worker->flush_ops_count + count;

    ucs_assertv((flush_ops_count >= 0) && (flush_ops_count < INT_MAX),
                "worker->flush_ops_count=%d count=%d new_flush_ops_count=%ld",
                worker->flush_ops_count, count, flush_ops_count);

    UCP_WORKER_THREAD_CS_CHECK_IS_BLOCKED_CONDITIONAL(worker);

    ucs_debug("worker %p flush_ops_count %d -> %ld",
              worker, worker->flush_ops_count, flush_ops_count);
    worker->flush_ops_count = flush_ops_count;
}


/**
 * @brief Process corresponding UCP worker interface for each lane in the map.
 *
 * @param [in] worker          Worker object containing interfaces.
 * @param [in] ep_config       Endpoint configuration containing resources.
 * @param [in] lane_map        Map of lanes to iterate through.
 * @param [in] wiface_process  Process method to be invoked for each wiface.
 */
void
ucp_wiface_process_for_each_lane(ucp_worker_h worker,
                                 ucp_ep_config_t *ep_config,
                                 ucp_lane_map_t lane_map,
                                 void (*wiface_process)(ucp_worker_iface_t*));

#endif
