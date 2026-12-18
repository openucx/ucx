/**
 * @file        uct_v2.h
 * @date        2021-2026
 * @copyright   NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
 * @brief       Unified Communication Transport
 */

#ifndef UCT_V2_H_
#define UCT_V2_H_

#include <ucs/sys/compiler_def.h>
#include <ucs/memory/memory_type.h>
#include <uct/api/uct.h>
#include <ucs/sys/topo/base/topo.h>

#include <stdint.h>

BEGIN_C_DECLS

/** @file uct_v2.h */

/**
* @defgroup UCT_RESOURCE   UCT Communication Resource
* @ingroup UCT_API
* @{
* This section describes a concept of the Communication Resource and routines
* associated with the concept.
* @}
*/

/**
 * @ingroup UCT_RESOURCE
 * @brief All existing UCT operations
 *
 * This enumeration defines all available UCT operations.
 */
typedef enum uct_ep_operation {
    UCT_EP_OP_AM_SHORT,     /**< Short active message */
    UCT_EP_OP_AM_BCOPY,     /**< Buffered active message */
    UCT_EP_OP_AM_ZCOPY,     /**< Zero-copy active message */
    UCT_EP_OP_PUT_SHORT,    /**< Short put */
    UCT_EP_OP_PUT_BCOPY,    /**< Buffered put */
    UCT_EP_OP_PUT_ZCOPY,    /**< Zero-copy put */
    UCT_EP_OP_GET_SHORT,    /**< Short get */
    UCT_EP_OP_GET_BCOPY,    /**< Buffered get */
    UCT_EP_OP_GET_ZCOPY,    /**< Zero-copy get */
    UCT_EP_OP_EAGER_SHORT,  /**< Tag matching short eager */
    UCT_EP_OP_EAGER_BCOPY,  /**< Tag matching bcopy eager */
    UCT_EP_OP_EAGER_ZCOPY,  /**< Tag matching zcopy eager */
    UCT_EP_OP_RNDV_ZCOPY,   /**< Tag matching rendezvous */
    UCT_EP_OP_ATOMIC_POST,  /**< Atomic post */
    UCT_EP_OP_ATOMIC_FETCH, /**< Atomic fetch */
    UCT_EP_OP_PUT_SGL_ZCOPY, /**< Scatter-gather zero-copy put */
    UCT_EP_OP_GET_SGL_ZCOPY, /**< Scatter-gather zero-copy get */
    UCT_EP_OP_LAST
} uct_ep_operation_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Endpoint-specific event types.
 */
enum uct_ep_event_types {
    /** Endpoint path speed changed. The updated bandwidth estimate is available
     *  through @ref uct_ep_query. */
    UCT_EP_EVENT_PATH_SPEED_CHANGE = UCS_BIT(0)
};


/**
 * @ingroup UCT_RESOURCE
 * @brief Endpoint-aware event callback.
 *
 * Transports should use this callback for events that identify a specific
 * endpoint, such as @ref UCT_EP_EVENT_PATH_SPEED_CHANGE.
 *
 * @note This callback is invoked from worker progress context.
 *
 * @param [in]  arg      User argument registered with
 *                       @ref uct_iface_set_ep_event_handler.
 * @param [in]  ep       Endpoint associated with the event.
 * @param [in]  events   Event flags from @ref uct_ep_event_types.
 */
typedef void (*uct_ep_event_cb_t)(void *arg, uct_ep_h ep, unsigned events);


/**
 * @ingroup UCT_RESOURCE
 * @brief Field mask for @ref uct_iface_set_ep_event_params_t.
 */
enum uct_iface_set_ep_event_params_field {
    /** Enables @ref uct_iface_set_ep_event_params_t::cb */
    UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_CB  = UCS_BIT(0),

    /** Enables @ref uct_iface_set_ep_event_params_t::arg */
    UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_ARG = UCS_BIT(1)
};


/**
 * @ingroup UCT_RESOURCE
 * @brief Parameters for registering an endpoint-aware event callback.
 */
typedef struct {
    /** Mask of valid fields, using bits from
     *  @ref uct_iface_set_ep_event_params_field. */
    uint64_t          field_mask;

    /** Callback invoked for endpoint-specific events. This field must be
     *  specified. A NULL callback removes the currently registered handler. */
    uct_ep_event_cb_t cb;

    /** User argument passed to
     *  @ref uct_iface_set_ep_event_params_t::cb. Defaults to NULL when
     *  @ref UCT_IFACE_SET_EP_EVENT_PARAM_FIELD_ARG is not set. The argument
     *  must remain valid until any callback using it returns. */
    void              *arg;
} uct_iface_set_ep_event_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief UCT interface query by @ref uct_iface_estimate_perf parameters field mask.
 *
 * The enumeration allows specifying which fields in @ref uct_perf_attr_t are
 * present, for backward compatibility support.
 */
enum uct_perf_attr_field {
    /** Enables @ref uct_perf_attr_t::operation */
    UCT_PERF_ATTR_FIELD_OPERATION          = UCS_BIT(0),

    /** Enables @ref uct_perf_attr_t::local_memory_type */
    UCT_PERF_ATTR_FIELD_LOCAL_MEMORY_TYPE  = UCS_BIT(1),

    /** Enables @ref uct_perf_attr_t::remote_memory_type */
    UCT_PERF_ATTR_FIELD_REMOTE_MEMORY_TYPE = UCS_BIT(2),

    /** Enables @ref uct_perf_attr_t::local_sys_device */
    UCT_PERF_ATTR_FIELD_LOCAL_SYS_DEVICE   = UCS_BIT(3),

    /** Enables @ref uct_perf_attr_t::remote_sys_device */
    UCT_PERF_ATTR_FIELD_REMOTE_SYS_DEVICE  = UCS_BIT(4),

    /** Enables @ref uct_perf_attr_t::send_pre_overhead */
    UCT_PERF_ATTR_FIELD_SEND_PRE_OVERHEAD  = UCS_BIT(5),

    /** Enables @ref uct_perf_attr_t::send_post_overhead */
    UCT_PERF_ATTR_FIELD_SEND_POST_OVERHEAD = UCS_BIT(6),

    /** Enables @ref uct_perf_attr_t::recv_overhead */
    UCT_PERF_ATTR_FIELD_RECV_OVERHEAD      = UCS_BIT(7),

    /** Enables @ref uct_perf_attr_t::bandwidth */
    UCT_PERF_ATTR_FIELD_BANDWIDTH          = UCS_BIT(8),

    /** Enables @ref uct_perf_attr_t::path_bandwidth */
    UCT_PERF_ATTR_FIELD_PATH_BANDWIDTH     = UCS_BIT(9),

    /** Enables @ref uct_perf_attr_t::latency */
    UCT_PERF_ATTR_FIELD_LATENCY            = UCS_BIT(10),

    /** Enable @ref uct_perf_attr_t::max_inflight_eps */
    UCT_PERF_ATTR_FIELD_MAX_INFLIGHT_EPS   = UCS_BIT(11),

    /** Enable @ref uct_perf_attr_t::flags */
    UCT_PERF_ATTR_FIELD_FLAGS              = UCS_BIT(12)
};

/**
 * @ingroup UCT_RESOURCE
 * @brief Flags of supported performance attributes functionalities
 *
 * This is used in @ref uct_perf_attr_t::flags.
 */
typedef enum {
    /** TX operations can depend on unrelated RX operation completion */
    UCT_PERF_ATTR_FLAGS_TX_RX_SHARED = UCS_BIT(0)
} uct_perf_attr_flags_t;

/**
 * @ingroup UCT_RESOURCE
 * @brief Parameters for querying a UCT interface by @ref uct_iface_estimate_perf
 *
 * This structure must be allocated and initialized by the user
 */
typedef struct {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_perf_attr_field. Fields not specified by this mask will be
     * ignored. This field must be initialized by the caller.
     */
    uint64_t            field_mask;

    /**
     * Operation to report performance for.
     * This field must be initialized by the caller.
     */
    uct_ep_operation_t  operation;

    /**
     * Local memory type to use for determining performance.
     * This field must be initialized by the caller.
     */
    ucs_memory_type_t   local_memory_type;

    /**
     * Remote memory type to use for determining performance.
     * Relevant only for operations that have remote memory access.
     * This field must be initialized by the caller.
     */
    ucs_memory_type_t   remote_memory_type;

    /**
     * System device where the local memory type resides.
     * Can be UCS_SYS_DEVICE_ID_UNKNOWN.
     * This field must be initialized by the caller.
     */
    ucs_sys_device_t    local_sys_device;

    /**
     * System device where the remote memory type resides.
     * Can be UCS_SYS_DEVICE_ID_UNKNOWN and be the same as local system device.
     * This field must be initialized by the caller.
     */
    ucs_sys_device_t    remote_sys_device;

    /**
     * This is the time spent in the UCT layer to prepare message request and
     * pass it to the hardware or system software layers, in seconds.
     * This field is set by the UCT layer.
     */
    double              send_pre_overhead;

    /**
     * This is the time spent in the UCT layer after the message request has
     * been passed to the hardware or system software layers and before
     * operation has been finalized, in seconds.
     * This value has no effect on how long it takes to deliver the message to
     * remote side.
     * This field is set by the UCT layer.
     */
    double              send_post_overhead;

    /**
     * Message receive overhead time, in seconds.
     * This field is set by the UCT layer.
     */
    double              recv_overhead;

    /**
     * Represent actual bandwidth of the interface.
     * This field is set by the UCT layer.
     */
    uct_ppn_bandwidth_t bandwidth;

    /**
     * Bandwidth of a single interface path. It is smaller than or equal to
     * @ref bandwidth.
     * This field is set by the UCT layer.
     */
    uct_ppn_bandwidth_t path_bandwidth;

    /**
     * Latency as a function of number of endpoints.
     * This field is set by the UCT layer.
     */
    ucs_linear_func_t   latency;

    /**
     * Approximate maximum number of endpoints that could have outstanding
     * operations simultaneously.
     * Protocols that require sending to multiple destinations at the same time
     * (such as keepalive) could benefit from using a transport that has a
     * large number of maximum in-flight endpoints.
     * This field is set by the UCT layer.
     */
    size_t              max_inflight_eps;

    /**
     * Performance characteristics of the network interface.
     */
    uint64_t            flags;
} uct_perf_attr_t;


/**
 * @ingroup UCT_MD
 * @brief MD memory registration operation flags.
 */
typedef enum {
    UCT_MD_MEM_REG_FIELD_FLAGS         = UCS_BIT(0),
    UCT_MD_MEM_REG_FIELD_DMABUF_FD     = UCS_BIT(1),
    UCT_MD_MEM_REG_FIELD_DMABUF_OFFSET = UCS_BIT(2),
    UCT_MD_MEM_REG_FIELD_MEM_TYPE      = UCS_BIT(3)
} uct_md_mem_reg_field_mask_t;


/**
 * @ingroup UCT_MD
 * @brief MD memory de-registration operation flags.
 */
typedef enum {
    UCT_MD_MEM_DEREG_FIELD_MEMH       = UCS_BIT(0), /**< memh field */
    UCT_MD_MEM_DEREG_FIELD_FLAGS      = UCS_BIT(1), /**< flags field */
    UCT_MD_MEM_DEREG_FIELD_COMPLETION = UCS_BIT(2)  /**< comp field */
} uct_md_mem_dereg_field_mask_t;


/**
 * @ingroup UCT_MD
 * @brief MD memory key pack parameters field mask.
 */
typedef enum {
    UCT_MD_MKEY_PACK_FIELD_FLAGS = UCS_BIT(0)  /**< flags field */
} uct_md_mkey_pack_field_mask_t;


/**
 * @ingroup UCT_MD
 * @brief MD memory attach operation parameters field mask.
 */
typedef enum {
    /** Enables @ref uct_md_mem_attach_params_t.flags field */
    UCT_MD_MEM_ATTACH_FIELD_FLAGS     = UCS_BIT(0),
    /** Enables @ref uct_md_mem_attach_params_t.mkey_size field */
    UCT_MD_MEM_ATTACH_FIELD_MKEY_SIZE = UCS_BIT(1)
} uct_md_mem_attach_field_mask_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief UCT endpoint attributes field mask.
 *
 * The enumeration allows specifying which fields in @ref uct_ep_attr_t are
 * present, for backward compatibility support.
 */
enum uct_ep_attr_field {
    /** Enables @ref uct_ep_attr::local_address */
    UCT_EP_ATTR_FIELD_LOCAL_SOCKADDR  = UCS_BIT(0),
    /** Enables @ref uct_ep_attr::remote_address */
    UCT_EP_ATTR_FIELD_REMOTE_SOCKADDR = UCS_BIT(1),
    /** Enables @ref uct_ep_attr::tx_token */
    UCT_EP_ATTR_FIELD_TX_TOKEN        = UCS_BIT(2),
    /** Enables @ref uct_ep_attr::bandwidth */
    UCT_EP_ATTR_FIELD_BANDWIDTH       = UCS_BIT(3)
};


/**
 * @ingroup UCT_RESOURCE
 * @brief field mask of @ref uct_iface_is_reachable_v2
 */
typedef enum {
    UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR        = UCS_BIT(0), /**< device_addr field */
    UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR         = UCS_BIT(1), /**< iface_addr field */
    UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING        = UCS_BIT(2), /**< info_string field */
    UCT_IFACE_IS_REACHABLE_FIELD_INFO_STRING_LENGTH = UCS_BIT(3), /**< info_string_length field */
    UCT_IFACE_IS_REACHABLE_FIELD_SCOPE              = UCS_BIT(4), /**< scope field */
    UCT_IFACE_IS_REACHABLE_FIELD_DEVICE_ADDR_LENGTH = UCS_BIT(5), /**< device_addr_length field */
    UCT_IFACE_IS_REACHABLE_FIELD_IFACE_ADDR_LENGTH  = UCS_BIT(6)  /**< iface_addr_length field */
} uct_iface_is_reachable_field_mask_t;


typedef enum {
    /**
     * Invalidate the memory region. If this flag is set then memory region is
     * invalidated after de-registration and the callback (see @ref
     * uct_md_mem_dereg_params_t) is called when the memory is fully
     * invalidated and will not be accessed anymore by zero-copy or remote
     * memory access operations.
     */
    UCT_MD_MEM_DEREG_FLAG_INVALIDATE = UCS_BIT(0)
} uct_md_mem_dereg_flags_t;


typedef enum {
    /**
     * The flag is used indicate that remote access to a memory region
     * associated with the remote key must fail once the memory region is
     * deregistered using @ref uct_md_mem_dereg_v2 with
     * @ref UCT_MD_MEM_DEREG_FLAG_INVALIDATE flag set. Using
     * @ref uct_md_mem_dereg_v2 deregistration routine with
     * @ref UCT_MD_MEM_DEREG_FLAG_INVALIDATE flag set on an rkey that was
     * generated without
     * @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA and/or
     * @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO flags will not function
     * correctly, and may result in data corruption. In other words, in order
     * for @ref UCT_MD_MEM_DEREG_FLAG_INVALIDATE flag to function
     * the @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA and/or
     * the @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO flag must be set.
     */
    UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA = UCS_BIT(0),

    /**
     * The flag is used to indicate that the atomic operations must fail once
     * the memory region is deregistered using @ref uct_md_mem_dereg_v2 with
     * @ref UCT_MD_MEM_DEREG_FLAG_INVALIDATE flag set.
     * Using @ref uct_md_mem_dereg_v2 deregistration routine with
     * @ref UCT_MD_MEM_DEREG_FLAG_INVALIDATE flag set on an rkey that was
     * generated without
     * @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA and/or
     * @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO flags will not function
     * correctly, and may result in data corruption. In other words, in order
     * for @ref UCT_MD_MEM_DEREG_FLAG_INVALIDATE flag to function
     * the @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA and/or
     * the @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO flag must be set.
     */
    UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO = UCS_BIT(1),

    /**
     * The flag is used to indicate that the memory region should be packed in
     * order to be accessed by another process using the same device to perform
     * UCT operations.
     */
    UCT_MD_MKEY_PACK_FLAG_EXPORT         = UCS_BIT(2)
} uct_md_mkey_pack_flags_t;


/**
 * @ingroup UCT_MD
 * @brief Flags used in @ref uct_md_mem_attach
 */
typedef enum {
    /** Hide errors on memory attach. */
    UCT_MD_MEM_ATTACH_FLAG_HIDE_ERRORS = UCS_BIT(0)
} uct_md_mem_attach_flags_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief uct_ep_connect_to_ep_v2 operation fields and flags
 *
 * The enumeration allows specifying which fields in @ref
 * uct_ep_connect_to_ep_params_t are present and operation flags are used. It is
 * used to enable backward compatibility support.
 */
typedef enum {
    /** Device address length */
    UCT_EP_CONNECT_TO_EP_PARAM_FIELD_DEVICE_ADDR_LENGTH = UCS_BIT(0),

    /** Endpoint address length */
    UCT_EP_CONNECT_TO_EP_PARAM_FIELD_EP_ADDR_LENGTH     = UCS_BIT(1)
} uct_ep_connect_to_ep_param_field_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief field mask of @ref uct_ep_is_connected_params_t
 *
 * The enumeration allows specifying which fields in @ref
 * uct_ep_is_connected_params_t are present.
 */
typedef enum {
    /** Device address */
    UCT_EP_IS_CONNECTED_FIELD_DEVICE_ADDR = UCS_BIT(0),

    /** Interface address */
    UCT_EP_IS_CONNECTED_FIELD_IFACE_ADDR  = UCS_BIT(1),

    /** Endpoint address */
    UCT_EP_IS_CONNECTED_FIELD_EP_ADDR     = UCS_BIT(2)
} uct_ep_is_connected_field_mask_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief field mask of @ref uct_ep_get_device_ep_params_t
 *
 * The enumeration allows specifying which fields in @ref
 * uct_ep_get_device_ep_params_t are present.
 */
typedef enum {
    /** Device endpoint flags */
    UCT_EP_GET_DEVICE_EP_FIELD_FLAGS = UCS_BIT(0)
} uct_ep_get_device_ep_field_mask_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Device endpoint flags, used in @ref uct_ep_get_device_ep_params_t.
 */
typedef enum {
    /**
     * The caller handles a failure of the endpoint with
     * @ref uct_ep_failover_pause and @ref uct_ep_failover_move, or with
     * @ref uct_ep_failover_fail. Until then, device operations on an endpoint
     * which failed with @ref UCS_ERR_ENDPOINT_TIMEOUT or
     * @ref UCS_ERR_CANCELED wait instead of failing. Transports whose device
     * operations do not fail over ignore this flag.
     */
    UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER = UCS_BIT(0)
} uct_ep_get_device_ep_flags_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Endpoint attributes, capabilities and limitations.
 */
struct uct_ep_attr {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_ep_attr_field. Fields not specified by this mask
     * will be ignored.
     */
    uint64_t                field_mask;

    /**
     * Local sockaddr used by the endpoint.
     */
    struct sockaddr_storage local_address;

    /**
     * Remote sockaddr the endpoint is connected to.
     */
    struct sockaddr_storage remote_address;

    /**
     * Opaque TX token buffer.
     * Valid when @ref UCT_EP_ATTR_FIELD_TX_TOKEN is set in @ref field_mask.
     * Caller allocates a buffer of @ref uct_iface_attr_v2_t::tx_token_length
     * bytes and sets this pointer; callee fills the buffer with the token.
     */
    void                    *tx_token;

    /**
     * Endpoint bandwidth estimate, in bytes per second.
     * Valid when @ref UCT_EP_ATTR_FIELD_BANDWIDTH is set in @ref field_mask.
     *
     * Querying this field returns the latest available bandwidth estimate sample.
     * Defaults to @ref uct_perf_attr_t::path_bandwidth value provided
     * by @ref uct_iface_estimate_perf when
     * unsupported.
     */
    uct_ppn_bandwidth_t      bandwidth;
};


/**
 * @ingroup UCT_MD
 * @brief Completion callback for memory region invalidation.
 *
 * This callback routine is invoked when is no longer accessible by remote peer.
 *
 * $note: in some implementations this callback may be called immediately after
 *        @ref uct_md_mem_dereg_v2 is called, but it is possible that the
 *        callback call will be delayed until all references to the memory
 *        region, for example, when rcache is used in the implementation of the
 *        memory domains.
 *
 * @param [in]  arg User data passed to "arg" value, see
 *                  @ref uct_md_mem_dereg_params_t
 */
typedef void (*uct_md_mem_invalidate_cb_t)(void *arg);


/**
 * @ingroup UCT_MD
 * @brief Operation parameters passed to @ref uct_md_mem_reg_v2.
 */
typedef struct uct_md_mem_reg_params {
    /**
     * Mask of valid fields in this structure and operation flags, using
     * bits from @ref uct_md_mem_reg_field_mask_t. Fields not specified
     * in this mask will be ignored. Provides ABI compatibility with respect
     * to adding new fields.
     */
    uint64_t                     field_mask;

    /**
     * Operation specific flags, using bits from @ref uct_md_mem_flags.
     */
    uint64_t                     flags;

    /**
     * dmabuf file descriptor of the memory region to register.
     *
     * If is set (along with its corresponding bit in the field_mask -
     * @ref UCT_MD_MEM_REG_FIELD_DMABUF_FD), the memory region will be
     * registered using dmabuf mechanism.
     * Can be used only if the memory domain supports dmabuf registration by
     * returning @ref UCT_MD_FLAG_REG_DMABUF flag from @ref uct_md_query_v2.
     *
     * When registering memory using dmabuf mechanism, any memory type is supported
     * (assuming a valid dmabuf file descriptor could be created).
     * Therefore, @ref uct_md_attr_v2_t.reg_mem_types field is not relevant for
     * such registrations.
     *
     * If not set, it's assumed to be @ref UCT_DMABUF_FD_INVALID, and the memory
     * region will be registered without using dmabuf mechanism.
     *
     * More information about dmabuf registration can be found in
     * https://01.org/linuxgraphics/gfx-docs/drm/driver-api/dma-buf.html
     */
    int                          dmabuf_fd;

    /**
     * When @ref uct_md_mem_reg_params_t.dmabuf_fd is provided, this field
     * specifies the offset of the region to register relative to the start of
     * the underlying dmabuf region.
     *
     * If not set (along with its corresponding bit in the field_mask -
     * @ref UCT_MD_MEM_REG_FIELD_DMABUF_OFFSET) it's assumed to be 0.
     *
     * @note The value of this field must be equal to the offset of the virtual
     * address provided by the address parameter to @ref uct_md_mem_reg_v2 from
     * the beginning of the memory region associated with
     * @ref uct_md_mem_reg_params_t.dmabuf_fd.
     * For example, if the virtual address is equal to the beginning of the
     * dmabuf region, then this field must be omitted or set to 0.
     */
    size_t                       dmabuf_offset;

    /**
     * Memory type of the region to register.
     *
     * If not set, it's assumed to be @ref UCS_MEMORY_TYPE_HOST.
     */
    ucs_memory_type_t            mem_type;
} uct_md_mem_reg_params_t;


/**
 * @ingroup UCT_MD
 * @brief Operation parameters passed to @ref uct_md_mem_dereg_v2.
 */
typedef struct uct_md_mem_dereg_params {
    /**
     * Mask of valid fields in this structure and operation flags, using
     * bits from @ref uct_md_mem_dereg_field_mask_t. Fields not specified
     * in this mask will be ignored. Provides ABI compatibility with respect
     * to adding new fields.
     */
    uint64_t                     field_mask;

    /**
     * Operation specific flags, using bits from @ref uct_md_mem_dereg_flags_t.
     */
    unsigned                     flags;

    /**
     * Memory handle to deregister.
     */
    uct_mem_h                    memh;

    /**
     * Pointer to UCT completion object that is invoked when region is
     * invalidated.
     */
    uct_completion_t             *comp;
} uct_md_mem_dereg_params_t;


typedef struct uct_md_mkey_pack_params {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_md_mkey_pack_field_mask_t. Fields not specified in this mask
     * will be ignored. Provides ABI compatibility with respect to adding new
     * fields.
     */
    uint64_t field_mask;

    /**
     * Remote key packing flags, using bits from @ref uct_md_mkey_pack_flags_t.
     */
    unsigned flags;
} uct_md_mkey_pack_params_t;


/**
 * @ingroup UCT_MD
 * @brief Operation parameters passed to @ref uct_md_mem_attach.
 */
typedef struct uct_md_mem_attach_params {
    /**
     * Mask of valid fields in this structure and operation flags, using
     * bits from @ref uct_md_mem_attach_field_mask_t. Fields not specified in
     * this mask will be ignored. Provides ABI compatibility with respect to
     * adding new fields.
     */
    uint64_t                     field_mask;

    /**
     * Operation specific flags, using bits from
     * @ref uct_md_mem_attach_flags_t.
     */
    uint64_t                     flags;

    /**
     * Size of the memory key.
     */
    size_t                       mkey_size;
} uct_md_mem_attach_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Names for UCT endpoint operations.
 */
extern const char *uct_ep_operation_names[];


/**
 * @ingroup UCS_RESOURCE
 * @brief Reachability scope
 *
 * Reachability scope. Can be one of the following values:
 * Device scope: Checks if addresses describe the same device.
 * Network scope: Checks reachability between different devices.
 */
typedef enum {
    UCT_IFACE_REACHABILITY_SCOPE_DEVICE, /**< Local device scope */
    UCT_IFACE_REACHABILITY_SCOPE_NETWORK /**< Network scope */
} uct_iface_reachability_scope_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Operation parameters passed to @ref uct_iface_is_reachable_v2.
 */
typedef struct uct_iface_is_reachable_params {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_iface_is_reachable_field_mask_t. Fields not specified in this
     * mask will be ignored. Provides ABI compatibility with respect to adding
     * new fields.
     */
    uint64_t                       field_mask;

    /**
     * Device address to check for reachability.
     * This field must not be passed if iface_attr.dev_addr_len == 0.
     */
    const uct_device_addr_t       *device_addr;

    /**
     * Interface address to check for reachability.
     * This field must not be passed if iface_attr.iface_addr_len == 0.
     */
    const uct_iface_addr_t        *iface_addr;

    /**
     * User-provided pointer to a string buffer.
     * The function @ref uct_iface_is_reachable_v2 fills this buffer with a
     * null-terminated information string explaining why the remote address is
     * not reachable if the return value is 0.
     */
    char                          *info_string;

    /**
     * The length of the @a info_string is provided in bytes.
     * This value must be specified in conjunction with @a info_string.
     */
    size_t                         info_string_length;

    /**
     * Reachability scope.
     */
    uct_iface_reachability_scope_t scope;

    /**
     * Device address length. If not provided, the transport will assume a
     * default minimum length according to the address buffer contents.
     */
    size_t                        device_addr_length;

    /**
     * Iface address length. If not provided, the transport will assume a
     * default minimum length according to the address buffer contents.
     */
    size_t                        iface_addr_length;
} uct_iface_is_reachable_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Operation parameters passed to @ref uct_ep_is_connected.
 *
 * This struct is used to pass the required arguments to
 * @ref uct_ep_is_connected.
 */
typedef struct uct_ep_is_connected_params {
    /**
     * Mask of valid fields in this structure, using
     * bits from @ref uct_ep_is_connected_field_mask_t. Fields not specified
     * in this mask will be ignored. Provides ABI compatibility with respect to
     * adding new fields.
     */
    uint64_t                 field_mask;

    /**
     * Device address to check for connectivity.
     * This field must be passed if @ref uct_iface_query returned
     * @ref uct_iface_attr_t::dev_addr_len > 0 on the remote side.
     */
    const uct_device_addr_t *device_addr;

    /**
     * Interface address to check for connectivity.
     * This field must be passed if this endpoint was created by calling
     * @ref uct_ep_create with @ref uct_ep_params_t::iface_addr.
     */
    const uct_iface_addr_t  *iface_addr;

    /**
     * Endpoint address to check for connectivity.
     * This field must be passed if @ref uct_ep_connect_to_ep_v2 was
     * called on this endpoint.
     */
    const uct_ep_addr_t     *ep_addr;
} uct_ep_is_connected_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Parameters passed to @ref uct_ep_get_device_ep.
 */
typedef struct uct_ep_get_device_ep_params {
    /**
     * Mask of valid fields in this structure, using
     * bits from @ref uct_ep_get_device_ep_field_mask_t. Fields not specified
     * in this mask will be ignored. Provides ABI compatibility with respect to
     * adding new fields.
     */
    uint64_t field_mask;

    /**
     * Device endpoint flags, bits from @ref uct_ep_get_device_ep_flags_t.
     */
    uint64_t flags;
} uct_ep_get_device_ep_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Parameters for connecting a UCT endpoint by @ref
 * uct_ep_connect_to_ep_v2.
 */
typedef struct uct_ep_connect_to_ep_params {
    /**
     * Mask of valid fields in this structure and operation flags, using
     * bits from @ref uct_ep_connect_to_ep_param_field_t. Fields not specified
     * in this mask will be ignored. Provides ABI compatibility with respect to
     * adding new fields.
     */
    uint64_t                      field_mask;

    /**
     * Device address length. If not provided, the transport will assume a
     * default minimal length according to the address buffer contents.
     */
    size_t                        device_addr_length;

    /**
     * Endpoint address length. If not provided, the transport will assume a
     * default minimal length according to the address buffer contents.
     */
    size_t                        ep_addr_length;
} uct_ep_connect_to_ep_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Parameters for invalidating a UCT endpoint by @ref uct_ep_invalidate.
 */
typedef struct {
    /**
     * Mask of valid fields in this structure. Must currently be equal to zero.
     * Fields not specified in this mask will be ignored. Provides ABI
     * compatibility with respect to adding new fields.
     */
    uint64_t                      field_mask;
} uct_ep_invalidate_params_t;


/**
 * @ingroup UCT_MD
 * @brief Parameters for comparing remote keys using @ref uct_rkey_compare.
 */
typedef struct uct_rkey_compare_params {
    /**
     * Mask of valid fields in this structure. Must currently be equal to zero.
     * Fields not specified in this mask will be ignored. Provides ABI
     * compatibility with respect to adding new fields.
     */
    uint64_t                      field_mask;
} uct_rkey_compare_params_t;


/**
 * @ingroup UCT_MD
 * @brief Rkey unpack parameters field mask.
 */
typedef enum {
    UCT_RKEY_UNPACK_FIELD_SYS_DEVICE = UCS_BIT(0), /**< sys_device field */
    UCT_RKEY_UNPACK_FIELD_FLAGS      = UCS_BIT(1) /**< flags field */
} uct_rkey_unpack_field_mask_t;


/**
 * @ingroup UCT_MD
 * @brief Rkey unpack flags.
 */
typedef enum {
    /**
     * When the remote key is released (see @ref uct_rkey_release), free the
     * local mapping of the remote memory which was created for this remote key
     * and is not used by any other remote key or operation.
     */
    UCT_RKEY_UNPACK_FLAG_FREE_UNUSED_MAPPING = UCS_BIT(0)
} uct_rkey_unpack_flags_t;


/**
 * @ingroup UCT_MD
 * @brief Parameters for unpacking remote key using @ref uct_rkey_unpack_v2.
 */
typedef struct uct_rkey_unpack_params {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_rkey_unpack_field_mask_t. Fields not specified in this mask will
     * be ignored. Provides ABI compatibility with respect to adding new fields.
     */
    uint64_t             field_mask;

    /**
     * System device to unpack rkey on. Can be UCS_SYS_DEVICE_ID_UNKNOWN
     * (default behavior).
     */
    ucs_sys_device_t     sys_device;

    /**
     * Flags to unpack the rkey with, using bits from
     * @ref uct_rkey_unpack_flags_t.
     */
    uint64_t             flags;
} uct_rkey_unpack_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Get interface performance attributes, by memory types and operation.
 *        A pointer to uct_perf_attr_t struct must be passed, with the memory
 *        types and operation members initialized. Overhead and bandwidth
 *        for the operation on the given memory types will be reported.
 *
 * @param [in]    tl_iface  Interface to query.
 * @param [inout] perf_attr Filled with performance attributes.
 */
ucs_status_t
uct_iface_estimate_perf(uct_iface_h tl_iface, uct_perf_attr_t *perf_attr);


/**
 * @ingroup UCT_MD
 * @brief Register memory for zero-copy sends and remote access.
 *
 * Register memory on the memory domain. In order to use this function, @a md
 * must support the @ref UCT_MD_FLAG_REG flag.
 *
 * @param [in]  md          Memory domain that was used to register the memory.
 * @param [in]  address     Memory to register.
 * @param [in]  length      Size of memory to register. Must be > 0.
 * @param [in]  params      Operation parameters, see @ref
 *                          uct_md_mem_reg_params_t.
 * @param [out] memh_p      Filled with handle for allocated region.
 *
 * @return Error code.
 */
ucs_status_t uct_md_mem_reg_v2(uct_md_h md, void *address, size_t length,
                               const uct_md_mem_reg_params_t *params,
                               uct_mem_h *memh_p);


/**
 * @ingroup UCT_MD
 * @brief Undo the operation of @ref uct_md_mem_reg() or
 *        @ref uct_md_mem_reg_v2() and invalidate memory region.
 *
 * This routine deregisters the memory region registered by @ref uct_md_mem_reg
 * and allows the memory region to be invalidated with callback called when the
 * memory region is unregistered.
 *
 * @param [in]  md          Memory domain that was used to register the memory.
 * @param [in]  params      Operation parameters, see @ref
 *                          uct_md_mem_dereg_params_t.
 *
 * @return Error code.
 */
ucs_status_t uct_md_mem_dereg_v2(uct_md_h md,
                                 const uct_md_mem_dereg_params_t *params);


/**
 * @ingroup UCT_MD
 * @brief UCT MD memory attributes v2 field mask.
 *
 * The enumeration allows specifying which fields in @ref uct_md_mem_attr_v2_t
 * are present.
 */
typedef enum {
    /** Memory type */
    UCT_MD_MEM_ATTR_V2_FIELD_MEM_TYPE      = UCS_BIT(0),

    /** System device */
    UCT_MD_MEM_ATTR_V2_FIELD_SYS_DEV       = UCS_BIT(1),

    /** Base address */
    UCT_MD_MEM_ATTR_V2_FIELD_BASE_ADDRESS  = UCS_BIT(2),

    /** Allocation length */
    UCT_MD_MEM_ATTR_V2_FIELD_ALLOC_LENGTH  = UCS_BIT(3),

    /** DMABUF file descriptor */
    UCT_MD_MEM_ATTR_V2_FIELD_DMABUF_FD     = UCS_BIT(4),

    /** DMABUF offset */
    UCT_MD_MEM_ATTR_V2_FIELD_DMABUF_OFFSET = UCS_BIT(5),

    /** Per-buffer memory flags, see @ref ucs_mem_flags_t */
    UCT_MD_MEM_ATTR_V2_FIELD_MEM_FLAGS     = UCS_BIT(6)
} uct_md_mem_attr_v2_field_t;


/**
 * @ingroup UCT_MD
 * @brief Memory pointer attributes with UCS memory flags.
 */
typedef struct uct_md_mem_attr_v2 {
    /**
     * Mask of valid fields in this structure, using
     * @ref uct_md_mem_attr_v2_field_t.
     */
    uint64_t          field_mask;

    /** See @ref uct_md_mem_attr_t::mem_type. */
    ucs_memory_type_t mem_type;

    /** See @ref uct_md_mem_attr_t::sys_dev. */
    ucs_sys_device_t  sys_dev;

    /** See @ref uct_md_mem_attr_t::base_address. */
    void              *base_address;

    /** See @ref uct_md_mem_attr_t::alloc_length. */
    size_t            alloc_length;

    /** See @ref uct_md_mem_attr_t::dmabuf_fd. */
    int               dmabuf_fd;

    /** See @ref uct_md_mem_attr_t::dmabuf_offset. */
    size_t            dmabuf_offset;

    /** Per-buffer memory flags, see @ref ucs_mem_flags_t. */
    uint8_t           mem_flags;
} uct_md_mem_attr_v2_t;


/**
 * @ingroup UCT_MD
 * @brief Query v2 attributes of a given pointer.
 *
 * This is a superset of @ref uct_md_mem_query which can also return
 * per-buffer memory flags.
 *
 * @param [in]     md          Memory domain to run the query on.
 * @param [in]     address     Address of the pointer.
 * @param [in]     length      Length of the memory region to examine.
 * @param [inout]  mem_attr    If successful, filled with pointer attributes.
 *
 * @return UCS_OK if requested attributes are successfully queried, otherwise
 *         an error code as defined by @ref ucs_status_t.
 */
ucs_status_t uct_md_mem_query_v2(uct_md_h md, const void *address,
                                 size_t length, uct_md_mem_attr_v2_t *mem_attr);


/**
 * @ingroup UCT_MD
 * @brief UCT MD attributes field mask.
 *
 * The enumeration allows specifying which fields in @ref uct_md_attr_v2_t
 * are present.
 */
typedef enum uct_md_attr_field {
    /** Indicate max allocation size. */
    UCT_MD_ATTR_FIELD_MAX_ALLOC                 = UCS_BIT(0),

    /** Indicate max registration size. */
    UCT_MD_ATTR_FIELD_MAX_REG                   = UCS_BIT(1),

    /** Indicate capability flags. */
    UCT_MD_ATTR_FIELD_FLAGS                     = UCS_BIT(2),

    /** Indicate memory types that the MD can register. */
    UCT_MD_ATTR_FIELD_REG_MEM_TYPES             = UCS_BIT(3),

    /** Indicate memory types that are suitable for non-blocking registration. */
    UCT_MD_ATTR_FIELD_REG_NONBLOCK_MEM_TYPES    = UCS_BIT(4),

    /** Indicate memory types that the MD can cache. */
    UCT_MD_ATTR_FIELD_CACHE_MEM_TYPES           = UCS_BIT(5),

    /** Indicate memory types that the MD can detect. */
    UCT_MD_ATTR_FIELD_DETECT_MEM_TYPES          = UCS_BIT(6),

    /** Indicate memory types that the MD can allocate. */
    UCT_MD_ATTR_FIELD_ALLOC_MEM_TYPES           = UCS_BIT(7),

    /** Indicate memory types that the MD can access. */
    UCT_MD_ATTR_FIELD_ACCESS_MEM_TYPES          = UCS_BIT(8),

    /** Indicate memory types for which the MD can return a dmabuf_fd. */
    UCT_MD_ATTR_FIELD_DMABUF_MEM_TYPES          = UCS_BIT(9),

    /** Indicate registration cost. */
    UCT_MD_ATTR_FIELD_REG_COST                  = UCS_BIT(10),

    /** Indicate component name. */
    UCT_MD_ATTR_FIELD_COMPONENT_NAME            = UCS_BIT(11),

    /** Indicate size of buffer needed for packed rkey. */
    UCT_MD_ATTR_FIELD_RKEY_PACKED_SIZE          = UCS_BIT(12),

    /** Indicate CPUs closest to the resource. */
    UCT_MD_ATTR_FIELD_LOCAL_CPUS                = UCS_BIT(13),

    /** Indicate size of buffer needed for packed exported memory key. */
    UCT_MD_ATTR_FIELD_EXPORTED_MKEY_PACKED_SIZE = UCS_BIT(14),

    /** Unique global identifier of the memory domain. */
    UCT_MD_ATTR_FIELD_GLOBAL_ID                 = UCS_BIT(15),

    /** Indicate registration alignment. */
    UCT_MD_ATTR_FIELD_REG_ALIGNMENT             = UCS_BIT(16),

    /** Indicate memory types that the MD can register using global VA MR. */
    UCT_MD_ATTR_FIELD_GVA_MEM_TYPES             = UCS_BIT(17),

    /** Memory flags required for registration by this MD. */
    UCT_MD_ATTR_FIELD_REQUIRED_MEM_FLAGS        = UCS_BIT(18),

    /** Indicate memory types supported for stream-ordered short copies. */
    UCT_MD_ATTR_FIELD_STREAM_ORDERED_MEM_TYPES  = UCS_BIT(19),

    /** Mask of all memory domain attributes defined by this header. */
    UCT_MD_ATTR_FIELD_ALL                       = UCS_MASK(20)
} uct_md_attr_field_t;


/**
 * @ingroup UCT_MD
 * @brief  Memory domain attributes.
 *
 * This structure defines the attributes of a Memory Domain which include
 * maximum memory that can be allocated, credentials required for accessing the memory,
 * CPU mask indicating the proximity of CPUs, and bitmaps indicating the types
 * of memory (CPU/CUDA/ROCM) that can be detected, allocated, accessed, and
 * memory types for which dmabuf attributes can be returned.
 */
typedef struct {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_md_attr_field_t.
     */
    uint64_t          field_mask;

    /**
     * Maximal allocation size.
     */
    uint64_t          max_alloc;

    /**
     * Maximal registration size.
     */
    size_t            max_reg;

    /**
     * Memory domain capability flags such as UCT_MD_FLAG_REG. Refer
     * @ref uct_md_attr_t.
     */
    uint64_t          flags;

    /**
     * Bitmap of memory types which the Memory Domain can be register.
     */
    uint64_t          reg_mem_types;

    /**
     * Bitmap of memory types that are suitable for non-blocking registration
     */
    uint64_t          reg_nonblock_mem_types;

    /**
     * Bitmap of memory types that can be cached for this memory domain.
     */
    uint64_t          cache_mem_types;

    /**
     * Bitmap of memory types that can create global memory handle.
     */
    uint64_t          gva_mem_types;

    /**
     * Bitmap of memory types that Memory Domain can detect if address belongs
     * to it.
     */
    uint64_t          detect_mem_types;

    /**
     * Bitmap of memory types that Memory Domain can allocate memory on.
     */
    uint64_t          alloc_mem_types;

    /**
     * Memory types that Memory Domain can access.
     */
    uint64_t          access_mem_types;

    /**
     * Memory types for which MD can provide DMABUF fd.
     */
    uint64_t          dmabuf_mem_types;

    /**
     * Memory registration cost estimation (time,seconds) as a linear function
     * of the buffer size.
     */
    ucs_linear_func_t reg_cost;

    /**
     * Component name.
     */
    char              component_name[UCT_COMPONENT_NAME_MAX];

    /**
     * Size of buffer needed for packed rkey.
     */
    size_t            rkey_packed_size;

    /**
     * Mask of CPUs closest to the resource.
     */
    ucs_cpu_set_t     local_cpus;

    /**
     * Size of buffer needed for packing an exported mkey. Valid only if
     * @ref UCT_MD_FLAG_EXPORTED_MKEY is supported by Memory Domain.
     */
    size_t            exported_mkey_packed_size;

    /**
     * Byte array that holds a globally unique device identifier (for example,
     * a MAC address or a GUID). If global identifiers are equal, it means that
     * Memory Domains belong to the same device.
     */
    char              global_id[UCT_MD_GLOBAL_ID_MAX];

    /**
     * Registration alignment.
     */
    size_t            reg_alignment;

    /**
     * Memory flags required for registration by this MD.
     */
    uint8_t           required_mem_flags;

    /**
     * Bitmap of buffer memory types supported for stream-ordered short copies
     * without requiring @ref UCS_MEM_FLAG_GDR_CAPABLE.
     */
    uint64_t          stream_ordered_mem_types;
} uct_md_attr_v2_t;


/**
 * @ingroup UCT_MD
 * @brief  Memory domain capability flags.
 */
typedef enum {
    UCT_MD_FLAG_V2_FIRST         = UCT_MD_FLAG_LAST,

    /**
     * Memory domain supports invalidation of memory handle registered by
     * @ref uct_md_mem_reg_v2 with @ref UCT_MD_MEM_ACCESS_RMA flag and packed
     * key by @ref uct_md_mkey_pack_v2 with
     * @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_RMA flag.
     */
    UCT_MD_FLAG_INVALIDATE_RMA   = UCT_MD_FLAG_V2_FIRST,

    /**
     * Memory domain supports invalidation of memory handle registered by
     * @ref uct_md_mem_reg_v2 with @ref UCT_MD_MEM_ACCESS_REMOTE_ATOMIC flag and
     * packed key by @ref uct_md_mkey_pack_v2 with
     * @ref UCT_MD_MKEY_PACK_FLAG_INVALIDATE_AMO flag.
     */
    UCT_MD_FLAG_INVALIDATE_AMO   = UCS_BIT(12),

    /**
     * Memory domain supports interfaces that perform inter-process memory type
     * copy operations.
     */
    UCT_MD_FLAG_IPC_MEMTYPE_COPY = UCS_BIT(13)
} uct_md_flags_v2_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief UCT interface v2 attributes field mask.
 *
 * The enumeration allows specifying which fields in @ref uct_iface_attr_v2_t
 * are present, for backward compatibility support.
 */
enum uct_iface_attr_field {
    /** Enables @ref uct_iface_attr_v2_t::max_put_sgl_zcopy_count */
    UCT_IFACE_ATTR_FIELD_MAX_PUT_SGL_ZCOPY_COUNT = UCS_BIT(0),

    /** Enables @ref uct_iface_attr_v2_t::max_get_sgl_zcopy_count */
    UCT_IFACE_ATTR_FIELD_MAX_GET_SGL_ZCOPY_COUNT = UCS_BIT(1),

    /** Enables @ref uct_iface_attr_v2_t::cap */
    UCT_IFACE_ATTR_FIELD_CAP_FLAGS               = UCS_BIT(2),

    /** Enables @ref uct_iface_attr_v2_t::tx_token_length. */
    UCT_IFACE_ATTR_FIELD_TX_TOKEN_LENGTH         = UCS_BIT(3),

    /** Enables @ref uct_iface_attr_v2_t::rx_token_length. */
    UCT_IFACE_ATTR_FIELD_RX_TOKEN_LENGTH         = UCS_BIT(4),

    /**
     * Enables the RX token derivation path.
     * Need to be set together with @ref UCT_IFACE_ATTR_FIELD_RX_TOKEN
     * When both set, @ref uct_iface_attr_v2_t::tx_token is input (from sender),
     * and @ref uct_iface_attr_v2_t::rx_token is output (derived by receiver).
     */
    UCT_IFACE_ATTR_FIELD_TX_TOKEN                = UCS_BIT(5),

    /**
     * Enables the RX token derivation path.
     * Need to be set together with @ref UCT_IFACE_ATTR_FIELD_TX_TOKEN,
     * when both set, @ref uct_iface_attr_v2_t::tx_token is input (from sender),
     * and @ref uct_iface_attr_v2_t::rx_token is output (derived by receiver).
     */
    UCT_IFACE_ATTR_FIELD_RX_TOKEN                = UCS_BIT(6)
};


/**
 * @defgroup UCT_RESOURCE_IFACE_CAP_V2   UCT v2 interface operations and
                                         capabilities
 * @ingroup UCT_RESOURCE
 *
 * @brief  List of capabilities supported by UCX API
 *
 * The definition list presents interface capabilities for
 * @ref uct_iface_attr_v2_t, reported through @ref uct_iface_query_v2.
 * @{
 */
        /* PUT capabilities */
#define UCT_IFACE_FLAG_V2_PUT_SGL_ZCOPY       UCS_BIT(0)  /**< Zero-copy SGL put */
        /* GET capabilities */
#define UCT_IFACE_FLAG_V2_GET_SGL_ZCOPY       UCS_BIT(1)  /**< Zero-copy SGL get */
        /* Interface capabilities */
#define UCT_IFACE_FLAG_V2_QUERY_TOKEN         UCS_BIT(2)  /**< @ref uct_iface_query_v2
                                                               and @ref uct_ep_query
                                                               support token query, and
                                                               @ref uct_ep_outstanding_purge
                                                               is supported. */
/**
 * @}
 */


/**
 * @ingroup UCT_RESOURCE
 * @brief UCT interface v2 attributes, used by @ref uct_iface_query_v2.
 */
typedef struct {
    /**
     * Mask of valid fields in this structure, using bits from
     * @ref uct_iface_attr_field.
     */
    uint64_t field_mask;

    /**
     * Maximal number of elements in @ref uct_ep_put_sgl_zcopy.
     * @anchor uct_iface_attr_v2_max_put_sgl_zcopy_count
     */
    size_t   max_put_sgl_zcopy_count;

    /**
     * Maximal number of elements in @ref uct_ep_get_sgl_zcopy.
     * @anchor uct_iface_attr_v2_max_get_sgl_zcopy_count
     */
    size_t   max_get_sgl_zcopy_count;

    /** Interface capabilities (v2 flags) */
    struct {
        uint64_t flags; /**< Flags from @ref UCT_RESOURCE_IFACE_CAP_V2 */
    } cap;

    /**
     * Length in bytes of the opaque TX token.
     * Valid when @ref UCT_IFACE_ATTR_FIELD_TX_TOKEN_LENGTH is set.
     */
    size_t     tx_token_length;

    /**
     * Length in bytes of the opaque RX token.
     * Valid when @ref UCT_IFACE_ATTR_FIELD_RX_TOKEN_LENGTH is set.
     */
    size_t     rx_token_length;

    /**
     * TX token input buffer.
     * Valid when @ref UCT_IFACE_ATTR_FIELD_TX_TOKEN is set.
     * Caller sets this to a buffer of @ref tx_token_length bytes containing
     * the TX token received from the sender.
     * @ref UCT_IFACE_ATTR_FIELD_RX_TOKEN must be set together.
     */
    const void *tx_token;

    /**
     * RX token output buffer.
     * Valid when @ref UCT_IFACE_ATTR_FIELD_RX_TOKEN is set.
     * Caller sets this to a pre-allocated buffer of @ref rx_token_length
     * bytes; callee fills it with RX token.
     * @ref UCT_IFACE_ATTR_FIELD_TX_TOKEN must be set together.
     */
    void       *rx_token;
} uct_iface_attr_v2_t;


/**
 * @ingroup UCT_MD
 * @brief Query for memory domain attributes.
 *
 * @note Use @ref UCT_MD_ATTR_FIELD_ALL to query all fields defined by this
 *       header. A @c UINT64_MAX mask queries the legacy fields through
 *       @ref UCT_MD_ATTR_FIELD_REQUIRED_MEM_FLAGS.
 *
 * @param [in]  md       Memory domain to query.
 * @param [out] md_attr  Filled with memory domain attributes.
 * @return               Error code.
 */
ucs_status_t uct_md_query_v2(uct_md_h md, uct_md_attr_v2_t *md_attr);


/**
 * @ingroup UCT_MD
 *
 * @brief Pack a memory key as a remote or shared one.
 *
 * This routine packs a local memory handle registered by @ref uct_md_mem_reg
 * into a memory buffer, which then could be deserialized by a peer and used in
 * UCT operations.
 *
 * @param [in]  md          Handle to memory domain.
 * @param [in]  memh        Pack a remote key for this memory handle.
 * @param [in]  address     Memory address to expose for remote access.
 * @param [in]  length      The size (in bytes) of memory that will be exposed
 *                          for remote access.
 * @param [in]  params      Operation parameters, see @ref
 *                          uct_md_mkey_pack_params_t.
 * @param [out] mkey_buffer Pointer to a buffer to hold the packed memory key.
 *                          The size of this buffer should be at least
 *                          @ref uct_md_attr_t::rkey_packed_size or
 *                          @ref uct_md_attr_t::exported_mkey_packed_size, as
 *                          returned by @ref uct_md_query.
 * @return                  Error code.
 */
ucs_status_t uct_md_mkey_pack_v2(uct_md_h md, uct_mem_h memh,
                                 void *address, size_t length,
                                 const uct_md_mkey_pack_params_t *params,
                                 void *mkey_buffer);


/**
 * @ingroup UCT_MD
 *
 * @brief Locally attach to a remote memory.
 *
 * This routine attaches a local memory handle to a memory region
 * registered by @ref uct_md_mem_reg and packed by
 * @ref uct_md_mem_pack_v2 by a peer to allow performing local operations
 * on a remote memory.
 *
 * @param [in]  md            Handle to memory domain.
 * @param [in]  mkey_buffer   Buffer with a packed remote memory handle as
 *                            returned from @ref uct_md_mkey_pack_v2.
 * @param [in]  params        Attach parameters, see @ref
 *                            uct_md_mem_attach_params_t.
 * @param [out] memh_p        Memory handle attached to a remote memory.
 *
 * @return                    Error code.
 */
ucs_status_t uct_md_mem_attach(uct_md_h md, const void *mkey_buffer,
                               uct_md_mem_attach_params_t *params,
                               uct_mem_h *memh_p);


/**
 * @ingroup UCT_RESOURCE
 * @brief Get ep's attributes.
 *
 * This routine fetches information about the endpoint.
 *
 * The input @ref uct_ep_attr::field_mask is not modified. See the requested
 * attribute fields for their query behavior and error conditions.
 *
 * @param [in]    ep        Endpoint to query.
 * @param [inout] ep_attr   Requested fields and returned endpoint attributes.
 *
 * @return Error code returned by the transport.
 */
ucs_status_t uct_ep_query(uct_ep_h ep, uct_ep_attr_t *ep_attr);


/**
 * @ingroup UCT_RESOURCE
 * @brief Register a callback for endpoint-specific events.
 *
 * This routine sets the endpoint-specific event handler on @a iface.
 *
 * @param [in] iface    Interface on which to register the callback.
 * @param [in] params   Callback registration parameters.
 *
 * @return UCS_OK on success.
 * @retval UCS_ERR_INVALID_PARAM A required parameter field is missing.
 * @retval UCS_ERR_UNSUPPORTED   The interface does not support endpoint events.
 */
ucs_status_t
uct_iface_set_ep_event_handler(uct_iface_h iface,
                               const uct_iface_set_ep_event_params_t *params);


/**
 * @ingroup UCT_RESOURCE
 * @brief Invalidate the endpoint.
 *
 * This routine invalidates the endpoint and moves it to the error state.
 * All the incomplete and subsequent operations on the endpoint will be
 * completed with error.
 *
 * @param [in]  ep         Endpoint to invalidate.
 * @param [in]  params     Operation parameters, see @ref
 *                         uct_ep_invalidate_params_t.
 *
 * @return Error code.
*/
ucs_status_t uct_ep_invalidate(uct_ep_h ep,
                               const uct_ep_invalidate_params_t *params);


/**
 * @ingroup UCT_RESOURCE
 * @brief Query interface attributes.
 *
 * This routine fetches information about the interface.
 *
 * @param [in]  iface       Interface to query.
 * @param [out] iface_attr  Filled with interface attributes.
 *
 * @return Error code.
 */
ucs_status_t
uct_iface_query_v2(uct_iface_h iface, uct_iface_attr_v2_t *iface_attr);


/**
 * @ingroup UCT_RESOURCE
 * @brief Check if remote iface address is reachable.
 *
 * This function checks if a remote address can be reached from a local
 * interface. If the function returns a non-zero value, it does not necessarily
 * mean a connection and/or data transfer would succeed; as the reachability
 * check is a local operation it does not detect issues such as network
 * mis-configuration or lack of connectivity.
 *
 * @param [in]  iface       Local interface to check reachability from.
 * @param [in]  params      Operation parameters, see @ref
 *                          uct_iface_is_reachable_params_t.
 *
 * @return Nonzero if reachable, 0 if not.
 */
int uct_iface_is_reachable_v2(uct_iface_h iface,
                              const uct_iface_is_reachable_params_t *params);


/**
 * @ingroup UCT_RESOURCE
 * @brief Connect endpoint to a remote endpoint.
 *
 * requires @ref UCT_IFACE_FLAG_CONNECT_TO_EP capability.
 *
 * @param [in] ep           Endpoint to connect.
 * @param [in] device_addr  Remote device address.
 * @param [in] ep_addr      Remote endpoint address.
 * @param [in] params       Parameters as defined in @ref
 *                          uct_ep_connect_to_ep_params_t.
 *
 * @return UCS_OK           Operation has been initiated successfully.
 *         Other            Error codes as defined by @ref ucs_status_t.
 */
ucs_status_t uct_ep_connect_to_ep_v2(uct_ep_h ep,
                                     const uct_device_addr_t *device_addr,
                                     const uct_ep_addr_t *ep_addr,
                                     const uct_ep_connect_to_ep_params_t *params);

/**
 * @ingroup UCT_RESOURCE
 * @brief Checks if an endpoint is connected to a remote address.
 *
 * This function checks if a local endpoint is connected to a remote address.
 *
 * @param [in] ep      Endpoint to check.
 * @param [in] params  Parameters as defined in @ref
 *                     uct_ep_is_connected_params_t.
 *
 * @return Nonzero if connected, 0 otherwise.
 */
int uct_ep_is_connected(uct_ep_h ep,
                        const uct_ep_is_connected_params_t *params);


/**
 * @ingroup UCT_RESOURCE
 * @brief Return the device endpoint associated with the given endpoint.
 *
 * @param [in]  ep          Endpoint to create a device endpoint from.
 * @param [in]  params      Device endpoint parameters, see
 *                          @ref uct_ep_get_device_ep_params_t.
 * @param [out] device_ep_p Filled with the handle to the device endpoint.
 *
 * @return UCS_OK           Device endpoint obtained successfully.
 *         Other            Error codes as defined by @ref ucs_status_t.
 */
ucs_status_t uct_ep_get_device_ep(uct_ep_h ep,
                                  const uct_ep_get_device_ep_params_t *params,
                                  uct_device_ep_h *device_ep_p);


/**
 * @ingroup UCT_RMA
 * @brief Scatter-gather list (SGL) zero-copy put: write multiple buffers to
 *        multiple remote addresses while avoiding local memory copy.
 *
 * Each element @a i transfers @a lengths[i] bytes from local buffer
 * @a buffers[i] (with memory handle @a memhs[i]) to remote address
 * @a remote_addrs[i] (with remote key @a rkeys[i]).
 *
 * @param [in] ep           Destination endpoint handle.
 * @param [in] buffers      Array of local buffer pointers.
 * @param [in] lengths      Array of transfer lengths in bytes.
 * @param [in] memhs        Array of local memory handles, obtained from
 *                          @ref ::uct_md_mem_reg.
 * @param [in] remote_addrs Array of remote addresses.
 * @param [in] rkeys        Array of remote keys, obtained from
 *                          @ref ::uct_rkey_unpack.
 * @param [in] counts       Array of repetition counts per element, or NULL.
 *                          When provided, element @a i represents @a counts[i]
 *                          blocks of @a lengths[i] bytes, each separated by
 *                          @a strides[i] bytes, starting at @a buffers[i] /
 *                          @a remote_addrs[i]. When NULL, each element is
 *                          transferred once (equivalent to count=1, stride=0).
 * @param [in] strides      Array of strides in bytes per element, or NULL.
 * @param [in] count        Number of elements in the arrays. Must not exceed
 *                          @ref uct_iface_attr_v2_max_put_sgl_zcopy_count
 *                          "uct_iface_attr_v2_t::max_put_sgl_zcopy_count".
 * @param [in] comp         Completion handle as defined by
 *                          @ref ::uct_completion_t.
 *
 * @return UCS_INPROGRESS   Some communication operations are still in progress.
 *                          If non-NULL @a comp is provided, it will be updated
 *                          upon completion of these operations.
 */
ucs_status_t
uct_ep_put_sgl_zcopy(uct_ep_h ep, void * const *buffers,
                     const size_t *lengths, uct_mem_h const *memhs,
                     const uint64_t *remote_addrs, uct_rkey_t const *rkeys,
                     const size_t *counts, const size_t *strides,
                     size_t count, uct_completion_t *comp);


/**
 * @ingroup UCT_RMA
 * @brief Scatter-gather list (SGL) zero-copy get: read multiple remote
 *        addresses into multiple local buffers while avoiding local memory
 *        copy.
 *
 * Each element @a i transfers @a lengths[i] bytes from remote address
 * @a remote_addrs[i] (with remote key @a rkeys[i]) to local buffer
 * @a buffers[i] (with memory handle @a memhs[i]).
 *
 * @param [in] ep           Destination endpoint handle.
 * @param [in] buffers      Array of local buffer pointers.
 * @param [in] lengths      Array of transfer lengths in bytes.
 * @param [in] memhs        Array of local memory handles, obtained from
 *                          @ref ::uct_md_mem_reg.
 * @param [in] remote_addrs Array of remote addresses.
 * @param [in] rkeys        Array of remote keys, obtained from
 *                          @ref ::uct_rkey_unpack.
 * @param [in] counts       Array of repetition counts per element, or NULL.
 *                          When provided, element @a i represents @a counts[i]
 *                          blocks of @a lengths[i] bytes, each separated by
 *                          @a strides[i] bytes, starting at @a buffers[i] /
 *                          @a remote_addrs[i]. When NULL, each element is
 *                          transferred once (equivalent to count=1, stride=0).
 * @param [in] strides      Array of strides in bytes per element, or NULL.
 * @param [in] count        Number of elements in the arrays. Must not exceed
 *                          @ref uct_iface_attr_v2_max_get_sgl_zcopy_count
 *                          "uct_iface_attr_v2_t::max_get_sgl_zcopy_count".
 * @param [in] comp         Completion handle as defined by
 *                          @ref ::uct_completion_t.
 *
 * @return UCS_INPROGRESS   Some communication operations are still in progress.
 *                          If non-NULL @a comp is provided, it will be updated
 *                          upon completion of these operations.
 */
ucs_status_t
uct_ep_get_sgl_zcopy(uct_ep_h ep, void * const *buffers,
                     const size_t *lengths, uct_mem_h const *memhs,
                     const uint64_t *remote_addrs, uct_rkey_t const *rkeys,
                     const size_t *counts, const size_t *strides,
                     size_t count, uct_completion_t *comp);


/**
 * @ingroup UCT_MD
 *
 * @brief This routine compares two remote keys.
 *
 * It sets the @a result argument to < 0 if rkey1 is lower than rkey2, 0 if they
 * are equal or > 0 if rkey1 is greater than rkey2. The result value can be used
 * for sorting remote keys.
 *
 * @param[in]  component  Component to use for the comparison
 * @param[in]  rkey1      First rkey to compare
 * @param[in]  rkey2      Second rkey to compare
 * @param[in]  params     Additional parameters for comparison
 * @param[out] result     Result of the comparison
 *
 * @return UCS_OK         @a result contains the comparison result
 *         Other          Error codes as defined by @ref ucs_status_t.
 */
ucs_status_t
uct_rkey_compare(uct_component_h component, uct_rkey_t rkey1, uct_rkey_t rkey2,
                 const uct_rkey_compare_params_t *params, int *result);


/**
 * @ingroup UCT_MD
 *
 * @brief Unpack a remote key.
 *
 * @param [in]  component    Component on which to unpack the remote key.
 * @param [in]  rkey_buffer  Packed remote key buffer.
 * @param [in]  params       Operation parameters, see @ref
 *                           uct_rkey_unpack_params_t.
 * @param [out] rkey_ob      Filled with the unpacked remote key and its type.
 *
 * @note The remote key must be unpacked with the same component that was used
 *       to pack it. For example, if a remote device address on the remote
 *       memory domain which was used to pack the key is reachable by a
 *       transport on a local component, then that component is eligible to
 *       unpack the key.
 *       If the remote key buffer cannot be unpacked with the given component,
 *       UCS_ERR_INVALID_PARAM will be returned.
 *
 * @return UCS_OK on success, UCS_ERR_UNREACHABLE if the remote device is not
 *         accessible from the local one (so local memory is not expected to be
 *         accessible from the remote device either), UCS_ERR_UNSUPPORTED if
 *         only the remote memory described by this key is not accessible, or
 *         another error code in case of failure.
 */
ucs_status_t uct_rkey_unpack_v2(uct_component_h component,
                                const void *rkey_buffer,
                                const uct_rkey_unpack_params_t *params,
                                uct_rkey_bundle_t *rkey_ob);


/**
 * @ingroup UCT_MD
 * @brief Pack a memh and rkey into a device memory element structure.
 *
 * @param [in]  md                Memory domain.
 * @param [in]  memh              Memory handle to pack (can be NULL).
 * @param [in]  rkey              Remote key to pack (can be UCT_INVALID_RKEY).
 * @param [out] mem_elem          Filled with the packed memh and rkey.
 * @param [out] release_handle_p  Handle for releasing resources allocated
 *                                during packing.
 *
 * @return UCS_OK on success or error code in case of failure.
 */
ucs_status_t uct_md_mem_elem_pack(uct_md_h md, uct_mem_h memh, uct_rkey_t rkey,
                                  uct_device_mem_elem_t *mem_elem,
                                  void **release_handle_p);


/**
 * @ingroup UCT_MD
 * @brief Release resources allocated by @ref uct_md_mem_elem_pack.
 *
 * @param [in] md              Memory domain.
 * @param [in] release_handle  Handle for releasing resources.
 */
void uct_md_mem_elem_release(uct_md_h md, void *release_handle);


/**
 * @ingroup UCT_RESOURCE
 * @brief UCT outstanding operation info field mask.
 *
 * The enumeration allows specifying which fields in @ref uct_ep_op_info_t are
 * present, for backward compatibility support.
 */
typedef enum uct_ep_op_info_field {
    /** Enables @ref uct_ep_op_info_t::operation. */
    UCT_EP_OP_INFO_FIELD_OPERATION = UCS_BIT(0),

    /** Enables @ref uct_ep_op_info_t::comp. */
    UCT_EP_OP_INFO_FIELD_COMP      = UCS_BIT(1),

    /** Enables @ref uct_ep_op_info_t::am. */
    UCT_EP_OP_INFO_FIELD_AM        = UCS_BIT(2),

    /** Enables @ref uct_ep_op_info_t::rma. */
    UCT_EP_OP_INFO_FIELD_RMA       = UCS_BIT(3),

    /** Enables @ref uct_ep_op_info_t::atomic. */
    UCT_EP_OP_INFO_FIELD_ATOMIC    = UCS_BIT(4),

    /** Enables @ref uct_ep_op_info_t::sgl. */
    UCT_EP_OP_INFO_FIELD_SGL       = UCS_BIT(5),
} uct_ep_op_info_field_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Field mask for @ref uct_ep_op_info_t::am.
 *
 * The enumeration allows specifying which fields in the @c am group are
 * present, for backward compatibility support.
 */
typedef enum {
    /** Enables @ref uct_ep_op_info_t::am::am_id. */
    UCT_EP_OP_INFO_AM_FIELD_AM_ID         = UCS_BIT(0),

    /** Enables @ref uct_ep_op_info_t::am::flags. */
    UCT_EP_OP_INFO_AM_FIELD_FLAGS         = UCS_BIT(1),

    /** Enables @ref uct_ep_op_info_t::am::header.value. */
    UCT_EP_OP_INFO_AM_FIELD_HEADER_VALUE  = UCS_BIT(2),

    /**
     * Enables @ref uct_ep_op_info_t::am::header.zcopy.buffer and
     * @ref uct_ep_op_info_t::am::header.zcopy.length.
     */
    UCT_EP_OP_INFO_AM_FIELD_HEADER_ZCOPY  = UCS_BIT(3),

    /** Enables @ref uct_ep_op_info_t::am::payload::data. */
    UCT_EP_OP_INFO_AM_FIELD_PAYLOAD_DATA  = UCS_BIT(4),

    /** Enables @ref uct_ep_op_info_t::am::payload::zcopy. */
    UCT_EP_OP_INFO_AM_FIELD_PAYLOAD_ZCOPY = UCS_BIT(5),
} uct_ep_op_info_am_field_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Field mask for @ref uct_ep_op_info_t::rma.
 *
 * The enumeration allows specifying which fields in the @c rma group are
 * present, for backward compatibility support.
 */
typedef enum {
    /**
     * Enables @ref uct_ep_op_info_t::rma::remote_addr.
     * Must be set together with @ref UCT_EP_OP_INFO_RMA_FIELD_RKEY.
     */
    UCT_EP_OP_INFO_RMA_FIELD_REMOTE_ADDR    = UCS_BIT(0),

    /**
     * Enables @ref uct_ep_op_info_t::rma::rkey.
     * Must be set together with @ref UCT_EP_OP_INFO_RMA_FIELD_REMOTE_ADDR.
     */
    UCT_EP_OP_INFO_RMA_FIELD_RKEY           = UCS_BIT(1),

    /** Enables @ref uct_ep_op_info_t::rma::payload::data. */
    UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_DATA   = UCS_BIT(2),

    /** Enables @ref uct_ep_op_info_t::rma::payload::zcopy. */
    UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_ZCOPY  = UCS_BIT(3),

    /** Enables @ref uct_ep_op_info_t::rma::payload::unpack. */
    UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_UNPACK = UCS_BIT(4),
} uct_ep_op_info_rma_field_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Field mask for @ref uct_ep_op_info_t::atomic.
 *
 * The enumeration allows specifying which fields in the @c atomic group are
 * present, for backward compatibility support.
 */
typedef enum {
    /** Enables @ref uct_ep_op_info_t::atomic::op. */
    UCT_EP_OP_INFO_ATOMIC_FIELD_OP          = UCS_BIT(0),

    /**
     * Enables @ref uct_ep_op_info_t::atomic::remote_addr.
     * Must be set together with @ref UCT_EP_OP_INFO_ATOMIC_FIELD_RKEY.
     */
    UCT_EP_OP_INFO_ATOMIC_FIELD_REMOTE_ADDR = UCS_BIT(1),

    /**
     * Enables @ref uct_ep_op_info_t::atomic::rkey.
     * Must be set together with @ref UCT_EP_OP_INFO_ATOMIC_FIELD_REMOTE_ADDR.
     */
    UCT_EP_OP_INFO_ATOMIC_FIELD_RKEY        = UCS_BIT(2),

    /** Enables @ref uct_ep_op_info_t::atomic::value. */
    UCT_EP_OP_INFO_ATOMIC_FIELD_VALUE       = UCS_BIT(3),

    /** Enables @ref uct_ep_op_info_t::atomic::compare. */
    UCT_EP_OP_INFO_ATOMIC_FIELD_COMPARE     = UCS_BIT(4),

    /** Enables @ref uct_ep_op_info_t::atomic::result. */
    UCT_EP_OP_INFO_ATOMIC_FIELD_RESULT      = UCS_BIT(5),

    /** Enables @ref uct_ep_op_info_t::atomic::size. */
    UCT_EP_OP_INFO_ATOMIC_FIELD_SIZE        = UCS_BIT(6),
} uct_ep_op_info_atomic_field_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Descriptor for a single outstanding (undelivered) operation.
 *
 * Passed to the callback registered with @ref uct_ep_outstanding_purge.
 * @ref UCT_EP_OP_INFO_FIELD_OPERATION is required for every operation. The
 * following operation-specific field groups are also required:
 *
 * - AM_SHORT: @ref UCT_EP_OP_INFO_FIELD_AM with @a am.field_mask =
 *   @ref UCT_EP_OP_INFO_AM_FIELD_AM_ID | @ref UCT_EP_OP_INFO_AM_FIELD_HEADER_VALUE |
 *   @ref UCT_EP_OP_INFO_AM_FIELD_PAYLOAD_DATA.
 * - AM_BCOPY: @ref UCT_EP_OP_INFO_FIELD_AM with @a am.field_mask =
 *   @ref UCT_EP_OP_INFO_AM_FIELD_AM_ID | @ref UCT_EP_OP_INFO_AM_FIELD_FLAGS |
 *   @ref UCT_EP_OP_INFO_AM_FIELD_PAYLOAD_DATA.
 * - AM_ZCOPY: @ref UCT_EP_OP_INFO_FIELD_AM with @a am.field_mask =
 *   @ref UCT_EP_OP_INFO_AM_FIELD_AM_ID | @ref UCT_EP_OP_INFO_AM_FIELD_FLAGS |
 *   @ref UCT_EP_OP_INFO_AM_FIELD_HEADER_ZCOPY |
 *   @ref UCT_EP_OP_INFO_AM_FIELD_PAYLOAD_ZCOPY.
 * - PUT_SHORT and PUT_BCOPY: @ref UCT_EP_OP_INFO_FIELD_RMA with @a rma.field_mask =
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_REMOTE_ADDR |
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_RKEY | @ref UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_DATA.
 * - PUT_ZCOPY and GET_ZCOPY: @ref UCT_EP_OP_INFO_FIELD_RMA with @a rma.field_mask =
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_REMOTE_ADDR |
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_RKEY | @ref UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_ZCOPY.
 * - PUT_SGL_ZCOPY and GET_SGL_ZCOPY: @ref UCT_EP_OP_INFO_FIELD_SGL.
 * - GET_SHORT: @ref UCT_EP_OP_INFO_FIELD_RMA with @a rma.field_mask =
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_REMOTE_ADDR |
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_RKEY | @ref UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_DATA.
 * - GET_BCOPY: @ref UCT_EP_OP_INFO_FIELD_RMA with @a rma.field_mask =
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_REMOTE_ADDR |
 *   @ref UCT_EP_OP_INFO_RMA_FIELD_RKEY | @ref UCT_EP_OP_INFO_RMA_FIELD_PAYLOAD_UNPACK.
 * - ATOMIC_POST: @ref UCT_EP_OP_INFO_FIELD_ATOMIC with @a atomic.field_mask =
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_REMOTE_ADDR |
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_RKEY | @ref UCT_EP_OP_INFO_ATOMIC_FIELD_OP |
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_VALUE | @ref UCT_EP_OP_INFO_ATOMIC_FIELD_SIZE.
 * - ATOMIC_FETCH: @ref UCT_EP_OP_INFO_FIELD_ATOMIC with @a atomic.field_mask =
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_REMOTE_ADDR |
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_RKEY | @ref UCT_EP_OP_INFO_ATOMIC_FIELD_OP |
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_VALUE | @ref UCT_EP_OP_INFO_ATOMIC_FIELD_RESULT |
 *   @ref UCT_EP_OP_INFO_ATOMIC_FIELD_SIZE. If @a atomic.op is
 *   @ref UCT_ATOMIC_OP_CSWAP, @ref UCT_EP_OP_INFO_ATOMIC_FIELD_COMPARE is
 *   required as well.
 *
 * Operation-specific groups live in a single tail union so future fields can be
 * appended inside the active group without shifting the fixed header fields.
 */
typedef struct uct_ep_op_info {
    /**
     * Mask of valid field groups in this structure, using bits from
     * @ref uct_ep_op_info_field_t. Fields not specified by this mask
     * will be ignored.
     */
    uint64_t           field_mask;

    /**
     * Operation type from @ref uct_ep_operation_t (e.g. UCT_EP_OP_AM_SHORT,
     * UCT_EP_OP_PUT_ZCOPY, etc.).
     */
    uct_ep_operation_t operation;

    /**
     * Original completion, when @ref UCT_EP_OP_INFO_FIELD_COMP is set.
     * The callback takes ownership of the original completion and must
     * complete it once for the reported operation. Purge does not add
     * references to the caller's completion count.
     */
    uct_completion_t   *comp;

    union {
        /* AM operation parameters. */
        struct {
            /* Bits from @ref uct_ep_op_info_am_field_t */
            uint16_t field_mask;
            /* AM handler ID. */
            uint8_t  am_id;
            /* Flags passed to the AM operation. */
            unsigned flags;
            union {
                /* AM short: 64-bit inline header word. */
                uint64_t value;

                /* AM zcopy: header buffer and its length. */
                struct {
                    const void *buffer;
                    size_t     length;
                } zcopy;
            } header;
            union {
                /* Contiguous AM payload, valid only inside the callback. */
                struct {
                    void   *buffer;
                    size_t length;
                } data;

                /* Zcopy AM IOV, pointing to user's original registered buffers. */
                struct {
                    const uct_iov_t *iov;
                    size_t          iovcnt;
                } zcopy;
            } payload;
        } am;

        /* Remote target for PUT and GET operations. */
        struct {
            /* Bits from @ref uct_ep_op_info_rma_field_t */
            uint16_t   field_mask;
            /* Remote address. */
            uint64_t   remote_addr;
            /* Remote key. */
            uct_rkey_t rkey;
            union {
                /* Contiguous RMA payload, valid only inside the callback. */
                struct {
                    void   *buffer;
                    size_t length;
                } data;

                /* Zcopy RMA IOV, pointing to user's original registered buffers. */
                struct {
                    const uct_iov_t *iov;
                    size_t          iovcnt;
                } zcopy;

                /* GET bcopy destination callback. */
                struct {
                    uct_unpack_callback_t unpack_cb;
                    void                  *arg;
                    size_t                length;
                } unpack;
            } payload;
        } rma;

        /** Parameters of one original SGL operation. Partially delivered
         * operations are reported with all their original elements. Arrays are
         * valid only inside the purge callback. Zero-length IOV entries have
         * no buffer or memory handle. Memory handles and keys are reconstructed
         * as for @ref UCT_EP_OP_INFO_FIELD_RMA. */
        struct {
            const uct_iov_t  *iov;          /**< One IOV per SGL element. */
            const uint64_t   *remote_addrs; /**< Remote addresses. */
            const uct_rkey_t *rkeys;        /**< Remote keys. */
            size_t           count;         /**< Number of SGL elements. */
        } sgl;

        /* Atomic operation parameters. */
        struct {
            /* Bits from @ref uct_ep_op_info_atomic_field_t */
            uint16_t        field_mask;
            /* Atomic operation type. */
            uct_atomic_op_t op;
            /* Remote address. */
            uint64_t        remote_addr;
            /* Remote key. */
            uct_rkey_t      rkey;
            /* Value or swap operand. */
            uint64_t        value;
            /* Compare operand for CSWAP. */
            uint64_t        compare;
            /* Fetch result destination. */
            void            *result;
            /* Operand size. */
            size_t          size;
        } atomic;
    };
} uct_ep_op_info_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Callback invoked for each undelivered outstanding operation.
 *
 * @param [in] op_info  Descriptor of the undelivered operation. The descriptor
 *                      is valid only for the duration of the callback.
 * @param [in] arg      User-defined argument.
 */
typedef void (*uct_ep_outstanding_purge_callback_t)(
        const uct_ep_op_info_t *op_info, void *arg);


/**
 * @ingroup UCT_RESOURCE
 * @brief Field mask for @ref uct_ep_outstanding_purge_params_t. Fields not
 * specified by this mask are ignored, unless documented as required.
 */
typedef enum {
    UCT_EP_OUTSTANDING_FIELD_RX_TOKEN = UCS_BIT(0),
    UCT_EP_OUTSTANDING_FIELD_CB       = UCS_BIT(1),
    UCT_EP_OUTSTANDING_FIELD_ARG      = UCS_BIT(2)
} uct_ep_outstanding_purge_field_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Parameters for @ref uct_ep_outstanding_purge.
 */
typedef struct {
    /** Mask of valid fields, using bits from @ref
     *  uct_ep_outstanding_purge_field_t. @ref
     *  UCT_EP_OUTSTANDING_FIELD_CB must be set. If @ref
     *  UCT_EP_OUTSTANDING_FIELD_RX_TOKEN is omitted, every outstanding
     *  operation is treated as undelivered. */
    uint64_t                            field_mask;

    /**
     * Opaque RX token received from the remote peer.
     * Valid when @ref UCT_EP_OUTSTANDING_FIELD_RX_TOKEN is set.
     */
    const void                          *rx_token;

    /** Callback invoked once per undelivered outstanding operation. */
    uct_ep_outstanding_purge_callback_t cb;

    /**
     * Opaque argument passed to @ref cb.
     * Valid when @ref UCT_EP_OUTSTANDING_FIELD_ARG is set.
     */
    void                                *arg;
} uct_ep_outstanding_purge_params_t;


/**
 * @ingroup UCT_RESOURCE
 * @brief Purge outstanding (undelivered) operations from an endpoint.
 *
 * @ref uct_ep_outstanding_purge_params_t::cb is invoked once for each
 * undelivered outstanding operation, in the original endpoint posting order.
 * A partially delivered SGL is reported once with all its elements, as
 * @ref UCT_EP_OP_PUT_SGL_ZCOPY or @ref UCT_EP_OP_GET_SGL_ZCOPY. The original
 * completion is transferred without changing its count. A fully delivered
 * operation is completed by the transport without invoking @a cb.
 *
 * @note This routine should be called only after the error handler for @a ep
 *       returns @ref UCS_INPROGRESS. It can be used only if the interface
 *       supports @c UCT_IFACE_FLAG_V2_QUERY_TOKEN.
 *
 * @note If @ref UCT_EP_OUTSTANDING_FIELD_RX_TOKEN is omitted, @a cb may also
 *       be invoked for operations the peer already received. Reposting those
 *       operations can duplicate data.
 */
ucs_status_t
uct_ep_outstanding_purge(uct_ep_h ep,
                         const uct_ep_outstanding_purge_params_t *params);


/**
 * @ingroup UCT_RESOURCE
 * @brief Pause a failed endpoint, to fail it over.
 *
 * Stops the endpoint from sending and from receiving, and makes new device
 * operations on it wait. The endpoint keeps the operations which the peer did
 * not receive, to send them on another endpoint in
 * @ref uct_ep_failover_move.
 *
 * Both peers pause their endpoints, and exchange the RX tokens, which tell
 * what each one received from the other.
 *
 * @param [in]    ep                 Endpoint whose device endpoint, if
 *                                   any, was obtained with
 *                                   @ref UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER.
 * @param [out]   rx_token           Filled with the RX token.
 * @param [inout] rx_token_length_p  In: size of @a rx_token. Out: length of
 *                                   the RX token.
 *
 * @return UCS_OK                when paused.
 * @return UCS_ERR_NO_RESOURCE   when not paused yet, call again later.
 * @return UCS_ERR_UNSUPPORTED   if the transport does not support it.
 * @return UCS_ERR_INVALID_PARAM if the device endpoint was obtained without
 *                               @ref UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER.
 */
ucs_status_t uct_ep_failover_pause(uct_ep_h ep, void *rx_token,
                                   size_t *rx_token_length_p);


/**
 * @ingroup UCT_RESOURCE
 * @brief Translate a memory key of an endpoint to the key of the same memory
 *        for another endpoint, see @ref uct_ep_failover_move.
 *
 * @param [in]  arg        User argument.
 * @param [in]  is_remote  Whether @a key is a remote key or a local key.
 * @param [in]  key        Key of the failed endpoint, as packed in its device
 *                         memory element.
 * @param [out] key_p      Key for the other endpoint.
 *
 * @return UCS_OK, or UCS_ERR_NO_ELEM if the key is unknown.
 */
typedef ucs_status_t (*uct_ep_failover_key_cb_t)(void *arg, int is_remote,
                                                 uint32_t key,
                                                 uint32_t *key_p);


/**
 * @ingroup UCT_RESOURCE
 * @brief Move the operations of a paused endpoint to another endpoint.
 *
 * Sends the operations the peer did not receive, according to its RX token,
 * on @a to_ep instead, completes the operations of @a ep once they complete,
 * and marks the device endpoint of @a ep with @ref UCT_DEVICE_EP_FLAG_FAILED,
 * so device operations use @a to_ep. Each channel of @a ep moves to the same
 * channel of @a to_ep, after the operations already posted there.
 *
 * @param [in] ep                    Endpoint paused by
 *                                   @ref uct_ep_failover_pause.
 * @param [in] to_ep                 Connected endpoint of the same transport.
 * @param [in] peer_rx_token         RX token of the peer endpoint of @a ep.
 * @param [in] peer_rx_token_length  Length of @a peer_rx_token.
 * @param [in] key_cb                Translates the memory keys.
 * @param [in] arg                   Argument for @a key_cb.
 *
 * @return UCS_OK                when moved and completed.
 * @return UCS_ERR_NO_RESOURCE   when not done yet, call again later.
 * @return Other error code on failure.
 */
ucs_status_t uct_ep_failover_move(uct_ep_h ep, uct_ep_h to_ep,
                                  const void *peer_rx_token,
                                  size_t peer_rx_token_length,
                                  uct_ep_failover_key_cb_t key_cb, void *arg);


/**
 * @ingroup UCT_RESOURCE
 * @brief Fail a failed endpoint, which cannot fail over.
 *
 * Stops the endpoint from sending and from receiving, and makes device
 * operations on it fail instead of waiting for failover. The endpoint may be
 * paused by @ref uct_ep_failover_pause, but not moved.
 *
 * @param [in] ep  Endpoint whose device endpoint, if any, was obtained with
 *                 @ref UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER.
 *
 * @return UCS_OK on success, UCS_ERR_INVALID_PARAM if the device endpoint was
 *         obtained without @ref UCT_EP_GET_DEVICE_EP_FLAG_FAILOVER, or another
 *         error code.
 */
ucs_status_t uct_ep_failover_fail(uct_ep_h ep);


END_C_DECLS

#endif
