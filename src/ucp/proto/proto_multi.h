/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_PROTO_MULTI_H_
#define UCP_PROTO_MULTI_H_

#include "proto.h"
#include "proto_common.h"

#include <ucp/core/ucp_gpu_nic_assignment.h>
#include <ucp/core/ucp_worker.h>
#include <ucp/dt/datatype_iter.h>


/* ucp_proto_multi_lane_priv_t.weight is shifted by this value */
#define UCP_PROTO_MULTI_WEIGHT_SHIFT 16
#define UCP_PROTO_MULTI_WEIGHT_MAX   UCS_BIT(UCP_PROTO_MULTI_WEIGHT_SHIFT)

/* Shorter RMA requests are bound by the CPU rather than by the lane, so they
 * stay on one lane, since alternating lanes costs more than it gains */
#define UCP_PROTO_RMA_MIN_ROTATE_LENGTH (8 * UCS_KBYTE)

/* An SGL request sent without UCP_OP_ATTR_FLAG_MULTI_SEND is split on all lanes
 * if it has at least this number of elements per lane: posting many short
 * elements is bound by the CPU, while splitting a few long ones only adds
 * fragments */
#define UCP_PROTO_RMA_SGL_SPREAD_ELEMS  8


/**
 * Helper macro to calculate the size of a protocol private data structure that
 * extends ucp_proto_multi_priv_t, according to the actual number of lanes.
 *
 * @param _priv   Pointer to the private data structure.
 * @param _mpriv  Name of the ucp_proto_multi_priv_t field in _priv.
 *
 * Example usage:
 *  typedef struct { int abc; ucp_proto_multi_priv_t mpriv; } my_priv_t;
 *       my_priv_t priv;
 *       ...
 *       UCP_PROTO_MULTI_EXTENDED_PRIV_SIZE(&priv, mpriv);
 */
#define UCP_PROTO_MULTI_EXTENDED_PRIV_SIZE(_priv, _mpriv) \
    ({ \
        typedef ucs_typeof(*(_priv)) _type; \
        \
        /* Make sure _mpriv is the last field in _type */ \
        UCS_STATIC_ASSERT((ucs_offsetof(_type, _mpriv) + \
                           sizeof(ucp_proto_multi_priv_t)) == sizeof(_type)); \
        \
        /* Add actual priv size to the offset it starts at */ \
        ucs_offsetof(_type, _mpriv) + \
                ucp_proto_multi_priv_size(&(_priv)->_mpriv); \
    })


/**
 * UCP base protocol definition for multi-fragment protocols
 */
typedef struct ucp_proto_send_multi {
    ucp_proto_t                    super;
    ptrdiff_t                      iface_fragsz_offset; /* Offset of fragment
                                                           size in iface attr */
} ucp_proto_send_multi_t;


/*
 * One lane configuration for multi-lane protocol
 */
typedef struct {
    ucp_proto_common_lane_priv_t super;

    /* Operation- and topology-limited bandwidth of the lane path */
    float                        bandwidth;

    /* Maximal fragment size on this lane */
    size_t                       max_frag;

    /* Sum of 'max_frag' on all previous lanes, inclusive */
    size_t                       max_frag_sum;

    /* Ratio of data to send on this lane.
     * This is a fixed-point numeric representation (n * 2^shift), where "n" is
     * the real value, and "shift" is defined by UCP_PROTO_MULTI_WEIGHT_SHIFT.
     */
    uint32_t                     weight;

    /* Sum of 'weight' on all previous lanes, inclusive */
    uint32_t                     weight_sum;

    /* Optimal alignment for zero-copy buffer address */
    size_t                       opt_align;

    /* Minimal offset to reach, taking into account minimum RNDV chunk size */
    size_t                       min_end_offset;

    /* Map of system devices that require a flush operation */
    ucp_sys_dev_map_t            flush_sys_dev_mask;

    /* Maximal number of SGL elements per uct_ep_put_sgl_zcopy or
     * uct_ep_get_sgl_zcopy on this lane, cached from uct_iface_attr_v2 at
     * protocol init when SGL zcopy is selected, otherwise zero */
     size_t                      max_sgl_zcopy_count;
} ucp_proto_multi_lane_priv_t;


/*
 * Base class for protocols with fragmentation
 * When part of a larger struct, must be the last field to allow a smaller size
 * according to the actual number of lanes. The structure size can be obtained
 * by @ref ucp_proto_multi_priv_size.
 */
typedef struct {
    ucp_md_map_t                reg_md_map;   /* Memory domains to register on */
    size_t                      min_frag;     /* Largest minimal fragment size */
    size_t                      min_get_frag; /* Largest GET 'min_zcopy' */
    size_t                      max_frag_sum; /* 'max_frag' sum of all lanes */
    ucp_lane_map_t              lane_map;     /* Map of used lanes */
    ucp_lane_index_t            num_lanes;    /* Number of lanes to use */
    uint8_t                     rma_rotate;   /* Whether RMA requests rotate
                                                 their start lane */
    size_t                      align_thresh; /* Cached value of threshold for
                                                 enabling data split alignment */
    size_t                      min_chunk;    /* Minimal chunk of RMA requests
                                                 which rotate their start
                                                 lane */
    ucp_proto_multi_lane_priv_t lanes[UCP_MAX_LANES]; /* Array of lanes */
} ucp_proto_multi_priv_t;


/**
 * Initialization parameters for multi-lane protocol
 */
typedef struct {
    ucp_proto_common_init_params_t super;

    /* Maximal number of lanes to select */
    ucp_max_rails_t                max_rails;

    /* Minimal chunk size. It defines the minimal size of the fragment to split into
     * several parts. The goal is to not split below this limit */
    size_t                         min_chunk;

    /* Use the largest per-lane minimum as the protocol minimum, allowing short
     * messages that do not use all selected lanes */
    int                            use_single_lane_min_length;

    /* MDs on which the buffer is expected to be already registered, so no need
       to account for the overhead of registering on them */
    ucp_md_map_t                   initial_reg_md_map;

    /* Offset in uct_iface_attr_t structure of the field which specifies the
     * optimal alignment for buffer address for the UCT operation used
     * by this protocol */
    ptrdiff_t                      opt_align_offs;

    struct {
        /* Required iface capabilities */
        uint64_t        tl_cap_flags;

        /* Required v2 iface capabilities */
        uint64_t        tl_v2_cap_flags;

        /* Required lane type */
        ucp_lane_type_t lane_type;
    } first, middle;
} ucp_proto_multi_init_params_t;


/**
 * Context for ucp_proto_multi_data_pack()
 */
typedef struct {
    ucp_request_t                  *req;
    size_t                         max_payload;
    ucp_datatype_iter_t            *next_iter;
} ucp_proto_multi_pack_ctx_t;


typedef ucs_status_t (*ucp_proto_send_multi_cb_t)(
                ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
                ucp_datatype_iter_t *next_iter, ucp_lane_index_t *lane_shift);


/**
 * Send callback for lane-map multi-send protocol
 *
 * @param [in] req   Request to send.
 * @param [in] lane  Endpoint lane index to send on.
 *
 * @return Send operation status, using same semantics as returned from UCT send
 *         functions.
 */
typedef ucs_status_t (*ucp_proto_multi_lane_send_func_t)(ucp_request_t *req,
                                                         ucp_lane_index_t lane);


/**
 * Post callback for RMA SGL protocols
 *
 * @param [in] req          Request to post.
 * @param [in] lpriv        Lane to post on.
 * @param [in] buffers      Local buffers array, @a count elements.
 * @param [in] lengths      Lengths array, @a count elements.
 * @param [in] memhs        UCT memory handles array, @a count elements.
 * @param [in] remote_addrs Remote addresses array, @a count elements.
 * @param [in] rkeys        UCT remote keys array, @a count elements.
 * @param [in] count        Number of elements in each array.
 *
 * @return Post operation status, using same semantics as returned from UCT
 *         send functions.
 */
typedef ucs_status_t (*ucp_proto_rma_sgl_post_func_t)(
        ucp_request_t *req, const ucp_proto_multi_lane_priv_t *lpriv,
        void *const *buffers, const size_t *lengths, uct_mem_h const *memhs,
        const uint64_t *remote_addrs, uct_rkey_t const *rkeys, size_t count);


ucs_status_t ucp_proto_multi_init(const ucp_proto_multi_init_params_t *params,
                                  const char *perf_name,
                                  ucp_proto_perf_t **perf_p,
                                  ucp_proto_multi_priv_t *mpriv);


size_t ucp_proto_multi_priv_size(const ucp_proto_multi_priv_t *mpriv);


/* Scale the lane fragment by measured path bandwidth; NULL skips the lane */
const ucp_proto_multi_lane_priv_t *ucp_proto_rma_adjust_lane(
        ucp_request_t *req, const ucp_proto_multi_priv_t *mpriv,
        const ucp_proto_multi_lane_priv_t *lpriv, ucp_ep_path_bw_op_t op,
        ucp_proto_multi_lane_priv_t *adjusted);


void ucp_proto_multi_probe(const ucp_proto_multi_init_params_t *params);


ucs_sys_device_t
ucp_proto_multi_get_owner_sys_dev(const ucp_proto_multi_init_params_t *params);


const ucs_sys_device_bitmap_t *ucp_proto_multi_get_assigned_nic_bitmap(
        const ucp_proto_multi_init_params_t *params,
        ucs_sys_device_t owner_sys_dev);


void ucp_proto_multi_query_config(const ucp_proto_query_params_t *params,
                                  ucp_proto_query_attr_t *attr);


void ucp_proto_multi_query(const ucp_proto_query_params_t *params,
                           ucp_proto_query_attr_t *attr);

#endif
