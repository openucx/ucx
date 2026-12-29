/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "proto_rndv.inl"

#include <ucp/proto/proto_init.h>
#include <ucp/proto/proto_debug.h>
#include <ucp/proto/proto_common.inl>
#include <uct/api/v2/uct_v2.h>
#include <ucs/arch/cpu.h>
#include <ucs/sys/topo/base/topo.h>


void ucp_proto_rndv_mtype_fc_leave(ucp_request_t *req)
{
    ucs_assert(req->send.rndv.fc_state != UCP_REQUEST_RNDV_MTYPE_FC_NONE);
    req->send.rndv.fc_state = UCP_REQUEST_RNDV_MTYPE_FC_NONE;
}

unsigned ucp_proto_rndv_mtype_fc_reschedule_cb(void *arg)
{
    ucp_request_t *req = arg;

    ucs_assert(req->send.rndv.fc_state == UCP_REQUEST_RNDV_MTYPE_FC_RESCHED);
    /* Keep the request in RESCHED state, so that if it is aborted before
     * ucp_proto_rndv_mtype_request_init() retries the allocation, the wakeup
     * is passed to the next waiter rather than dropped. */
    ucp_request_send(req);
    return 1;
}

int ucp_proto_rndv_mtype_fc_reschedule_filter(
        const ucs_callbackq_elem_t *elem, void *arg)
{
    if (elem->cb != ucp_proto_rndv_mtype_fc_reschedule_cb) {
        return 0;
    }

    ucs_error("ep %p still has mtype FC reschedule callback for req %p", arg,
              elem->arg);
    return 1;
}

static int
ucp_proto_rndv_mtype_fc_resched_collect(const ucs_callbackq_elem_t *elem,
                                        void *arg)
{
    ucs_queue_head_t *reqs = arg;
    ucp_request_t *req;

    if (elem->cb != ucp_proto_rndv_mtype_fc_reschedule_cb) {
        return 0;
    }

    req = elem->arg;
    ucs_assert(req->send.rndv.fc_state == UCP_REQUEST_RNDV_MTYPE_FC_RESCHED);
    ucs_queue_push(reqs, &req->send.rndv.fc.queue_elem);
    return 1;
}

/* Move all throttled requests of the endpoint into @a reqs. Queued requests
 * are removed from the worker pending queues and leave the flow-control state.
 * Woken-up requests have their reschedule callback removed, but stay in the
 * flow-control state, so that aborting or resetting them passes their wakeup
 * to the next waiter. Returns nonzero if any request was found. */
static int
ucp_proto_rndv_mtype_fc_ep_dequeue(ucp_ep_h ep, ucs_queue_head_t *reqs)
{
    ucp_worker_h worker = ep->worker;
    ucs_queue_head_t *pending_q;
    ucs_queue_iter_t iter;
    ucp_request_t *req;
    unsigned q_index;

    for (q_index = 0; q_index < UCP_WORKER_RNDV_FC_OP_LAST; ++q_index) {
        pending_q = &worker->rndv_mtype_fc.pending_q[q_index];
        ucs_queue_for_each_safe(req, iter, pending_q,
                                send.rndv.fc.queue_elem) {
            if (req->send.ep != ep) {
                continue;
            }

            ucs_queue_del_iter(pending_q, iter);
            ucp_proto_rndv_mtype_fc_leave(req);
            ucs_queue_push(reqs, &req->send.rndv.fc.queue_elem);
        }
    }

    ucs_callbackq_remove_oneshot(&worker->uct->progress_q, ep,
                                 ucp_proto_rndv_mtype_fc_resched_collect,
                                 reqs);
    return !ucs_queue_is_empty(reqs);
}

void ucp_proto_rndv_mtype_fc_ep_purge(ucp_ep_h ep, ucs_status_t status)
{
    ucs_queue_head_t reqs;
    ucp_request_t *req;

    /* Aborting a woken-up request may wake up another request of this ep,
     * which is then aborted on a later iteration */
    ucs_queue_head_init(&reqs);
    while (ucp_proto_rndv_mtype_fc_ep_dequeue(ep, &reqs)) {
        ucs_queue_for_each_extract(req, &reqs, send.rndv.fc.queue_elem, 1) {
            ucp_proto_request_abort(req, status);
        }
    }
}

/* Reset the request, since the replay does not always restart it, and add it
 * to the replay queue */
static void
ucp_proto_rndv_mtype_fc_extract_one(ucp_request_t *req,
                                    ucs_queue_head_t *replay_queue)
{
    ucs_status_t status;

    ucs_assert(!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED));
    ucp_trace_req(req, "mtype_fc: extract for replay");

    status = req->send.proto_config->proto->reset(req);
    ucs_assertv_always(status == UCS_OK, "req %p, failed to reset: %s", req,
                       ucs_status_string(status));
    ucs_queue_push(replay_queue, (ucs_queue_elem_t*)&req->send.uct.priv);
}

void ucp_proto_rndv_mtype_fc_ep_extract(ucp_ep_h ep,
                                        ucs_queue_head_t *replay_queue)
{
    ucs_queue_head_t reqs;
    ucp_request_t *req;

    /* Resetting a woken-up request may wake up another request of this ep,
     * which is then extracted on a later iteration */
    ucs_queue_head_init(&reqs);
    while (ucp_proto_rndv_mtype_fc_ep_dequeue(ep, &reqs)) {
        ucs_queue_for_each_extract(req, &reqs, send.rndv.fc.queue_elem, 1) {
            ucp_proto_rndv_mtype_fc_extract_one(req, replay_queue);
        }
    }
}

static int
ucp_proto_rndv_ctrl_skip_inter_node_md(
        const ucp_proto_common_init_params_t *params,
        const uct_md_attr_v2_t *md_attr)
{
    return (md_attr->flags & UCT_MD_FLAG_IPC_MEMTYPE_COPY) &&
           ucp_ep_config_is_inter_node(params->super.ep_config_key) &&
           !(params->reg_mem_info.flags &
             UCS_MEM_FLAG_MEMTYPE_COPY_INTER_NODE);
}

static void
ucp_proto_rndv_ctrl_get_md_map(const ucp_proto_rndv_ctrl_init_params_t *params,
                               ucp_md_map_t *md_map,
                               ucp_sys_dev_map_t *sys_dev_map,
                               ucs_sys_dev_distance_t *sys_distance)
{
    ucp_context_h context                    = params->super.super.worker->context;
    const ucp_ep_config_key_t *ep_config_key = params->super.super.ep_config_key;
    ucs_sys_device_t mem_sys_dev             = params->super.reg_mem_info.sys_dev;
    ucs_sys_device_t ep_sys_dev;
    const uct_iface_attr_t *iface_attr;
    const uct_md_attr_v2_t *md_attr;
    const uct_component_attr_t *cmpt_attr;
    ucp_md_index_t md_index;
    ucp_lane_index_t lane;
    ucs_status_t status;

    /* md_map is all lanes which support get_zcopy on the given mem_type,
     * require remote key and can reach memory sys_dev
     */
    *md_map      = 0;
    *sys_dev_map = 0;

    if (params->super.super.select_param->dt_class != UCP_DATATYPE_CONTIG) {
        return;
    }

    for (lane = 0; lane < ep_config_key->num_lanes; ++lane) {
        if (ep_config_key->lanes[lane].rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        iface_attr = ucp_proto_common_get_iface_attr(&params->super.super,
                                                     lane);
        ep_sys_dev = ucp_proto_common_get_sys_dev(&params->super.super, lane);
        md_index   = ucp_proto_common_get_md_index(&params->super.super, lane);

        ucs_assertv(md_index < UCP_MAX_MDS, "md_index=%u", md_index);

        cmpt_attr  = ucp_cmpt_attr_by_md_index(context, md_index);
        md_attr    = &context->tl_mds[md_index].attr;

        /* Check the lane supports get_zcopy or rkey_ptr */
        if (!(cmpt_attr->flags & UCT_COMPONENT_FLAG_RKEY_PTR) &&
            !(iface_attr->cap.flags &
              (UCT_IFACE_FLAG_GET_ZCOPY | UCT_IFACE_FLAG_PUT_ZCOPY))) {
            continue;
        }

        if (!(md_attr->flags & UCT_MD_FLAG_NEED_RKEY)) {
            continue;
        }

        /* Check that memory domain is requested by the protocol or
         * it is capable of registering the memory type
         */
        if (!(params->md_map & UCS_BIT(md_index)) &&
            !(context->reg_md_map[params->super.reg_mem_info.type] &
             UCS_BIT(md_index))) {
            continue;
        }

        if (!ucs_test_all_flags(params->super.reg_mem_info.flags,
                                md_attr->required_mem_flags)) {
            ucs_trace_req("lane[%d]: md %s requires memory flags 0x%x, "
                          "mem_flags 0x%x",
                          lane, context->tl_mds[md_index].rsc.md_name,
                          md_attr->required_mem_flags,
                          params->super.reg_mem_info.flags);
            continue;
        }

        /* Inter-node memory-type copy requires an exportable memory handle. */
        if (ucp_proto_rndv_ctrl_skip_inter_node_md(&params->super, md_attr)) {
            ucs_trace_req("lane[%d]: md %s cannot copy memory inter-node, "
                          "mem_flags 0x%x",
                          lane, context->tl_mds[md_index].rsc.md_name,
                          params->super.reg_mem_info.flags);
            continue;
        }

        /* Check reachability between mem_sys_dev and current lane's sys_dev */
        if (!ucs_topo_is_reachable(ep_sys_dev, mem_sys_dev)) {
            continue;
        }

        ucs_trace_req("lane[%d]: selected md %s index %u", lane,
                      context->tl_mds[md_index].rsc.md_name, md_index);
        *md_map |= UCS_BIT(md_index);

        if (ep_sys_dev >= UCP_MAX_SYS_DEVICES) {
            continue;
        }

        *sys_dev_map |= UCS_BIT(ep_sys_dev);
    }

    ucs_for_each_bit(ep_sys_dev, *sys_dev_map) {
        status = ucs_topo_get_distance(mem_sys_dev, ep_sys_dev, sys_distance);
        ucs_assertv_always(status == UCS_OK, "mem_info->sys_dev=%d sys_dev=%d",
                           mem_sys_dev, ep_sys_dev);
        ++sys_distance;
    }
}

static ucp_md_map_t
ucp_proto_rndv_md_map_to_remote(const ucp_proto_rndv_ctrl_init_params_t *params,
                                ucp_md_map_t md_map)
{
    ucp_worker_h worker   = params->super.super.worker;
    ucp_context_h context = worker->context;
    const ucp_ep_config_key_lane_t *lane_cfg;
    const ucp_ep_config_t *ep_config;
    uint64_t remote_md_map;

    ep_config     = &ucs_array_elem(&worker->ep_config,
                                    params->super.super.ep_cfg_index);
    remote_md_map = 0;

    ucs_carray_for_each(lane_cfg, ep_config->key.lanes,
                        ep_config->key.num_lanes) {
        if (lane_cfg->rsc_index == UCP_NULL_RESOURCE) {
            continue;
        }

        if (md_map & UCS_BIT(context->tl_rscs[lane_cfg->rsc_index].md_index)) {
            remote_md_map |= UCS_BIT(lane_cfg->dst_md_index);
        }
    }

    return remote_md_map;
}

/*
 * Estimate remote buffer flags from the packed rkey MD map. This is used only
 * for protocol estimation and assumes local and remote MDs have the same
 * required memory flags.
 */
static uint8_t
ucp_proto_rndv_rkey_mem_flags_estimate(const ucp_proto_init_params_t *params)
{
    ucp_context_h context = params->worker->context;
    const ucp_rkey_config_key_t *rkey_config_key = params->rkey_config_key;
    const ucp_ep_config_key_lane_t *lane_cfg;
    ucp_md_index_t md_index;
    uint8_t mem_flags = 0;

    ucs_assert(rkey_config_key != NULL);

    ucs_carray_for_each(lane_cfg, params->ep_config_key->lanes,
                        params->ep_config_key->num_lanes) {
        if ((lane_cfg->rsc_index == UCP_NULL_RESOURCE) ||
            (lane_cfg->dst_md_index == UCP_NULL_RESOURCE)) {
            continue;
        }

        if (!(rkey_config_key->md_map & UCS_BIT(lane_cfg->dst_md_index))) {
            continue;
        }

        /*
         * Derive the memory flags required by matching local MDs whose remote
         * MDs are present in the rkey.
         *
         * UCS_MEM_FLAG_MEMTYPE_COPY_INTER_NODE is intentionally not inferred
         * here: it is not an MD required_mem_flags bit,
         * and is checked only when packing keys in
         * ucp_proto_rndv_ctrl_get_md_map(). Runtime packing uses the real
         * local buffer flags; omitting it from this estimate can only make
         * nested ctrl modeling (e.g. peer rndv/rtr) slightly pessimistic
         * for fabric-exportable remotes, not incorrect.
         */
        md_index   = context->tl_rscs[lane_cfg->rsc_index].md_index;
        mem_flags |= context->tl_mds[md_index].attr.required_mem_flags;
    }

    return mem_flags;
}

/*
 * On Grace, a NIC without a direct path to the GPU accesses GPU memory through
 * the CPU, like host memory. So if the receiver can read the data directly from
 * the remote GPU to its own GPU, staging in host memory only adds copies.
 */
int ucp_proto_rndv_skip_host_frag(const ucp_proto_init_params_t *init_params)
{
    const ucp_proto_select_param_t *select_param = init_params->select_param;
    const ucp_rkey_config_key_t *rkey_config_key = init_params->rkey_config_key;
    ucp_context_h context                        = init_params->worker->context;
    ucp_proto_common_init_params_t params        =
            ucp_proto_common_init_params(init_params);
    ucp_lane_index_t lane;

    if ((ucs_arch_get_cpu_model() != UCS_CPU_MODEL_NVIDIA_GRACE) ||
        (context->config.ext.rndv_mode != UCP_RNDV_MODE_AUTO) ||
        !ucp_proto_init_check_op(init_params, UCS_BIT(UCP_OP_ID_RNDV_RECV)) ||
        !ucp_ep_config_is_inter_node(init_params->ep_config_key) ||
        (select_param->mem_type != UCS_MEMORY_TYPE_CUDA) ||
        (rkey_config_key == NULL) ||
        (rkey_config_key->flags & UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION) ||
        (rkey_config_key->mem_type != UCS_MEMORY_TYPE_CUDA) ||
        ucs_topo_device_has_sibling(select_param->sys_dev)) {
        return 0;
    }

    params.max_frag_offs = ucs_offsetof(uct_iface_attr_t, cap.get.max_zcopy);
    params.reg_mem_info  = ucp_proto_common_select_param_mem_info(select_param);
    return ucp_proto_common_find_lanes(
                   &params.super, UCP_PROTO_COMMON_INIT_FLAG_REMOTE_ACCESS,
                   UCP_LANE_TYPE_RMA_BW, UCT_IFACE_FLAG_GET_ZCOPY, 0, 1, 0,
                   ucp_proto_common_filter_min_frag, &lane) > 0;
}

/*
 * Init protocols that can be used by the remote peer
 * (assuming peer has the same configuration)
 */
static ucs_status_t ucp_proto_rndv_ctrl_select_remote_proto(
        const ucp_proto_rndv_ctrl_init_params_t *params,
        const ucp_proto_select_param_t *remote_select_param,
        ucp_md_map_t md_map, ucp_proto_select_elem_t **remote_proto)
{
    ucp_worker_h worker                 = params->super.super.worker;
    ucp_worker_cfg_index_t ep_cfg_index = params->super.super.ep_cfg_index;
    const ucp_ep_config_t *ep_config    = &ucs_array_elem(&worker->ep_config,
                                                          ep_cfg_index);
    ucs_sys_dev_distance_t lanes_distance[UCP_MAX_LANES];
    ucp_md_map_t remote_md_map, unreachable_md_map;
    const ucp_rkey_config_key_t *peer_key;
    ucp_proto_init_params_t remote_init_params;
    ucp_rkey_config_key_t rkey_config_key;
    ucp_worker_cfg_index_t rkey_cfg_index;
    ucp_rkey_config_t *rkey_config;
    ucs_status_t status;
    ucp_lane_index_t lane;

    /* Construct remote key for remote protocol lookup according to the local
     * buffer properties (since remote side is expected to access the local
     * buffer). If we failed to unpack MDs from the peer's remote key because
     * the peer device is not reachable, the peer is expected to fail unpacking
     * them from our remote key as well, so mark them as unreachable. If only
     * the peer's buffer was not accessible (e.g. it has no IPC handle), local
     * buffers which keep their full MD map
     * (UCP_PROTO_COMMON_INIT_FLAG_REGISTERED_BUFFER, e.g. the rndv fragments)
     * may still be accessible by the peer.
     */
    remote_md_map = ucp_proto_rndv_md_map_to_remote(params, md_map);
    peer_key      = params->super.super.rkey_config_key;
    if ((peer_key != NULL) &&
        (peer_key->flags & UCP_RKEY_CONFIG_FLAG_PEER_UNREACHABLE)) {
        unreachable_md_map = remote_md_map & peer_key->unreachable_md_map;
    } else {
        unreachable_md_map = 0;
    }

    rkey_config_key.md_map             = remote_md_map & ~unreachable_md_map;
    rkey_config_key.ep_cfg_index       = ep_cfg_index;
    rkey_config_key.sys_dev            = params->super.reg_mem_info.sys_dev;
    rkey_config_key.mem_type           = params->super.reg_mem_info.type;
    rkey_config_key.flags              = (unreachable_md_map != 0) ?
                                         UCP_RKEY_CONFIG_FLAG_PEER_UNREACHABLE :
                                         0;
    rkey_config_key.unreachable_md_map = unreachable_md_map;

    remote_init_params                 = params->super.super;
    remote_init_params.select_param    = remote_select_param;
    remote_init_params.rkey_config_key = &rkey_config_key;
    /* If the receiver skips host staging, keep it in the estimate, so that the
     * size from which the sender uses rendezvous does not change */
    if (ucp_proto_rndv_shm_pipeline_force(&remote_init_params) ||
        ucp_proto_rndv_shm_pipeline_force_rkey_ptr_mtype(
                &remote_init_params) ||
        ucp_proto_rndv_skip_host_frag(&remote_init_params)) {
        rkey_config_key.flags |= UCP_RKEY_CONFIG_FLAG_PROTO_ESTIMATION;
    }

    for (lane = 0; lane < ep_config->key.num_lanes; ++lane) {
        ucp_proto_common_get_lane_distance(&params->super.super, lane,
                                           params->super.reg_mem_info.sys_dev,
                                           &lanes_distance[lane]);
    }

    status = ucp_worker_rkey_config_get(worker, &rkey_config_key,
                                        lanes_distance, &rkey_cfg_index);
    if (status != UCS_OK) {
        return status;
    }

    ucs_trace("rndv select remote protocols rkey_config->md_map=0x%" PRIx64,
              rkey_config_key.md_map);

    rkey_config   = ucp_worker_rkey_config(worker, rkey_cfg_index);
    *remote_proto = ucp_proto_select_lookup_slow(worker,
                                                 &rkey_config->proto_select, 1,
                                                 ep_cfg_index, rkey_cfg_index,
                                                 remote_select_param);
    if (*remote_proto == NULL) {
        ucs_debug("%s: did not find protocol for %s",
                  ucp_proto_id_field(params->super.super.proto_id, name),
                  ucp_operation_names[params->remote_op_id]);
        return UCS_ERR_UNSUPPORTED;
    }

    return UCS_OK;
}

static ucs_status_t
ucp_proto_rndv_ctrl_perf(const ucp_proto_common_init_params_t *init_params,
                         ucp_lane_index_t lane, const char *name,
                         ucs_linear_func_t send_overhead,
                         ucs_linear_func_t recv_overhead,
                         ucp_proto_perf_t **perf_p)
{
    ucp_proto_perf_factors_t perf_factors = UCP_PROTO_PERF_FACTORS_INITIALIZER;
    ucp_worker_h worker                   = init_params->super.worker;
    ucp_worker_iface_t *wiface;
    uct_perf_attr_t perf_attr;
    ucp_rsc_index_t rsc_index;
    ucp_proto_perf_t *perf;
    ucs_status_t status;
    ucp_proto_perf_node_t *perf_node;

    if (lane == UCP_NULL_LANE) {
        return UCS_ERR_NO_ELEM;
    }

    status = ucp_proto_perf_create("rndv_ctrl", &perf);
    if (status != UCS_OK) {
        return status;
    }

    ucs_assert(lane < UCP_MAX_LANES);

    perf_attr.field_mask = UCT_PERF_ATTR_FIELD_OPERATION |
                           UCT_PERF_ATTR_FIELD_SEND_PRE_OVERHEAD |
                           UCT_PERF_ATTR_FIELD_SEND_POST_OVERHEAD |
                           UCT_PERF_ATTR_FIELD_RECV_OVERHEAD |
                           UCT_PERF_ATTR_FIELD_LATENCY;
    perf_attr.operation  = UCT_EP_OP_AM_BCOPY;

    rsc_index = init_params->super.ep_config_key->lanes[lane].rsc_index;
    wiface    = ucp_worker_iface(worker, rsc_index);
    status    = ucp_worker_iface_estimate_perf(wiface, &perf_attr);
    if (status != UCS_OK) {
        goto err_destroy_perf;
    }

    /* TODO: consider control message size */
    perf_factors[UCP_PROTO_PERF_FACTOR_LOCAL_CPU]  = ucs_linear_func_add(
            ucs_linear_func_make(perf_attr.send_pre_overhead +
                                          perf_attr.send_post_overhead,
                                  0.0),
            send_overhead);
    perf_factors[UCP_PROTO_PERF_FACTOR_REMOTE_CPU] = ucs_linear_func_add(
            ucs_linear_func_make(perf_attr.recv_overhead, 0.0), recv_overhead);
    perf_factors[UCP_PROTO_PERF_FACTOR_LATENCY]    = ucs_linear_func_make(
            ucp_tl_iface_latency(worker->context, &perf_attr.latency), 0.0);

    perf_node = ucp_proto_perf_node_new_data(name, "");
    status    = ucp_proto_perf_add_funcs(perf, init_params->min_length,
                                         init_params->max_length, perf_factors,
                                         perf_node, NULL);
    if (status != UCS_OK) {
        goto err_destroy_perf;
    }

    *perf_p = perf;
    return UCS_OK;

err_destroy_perf:
    ucp_proto_perf_destroy(perf);
    return status;
}

static ucp_proto_select_param_t ucp_proto_rndv_remote_select_param_init(
        const ucp_proto_rndv_ctrl_init_params_t *params)
{
    const ucp_proto_init_params_t *init_params   = &params->super.super;
    const ucp_proto_select_param_t *select_param = init_params->select_param;
    const ucp_rkey_config_key_t *rkey_config_key = init_params->rkey_config_key;
    ucp_context_h context                        = init_params->worker->context;
    ucp_memory_info_t mem_info                   =
            ucp_proto_common_select_param_mem_info(select_param);
    ucp_dt_class_t dt_class                      = select_param->dt_class;
    uint8_t sg_count                             = select_param->sg_count;
    ucp_proto_select_param_t remote_select_param;
    uint32_t op_attr_mask;

    if (rkey_config_key != NULL) {
        /* A remote key always describes a contiguous buffer */
        dt_class = UCP_DATATYPE_CONTIG;
        sg_count = 1;

        /* Keep the local memory info if the local context cannot model the
         * remote memory type, e.g. GPU memory of another vendor */
        if (UCS_BIT_GET(context->supported_mem_type_mask,
                        rkey_config_key->mem_type)) {
            mem_info.type  = rkey_config_key->mem_type;
            mem_info.flags = ucp_proto_rndv_rkey_mem_flags_estimate(init_params);
            /* The local system device is a namespace-safe proxy only when the
             * memory types match */
            if (mem_info.type != select_param->mem_type) {
                mem_info.sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
            }
        }
    }

    op_attr_mask = ucp_proto_select_op_attr_unpack(select_param->op_attr) &
                   UCP_OP_ATTR_FLAG_MULTI_SEND;
    ucp_proto_select_param_init(&remote_select_param, params->remote_op_id,
                                op_attr_mask, params->remote_op_flags, dt_class,
                                &mem_info, sg_count);

    if (ucp_proto_rndv_shm_pipeline_force(init_params) &&
        ucp_proto_rndv_init_params_is_ppln_frag(init_params)) {
        remote_select_param.op_id_flags |= UCP_PROTO_SELECT_OP_FLAG_PPLN_FRAG;
    }

    return remote_select_param;
}

static void
ucp_proto_rndv_ctrl_init_priv(const ucp_proto_rndv_ctrl_init_params_t *params,
                              ucp_proto_rndv_ctrl_priv_t *rpriv,
                              ucp_lane_index_t lane)
{
    const ucp_proto_init_params_t *init_params = &params->super.super;

    /* Initialize estimated memory registration map */
    ucp_proto_rndv_ctrl_get_md_map(params, &rpriv->md_map, &rpriv->sys_dev_map,
                                   rpriv->sys_dev_distance);

    /* Use only memory domains for which the unpacking of the remote key was
     * successful */
    if ((init_params->rkey_config_key != NULL) &&
        !(params->super.flags & UCP_PROTO_COMMON_INIT_FLAG_REGISTERED_BUFFER)) {
        rpriv->md_map &= ~init_params->rkey_config_key->unreachable_md_map;
    }

    rpriv->lane             = lane;
    rpriv->remote_op_flags  = params->remote_op_flags;
    rpriv->packed_rkey_size = ucp_rkey_packed_size(
            init_params->worker->context, rpriv->md_map,
            params->super.reg_mem_info.sys_dev, rpriv->sys_dev_map, 0);
}

void ucp_proto_rndv_set_variant_config(
        const ucp_proto_init_params_t *init_params,
        const ucp_proto_init_elem_t *proto,
        const ucp_proto_select_param_t *select_param, const void *priv,
        ucp_proto_config_t *proto_config)
{
    proto_config->proto          = ucp_protocols[proto->proto_id];
    proto_config->priv           = priv;
    proto_config->ep_cfg_index   = init_params->ep_cfg_index;
    proto_config->rkey_cfg_index = init_params->rkey_cfg_index;
    proto_config->select_param   = *select_param;
    proto_config->init_elem      = proto;
    proto_config->selections     = 0;
    ucp_request_progress_wrapper_init(init_params->worker, proto_config);
}

/* Probe a rndv_ctrl variant with a given remote protocol */
static void ucp_proto_rndv_ctrl_variant_probe(
        const ucp_proto_rndv_ctrl_init_params_t *params,
        ucp_proto_rndv_ctrl_priv_t *rpriv, size_t priv_size,
        const ucp_proto_select_param_t *remote_select_param,
        ucp_proto_init_elem_t *remote_proto, const void *remote_priv)
{
    const ucp_context_h context = params->super.super.worker->context;
    const char *variant_name    = ucp_proto_id_field(remote_proto->proto_id, name);
    size_t num_elems            = 0;
    const ucp_proto_perf_t *perf_elems[3];
    ucp_proto_perf_t *ctrl_perf, *remote_perf;
    UCS_STRING_BUFFER_ONSTACK(perf_name_buf, 256);
    size_t cfg_thresh, cfg_priority;
    int force_shm_pipeline;
    ucs_linear_func_t overhead;
    ucp_proto_perf_t *perf;
    ucs_status_t status;

    ucs_string_buffer_appendf(&perf_name_buf,
                              "%s" UCP_PROTO_PERF_NODE_NEW_LINE "%s",
                              params->ctrl_msg_name,
                              ucp_proto_perf_name(remote_proto->perf));
    ucs_trace("%s proto variant: cfg_thresh=%zu cfg_priority=%u", variant_name,
              remote_proto->cfg_thresh, remote_proto->cfg_priority);

    /* Set send_overheads to the time to send and receive RTS message */
    overhead = ucs_linear_func_make(params->super.overhead, 0.0);
    status   = ucp_proto_rndv_ctrl_perf(&params->super, rpriv->lane,
                                        params->ctrl_msg_name, overhead,
                                        overhead, &ctrl_perf);
    if (status != UCS_OK) {
        return;
    }

    status = ucp_proto_init_add_memreg_time(&params->super, rpriv->md_map,
                                            UCP_PROTO_PERF_FACTOR_LOCAL_CPU,
                                            "memory registration",
                                            params->super.min_length,
                                            params->super.max_length,
                                            ctrl_perf);
    if (status != UCS_OK) {
        goto out_destroy_ctrl_perf;
    }

    status = ucp_proto_perf_remote(remote_proto->perf, &remote_perf);
    if (status != UCS_OK) {
        goto out_destroy_ctrl_perf;
    }

    perf_elems[num_elems++]     = ctrl_perf;
    perf_elems[num_elems++]     = remote_perf;
    if (params->unpack_perf != NULL) {
        perf_elems[num_elems++] = params->unpack_perf;
    }

    status = ucp_proto_perf_aggregate(ucs_string_buffer_cstr(&perf_name_buf),
                                      perf_elems, num_elems, &perf);
    if (status != UCS_OK) {
        goto out_destroy_remote_perf;
    } else if (ucp_proto_perf_is_empty(perf)) {
        /* Empty perf means that this ctrl message cannot be used with that
         * remote proto (e.g. rndv/rtr/mtype + rndv/send/ppln) */
        ucp_proto_perf_destroy(perf);
        goto out_destroy_remote_perf;
    }

    ucp_proto_rndv_set_variant_config(&params->super.super, remote_proto,
                                      remote_select_param, remote_priv,
                                      &rpriv->remote_proto_config);

    /* Set priority and threshold for this variant */
    force_shm_pipeline = ucp_proto_rndv_shm_pipeline_force(&params->super.super);
    if ((context->config.ext.rndv_mode != UCP_RNDV_MODE_AUTO) &&
        !(params->flags & UCP_PROTO_RNDV_CTRL_FLAG_FORCE_SHM_PIPELINE_CHILD) &&
        (remote_proto->cfg_thresh != UCS_MEMUNITS_AUTO)) {
        /* If RNDV_SCHEME is set, all protocols except forced one report INF. */
        ucs_assertv(remote_proto->cfg_thresh == UCS_MEMUNITS_INF,
                    "variant_name=%s remote_proto->cfg_thresh=%zu",
                    variant_name, remote_proto->cfg_thresh);
    }

    cfg_priority = ucp_proto_rndv_ctrl_variant_cfg_priority(
            params, remote_proto->cfg_thresh, remote_proto->cfg_priority,
            force_shm_pipeline);
    cfg_thresh = ucp_proto_rndv_ctrl_variant_cfg_thresh(
            params, remote_proto->cfg_thresh, force_shm_pipeline);

    if (fabs(params->perf_bias) > UCP_PROTO_PERF_EPSILON) {
        ucp_proto_perf_apply_func(perf,
                                  ucs_linear_func_make(0.0,
                                                       1.0 - params->perf_bias),
                                  "bias", "%.2f %%", params->perf_bias);
    }

    ucp_proto_select_add_proto(&params->super.super, cfg_thresh, cfg_priority,
                               perf, rpriv, priv_size);

out_destroy_remote_perf:
    ucp_proto_perf_destroy(remote_perf);
out_destroy_ctrl_perf:
    ucp_proto_perf_destroy(ctrl_perf);
}

void ucp_proto_rndv_ctrl_probe(const ucp_proto_rndv_ctrl_init_params_t *params,
                               void *priv, size_t priv_size)
{
    ucp_proto_rndv_ctrl_priv_t *rpriv = priv;
    const ucp_proto_select_init_protocols_t *remote_proto_init;
    ucp_proto_select_param_t remote_select_param;
    ucp_proto_select_elem_t *remote_proto_select;
    ucp_proto_init_elem_t *remote_proto;
    const void *remote_priv;
    ucs_status_t status;

    ucs_assert(!(params->super.flags & UCP_PROTO_COMMON_INIT_FLAG_SINGLE_FRAG));

    if (!ucp_proto_common_init_check_err_handling(&params->super)) {
        return;
    }

    /* Initialize 'rpriv' structure */
    ucp_proto_rndv_ctrl_init_priv(params, rpriv, params->lane);

    /* Init remote proto */
    remote_select_param = ucp_proto_rndv_remote_select_param_init(params);
    status              = ucp_proto_rndv_ctrl_select_remote_proto(
            params, &remote_select_param, rpriv->md_map, &remote_proto_select);
    if (status != UCS_OK) {
        return;
    }
    remote_proto_init = &remote_proto_select->proto_init;

    /* Add variants for each remote proto */
    ucs_trace("add variants for %s: min_length=%zu max_length=%zu",
              ucp_proto_id_field(params->super.super.proto_id, name),
              params->super.min_length, params->super.max_length);
    ucs_log_indent(+1);
    ucs_array_for_each(remote_proto, &remote_proto_init->protocols) {
        if (ucp_proto_id_field(remote_proto->proto_id, flags) &
            UCP_PROTO_FLAG_INVALID) {
            continue;
        }

        remote_priv = &ucs_array_elem(&remote_proto_init->priv_buf,
                                      remote_proto->priv_offset);

        /* coverity[tainted_data] */
        ucp_proto_rndv_ctrl_variant_probe(params, rpriv, priv_size,
                                          &remote_select_param, remote_proto,
                                          remote_priv);
    }
    ucs_log_indent(-1);
}

size_t ucp_proto_rndv_thresh(const ucp_proto_init_params_t *init_params)
{
    const ucp_proto_select_param_t *select_param = init_params->select_param;
    const ucp_context_config_t *cfg = &init_params->worker->context->config.ext;
    size_t rndv_thresh;

    /* Explicit configuration for rendezvous threshold (either fine-grained or
     * coarse-grained) has precedence over rndv_send_nbr_thresh
     */
    if (ucp_ep_config_is_inter_node(init_params->ep_config_key)) {
        rndv_thresh = cfg->rndv_inter_thresh;
    } else {
        rndv_thresh = cfg->rndv_intra_thresh;
    }

    if ((rndv_thresh == UCS_MEMUNITS_AUTO) &&
        (ucp_proto_select_op_attr_unpack(select_param->op_attr) &
         UCP_OP_ATTR_FLAG_FAST_CMPL) &&
        ucs_likely(UCP_MEM_IS_HOST(select_param->mem_type))) {
        rndv_thresh = cfg->rndv_send_nbr_thresh;
    }

    return rndv_thresh;
}

ucp_lane_index_t
ucp_proto_rndv_find_ctrl_lane(const ucp_proto_init_params_t *params)
{
    ucp_lane_index_t lane, num_lanes;

    num_lanes = ucp_proto_common_find_lanes(params,
                                            UCP_PROTO_COMMON_INIT_FLAG_HDR_ONLY,
                                            UCP_LANE_TYPE_AM,
                                            UCT_IFACE_FLAG_AM_BCOPY, 0, 1, 0,
                                            NULL, &lane);
    if (num_lanes == 0) {
        ucs_debug("no active message lane for %s",
                  ucp_proto_id_field(params->proto_id, name));
        return UCP_NULL_LANE;
    }

    ucs_assertv(num_lanes == 1, "proto=%s num_lanes=%u",
                ucp_proto_id_field(params->proto_id, name), num_lanes);
    return lane;
}

void ucp_proto_rndv_rts_probe(const ucp_proto_init_params_t *init_params,
                              uint8_t remote_op_flags)
{
    ucp_context_h context                    = init_params->worker->context;
    ucp_proto_rndv_ctrl_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.overhead      = context->config.ext.proto_overhead_rndv_rts,
        .super.cfg_thresh    = ucp_proto_rndv_thresh(init_params),
        .super.cfg_priority  = 60,
        .super.min_length    = 0,
        .super.max_length    = SIZE_MAX,
        .super.min_iov       = 0,
        .super.min_frag_offs = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t, cap.am.max_bcopy),
        .super.max_iov_offs  = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.hdr_size      = 0,
        .super.send_op       = UCT_EP_OP_AM_BCOPY,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING,
        .super.exclude_map   = 0,
        .super.reg_mem_info  = ucp_proto_common_select_param_mem_info(
                                                     init_params->select_param),
        .remote_op_id        = UCP_OP_ID_RNDV_RECV,
        .remote_op_flags     = remote_op_flags,
        .flags               = 0,
        .lane                = ucp_proto_rndv_find_ctrl_lane(init_params),
        .perf_bias           = context->config.ext.rndv_perf_diff / 100.0,
        .ctrl_msg_name       = UCP_PROTO_RNDV_RTS_NAME,
        .md_map              = 0
    };
    ucp_proto_rndv_ctrl_priv_t rpriv;

    params.flags = ucp_proto_rndv_ctrl_init_flags(&params);
    ucp_proto_rndv_ctrl_probe(&params, &rpriv, sizeof(rpriv));
}

void ucp_proto_rndv_rts_query(const ucp_proto_query_params_t *params,
                              ucp_proto_query_attr_t *attr)
{
    const ucp_proto_rndv_ctrl_priv_t *rpriv = params->priv;
    ucp_proto_query_attr_t remote_attr;

    ucp_proto_config_query(params->worker, &rpriv->remote_proto_config,
                           params->msg_length, &remote_attr);

    attr->is_estimation  = 1;
    attr->max_msg_length = remote_attr.max_msg_length;
    attr->lane_map       = UCS_BIT(rpriv->lane);

    ucs_snprintf_safe(attr->desc, sizeof(attr->desc), "rendezvous %s",
                      remote_attr.desc);
    ucs_strncpy_safe(attr->config, remote_attr.config, sizeof(attr->config));
}

void ucp_proto_rndv_rts_abort(ucp_request_t *req, ucs_status_t status)
{
    int invalidating;

    ucp_am_release_user_header(req);
    ucp_request_rndv_flush_complete(req);

    /* Fragments of this request may have already completed (e.g. aborted
     * during EP purge), so ucp_proto_rndv_rts_reset() cannot be used here */
    invalidating = ucp_request_memh_invalidate(req, status);
    ucp_proto_request_zcopy_id_reset(req);
    if (!invalidating) {
        ucp_request_complete_send(req, status);
    }
}

ucs_status_t ucp_proto_rndv_rts_reset(ucp_request_t *req)
{
    if (req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED) {
        ucs_assert(req->send.state.completed_size == 0);
    }

    return ucp_proto_request_zcopy_id_reset(req);
}

unsigned ucp_proto_rndv_frag_max_elems(ucp_context_h context,
                                       ucs_memory_type_t frag_mem_type)
{
    const size_t max_mem = context->config.ext.rndv_frag_worker_max_mem;
    size_t frag_size;
    size_t max_frags;

    if ((max_mem == UCS_MEMUNITS_INF) || (max_mem == UCS_MEMUNITS_AUTO)) {
        return UINT_MAX;
    }

    frag_size = context->config.ext.rndv_frag_size[frag_mem_type];
    ucs_assert_always(frag_size > 0);

    /* One fragment is kept for PUT/GET and at least one is shared */
    max_frags = max_mem / frag_size;
    if (max_frags < 2) {
        ucs_warn("RNDV_FRAG_WORKER_MAX_MEM %zu is smaller than two %s "
                 "fragments (%zu each), using two fragments",
                 max_mem, ucs_memory_type_names[frag_mem_type], frag_size);
        return 2;
    }

    return ucs_min(max_frags, UINT_MAX);
}

unsigned ucp_proto_rndv_frag_shared_elems(ucp_context_h context,
                                          unsigned max_elems)
{
    const double ratio = context->config.ext.rndv_frag_rtr_ratio;
    unsigned shared;

    if (max_elems == UINT_MAX) {
        return max_elems;
    }

    /* Keep at least one fragment for PUT/GET and share at least one, see
     * ucp_proto_rndv_frag_max_elems() */
    ucs_assert(ratio < 1.0);
    ucs_assert(max_elems >= 2);
    shared = ucs_min((unsigned)(max_elems * ratio), max_elems - 1);
    return ucs_max(shared, 1);
}

ucs_status_t
ucp_proto_rndv_ack_init(const ucp_proto_common_init_params_t *init_params,
                        const char *name, double overhead,
                        ucp_proto_perf_t **perf_p,
                        ucp_proto_rndv_ack_priv_t *apriv)
{
    if (ucp_proto_rndv_init_params_is_ppln_frag(&init_params->super)) {
        /* Not sending ACK */
        apriv->lane = UCP_NULL_LANE;
        *perf_p     = NULL;
        return UCS_OK;
    }

    apriv->lane = ucp_proto_rndv_find_ctrl_lane(&init_params->super);
    if (apriv->lane == UCP_NULL_LANE) {
        return UCS_ERR_NO_ELEM;
    }

    return ucp_proto_rndv_ctrl_perf(init_params, apriv->lane, name,
                                    ucs_linear_func_make(overhead, 0),
                                    UCS_LINEAR_FUNC_ZERO, perf_p);
}

ucs_status_t
ucp_proto_rndv_bulk_init(const ucp_proto_multi_init_params_t *init_params,
                         const char *op_name, const char *ack_name,
                         ucp_proto_perf_t **perf_p,
                         ucp_proto_rndv_bulk_priv_t *rpriv)
{
    ucp_context_t *context        = init_params->super.super.worker->context;
    size_t rndv_align_thresh      = context->config.ext.rndv_align_thresh;
    ucp_proto_multi_priv_t *mpriv = &rpriv->mpriv;
    ucp_proto_perf_t *bulk_perf, *ack_perf;
    const char *proto_name;
    ucs_status_t status;

    status = ucp_proto_multi_init(init_params, op_name, &bulk_perf, mpriv);
    if (status != UCS_OK) {
        return status;
    }

    /* Adjust align split threshold by user configuration */
    mpriv->align_thresh = ucs_max(rndv_align_thresh,
                                  mpriv->align_thresh + mpriv->min_frag);

    status = ucp_proto_rndv_ack_init(&init_params->super, ack_name, 50e-9,
                                     &ack_perf, &rpriv->super);
    if (status != UCS_OK) {
        goto out_destroy_bulk_perf;
    }

    rpriv->frag_mem_type = init_params->super.reg_mem_info.type;
    rpriv->frag_sys_dev  = init_params->super.reg_mem_info.sys_dev;

    if (rpriv->super.lane == UCP_NULL_LANE) {
        /* Add perf without ACK in case of pipeline */
        *perf_p = bulk_perf;
        return UCS_OK;
    }

    proto_name = ucp_proto_id_field(init_params->super.super.proto_id, name);
    status     = ucp_proto_perf_aggregate2(proto_name, bulk_perf, ack_perf,
                                           perf_p);

    ucp_proto_perf_destroy(ack_perf);
out_destroy_bulk_perf:
    ucp_proto_perf_destroy(bulk_perf);
    return status;
}

size_t ucp_proto_rndv_common_pack_ack(void *dest, void *arg)
{
    ucp_request_t *req = arg;

    return ucp_proto_rndv_pack_ack(req, dest, req->send.state.dt_iter.length);
}

ucs_status_t ucp_proto_rndv_ats_complete(ucp_request_t *req)
{
    ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 1, UCP_DT_MASK_ALL);
    if (req->send.rndv.rkey != NULL) {
        ucp_proto_rndv_rkey_destroy(req);
    }

    return ucp_proto_rndv_recv_complete(req);
}

ucs_status_t ucp_proto_rndv_ats_progress(uct_pending_req_t *uct_req)
{
    ucp_request_t *req = ucs_container_of(uct_req, ucp_request_t, send.uct);

    return ucp_proto_rndv_ack_progress(req, req->send.proto_config->priv,
                                       UCP_AM_ID_RNDV_ATS,
                                       ucp_proto_rndv_common_pack_ack,
                                       ucp_proto_rndv_ats_complete);
}

void ucp_proto_rndv_bulk_query(const ucp_proto_query_params_t *params,
                               ucp_proto_query_attr_t *attr)
{
    const ucp_proto_rndv_bulk_priv_t *rpriv     = params->priv;
    ucp_proto_query_params_t multi_query_params = {
        .proto         = params->proto,
        .priv          = &rpriv->mpriv,
        .worker        = params->worker,
        .select_param  = params->select_param,
        .ep_config_key = params->ep_config_key,
        .msg_length    = params->msg_length
    };

    attr->max_msg_length = SIZE_MAX;
    attr->is_estimation  = 0;
    ucp_proto_multi_query_config(&multi_query_params, attr);
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_proto_rndv_send_reply,
                 (worker, req, op_id, op_attr_mask, op_flags, length,
                  rkey_buffer, rkey_length, sg_count),
                 ucp_worker_h worker, ucp_request_t *req,
                 ucp_operation_id_t op_id, uint32_t op_attr_mask,
                 uint8_t op_flags, size_t length, const void *rkey_buffer,
                 size_t rkey_length, uint8_t sg_count)
{
    ucp_ep_h ep                = req->send.ep;
    ucp_ep_config_t *ep_config = ucp_ep_config(ep);
    ucp_worker_cfg_index_t rkey_cfg_index;
    ucp_proto_select_param_t sel_param;
    ucp_proto_select_t *proto_select;
    ucs_sys_device_t sys_dev;
    ucs_status_t status;
    ucp_rkey_h rkey;

    ucs_assert((op_id >= UCP_OP_ID_RNDV_FIRST) &&
               (op_id < UCP_OP_ID_RNDV_LAST));

    if (rkey_length > 0) {
        sys_dev = req->send.state.dt_iter.mem_info.sys_dev;
        if (sys_dev == UCS_SYS_DEVICE_ID_UNKNOWN) {
            sys_dev = worker->context->alloc_md[UCS_MEMORY_TYPE_CUDA].sys_dev;
        }

        ucs_assert(rkey_buffer != NULL);
        /* Do not unpack rkeys from MDs with rkey_ptr capability, except
         * rkey_ptr_lane. Examples are: sysv and posix. Such keys, if packed,
         * are unpacked only once and cached in the peer_mem hash on ep. It is
         * done by the specific protocols (if selected) which use them.
         */
        status = ucp_ep_rkey_unpack_internal(
                ep, rkey_buffer, rkey_length, ep_config->key.reachable_md_map,
                ep_config->rndv.proto_rndv_rkey_skip_mds, sys_dev, 0, &rkey);
        if (status != UCS_OK) {
            goto err;
        }

        proto_select   = &ucp_rkey_config(worker, rkey)->proto_select;
        rkey_cfg_index = rkey->cfg_index;
    } else {
        /* No remote key, use endpoint protocols */
        proto_select   = &ep_config->proto_select;
        rkey_cfg_index = UCP_WORKER_CFG_INDEX_NULL;
        rkey           = NULL;
    }

    ucp_proto_select_param_init(&sel_param, op_id, op_attr_mask, op_flags,
                                req->send.state.dt_iter.dt_class,
                                &req->send.state.dt_iter.mem_info, sg_count);
    ucp_proto_select_param_set_registered(&sel_param, worker->context,
                                          &req->send.state.dt_iter);

    status = UCS_PROFILE_CALL(ucp_proto_request_lookup_proto, worker, ep, req,
                              proto_select, rkey_cfg_index, &sel_param, length);
    if (status != UCS_OK) {
        goto err_destroy_rkey;
    }

    req->send.rndv.rkey        = rkey;
    /* Caching rkey_buffer pointer for later unpacking of shm keys in
     * rkey_ptr mtype ppln protocol. */
    req->send.rndv.rkey_buffer = rkey_buffer;
    ucp_proto_rndv_req_fc_init(req);

    ucp_trace_req(req,
                  "%s rva 0x%" PRIx64 " length %zd rreq_id 0x%" PRIx64
                  " with protocol %s",
                  ucp_operation_names[ucp_proto_select_op_id(&sel_param)],
                  req->send.rndv.remote_address, length,
                  req->send.rndv.remote_req_id,
                  req->send.proto_config->proto->name);
    return UCS_OK;

err_destroy_rkey:
    if (rkey != NULL) {
        ucp_rkey_destroy(rkey);
    }
err:
    return status;
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_check_rkey_length(uint64_t address, size_t rkey_length,
                                 const char *title)
{
    ucs_assertv((ssize_t)rkey_length >= 0, "%s rkey_length=%zd", title,
                (ssize_t)rkey_length);
    ucs_assertv((address != 0) == (rkey_length > 0),
                "%s rts->address=0x%" PRIx64 " rkey_length=%zu", title, address,
                rkey_length);
}

UCS_PROFILE_FUNC_VOID(ucp_proto_rndv_receive_start,
                      (worker, recv_req, rts, rkey_buffer, rkey_length),
                      ucp_worker_h worker, ucp_request_t *recv_req,
                      const ucp_rndv_rts_hdr_t *rts, const void *rkey_buffer,
                      size_t rkey_length)
{
    ucp_operation_id_t op_id;
    ucs_status_t status;
    ucp_request_t *req;
    uint8_t op_flags;
    uint8_t sg_count;
    ucp_ep_h ep;

    UCP_WORKER_GET_VALID_EP_BY_ID(&ep, worker, rts->sreq.ep_id, {
        ucp_datatype_iter_cleanup(&recv_req->recv.dt_iter, 1, UCP_DT_MASK_ALL);
        ucp_proto_rndv_recv_req_complete(recv_req, UCS_ERR_CANCELED);
        return;
    }, "RTS on non-existing endpoint");

    req = ucp_request_get(worker);
    if (req == NULL) {
        ucs_error("failed to allocate rendezvous reply");
        ucp_datatype_iter_cleanup(&recv_req->recv.dt_iter, 1, UCP_DT_MASK_ALL);
        ucp_proto_rndv_recv_req_complete(recv_req, UCS_ERR_NO_MEMORY);
        return;
    }

    /* Initialize send request */
    ucp_proto_request_send_init(req, ep, 0);
    req->send.rndv.remote_req_id  = rts->sreq.req_id;
    req->send.rndv.remote_address = rts->address;
    req->send.rndv.offset         = 0;
    ucp_request_set_super(req, recv_req);

    if (ucs_likely(rts->size <= recv_req->recv.dt_iter.length)) {
        ucp_proto_rndv_check_rkey_length(rts->address, rkey_length, "rts");
        op_id            = UCP_OP_ID_RNDV_RECV;
        recv_req->status = UCS_OK;
        UCS_PROFILE_CALL_VOID(ucp_datatype_iter_move, &req->send.state.dt_iter,
                              &recv_req->recv.dt_iter, rts->size, &sg_count);
    } else {
        /* Short receive: complete with error, and send reply to sender */
        rkey_length      = 0; /* Override rkey length to disable data fetch */
        op_id            = UCP_OP_ID_RNDV_RECV_DROP;
        recv_req->status = UCS_ERR_MESSAGE_TRUNCATED;
        ucp_datatype_iter_cleanup(&recv_req->recv.dt_iter, 1, UCP_DT_MASK_ALL);
        ucp_datatype_iter_init_null(&req->send.state.dt_iter, rts->size,
                                    &sg_count);
    }

    op_flags = ucp_proto_rndv_shm_pipeline_force_enabled(worker->context) ?
               ucp_proto_rndv_rts_tag_op_flags(rts->opcode) : 0;
    status   = ucp_proto_rndv_send_reply(
            worker, req, op_id, recv_req->recv.op_attr, op_flags, rts->size,
            rkey_buffer, rkey_length, sg_count);
    if (status != UCS_OK) {
        ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 1, UCP_DT_MASK_ALL);
        ucs_mpool_put(req);
        ucp_proto_rndv_recv_req_complete(recv_req, status);
        return;
    }

#if ENABLE_DEBUG_DATA
    recv_req->recv.proto_rndv_config  = req->send.proto_config;
    recv_req->recv.proto_rndv_request = req;
#endif

    UCS_PROFILE_CALL_VOID(ucp_request_send, req);
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_proto_rndv_send_start,
                 (worker, req, op_attr_mask, op_flags, rtr, rkey_buffer,
                  rkey_length, sg_count),
                 ucp_worker_h worker, ucp_request_t *req, uint32_t op_attr_mask,
                 uint8_t op_flags, const ucp_rndv_rtr_hdr_t *rtr,
                 const void *rkey_buffer, size_t rkey_length, uint8_t sg_count)
{
    ucs_status_t status;

    ucp_proto_rndv_check_rkey_length(rtr->address, rkey_length, "rtr");
    req->send.rndv.remote_address = rtr->address;
    req->send.rndv.remote_req_id  = rtr->rreq_id;
    req->send.rndv.offset         = rtr->offset;

    ucs_assert(rtr->size == req->send.state.dt_iter.length);
    status = ucp_proto_rndv_send_reply(
            worker, req, UCP_OP_ID_RNDV_SEND, op_attr_mask, op_flags, rtr->size,
            rkey_buffer, rkey_length, sg_count);
    if (status != UCS_OK) {
        return status;
    }

    UCS_PROFILE_CALL_VOID(ucp_request_send, req);
    return UCS_OK;
}

static void ucp_proto_rndv_send_complete_one(void *request, ucs_status_t status,
                                             void *user_data)
{
    ucp_request_t *freq = (ucp_request_t*)request - 1;
    ucp_request_t *req;

    req = ucp_request_user_data_get_super(request, user_data);

    if (!ucp_proto_rndv_frag_complete(req, freq, "rndv_send")) {
        return;
    }

    ucp_send_request_id_release(req);
    ucp_proto_rndv_request_zcopy_complete(req, status);
}

static void
ucp_proto_rndv_rtr_req_send_complete(void *request,
                                     ucs_status_t UCS_V_UNUSED status,
                                     void *UCS_V_UNUSED user_data)
{
    ucp_request_t *req = (ucp_request_t*)request - 1;

    ucp_request_put(req);
}

static void
ucp_proto_rndv_rtr_req_send_atp_err(ucp_ep_h ep,
                                    ucs_ptr_map_key_t remote_req_id,
                                    ucs_status_t status)
{
    ucp_request_t *req;

    req = ucp_request_get(ep->worker);
    if (req == NULL) {
        ucs_error("failed to allocate RNDV RTR_REQ error ATP");
        return;
    }

    req->send.ep = ep;
    req->flags   = 0;
    ucp_rndv_req_send_ack(req, 0, remote_req_id, status, UCP_AM_ID_RNDV_ATP,
                          "send_atp_err");
}

static void
ucp_proto_rndv_rtr_req_sreq_init(ucp_ep_h ep, ucp_request_t *req,
                                 const ucp_rndv_rtr_req_hdr_t *rtr_req)
{
    const ucp_rndv_rtr_hdr_t *rtr = &rtr_req->super;
    ucp_memory_info_t mem_info;

    ucp_proto_rndv_memory_detect(ep->worker->context, rtr_req->address,
                                 rtr->size, rtr_req->mem_type, rtr_req->sys_dev,
                                 &mem_info);

    ucp_proto_request_send_init(req, ep,
                                UCP_REQUEST_FLAG_RNDV_SEND_INTERNAL);
    ucp_request_set_callback(req, send.cb,
                             ucp_proto_rndv_rtr_req_send_complete);
    req->send.buffer              = (void*)(uintptr_t)rtr_req->address;
    req->send.length              = rtr->size;
    req->send.mem_type            = mem_info.type;
    req->send.rndv.remote_req_id  = rtr->rreq_id;
    req->send.rndv.rkey           = NULL;
    req->send.rndv.remote_address = rtr_req->address;
    ucp_datatype_iter_init_contig(&req->send.state.dt_iter,
                                  (void*)(uintptr_t)rtr_req->address,
                                  rtr->size, &mem_info);
}

static ucs_status_t
ucp_proto_rndv_handle_rtr_req(ucp_worker_h worker, void *data, size_t length)
{
    const ucp_rndv_rtr_req_hdr_t *rtr_req = data;
    const void *rkey_buffer;
    ucp_request_t *req;
    ucs_status_t status;
    ucp_ep_h ep;

    if (length < sizeof(*rtr_req)) {
        return UCS_ERR_MESSAGE_TRUNCATED;
    }

    UCP_WORKER_GET_EP_BY_ID(&ep, worker, rtr_req->req.ep_id, return UCS_OK,
                            "RNDV RTR_REQ");

    req = ucp_request_get(worker);
    if (req == NULL) {
        ucs_error("failed to allocate RNDV RTR_REQ send request");
        ucp_proto_rndv_rtr_req_send_atp_err(ep, rtr_req->super.rreq_id,
                                            UCS_ERR_NO_MEMORY);
        return UCS_OK;
    }

    rkey_buffer = rtr_req + 1;
    ucp_proto_rndv_rtr_req_sreq_init(ep, req, rtr_req);
    status = ucp_proto_rndv_send_start(worker, req, 0, 0, &rtr_req->super,
                                       rkey_buffer,
                                       length - sizeof(*rtr_req), 1);
    if (status != UCS_OK) {
        ucp_proto_rndv_rtr_req_send_atp_err(ep, rtr_req->super.rreq_id,
                                            status);
        ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 1,
                                  UCP_DT_MASK_ALL);
        ucp_request_put(req);
    }

    return UCS_OK;
}

ucs_status_t
ucp_proto_rndv_handle_rtr(void *arg, void *data, size_t length, unsigned flags)
{
    ucp_worker_h worker           = arg;
    const ucp_rndv_rtr_hdr_t *rtr = data;
    const ucp_proto_select_param_t *select_param;
    ucp_request_t *req, *freq;
    uint32_t op_attr_mask;
    uint8_t op_flags;
    int is_offloaded;
    ucs_status_t status;
    uint8_t sg_count;

    if (length < sizeof(*rtr)) {
        return UCS_ERR_MESSAGE_TRUNCATED;
    }

    if (rtr->sreq_id == UCS_PTR_MAP_KEY_INVALID) {
        return ucp_proto_rndv_handle_rtr_req(worker, data, length);
    }

    UCP_SEND_REQUEST_GET_BY_ID(&req, worker, rtr->sreq_id, 0, return UCS_OK,
                               "RTR %p", rtr);

    ucp_trace_req(req, "recv RTR offset %zu length %zu/%zu req %p", rtr->offset,
                  rtr->size, req->send.state.dt_iter.length, req);

    is_offloaded = req->flags & UCP_REQUEST_FLAG_OFFLOADED;
    if (is_offloaded) {
        ucp_tag_offload_cancel_rndv(req);
        ucs_assert(!ucp_ep_use_indirect_id(req->send.ep));
    }

    /* RTR covers the whole send request - use the send request directly */
    ucs_assert(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED);

    select_param = &req->send.proto_config->select_param;
    op_attr_mask = ucp_proto_select_op_attr_unpack(select_param->op_attr);
    if (is_offloaded) {
        op_flags = ucp_proto_rndv_shm_pipeline_force_enabled(worker->context) ?
                   UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV : 0;
    } else {
        const ucp_proto_rndv_ctrl_priv_t *rpriv = req->send.proto_config->priv;

        op_flags = rpriv->remote_op_flags;
    }

    if (rtr->size == req->send.state.dt_iter.length) {
        /* RTR covers the whole send request - use the send request directly */
        ucs_assert(rtr->offset == 0);

        ucp_send_request_id_release(req);
        ucp_datatype_iter_rewind(&req->send.state.dt_iter, UCP_DT_MASK_ALL);
        req->flags &= ~UCP_REQUEST_FLAG_PROTO_INITIALIZED;

        sg_count = select_param->sg_count;
        status   = ucp_proto_rndv_send_start(worker, req, op_attr_mask,
                                             op_flags, rtr, rtr + 1,
                                             length - sizeof(*rtr), sg_count);
        if (status != UCS_OK) {
            goto err_request_fail;
        }
    } else {
        ucs_assertv(req->send.state.dt_iter.dt_class == UCP_DATATYPE_CONTIG,
                    "fragmented rendezvous is not supported with datatype %s",
                    ucp_datatype_class_names[req->send.state.dt_iter.dt_class]);

        /* Partial RTR, its "offset" and "size" fields specify part to send */
        status = ucp_proto_rndv_frag_request_alloc(worker, req, &freq);
        if (status != UCS_OK) {
            goto err_request_fail;
        }

        /* When this fragment is completed, count total size and complete the
           super request if needed */
        ucp_request_set_callback(freq, send.cb,
                                 ucp_proto_rndv_send_complete_one);

        ucp_datatype_iter_slice(&req->send.state.dt_iter, rtr->offset,
                                rtr->size, &freq->send.state.dt_iter);

        /* Send rendezvous fragment, when it's completed update 'remaining'
         * and complete 'req' when it reaches zero
         * TODO can rndv/ppln be selected here (and not just single frag)?
         */
        status = ucp_proto_rndv_send_start(worker, freq,
                                           op_attr_mask |
                                           UCP_OP_ATTR_FLAG_MULTI_SEND,
                                           op_flags, rtr, rtr + 1,
                                           length - sizeof(*rtr), 1);
        if (status != UCS_OK) {
            goto err_put_freq;
        }
    }

    return UCS_OK;

err_put_freq:
    ucp_request_put(freq);
err_request_fail:
    ucp_proto_request_abort(req, status);
    return UCS_OK;
}

void ucp_proto_rndv_bulk_request_init_lane_idx(
        ucp_request_t *req, const ucp_proto_rndv_bulk_priv_t *rpriv)
{
    size_t total_length = ucp_proto_rndv_request_total_length(req);
    size_t max_frag_sum = rpriv->mpriv.max_frag_sum;
    const ucp_proto_multi_lane_priv_t *lpriv;
    size_t end_offset, rel_offset;
    ucp_lane_index_t lane_idx;

    lane_idx = 0;
    if (ucs_likely(total_length < max_frag_sum)) {
        /* Size is smaller than frag sum - scale the total length by the weight
           of each lane */
        do {
            lpriv      = &rpriv->mpriv.lanes[lane_idx++];
            end_offset = ucp_proto_multi_scaled_length(lpriv->weight_sum,
                                                       total_length);
        } while (req->send.rndv.offset >= end_offset);
    } else {
        /* Find the lane which needs to send the current fragment */
        rel_offset = req->send.rndv.offset % rpriv->mpriv.max_frag_sum;
        do {
            lpriv = &rpriv->mpriv.lanes[lane_idx++];
        } while (rel_offset >= lpriv->max_frag_sum);
    }

    req->send.multi_lane_idx = lane_idx - 1;
}

void ucp_proto_rndv_stub_abort(ucp_request_t *req, ucs_status_t status)
{
    /* FIXME: Proper abort functionality is not implemented yet.
     * This stub function is used to advertise error-handling capability for
     * pipeline protocols, but proper implementation is to be done */
    ucs_diag("aborting rendezvous request %p with status %s. This may lead to "
             "data corruption, since invalidation workflow isn't implemented",
             req, ucs_status_string(status));
    ucp_invoke_uct_completion(&req->send.state.uct_comp, status);
}
