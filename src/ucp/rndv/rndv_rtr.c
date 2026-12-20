/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2021-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "proto_rndv.inl"
#include "rndv_mtype.inl"

#include <ucp/proto/proto_debug.h>
#include <ucp/proto/proto_init.h>
#include <ucp/proto/proto_single.inl>
#include <ucp/rma/rma_rndv.h>

#include <string.h>


/**
 * RTR protocol callback, which is called when all incoming data is filled to
 * the request send buffer.
 *
 * @param in_buffer Whether data is already in user buffer (dt_iter), or in the
 * buffer that we published as the remote address.
 */
typedef void (*ucp_proto_rndv_rtr_data_received_cb_t)(ucp_request_t *req,
                                                      int in_buffer);

typedef struct {
    ucp_proto_rndv_ctrl_priv_t            super;
    uct_pack_callback_t                   pack_cb;
    ucp_proto_rndv_rtr_data_received_cb_t data_received;
} ucp_proto_rndv_rtr_priv_t;

typedef struct {
    ucp_proto_rndv_rtr_priv_t super;
    ucs_memory_type_t         frag_mem_type;
    ucs_sys_device_t          frag_sys_dev;
} ucp_proto_rndv_rtr_mtype_priv_t;


static size_t ucp_proto_rndv_rtr_req_pack(void *dest, void *arg);


static UCS_F_ALWAYS_INLINE void
ucp_proto_rtr_common_request_init(ucp_request_t *req)
{
    ucp_send_request_id_alloc(req);
    req->send.state.completed_size = 0;
}

static size_t ucp_proto_rndv_rtr_max_size(ucp_request_t *req)
{
    const ucp_proto_rndv_rtr_priv_t *rpriv = req->send.proto_config->priv;

    return sizeof(ucp_rndv_rtr_hdr_t) + rpriv->super.packed_rkey_size;
}

static size_t ucp_proto_rndv_rtr_req_max_size(ucp_request_t *req)
{
    const ucp_proto_rndv_rtr_priv_t *rpriv = req->send.proto_config->priv;

    return sizeof(ucp_rndv_rtr_req_hdr_t) + rpriv->super.packed_rkey_size;
}

static ucs_status_t ucp_proto_rndv_rtr_common_send(ucp_request_t *req)
{
    const ucp_proto_rndv_rtr_priv_t *rpriv = req->send.proto_config->priv;
    ucp_worker_h UCS_V_UNUSED worker       = req->send.ep->worker;
    ucp_ep_h ep                            = req->send.ep;
    ucp_request_t *recv_req                = NULL;
    uct_pack_callback_t pack_cb;
    size_t max_rtr_size;
    ucs_status_t status;

    if (req->flags & UCP_REQUEST_FLAG_RNDV_GET_REQ) {
        pack_cb      = ucp_proto_rndv_rtr_req_pack;
        max_rtr_size = ucp_proto_rndv_rtr_req_max_size(req);
        recv_req     = ucp_rma_rndv_flush_open(req);
    } else {
        pack_cb      = rpriv->pack_cb;
        max_rtr_size = ucp_proto_rndv_rtr_max_size(req);
    }

    status = ucp_proto_am_bcopy_single_send(req, UCP_AM_ID_RNDV_RTR,
                                            rpriv->super.lane, pack_cb, req,
                                            max_rtr_size, 0);
    ucp_rma_rndv_flush_close(recv_req, ep, status);

    return ucp_proto_single_status_handle(req, 0, NULL, rpriv->super.lane,
                                          status);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_rtr_hdr_pack(ucp_request_t *req, ucp_rndv_rtr_hdr_t *rtr,
                            void *buffer)
{
    rtr->sreq_id = req->send.rndv.remote_req_id;
    rtr->rreq_id = ucp_send_request_get_id(req);
    rtr->size    = req->send.state.dt_iter.length;
    rtr->offset  = req->send.rndv.offset;
    rtr->address = (uintptr_t)buffer;
    ucs_assert(rtr->size > 0);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_rtr_common_complete(ucp_request_t *req, unsigned dt_mask)
{
    ucp_datatype_iter_cleanup(&req->send.state.dt_iter, 1, dt_mask);
    if (req->send.rndv.rkey != NULL) {
        ucp_proto_rndv_rkey_destroy(req);
    }

    ucp_proto_rndv_recv_complete(req);
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_rtr_data_received(ucp_request_t *req, int in_buffer)
{
    ucp_send_request_id_release(req);
    ucp_proto_rndv_rtr_common_complete(req, UCP_DT_MASK_ALL);
}

static size_t ucp_proto_rndv_rtr_pack_without_rkey(void *dest, void *arg)
{
    ucp_rndv_rtr_hdr_t *rtr = dest;
    ucp_request_t *req      = arg;

    ucp_proto_rndv_rtr_hdr_pack(req, rtr, NULL);

    return sizeof(*rtr);
}

static size_t ucp_proto_rndv_rtr_pack_with_rkey(void *dest, void *arg)
{
    ucp_rndv_rtr_hdr_t *rtr            = dest;
    ucp_request_t *req                 = arg;
    const ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    const ucp_proto_rndv_rtr_priv_t *rpriv;
    size_t rkey_size;

    rpriv = req->send.proto_config->priv;

    ucs_assert(dt_iter->dt_class == UCP_DATATYPE_CONTIG);

    ucp_proto_rndv_rtr_hdr_pack(req, rtr, dt_iter->type.contig.buffer);

    rkey_size = ucp_proto_request_pack_rkey(req, rpriv->super.md_map,
                                            rpriv->super.sys_dev_map,
                                            rpriv->super.sys_dev_distance,
                                            rtr + 1);
    /* The precomputed rkey size is an upper bound: actual packing may leave
     * out unavailable MDs or sysdev distance records. */
    ucs_assertv(rkey_size <= rpriv->super.packed_rkey_size,
                "rkey_size=%zu exp=%zu", rkey_size,
                rpriv->super.packed_rkey_size);

    return sizeof(*rtr) + rkey_size;
}

static size_t ucp_proto_rndv_rtr_req_pack(void *dest, void *arg)
{
    ucp_request_t *req                      = arg;
    ucp_rndv_rtr_req_hdr_t *rtr_req         = dest;
    const ucp_proto_rndv_rtr_priv_t *rpriv  = req->send.proto_config->priv;
    ucp_rkey_config_t *rkey_config;
    void *rkey_src, *rkey_dst;
    size_t rkey_size, packed_size;

    ucs_assert(req->send.rndv.rkey != NULL);
    rkey_config = ucp_rkey_config(req->send.ep->worker,
                                  req->send.rndv.rkey);

    packed_size = rpriv->pack_cb(&rtr_req->super, req);
    rkey_size   = packed_size - sizeof(rtr_req->super);
    if (rkey_size > 0) {
        rkey_src = UCS_PTR_BYTE_OFFSET(rtr_req, sizeof(rtr_req->super));
        rkey_dst = UCS_PTR_BYTE_OFFSET(rtr_req, sizeof(*rtr_req));
        memmove(rkey_dst, rkey_src, rkey_size);
    }

    rtr_req->super.sreq_id = UCS_PTR_MAP_KEY_INVALID;
    rtr_req->super.offset  = 0;
    rtr_req->req.ep_id     = ucp_send_request_get_ep_remote_id(req);
    rtr_req->req.req_id    = UCS_PTR_MAP_KEY_INVALID;
    rtr_req->address       = req->send.rndv.remote_address;
    rtr_req->sys_dev       = rkey_config->key.sys_dev;
    rtr_req->mem_type      = req->send.rndv.rkey->mem_type;

    return sizeof(*rtr_req) + rkey_size;
}

static ucs_status_t ucp_proto_rndv_rtr_progress(uct_pending_req_t *self)
{
    ucp_request_t *req   = ucs_container_of(self, ucp_request_t, send.uct);
    ucp_worker_t *worker = req->send.ep->worker;
    const ucp_proto_rndv_rtr_priv_t *rpriv = req->send.proto_config->priv;
    ucs_status_t status;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        status = ucp_datatype_iter_mem_reg(worker->context,
                                           &req->send.state.dt_iter,
                                           rpriv->super.md_map,
                                           UCT_MD_MEM_ACCESS_REMOTE_PUT |
                                           UCT_MD_MEM_FLAG_HIDE_ERRORS,
                                           UCP_DT_MASK_ALL);
        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        ucp_proto_rtr_common_request_init(req);
        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    status = ucp_proto_rndv_rtr_common_send(req);
    if (status == UCS_OK) {
        UCP_WORKER_STAT_RNDV(worker, RTR, +1);
    }

    return status;
}

static double
ucp_proto_rndv_rtr_overhead(const ucp_proto_rndv_ctrl_init_params_t *params)
{
    const ucp_proto_init_params_t *init_params = &params->super.super;
    ucp_worker_h worker                        = init_params->worker;
    double overhead                            =
            worker->context->config.ext.proto_overhead_rndv_rtr;
    ucp_rsc_index_t rsc_index;
    uint64_t flags;

    if (!worker->context->config.rndv_rtr_overhead_auto ||
        (params->lane == UCP_NULL_LANE)) {
        return overhead;
    }

    rsc_index = ucp_proto_common_get_rsc_index(init_params, params->lane);
    flags     = ucp_worker_iface_get_perf_attr_flags(
            ucp_worker_iface(worker, rsc_index));
    return (flags & UCT_PERF_ATTR_FLAGS_AM_RTR_OVERHEAD) ? 320e-9 : overhead;
}

static void ucp_proto_rndv_rtr_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_context_h context                   = init_params->worker->context;
    ucp_proto_rndv_ctrl_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.cfg_thresh    = ucp_proto_rndv_cfg_thresh(init_params,
                               UCS_BIT(UCP_RNDV_MODE_PUT_ZCOPY) |
                               UCS_BIT(UCP_RNDV_MODE_AM)),
        .super.cfg_priority  = 80,
        .super.min_length    = 1,
        .super.max_length    = SIZE_MAX,
        .super.min_frag_offs = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t, cap.am.max_bcopy),
        .super.max_iov_offs  = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.hdr_size      = sizeof(ucp_rndv_rtr_hdr_t),
        .super.send_op       = UCT_EP_OP_AM_BCOPY,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING,
        .super.exclude_map   = 0,
        .super.reg_mem_info  = ucp_proto_common_select_param_mem_info(
                                                     init_params->select_param),
        .remote_op_id        = UCP_OP_ID_RNDV_SEND,
        .remote_op_flags     = ucp_proto_rndv_shm_pipeline_force_enabled(
                                       context) ?
                               (ucp_proto_select_op_flags(
                                        init_params->select_param) &
                                UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV) : 0,
        .flags               = 0,
        .lane                = ucp_proto_rndv_find_ctrl_lane(init_params),
        .perf_bias           = 0.0,
        .ctrl_msg_name       = UCP_PROTO_RNDV_RTR_NAME,
        .md_map              = 0
    };
    ucp_proto_rndv_rtr_priv_t rpriv;

    if (!ucp_proto_rndv_op_check(init_params, UCP_OP_ID_RNDV_RECV, 0)) {
        return;
    }

    if (init_params->select_param->dt_class == UCP_DATATYPE_CONTIG) {
        rpriv.pack_cb = ucp_proto_rndv_rtr_pack_with_rkey;
    } else {
        rpriv.pack_cb = ucp_proto_rndv_rtr_pack_without_rkey;
    }
    rpriv.data_received   = ucp_proto_rndv_rtr_data_received;
    params.super.overhead = ucp_proto_rndv_rtr_overhead(&params);

    ucp_proto_rndv_ctrl_probe(&params, &rpriv, sizeof(rpriv));
}

static void ucp_proto_rndv_rtr_query(const ucp_proto_query_params_t *params,
                                     ucp_proto_query_attr_t *attr)
{
    const ucp_proto_rndv_ctrl_priv_t *rpriv = params->priv;

    ucp_proto_config_query(params->worker, &rpriv->remote_proto_config,
                           params->msg_length, attr);
    attr->is_estimation = 1;
    attr->lane_map      = UCS_BIT(rpriv->lane);
}

static void ucp_proto_rndv_rtr_abort_super(void *request, ucs_status_t status,
                                           void *user_data)
{
    ucp_request_t *req = (ucp_request_t*)request - 1;
    ucp_proto_rndv_recv_complete(req);
}

static void ucp_proto_rndv_rtr_abort(ucp_request_t *req, ucs_status_t status)
{
    const ucp_proto_rndv_rtr_priv_t *rpriv = req->send.proto_config->priv;
    ucp_request_t *rreq                    = ucp_request_get_super(req);

    rreq->status = status;
    ucp_request_set_callback(req, send.cb, ucp_proto_rndv_rtr_abort_super);

    if (ucp_request_memh_invalidate(req, status)) {
        if (req->send.rndv.rkey != NULL) {
            ucp_proto_rndv_rkey_destroy(req);
        }
        ucp_proto_request_zcopy_id_reset(req);
        return;
    }

    rpriv->data_received(req, 0);
}

ucp_proto_t ucp_rndv_rtr_proto = {
    .name     = "rndv/rtr",
    .desc     = NULL,
    .flags    = 0,
    .dt_mask  = UCP_PROTO_DT_MASK_DEFAULT,
    .probe    = ucp_proto_rndv_rtr_probe,
    .query    = ucp_proto_rndv_rtr_query,
    .progress = {ucp_proto_rndv_rtr_progress},
    .abort    = ucp_proto_rndv_rtr_abort,
    .reset    = ucp_proto_request_zcopy_id_reset
};

static size_t ucp_proto_rndv_rtr_mtype_pack(void *dest, void *arg)
{
    ucp_rndv_rtr_hdr_t *rtr                = dest;
    ucp_request_t *req                     = arg;
    const ucp_proto_rndv_rtr_priv_t *rpriv = req->send.proto_config->priv;
    ucp_md_map_t md_map                    = rpriv->super.md_map;
    ucp_mem_desc_t *mdesc                  = req->send.rndv.mdesc;
    ucp_memory_info_t mem_info;
    ssize_t packed_rkey_size;

    ucs_assert(mdesc != NULL);
    ucp_proto_rndv_rtr_hdr_pack(req, rtr, mdesc->ptr);

    ucs_assert(ucs_test_all_flags(mdesc->memh->md_map, md_map));

    /* Pack remote key for the fragment */
    mem_info.type    = mdesc->memh->mem_type;
    mem_info.sys_dev = UCS_SYS_DEVICE_ID_UNKNOWN;
    mem_info.flags   = mdesc->memh->mem_flags;
    packed_rkey_size = ucp_rkey_pack_memh(req->send.ep->worker->context, md_map,
                                          mdesc->memh, mdesc->ptr,
                                          req->send.state.dt_iter.length,
                                          &mem_info, 0, NULL, 0, 0, rtr + 1);
    if (packed_rkey_size < 0) {
        ucs_error("failed to pack remote key: %s",
                  ucs_status_string((ucs_status_t)packed_rkey_size));
        packed_rkey_size = 0;
    }

    return sizeof(*rtr) + packed_rkey_size;
}

static UCS_F_ALWAYS_INLINE void
ucp_proto_rndv_rtr_mtype_complete(ucp_request_t *req, int abort)
{
    if (!abort || (req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        ucp_proto_rndv_mtype_mdesc_release(req);
    }

    if (ucp_proto_rndv_request_is_ppln_frag(req)) {
        ucp_proto_rndv_ppln_recv_frag_complete(req, 0, abort);
    } else {
        ucp_proto_rndv_rtr_common_complete(req, UCS_BIT(UCP_DATATYPE_CONTIG));
    }
}

static void
ucp_proto_rndv_rtr_mtype_abort(ucp_request_t *req, ucs_status_t status)
{
    ucp_request_t *super_req = ucp_request_get_super(req);

    ucp_proto_rndv_mtype_fc_cancel(req, UCP_WORKER_RNDV_FC_OP_RTR);
    super_req->status = status;

    /* When pipeline is used, there is a top-level 'recv' request that we also
     * need to abort */
    if (ucp_proto_rndv_request_is_ppln_frag(req)) {
        ucp_request_get_super(super_req)->status = status;
    }

    /*TODO: Invalidate memh */
    ucp_send_request_id_release(req);
    ucp_proto_rndv_rtr_mtype_complete(req, 1);
}

static ucs_status_t ucp_proto_rndv_rtr_mtype_reset(ucp_request_t *req)
{
    ucp_proto_rndv_mtype_fc_cancel(req, UCP_WORKER_RNDV_FC_OP_RTR);

    if (req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED) {
        ucp_proto_rndv_mtype_mdesc_release(req);
    }

    return ucp_proto_request_zcopy_id_reset(req);
}

static void ucp_proto_rndv_rtr_mtype_copy_completion(uct_completion_t *uct_comp)
{
    ucp_request_t *req = ucs_container_of(uct_comp, ucp_request_t,
                                          send.state.uct_comp);
    ucp_proto_rndv_rtr_mtype_complete(req, 0);
}

static void
ucp_proto_rndv_rtr_mtype_data_received(ucp_request_t *req, int in_buffer)
{
    ucp_send_request_id_release(req);
    if (in_buffer) {
        /* Data was already placed in user buffer because the sender responded
           with RNDV_DATA packets */
        ucp_proto_rndv_rtr_mtype_complete(req, 0);
    } else {
        /* Data was not placed in user buffer, which means it was placed to
           the remote address we published - the rendezvous fragment */
        ucp_proto_rndv_mdesc_mtype_copy(
                req, uct_ep_put_zcopy, ucp_proto_rndv_rtr_mtype_copy_completion,
                "out to");
    }
}

static ucs_status_t ucp_proto_rndv_rtr_mtype_progress(uct_pending_req_t *self)
{
    ucp_request_t *req = ucs_container_of(self, ucp_request_t, send.uct);
    const ucp_proto_rndv_rtr_mtype_priv_t *rpriv;
    ucs_status_t status;

    if (!(req->flags & UCP_REQUEST_FLAG_PROTO_INITIALIZED)) {
        rpriv = req->send.proto_config->priv;

        /* Try to allocate a staging buffer. If the mpool quota is exhausted
         * the request is queued and will be rescheduled later. */
        status = ucp_proto_rndv_mtype_request_init(req, rpriv->frag_mem_type,
                                                   rpriv->frag_sys_dev,
                                                   UCP_WORKER_RNDV_FC_OP_RTR);
        if (status == UCS_ERR_NO_RESOURCE) {
            return UCS_OK;
        }

        if (status != UCS_OK) {
            ucp_proto_request_abort(req, status);
            return UCS_OK;
        }

        ucp_proto_rtr_common_request_init(req);
        req->flags |= UCP_REQUEST_FLAG_PROTO_INITIALIZED;
    }

    status = ucp_proto_rndv_rtr_common_send(req);
    if (status == UCS_OK) {
        UCP_WORKER_STAT_RNDV(req->send.ep->worker, RTR_MTYPE, +1);
    }

    return status;
}

static void
ucp_proto_rndv_rtr_mtype_probe(const ucp_proto_init_params_t *init_params)
{
    ucp_context_h context                    = init_params->worker->context;
    ucp_proto_rndv_ctrl_init_params_t params = {
        .super.super         = *init_params,
        .super.latency       = 0,
        .super.cfg_thresh    = ucp_proto_rndv_cfg_thresh(init_params,
                               UCS_BIT(UCP_RNDV_MODE_PUT_PIPELINE)),
        .super.cfg_priority  = 80,
        .super.min_length    = 1,
        .super.min_frag_offs = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.max_frag_offs = ucs_offsetof(uct_iface_attr_t, cap.am.max_bcopy),
        .super.max_iov_offs  = UCP_PROTO_COMMON_OFFSET_INVALID,
        .super.hdr_size      = sizeof(ucp_rndv_rtr_hdr_t),
        .super.send_op       = UCT_EP_OP_AM_BCOPY,
        .super.memtype_op    = UCT_EP_OP_LAST,
        .super.flags         = UCP_PROTO_COMMON_INIT_FLAG_ERR_HANDLING |
                               UCP_PROTO_COMMON_INIT_FLAG_REGISTERED_BUFFER,
        .super.exclude_map   = 0,
        .remote_op_id        = UCP_OP_ID_RNDV_SEND,
        .remote_op_flags     = ucp_proto_rndv_shm_pipeline_force_enabled(
                                       context) ?
                               (ucp_proto_select_op_flags(
                                        init_params->select_param) &
                                UCP_PROTO_SELECT_OP_FLAG_TAG_RNDV) : 0,
        .flags               = 0,
        .lane                = ucp_proto_rndv_find_ctrl_lane(init_params),
        .perf_bias           = 0.0,
        .ctrl_msg_name       = UCP_PROTO_RNDV_RTR_NAME,
    };
    ucs_memory_type_t frag_mem_type;
    ucp_proto_rndv_rtr_mtype_priv_t rpriv;
    ucp_memory_info_t select_mem_info;
    ucp_md_map_t dummy_md_map;
    ucp_md_index_t md_index;
    ucs_status_t status;

    if (!ucp_proto_rndv_op_check(init_params, UCP_OP_ID_RNDV_RECV, 1) ||
        (init_params->rkey_cfg_index == UCP_WORKER_CFG_INDEX_NULL)) {
        return;
    }

    params.super.overhead = ucp_proto_rndv_rtr_overhead(&params);
    ucs_for_each_bit(frag_mem_type, context->config.ext.rndv_frag_mem_types) {
        status = ucp_proto_rndv_mtype_init(init_params, frag_mem_type,
                                           &dummy_md_map,
                                           &params.super.max_length);
        if (status != UCS_OK) {
            continue;
        }

        status = ucp_mm_get_alloc_md_index(context, frag_mem_type,
                                           init_params->select_param->sys_dev,
                                           &md_index,
                                           &params.super.reg_mem_info);
        if ((status == UCS_OK) && (md_index != UCP_NULL_RESOURCE)) {
            params.md_map = UCS_BIT(md_index);
        } else if (frag_mem_type == UCS_MEMORY_TYPE_HOST) {
            params.md_map = 0;
        } else {
            /* To use non-host staging buffers it should be possible to
             * allocate them with MD */
            continue;
        }

        status = ucp_proto_perf_create("rtr/mtype unpack", &params.unpack_perf);
        if (status != UCS_OK) {
            return;
        }

        select_mem_info = ucp_proto_common_select_param_mem_info(
                init_params->select_param);
        status          = ucp_proto_init_add_buffer_copy_time(
                init_params->worker, "unpack copy", &params.super.reg_mem_info,
                &select_mem_info, UCT_EP_OP_PUT_ZCOPY, params.super.min_length,
                params.super.max_length, 1, params.unpack_perf);
        if (status != UCS_OK) {
            goto out_unpack_perf_destroy;
        }

        rpriv.super.pack_cb       = ucp_proto_rndv_rtr_mtype_pack;
        rpriv.super.data_received = ucp_proto_rndv_rtr_mtype_data_received;
        rpriv.frag_mem_type       = frag_mem_type;
        rpriv.frag_sys_dev        = params.super.reg_mem_info.sys_dev;
        params.flags              = ucp_proto_rndv_ctrl_init_flags(&params);

        ucp_proto_rndv_ctrl_probe(&params, &rpriv, sizeof(rpriv));
out_unpack_perf_destroy:
        ucp_proto_perf_destroy(params.unpack_perf);
    }
}

static void
ucp_proto_rndv_rtr_mtype_query(const ucp_proto_query_params_t *params,
                               ucp_proto_query_attr_t *attr)
{
    const ucp_proto_rndv_rtr_mtype_priv_t *rpriv = params->priv;
    ucp_proto_query_attr_t remote_attr;

    ucp_proto_config_query(params->worker,
                           &rpriv->super.super.remote_proto_config,
                           params->msg_length, &remote_attr);

    attr->is_estimation  = 1;
    attr->max_msg_length = remote_attr.max_msg_length;
    attr->lane_map       = UCS_BIT(rpriv->super.super.lane);
    ucp_proto_rndv_mtype_query_desc(params, rpriv->frag_mem_type, attr,
                                    remote_attr.desc);
    ucs_strncpy_safe(attr->config, remote_attr.config, sizeof(attr->config));
}

ucp_proto_t ucp_rndv_rtr_mtype_proto = {
    .name     = "rndv/rtr/mtype",
    .desc     = NULL,
    .flags    = 0,
    .dt_mask  = UCS_BIT(UCP_DATATYPE_CONTIG),
    .probe    = ucp_proto_rndv_rtr_mtype_probe,
    .query    = ucp_proto_rndv_rtr_mtype_query,
    .progress = {ucp_proto_rndv_rtr_mtype_progress},
    .abort    = ucp_proto_rndv_rtr_mtype_abort,
    .reset    = ucp_proto_rndv_rtr_mtype_reset
};

ucs_status_t ucp_proto_rndv_rtr_handle_atp(void *arg, void *data, size_t length,
                                           unsigned flags)
{
    ucp_worker_h worker     = arg;
    ucp_rndv_ack_hdr_t *atp = data;
    const ucp_proto_rndv_rtr_priv_t *rpriv;
    ucp_request_t *req;

    UCP_SEND_REQUEST_GET_BY_ID(&req, worker, atp->super.req_id, 0,
                               return UCS_OK, "ATP %p", atp);

    if (atp->super.status != UCS_OK) {
        req->send.proto_config->proto->abort(req, atp->super.status);
        return UCS_OK;
    }

    if (!ucp_proto_common_frag_complete(req, atp->size, "rndv_atp")) {
        return UCS_OK;
    }

    VALGRIND_MAKE_MEM_DEFINED(req->send.state.dt_iter.type.contig.buffer,
                              req->send.state.dt_iter.length);
    rpriv = req->send.proto_config->priv;
    rpriv->data_received(req, 0);
    return UCS_OK;
}

ucs_status_t
ucp_proto_rndv_handle_data(void *arg, void *data, size_t length, unsigned flags)
{
    ucp_worker_h worker                   = arg;
    ucp_request_data_hdr_t *rndv_data_hdr = data;
    size_t recv_len                       = length - sizeof(*rndv_data_hdr);
    const ucp_proto_rndv_rtr_priv_t *rpriv;
    ucs_status_t status;
    ucp_request_t *req;

    UCP_SEND_REQUEST_GET_BY_ID(&req, worker, rndv_data_hdr->req_id, 0,
                               return UCS_OK, "RNDV_DATA %p", rndv_data_hdr);

    status = ucp_datatype_iter_unpack(&req->send.state.dt_iter, worker,
                                      recv_len, rndv_data_hdr->offset,
                                      rndv_data_hdr + 1);
    if (status != UCS_OK) {
        ucp_proto_request_abort(req, status);
        return UCS_OK;
    }

    if (ucp_proto_common_frag_complete(req, recv_len, "rndv_data")) {
        rpriv = req->send.proto_config->priv;
        rpriv->data_received(req, 1);
    }

    return UCS_OK;
}
