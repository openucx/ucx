/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2001-2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "rma.h"
#include "rma.inl"

#include <ucp/dt/dt_contig.h>
#include <ucp/dt/dt_sgl.h>
#include <ucs/profile/profile.h>
#include <ucs/sys/stubs.h>

#include <ucp/core/ucp_rkey.inl>
#include <ucp/proto/proto_common.inl>
#include <ucp/proto/proto_multi.inl>
#include <ucp/wireup/wireup_ep.h>


#define UCP_RMA_SGL_CHECK(_condition, _fmt, ...) \
    do { \
        if (ucs_unlikely(_condition)) { \
            ucs_error("%s: sgl " _fmt, __func__, ##__VA_ARGS__); \
            ret = UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM); \
            goto out_unlock; \
        } \
    } while (0)


#define UCP_RMA_SGL_CHECK_ARRAY(_desc, _field, _array, _name) \
    UCP_RMA_SGL_CHECK(!((_desc)->field_mask & (_field)) || \
                      ((_desc)->_array == NULL), \
                      _name " field must be set to a valid array")


#define UCP_RMA_SGL_CHECK_PARAMS(_buffer, _count, _remote_addr, _rkey, \
                                 _param) \
    do { \
        if (!ENABLE_PARAMS_CHECK) { \
            ucs_assert((_param)->remote != NULL); /* For Coverity */ \
        } else { \
            const ucp_dt_local_sgl_t *_local; \
            const ucp_dt_remote_sgl_t *_remote; \
            \
            UCP_RMA_SGL_CHECK((_remote_addr) != UCP_REMOTE_ADDR_INVALID, \
                              "remote_addr must be UCP_REMOTE_ADDR_INVALID, " \
                              "got 0x%" PRIx64, (_remote_addr)); \
            UCP_RMA_SGL_CHECK((_rkey) != UCP_RKEY_INVALID, \
                              "rkey must be UCP_RKEY_INVALID, got %p", \
                              (_rkey)); \
            UCP_RMA_SGL_CHECK(((_param)->op_attr_mask & \
                               UCP_OP_ATTR_FIELD_REMOTE) == 0, \
                              "UCP_OP_ATTR_FIELD_REMOTE must be set"); \
            UCP_RMA_SGL_CHECK(!((_param)->op_attr_mask & \
                                UCP_OP_ATTR_FIELD_REMOTE_DATATYPE) || \
                              !UCP_DT_IS_SGL((_param)->remote_datatype), \
                              "remote_datatype must be set to " \
                              "ucp_dt_make_sgl()"); \
            UCP_RMA_SGL_CHECK((_param)->remote == NULL, \
                              "remote descriptor must not be NULL"); \
            \
            _local = (const ucp_dt_local_sgl_t*)(_buffer); \
            \
            UCP_RMA_SGL_CHECK_ARRAY(_local, UCP_DT_LOCAL_SGL_FIELD_BUFFERS, \
                                    buffers, "local buffers"); \
            UCP_RMA_SGL_CHECK_ARRAY(_local, UCP_DT_LOCAL_SGL_FIELD_LENGTHS, \
                                    lengths, "local lengths"); \
            UCP_RMA_SGL_CHECK((_local->field_mask & \
                               UCP_DT_LOCAL_SGL_FIELD_MEMHS) && \
                              (_local->memhs == NULL), \
                              "local memhs array must not be NULL"); \
            UCP_RMA_SGL_CHECK(((_local->field_mask & \
                                UCP_DT_LOCAL_SGL_FIELD_COUNTS) == 0) != \
                              ((_local->field_mask & \
                                UCP_DT_LOCAL_SGL_FIELD_STRIDES) == 0), \
                              "local counts and strides must be set " \
                              "together"); \
            UCP_RMA_SGL_CHECK((_local->field_mask & \
                               UCP_DT_LOCAL_SGL_FIELD_COUNTS) && \
                              ((_local->counts == NULL) || \
                               (_local->strides == NULL)), \
                              "local counts and strides arrays must not be " \
                              "NULL"); \
            \
            _remote = (_param)->remote; \
            \
            UCP_RMA_SGL_CHECK_ARRAY(_remote, \
                                    UCP_DT_REMOTE_SGL_FIELD_REMOTE_ADDRS, \
                                    remote_addrs, "remote addrs"); \
            UCP_RMA_SGL_CHECK_ARRAY(_remote, UCP_DT_REMOTE_SGL_FIELD_LENGTHS, \
                                    lengths, "remote lengths"); \
            UCP_RMA_SGL_CHECK_ARRAY(_remote, UCP_DT_REMOTE_SGL_FIELD_RKEYS, \
                                    rkeys, "remote rkeys"); \
            \
            UCP_RMA_SGL_CHECK(_remote->rkeys[0] == NULL, \
                              "sgl[0] rkey must not be NULL"); \
            UCP_RMA_SGL_CHECK(((_param)->op_attr_mask & \
                               UCP_OP_ATTR_FIELD_REMOTE_COUNT) && \
                              ((_param)->remote_count != (_count)), \
                              "local count %zu != remote count %zu (only " \
                              "N->N mapping is supported)", \
                              (_count), (_param)->remote_count); \
        } \
    } while (0)


typedef struct {
    ucp_datatype_t             datatype;
    size_t                     contig_length;
    size_t                     sgl_length;
    size_t                     sgl_min_length;
    ucp_dt_sgl_blocks_t        sgl_blocks;
    const ucp_dt_remote_sgl_t *remote;
} ucp_rma_dt_info_t;


#define UCP_RMA_DT_INFO_INIT() \
    { .datatype = ucp_dt_make_contig(1) }


#define UCP_RMA_PARSE_DATATYPE(_dt_info, _buffer, _count, _remote_addr, \
                               _rkey, _param) \
    do { \
        if ((_param)->op_attr_mask & UCP_OP_ATTR_FIELD_DATATYPE) { \
            (_dt_info).datatype = (_param)->datatype; \
            if (UCP_DT_IS_SGL((_dt_info).datatype)) { \
                const ucp_dt_local_sgl_t *_sgl = (const ucp_dt_local_sgl_t*) \
                        (_buffer); \
                \
                UCP_RMA_SGL_CHECK_PARAMS(_buffer, _count, _remote_addr, \
                                         _rkey, _param); \
                (_dt_info).remote     = (_param)->remote; \
                /* The protocols assume the remote side of an element is \
                 * contiguous */ \
                if (ucs_unlikely((_dt_info).remote->field_mask & \
                                 (UCP_DT_REMOTE_SGL_FIELD_COUNTS | \
                                  UCP_DT_REMOTE_SGL_FIELD_STRIDES))) { \
                    ucs_debug("sgl remote counts and strides are not " \
                              "supported"); \
                    ret = UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED); \
                    goto out_unlock; \
                } \
                (_rkey)               = (_dt_info).remote->rkeys[0]; \
                (_dt_info).sgl_blocks = ucp_dt_sgl_local_blocks(_sgl); \
                (_dt_info).sgl_length = ucp_dt_sgl_length( \
                        _sgl->lengths, (_dt_info).sgl_blocks.counts, _count, \
                        &(_dt_info).sgl_min_length); \
            } else if (UCP_DT_IS_CONTIG((_dt_info).datatype)) { \
                (_dt_info).contig_length = \
                        ucp_contig_dt_length((_dt_info).datatype, _count); \
            } \
        } else { \
            (_dt_info).contig_length = (_count); \
        } \
    } while (0)


static UCS_F_ALWAYS_INLINE void
ucp_rma_request_set_sgl(ucp_request_t *req, const ucp_rma_dt_info_t *dt_info)
{
    if (dt_info->remote != NULL) {
        req->send.rma.sgl.remote_addrs    = dt_info->remote->remote_addrs;
        req->send.rma.sgl.rkeys           = dt_info->remote->rkeys;
        req->send.rma.sgl.length          = dt_info->sgl_length;
        req->send.rma.sgl.min_elem_length = dt_info->sgl_min_length;
        req->send.rma.sgl.blocks          = dt_info->sgl_blocks;
    }
}


#define UCP_RMA_CHECK_BUFFER(_buffer, _action) \
    do { \
        if (ENABLE_PARAMS_CHECK && ucs_unlikely((_buffer) == NULL)) { \
            _action; \
        } \
    } while (0)


#define UCP_RMA_CHECK_ZERO_LENGTH(_length, _action) \
    do { \
        if ((_length) == 0) { \
            _action; \
        } \
    } while (0)


#define UCP_RMA_CHECK_PTR(_context, _buffer, _length) \
    do { \
        UCP_CONTEXT_CHECK_FEATURE_FLAGS(_context, UCP_FEATURE_RMA, \
                                        return UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM)); \
        UCP_RMA_CHECK_ZERO_LENGTH(_length, return NULL); \
        UCP_RMA_CHECK_BUFFER(_buffer, \
                             return UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM)); \
    } while (0)


ucs_status_t ucp_proto_put_bcopy_reset(ucp_request_t *req)
{
    ucp_datatype_iter_t *dt_iter = &req->send.state.dt_iter;
    size_t offset                = dt_iter->offset;

    /* The offset counts posted fragments, whose data bcopy already copied out
     * of the user buffer. Make the unsent part of a contig request a request
     * of its own, so any protocol can restart it without resume support. */
    if (dt_iter->dt_class == UCP_DATATYPE_CONTIG) {
        dt_iter->type.contig.buffer = UCS_PTR_BYTE_OFFSET(
                dt_iter->type.contig.buffer, offset);
        dt_iter->length            -= offset;
        dt_iter->offset             = 0;
        req->send.rma.remote_addr  += offset;
    }

    return ucp_proto_request_bcopy_reset(req);
}

ucs_status_t ucp_put_nbi(ucp_ep_h ep, const void *buffer, size_t length,
                         uint64_t remote_addr, ucp_rkey_h rkey)
{
    ucs_status_ptr_t status_ptr;

    status_ptr = ucp_put_nbx(ep, buffer, length, remote_addr, rkey,
                             &ucp_request_null_param);
    if (UCS_PTR_IS_PTR(status_ptr)) {
        ucp_request_free(status_ptr);
        return UCS_INPROGRESS;
    }

    /* coverity[overflow] */
    return UCS_PTR_STATUS(status_ptr);
}

ucs_status_ptr_t ucp_put_nb(ucp_ep_h ep, const void *buffer, size_t length,
                            uint64_t remote_addr, ucp_rkey_h rkey,
                            ucp_send_callback_t cb)
{
    ucp_request_param_t param = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK,
        .cb.send      = (ucp_send_nbx_callback_t)cb
    };

    return ucp_put_nbx(ep, buffer, length, remote_addr, rkey, &param);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_put_send_short(ucp_ep_h ep, const void *buffer, size_t length,
                   uint64_t remote_addr, ucp_rkey_h rkey,
                   const ucp_request_param_t *param)
{
    const ucp_rkey_config_t *rkey_config;
    uct_rkey_t tl_rkey;
    ucs_status_t status;

    if (ucs_unlikely(param->op_attr_mask & (UCP_OP_ATTR_FIELD_DATATYPE |
                                            UCP_OP_ATTR_FLAG_NO_IMM_CMPL))) {
        return UCS_ERR_NO_RESOURCE;
    }

    rkey_config = ucp_rkey_config(ep->worker, rkey);
    if (ucs_unlikely(!ucp_proto_select_is_short(ep, &rkey_config->put_short,
                                                length))) {
        return UCS_ERR_NO_RESOURCE;
    }

    tl_rkey = ucp_rkey_get_tl_rkey(rkey, rkey_config->put_short.rkey_index);

    if (ucs_unlikely(ucp_ep_rma_is_fence_required(ep))) {
        /* TODO: check support for fence in fast path short */
        return UCS_ERR_NO_RESOURCE;
    }

    status = UCS_PROFILE_CALL(uct_ep_put_short,
                              ucp_ep_get_fast_lane(ep,
                                                   rkey_config->put_short.lane),
                              buffer, length, remote_addr, tl_rkey);
    if (status == UCS_OK) {
        ep->ext->unflushed_lanes |= UCS_BIT(rkey_config->put_short.lane);
    }

    return status;
}

ucs_status_ptr_t ucp_put_nbx(ucp_ep_h ep, const void *buffer, size_t count,
                             uint64_t remote_addr, ucp_rkey_h rkey,
                             const ucp_request_param_t *param)
{
    ucp_worker_h worker       = ep->worker;
    ucp_rma_dt_info_t dt_info = UCP_RMA_DT_INFO_INIT();
    ucs_status_ptr_t ret;
    ucs_status_t status;
    ucp_request_t *req;

    UCP_REQUEST_CHECK_PARAM_COMMON(param);
    UCP_RMA_CHECK_PTR(worker->context, buffer, count);
    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);

    ucs_trace_req("put_nbx buffer %p count %zu remote_addr %" PRIx64
                  " rkey %p to %s cb %p",
                  buffer, count, remote_addr, rkey, ucp_ep_peer_name(ep),
                  ucp_request_param_send_callback(param));

    if (ucs_unlikely(!worker->context->config.ext.proto_enable)) {
        ret = UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED);
        goto out_unlock;
    }

    status = ucp_put_send_short(ep, buffer, count, remote_addr, rkey, param);
    if (ucs_likely(status != UCS_ERR_NO_RESOURCE) ||
        ucs_unlikely(param->op_attr_mask & UCP_OP_ATTR_FLAG_FORCE_IMM_CMPL)) {
        ret = UCS_STATUS_PTR(status);
        goto out_unlock;
    }


    UCP_RMA_PARSE_DATATYPE(dt_info, buffer, count, remote_addr, rkey, param);

    req = ucp_request_get_param(worker, param,
                                {ret = UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
                                goto out_unlock;});
    req->send.rma.rkey        = rkey;
    req->send.rma.remote_addr = remote_addr;
    ucp_rma_request_set_sgl(req, &dt_info);

    ret = ucp_proto_request_send_op_rma(
            ep, rkey, req, ucp_ep_rma_get_fence_flag(ep), UCP_OP_ID_PUT,
            buffer, count, dt_info.datatype, dt_info.contig_length, param, 0,
            0);

out_unlock:
    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);
    return ret;
}

ucs_status_t ucp_get_nbi(ucp_ep_h ep, void *buffer, size_t length,
                         uint64_t remote_addr, ucp_rkey_h rkey)
{
    ucs_status_ptr_t status_ptr;

    status_ptr = ucp_get_nbx(ep, buffer, length, remote_addr, rkey,
                             &ucp_request_null_param);
    if (UCS_PTR_IS_PTR(status_ptr)) {
        ucp_request_free(status_ptr);
        return UCS_INPROGRESS;
    }

    /* coverity[overflow] */
    return UCS_PTR_STATUS(status_ptr);
}

ucs_status_ptr_t ucp_get_nb(ucp_ep_h ep, void *buffer, size_t length,
                            uint64_t remote_addr, ucp_rkey_h rkey,
                            ucp_send_callback_t cb)
{
    ucp_request_param_t param = {
        .op_attr_mask = UCP_OP_ATTR_FIELD_CALLBACK,
        .cb.send      = (ucp_send_nbx_callback_t)cb
    };

    return ucp_get_nbx(ep, buffer, length, remote_addr, rkey, &param);
}

ucs_status_ptr_t ucp_get_nbx(ucp_ep_h ep, void *buffer, size_t count,
                             uint64_t remote_addr, ucp_rkey_h rkey,
                             const ucp_request_param_t *param)
{
    ucp_worker_h worker       = ep->worker;
    ucp_rma_dt_info_t dt_info = UCP_RMA_DT_INFO_INIT();
    ucs_status_ptr_t ret;
    ucp_request_t *req;

    UCP_REQUEST_CHECK_PARAM_COMMON(param);
    UCP_RMA_CHECK_PTR(worker->context, buffer, count);
    UCP_WORKER_THREAD_CS_ENTER_CONDITIONAL(worker);

    ucs_trace_req("get_nbx buffer %p count %zu remote_addr %" PRIx64
                  " rkey %p from %s cb %p",
                  buffer, count, remote_addr, rkey, ucp_ep_peer_name(ep),
                  ucp_request_param_send_callback(param));

    if (ucs_unlikely(!worker->context->config.ext.proto_enable)) {
        ret = UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED);
        goto out_unlock;
    }

    if (ucs_unlikely(param->op_attr_mask & UCP_OP_ATTR_FLAG_FORCE_IMM_CMPL)) {
        ret = UCS_STATUS_PTR(UCS_ERR_NO_RESOURCE);
        goto out_unlock;
    }

    UCP_RMA_PARSE_DATATYPE(dt_info, buffer, count, remote_addr, rkey, param);

    req = ucp_request_get_param(worker, param,
                                {ret = UCS_STATUS_PTR(UCS_ERR_NO_MEMORY);
                                goto out_unlock;});

    req->send.rma.rkey             = rkey;
    req->send.rma.remote_addr      = remote_addr;
    req->send.state.completed_size = 0;
    ucp_rma_request_set_sgl(req, &dt_info);

    ret = ucp_proto_request_send_op_rma(
            ep, rkey, req, ucp_ep_rma_get_fence_flag(ep), UCP_OP_ID_GET,
            buffer, count, dt_info.datatype, dt_info.contig_length, param, 0,
            0);

out_unlock:
    UCP_WORKER_THREAD_CS_EXIT_CONDITIONAL(worker);
    return ret;
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_put, (ep, buffer, length, remote_addr, rkey),
                 ucp_ep_h ep, const void *buffer, size_t length,
                 uint64_t remote_addr, ucp_rkey_h rkey)
{
    return ucp_rma_wait(ep->worker,
                        ucp_put_nb(ep, buffer, length, remote_addr, rkey,
                                   (ucp_send_callback_t)ucs_empty_function),
                        "put");
}

UCS_PROFILE_FUNC(ucs_status_t, ucp_get, (ep, buffer, length, remote_addr, rkey),
                 ucp_ep_h ep, void *buffer, size_t length,
                 uint64_t remote_addr, ucp_rkey_h rkey)
{
    return ucp_rma_wait(ep->worker,
                        ucp_get_nb(ep, buffer, length, remote_addr, rkey,
                                   (ucp_send_callback_t)ucs_empty_function),
                        "get");
}
