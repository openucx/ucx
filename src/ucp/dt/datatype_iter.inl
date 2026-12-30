/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2020-2026. ALL RIGHTS RESERVED.
 * Copyright (C) Advanced Micro Devices, Inc. 2024. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCP_DATATYPE_ITER_INL_
#define UCP_DATATYPE_ITER_INL_

#include "datatype_iter.h"
#include "dt.inl"

#include <ucp/core/ucp_context.h>
#include <ucp/core/ucp_worker.h>
#include <ucp/core/ucp_mm.inl>
#include <ucs/profile/profile.h>


static UCS_F_ALWAYS_INLINE int
ucp_datatype_iter_is_class(const ucp_datatype_iter_t *dt_iter,
                           enum ucp_dt_type dt_class, unsigned dt_mask)
{
    /* The following branch could be eliminated by the compiler if dt_mask and
     * the tested dt_class are constants, and dt_mask does not contain dt_class.
     * We still expect that the actual dt_iter->dt_class will be part of dt_mask,
     * and check for it if assertions are enabled.
     */
    ucs_assertv(UCS_BIT(dt_iter->dt_class) & dt_mask,
                "dt_iter %p type %d (%s) but expected mask is 0x%x", dt_iter,
                dt_iter->dt_class, ucp_datatype_class_names[dt_iter->dt_class],
                dt_mask);
    return (dt_mask & UCS_BIT(dt_class)) && (dt_iter->dt_class == dt_class);
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_datatype_iter_init_mem_info_from_user_memh(
        ucp_datatype_iter_t *dt_iter, const ucp_dt_sgl_blocks_t *sgl_blocks,
        ucp_mem_h memh)
{
    ucs_assert(memh != NULL);

    if (ENABLE_PARAMS_CHECK &&
        !ucp_datatype_iter_is_user_memh_valid(dt_iter, sgl_blocks, memh)) {
        return UCS_ERR_INVALID_PARAM;
    }

    dt_iter->mem_info = ucp_memory_info_from_memh(memh);
    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_detect_mem_info(ucp_context_h context, void *buffer,
                                  size_t length, ucp_datatype_iter_t *dt_iter,
                                  const ucp_request_param_t *param)
{
    if ((param->op_attr_mask & UCP_OP_ATTR_FIELD_MEMORY_TYPE) &&
        (param->memory_type == UCS_MEMORY_TYPE_HOST)) {
        ucp_memory_info_set_host(&dt_iter->mem_info);
        return;
    }

    ucp_memory_detect(context, buffer, length, &dt_iter->mem_info);
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_init_contig(ucp_datatype_iter_t *dt_iter, void *buffer,
                              size_t length,
                              const ucp_memory_info_t *mem_info)
{
    dt_iter->dt_class           = UCP_DATATYPE_CONTIG;
    dt_iter->mem_info           = *mem_info;
    dt_iter->length             = length;
    dt_iter->offset             = 0;
    dt_iter->type.contig.buffer = buffer;
    dt_iter->type.contig.memh   = NULL;
}

static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_datatype_contig_iter_init(ucp_context_h context, void *buffer,
                              size_t length, ucp_datatype_iter_t *dt_iter,
                              const ucp_request_param_t *param)
{
    ucs_status_t status;

    dt_iter->length             = length;
    dt_iter->type.contig.buffer = buffer;

    if (param->op_attr_mask & UCP_OP_ATTR_FIELD_MEMH) {
        status = ucp_datatype_iter_init_mem_info_from_user_memh(dt_iter, NULL,
                                                                param->memh);
        if (status != UCS_OK) {
            return status;
        }

        dt_iter->type.contig.memh = param->memh;
    } else {
        dt_iter->type.contig.memh = NULL;
        ucp_datatype_iter_detect_mem_info(context, buffer, length, dt_iter,
                                          param);
    }

    return UCS_OK;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_generic_iter_init(ucp_context_h context, void *buffer,
                               size_t count, ucp_datatype_t datatype,
                               int is_pack, ucp_datatype_iter_t *dt_iter)
{
    ucp_dt_generic_t *dt_gen = ucp_dt_to_generic(datatype);
    void *state;

    if (is_pack) {
        state = dt_gen->ops.start_pack(dt_gen->context, buffer, count);
    } else {
        state = dt_gen->ops.start_unpack(dt_gen->context, buffer, count);
    }

    dt_iter->length              = dt_gen->ops.packed_size(state);
    dt_iter->type.generic.buffer = buffer;
    dt_iter->type.generic.count  = count;
    dt_iter->type.generic.dt_gen = dt_gen;
    dt_iter->type.generic.state  = state;
    ucp_memory_info_set_host(&dt_iter->mem_info);
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_iov_set_sg_count(uint8_t *sg_count, size_t iov_count)
{
    *sg_count = ucs_min(iov_count, (size_t)UINT8_MAX);
}

/*
 * Initialize a datatype iterator, also returns number of scatter-gather entries
 * for protocol selection.
 */
static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_datatype_iter_init(ucp_context_h context, void *buffer, size_t count,
                       ucp_datatype_t datatype, size_t contig_length,
                       int is_pack, ucp_datatype_iter_t *dt_iter,
                       uint8_t *sg_count, const ucp_request_param_t *param)
{
    size_t length;

    dt_iter->dt_class = ucp_datatype_class(datatype);
    dt_iter->offset   = 0;

    if (ucs_likely(dt_iter->dt_class == UCP_DATATYPE_CONTIG)) {
        *sg_count = 1;
        return ucp_datatype_contig_iter_init(context, buffer, contig_length,
                                             dt_iter, param);
    } else if (dt_iter->dt_class == UCP_DATATYPE_IOV) {
        ucp_datatype_iter_iov_set_sg_count(sg_count, count);
        length = ucp_dt_iov_length((const ucp_dt_iov_t*)buffer, count);
        return ucp_datatype_iov_iter_init(context, buffer, count, length,
                                          dt_iter, param);
    } else if (dt_iter->dt_class == UCP_DATATYPE_SGL) {
        *sg_count = 0;
        return ucp_datatype_iter_sgl_init(context, dt_iter,
                                          (const ucp_dt_local_sgl_t*)buffer,
                                          (const ucp_dt_remote_sgl_t*)param->remote,
                                          count, param);
    } else if (!ENABLE_PARAMS_CHECK ||
               (dt_iter->dt_class == UCP_DATATYPE_GENERIC)) {
        *sg_count = 0;
        ucp_datatype_generic_iter_init(context, buffer, count, datatype,
                                       is_pack, dt_iter);
        return UCS_OK;
    }

    ucs_error("invalid datatype class %d", dt_iter->dt_class);
    return UCS_ERR_INVALID_PARAM;
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_datatype_iter_init_unpack(
        ucp_context_h context, void *buffer, size_t count,
        ucp_datatype_iter_t *dt_iter, const ucp_request_param_t *param)
{
    ucp_datatype_t datatype;
    size_t length;

    dt_iter->offset = 0;

    if (!(param->op_attr_mask & UCP_OP_ATTR_FIELD_DATATYPE)) {
        dt_iter->dt_class = UCP_DATATYPE_CONTIG;
        return ucp_datatype_contig_iter_init(context, buffer, count, dt_iter,
                                             param);
    }

    datatype          = param->datatype;
    dt_iter->dt_class = ucp_datatype_class(datatype);

    if (ucs_likely(dt_iter->dt_class == UCP_DATATYPE_CONTIG)) {
        length = ucp_contig_dt_length(datatype, count);
        return ucp_datatype_contig_iter_init(context, buffer, length, dt_iter,
                                             param);
    } else if (dt_iter->dt_class == UCP_DATATYPE_IOV) {
        length = ucp_dt_iov_length((const ucp_dt_iov_t*)buffer, count);
        return ucp_datatype_iov_iter_init(context, buffer, count, length,
                                          dt_iter, param);
    } else if (!ENABLE_PARAMS_CHECK ||
               (dt_iter->dt_class == UCP_DATATYPE_GENERIC)) {
        ucp_datatype_generic_iter_init(context, buffer, count, datatype, 0,
                                       dt_iter);
        return UCS_OK;
    }

    ucs_error("invalid datatype class %d", dt_iter->dt_class);
    return UCS_ERR_INVALID_PARAM;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_init_null(ucp_datatype_iter_t *dt_iter, size_t length,
                            uint8_t *sg_count)
{
    ucp_memory_info_t mem_info;

    ucp_memory_info_set_host(&mem_info);
    ucp_datatype_iter_init_contig(dt_iter, NULL, length, &mem_info);
    *sg_count = 1;
}

/* Move the datatype iterator state from 'src' to 'dst', reset 'src', and
   return sg_count for protocol selection */
static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_move(ucp_datatype_iter_t *dst_iter,
                       ucp_datatype_iter_t *src_iter, size_t length,
                       uint8_t *sg_count)
{
    size_t iov_count;

    ucs_assertv(src_iter->offset == 0, "offset=%zu", src_iter->offset);

    dst_iter->dt_class = src_iter->dt_class;
    dst_iter->mem_info = src_iter->mem_info;
    dst_iter->length   = length;
    dst_iter->offset   = 0;
    dst_iter->type     = src_iter->type;

    if (src_iter->dt_class == UCP_DATATYPE_CONTIG) {
        *sg_count = 1;
    } else if (src_iter->dt_class == UCP_DATATYPE_IOV) {
        iov_count = ucp_datatype_iter_iov_count(src_iter);
        ucp_datatype_iter_iov_set_sg_count(sg_count, iov_count);
    } else {
        *sg_count = 0;
    }

    /* Invalidate source iterator */
    src_iter->dt_class = UCP_DATATYPE_CLASS_MASK;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_slice(const ucp_datatype_iter_t *dt_iter, size_t offset,
                        size_t length, ucp_datatype_iter_t *sliced_dt_iter)
{
    ucs_assertv(dt_iter->dt_class == UCP_DATATYPE_CONTIG, "dt=%d (%s)",
                dt_iter->dt_class, ucp_datatype_class_names[dt_iter->dt_class]);

    sliced_dt_iter->dt_class               = dt_iter->dt_class;
    sliced_dt_iter->mem_info               = dt_iter->mem_info;
    sliced_dt_iter->length                 = length;
    sliced_dt_iter->offset                 = 0;
    sliced_dt_iter->type.contig.buffer     = UCS_PTR_BYTE_OFFSET(
                                                    dt_iter->type.contig.buffer,
                                                    offset);
    sliced_dt_iter->type.contig.memh       = NULL;
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_datatype_iter_mem_reg_single(
        ucp_context_h context, void *buffer, size_t length,
        ucs_memory_type_t mem_type, ucp_md_map_t md_map, unsigned uct_flags,
        ucp_mem_h *memh_p)
{
    const char *alloc_name = "dt_iter";
    ucp_mem_h memh = *memh_p;
    ucs_status_t status;

    /* Iterator may work with cacheable MDs only */
    ucs_assertv((context->rcache == NULL) ||
                ucs_test_all_flags(context->cache_md_map[mem_type], md_map),
                "iterator mem_type=%s cache_md_map=0x%" PRIx64
                " md_map=0x%" PRIx64,
                ucs_memory_type_names[mem_type],
                context->cache_md_map[mem_type], md_map);

    if (memh == NULL) {
        return ucp_memh_get(context, buffer, length, mem_type, md_map,
                            uct_flags, alloc_name, memh_p);
    }

    if (ucs_likely(ucs_test_all_flags(memh->md_map, md_map)) ||
        ucp_memh_is_zero_length(memh)) {
        return UCS_OK;  /* Already registered */
    }

    UCP_THREAD_CS_ENTER(&context->mt_lock);
    status = ucp_memh_register(context, memh, md_map, uct_flags, alloc_name);
    UCP_THREAD_CS_EXIT(&context->mt_lock);
    return status;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_mem_dereg_single(ucp_mem_h *memh_p)
{
    if (*memh_p == NULL) {
        return;
    }

    if (ucp_memh_put(*memh_p)) {
        *memh_p = NULL;
    }
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_iov_cleanup(ucp_datatype_iter_t *dt_iter, int dereg)
{
    if (dt_iter->type.iov.memh == NULL) {
        return;
    }

    if (dereg) {
        ucp_datatype_iter_iov_mem_dereg(dt_iter);
    } else if (UCS_ENABLE_ASSERT) {
        ucp_datatype_iter_iov_cleanup_check(dt_iter);
    }

    ucs_free(dt_iter->type.iov.memh);
    dt_iter->type.iov.memh = NULL;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatatype_iter_memh_cleanup_check(ucp_mem_h memh)
{
    ucs_assertv((memh == NULL) || ucp_memh_is_zero_length(memh) ||
                ucp_memh_is_user_memh(memh),
                "memh=%p", memh);
}

/*
 * Cleanup datatype iterator. dt_mask is a bitmap of possible datatypes, which
 * could help the compiler eliminate some branches.
 */
static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_cleanup(ucp_datatype_iter_t *dt_iter, int dereg,
                          unsigned dt_mask)
{
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_CONTIG, dt_mask)) {
        if (dereg) {
            ucp_datatype_iter_mem_dereg_single(&dt_iter->type.contig.memh);
        }
        ucp_datatatype_iter_memh_cleanup_check(dt_iter->type.contig.memh);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        ucp_datatype_iter_iov_cleanup(dt_iter, dereg);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_SGL, dt_mask)) {
        ucp_datatype_iter_sgl_cleanup(dt_iter, dereg);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_GENERIC,
                                          dt_mask)) {
        dt_iter->type.generic.dt_gen->ops.finish(dt_iter->type.generic.state);
    }
}

/*
 * Check if the iterator has start position
 */
static UCS_F_ALWAYS_INLINE int
ucp_datatype_iter_is_begin(const ucp_datatype_iter_t *dt_iter)
{
    return (dt_iter->offset == 0) &&
           ((dt_iter->dt_class != UCP_DATATYPE_SGL) ||
            (dt_iter->type.sgl.frag_offset == 0));
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_iov_check(const ucp_datatype_iter_t *dt_iter)
{
    ucs_assertv((dt_iter->type.iov.iov_count == 0) ||
                (dt_iter->type.iov.iov_index < dt_iter->type.iov.iov_count),
                "index=%zu count=%zu", dt_iter->type.iov.iov_index,
                dt_iter->type.iov.iov_count);
}

static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_sgl_elem_length(const ucp_datatype_iter_t *dt_iter,
                                  const ucp_dt_sgl_blocks_t *blocks,
                                  size_t index)
{
    return ucp_dt_sgl_elem_length(dt_iter->type.sgl.lengths,
                                  (blocks == NULL) ? NULL : blocks->counts,
                                  index);
}

static UCS_F_ALWAYS_INLINE int
ucp_datatype_iter_sgl_elem_is_strided(const ucp_datatype_iter_t *dt_iter,
                                      const ucp_dt_sgl_blocks_t *blocks,
                                      size_t index)
{
    return (blocks != NULL) && (blocks->counts != NULL) &&
           (blocks->counts[index] > 1) &&
           (dt_iter->type.sgl.lengths[index] != 0) &&
           (blocks->strides[index] != dt_iter->type.sgl.lengths[index]);
}

static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_sgl_elem_span(const ucp_datatype_iter_t *dt_iter,
                                const ucp_dt_sgl_blocks_t *blocks,
                                size_t index)
{
    if (!ucp_datatype_iter_sgl_elem_is_strided(dt_iter, blocks, index)) {
        return ucp_datatype_iter_sgl_elem_length(dt_iter, blocks, index);
    }

    return ((blocks->counts[index] - 1) * blocks->strides[index]) +
           dt_iter->type.sgl.lengths[index];
}

/* Contiguous local data at 'offset' of an element, up to the block end */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_sgl_piece(const ucp_datatype_iter_t *dt_iter,
                            const ucp_dt_sgl_blocks_t *blocks, size_t index,
                            size_t offset, void **buffer_p)
{
    size_t elem_length = ucp_datatype_iter_sgl_elem_length(dt_iter, blocks,
                                                           index);
    size_t block_length, block, block_offset;

    ucs_assertv(offset < elem_length, "index=%zu offset=%zu elem_length=%zu",
                index, offset, elem_length);

    if (ucs_likely(!ucp_datatype_iter_sgl_elem_is_strided(dt_iter, blocks,
                                                          index))) {
        *buffer_p = UCS_PTR_BYTE_OFFSET(dt_iter->type.sgl.buffers[index],
                                        offset);
        return elem_length - offset;
    }

    block_length = dt_iter->type.sgl.lengths[index];
    block        = offset / block_length;
    block_offset = offset % block_length;
    *buffer_p    = UCS_PTR_BYTE_OFFSET(dt_iter->type.sgl.buffers[index],
                                       (block * blocks->strides[index]) +
                                       block_offset);
    return block_length - block_offset;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_sgl_check(const ucp_datatype_iter_t *dt_iter,
                            const ucp_dt_sgl_blocks_t *blocks)
{
    size_t UCS_V_UNUSED elem_length;

    ucs_assertv(dt_iter->offset <= dt_iter->length,
                "offset=%zu length=%zu", dt_iter->offset, dt_iter->length);
    if (dt_iter->offset < dt_iter->length) {
        elem_length = ucp_datatype_iter_sgl_elem_length(dt_iter, blocks,
                                                        dt_iter->offset);
        ucs_assertv((elem_length > 0) ?
                    (dt_iter->type.sgl.frag_offset < elem_length) :
                    (dt_iter->type.sgl.frag_offset == 0),
                    "offset=%zu frag_offset=%zu elem_length=%zu",
                    dt_iter->offset, dt_iter->type.sgl.frag_offset,
                    elem_length);
    }
}

/*
 * Pack data and set some fields of next_iter as next iterator state
 */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_next_pack(const ucp_datatype_iter_t *dt_iter,
                            ucp_worker_h worker, size_t max_length,
                            ucp_datatype_iter_t *next_iter, void *dest)
{
    ucp_dt_generic_t *dt_gen;
    const void *src;
    size_t length;

    switch (dt_iter->dt_class) {
    case UCP_DATATYPE_CONTIG:
        ucs_assert(dt_iter->mem_info.type < UCS_MEMORY_TYPE_LAST);
        length = ucs_min(dt_iter->length - dt_iter->offset, max_length);
        src    = UCS_PTR_BYTE_OFFSET(dt_iter->type.contig.buffer,
                                     dt_iter->offset);
        ucp_dt_contig_pack(worker, dest, src, length,
                           (ucs_memory_type_t)dt_iter->mem_info.type,
                           &dt_iter->mem_info, dt_iter->length);
        break;
    case UCP_DATATYPE_IOV:
        ucp_datatype_iter_iov_check(dt_iter);
        length = ucs_min(dt_iter->length - dt_iter->offset, max_length);
        next_iter->type.iov.iov_index  = dt_iter->type.iov.iov_index;
        next_iter->type.iov.iov_offset = dt_iter->type.iov.iov_offset;
        UCS_PROFILE_CALL_VOID(ucp_dt_iov_gather, worker, dest,
                              dt_iter->type.iov.iov, length,
                              &next_iter->type.iov.iov_offset,
                              &next_iter->type.iov.iov_index,
                              (ucs_memory_type_t)dt_iter->mem_info.type,
                              &dt_iter->mem_info, dt_iter->length);
        break;
    case UCP_DATATYPE_GENERIC:
        if (max_length != 0) {
            dt_gen = dt_iter->type.generic.dt_gen;
            length = UCS_PROFILE_NAMED_CALL("dt_pack", dt_gen->ops.pack,
                                            dt_iter->type.generic.state,
                                            dt_iter->offset, dest, max_length);
        } else {
            length = 0;
        }
        break;
    default:
        ucs_fatal("invalid data type");
    }

    next_iter->offset = dt_iter->offset + length;
    return length;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_iov_seek(ucp_datatype_iter_t *dt_iter, size_t offset)
{
    ucp_datatype_iter_iov_check(dt_iter);

    if (ucs_likely(offset == dt_iter->offset)) {
        return;
    }

    ucp_datatype_iter_iov_seek_always(dt_iter, offset);
}

/*
 * Unpack data at the given offset. Some datatypes, such as iov, can cache
 * offset information in the iterator.
 */
static UCS_F_ALWAYS_INLINE ucs_status_t
ucp_datatype_iter_unpack(ucp_datatype_iter_t *dt_iter, ucp_worker_h worker,
                         size_t length, size_t offset, const void *src)
{
    ucp_dt_generic_t *dt_gen;
    size_t unpacked_length;
    ucs_status_t status;
    void *dest;

    if (ucs_unlikely(dt_iter->length - offset < length)) {
        return UCS_ERR_MESSAGE_TRUNCATED;
    }

    switch (dt_iter->dt_class) {
    case UCP_DATATYPE_CONTIG:
        ucs_assert(dt_iter->mem_info.type < UCS_MEMORY_TYPE_LAST);
        dest = UCS_PTR_BYTE_OFFSET(dt_iter->type.contig.buffer, offset);
        ucp_dt_contig_unpack(worker, dest, src, length,
                             (ucs_memory_type_t)dt_iter->mem_info.type,
                             &dt_iter->mem_info, dt_iter->length);
        status = UCS_OK;
        break;
    case UCP_DATATYPE_IOV:
        ucp_datatype_iter_iov_seek(dt_iter, offset);
        unpacked_length = UCS_PROFILE_CALL(ucp_dt_iov_scatter,
                                           worker, dt_iter->type.iov.iov, SIZE_MAX, src,
                                           length,
                                           &dt_iter->type.iov.iov_offset,
                                           &dt_iter->type.iov.iov_index,
                                           (ucs_memory_type_t)dt_iter->mem_info.type,
                                           &dt_iter->mem_info, dt_iter->length);
        ucs_assert(unpacked_length <= length);
        dt_iter->offset += unpacked_length;
        status           = UCS_OK;
        break;
    case UCP_DATATYPE_GENERIC:
        if (length != 0) {
            dt_gen = dt_iter->type.generic.dt_gen;
            status = UCS_PROFILE_NAMED_CALL("dt_unpack", dt_gen->ops.unpack,
                                            dt_iter->type.generic.state, offset,
                                            src, length);
        } else {
            status = UCS_OK;
        }
        break;
    default:
        ucs_fatal("invalid data type");
    }

    return status;
}

/* Advances dt iterator, returns length */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_next(const ucp_datatype_iter_t *dt_iter,
                       size_t max_length, ucp_datatype_iter_t *next_iter)
{
    size_t offset, length;

    offset            = dt_iter->offset;
    length            = ucs_min(max_length, dt_iter->length - offset);
    next_iter->offset = offset + length;

    return length;
}

static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_get_ptr(const ucp_datatype_iter_t *dt_iter, size_t max_length,
                          void **ptr)
{
    ucs_assert(dt_iter->dt_class == UCP_DATATYPE_CONTIG);

    *ptr = UCS_PTR_BYTE_OFFSET(dt_iter->type.contig.buffer, dt_iter->offset);

    return ucs_min(max_length, dt_iter->length - dt_iter->offset);
}

/*
 * Returns a pointer to next chunk of data (could be done only on some datatype
 * classes)
 */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_next_ptr(const ucp_datatype_iter_t *dt_iter,
                           size_t max_length, ucp_datatype_iter_t *next_iter,
                           void **ptr)
{
    ucs_assert(dt_iter->dt_class == UCP_DATATYPE_CONTIG);
    *ptr = UCS_PTR_BYTE_OFFSET(dt_iter->type.contig.buffer, dt_iter->offset);

    return ucp_datatype_iter_next(dt_iter, max_length, next_iter);
}

static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_next_slice_overlap(ucp_datatype_iter_t *dt_iter,
                                     size_t max_length, size_t min_frag,
                                     ucp_datatype_iter_t *sliced_dt_iter,
                                     ucp_datatype_iter_t *next_iter)
{
    size_t  length  = ucp_datatype_iter_next(dt_iter, max_length, next_iter);
    ssize_t overlap = min_frag - length;

    /* Overlap previous fragment to respect min_frag requirement */
    if (ucs_unlikely(overlap > 0)) {
        dt_iter->offset -= overlap;
        length          += overlap;
    } else {
        overlap          = 0;
    }

    ucp_datatype_iter_slice(dt_iter, dt_iter->offset, length, sliced_dt_iter);

    return overlap;
}

static UCS_F_ALWAYS_INLINE uct_mem_h
ucp_datatype_iter_uct_memh(const ucp_mem_h memh, ucp_rsc_index_t memh_index)
{
    if (memh_index == UCP_NULL_RESOURCE) {
        return UCT_MEM_HANDLE_NULL;
    }

    ucs_assertv((UCS_BIT(memh_index) & memh->md_map) ||
                ucp_memh_is_zero_length(memh),
                "memh_index=%d md_map=0x%" PRIx64, memh_index, memh->md_map);
    return memh->uct[memh_index];
}

/*
 * Returns a pointer to next chunk of data as IOV entry of registered memory
 * (could be done only on some datatype classes)
 *
 * @param memh_index  Index of UCT memory handle (within the memory domain map
 *                    which was passed to @ref ucp_datatype_iter_mem_reg, or
 *                    UCP_NULL_RESOURCE to pass UCT_MEM_HANDLE_NULL.
 *
 * @return Number of iov elements.
 */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_next_iov(const ucp_datatype_iter_t *dt_iter,
                           size_t max_length, ucp_rsc_index_t memh_index,
                           unsigned dt_mask, ucp_datatype_iter_t *next_iter,
                           uct_iov_t *iov, size_t max_iov)
{
    ucs_assert(max_iov >= 1);
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_CONTIG, dt_mask)) {
#ifdef __clang_analyzer__
        /* clang analyzer falsely warns about next_iter being used uninitialized
           in ucp_datatype_iter_copy_position() IOV case */
        next_iter->type.iov.iov_index  = 0;
        next_iter->type.iov.iov_offset = 0;
#endif
        iov[0].length = ucp_datatype_iter_next_ptr(dt_iter, max_length,
                                                   next_iter, &iov[0].buffer);
        iov[0].memh   = ucp_datatype_iter_uct_memh(dt_iter->type.contig.memh,
                                                   memh_index);
        iov[0].stride = 0;
        iov[0].count  = 1;
        return 1;
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        return ucp_datatype_iter_iov_next_iov(dt_iter, max_length, memh_index,
                                              next_iter, iov, max_iov);
    } else {
        /* Silence compiler warning */
        next_iter->offset = dt_iter->offset;
        iov[0].length     = 0;
        iov[0].buffer     = NULL;
        iov[0].memh       = UCT_MEM_HANDLE_NULL;
        ucs_bug("unsupported datatype %s",
                ucp_datatype_class_names[dt_iter->dt_class]);
        return 0;
    }
}

/* Return the length of the next descriptor cut from the rest of the element,
 * so that neither the descriptor nor the rest of the element is shorter than
 * min_frag */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_sgl_next_frag_length(size_t remaining, size_t max_length,
                                       size_t min_frag)
{
    /* The descriptor is never shorter than min_frag, even if it exceeds the
     * remaining batch length */
    size_t length = ucs_max(max_length, min_frag);

    if (remaining <= length) {
        return remaining;
    }

    if ((remaining - length) >= min_frag) {
        return length;
    }

    /* The rest after the descriptor would be too short: shorten the descriptor
     * to leave exactly min_frag, or take the whole rest if it cannot be cut
     * into two descriptors of at least min_frag */
    return (remaining >= (2 * min_frag)) ? (remaining - min_frag) : remaining;
}

/* Fill a batch of up to max_frag_count descriptors from the SGL element list,
 * starting at the current iterator position. Each descriptor covers a
 * contiguous part of a single element, so an element is posted as one or more
 * descriptors, depending on the remaining batch length max_total_length.
 * Zero-length elements are skipped. */
static UCS_F_ALWAYS_INLINE size_t
ucp_datatype_iter_next_sgl_frags(const ucp_datatype_iter_t *dt_iter,
                                 const uint64_t *remote_addrs,
                                 const ucp_dt_sgl_blocks_t *blocks,
                                 size_t max_frag_count,
                                 size_t max_total_length, size_t min_frag,
                                 ucp_datatype_iter_t *next_iter,
                                 void **out_buffers, size_t *out_lengths,
                                 uint64_t *out_remote_addrs,
                                 size_t *out_elem_indices)
{
    size_t elem_index   = dt_iter->offset;
    size_t frag_offset  = dt_iter->type.sgl.frag_offset;
    size_t desc_count   = 0;
    size_t total_length = 0;
    size_t elem_length, piece_length, frag_length;

    ucs_assert(dt_iter->dt_class == UCP_DATATYPE_SGL);
    ucs_assert(max_frag_count >= 1);
    ucs_assert(max_total_length > 0);
    ucp_datatype_iter_sgl_check(dt_iter, blocks);

    while ((desc_count < max_frag_count) && (total_length < max_total_length) &&
           (elem_index < dt_iter->length)) {
        elem_length = ucp_datatype_iter_sgl_elem_length(dt_iter, blocks,
                                                        elem_index);
        if (elem_length > 0) {
            piece_length = ucp_datatype_iter_sgl_piece(
                    dt_iter, blocks, elem_index, frag_offset,
                    &out_buffers[desc_count]);
            frag_length  = ucp_datatype_iter_sgl_next_frag_length(
                    piece_length, max_total_length - total_length, min_frag);

            out_lengths[desc_count]      = frag_length;
            out_remote_addrs[desc_count] = remote_addrs[elem_index] +
                                           frag_offset;
            out_elem_indices[desc_count] = elem_index;
            ++desc_count;

            frag_offset  += frag_length;
            total_length += frag_length;
            if (frag_offset < elem_length) {
                continue;
            }
        }

        ++elem_index;
        frag_offset = 0;
    }

    ucs_assertv((elem_index == dt_iter->length) || (desc_count > 0),
                "dt_iter=%p offset=%zu length=%zu frag_offset=%zu "
                "desc_count=%zu",
                dt_iter, dt_iter->offset, dt_iter->length,
                dt_iter->type.sgl.frag_offset, desc_count);

    next_iter->offset               = elem_index;
    next_iter->type.sgl.frag_offset = frag_offset;

    return desc_count;
}

/*
 * Copy iterator position only.
 * 'src_dt_iter' must be initialized from the same datatype object as 'dt_iter',
 * or returned as 'next_iter' from @ref ucp_datatype_iter_next_pack
 * @ref ucp_datatype_iter_next_unpack, @ref ucp_datatype_iter_next_iov or
 * @ref ucp_datatype_iter_next_sgl_frags that were used on 'dt_iter'.
 */
static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_copy_position(ucp_datatype_iter_t *dt_iter,
                                const ucp_datatype_iter_t *src_dt_iter,
                                unsigned dt_mask)
{
    dt_iter->offset = src_dt_iter->offset;
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        dt_iter->type.iov.iov_index  = src_dt_iter->type.iov.iov_index;
        dt_iter->type.iov.iov_offset = src_dt_iter->type.iov.iov_offset;
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_SGL, dt_mask)) {
        dt_iter->type.sgl.frag_offset = src_dt_iter->type.sgl.frag_offset;
    }
}

/*
 * Check if the iterator has reached the end
 */
static UCS_F_ALWAYS_INLINE int
ucp_datatype_iter_is_end(const ucp_datatype_iter_t *dt_iter)
{
    ucs_assertv(dt_iter->offset <= dt_iter->length,
                "dt_iter=%p dt_iter->offset=%zu dt_iter->length=%zu", dt_iter,
                dt_iter->offset, dt_iter->length);

    return dt_iter->offset == dt_iter->length;
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_rewind(ucp_datatype_iter_t *dt_iter, unsigned dt_mask)
{
    dt_iter->offset = 0;
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        dt_iter->type.iov.iov_index  = 0;
        dt_iter->type.iov.iov_offset = 0;
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_SGL, dt_mask)) {
        dt_iter->type.sgl.frag_offset = 0;
    }
}

static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_seek(ucp_datatype_iter_t *dt_iter, size_t offset,
                       unsigned dt_mask)
{
    ucs_assertv(offset <= dt_iter->length,
                "dt_iter=%p offset=%zu dt_iter->length=%zu", dt_iter,
                offset, dt_iter->length);
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        ucp_datatype_iter_iov_seek(dt_iter, offset);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_SGL, dt_mask)) {
        dt_iter->type.sgl.frag_offset = 0;
        dt_iter->offset               = offset;
    } else {
        dt_iter->offset = offset;
    }
}

/*
 * Register memory and update iterator state
 */
static UCS_F_ALWAYS_INLINE ucs_status_t ucp_datatype_iter_mem_reg(
        ucp_context_h context, ucp_datatype_iter_t *dt_iter,
        ucp_md_map_t md_map, unsigned uct_flags, unsigned dt_mask)
{
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_CONTIG, dt_mask)) {
        return ucp_datatype_iter_mem_reg_single(
                context, dt_iter->type.contig.buffer, dt_iter->length,
                (ucs_memory_type_t)dt_iter->mem_info.type, md_map, uct_flags,
                &dt_iter->type.contig.memh);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        return ucp_datatype_iter_iov_mem_reg(context, dt_iter, md_map,
                                             uct_flags);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_GENERIC,
                                          dt_mask)) {
        return UCS_OK;
    } else {
        ucs_error("datatype %s does not support registration",
                  ucp_datatype_class_names[dt_iter->dt_class]);
        return UCS_ERR_INVALID_PARAM;
    }
}

static UCS_F_ALWAYS_INLINE int
ucp_datatype_iter_sgl_owns_memhs(const ucp_datatype_iter_t *dt_iter)
{
    return (dt_iter->type.sgl.memhs != NULL) &&
           !ucp_memh_is_user_memh(dt_iter->type.sgl.memhs[0]);
}

/*
 * De-register memory and update iterator state
 */
static UCS_F_ALWAYS_INLINE void
ucp_datatype_iter_mem_dereg(ucp_datatype_iter_t *dt_iter, unsigned dt_mask)
{
    if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_CONTIG, dt_mask)) {
        ucp_datatype_iter_mem_dereg_single(&dt_iter->type.contig.memh);
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_IOV, dt_mask)) {
        if (dt_iter->type.iov.memh != NULL) {
            ucp_datatype_iter_iov_mem_dereg(dt_iter);
        }
    } else if (ucp_datatype_iter_is_class(dt_iter, UCP_DATATYPE_SGL, dt_mask)) {
        if (ucp_datatype_iter_sgl_owns_memhs(dt_iter)) {
            ucp_datatype_iter_sgl_mem_dereg(dt_iter);
        }
    }
}

static UCS_F_ALWAYS_INLINE ucs_status_t ucp_datatype_iter_unpack_single(
        ucp_worker_h worker, void *buffer, size_t count, const void *data,
        size_t length, int truncation, const ucp_request_param_t *param)
{
    ucp_datatype_iter_t dt_iter;
    ucs_status_t status;

    status = ucp_datatype_iter_init_unpack(worker->context, buffer, count,
                                           &dt_iter, param);
    if (status != UCS_OK) {
        goto out;
    }

    if (truncation && (dt_iter.length < length)) {
        ucs_debug("message truncated: recv_length %zu dt_iter.length %zu",
                  length, dt_iter.length);
        status = UCS_ERR_MESSAGE_TRUNCATED;
        goto out_cleanup;
    }

    status = ucp_datatype_iter_unpack(&dt_iter, worker, length, 0, data);

out_cleanup:
    ucp_datatype_iter_cleanup(&dt_iter, 0, UCP_DT_MASK_ALL);
out:
    return status;
}

#endif
