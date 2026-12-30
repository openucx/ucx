/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */


#ifndef UCP_DT_SGL_H_
#define UCP_DT_SGL_H_

#include <ucp/api/ucp.h>
#include <ucp/dt/dt.h>


#define UCP_DT_IS_SGL(_datatype) \
    (((_datatype) & UCP_DATATYPE_CLASS_MASK) == UCP_DATATYPE_SGL)


typedef struct {
    const size_t *counts;  /* Blocks per element, or NULL */
    const size_t *strides; /* Local block strides, or NULL */
} ucp_dt_sgl_blocks_t;


static UCS_F_ALWAYS_INLINE ucp_dt_sgl_blocks_t
ucp_dt_sgl_local_blocks(const ucp_dt_local_sgl_t *local)
{
    ucp_dt_sgl_blocks_t blocks = {NULL, NULL};

    if (local->field_mask & UCP_DT_LOCAL_SGL_FIELD_COUNTS) {
        blocks.counts  = local->counts;
        blocks.strides = local->strides;
    }

    return blocks;
}


static UCS_F_ALWAYS_INLINE size_t
ucp_dt_sgl_elem_length(const size_t *lengths, const size_t *counts,
                       size_t index)
{
    return (counts == NULL) ? lengths[index] : (lengths[index] * counts[index]);
}


/**
 * Get the total length of all SGL elements, and the length of the shortest
 * non-empty block
 *
 * @param [in]     lengths        Array of block lengths
 * @param [in]     counts         Array of block counts, or NULL
 * @param [in]     count          Number of entries in the @a lengths array
 * @param [out]    min_length_p   Length of the shortest non-empty block, or 0
 *                                if all the elements are empty
 *
 * @return Total length of all the SGL elements
 */
static inline size_t
ucp_dt_sgl_length(const size_t *lengths, const size_t *counts, size_t count,
                  size_t *min_length_p)
{
    size_t elem_it, elem_length, total_length = 0, min_length = SIZE_MAX;

    for (elem_it = 0; elem_it < count; ++elem_it) {
        elem_length   = ucp_dt_sgl_elem_length(lengths, counts, elem_it);
        total_length += elem_length;
        if ((elem_length != 0) && (lengths[elem_it] < min_length)) {
            min_length = lengths[elem_it];
        }
    }

    *min_length_p = (min_length == SIZE_MAX) ? 0 : min_length;
    return total_length;
}


/**
 * Check that all SGL entries match the given memory info
 *
 * @param [in]     context        Context for memory detection
 * @param [in]     buffers        Array of buffer pointers to check
 * @param [in]     lengths        Array of buffer lengths
 * @param [in]     count          Number of entries in @a buffers / @a lengths
 * @param [in]     mem_info       Compare the SGL entries to this memory info
 *
 * @return UCS_OK if all SGL entries match the given memory info, otherwise
 *         return UCS_ERR_INVALID_PARAM
 */
ucs_status_t ucp_dt_sgl_check_same_mem_info(ucp_context_h context,
                                            void * const *buffers,
                                            const size_t *lengths,
                                            size_t count,
                                            const ucp_memory_info_t *mem_info);


/**
 * Check that all rkeys in an SGL map to the same remote endpoint configuration
 *
 * @param [in]     rkeys          Array of remote keys to check
 * @param [in]     count          Number of entries in the @a rkeys array
 *
 * @return UCS_OK if all rkeys share the same configuration, otherwise return
 *         UCS_ERR_INVALID_PARAM
 */
ucs_status_t ucp_dt_sgl_check_same_rkey_config(const ucp_rkey_h *rkeys,
                                               size_t count);


/**
 * Check that the local SGL blocks do not overlap, and that the local and the
 * remote SGL elements have matching lengths
 *
 * @param [in]     local_lengths  Array of local block lengths
 * @param [in]     local_blocks   Local block counts and strides
 * @param [in]     remote_lengths Array of remote buffer lengths
 * @param [in]     count          Number of entries in the lengths arrays
 *
 * @return UCS_OK if no local stride is smaller than its block length and every
 *         local length is equal to the respective remote length, otherwise
 *         return UCS_ERR_INVALID_PARAM
 */
ucs_status_t ucp_dt_sgl_check_lengths(const size_t *local_lengths,
                                      const ucp_dt_sgl_blocks_t *local_blocks,
                                      const size_t *remote_lengths,
                                      size_t count);

#endif
