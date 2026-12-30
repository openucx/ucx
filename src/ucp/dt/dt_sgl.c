/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "dt_sgl.h"

#include <ucp/core/ucp_context.h>
#include <ucp/core/ucp_mm.h>
#include <ucp/core/ucp_rkey.inl>


ucs_status_t ucp_dt_sgl_check_same_mem_info(ucp_context_h context,
                                            void * const *buffers,
                                            const size_t *lengths,
                                            size_t count,
                                            const ucp_memory_info_t *mem_info)
{
    ucs_status_t status;
    size_t i;

    for (i = 0; i < count; ++i) {
        status = ucp_dt_mem_info_check_elem(context, buffers[i], lengths[i],
                                            mem_info, "sgl", i, count);
        if (status != UCS_OK) {
            return status;
        }
    }

    return UCS_OK;
}

/*
 * An RMA operation moves only the rkey of the first SGL element to a
 * configuration for the current endpoint configuration, and the SGL protocols
 * use only the configuration of the first rkey. So another rkey can still have
 * the same configuration for a previous endpoint configuration.
 */
static int
ucp_dt_sgl_rkey_config_is_compatible(ucp_rkey_h rkey, ucp_rkey_h ref_rkey)
{
#if ENABLE_PARAMS_CHECK
    ucp_worker_h worker = ref_rkey->ep->worker;

    return ucp_rkey_config_is_equal_except_ep_cfg(
            ucp_rkey_config(worker, rkey)->key,
            ucp_rkey_config(worker, ref_rkey)->key);
#else
    return 0;
#endif
}

ucs_status_t ucp_dt_sgl_check_same_rkey_config(const ucp_rkey_h *rkeys,
                                               size_t count)
{
    ucp_rkey_h ref_rkey = rkeys[0];
    ucp_rkey_h rkey;
    size_t i;

    if (ucs_unlikely(ref_rkey == NULL)) {
        ucs_error("sgl[0]: rkey is NULL");
        return UCS_ERR_INVALID_PARAM;
    }

    for (i = 1; i < count; ++i) {
        rkey = rkeys[i];
        if (ucs_unlikely(rkey == NULL)) {
            ucs_error("sgl[%zu]: rkey is NULL", i);
            return UCS_ERR_INVALID_PARAM;
        }

#if ENABLE_PARAMS_CHECK
        if (ucs_unlikely(rkey->ep != ref_rkey->ep)) {
            ucs_error("sgl[%zu]: rkey %p was unpacked on ep %p, but sgl[0] "
                      "rkey %p was unpacked on ep %p, all rkeys must belong "
                      "to the same endpoint",
                      i, rkey, rkey->ep, ref_rkey, ref_rkey->ep);
            return UCS_ERR_INVALID_PARAM;
        }
#endif

        if (ucs_unlikely(rkey->cfg_index != ref_rkey->cfg_index) &&
            !ucp_dt_sgl_rkey_config_is_compatible(rkey, ref_rkey)) {
            ucs_error("sgl[%zu]: rkey %p has cfg_index %u, but sgl[0] rkey %p "
                      "has cfg_index %u, all rkeys must map to the same "
                      "remote endpoint configuration",
                      i, rkey, rkey->cfg_index, ref_rkey,
                      ref_rkey->cfg_index);
            return UCS_ERR_INVALID_PARAM;
        }
    }

    return UCS_OK;
}

ucs_status_t ucp_dt_sgl_check_lengths(const size_t *local_lengths,
                                      const ucp_dt_sgl_blocks_t *local_blocks,
                                      const size_t *remote_lengths,
                                      size_t count)
{
    size_t i, local_length;

    for (i = 0; i < count; ++i) {
        if ((local_blocks->counts != NULL) && (local_blocks->counts[i] > 1) &&
            ucs_unlikely(local_blocks->strides[i] < local_lengths[i])) {
            ucs_error("sgl[%zu]: local stride %zu is smaller than block "
                      "length %zu", i, local_blocks->strides[i],
                      local_lengths[i]);
            return UCS_ERR_INVALID_PARAM;
        }

        local_length = ucp_dt_sgl_elem_length(local_lengths,
                                              local_blocks->counts, i);
        if (ucs_unlikely(local_length != remote_lengths[i])) {
            ucs_error("sgl[%zu]: local length %zu does not match remote "
                      "length %zu, the total lengths of both sides must be "
                      "equal", i, local_length, remote_lengths[i]);
            return UCS_ERR_INVALID_PARAM;
        }
    }

    return UCS_OK;
}
