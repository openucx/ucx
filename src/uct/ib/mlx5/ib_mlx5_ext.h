/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_IB_MLX5_EXT_H_
#define UCT_IB_MLX5_EXT_H_

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <stdint.h>

#include <uct/api/uct.h>
#include <uct/base/uct_iface.h>
#include <ucs/type/status.h>
#include <ucs/sys/stubs.h>

BEGIN_C_DECLS

/* RC-specific provider hooks. */

enum {
    /**
     * Require successful provider attachment at interface creation. If
     * iface_init fails, abort interface creation. If unset, normal RC
     * continues without the provider when attachment fails. This policy does
     * not suppress ordinary RC errors or endpoint hook errors.
     */
    UCT_RC_MLX5_EXT_FLAG_REQUIRE_IFACE_ATTACH = UCS_BIT(0)
};


/**
 * @brief RC mlx5 operations implemented by an external plugin provider.
 */
typedef struct uct_rc_mlx5_ext_ops {
    /**
     * Interface attachment policy flags; see
     * @ref UCT_RC_MLX5_EXT_FLAG_REQUIRE_IFACE_ATTACH.
     */
    uint64_t        flags;

    /**
     * @brief Initialize provider state on an existing RC interface.
     *
     * @param [in]  iface       Existing RC interface.
     * @param [out] iface_ctx_p Provider context, published only on success.
     * @return UCS_OK on success, or an error if initialization failed.
     */
    ucs_status_t (*iface_init)(uct_iface_h iface, void **iface_ctx_p);

    /**
     * @brief Release provider interface state after endpoint cleanup.
     *
     * @param [in] iface_ctx Provider context from iface_init.
     */
    void (*iface_cleanup)(void *iface_ctx);

    /**
     * @brief Initialize provider state on an existing RC endpoint.
     *
     * Called by uct_ep_activate() after the upper layer confirms both
     * endpoints are ready for data transfer, rather than during EP creation.
     *
     * @param [in]  ep        Existing RC endpoint.
     * @param [in]  iface_ctx Provider context from iface_init.
     * @param [out] ep_ctx_p  Non-NULL provider context required on success,
     *                       published only on success.
     * @return UCS_OK on success, or an error if initialization failed.
     */
    ucs_status_t (*ep_init)(uct_ep_h ep, void *iface_ctx, void **ep_ctx_p);

    /**
     * @brief Release provider endpoint state.
     *
     * Called when the endpoint is destroyed, while its QP still exists. If
     * the provider implements ep_qp_cleanup, the context must remain valid
     * until that hook is called.
     *
     * @param [in] ep_ctx Provider context from ep_init.
     */
    void (*ep_cleanup)(void *ep_ctx);

    /**
     * @brief Return the latest available cached endpoint bandwidth.
     *
     * This optional hook requires the endpoint bandwidth-query attribute
     * extension. It may be omitted when that extension is unavailable.
     *
     * @param [in]     ep_ctx  Provider context from ep_init.
     * @param [in,out] ep_attr Requested attributes and provider-owned outputs.
     * @return UCS_OK if the requested bandwidth was filled.
     */
    ucs_status_t (*ep_query)(void *ep_ctx, uct_ep_attr_t *ep_attr);

    /**
     * @brief Release provider endpoint state after the QP is destroyed.
     *
     * This optional hook is called once for every provider context returned
     * from ep_init, after ep_cleanup and before iface_cleanup. The QP is
     * destroyed asynchronously, so the endpoint no longer exists and must not
     * be accessed. Release here the resources which outstanding send requests
     * of the QP may still use, and the provider context itself.
     *
     * @param [in] ep_ctx Provider context from ep_init.
     */
    void (*ep_qp_cleanup)(void *ep_ctx);

    /**
     * @brief Provider implementation of @ref uct_ep_put_sgl_zcopy.
     *
     * This optional hook handles the requests which the transport delegates
     * to the provider.
     *
     * @param [in] ep_ctx       Provider context from ep_init.
     * @param [in] ep           Endpoint to write on.
     * @param [in] buffers      Array of local buffer pointers.
     * @param [in] lengths      Array of block lengths in bytes.
     * @param [in] memhs        Array of local memory handles.
     * @param [in] remote_addrs Array of remote addresses.
     * @param [in] rkeys        Array of remote keys.
     * @param [in] counts       Array of block counts per element, or NULL.
     * @param [in] strides      Array of local strides in bytes per element,
     *                          or NULL.
     * @param [in] count        Number of elements in the arrays.
     * @param [in] comp         Completion handle.
     * @return UCS_OK or UCS_INPROGRESS on success, or an error status.
     */
    ucs_status_t (*ep_put_sgl_zcopy)(
            void *ep_ctx, uct_ep_h ep, void * const *buffers,
            const size_t *lengths, uct_mem_h const *memhs,
            const uint64_t *remote_addrs, uct_rkey_t const *rkeys,
            const size_t *counts, const size_t *strides, size_t count,
            uct_completion_t *comp);

    /**
     * @brief Provider implementation of @ref uct_ep_get_sgl_zcopy.
     *
     * This optional hook handles the requests which the transport delegates
     * to the provider.
     *
     * @param [in] ep_ctx       Provider context from ep_init.
     * @param [in] ep           Endpoint to read on.
     * @param [in] buffers      Array of local buffer pointers.
     * @param [in] lengths      Array of block lengths in bytes.
     * @param [in] memhs        Array of local memory handles.
     * @param [in] remote_addrs Array of remote addresses.
     * @param [in] rkeys        Array of remote keys.
     * @param [in] counts       Array of block counts per element, or NULL.
     * @param [in] strides      Array of local strides in bytes per element,
     *                          or NULL.
     * @param [in] count        Number of elements in the arrays.
     * @param [in] comp         Completion handle.
     * @return UCS_OK or UCS_INPROGRESS on success, or an error status.
     */
    ucs_status_t (*ep_get_sgl_zcopy)(
            void *ep_ctx, uct_ep_h ep, void * const *buffers,
            const size_t *lengths, uct_mem_h const *memhs,
            const uint64_t *remote_addrs, uct_rkey_t const *rkeys,
            const size_t *counts, const size_t *strides, size_t count,
            uct_completion_t *comp);
} uct_rc_mlx5_ext_ops_t;


/**
 * @brief External plugin operations.
 */
typedef struct uct_ib_mlx5_ext_ops {
    char name[UCT_COMPONENT_NAME_MAX]; /**< Plugin name */

    /**
     * Table of RC-specific operations implemented by the plugin provider,
     * used only when the RC transport is enabled.
     */
    const uct_rc_mlx5_ext_ops_t *rc_ops;
} uct_ib_mlx5_ext_ops_t;

/**
 * @brief Release mlx5 external extension.
 */
void uct_ib_mlx5_ext_cleanup(void);

/**
 * @brief Unregister the first external plugin matching a name.
 *
 * @param [in] name Plugin name.
 */
void uct_ib_mlx5_ext_unregister(const char *name);

/**
 * @brief Register an external plugin.
 *
 * @param [in] ops Plugin operations.
 *
 * @return UCS_OK on success, or an error if registration failed.
 */
ucs_status_t uct_ib_mlx5_ext_register(const uct_ib_mlx5_ext_ops_t *ops);

const uct_rc_mlx5_ext_ops_t *uct_ib_mlx5_ext_get_rc_provider(void);

END_C_DECLS

#endif /* UCT_IB_MLX5_EXT_H_ */
