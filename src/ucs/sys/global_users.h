/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCS_GLOBAL_USERS_H_
#define UCS_GLOBAL_USERS_H_

#include <ucs/datastruct/list.h>
#include <ucs/sys/compiler_def.h>

BEGIN_C_DECLS

/**
 * Handler of process-wide state that must not outlive the users of UCX.
 *
 * A user is a UCP context, a UCT memory domain, or a UCT remote key which can
 * outlive its memory domain and hold process-wide state. When the first user
 * arrives, @a init is called, and when the last user is gone, @a cleanup is
 * called. State that is initialized on first use must be initialized again on
 * the next use after @a cleanup. Both callbacks run with the users lock held,
 * so they must not call the functions in this file, nor dlopen() or dlclose(),
 * since library constructors register handlers with the loader lock held.
 */
typedef struct ucs_global_users_handler {
    void            (*init)(void);    /**< First user arrived, may be NULL */
    void            (*cleanup)(void); /**< Last user is gone, may be NULL */
    ucs_list_link_t list;
} ucs_global_users_handler_t;


/**
 * Register a handler. If there are users already, its @a init is called.
 *
 * @param [in] handler  Handler to register, must stay valid until it is
 *                      removed.
 */
void ucs_global_users_handler_add(ucs_global_users_handler_t *handler);


/**
 * Remove a handler that was registered with
 * @ref ucs_global_users_handler_add. Its @a cleanup is not called.
 *
 * @param [in] handler  Handler to remove.
 */
void ucs_global_users_handler_remove(ucs_global_users_handler_t *handler);


/**
 * Add a user. If it is the first one, call @a init of all handlers in
 * registration order.
 */
void ucs_global_users_add(void);


/**
 * Remove a user that was added with @ref ucs_global_users_add. If it is the
 * last one, call @a cleanup of all handlers in reverse registration order.
 */
void ucs_global_users_remove(void);

END_C_DECLS

#endif
