/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCS_PROCESS_STATE_H_
#define UCS_PROCESS_STATE_H_

#include <ucs/datastruct/list.h>
#include <ucs/sys/compiler_def.h>

BEGIN_C_DECLS

/**
 * Handler of process-wide state that must not outlive the users of UCX.
 *
 * The users which hold the process-wide state are UCP contexts, UCT memory
 * domains, and UCT remote keys which can outlive their memory domain. When the
 * first user holds it, @a init is called, and when the last user releases it,
 * @a cleanup is called. State that is initialized on first use must be
 * initialized again on the next use after @a cleanup. Both callbacks run with
 * the lock of the process state held, so they must not call the functions in
 * this file, nor dlopen() or dlclose(), since library constructors register
 * handlers with the loader lock held.
 */
typedef struct ucs_process_state_handler {
    void            (*init)(void);    /**< First user holds the state, may be
                                           NULL */
    void            (*cleanup)(void); /**< Last user released the state, may be
                                           NULL */
    ucs_list_link_t list;
} ucs_process_state_handler_t;


/**
 * Register a handler. If the process state is held already, its @a init is
 * called.
 *
 * @param [in] handler  Handler to register, must stay valid until it is
 *                      unregistered.
 */
void ucs_process_state_register(ucs_process_state_handler_t *handler);


/**
 * Unregister a handler that was registered with
 * @ref ucs_process_state_register. Its @a cleanup is not called.
 *
 * @param [in] handler  Handler to unregister.
 */
void ucs_process_state_unregister(ucs_process_state_handler_t *handler);


/**
 * Hold the process state. If no other user holds it, call @a init of all
 * handlers in registration order.
 */
void ucs_process_state_hold(void);


/**
 * Release the process state that was held with @ref ucs_process_state_hold.
 * If no other user holds it, call @a cleanup of all handlers in reverse
 * registration order.
 */
void ucs_process_state_release(void);

END_C_DECLS

#endif
