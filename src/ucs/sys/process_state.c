/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "process_state.h"

#include <ucs/debug/assert.h>
#include <ucs/debug/log.h>
#include <pthread.h>


static struct {
    pthread_mutex_t lock;
    unsigned        num_users;
    ucs_list_link_t handlers;
} ucs_process_state = {
    .lock      = PTHREAD_MUTEX_INITIALIZER,
    .num_users = 0,
    .handlers  = UCS_LIST_INITIALIZER(&ucs_process_state.handlers,
                                      &ucs_process_state.handlers)
};


void ucs_process_state_register(ucs_process_state_handler_t *handler)
{
    pthread_mutex_lock(&ucs_process_state.lock);
    ucs_list_add_tail(&ucs_process_state.handlers, &handler->list);
    if ((ucs_process_state.num_users > 0) && (handler->init != NULL)) {
        handler->init();
    }
    pthread_mutex_unlock(&ucs_process_state.lock);
}

void ucs_process_state_unregister(ucs_process_state_handler_t *handler)
{
    pthread_mutex_lock(&ucs_process_state.lock);
    ucs_list_del(&handler->list);
    pthread_mutex_unlock(&ucs_process_state.lock);
}

void ucs_process_state_hold(void)
{
    ucs_process_state_handler_t *handler;

    pthread_mutex_lock(&ucs_process_state.lock);
    if (ucs_process_state.num_users++ == 0) {
        ucs_list_for_each(handler, &ucs_process_state.handlers, list) {
            if (handler->init != NULL) {
                handler->init();
            }
        }
    }
    pthread_mutex_unlock(&ucs_process_state.lock);
}

void ucs_process_state_release(void)
{
    ucs_process_state_handler_t *handler;
    ucs_list_link_t *elem;

    pthread_mutex_lock(&ucs_process_state.lock);
    ucs_assert(ucs_process_state.num_users > 0);
    if (--ucs_process_state.num_users == 0) {
        ucs_debug("releasing process-wide state after the last user");
        for (elem = ucs_process_state.handlers.prev;
             elem != &ucs_process_state.handlers; elem = elem->prev) {
            handler = ucs_container_of(elem, ucs_process_state_handler_t,
                                       list);
            if (handler->cleanup != NULL) {
                handler->cleanup();
            }
        }
    }
    pthread_mutex_unlock(&ucs_process_state.lock);
}
