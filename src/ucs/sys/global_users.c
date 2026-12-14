/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "global_users.h"

#include <ucs/debug/assert.h>
#include <ucs/debug/log.h>
#include <pthread.h>


static struct {
    pthread_mutex_t lock;
    unsigned        count;
    ucs_list_link_t handlers;
} ucs_global_users = {
    .lock     = PTHREAD_MUTEX_INITIALIZER,
    .count    = 0,
    .handlers = UCS_LIST_INITIALIZER(&ucs_global_users.handlers,
                                     &ucs_global_users.handlers)
};


void ucs_global_users_handler_add(ucs_global_users_handler_t *handler)
{
    pthread_mutex_lock(&ucs_global_users.lock);
    ucs_list_add_tail(&ucs_global_users.handlers, &handler->list);
    if ((ucs_global_users.count > 0) && (handler->init != NULL)) {
        handler->init();
    }
    pthread_mutex_unlock(&ucs_global_users.lock);
}

void ucs_global_users_handler_remove(ucs_global_users_handler_t *handler)
{
    pthread_mutex_lock(&ucs_global_users.lock);
    ucs_list_del(&handler->list);
    pthread_mutex_unlock(&ucs_global_users.lock);
}

void ucs_global_users_add(void)
{
    ucs_global_users_handler_t *handler;

    pthread_mutex_lock(&ucs_global_users.lock);
    if (ucs_global_users.count++ == 0) {
        ucs_list_for_each(handler, &ucs_global_users.handlers, list) {
            if (handler->init != NULL) {
                handler->init();
            }
        }
    }
    pthread_mutex_unlock(&ucs_global_users.lock);
}

void ucs_global_users_remove(void)
{
    ucs_global_users_handler_t *handler;
    ucs_list_link_t *elem;

    pthread_mutex_lock(&ucs_global_users.lock);
    ucs_assert(ucs_global_users.count > 0);
    if (--ucs_global_users.count == 0) {
        ucs_debug("releasing process-wide state after the last user");
        for (elem = ucs_global_users.handlers.prev;
             elem != &ucs_global_users.handlers; elem = elem->prev) {
            handler = ucs_container_of(elem, ucs_global_users_handler_t, list);
            if (handler->cleanup != NULL) {
                handler->cleanup();
            }
        }
    }
    pthread_mutex_unlock(&ucs_global_users.lock);
}
