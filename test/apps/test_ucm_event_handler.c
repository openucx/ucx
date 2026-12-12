/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <ucm/api/ucm.h>

#include <stdio.h>


static void event_handler(ucm_event_type_t event_type, ucm_event_t *event,
                          void *arg)
{
}

int main(int argc, char **argv)
{
    ucs_status_t status;

    /* The first handler installs the memory hooks */
    status = ucm_set_event_handler(UCM_EVENT_VM_UNMAPPED, 0, event_handler,
                                   NULL);
    if (status != UCS_OK) {
        fprintf(stderr, "ucm_set_event_handler() failed\n");
        return -1;
    }

    ucm_unset_event_handler(UCM_EVENT_VM_UNMAPPED, event_handler, NULL);
    printf("done\n");
    return 0;
}
