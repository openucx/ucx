/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifndef UCT_MUSA_BASE_H_
#define UCT_MUSA_BASE_H_

#include "musa_utils.h"

#include <uct/base/uct_md.h>

BEGIN_C_DECLS

ucs_status_t uct_musa_base_get_device_count(unsigned *count_p);

ucs_status_t
uct_musa_base_get_sys_dev(unsigned device, ucs_sys_device_t *sys_dev_p);

ucs_status_t
uct_musa_base_get_device_by_sys_dev(ucs_sys_device_t sys_dev, int *device_p);

ucs_status_t
uct_musa_base_query_md_resources(uct_component_h component,
                                 uct_md_resource_desc_t **resources_p,
                                 unsigned *num_resources_p);

END_C_DECLS

#endif
