/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "musa_copy_md.h"

#include <uct/musa/base/musa_base.h>

#include <ucs/type/class.h>
#include <ucs/sys/stubs.h>

typedef struct {
    uct_md_t super;
} uct_musa_md_t;

static ucs_status_t uct_musa_md_query(uct_md_h md,
                                      uct_md_attr_v2_t *md_attr)
{
    (void)md;
    uct_md_base_md_query(md_attr);
    return UCS_OK;
}

static void uct_musa_md_close(uct_md_h md)
{
    ucs_free(ucs_derived_of(md, uct_musa_md_t));
}

static uct_md_ops_t uct_musa_md_ops = {
    .close              = uct_musa_md_close,
    .query              = uct_musa_md_query,
    .mem_alloc          = (uct_md_mem_alloc_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_free           = (uct_md_mem_free_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_advise         = (uct_md_mem_advise_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_reg            = (uct_md_mem_reg_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_dereg          = (uct_md_mem_dereg_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_query          = (uct_md_mem_query_func_t)
                          ucs_empty_function_return_unsupported,
    .mkey_pack          = (uct_md_mkey_pack_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_attach         = (uct_md_mem_attach_func_t)
                          ucs_empty_function_return_unsupported,
    .detect_memory_type = (uct_md_detect_memory_type_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_elem_pack      = (uct_md_mem_elem_pack_func_t)
                          ucs_empty_function_return_unsupported,
    .mem_elem_release   = (uct_md_mem_elem_release_func_t)
                          ucs_empty_function
};

static ucs_status_t
uct_musa_md_open(uct_component_h component, const char *md_name,
                 const uct_md_config_t *config, uct_md_h *md_p)
{
    uct_musa_md_t *md;
    unsigned device_count;
    ucs_status_t status;

    status = uct_musa_base_get_device_count(&device_count);
    if (status != UCS_OK) {
        return status;
    }

    md = ucs_calloc(1, sizeof(*md), "musa md");
    if (md == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    md->super.ops       = &uct_musa_md_ops;
    md->super.component = component;
    (void)md_name;
    (void)config;
    (void)device_count;
    *md_p               = &md->super;
    return UCS_OK;
}

uct_component_t uct_musa_component = {
    .query_md_resources = uct_musa_base_query_md_resources,
    .md_open            = uct_musa_md_open,
    .cm_open            = (uct_component_cm_open_func_t)
                          ucs_empty_function_return_unsupported,
    .rkey_unpack        = uct_md_stub_rkey_unpack,
    .rkey_ptr           = (uct_component_rkey_ptr_func_t)
                          ucs_empty_function_return_unsupported,
    .rkey_release       = (uct_component_rkey_release_func_t)
                          ucs_empty_function_return_success,
    .rkey_compare       = uct_base_rkey_compare,
    .name               = "musa_cpy",
    .md_config          = {
        .name   = "MUSA memory domain",
        .prefix = "MUSA_COPY_",
        .table  = uct_md_config_table,
        .size   = sizeof(uct_md_config_t)
    },
    .cm_config          = UCS_CONFIG_EMPTY_GLOBAL_LIST_ENTRY,
    .tl_list            =
        UCT_COMPONENT_TL_LIST_INITIALIZER(&uct_musa_component),
    .flags              = 0,
    .md_vfs_init        = (uct_component_md_vfs_init_func_t)
                          ucs_empty_function
};

UCT_COMPONENT_REGISTER(&uct_musa_component);
