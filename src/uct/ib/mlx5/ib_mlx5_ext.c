/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include "ib_mlx5_ext.h"

#include <ucs/datastruct/list.h>
#include <ucs/debug/log.h>
#include <ucs/debug/memtrack_int.h>
#include <ucs/sys/compiler.h>
#include <string.h>

typedef struct uct_ib_mlx5_ext_plugin {
    ucs_list_link_t       list;
    uct_ib_mlx5_ext_ops_t ops;
} uct_ib_mlx5_ext_plugin_t;

UCS_LIST_HEAD(uct_ib_mlx5_ext_plugins);

const uct_rc_mlx5_ext_ops_t *uct_ib_mlx5_ext_get_rc_provider(void)
{
    uct_ib_mlx5_ext_plugin_t *plugin;

    ucs_list_for_each(plugin, &uct_ib_mlx5_ext_plugins, list) {
        if (plugin->ops.rc_ops != NULL) {
            return plugin->ops.rc_ops;
        }
    }

    return NULL;
}

void uct_ib_mlx5_ext_cleanup(void)
{
    uct_ib_mlx5_ext_plugin_t *plugin, *tmp;

    ucs_list_for_each_safe(plugin, tmp, &uct_ib_mlx5_ext_plugins, list) {
        ucs_list_del(&plugin->list);
        ucs_free(plugin);
    }
}

void uct_ib_mlx5_ext_unregister(const char *name)
{
    uct_ib_mlx5_ext_plugin_t *plugin, *tmp;

    if (name == NULL) {
        return;
    }

    ucs_list_for_each_safe(plugin, tmp, &uct_ib_mlx5_ext_plugins, list) {
        if (!strncmp(plugin->ops.name, name, UCT_COMPONENT_NAME_MAX)) {
            ucs_list_del(&plugin->list);
            ucs_free(plugin);
            return;
        }
    }
}

ucs_status_t uct_ib_mlx5_ext_register(const uct_ib_mlx5_ext_ops_t *ops)
{
    uct_ib_mlx5_ext_plugin_t *plugin;
    unsigned num_plugins;

    if (ucs_unlikely(ops == NULL)) {
        ucs_warn("ib mlx5 ext: ignored NULL plugin");
        return UCS_ERR_INVALID_PARAM;
    }

    plugin = ucs_malloc(sizeof(*plugin), "mlx5_ext_plugin");
    if (ucs_unlikely(plugin == NULL)) {
        ucs_error("ib mlx5 ext: failed to allocate plugin entry for %.*s",
                  UCT_COMPONENT_NAME_MAX, ops->name);
        return UCS_ERR_NO_MEMORY;
    }

    plugin->ops                                  = *ops;
    plugin->ops.name[UCT_COMPONENT_NAME_MAX - 1] = '\0';

    ucs_list_add_tail(&uct_ib_mlx5_ext_plugins, &plugin->list);
    num_plugins = ucs_list_length(&uct_ib_mlx5_ext_plugins);

    ucs_debug("ib mlx5 ext: registered plugin name %s rc_ops %s (total %u)",
              plugin->ops.name,
              (plugin->ops.rc_ops != NULL) ? "supported" : "unsupported",
              num_plugins);
    return UCS_OK;
}
