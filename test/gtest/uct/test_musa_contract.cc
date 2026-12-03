/*
 * Copyright (C) MThreads 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#include <common/test.h>

#include <uct/api/uct.h>
#include <uct/api/v2/uct_v2.h>

#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include <string>
#include <vector>

class test_musa_contract : public ucs::test {
};

UCS_TEST_F(test_musa_contract, md_resource_and_capability_contract)
{
    uct_component_h *components;
    uct_component_h musa_component = NULL;
    uct_component_attr_t component_attr;
    uct_md_config_t *md_config = NULL;
    uct_md_h md = NULL;
    uct_md_attr_v2_t md_attr;
    uct_tl_resource_desc_t *tl_resources = NULL;
    unsigned num_components;
    unsigned num_tl_resources;
    ucs_status_t status;
    const char *expected_count = getenv("UCT_MUSA_TEST_EXPECT_MD_COUNT");

    status = uct_query_components(&components, &num_components);
    ASSERT_UCS_OK(status);
    ucs::handle<uct_component_h*> component_list(
            components, uct_release_component_list);

    for (unsigned i = 0; i < num_components; ++i) {
        component_attr.field_mask = UCT_COMPONENT_ATTR_FIELD_NAME;
        status = uct_component_query(components[i], &component_attr);
        ASSERT_UCS_OK(status);
        if (!strcmp(component_attr.name, "musa_cpy")) {
            musa_component = components[i];
            break;
        }
    }

    if (musa_component == NULL) {
        if (expected_count != NULL) {
            FAIL() << "MUSA component is not available";
        }
        UCS_TEST_SKIP_R("MUSA component is not enabled");
    }

    component_attr.field_mask = UCT_COMPONENT_ATTR_FIELD_NAME |
                                UCT_COMPONENT_ATTR_FIELD_MD_RESOURCE_COUNT;
    ASSERT_UCS_OK(uct_component_query(musa_component, &component_attr));
    EXPECT_STREQ("musa_cpy", component_attr.name);
    if (expected_count != NULL) {
        ASSERT_EQ(expected_count, std::to_string(component_attr.md_resource_count));
    }
    if (component_attr.md_resource_count == 0) {
        return;
    }

    ASSERT_EQ(1u, component_attr.md_resource_count);
    std::vector<uct_md_resource_desc_t> md_resources(
            component_attr.md_resource_count);
    component_attr.field_mask = UCT_COMPONENT_ATTR_FIELD_MD_RESOURCES;
    component_attr.md_resources = md_resources.data();
    ASSERT_UCS_OK(uct_component_query(musa_component, &component_attr));
    EXPECT_STREQ("musa_cpy", md_resources[0].md_name);

    ASSERT_UCS_OK(uct_md_config_read(musa_component, NULL, NULL, &md_config));
    ucs::handle<uct_md_config_t*> md_config_handle(
            md_config, (void (*)(uct_md_config_t *))uct_config_release);

    ASSERT_UCS_OK(uct_md_open(musa_component, md_resources[0].md_name,
                              md_config, &md));
    ucs::handle<uct_md_h> md_handle(md, uct_md_close);

    md_attr.field_mask = UINT64_MAX;
    ASSERT_UCS_OK(uct_md_query_v2(md, &md_attr));
    EXPECT_EQ(0u, md_attr.flags);
    EXPECT_EQ(0u, md_attr.reg_mem_types);
    EXPECT_EQ(0u, md_attr.alloc_mem_types);
    EXPECT_EQ(0u, md_attr.detect_mem_types);

    ASSERT_UCS_OK(uct_md_query_tl_resources(md, &tl_resources,
                                            &num_tl_resources));
    EXPECT_EQ(0u, num_tl_resources);
    uct_release_tl_resource_list(tl_resources);
}
