/**
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

/*
 * Calls the reloc hook targets through this library's relocation table. Built
 * as two libraries, so a test can load one before installing the hooks and the
 * other one after.
 */

int ucm_hook_test_reloc_unwritten_1(int value);
int ucm_hook_test_reloc_unwritten_2(int value);

#define UCM_HOOK_TEST_CALLER(_target) \
    int ucm_hook_test_call_##_target(int value) \
    { \
        return ucm_hook_test_##_target(value); \
    }

UCM_HOOK_TEST_CALLER(reloc_unwritten_1)
UCM_HOOK_TEST_CALLER(reloc_unwritten_2)
