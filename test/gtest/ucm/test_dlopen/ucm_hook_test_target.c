/**
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

/*
 * Hook targets for the ucm_install_hooks() tests. Each target returns its
 * argument plus a constant. The prologues are written in assembly so the bistro
 * decoder sees known instructions:
 *  - "good" targets start with 12 bytes it can relocate, enough for the near
 *    (5 byte) and the far (12 byte) jump patch;
 *  - "bad" targets start with "xor %eax,%eax", which it cannot relocate.
 */

#if defined(__x86_64__)

#define UCM_HOOK_TEST_GOOD_TARGET(_name, _value) \
    __asm__(".text\n" \
            ".globl " #_name "\n" \
            ".type " #_name ", @function\n" #_name ":\n" \
            "push %rbp\n" \
            "mov %rsp, %rbp\n" \
            "push %rbx\n" \
            "push %r12\n" \
            "mov $" #_value ", %eax\n" \
            "add %edi, %eax\n" \
            "pop %r12\n" \
            "pop %rbx\n" \
            "pop %rbp\n" \
            "ret\n" \
            ".size " #_name ", .-" #_name "\n");

#define UCM_HOOK_TEST_BAD_TARGET(_name, _value) \
    __asm__(".text\n" \
            ".globl " #_name "\n" \
            ".type " #_name ", @function\n" #_name ":\n" \
            "xor %eax, %eax\n" \
            "lea " #_value "(%rdi), %eax\n" \
            "ret\n" \
            ".size " #_name ", .-" #_name "\n");

/* Bistro: the second target cannot be decoded */
UCM_HOOK_TEST_GOOD_TARGET(ucm_hook_test_bistro_decode_1, 11)
UCM_HOOK_TEST_BAD_TARGET(ucm_hook_test_bistro_decode_2, 12)

/* Bistro: the patcher reports an error after writing the second target */
UCM_HOOK_TEST_GOOD_TARGET(ucm_hook_test_bistro_written_1, 21)
UCM_HOOK_TEST_GOOD_TARGET(ucm_hook_test_bistro_written_2, 22)

/* Reloc: the second target fails before its relocations are written */
UCM_HOOK_TEST_GOOD_TARGET(ucm_hook_test_reloc_unwritten_1, 41)
UCM_HOOK_TEST_GOOD_TARGET(ucm_hook_test_reloc_unwritten_2, 42)

#endif
