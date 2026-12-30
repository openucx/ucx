/**
 * Copyright (C) Tactical Computing Labs, LLC. 2022. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#  include "config.h"
#endif

#if defined(__riscv)

#include <ucs/arch/cpu.h>
#include <ucm/bistro/bistro.h>
#include <ucm/bistro/bistro_int.h>
#include <ucs/debug/assert.h>
#include <ucs/sys/math.h>
#include <ucs/sys/ptr_arith.h>
#include <ucm/util/sys.h>

#include <assert.h>
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define X31 31
#define X0  0

/**
  * @brief JALR - Add 12 bit immediate to source register, save to destination
  * register, jump and link from destination register
  *
  * @param[in] _regs source register number (0-31)
  * @param[in] _regd destination register number (0-31)
  * @param[in] _imm 12 bit immediate value
  */
#define JALR(_regs, _regd, _imm) \
    (((_imm) << 20) | ((_regs) << 15) | (0b000 << 12) | ((_regd) << 7) | (0x67))

/**
  * @brief C_J - Indirect jump (using compressed instruction)
  *
  * @param[in] _imm 12 bit immediate value
  */
#define C_J(_imm) \
    ((0b101) << 13 | ((_imm >> 1) << 2) | (0b01))

/**
  * @brief AUIPIC - Add upper intermediate to PC
  *
  * @param[in] _regd register number (0-31)
  * @param[in] _imm 12 bit immediate value
  */
#define AUIPC(_regd, _imm) (((_imm) << 12) | ((_regd) << 7) | (0x17))

/**
  * @brief LD - Load from memory with address from register plus immediate
  *
  * @param[in] _regs source register number (0-31)
  * @param[in] _regd destination register number (0-31)
  * @param[in] _imm 12 bit immediate value
  */
#define LD(_regs, _regd, _imm) \
    (((_imm) << 20) | ((_regs) << 15) | (0b011 << 12) | ((_regd) << 7) | (0x3))

#define C_JR(_regs) ((0b100 << 13) | ((_regs) << 7) | (0b10))

void ucm_bistro_patch_lock(void *dst)
{
    static const ucm_bistro_lock_t self_jmp = {
        .j = C_J(0)
    };
    ucm_bistro_modify_code(dst, &self_jmp);
}

ucs_status_t ucm_bistro_patch(void *func_ptr, void *hook, const char *symbol,
                              void **orig_func_p,
                              ucm_bistro_restore_point_t **rp)
{
    ucs_status_t       status;
    ucm_bistro_patch_t patch;
    uint8_t            *buf      = (uint8_t*)&patch;
    uint32_t           auipc     = AUIPC(X31, 0);
    uint64_t           addr      = (uintptr_t)hook;
    uint32_t           jalr_insn = JALR(X31, X0, 0);
    uint16_t           c_jr_insn = C_JR(X31);
    const void         *jump_ptr;
    size_t             jump_size;
    size_t             offset;
    uint32_t           ld;

    if (orig_func_p != NULL) {
        return UCS_ERR_UNSUPPORTED;
    }

    if (((uintptr_t)func_ptr & 1) != 0) {
        return UCS_ERR_INVALID_PARAM;
    }

    /*
     * Halfword-aligned targets (2 or 6 mod 8) require RVC on the executing CPU
     * regardless of how libucm itself was built; use 2-byte c.jr x31 so the
     * 8-byte-aligned literal always fits within the 24-byte patch.
     */
    if (((uintptr_t)func_ptr & 3) != 0) {
        jump_ptr  = &c_jr_insn;
        jump_size = sizeof(c_jr_insn);
    } else {
        jump_ptr  = &jalr_insn;
        jump_size = sizeof(jalr_insn);
    }

    /* Align the literal at the final code address, not in the local copy. */
    offset = ucs_align_up_pow2((uintptr_t)func_ptr + 8 + jump_size,
                               sizeof(addr)) - (uintptr_t)func_ptr;
    if ((offset + sizeof(addr)) > sizeof(patch)) {
        return UCS_ERR_INVALID_PARAM;
    }
    ld = LD(X31, X31, offset);

    memset(buf, 0, sizeof(patch));
    memcpy(buf, &auipc, sizeof(auipc));
    memcpy(buf + 4, &ld, sizeof(ld));
    memcpy(buf + 8, jump_ptr, jump_size);
    memcpy(buf + offset, &addr, sizeof(addr));

    status = ucm_bistro_create_restore_point(func_ptr, sizeof(patch), rp);
    if (UCS_STATUS_IS_ERR(status)) {
        return status;
    }

    return ucm_bistro_apply_patch_atomic(func_ptr, &patch, sizeof(patch));
}

ucs_status_t ucm_bistro_relocate_one(ucm_bistro_relocate_context_t *ctx)
{
    return UCS_ERR_UNSUPPORTED;
}

#endif
