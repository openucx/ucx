/**
 * Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2018. ALL RIGHTS RESERVED.
 * Copyright (C) Intel Corporation, 2026. ALL RIGHTS RESERVED.
 *
 * See file LICENSE for terms.
 */

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

/* *******************************************************
 * x86 processors family                                 *
 * ***************************************************** */

#if defined(__x86_64__)

#include <sys/mman.h>
#include <string.h>
#include <stdlib.h>

#include <ucm/bistro/bistro.h>
#include <ucm/bistro/bistro_int.h>
#include <ucm/util/sys.h>
#include <ucs/sys/math.h>
#include <ucs/type/serialize.h>


typedef struct {
    void *jmp_addr;
    char code[];
} ucm_bistro_orig_func_t;

/* Patch by jumping to absolute address loaded from register */
typedef struct ucm_bistro_jmp_rax_patch {
    uint8_t mov_rax[2];  /* mov %rax, addr */
    void    *ptr;
    uint8_t jmp_rax[2];  /* jmp rax        */
} UCS_S_PACKED ucm_bistro_jmp_rax_patch_t;

/* Patch by jumping to relative address by immediate displacement */
typedef struct ucm_bistro_jmp_near_patch {
    uint8_t jmp_rel; /* opcode:  JMP rel32          */
    int32_t disp;    /* operand: jump displacement */
} UCS_S_PACKED ucm_bistro_jmp_near_patch_t;

typedef struct {
    uint8_t opcode; /* 0xff */
    uint8_t modrm; /* 0x25 */
    int32_t displ;
} UCS_S_PACKED ucm_bistro_jmp_indirect_t;

typedef struct {
    uint8_t  push_rax;
    uint8_t  movabs_rax[2];
    uint64_t rax_value;
    uint8_t  cmp_dptr_rax[2];
    uint32_t cmp_value;
    uint8_t  pop_rax;
} UCS_S_PACKED ucm_bistro_cmp_xlt_t;

typedef struct {
    uint8_t                   jmp_rel[2];
    uint8_t                   jmp_out[2];
    ucm_bistro_jmp_indirect_t jmp_rip;
    uint64_t                  addr;
} UCS_S_PACKED ucm_bistro_jcc_xlt_t;

/* Translation of RIP-relative "mov disp32(%rip), %reg" (load form) into a
 * position-independent sequence, since the relocated code is not guaranteed to
 * be within 32-bit range of the referenced address:
 *   movabs $addr64, %reg  ; $addr64 = $disp32 + %rip
 *   mov    (%reg), %reg
 */
typedef struct {
    uint8_t  movabs_reg[2]; /* REX.W ; 0xB8+reg */
    uint64_t addr;
    uint8_t  mov_load[3]; /* REX.W ; 0x8B ; ModR/M */
} UCS_S_PACKED ucm_bistro_mov_rip_xlt_t;


/* REX prefix */
#define UCM_BISTRO_X86_REX_MASK  0xF0 /* Mask */
#define UCM_BISTRO_X86_REX       0x40 /* Value */

#define UCM_BISTRO_X86_REX_W     0x48 /* REX.W value */
#define UCM_BISTRO_X86_REX_WR    0x4C /* REX.W + REX.R value (%r8-%r15 reg) */
#define UCM_BISTRO_X86_REX_B     0x41 /* REX.B value */

/* PUSH general register
 * "push $reg"
 */
#define UCM_BISTRO_X86_PUSH_R_MASK 0xF0 /* Mask */
#define UCM_BISTRO_X86_PUSH_R      0x50 /* Value */

/* Immediate Grp 1(1A), Eb, Ib - byte operand, 8-bit immediate */
#define UCM_BISTRO_X86_IMM_GRP1_EB_IB 0x80

/* Immediate Grp 1(1A), Ev, Iz */
#define UCM_BISTRO_X86_IMM_GRP1_EV_IZ 0x81

/* Immediate Grp 1(1A), Ev, Ib - 8-bit immediate */
#define UCM_BISTRO_X86_IMM_GRP1_EV_IB 0x83

/* MOV Ev,Gv */
#define UCM_BISTRO_X86_MOV_EV_GV 0x89

/* MOV Gv,Ev - load form "mov r64, r/m64" */
#define UCM_BISTRO_X86_MOV_GV_EV 0x8B

/* ENDBR64 (CET landing pad): F3 0F 1E FA */
#define UCM_BISTRO_X86_ENDBR64_B0 0xF3

static const uint8_t ucm_bistro_x86_endbr64_tail[] = {0x0F, 0x1E, 0xFA};

/* MOV immediate word or double into word, double, or quad register
 * "mov $imm32, %reg"
 */
#define UCM_BISTRO_X86_MOV_IR_MASK 0xF8 /* Mask */
#define UCM_BISTRO_X86_MOV_IR      0xB8 /* Value */

/* ModR/M encoding:
 * [ mod | reg   | r/m   ]
 * [ 7 6 | 5 4 3 | 2 1 0 ]
 */
#define UCM_BISTRO_X86_MODRM_MOD_SHIFT 6 /* mod */
#define UCM_BISTRO_X86_MODRM_REG_SHIFT 3 /* reg */
#define UCM_BISTRO_X86_MODRM_RM_BITS   3 /* r/m */

/* Table 2-2 */
#define UCM_BISTRO_X86_MODRM_MOD_DISP8  1 /* 0b01 */
#define UCM_BISTRO_X86_MODRM_MOD_DISP32 2 /* 0b10 */
#define UCM_BISTRO_X86_MODRM_MOD_REG    3 /* 0b11 */
#define UCM_BISTRO_X86_MODRM_RM_SIB     4 /* 0b100 */
#define UCM_BISTRO_X86_MODRM_RM_DISP32 \
    5 /* 0b101 (%rbp / RIP-relative disp32) */

/* Register indices (as encoded in the ModR/M reg or r/m field, or REX.B/R
 * extended, without the extension bit) */
#define UCM_BISTRO_X86_REG_RSP 4
#define UCM_BISTRO_X86_REG_RBP 5

/* ModR/M encoding for SUB RSP
 * mod=0b11, reg=0b101 (SUB as opcode extension), r/m=0b100
 */
#define UCM_BISTRO_X86_MODRM_SUB_SP 0xEC /* 11 101 100 */

/* ModR/M encoding for EBP/BP/CH/MM5/XMM5, AH/SP/ESP/MM4/XMM4 */
#define UCM_BISTRO_X86_MODRM_BP_SP 0xE5 /* 11 100 101 */

/* ModR/M encoding for CMP [RIP+x], Imm32 */
#define UCM_BISTRO_X86_MODRM_CMP_RIP 0x3D /* 11 111 101 */

/* Immediate Grp 1 reg field /7: CMP */
#define UCM_BISTRO_X86_GRP1_CMP 7

/* Jcc (conditional jump) opcodes range */
#define UCM_BISTRO_X86_JCC_FIRST 0x70
#define UCM_BISTRO_X86_JCC_LAST  0x7F

/* Grp 5 (0xFF); only the indirect near jump extension (reg=/4) is handled */
#define UCM_BISTRO_X86_GRP5     0xFF
#define UCM_BISTRO_X86_GRP5_JMP 4 /* reg field /4: JMP r/m64 */


/* Skip the SIB byte and displacement of a "disp8/disp32(base, index)" memory
 * operand, which is position independent. Return 0 for any other form. */
static int
ucm_bistro_x86_skip_sib_disp(ucm_bistro_relocate_context_t *ctx, uint8_t modrm)
{
    uint8_t mod = modrm >> UCM_BISTRO_X86_MODRM_MOD_SHIFT;

    if ((modrm & UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS)) !=
        UCM_BISTRO_X86_MODRM_RM_SIB) {
        return 0;
    }

    if (mod == UCM_BISTRO_X86_MODRM_MOD_DISP8) {
        ucs_serialize_next(&ctx->src_p, const uint8_t); /* SIB */
        ucs_serialize_next(&ctx->src_p, const uint8_t); /* disp8 */
        return 1;
    } else if (mod == UCM_BISTRO_X86_MODRM_MOD_DISP32) {
        ucs_serialize_next(&ctx->src_p, const uint8_t); /* SIB */
        ucs_serialize_next(&ctx->src_p, const uint32_t); /* disp32 */
        return 1;
    }

    return 0;
}

ucs_status_t ucm_bistro_relocate_one(ucm_bistro_relocate_context_t *ctx)
{
    const void *copy_src     = ctx->src_p;
    ucm_bistro_cmp_xlt_t cmp = {
        .push_rax     = 0x50,
        .movabs_rax   = {0x48, 0xb8},
        .cmp_dptr_rax = {0x81, 0x38},
        .pop_rax      = 0x58
    };
    ucm_bistro_jcc_xlt_t jcc = {
        .jmp_rel = {0x00, 0x02},
        .jmp_out = {0xeb, 0x0e},
        .jmp_rip = {0xff, 0x25, 0}
    };
    ucm_bistro_mov_rip_xlt_t mov_rip;
    uint8_t rex, opcode, modrm, mod, reg, rm;
    size_t dst_length;
    uint64_t jmpdest;
    int32_t disp32;
    uint32_t imm32;
    int8_t disp8;

    /* Check opcode and REX prefix */
    opcode = *ucs_serialize_next(&ctx->src_p, const uint8_t);
    if ((opcode & UCM_BISTRO_X86_REX_MASK) == UCM_BISTRO_X86_REX) {
        rex    = opcode;
        opcode = *ucs_serialize_next(&ctx->src_p, const uint8_t);
    } else {
        rex = 0;
    }

    if ((rex == 0) && (opcode == UCM_BISTRO_X86_ENDBR64_B0) &&
        !memcmp(ctx->src_p, ucm_bistro_x86_endbr64_tail,
                sizeof(ucm_bistro_x86_endbr64_tail))) {
        /* endbr64 (CET landing pad) - position independent, copy verbatim */
        ucs_serialize_next_raw(&ctx->src_p, const uint8_t,
                               sizeof(ucm_bistro_x86_endbr64_tail));
        goto out_copy_src;
    } else if (((rex == 0) || rex == UCM_BISTRO_X86_REX_B) &&
               ((opcode & UCM_BISTRO_X86_PUSH_R_MASK) ==
                UCM_BISTRO_X86_PUSH_R)) {
        /* push reg */
        goto out_copy_src;
    } else if ((rex == UCM_BISTRO_X86_REX_W) &&
               ((opcode ==
                 UCM_BISTRO_X86_IMM_GRP1_EV_IZ) || /* sub $imm32, r/m64 */
                (opcode ==
                 UCM_BISTRO_X86_IMM_GRP1_EV_IB))) { /* sub $imm8, r/m64 */
        modrm = *ucs_serialize_next(&ctx->src_p, const uint8_t);
        if (modrm == UCM_BISTRO_X86_MODRM_SUB_SP) {
            if (opcode == UCM_BISTRO_X86_IMM_GRP1_EV_IB) {
                /* sub $imm8, %rsp */
                ucs_serialize_next(&ctx->src_p, const uint8_t);
            } else {
                /* sub $imm32, %rsp */
                ucs_serialize_next(&ctx->src_p, const uint32_t);
            }

            goto out_copy_src;
        }
    } else if ((rex == UCM_BISTRO_X86_REX_W) &&
               (opcode == UCM_BISTRO_X86_MOV_EV_GV)) {
        modrm = *ucs_serialize_next(&ctx->src_p, const uint8_t);
        if (modrm == UCM_BISTRO_X86_MODRM_BP_SP) {
            /* mov %rsp, %rbp */
            goto out_copy_src;
        }

        if (ucm_bistro_x86_skip_sib_disp(ctx, modrm)) {
            goto out_copy_src;
        }
    } else if (((rex == UCM_BISTRO_X86_REX_W) ||
                (rex == UCM_BISTRO_X86_REX_WR)) &&
               (opcode == UCM_BISTRO_X86_MOV_GV_EV)) {
        modrm = *ucs_serialize_next(&ctx->src_p, const uint8_t);
        /* "mov disp8(%rsp), %r11" loads a stack argument in Level Zero loader
         * prologues. The trampoline is called like the original function, so
         * the stack layout is the same and the load is copied verbatim. */
        if (ucm_bistro_x86_skip_sib_disp(ctx, modrm)) {
            goto out_copy_src;
        }

        /* Handle RIP-relative load "mov disp32(%rip), %reg" (mod=00, r/m=101).
         * Emitted e.g. by CET-built dispatch thunks that load an API table
         * pointer. Translate to an absolute-address load, because the relocated
         * code is not guaranteed to be within 32-bit range of the target.
         * The translation encodes only %rax-%rdi, so REX.R is not accepted. */
        mod   = modrm >> UCM_BISTRO_X86_MODRM_MOD_SHIFT;
        if ((rex == UCM_BISTRO_X86_REX_W) && (mod == 0) &&
            ((modrm & UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS)) ==
             UCM_BISTRO_X86_MODRM_RM_DISP32)) {
            reg = (modrm >> UCM_BISTRO_X86_MODRM_REG_SHIFT) &
                  UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS);
            /* reg=%rsp/%rbp can't encode "mov (%reg), %reg" directly (the
             * r/m=100/101 bit patterns select SIB/disp32 addressing instead
             * of a plain register-indirect form), and are never used to hold
             * a loaded pointer anyway, so leave those unsupported. */
            if ((reg != UCM_BISTRO_X86_REG_RSP) &&
                (reg != UCM_BISTRO_X86_REG_RBP)) {
                disp32 = *ucs_serialize_next(&ctx->src_p, const int32_t);
                mov_rip.movabs_reg[0] = UCM_BISTRO_X86_REX_W;
                mov_rip.movabs_reg[1] = UCM_BISTRO_X86_MOV_IR | reg;
                mov_rip.addr = (uintptr_t)UCS_PTR_BYTE_OFFSET(ctx->src_p,
                                                              disp32);
                mov_rip.mov_load[0] = UCM_BISTRO_X86_REX_W;
                mov_rip.mov_load[1] = UCM_BISTRO_X86_MOV_GV_EV;

                /* ModR/M: mod=00, reg=reg, r/m=reg -> "mov (%reg), %reg" */
                mov_rip.mov_load[2] = (reg << UCM_BISTRO_X86_MODRM_REG_SHIFT) |
                                      reg;
                copy_src            = &mov_rip;
                dst_length          = sizeof(mov_rip);
                goto out_copy;
            }
        }
    } else if ((rex == 0) && ((opcode & UCM_BISTRO_X86_MOV_IR_MASK) ==
                              UCM_BISTRO_X86_MOV_IR)) {
        /* mov $imm32, %reg */
        ucs_serialize_next(&ctx->src_p, const uint32_t);
        goto out_copy_src;
    } else if ((rex == 0) && (opcode == UCM_BISTRO_X86_IMM_GRP1_EV_IZ)) {
        modrm = *ucs_serialize_next(&ctx->src_p, const uint8_t);
        if (modrm == UCM_BISTRO_X86_MODRM_CMP_RIP) {
            /*
             * Since we can't assume the new code will be within 32-bit
             * range of the global variable argument, we need to translate
             * the code from:
             *   cmpl $imm32, $disp32(%rip)
             * to:
             *   push %rax
             *   movq $addr64, %rax ; $addr64 is $disp32+%rip
             *   cmpl $imm32, (%rax)
             *   pop %rax
             */
            disp32        = *ucs_serialize_next(&ctx->src_p, const int32_t);
            imm32         = *ucs_serialize_next(&ctx->src_p, const uint32_t);
            cmp.rax_value = (uintptr_t)UCS_PTR_BYTE_OFFSET(ctx->src_p, disp32);
            cmp.cmp_value = imm32;
            copy_src      = &cmp;
            dst_length    = sizeof(cmp);
            goto out_copy;
        }
    } else if ((rex == 0) && (opcode == UCM_BISTRO_X86_IMM_GRP1_EB_IB)) {
        modrm = *ucs_serialize_next(&ctx->src_p, const uint8_t);
        mod   = modrm >> UCM_BISTRO_X86_MODRM_MOD_SHIFT;
        reg   = (modrm >> UCM_BISTRO_X86_MODRM_REG_SHIFT) &
                UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS);
        rm    = modrm & UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS);
        /* "cmpb $imm8, (%reg)" follows the load of a global flag pointer in
         * Level Zero loader prologues. Register indirect is position
         * independent; the SIB and RIP-relative forms are not accepted. */
        if ((reg == UCM_BISTRO_X86_GRP1_CMP) && (mod == 0) &&
            (rm != UCM_BISTRO_X86_MODRM_RM_SIB) &&
            (rm != UCM_BISTRO_X86_MODRM_RM_DISP32)) {
            ucs_serialize_next(&ctx->src_p, const uint8_t); /* imm8 */
            goto out_copy_src;
        }
    } else if ((rex == 0) && (opcode >= UCM_BISTRO_X86_JCC_FIRST) &&
               (opcode <= UCM_BISTRO_X86_JCC_LAST)) {
        /*
         * Since we can't assume the new code will be within 32-bit range of the
         * jump destination, we need to translate the code from:
         *        jCC $disp8
         * to:
         *        jCC L1
         *    L1: jmp L2        ; condition 'CC' did not hold
         *        jmp *(%rip)
         *   .long $addr          ; 64-bit jump to destination
         *    L2:               ; continue execution
         */
        disp8          = *ucs_serialize_next(&ctx->src_p, const int8_t);
        jmpdest        = (uintptr_t)UCS_PTR_BYTE_OFFSET(ctx->src_p, disp8);
        jcc.jmp_rel[0] = opcode; /* keep original jump condition */
        jcc.addr       = jmpdest;
        copy_src       = &jcc;
        dst_length     = sizeof(jcc);
        /* Prevent patching past jump target */
        ctx->src_end   = ucs_min(ctx->src_end, (void*)jmpdest);
        goto out_copy;
    } else if (((rex == 0) || (rex == UCM_BISTRO_X86_REX_B)) &&
               (opcode == UCM_BISTRO_X86_GRP5)) {
        /* Grp 5: handle only "jmp r/m64" (reg=/4), which heads ROCr HSA
         * dispatch thunks (endbr64; mov tbl(%rip),%rax; jmp *off(%rax)). The
         * register/memory addressing form is position independent, so it can
         * be copied verbatim; only the RIP-relative form needs translation and
         * is left unsupported. */
        modrm = *ucs_serialize_next(&ctx->src_p, const uint8_t);
        mod   = modrm >> UCM_BISTRO_X86_MODRM_MOD_SHIFT;
        reg   = (modrm >> UCM_BISTRO_X86_MODRM_REG_SHIFT) &
                UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS);
        if (reg == UCM_BISTRO_X86_GRP5_JMP) {
            if (mod != UCM_BISTRO_X86_MODRM_MOD_REG) {
                switch (modrm & UCS_MASK(UCM_BISTRO_X86_MODRM_RM_BITS)) {
                case UCM_BISTRO_X86_MODRM_RM_DISP32:
                    if (mod == 0) {
                        /* "jmp *disp32(%rip)": position dependent */
                        return UCS_ERR_UNSUPPORTED;
                    }
                    break;
                case UCM_BISTRO_X86_MODRM_RM_SIB:
                    if (mod == 0) {
                        /* SIB with base=101 is followed by a disp32 */
                        return UCS_ERR_UNSUPPORTED;
                    }
                    ucs_serialize_next(&ctx->src_p, const uint8_t); /* SIB */
                    break;
                }
                if (mod == UCM_BISTRO_X86_MODRM_MOD_DISP8) {
                    ucs_serialize_next(&ctx->src_p, const uint8_t); /* disp8 */
                } else if (mod == UCM_BISTRO_X86_MODRM_MOD_DISP32) {
                    ucs_serialize_next(&ctx->src_p,
                                       const uint32_t); /* disp32 */
                }
            }
            /* Unconditional transfer - do not relocate past it */
            ctx->src_end = ucs_min(ctx->src_end, ctx->src_p);
            goto out_copy_src;
        }
    }

    /* Could not recognize the instruction */
    return UCS_ERR_UNSUPPORTED;

out_copy_src:
    dst_length = UCS_PTR_BYTE_DIFF(copy_src, ctx->src_p);
out_copy:
    if (UCS_PTR_BYTE_OFFSET(ctx->dst_p, dst_length) > ctx->dst_end) {
        return UCS_ERR_BUFFER_TOO_SMALL;
    }

    /* Copy 'dst_length' bytes to ctx->dst_p and advance it */
    memcpy(ucs_serialize_next_raw(&ctx->dst_p, void, dst_length), copy_src,
           dst_length);
    return UCS_OK;
}

static ucs_status_t
ucm_bistro_construct_orig_func(const void *func_ptr, size_t patch_len,
                               const char *symbol, void **orig_func_p)
{
    size_t code_len, prefix_len, max_code_len;
    ucm_bistro_jmp_indirect_t *jmp_back;
    ucm_bistro_relocate_context_t ctx;
    ucm_bistro_orig_func_t *orig_func;
    ucs_status_t status;

    /* Allocate executable page */
    max_code_len = ucs_max(patch_len + sizeof(ucm_bistro_cmp_xlt_t) +
                                   sizeof(ucm_bistro_jcc_xlt_t),
                           64);
    orig_func    = ucm_bistro_allocate_code(sizeof(*orig_func) + max_code_len +
                                            sizeof(*jmp_back));
    if (orig_func == NULL) {
        return UCS_ERR_NO_MEMORY;
    }

    /* Copy and translate code from 'func_ptr' to 'orig_func->code'.
       'code_len' is the code size at destination buffer, and 'prefix_len' is
       how many bytes were translated from 'func_ptr'. */
    status = ucm_bistro_relocate_code(orig_func->code, func_ptr, patch_len,
                                      max_code_len, &code_len, &prefix_len,
                                      symbol, &ctx);
    if (status != UCS_OK) {
        return UCS_ERR_UNSUPPORTED;
    }

    ucm_debug("'%s' at %p code length %zu/%zu prefix length %zu", symbol,
              func_ptr, code_len, patch_len, prefix_len);

    /* Indirect jump to *orig_func->jmp_address */
    orig_func->jmp_addr = UCS_PTR_BYTE_OFFSET(func_ptr, prefix_len);
    jmp_back            = UCS_PTR_BYTE_OFFSET(orig_func->code, code_len);
    jmp_back->opcode    = 0xff;
    jmp_back->modrm     = 0x25;
    jmp_back->displ     = UCS_PTR_BYTE_DIFF(jmp_back + 1, &orig_func->jmp_addr);
    *orig_func_p        = orig_func->code;

    return UCS_OK;
}

void ucm_bistro_patch_lock(void *dst)
{
    static const ucm_bistro_lock_t self_jmp = {
        .jmp = {0xeb, 0xfe} /* jmp %rip-2 */
    };

    /*
     * Most instructions are not shorter than two bytes.
     *
     * Hence assuming that we will only truncate the current instruction which
     * is assumed to be already fetched in case of race.
     *
     * In case of truncation of the next instruction, if the function starts by
     * a one byte instruction like some of the 'push', the race length is much
     * smaller than in the original case, where the instruction truncation is
     * happening ~12 bytes after the start of the copy.
     */
    ucm_bistro_modify_code(dst, &self_jmp);
}

ucs_status_t ucm_bistro_patch(void *func_ptr, void *hook, const char *symbol,
                              void **orig_func_p,
                              ucm_bistro_restore_point_t **rp)
{
    ucm_bistro_jmp_rax_patch_t jmp_rax   = {
        .mov_rax = {0x48, 0xb8},
        .jmp_rax = {0xff, 0xe0}
    };
    ucm_bistro_jmp_near_patch_t jmp_near = {
        .jmp_rel = 0xe9
    };
    void *patch, *jmp_base;
    ucs_status_t status;
    ptrdiff_t jmp_disp;
    size_t patch_len;

    jmp_base = UCS_PTR_BYTE_OFFSET(func_ptr, sizeof(jmp_near));
    jmp_disp = UCS_PTR_BYTE_DIFF(jmp_base, hook);
    if (ucm_global_opts.bistro_force_far_jump || (labs(jmp_disp) > INT32_MAX)) {
        jmp_rax.ptr = hook;
        patch       = &jmp_rax;
        patch_len   = sizeof(jmp_rax);
    } else {
        /* if 32-bit near jump is possible, use it, since it's a short 5-byte
         * instruction which reduces the chances of racing with other thread
         */
        jmp_near.disp = jmp_disp;
        patch         = &jmp_near;
        patch_len     = sizeof(jmp_near);
    }

    if (orig_func_p != NULL) {
        status = ucm_bistro_construct_orig_func(func_ptr, patch_len, symbol,
                                                orig_func_p);
        if (status != UCS_OK) {
            return status;
        }
    }

    status = ucm_bistro_create_restore_point(func_ptr, patch_len, rp);
    if (UCS_STATUS_IS_ERR(status)) {
        return status;
    }

    return ucm_bistro_apply_patch_atomic(func_ptr, patch, patch_len);
}

#endif
