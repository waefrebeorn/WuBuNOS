/*
 * holyd_codegen_emit.c  --  HolyD Code Generator: x86-64 Emission Helpers
 * Low-level byte emission, instruction patterns, patching utilities.
 */

#include "holyd_codegen_internal.h"

/* ====================================================================
 * CODE EMISSION HELPERS
 * ==================================================================== */

void emit_byte(HDGen *gen, uint8_t b) {
    if (gen->code_size >= gen->code_cap) {
        gen->code_cap = gen->code_cap ? gen->code_cap * 2 : 256;
        gen->code = (uint8_t *)realloc(gen->code, gen->code_cap);
    }
    gen->code[gen->code_size++] = b;
}

void emit_data_byte(HDGen *gen, uint8_t b) {
    if (gen->data_size >= gen->data_cap) {
        gen->data_cap = gen->data_cap ? gen->data_cap * 2 : 256;
        gen->data = (uint8_t *)realloc(gen->data, gen->data_cap);
    }
    gen->data[gen->data_size++] = b;
}

void emit_word(HDGen *gen, uint16_t w) {
    emit_byte(gen, (uint8_t)(w & 0xFF));
    emit_byte(gen, (uint8_t)((w >> 8) & 0xFF));
}

void emit_dword(HDGen *gen, uint32_t d) {
    emit_byte(gen, (uint8_t)(d & 0xFF));
    emit_byte(gen, (uint8_t)((d >> 8) & 0xFF));
    emit_byte(gen, (uint8_t)((d >> 16) & 0xFF));
    emit_byte(gen, (uint8_t)((d >> 24) & 0xFF));
}

void emit_data_dword(HDGen *gen, uint32_t d) {
    emit_data_byte(gen, (uint8_t)(d & 0xFF));
    emit_data_byte(gen, (uint8_t)((d >> 8) & 0xFF));
    emit_data_byte(gen, (uint8_t)((d >> 16) & 0xFF));
    emit_data_byte(gen, (uint8_t)((d >> 24) & 0xFF));
}

void emit_data_qword(HDGen *gen, uint64_t q) {
    emit_data_dword(gen, (uint32_t)(q & 0xFFFFFFFF));
    emit_data_dword(gen, (uint32_t)((q >> 32) & 0xFFFFFFFF));
}

void emit_qword(HDGen *gen, uint64_t q) {
    emit_dword(gen, (uint32_t)(q & 0xFFFFFFFF));
    emit_dword(gen, (uint32_t)((q >> 32) & 0xFFFFFFFF));
}

/* ====================================================================
 * PATCH HELPERS
 * ==================================================================== */

void patch_rel32(HDGen *gen, size_t patch_pos, size_t target_pos) {
    int32_t rel = (int32_t)((int64_t)target_pos - (int64_t)(patch_pos + 4));
    gen->code[patch_pos + 0] = (uint8_t)(rel & 0xFF);
    gen->code[patch_pos + 1] = (uint8_t)((rel >> 8) & 0xFF);
    gen->code[patch_pos + 2] = (uint8_t)((rel >> 16) & 0xFF);
    gen->code[patch_pos + 3] = (uint8_t)((rel >> 24) & 0xFF);
}

/* ====================================================================
 * x86-64 INSTRUCTION PATTERNS
 * ==================================================================== */


/* -- Forward function calls ----------------------------------------- *
 * See the fwd_calls field in HDGen. Emits `mov rax, imm64=0; call rax` and
 * remembers where the immediate sits so the address can be filled in once the
 * target body has been generated. */
int hd_note_forward_call(HDGen *gen, const char *name) {
    if (!gen || !name || !name[0]) return 0;
    if (strcmp(name, gen->current_function) == 0) return 0;   /* self: rel32 path */
    int known = 0;
    for (int i = 0; i < gen->n_functions; i++)
        if (gen->functions[i].func_ptr && strcmp(gen->functions[i].name, name) == 0) {
            known = 1;          /* has code: the caller encodes it directly */
            break;
        }
    if (!known)
        for (int i = 0; i < gen->n_pending_fn_names; i++)
            if (strcmp(gen->pending_fn_names[i], name) == 0) { known = 1; break; }
    if (!known || gen->n_fwd_calls >= 64) return 0;

    emit_mov_rax_imm64(gen, 0);
    size_t imm_pos = gen->code_size - 8;      /* 48 B8 <imm64> */
    emit_byte(gen, 0xFF); emit_byte(gen, 0xD0);   /* call rax */

    int k = gen->n_fwd_calls++;
    strncpy(gen->fwd_calls[k].name, name, HD_MAX_IDENT_LEN - 1);
    gen->fwd_calls[k].name[HD_MAX_IDENT_LEN - 1] = '\0';
    gen->fwd_calls[k].imm_pos = imm_pos;
    gen->fwd_calls[k].owner = -1;   /* FUNC_DECL stamps the owning function */
    return 1;
}

int hd_note_forward_value(HDGen *gen, const char *name) {
    if (!gen || !name || !name[0]) return 0;
    /* Always note a fwd_value for a function-as-value; the patch after the
     * loop resolves the target (last non-NULL = final body). Do NOT bail
     * when the callee isn't codegend/pending yet (forward fn, no prototype). */
    if (gen->n_fwd_values >= 64) return 0;
    emit_mov_rax_imm64(gen, 0);
    size_t imm_pos = gen->code_size - 8;
    int k = gen->n_fwd_values++;
    strncpy(gen->fwd_values[k].name, name, HD_MAX_IDENT_LEN - 1);
    gen->fwd_values[k].name[HD_MAX_IDENT_LEN - 1] = '\0';
    gen->fwd_values[k].imm_pos = imm_pos;
    /* Owner = the function currently being codegend (so the patch lands in
     * that function's exec buffer), or -1 for a module/global init (patch
     * into the single exec). Previously always patched into main_exec, so a
     * function-as-value in a per-function buffer (e.g. a local
     * `fn g=(fn)f` to a forward-declared function) was never patched. */
    gen->fwd_values[k].owner = (gen->current_fn_index >= 0) ? gen->current_fn_index : -1;
    return 1;
}

int hd_patch_forward_calls(HDGen *gen, void *main_exec) {
    int patched = 0;
    if (!gen) return 0;
    for (int i = 0; i < gen->n_fwd_calls; i++) {
        uint8_t *base = (uint8_t *)main_exec;
        if (gen->fwd_calls[i].owner >= 0) {
            if (gen->fwd_calls[i].owner >= gen->n_functions) continue;
            base = (uint8_t *)gen->functions[gen->fwd_calls[i].owner].func_ptr;
        }
        if (!base) continue;
        /* Skip placeholder entries: the pre-registered name has no address. */
        void *target = NULL;
        for (int f = 0; f < gen->n_functions; f++)
            if (strcmp(gen->functions[f].name, gen->fwd_calls[i].name) == 0 &&
                gen->functions[f].func_ptr) {
                target = gen->functions[f].func_ptr;
                break;
            }
        if (!target) continue;
        memcpy(base + gen->fwd_calls[i].imm_pos, &target, sizeof(void *));
        patched++;
    }
    /* Deferred function-as-value slots (global initializers that referenced a
     * helper before its body was codegen'd). Patched in the module buffer. */
    for (int i = 0; i < gen->n_fwd_values; i++) {
        void *target = NULL;
        for (int f = 0; f < gen->n_functions; f++)
            if (strcmp(gen->functions[f].name, gen->fwd_values[i].name) == 0 &&
                gen->functions[f].func_ptr)
                target = gen->functions[f].func_ptr;  /* last = final body, not a prototype placeholder */
        if (!target) continue;
        uint8_t *dst;
        if (gen->fwd_values[i].owner >= 0 && gen->fwd_values[i].owner < gen->n_functions)
            dst = (uint8_t *)gen->functions[gen->fwd_values[i].owner].func_ptr;
        else
            dst = (uint8_t *)main_exec;
        if (!dst) continue; /* module fwd_value with no single-exec buffer to patch into */
        memcpy(dst + gen->fwd_values[i].imm_pos, &target, sizeof(void *));
        patched++;
    }
    return patched;
}

void emit_mov_rax_imm64(HDGen *gen, int64_t val) {
    emit_byte(gen, 0x48);  /* REX.W */
    emit_byte(gen, 0xB8);  /* mov rax, imm64 */
    emit_qword(gen, (uint64_t)val);
}

void emit_mov_rdi_imm64(HDGen *gen, int64_t val) {
    emit_byte(gen, 0x48);  /* REX.W */
    emit_byte(gen, 0xBF);  /* mov rdi, imm64 */
    emit_qword(gen, (uint64_t)val);
}

/* emit_cvt_f64_to_i64: rax currently holds an F64 bit-pattern; convert
 * it (with truncation toward zero) to a signed I64 in rax.
 *   push rax               50
 *   movsd xmm0, [rsp]      F2 0F 10 04 24
 *   add rsp, 8             48 83 C4 08
 *   cvttsd2si rax, xmm0    F2 48 0F 2C C0
 * (NOT movq xmm0,rax — that instruction decodes to a no-op that leaves
 * xmm0 zeroed in the JIT; the stack round-trip is verified reliable.) */
void emit_cvt_f64_to_i64(HDGen *gen) {
    emit_byte(gen, 0x50);                                    /* push rax */
    emit_byte(gen, 0xF2); emit_byte(gen, 0x0F); emit_byte(gen, 0x10);
    emit_byte(gen, 0x04); emit_byte(gen, 0x24);              /* movsd xmm0,[rsp] */
    emit_byte(gen, 0x48); emit_byte(gen, 0x83); emit_byte(gen, 0xC4);
    emit_byte(gen, 0x08);                                    /* add rsp, 8 */
    emit_byte(gen, 0xF2); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x2C); emit_byte(gen, 0xC0);              /* cvttsd2si rax, xmm0 */
}

/* emit_cvt_i64_to_f64: rax holds a signed I64; convert to F64 bit-pattern
 * in rax.
 *   push rax               50
 *   cvtsi2sd xmm0,[rsp]    F2 48 0F 2A 04 24
 *   add rsp, 8             48 83 C4 08
 *   movq rax, xmm0         66 48 0F 7E C0   */
void emit_cvt_i64_to_f64(HDGen *gen) {
    emit_byte(gen, 0x50);                                    /* push rax */
    emit_byte(gen, 0xF2); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x2A); emit_byte(gen, 0x04); emit_byte(gen, 0x24); /* cvtsi2sd xmm0,[rsp] */
    emit_byte(gen, 0x48); emit_byte(gen, 0x83); emit_byte(gen, 0xC4);
    emit_byte(gen, 0x08);                                    /* add rsp, 8 */
    emit_byte(gen, 0x66); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x7E); emit_byte(gen, 0xC0);              /* movq rax, xmm0 */
}

/* ====================================================================
 * FLOATING-POINT (double) SSE EMISSION
 * ====================================================================
 * Doubles live in GPRs as 64-bit bit patterns, so an F64 binary op moves
 * the operands (rax = left, rdi = right) into xmm0/xmm1 with movq, runs
 * the scalar SSE2 double op, and moves the result back to rax.  These are
 * the encodings WEMU executes (wemu_sse.c): movq xmm,r/m64 is F3 0F 7E,
 * movq r/m64,xmm is 66 0F 7E, the scalar double arith ops are F2 0F 58/5C/
 * 59/5E with ModRM C1 (xmm0 = xmm0 op xmm1), and comisd is 66 0F 2E.
 * No x87 and no softfloat helper call is involved.
 */
void emit_movq_xmm0_rax(HDGen *gen) {
    emit_byte(gen, 0xF3); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x7E); emit_byte(gen, 0xC0);   /* movq xmm0, rax */
}

void emit_movq_xmm1_rdi(HDGen *gen) {
    emit_byte(gen, 0xF3); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x7E); emit_byte(gen, 0xCF);   /* movq xmm1, rdi */
}

void emit_movq_rax_xmm0(HDGen *gen) {
    emit_byte(gen, 0x66); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x7E); emit_byte(gen, 0xC0);   /* movq rax, xmm0 */
}

void emit_addsd_0_1(HDGen *gen) {
    emit_byte(gen, 0xF2); emit_byte(gen, 0x0F); emit_byte(gen, 0x58); emit_byte(gen, 0xC1);
}

void emit_subsd_0_1(HDGen *gen) {
    emit_byte(gen, 0xF2); emit_byte(gen, 0x0F); emit_byte(gen, 0x5C); emit_byte(gen, 0xC1);
}

void emit_mulsd_0_1(HDGen *gen) {
    emit_byte(gen, 0xF2); emit_byte(gen, 0x0F); emit_byte(gen, 0x59); emit_byte(gen, 0xC1);
}

void emit_divsd_0_1(HDGen *gen) {
    emit_byte(gen, 0xF2); emit_byte(gen, 0x0F); emit_byte(gen, 0x5E); emit_byte(gen, 0xC1);
}

void emit_comisd_0_1(HDGen *gen) {
    emit_byte(gen, 0x66); emit_byte(gen, 0x0F); emit_byte(gen, 0x2E); emit_byte(gen, 0xC1);
}

/* Integer (GPR) -> double conversion for the mixed int/double FP paths.
 * Stack round-trip (push; cvtsi2sd xmmN, [rsp]; add rsp,8) — the same
 * encoding the existing emit_cvt_i64_to_f64 uses and WEMU executes
 * reliably.  Result is the double bit pattern in xmmN (low 64 bits; the
 * scalar ops below only read the low 64). */
void emit_cvtsi2sd_xmm0_rax(HDGen *gen) {
    emit_byte(gen, 0x50);                          /* push rax */
    emit_byte(gen, 0xF2); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x2A); emit_byte(gen, 0x04); emit_byte(gen, 0x24);
    emit_byte(gen, 0x48); emit_byte(gen, 0x83); emit_byte(gen, 0xC4);
    emit_byte(gen, 0x08);                          /* add rsp, 8 */
}

void emit_cvtsi2sd_xmm1_rdi(HDGen *gen) {
    emit_byte(gen, 0x57);                          /* push rdi */
    emit_byte(gen, 0xF2); emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0x2A); emit_byte(gen, 0x0C); emit_byte(gen, 0x24);
    emit_byte(gen, 0x48); emit_byte(gen, 0x83); emit_byte(gen, 0xC4);
    emit_byte(gen, 0x08);                          /* add rsp, 8 */
}

/* emit_cdqe: truncate rax to 32-bit signed and sign-extend back to 64-bit.
 * Encodes as: 48 63 C0  (cdqe /.movsxd rax, eax)
 * This gives 32-bit overflow wraparound for integer arithmetic. */
void emit_cdqe(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x63); emit_byte(gen, 0xC0);
}

void emit_add_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x01); emit_byte(gen, 0xF8);
}

void emit_sub_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x29); emit_byte(gen, 0xF8);
}

void emit_mul_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x0F);
    emit_byte(gen, 0xAF); emit_byte(gen, 0xC7);
}

void emit_div_rax_rdi(HDGen *gen) {
    /* cqo (sign-extend rax into rdx:rax) */
    emit_byte(gen, 0x48); emit_byte(gen, 0x99);
    /* idiv rdi */
    emit_byte(gen, 0x48); emit_byte(gen, 0xF7);
    emit_byte(gen, 0xFF);
}

void emit_udiv_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x31);
    emit_byte(gen, 0xD2);  /* xor rdx, rdx */
    emit_byte(gen, 0x48); emit_byte(gen, 0xF7);
    emit_byte(gen, 0xF7);  /* div rdi */
}

/* emit_mod_rax_rdi: rax %= rdi. cqo; idiv rdi leaves the remainder in
 * rdx; move it back to rax. (Matches HD_AST_MOD's div-then-mov-rdx.) */
void emit_mod_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x99);   /* cqo (rdx:rax = rax) */
    emit_byte(gen, 0x48); emit_byte(gen, 0xF7); emit_byte(gen, 0xFF); /* idiv rdi */
    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xD0); /* mov rax, rdx */
}

/* emit_shl_rax_rdi: rax <<= (rdi & 0x3f). Shift count must be in cl. */
void emit_shl_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF9); /* mov rcx, rdi */
    emit_byte(gen, 0x48); emit_byte(gen, 0xD3); emit_byte(gen, 0xE0); /* shl rax, cl */
}

/* emit_shr_rax_rdi: rax >>= (rdi & 0x3f). Shift count must be in cl. */
void emit_shr_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF9); /* mov rcx, rdi */
    emit_byte(gen, 0x48); emit_byte(gen, 0xD3); emit_byte(gen, 0xE8); /* shr rax, cl */
}

/* emit_and_rax_rdi: rax &= rdi */
void emit_and_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x21); emit_byte(gen, 0xF8);
}

/* emit_or_rax_rdi: rax |= rdi */
void emit_or_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x09); emit_byte(gen, 0xF8);
}

/* emit_xor_rax_rdi: rax ^= rdi */
void emit_xor_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x31); emit_byte(gen, 0xF8);
}

void emit_xchg_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x87); emit_byte(gen, 0xF8);
}

void emit_neg_rax(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0xF7); emit_byte(gen, 0xD8);
}

void emit_not_rax(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0xF7); emit_byte(gen, 0xD0);
}

void emit_cmp_rax_rdi(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x39); emit_byte(gen, 0xF8);
}

void emit_test_rax_rax(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x85); emit_byte(gen, 0xC0);
}

void emit_mov_rdi_rax(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC7);
}

void emit_xor_rax_rax(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x31); emit_byte(gen, 0xC0);
}

void emit_mov_rax_1(HDGen *gen) {
    emit_mov_rax_imm64(gen, 1);
}

void emit_ret(HDGen *gen) {
    emit_byte(gen, 0xC3);
}

/* ====================================================================
 * Tailslayer DRAM-refresh hedge — software-prefetch load hedging
 * ====================================================================
 * DRAM refresh (tREFI ~7.8us) stalls cold reads by ~150-750ns. A
 * `prefetchnta` issued just before the actual load primes the cache so
 * the read overlaps the refresh — the tailslayer trick made implicit
 * in every compiled load. Encoding: 0F 18 /0 = prefetchnta, with the
 * ModRM matching the load's addressing mode. All are 3 bytes + disp32
 * (same shape as the 48 8B/89 05 RIP loads), so the shared global
 * patch formula applies verbatim.
 */

/* Diagnostics: total prefetch instructions ever emitted (for the hedge
 * verification probe). Monotonic across compilations — the probe checks
 * >0 after compiling a load-bearing function. */
unsigned long wubu_hedge_prefetch_count = 0;

static void emit_prefetch_rax_disp32(HDGen *gen, uint32_t disp, uint8_t modrm) {
    emit_byte(gen, 0x0F);
    emit_byte(gen, 0x18);
    emit_byte(gen, modrm);            /* e.g. 0x80 = [rax+disp32] */
    emit_dword(gen, disp);
    wubu_hedge_prefetch_count++;
}

/* prefetchnta [rdi] — array-element loads (INDEX path holds base in rdi) */
void emit_prefetch_rdi(HDGen *gen) {
    if (gen->hedge_loads) {
        emit_byte(gen, 0x0F);
        emit_byte(gen, 0x18);
        emit_byte(gen, 0x07);            /* modrm 07 = [rdi] */
        wubu_hedge_prefetch_count++;
    }
}

/* prefetchnta [rax] — plain pointer dereference loads */
void emit_prefetch_rax(HDGen *gen) {
    if (gen->hedge_loads) {
        emit_byte(gen, 0x0F);
        emit_byte(gen, 0x18);
        emit_byte(gen, 0x00);            /* modrm 00 = [rax] */
        wubu_hedge_prefetch_count++;
    }
}

/* prefetchnta [rax+disp32] — used by sized/element loads */
void emit_prefetch_rax_off(HDGen *gen, int32_t off) {
    emit_prefetch_rax_disp32(gen, (uint32_t)off, 0x80);
}

/* prefetchnta [rbp - off] — stack-local loads */
void emit_prefetch_rbp(HDGen *gen, int32_t off) {
    emit_prefetch_rax_disp32(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF), 0x85);
}

/* prefetchnta [rip + disp32] — RIP-relative global loads.
 * Records a global_patch so the disp32 is fixed up to the data section. */
void emit_prefetch_rip(HDGen *gen, size_t global_offset) {
    size_t patch_pos = gen->code_size + 3;   /* disp32 start */
    emit_prefetch_rax_disp32(gen, 0, 0x05);
    if (gen->n_global_patches < 128) {
        gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
        gen->global_patches[gen->n_global_patches].global_offset = global_offset;
        gen->n_global_patches++;
    }
}

void emit_prologue(HDGen *gen) {
    emit_byte(gen, 0x55);                    /* push rbp */
    emit_byte(gen, 0x48); emit_byte(gen, 0x89);
    emit_byte(gen, 0xE5);                    /* mov rbp, rsp */
    /* Reserve a local frame so VAR_DECL slots at [rbp-8..] are owned stack
     * space (not the caller's red zone / return address). 256 bytes covers
     * up to 32 I64 locals, ample for the current tests. */
    emit_byte(gen, 0x48); emit_byte(gen, 0x81); emit_byte(gen, 0xEC);
    emit_dword(gen, 0x00000100);             /* sub rsp, 256 */
    gen->has_prologue = true;
}

void emit_epilogue(HDGen *gen) {
    emit_byte(gen, 0xC9);                    /* leave (mov rsp,rbp; pop rbp) */
    emit_ret(gen);
}

/* ====================================================================
 * CONDITIONAL SET PATTERNS
 * ==================================================================== */

void emit_setcc(HDGen *gen, uint8_t set_op) {
    emit_byte(gen, 0x0F);               /* Two-byte opcode prefix */
    emit_byte(gen, set_op);             /* setcc al */
    emit_byte(gen, 0xC0);              /* al */
    /* movzx rax, al */
    emit_byte(gen, 0x48);              /* REX.W */
    emit_byte(gen, 0x0F);
    emit_byte(gen, 0xB6);
    emit_byte(gen, 0xC0);
}

/* ====================================================================
 * JUMP EMISSION (5-byte, always patchable)
 * ==================================================================== */

size_t emit_jcc_placeholder(HDGen *gen, uint8_t cc) {
    emit_byte(gen, 0x0F);
    emit_byte(gen, 0x80 | (cc & 0x0F));
    size_t patch_pos = gen->code_size;
    emit_dword(gen, 0);  /* placeholder */
    return patch_pos;
}

size_t emit_jmp_placeholder(HDGen *gen) {
    emit_byte(gen, 0xE9);
    size_t patch_pos = gen->code_size;
    emit_dword(gen, 0);  /* placeholder */
    return patch_pos;
}

/* Emit `rep movsb` with RCX bytes from [RSI] to [RDI]. Caller must set
 * rsi=src, rdi=dst, rcx=count BEFORE calling this. Used for struct-by-value
 * return memcpy (the RETURN path sets up these regs from the operand). */
void emit_rep_movsb(HDGen *gen) {
    emit_byte(gen, 0xF3);   /* REP */
    emit_byte(gen, 0x48);   /* REX.W */
    emit_byte(gen, 0xA4);   /* MOVSB */
}

/* switch dispatch helpers */
void emit_push_rax(HDGen *gen)     { emit_byte(gen, 0x50); }
void emit_pop_rax(HDGen *gen)      { emit_byte(gen, 0x58); }
/* cmp rax, [rsp]  — 48 39 04 24 */
void emit_cmp_rax_mem_rsp(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x39);
    emit_byte(gen, 0x04); emit_byte(gen, 0x24);
}
/* mov rax, [rsp]  — 48 8B 04 24 */
void emit_mov_rax_mem_rsp(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x8B);
    emit_byte(gen, 0x04); emit_byte(gen, 0x24);
}
/* add rsp, 8  — 48 83 C4 08 */
void emit_add_rsp_8(HDGen *gen) {
    emit_byte(gen, 0x48); emit_byte(gen, 0x83);
    emit_byte(gen, 0xC4); emit_byte(gen, 0x08);
}