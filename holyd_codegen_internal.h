/*
 * holyd_codegen_internal.h  --  Internal header for HolyD codegen modules
 * Shared declarations for codegen submodules (NOT static - they're implemented in .c files).
 */

#ifndef HOLYC_CODEGEN_INTERNAL_H
#define HOLYC_CODEGEN_INTERNAL_H

#include "holyd.h"
#include "holyd_parser.h"
#include "../jit/jit.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdnoreturn.h>
#ifdef WUBU_HOSTED
#include <sys/mman.h>
#endif

/* JIT_CALL macro from jit.h  --  call function pointer with 0 args */
#ifndef JIT_CALL
/* The emitted code follows the System V AMD64 convention: args in rdi, rsi, rdx, rcx, r8,
 * r9, and rdi/rsi are VOLATILE. The host compiler on Windows follows the Microsoft
 * convention, where rdi and rsi are CALLEE-saved. Calling generated code directly from C
 * therefore lets the JIT destroy two registers the host is holding live values in.
 *
 * That is not theoretical: hd_eval kept `pp` (the preprocessed text) in rdi/rsi, a two-argument
 * call left the second argument (2) there, and the later free(pp) reported heap corruption
 * 0xC0000374 -- with the corrupting write nowhere near the heap. Every probe with two or more
 * arguments "crashed" for this reason. hd_jit_invoke saves the MS-nonvolatile registers the
 * codegen touches (rdi, rsi) around the call and returns the code's rax. */
int64_t hd_jit_invoke(void *fn);
#define JIT_CALL(fn) hd_jit_invoke((void *)(fn))
#endif

/* -- Code Emission Helpers ---------------------------------------- */

void emit_rep_movsb(HDGen *gen);
int resolve_var(HDGen *gen, const char *name, int *off, int *is_global);
void emit_byte(HDGen *gen, uint8_t b);
void emit_data_byte(HDGen *gen, uint8_t b);
void emit_word(HDGen *gen, uint16_t w);
void emit_dword(HDGen *gen, uint32_t d);
void emit_data_dword(HDGen *gen, uint32_t d);
void emit_data_qword(HDGen *gen, uint64_t q);
void emit_qword(HDGen *gen, uint64_t q);
void emit_cdqe(HDGen *gen);  /* sign-extend 32→64 after int ADD/SUB (cdqe) */

/* -- Patch Helpers ------------------------------------------------- */

void patch_rel32(HDGen *gen, size_t patch_pos, size_t target_pos);

/* -- x86-64 Instruction Patterns ---------------------------------- */

void emit_mov_rax_imm64(HDGen *gen, int64_t val);

/* Record a call to a function whose body has not been generated yet (its name
 * is in the table with func_ptr == NULL). Emits `mov rax,0; call rax` and
 * stores the imm64 position for hd_patch_forward_calls(). Returns 1 if it
 * emitted and recorded, 0 if the name is not a known function. */
int  hd_note_forward_call(HDGen *gen, const char *name);

/* Patch every recorded forward call now that the targets exist. `main_exec`
 * is the module code buffer (NULL when every call lives inside a function
 * body). Returns how many sites were patched. */
int  hd_patch_forward_calls(HDGen *gen, void *main_exec);

/* Record a deferred patch for a function referenced as a VALUE (not called)
 * in a global initializer before its body is codegen'd (ELF link mode
 * generates main first, whose prologue emits the inits, so a helper's
 * func_ptr is not yet set -> the old code emitted 0). Emits `mov rax,0` and
 * records the imm64 slot; patched after every function has an address. */
int  hd_note_forward_value(HDGen *gen, const char *name);

/* -- Global (data-section) variable access ----------------------- */
/* Emits a RIP-relative mov rax, [rip+disp32] load of a data-section global
 * at `global_offset` and records a patch so the caller (hd_eval /
 * wubu_holyd_eval) can fix up disp32 to point at exec+code_size+offset. */
void emit_global_load_rax(HDGen *gen, size_t global_offset);
/* Emits a RIP-relative mov [rip+disp32], rax store of a data-section global. */
void emit_global_store_rax(HDGen *gen, size_t global_offset);
void emit_mov_rdi_imm64(HDGen *gen, int64_t val);
void emit_cvt_f64_to_i64(HDGen *gen);
void emit_cvt_i64_to_f64(HDGen *gen);

/* -- Floating-point (double) SSE emission -----------------------------
 * Doubles are carried in GPRs as 64-bit bit patterns (rax), so F64
 * arithmetic moves the operands into xmm0/xmm1 with movq, runs the scalar
 * SSE2 double op, and moves the result back to rax.  WEMU implements all
 * of these encodings (wemu_sse.c: movq F3 0F 7E / 66 0F 7E, scalar
 * addsd/subsd/mulsd/divsd F2 0F 58/5C/59/5E, comisd 66 0F 2E). */
void emit_movq_xmm0_rax(HDGen *gen);   /* movq xmm0, rax   */
void emit_movq_xmm1_rdi(HDGen *gen);   /* movq xmm1, rdi   */
void emit_movq_rax_xmm0(HDGen *gen);   /* movq rax, xmm0   */
void emit_addsd_0_1(HDGen *gen);       /* addsd xmm0, xmm1 */
void emit_subsd_0_1(HDGen *gen);       /* subsd xmm0, xmm1 */
void emit_mulsd_0_1(HDGen *gen);       /* mulsd xmm0, xmm1 */
void emit_divsd_0_1(HDGen *gen);       /* divsd xmm0, xmm1 */
void emit_comisd_0_1(HDGen *gen);      /* comisd xmm0, xmm1 */
void emit_cvtsi2sd_xmm0_rax(HDGen *gen);   /* cvtsi2sd xmm0, [rsp] from rax (int) */
void emit_cvtsi2sd_xmm1_rdi(HDGen *gen);   /* cvtsi2sd xmm1, [rsp] from rdi (int) */

void emit_add_rax_rdi(HDGen *gen);
void emit_sub_rax_rdi(HDGen *gen);
void emit_mul_rax_rdi(HDGen *gen);
void emit_div_rax_rdi(HDGen *gen);
void emit_udiv_rax_rdi(HDGen *gen);
void emit_mod_rax_rdi(HDGen *gen);
void emit_shl_rax_rdi(HDGen *gen);
void emit_shr_rax_rdi(HDGen *gen);
void emit_and_rax_rdi(HDGen *gen);
void emit_or_rax_rdi(HDGen *gen);
void emit_xor_rax_rdi(HDGen *gen);
void emit_xchg_rax_rdi(HDGen *gen);
void emit_neg_rax(HDGen *gen);
void emit_not_rax(HDGen *gen);
void emit_cmp_rax_rdi(HDGen *gen);
void emit_test_rax_rax(HDGen *gen);
void emit_mov_rdi_rax(HDGen *gen);
void emit_xor_rax_rax(HDGen *gen);
void emit_mov_rax_1(HDGen *gen);
void emit_ret(HDGen *gen);
void emit_prologue(HDGen *gen);

/* prefetchnta [rdi] — array-element loads (INDEX path holds base in rdi) */
void emit_prefetch_rdi(HDGen *gen);
/* prefetchnta [rax] — plain pointer dereference loads */
void emit_prefetch_rax(HDGen *gen);
void emit_prefetch_rax_off(HDGen *gen, int32_t off);   /* [rax+disp32] */
void emit_prefetch_rbp(HDGen *gen, int32_t off);       /* [rbp - off]  */
void emit_prefetch_rip(HDGen *gen, size_t global_offset); /* [rip+disp32] */
void emit_epilogue(HDGen *gen);

/* -- Conditional Set Patterns ------------------------------------- */

void emit_setcc(HDGen *gen, uint8_t set_op);

/* -- Jump Emission (5-byte, always patchable) --------------------- */

size_t emit_jmp_placeholder(HDGen *gen);
size_t emit_jcc_placeholder(HDGen *gen, uint8_t cc);

/* switch dispatch helpers */
void emit_push_rax(HDGen *gen);
void emit_pop_rax(HDGen *gen);
void emit_cmp_rax_mem_rsp(HDGen *gen);
void emit_mov_rax_mem_rsp(HDGen *gen);
void emit_add_rsp_8(HDGen *gen);

/* Condition codes for Jcc */
#define CC_O  0
#define CC_NO 1
#define CC_B  2   /* below (unsigned <) */
#define CC_NB 3   /* not below */
#define CC_E  4   /* equal / zero */
#define CC_NE 5   /* not equal / not zero */
#define CC_BE 6   /* below or equal */
#define CC_NBE 7  /* not below or equal (above) */
#define CC_S  8   /* sign */
#define CC_NS 9   /* not sign */
#define CC_L  12  /* less (signed <) */
#define CC_NL 13  /* not less */
#define CC_LE 14  /* less or equal */
#define CC_NLE 15 /* not less or equal (greater) */

/* -- Code Gen Init ------------------------------------------------ */

void hd_gen_init(HDGen *gen);

/* -- Expression Generation ---------------------------------------- */

int gen_expr(HDGen *gen, const HDASTNode *node);
/* static type of an expression (IDENT→symbol, INDEX→element, MEMBER→member
 * type, etc.) — used across expr/stmt for decay + sizeof. */
HDType *expr_static_type(HDGen *gen, const HDASTNode *node);
/* lvalue address of an expression (rax = &expr); arrays decay to their
 * address so `int* p = a[0]` stores the row address. */
void emit_base_addr(HDGen *gen, const HDASTNode *node);
void emit_string_lit_addr(HDGen *gen, const char *s, size_t *out_off);

/* -- Statement Generation ----------------------------------------- */

int gen_stmt(HDGen *gen, const HDASTNode *node);

/* -- Global patch info for runtime fixup of global variable access */
typedef struct {
    size_t code_patch_pos;
    size_t global_offset;
} HDGenGlobalPatch;

/* -- External function table for extern C functions */
typedef struct {
    char c_name[64];
    void *func_addr;
} HDGenExternFunc;

#endif /* HOLYC_CODEGEN_INTERNAL_H */