/*
 * holyd_emit_elf.c -- thin HolyD -> ELF emitter (no wuburuntime broker).
 *
 * Replicates the `-emit-elf` path of holyd.c but links only the frontend +
 * old codegen + elf writer, so a freestanding source can be compiled straight
 * to a loadable ELF object without dragging in the wuburuntime broker.  This
 * is the compiler side of the "full circle" bootable-image pipeline:
 *
 *   holyd_emit_elf <src.hc> <out.elf>
 *
 * The emitted ELF is a single PT_LOAD image of the compiled main() body plus
 * its .data, with RIP-relative globals patched -- the same bytes the wubuos
 * loader (tokenizer_test / test_backend_consistency) already runs.
 */
#include "holyd_ast.h"
#include "holyd_lexer.h"
#include "holyd_parser.h"
#include "holyd_codegen.h"
#include "wubu_preproc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = 0;
    return buf;
}

/* Build the parallel function-signature table (name -> declared type) from
 * the AST before codegen.
 *
 * Why: the freestanding ELF emitter generates main FIRST (offset 0) and
 * helpers after, so while main is codegen'd gen->functions is still empty
 * and a direct call to a helper has no known return type -- a
 * double-returning callee was misclassified as int (cvtsi2sd instead of
 * movq).  This table is a lookup copy of the signatures; gen->functions is
 * never pre-registered (that broke output previously). */
static void build_func_sigs(HDGen *gen, HDASTNode *ast)
{
    gen->n_sigs = 0;
    for (int i = 0; i < ast->n_stmts && gen->n_sigs < HD_MAX_FUNCTIONS; i++) {
        HDASTNode *s = ast->stmts[i];
        const char *name = NULL;
        HDType *t = NULL;
        if (s->kind == HD_AST_FUNC_DECL && s->ident) {
            if (!s->body) continue;                 /* prototype: definition wins later */
            name = s->ident;
            t = s->type ? s->type : s->ast_type;
        } else if (s->kind == HD_AST_EXTERN_DECL) {
            name = s->extern_c_name;
            t = s->extern_ret_type;
        } else {
            continue;
        }
        if (!name || !t) continue;
        int slot = -1;
        for (int k = 0; k < gen->n_sigs; k++)
            if (strcmp(gen->sig_names[k], name) == 0) { slot = k; break; }
        if (slot < 0) {
            slot = gen->n_sigs;
            if (slot >= HD_MAX_FUNCTIONS) break;
            gen->n_sigs = slot + 1;
        }
        strncpy(gen->sig_names[slot], name, HD_MAX_IDENT_LEN - 1);
        gen->sig_names[slot][HD_MAX_IDENT_LEN - 1] = '\0';
        gen->sig_fn[slot] = t;
    }
    if (getenv("HOLYD_SIG_DEBUG")) {
        for (int k = 0; k < gen->n_sigs; k++) {
            HDType *t = gen->sig_fn[k];
            HDType *rt = (t && t->kind == HD_TYPE_FUNC) ? t->ret_type : t;
            fprintf(stderr, "[sigs] %-20s ret_f64=%d\n", gen->sig_names[k],
                    rt && rt->kind == HD_TYPE_F64);
        }
    }
}

int main(int argc, char **argv) {
    int boot = 0;
    if (argc >= 2 && strcmp(argv[1], "--boot") == 0) { boot = 1; argv++; argc--; }
    if (argc < 3) {
        fprintf(stderr, "usage: holyd_emit_elf [--boot] <src.hc> <out>\n");
        return 2;
    }
    char *src = read_file(argv[1]);
    if (!src) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }

    /* HolyC's preprocessor is fused into the lexer, so #define/#include must be
     * resolved before lexing -- without this, every kernel source fails at the
     * first '#' and the "compile a real kernel file" path never runs. */
    { char *pp = wubu_preprocess(src); if (pp) { free(src); src = pp; } }

    HDLexer lex;
    hd_lex_init(&lex, src);
    if (lex.has_error) { fprintf(stderr, "lex: %s\n", lex.error); free(src); return 1; }

    HDParser parse;
    hd_parse_init(&parse, &lex);
    HDASTNode *ast = hd_parse_compilation_unit(&parse);
    if (parse.has_error || !ast) { fprintf(stderr, "parse error\n"); hd_ast_free(ast); free(src); return 1; }

    HDGen gen;
    hd_gen_init(&gen);
    if (boot)
        hd_register_boot_runtime(&gen, HD_ELF_BASE_ADDR + HD_SERIAL_PUTS_OFF);
    else
        /* Non-boot freestanding ELF: resolve write/Write/exit/Exit to the
         * syscall stubs hd_write_elf embeds at fixed VAs.  Boot images use
         * serial_puts and do not contain these stubs, so they must not get
         * this registration. */
        hd_register_freestanding_stubs(&gen);

    /* Parallel signature table, filled before any codegen so main (generated
     * first) can classify calls to helpers declared later in the source. */
    build_func_sigs(&gen, ast);

    /* Hand the root block to the codegen so main()'s prologue can emit the
     * module-level global initializers (the pre-pass only reserved .data). */
    gen.top_level_ast = ast;

    if (ast->kind == HD_AST_BLOCK) {
        if (boot) {
            /* Boot image: single main body (unchanged path). */
            emit_prologue(&gen);
            for (int i = 0; i < ast->n_stmts; i++) {
                HDASTNode *stmt = ast->stmts[i];
                if (stmt->kind == HD_AST_IF || stmt->kind == HD_AST_WHILE ||
                    stmt->kind == HD_AST_FOR || stmt->kind == HD_AST_DO_WHILE ||
                    stmt->kind == HD_AST_VAR_DECL || stmt->kind == HD_AST_FUNC_DECL)
                    gen_stmt(&gen, stmt);
                else
                    gen_expr(&gen, stmt);
            }
            emit_epilogue(&gen);
        } else {
            /* ELF link mode: generate EVERY function into one code buffer
             * with `call rel32` placeholders, then patch them (plus the
             * RIP-relative global fixups) against the final layout. This is
             * what makes helper/recursion calls real code in the image
             * instead of JIT-only absolute addresses. main is generated
             * first so it sits at offset 0 (the trampoline calls the code
             * start). */
            gen.elf_link = 1;

            /* Pre-register every function name (with a body) so calls to
             * functions defined later and self-recursion are recognised as
             * direct calls. */
            for (int i = 0; i < ast->n_stmts && gen.n_pending_fn_names < HD_MAX_FUNCTIONS; i++) {
                HDASTNode *s = ast->stmts[i];
                if (s->kind == HD_AST_FUNC_DECL && s->ident && s->body) {
                    strncpy(gen.pending_fn_names[gen.n_pending_fn_names], s->ident,
                            HD_MAX_IDENT_LEN - 1);
                    gen.pending_fn_names[gen.n_pending_fn_names][HD_MAX_IDENT_LEN - 1] = '\0';
                    gen.n_pending_fn_names++;
                }
            }

            /* Pre-pass: reserve top-level globals in .data (and record the
             * symbols) WITHOUT emitting their initializer code -- that code
             * would land before main and never run. The scratch buffer is
             * discarded; gen.data and gen.symbols persist. */
            uint8_t *save_code = gen.code;
            size_t save_size = gen.code_size, save_cap = gen.code_cap;
            int saved_gp = gen.n_global_patches, saved_ec = gen.n_elf_calls;
            int saved_fv = gen.n_fwd_values;
            gen.code = NULL; gen.code_size = 0; gen.code_cap = 0;
            for (int i = 0; i < ast->n_stmts; i++) {
                HDASTNode *s = ast->stmts[i];
                if (s->kind == HD_AST_VAR_DECL) gen_stmt(&gen, s);
            }
            free(gen.code);
            gen.code = save_code; gen.code_size = save_size; gen.code_cap = save_cap;
            /* The scratch pass may have recorded patch positions relative to
             * the discarded buffer -- drop them so they can't corrupt the
             * real image. */
            gen.n_global_patches = saved_gp;
            gen.n_elf_calls = saved_ec;
            gen.n_fwd_values = saved_fv;

            /* main first: offset 0 must be main (the trampoline calls it). */
            int main_pos = -1;
            for (int i = 0; i < ast->n_stmts; i++)
                if (ast->stmts[i]->kind == HD_AST_FUNC_DECL && ast->stmts[i]->ident &&
                    strcmp(ast->stmts[i]->ident, "main") == 0) { main_pos = i; break; }
            if (main_pos < 0) { fprintf(stderr, "no main()\n"); free(gen.code); free(gen.data); free(src); return 1; }
            gen_stmt(&gen, ast->stmts[main_pos]);
            /* Then every other function (source order), so helpers and
             * recursion are emitted as real code. */
            for (int i = 0; i < ast->n_stmts; i++) {
                HDASTNode *s = ast->stmts[i];
                if (s->kind == HD_AST_FUNC_DECL && i != main_pos && s->body)
                    gen_stmt(&gen, s);
            }
            /* Any leftover top-level statement that is not a function or an
             * already-reserved global: emit it (dead code after main, but
             * keeps the declaration from being dropped). */
            for (int i = 0; i < ast->n_stmts; i++) {
                HDASTNode *s = ast->stmts[i];
                if (s->kind == HD_AST_FUNC_DECL || s->kind == HD_AST_VAR_DECL || i == main_pos)
                    continue;
                gen_stmt(&gen, s);
            }
        }
    }
    hd_ast_free(ast);
    free(src);

    if (gen.has_error) { fprintf(stderr, "codegen: %s\n", gen.error); free(gen.code); free(gen.data); return 1; }

    if (boot) {
        int main_idx = -1;
        for (int f = 0; f < gen.n_functions; f++)
            if (gen.functions[f].name && strcmp(gen.functions[f].name, "main") == 0) { main_idx = f; break; }
        if (main_idx < 0) { fprintf(stderr, "no main()\n"); free(gen.code); free(gen.data); return 1; }

        HDFunction mainfunc = gen.functions[main_idx];
        if (!mainfunc.func_ptr || mainfunc.code_size == 0) { fprintf(stderr, "main() has no code\n"); free(gen.code); free(gen.data); return 1; }

        size_t func_size = mainfunc.code_size;
        uint8_t *func_code = malloc(func_size);
        if (!func_code) { free(gen.code); free(gen.data); return 1; }
        memcpy(func_code, mainfunc.func_ptr, func_size);

        /* patch RIP-relative globals */
        for (int i = 0; i < mainfunc.n_global_patches; i++) {
            size_t pp = mainfunc.global_patches[i].code_patch_pos;
            size_t go = mainfunc.global_patches[i].global_offset;
            if (pp + 4 <= func_size) {
                int32_t disp32 = (int32_t)(func_size + go - pp - 4);
                memcpy(func_code + pp, &disp32, 4);
            }
        }

        size_t patch_offsets[1] = {0}, patch_globals[1] = {0};
        int rc = hd_write_boot_elf(argv[2], func_code, func_size, gen.data, gen.data_size,
                                  patch_offsets, patch_globals, 0);
        if (rc != 0) {
            fprintf(stderr, "failed to write %s\n", argv[2]);
            free(func_code); free(gen.code); free(gen.data);
            return 1;
        }
        printf("holyd_emit_elf: %s (%zu bytes code, %zu bytes data) [boot]\n",
               argv[2], func_size, gen.data_size);
        free(func_code); free(gen.code); free(gen.data);
        return 0;
    }

    /* Non-boot ELF: patch the shared code buffer (absolute patch positions)
     * and write the whole image — main plus every helper. */
    {
        size_t code_size = gen.code_size;
        /* RIP-relative globals: disp32 = code + data_offset - (patch_pos + 4) */
        for (int i = 0; i < gen.n_global_patches; i++) {
            size_t pp = gen.global_patches[i].code_patch_pos;
            size_t go = gen.global_patches[i].global_offset;
            if (pp + 4 <= code_size) {
                int32_t disp32 = (int32_t)(code_size + go - pp - 4);
                memcpy(gen.code + pp, &disp32, 4);
            }
        }
        /* rel32 calls: disp32 = target_func_offset - (patch_pos + 4) */
        for (int i = 0; i < gen.n_elf_calls; i++) {
            size_t pp = gen.elf_calls[i].patch_pos;   /* disp32 position (after E8) */
            long target = -1;
            for (int f = 0; f < gen.elf_n_funcs; f++)
                if (strcmp(gen.functions[f].name, gen.elf_calls[i].name) == 0) {
                    target = (long)gen.elf_func_offsets[f];
                    break;
                }
            if (target < 0) {
                fprintf(stderr, "elf link: unresolved call to '%s'\n", gen.elf_calls[i].name);
                free(gen.code); free(gen.data);
                return 1;
            }
            if (pp + 4 <= code_size) {
                int32_t disp32 = (int32_t)(target - (pp + 4));
                memcpy(gen.code + pp, &disp32, 4);
            }
        }
        /* deferred function-as-value slots: patch placeholder 0s with real VAs */
        for (int i = 0; i < gen.n_fwd_values; i++) {
            uint64_t va = 0;
            for (int f = 0; f < gen.elf_n_funcs; f++)
                if (strcmp(gen.functions[f].name, gen.fwd_values[i].name) == 0) {
                    va = HD_ELF_BASE_ADDR + (HD_ELF_HDR_SIZE + HD_ELF_PHDR_SIZE + HD_ELF_TRAMPOLINE_SIZE) + gen.elf_func_offsets[f];
                    break;
                }
            if (va == 0) {
                fprintf(stderr, "elf link: unresolved function-as-value '%s'\n", gen.fwd_values[i].name);
                free(gen.code); free(gen.data);
                return 1;
            }
            if (gen.fwd_values[i].imm_pos + 8 <= code_size)
                memcpy(gen.code + gen.fwd_values[i].imm_pos, &va, sizeof(uint64_t));
        }
        int rc = hd_write_elf(argv[2], gen.code, code_size, gen.data, gen.data_size,
                              NULL, NULL, 0);
        if (rc != 0) {
            fprintf(stderr, "failed to write %s\n", argv[2]);
            free(gen.code); free(gen.data);
            return 1;
        }
        printf("holyd_emit_elf: %s (%zu bytes code, %zu bytes data, %d functions)\n",
               argv[2], code_size, gen.data_size, gen.elf_n_funcs);
        free(gen.code); free(gen.data);
        return 0;
    }
}
