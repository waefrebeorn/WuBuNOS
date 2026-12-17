/*
 * holyd_codegen_api.c  --  HolyD Code Generator: Public API
 * Top-level compile/eval functions and public interface.
 */

#include "holyd_codegen_internal.h"
#include "wubu_preproc.h"

/* ====================================================================
 * PUBLIC API
 * ==================================================================== */

int hd_gen_node(HDGen *gen, const HDASTNode *node) {
    if (!node) return -1;
    if (node->kind == HD_AST_BLOCK || node->kind == HD_AST_FUNC_DECL)
        return gen_stmt(gen, node);
    return gen_expr(gen, node);
}

int hd_gen_function(HDGen *gen, const HDASTNode *func) {
    if (!func || func->kind != HD_AST_FUNC_DECL) return -1;
    return gen_stmt(gen, func);
}

const uint8_t *hd_gen_code(const HDGen *gen, size_t *out_size) {
    if (out_size) *out_size = gen->code_size;
    return gen->code;
}

/* -- Top-Level Compile and Execute -------------------------------- */

void *hd_compile(const char *source, size_t *out_size) {
    HDLexer lex;
    hd_lex_init(&lex, source);

    if (lex.has_error) return NULL;

    HDParser parse;
    hd_parse_init(&parse, &lex);

    HDASTNode *ast = hd_parse_expr(&parse);
    if (parse.has_error) {
        hd_ast_free(ast);
        return NULL;
    }

    HDGen gen;
    hd_gen_init(&gen);
    gen_expr(&gen, ast);
    emit_ret(&gen);

    hd_ast_free(ast);

    if (gen.code_size == 0 || gen.has_error) {
        free(gen.code);
        free(gen.data);
        return NULL;
    }

    /* Allocate executable memory */
    void *exec = jit_alloc_exec(gen.code_size + gen.data_size);
    if (!exec) { free(gen.code); free(gen.data); return NULL; }

    memcpy(exec, gen.code, gen.code_size);
    /* Copy data section after code for string literals */
    if (gen.data_size > 0) {
        memcpy((uint8_t *)exec + gen.code_size, gen.data, gen.data_size);
    }
    if (out_size) *out_size = gen.code_size + gen.data_size;
    free(gen.code);
    free(gen.data);

    return exec;
}

/* Generate if/else as an expression: both branches produce a value in rax.
 * Used by hd_eval when an if-stmt is the result of a block or top-level. */
static void gen_if_expr(HDGen *gen, HDASTNode *ast) {
    gen_expr(gen, ast->cond);
    emit_test_rax_rax(gen);
    size_t jz_patch = emit_jcc_placeholder(gen, CC_E);
    /* Then branch — generate last statement as expression */
    HDASTNode *then = ast->then_branch;
    if (then->kind == HD_AST_BLOCK && then->n_stmts > 0) {
        for (int i = 0; i < then->n_stmts - 1; i++) gen_stmt(gen, then->stmts[i]);
        HDASTNode *tl = then->stmts[then->n_stmts - 1];
        if (tl->kind == HD_AST_EXPR_STMT) gen_expr(gen, tl->child);
        else if (tl->kind == HD_AST_IF) gen_if_expr(gen, tl);
        else gen_expr(gen, tl);
    } else if (then->kind == HD_AST_EXPR_STMT) { gen_expr(gen, then->child); }
    else if (then->kind == HD_AST_IF) { gen_if_expr(gen, then); }
    else { gen_expr(gen, then); }
    size_t jmp_patch = emit_jmp_placeholder(gen);
    size_t else_label = gen->code_size;
    /* Else branch */
    HDASTNode *els = ast->else_branch;
    if (els) {
        if (els->kind == HD_AST_BLOCK && els->n_stmts > 0) {
            for (int i = 0; i < els->n_stmts - 1; i++) gen_stmt(gen, els->stmts[i]);
            HDASTNode *el = els->stmts[els->n_stmts - 1];
            if (el->kind == HD_AST_EXPR_STMT) gen_expr(gen, el->child);
            else if (el->kind == HD_AST_IF) gen_if_expr(gen, el);
            else gen_expr(gen, el);
        } else if (els->kind == HD_AST_EXPR_STMT) { gen_expr(gen, els->child); }
        else if (els->kind == HD_AST_IF) { gen_if_expr(gen, els); }
        else { gen_expr(gen, els); }
    }
    size_t end_label = gen->code_size;
    patch_rel32(gen, jz_patch, else_label);
    patch_rel32(gen, jmp_patch, end_label);
}

/* See the comment on JIT_CALL in holyd_codegen_internal.h: the generated code is System V,
 * the host on Windows is Microsoft x64, and rdi/rsi are nonvolatile there. Align to 16 before
 * the call so generated movaps-style code sees the frame it expects. */
int64_t hd_jit_invoke(void *fn) {
#if defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
    int64_t out;
    __asm__ __volatile__(
        "pushq %%rdi\n\t"
        "pushq %%rsi\n\t"
        "subq  $8, %%rsp\n\t"
        "call  *%[fn]\n\t"
        "addq  $8, %%rsp\n\t"
        "popq  %%rsi\n\t"
        "popq  %%rdi\n\t"
        : "=a"(out)
        : [fn] "r"(fn)
        : "rcx", "rdx", "r8", "r9", "r10", "r11", "memory");
    return out;
#else
    return ((int64_t (*)(void))fn)();
#endif
}

int64_t hd_eval(const char *source) {
    /* Preprocess #define macros and strip directives before lexing —
     * real kernel source is full of them and the lexer has no '#' support. */
    char *pp = wubu_preprocess(source);
    const char *effective = pp ? pp : source;

    HDLexer lex;
    hd_lex_init(&lex, effective);

    if (lex.has_error) return 0;

    HDParser parse;
    hd_parse_init(&parse, &lex);

    /* Try parsing as expression first */
    HDASTNode *ast = hd_parse_expr(&parse);

    /* If expression parsing failed or didn't consume all input, try block parsing */
    if (parse.has_error || (hd_parse_peek(&parse) != HD_TOK_EOF && hd_parse_peek(&parse) != HD_TOK_SEMI)) {
        if (parse.fatal_error) { hd_ast_free(ast); return 0; }   /* hard error: don't retry */
        hd_ast_free(ast);
        parse.has_error = false;
        parse.n_errors = 0;
        /* Re-lex from start */
        hd_lex_init(&lex, effective);
        hd_parse_init(&parse, &lex);
        
        /* Check if source starts with a control keyword */
        const char *p = source;
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
        bool starts_with_keyword = false;
        if (strncmp(p, "if ", 3) == 0 || strncmp(p, "while ", 6) == 0 ||
            strncmp(p, "for ", 4) == 0 || strncmp(p, "do ", 3) == 0 ||
            strncmp(p, "return", 6) == 0 || strncmp(p, "break", 5) == 0 ||
            strncmp(p, "continue", 8) == 0 || *p == '{') {
            starts_with_keyword = true;
        }
        
        /* Wrap in braces to parse as block if it contains semicolons AND doesn't start with keyword */
        bool has_semicolon = false;
        p = source;
        while (*p) {
            if (*p == ';') { has_semicolon = true; break; }
            p++;
        }
        
        if (has_semicolon && !starts_with_keyword) {
            /* Create a temporary buffer with braces */
            size_t len = strlen(effective);
            /* "{ %s }" = 2 + len + 2 + 1 NUL = len+5. The old len+3
             * overflowed the heap for any multi-statement eval, silently
             * corrupting malloc metadata → intermittent crashes in later
             * allocations (the ASan-discovered root of several mystery
             * segfaults in the self-hosting battery). */
            char *wrapped = malloc(len + 5);
            sprintf(wrapped, "{ %s }", effective);
            hd_lex_init(&lex, wrapped);
            hd_parse_init(&parse, &lex);
            /* hd_lex_init already primes the first token (which is `{`) */
            ast = hd_parse_block(&parse);
            free(wrapped);
        } else {
            ast = hd_parse_stmt(&parse);
        }
    }

    if (parse.has_error || !ast) {
        hd_ast_free(ast);
        free(pp);
        return 0;
    }

    hd_pad_default_args(ast);
    HDGen gen;
    hd_gen_init(&gen);
    /* hd_eval compiles a self-contained expression/block: each call is an
     * isolated scope, so do NOT inherit the REPL-persisted symbol/function
     * tables or data section from a previous eval. (hd_gen_init preserves
     * them for the interactive REPL; standalone eval must reset to avoid
     * stale stack offsets, cross-call symbol leakage, and a double-free of
     * the shared data buffer across successive evals.) */
    memset(&gen.symbols, 0, sizeof(gen.symbols));
    gen.n_functions = 0;
    gen.n_global_patches = 0;
    gen.n_call_patches = 0;
    gen.data = NULL;
    gen.data_size = 0;
    gen.data_cap = 0;
    /* Register the HolyD personality runtime (Print / FpWriteFile) so calls
     * to those builtins resolve to real host functions instead of a null
     * pointer (previously the JIT emitted `call 0`, SIGSEGV at runtime). */
    /* Module-level code: in_function=false so VAR_DECL creates data-section
     * globals (writable via RWX mmap). Inside a function body, the FUNC_DECL
     * handler sets in_function=true for stack-local mode. */
    gen.in_function = false;
    hd_register_holyd_runtime(&gen);
    emit_prologue(&gen);

    if (ast->kind == HD_AST_BLOCK) {
        /* Block context: local variables go on the stack, not data section */
        gen.in_function = true;
        gen.module_scope = true;   /* top-level decls are globals: functions must see them */
        /* For expression context: generate all statements except last as
         * statements, then generate the last one as an expression so its
         * value ends up in rax (the return value). */
        if (ast->n_stmts > 0) {
            for (int i = 0; i < ast->n_stmts - 1; i++)
                gen_stmt(&gen, ast->stmts[i]);
            HDASTNode *last = ast->stmts[ast->n_stmts - 1];
            /* If the last statement is a function declaration, generate it
             * as a statement then call it to get the return value in rax. */
            if (last->kind == HD_AST_FUNC_DECL) {
                gen_stmt(&gen, last);
                if (gen.n_functions > 0) {
                    HDFunction *fn = &gen.functions[gen.n_functions - 1];
                    if (fn->func_ptr && fn->n_params == 0) {
                        emit_byte(&gen, 0xE8); /* call rel32 */
                        size_t patch_pos = gen.code_size;
                        emit_dword(&gen, 0); /* placeholder */
                        if (gen.n_call_patches < 32) {
                            gen.call_patches[gen.n_call_patches].code_patch_pos = patch_pos;
                            gen.call_patches[gen.n_call_patches].fn_ptr = fn->func_ptr;
                            gen.n_call_patches++;
                        }
                    }
                }
            } else if (last->kind == HD_AST_IF) {
                gen_if_expr(&gen, last);
            } else if (last->kind == HD_AST_EXPR_STMT) {
                gen_expr(&gen, last->child);
            } else if (last->kind == HD_AST_RETURN) {
                gen_stmt(&gen, last);
            } else if (last->kind == HD_AST_LABEL) {
                /* A trailing `label: expr;` must go through gen_stmt so the
                 * label is placed and its body (the result expression) is
                 * emitted into rax. gen_expr on a LABEL placed nothing at all,
                 * so the jump target never resolved -- `goto skip; ... skip:
                 * x+1;` skipped the expression and `goto loop` spun forever. */
                gen_stmt(&gen, last);
            } else {
                gen_expr(&gen, last);
            }
        }
    } else if (ast->kind == HD_AST_IF) {
        /* Top-level if (not wrapped in block) */
        gen_if_expr(&gen, ast);
    } else if (ast->kind == HD_AST_EXPR_STMT || ast->kind == HD_AST_RETURN ||
        ast->kind == HD_AST_IF || ast->kind == HD_AST_WHILE ||
        ast->kind == HD_AST_FOR || ast->kind == HD_AST_DO_WHILE ||
        ast->kind == HD_AST_VAR_DECL) {
        gen_stmt(&gen, ast);
    } else {
        gen_expr(&gen, ast);
    }
    emit_epilogue(&gen);

    hd_ast_free(ast);

    if (gen.code_size == 0 || gen.has_error) {
        free(gen.code);
        free(gen.data);
        free(pp);
        return 0;
    }

    void *exec = jit_alloc_exec(gen.code_size + gen.data_size);
    if (!exec) { free(gen.code); free(gen.data); return 0; }
    memcpy(exec, gen.code, gen.code_size);
    /* Copy data section after code - string literals need to be readable */
    if (gen.data_size > 0) {
        memcpy((uint8_t *)exec + gen.code_size, gen.data, gen.data_size);
    }

    /* Patch global variable RIP-relative addresses (module-level vars
     * declared in the data section). Matches wubu_holyd_eval's fixup. */
    for (int i = 0; i < gen.n_global_patches; i++) {
        size_t patch_pos = gen.global_patches[i].code_patch_pos;
        size_t global_offset = gen.global_patches[i].global_offset;
        int32_t disp32 = (int32_t)(gen.code_size + global_offset - patch_pos - 4);
        *(int32_t *)((uint8_t *)exec + patch_pos) = disp32;
    }

    /* Patch function call rel32 displacements. Each call was emitted as
     * `call rel32` with a placeholder; now that we know the main code's
     * final address (exec), patch the displacement to point to the target
     * function's JIT'd code buffer. */
    for (int i = 0; i < gen.n_call_patches; i++) {
        size_t patch_pos = gen.call_patches[i].code_patch_pos;
        void *fn_ptr = gen.call_patches[i].fn_ptr;
        /* rel32 = target - (rip_after_call) = fn_ptr - (exec + patch_pos + 4) */
        int32_t disp32 = (int32_t)((uint8_t *)fn_ptr - ((uint8_t *)exec + patch_pos + 4));
        *(int32_t *)((uint8_t *)exec + patch_pos) = disp32;
    }

    /* Patch each FUNCTION's exec copy for the same globals. Each function
     * was copied to its OWN exec buffer inside FUNC_DECL codegen, so its
     * RIP-relative global loads/stores were never fixed to the data section
     * (the main loop above only covers the main code buffer). The data base
     * is now known: data_base = (uint8_t*)exec + gen.code_size. For a
     * function, disp32 = data_base + global_offset - (func_ptr + patch_pos
     * + 4) — the RIP after a 7-byte load/store/lea is func_ptr + patch_pos
     * + 4 (patch_pos is the disp32 start). */
    {
        uint8_t *data_base = (uint8_t *)exec + gen.code_size;
        for (int f = 0; f < gen.n_functions; f++) {
            for (int gp = 0; gp < gen.functions[f].n_global_patches; gp++) {
                size_t patch_pos = gen.functions[f].global_patches[gp].code_patch_pos;
                size_t global_offset = gen.functions[f].global_patches[gp].global_offset;
                uint8_t *func_exec = (uint8_t *)gen.functions[f].func_ptr;
                if (!func_exec) continue;
                int32_t disp32 = (int32_t)((data_base + global_offset) -
                                           (func_exec + patch_pos + 4));
                *(int32_t *)(func_exec + patch_pos) = disp32;
            }
        }
    }

    /* Fill in forward calls (a callee whose body was generated after the
     * caller). Sites inside function bodies are patched through their owner's
     * exec buffer; sites in the module buffer use `exec`. */
    hd_patch_forward_calls(&gen, exec);

    /* Make memory executable. The data section holds global variables that
     * are written at runtime (e.g. `x = 5` stores into it), so when a data
     * section exists the page must remain writable (RWX). Only drop write
     * permission for pure-code buffers (no globals). */
    if (gen.data_size == 0) {
        exec = jit_lock_exec(exec, gen.code_size);
        if (!exec) { free(gen.code); free(gen.data); free(pp); return 0; }
    }

    /* WUBU_DUMP_CODE=<path>: write the generated code bytes so a wrong encoding can be
     * disassembled instead of guessed at. Set before JIT_CALL, when the buffer is complete. */
    if (getenv("WUBU_DUMP_CODE")) {
        FILE *df = fopen(getenv("WUBU_DUMP_CODE"), "wb");
        if (df) {
            fwrite(gen.code, 1, gen.code_size, df);
            fclose(df);
        }
        /* Function bodies live in their own exec buffers, so each one is dumped beside the
         * module code: <path>.f<index>. The chunk alone says nothing about a callee's frame. */
        for (int f = 0; f < gen.n_functions; f++) {
            char fp[1024];
            snprintf(fp, sizeof fp, "%s.f%d", getenv("WUBU_DUMP_CODE"), f);
            FILE *gf = fopen(fp, "wb");
            if (!gf) continue;
            if (gen.functions[f].func_ptr && gen.functions[f].code_size)
                fwrite(gen.functions[f].func_ptr, 1, gen.functions[f].code_size, gf);
            fclose(gf);
        }
    }
    int64_t result = JIT_CALL(exec);
    jit_free_exec(exec, gen.code_size + gen.data_size);
    free(gen.code);
    free(gen.data);
    free(pp);

    return result;
}

/* True if any top-level global VAR_DECL is initialized from a function
 * (e.g. `fn g=(fn)f`), which hd_compile_func's FUNC_DECL-only loop never
 * initializes -> g stays 0 -> call 0 -> SEGV. Detects a function-as-value
 * init (ident, possibly cast-wrapped) so the narrow single-exec path triggers
 * only for those, leaving the 87 (no such global) on the clean per-function
 * path. */
static int hd_is_function_ref(HDGen *gen, HDASTNode *e) {
    while (e && e->kind == HD_AST_CAST) e = e->child;
    if (e && e->kind == HD_AST_IDENT) {
        for (int i = 0; i < gen->n_functions; i++)
            if (!strcmp(gen->functions[i].name, e->ident)) return 1;
        for (int i = 0; i < gen->n_pending_fn_names; i++)
            if (!strcmp(gen->pending_fn_names[i], e->ident)) return 1;
    }
    return 0;
}
static int hd_source_has_global_fn_init(HDGen *gen, HDASTNode *ast) {
    if (!ast || !gen) return 0;
    for (int i = 0; i < ast->n_stmts; i++) {
        HDASTNode *s = ast->stmts[i];
        if (s->kind == HD_AST_VAR_DECL && s->init) {
            if (hd_is_function_ref(gen, s->init)) return 1;
        }
    }
    return 0;
}

void *hd_compile_func(const char *source, const char *func_name) {
    HDLexer lex;
    hd_lex_init(&lex, source);
    if (lex.has_error) return NULL;

    HDParser parse;
    hd_parse_init(&parse, &lex);
    HDASTNode *ast = hd_parse_compilation_unit(&parse);
    if (parse.has_error || !ast) {
        hd_ast_free(ast);
        return NULL;
    }

    hd_pad_default_args(ast);

    /* Collect all function declarations */
    HDASTNode *funcs[HD_MAX_FUNCTIONS];
    int n_funcs = 0;
    HDASTNode *target_func = NULL;
    for (int i = 0; i < ast->n_stmts && n_funcs < HD_MAX_FUNCTIONS; i++) {
        if (ast->stmts[i]->kind == HD_AST_FUNC_DECL) {
            funcs[n_funcs++] = ast->stmts[i];
            if (func_name && func_name[0] && ast->stmts[i]->ident) {
                if (strcmp(ast->stmts[i]->ident, func_name) == 0) {
                    target_func = ast->stmts[i];
                }
            }
        }
    }

    /* If no functions found, treat as expression */
    if (n_funcs == 0) {
        hd_ast_free(ast);
        HDLexer lex2;
        hd_lex_init(&lex2, source);
        HDParser parse2;
        hd_parse_init(&parse2, &lex2);
        HDASTNode *expr = hd_parse_expr(&parse2);

        HDGen gen;
        hd_gen_init(&gen);
        emit_prologue(&gen);
        gen_expr(&gen, expr);
        emit_epilogue(&gen);
        hd_ast_free(expr);

        if (gen.code_size == 0) { free(gen.code); return NULL; }
        void *exec = jit_alloc_exec(gen.code_size);
        if (!exec) { free(gen.code); return NULL; }
        memcpy(exec, gen.code, gen.code_size);
        free(gen.code);
        return exec;
    }

    /* If func_name specified but not found, fail */
    if (func_name && func_name[0] && !target_func) {
        hd_ast_free(ast);
        return NULL;
    }

    /* If no func_name specified, use first function */
    if (!target_func) target_func = funcs[0];

    /* Copy the entry-point NAME now: hd_ast_free(ast) below releases the node,
     * and every lookup after that point was reading target_func->ident out of
     * freed memory. That use-after-free is why 3-function sources "had no
     * function main" (deterministic under gdb, a fault inside ucrtbase when
     * the freed block had been reused). */
    char target_name[HD_MAX_IDENT_LEN];
    if (target_func && target_func->ident) {
        strncpy(target_name, target_func->ident, HD_MAX_IDENT_LEN - 1);
        target_name[HD_MAX_IDENT_LEN - 1] = '\0';
    } else {
        target_name[0] = '\0';
    }

    /* Generate all functions into a single code buffer so they can call each other */
    HDGen gen;
    hd_gen_init(&gen);
    /* Record the names that WILL exist, so a call to a function compiled
     * later is recognised as a forward call. They deliberately do NOT go into
     * gen.functions: an empty entry there (name with func_ptr NULL) made the
     * compiler crash inside the C runtime for 3-function sources. */
    for (int i = 0; i < n_funcs && gen.n_pending_fn_names < HD_MAX_FUNCTIONS; i++) {
        if (!funcs[i]->ident) continue;
        strncpy(gen.pending_fn_names[gen.n_pending_fn_names], funcs[i]->ident, HD_MAX_IDENT_LEN - 1);
        gen.pending_fn_names[gen.n_pending_fn_names][HD_MAX_IDENT_LEN - 1] = '\0';
        gen.n_pending_fn_names++;
    }

    /* Narrow path: if the source has a module-level global fn-ptr initializer
     * (`fn g=(fn)f`), codegen the globals BEFORE the function loop so `main`'s
     * ref to g has the correct offset (g must exist when main is generated),
     * then free ast. */
    int narrow = 0; size_t init_start = 0;
    if (target_name[0] && hd_source_has_global_fn_init(&gen, ast)) {
        narrow = 1; init_start = gen.code_size;
        gen.in_function = false;
        gen.module_scope = true;
        for (int i = 0; i < ast->n_stmts; i++)
            if (ast->stmts[i]->kind == HD_AST_VAR_DECL) gen_stmt(&gen, ast->stmts[i]);
        emit_byte(&gen, 0xC3); /* ret after the init block */
    }

    /* Generate each function, recording its code offset */
    typedef struct { char name[64]; size_t code_offset; } func_offset_t;
    func_offset_t foffsets[HD_MAX_FUNCTIONS];
    int n_foffsets = 0;

    for (int i = 0; i < n_funcs; i++) {
        size_t offset_before = gen.code_size;
        gen.current_fn_index = i;   /* fwd_values in this body owned by this function index */
        hd_gen_function(&gen, funcs[i]);
        if (funcs[i]->ident) {
            strncpy(foffsets[n_foffsets].name, funcs[i]->ident, 63);
            foffsets[n_foffsets].name[63] = '\0';
            foffsets[n_foffsets].code_offset = offset_before;
            n_foffsets++;
        }
    }

    gen.current_fn_index = -1;   /* back to module scope */

    hd_ast_free(ast);

    /* Each function body was already JIT-compiled into its own exec buffer
     * inside gen_stmt's FUNC_DECL handling (func_ptr set there). With pure
     * function declarations, the module-level code buffer is empty, so the
     * old re-alloc path below (jit_alloc_exec(code_size+data_size)) asked
     * for 0 bytes -> NULL and returned NULL for every requested function.
     * Return the already-exec'd func_ptr for the named function. */
    if (target_name[0]) {
        if (narrow) {
            /* Single exec = gen.code ([init at init_start]) + gen.data ([g]),
             * fully patched; stub entry [call init; call main; ret].
             * ast was freed pre-loop (globals codegend before the function
             * loop so main's ref to g is correct). */
            void *single = jit_alloc_exec(gen.code_size + gen.data_size);
            if (!single) { free(gen.code); free(gen.data); return NULL; }
            memcpy(single, gen.code, gen.code_size);
            if (gen.data_size) memcpy((uint8_t *)single + gen.code_size, gen.data, gen.data_size);
            uint8_t *data_base = (uint8_t *)single + gen.code_size;
            for (int i = 0; i < gen.n_global_patches; i++) {
                size_t pp = gen.global_patches[i].code_patch_pos;
                *(int32_t *)((uint8_t *)single + pp) =
                    (int32_t)(gen.code_size + gen.global_patches[i].global_offset - pp - 4);
            }
            for (int i = 0; i < gen.n_call_patches; i++) {
                size_t pp = gen.call_patches[i].code_patch_pos;
                void *fn = gen.call_patches[i].fn_ptr;
                *(int32_t *)((uint8_t *)single + pp) =
                    (int32_t)((uint8_t *)fn - ((uint8_t *)single + pp + 4));
            }
            for (int f = 0; f < gen.n_functions; f++)
                for (int gp = 0; gp < gen.functions[f].n_global_patches; gp++) {
                    uint8_t *fe = (uint8_t *)gen.functions[f].func_ptr;
                    if (!fe) continue;
                    size_t pp = gen.functions[f].global_patches[gp].code_patch_pos;
                    int32_t d = (int32_t)((data_base + gen.functions[f].global_patches[gp].global_offset) - (fe + pp + 4));
                    *(int32_t *)(fe + pp) = d;
                }
            hd_patch_forward_calls(&gen, single);
            size_t stub_size = 14;
            void *stub = jit_alloc_exec(stub_size);
            if (!stub) { free(gen.code); free(gen.data); return NULL; }
            uint8_t *s = (uint8_t *)stub;
            s[0] = 0xE8; /* call rel32 -> init */
            int32_t d1 = (int32_t)((uint8_t *)single + init_start - (s + 1 + 4));
            memcpy(s + 1, &d1, 4);
            s[5] = 0xE8; /* call rel32 -> main func_ptr */
            int32_t d2 = 0;
            for (int f = 0; f < gen.n_functions; f++)
                if (gen.functions[f].func_ptr && !strcmp(gen.functions[f].name, target_name)) {
                    d2 = (int32_t)((uint8_t *)gen.functions[f].func_ptr - (s + 6 + 4));
                    break;
                }
            memcpy(s + 6, &d2, 4);
            s[10] = 0xC3; /* ret */
            free(gen.code); free(gen.data);
            return stub;
        }
        /* Default per-function path (clean base): patch fwd_calls (owner-based,
         * into each func_ptr) and return the target's func_ptr. */
        hd_patch_forward_calls(&gen, NULL);
        for (int i = 0; i < gen.n_functions; i++) {
            if (gen.functions[i].func_ptr && !strcmp(gen.functions[i].name, target_name)) {
                free(gen.code); free(gen.data); return gen.functions[i].func_ptr;
            }
        }
        free(gen.code); free(gen.data); return NULL;
    }
    /* No func_name: fall back to the first compiled function. */
    for (int i = 0; i < gen.n_functions; i++) {
        if (gen.functions[i].func_ptr) {
            void *fp = gen.functions[i].func_ptr;
            free(gen.code);
            free(gen.data);
            return fp;
        }
    }

    /* Genuinely no functions compiled: this is only reachable if a source
     * that had func decls failed to produce any body (already NULL above),
     * or the caller mixed declarations and expected something else. */
    if (gen.code_size == 0) { free(gen.code); free(gen.data); return NULL; }

    void *exec = jit_alloc_exec(gen.code_size + gen.data_size);
    if (!exec) { free(gen.code); free(gen.data); return NULL; }
    memcpy(exec, gen.code, gen.code_size);
    if (gen.data_size > 0) {
        memcpy((uint8_t *)exec + gen.code_size, gen.data, gen.data_size);
    }

    /* Patch function table pointers to actual addresses */
    for (int i = 0; i < gen.n_functions; i++) {
        for (int j = 0; j < n_foffsets; j++) {
            if (strcmp(gen.functions[i].name, foffsets[j].name) == 0) {
                gen.functions[i].func_ptr = (uint8_t *)exec + foffsets[j].code_offset;
                break;
            }
        }
    }

    /* If a specific function was requested, return a thunk that adjusts offset */
    if (target_name[0]) {
        /* Find the target function's offset */
        for (int j = 0; j < n_foffsets; j++) {
            if (strcmp(foffsets[j].name, target_name) == 0) {
                /* Return the exec base; caller can use offset if needed.
                 * For JIT_CALL compatibility, we return the target function address directly. */
                free(gen.code);
                free(gen.data);
                return (uint8_t *)exec + foffsets[j].code_offset;
            }
        }
    }

    free(gen.code);
    free(gen.data);
    return exec;
}