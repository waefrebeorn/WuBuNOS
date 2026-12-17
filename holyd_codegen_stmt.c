/*
 * holyd_codegen_stmt.c  --  HolyD Code Generator: Statement Generation
 * Generates x86-64 machine code for HolyD AST statements.
 */

#include "holyd_codegen_internal.h"

/* Emit runtime initializers for module-level globals into the current code
 * buffer (called inside main() after the prologue, so the entry trampoline
 * runs them before main's body).  String-array globals are filled statically
 * in .data by the pre-pass and are skipped here.  Mirrors the module-level
 * VAR_DECL init store at holyd_codegen_stmt.c:387-401 but looks the global
 * offset up in gen.symbols (populated by the pre-pass) instead of re-reserving. */
static void emit_global_inits(HDGen *gen, HDASTNode *top) {
    if (!top || top->kind != HD_AST_BLOCK) return;
    for (int i = 0; i < top->n_stmts; i++) {
        HDASTNode *s = top->stmts[i];
        if (s->kind != HD_AST_VAR_DECL || !s->init) continue;
        /* skip string arrays (filled statically in .data by the pre-pass) */
        if (s->init->kind == HD_AST_STRING_LIT && s->type && s->type->kind == HD_TYPE_ARRAY)
            continue;
        int global_offset = -1;
        for (int j = 0; j < gen->symbols.n_locals; j++)
            if (s->ident && strcmp(gen->symbols.locals[j].name, s->ident) == 0 &&
                gen->symbols.locals[j].stack_offset < 0) {
                global_offset = -(gen->symbols.locals[j].stack_offset) - 1;
                break;
            }
        if (global_offset < 0) continue;
        HDType *decl_t = s->type;
        HDType *init_t = expr_static_type(gen, s->init);
        bool decay = decl_t && decl_t->kind == HD_TYPE_PTR && init_t && init_t->kind == HD_TYPE_ARRAY;
        if (decay) emit_base_addr(gen, s->init);
        else       gen_expr(gen, s->init);
        /* Store rax truncated to the global's own width.  A full qword store
         * would clobber the high half of a neighbouring 4-byte global now
         * that these stores actually execute in main().  This codebase holds
         * float/double values as bit patterns in rax (constants via movabs,
         * computed results via movq rax,xmm0), so the plain width-truncated
         * integer store is correct for F32/F64 too -- an SSE store here would
         * read stale xmm0 (the constant is in rax, not xmm0). */
        int gsz = decl_t ? (int)hd_type_size(decl_t) : 8;
        if (gsz < 1) gsz = 8;
        if (gsz >= 8)      { emit_byte(gen,0x48); emit_byte(gen,0x89); emit_byte(gen,0x05); }
        else if (gsz == 4) { emit_byte(gen,0x89); emit_byte(gen,0x05); }
        else if (gsz == 2) { emit_byte(gen,0x66); emit_byte(gen,0x89); emit_byte(gen,0x05); }
        else               { emit_byte(gen,0x88); emit_byte(gen,0x05); }
        size_t disp_pos = gen->code_size;
        emit_dword(gen, 0);
        if (gen->n_global_patches < 128) {
            gen->global_patches[gen->n_global_patches].code_patch_pos = disp_pos;
            gen->global_patches[gen->n_global_patches].global_offset = global_offset;
            gen->n_global_patches++;
        }
    }
}

/* ====================================================================
 * CODE GEN INIT
 * ==================================================================== */

void hd_gen_init(HDGen *gen) {
    /* Preserve symbol table, function table, and data section across evaluations for REPL persistence */
    HDSymTab saved_symbols = gen->symbols;
    HDFunction saved_functions[HD_MAX_FUNCTIONS];
    int saved_n_functions = gen->n_functions;
    memcpy(saved_functions, gen->functions, sizeof(HDFunction) * HD_MAX_FUNCTIONS);
    
    /* Preserve data section (globals) */
    uint8_t *saved_data = gen->data;
    size_t saved_data_size = gen->data_size;
    size_t saved_data_cap = gen->data_cap;
    
    /* Do NOT preserve global_patches - they are ephemeral per-compilation */
    
    memset(gen, 0, sizeof(*gen));
    gen->current_fn_index = -1;  /* module scope until a function loop sets it per-function */
    
    /* Restore symbol table, function table, and data section */
    gen->symbols = saved_symbols;
    gen->n_functions = saved_n_functions;
    memcpy(gen->functions, saved_functions, sizeof(HDFunction) * HD_MAX_FUNCTIONS);
    
    gen->data = saved_data;
    gen->data_size = saved_data_size;
    gen->data_cap = saved_data_cap;
    
    /* global_patches start fresh for each compilation - n_global_patches = 0 */
    
    /* Tailslayer DRAM hedge is ON by default: all compiled code gets a
     * software prefetch before every load. The runtime/API can turn it
     * off (gen.hedge_loads = false) for microbenchmarking the overhead. */
    gen->hedge_loads = true;
}

/* ====================================================================
 * STATEMENT GENERATION
 * ==================================================================== */

/* Is `name` registered as an extern C symbol in this codegen context?
 * Used by the FUNC_DECL path to skip bodyless prototypes for such names:
 * a prototype has no body, and creating an empty function entry would
 * register an address the final image doesn't contain (so the call would
 * jump to a JIT buffer that isn't in the ELF). */
static int gen_name_is_registered_extern(HDGen *gen, const char *name) {
    if (!gen || !name) return 0;
    for (int i = 0; i < gen->n_extern_funcs; i++)
        if (strcmp(gen->extern_funcs[i].c_name, name) == 0) return 1;
    return 0;
}

int gen_stmt(HDGen *gen, const HDASTNode *node) {
    if (!node) return 0;

    switch (node->kind) {
        case HD_AST_EXPR_STMT:
            return gen_expr(gen, node->child);

        case HD_AST_EXTERN_DECL:
            /* Extern declarations are no-ops at codegen time.
             * They register the function name and C name for the function call handler. */
            break;

        case HD_AST_RETURN: {
            HDType *ret_t = node->child ? expr_static_type(gen, node->child) : NULL;
            int ret_sz = 0;
            if (ret_t && ret_t->kind == HD_TYPE_STRUCT) {
                /* Use the padded cell-count for rep movsb — the stack layout
                 * is cell-aligned (8 bytes per member), so the copy size must
                 * match. hd_type_size() returns the packed byte size which
                 * under-counts for structs with sub-8-byte members. */
                ret_sz = ret_t->size * 8;
                if (ret_sz <= 0) ret_sz = (int)hd_type_size(ret_t);
            }
            /* Struct-by-value return: memcpy the local struct into a
             * 16-byte-aligned .data slot, return rax=&slot. The caller does
             * the matching rep movsb on ASSIGN. Works for ANY struct size
             * now that local struct slots are sized correctly. */
            bool can_sret = ret_sz > 0 && node->child &&
                            node->child->kind == HD_AST_IDENT &&
                            gen->symbols.n_locals > 0;
            if (can_sret) {
                /* Reserve a 16-byte-aligned slot in .data for the returned
                 * struct copy. The caller treats rax as the pointer to it
                 * (a tiny memory-return ABI). */
                int pad = (16 - (gen->data_size % 16)) % 16;
                for (int p_ = 0; p_ < pad; p_++) emit_data_byte(gen, 0);
                int slot_off = (int)gen->data_size;
                for (int p_ = 0; p_ < ret_sz; p_++) emit_data_byte(gen, 0);
                int off = 0, is_global = 0;
                resolve_var(gen, node->child->ident, &off, &is_global);
                /* lea rsi, [rbp - off] (src = local) */
                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0xB5);
                emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                /* mov rdi, slot_addr (dst) */
                emit_mov_rax_imm64(gen, (int64_t)(size_t)(gen->data + slot_off));
                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC7);
                /* mov rcx, ret_sz */
                emit_byte(gen, 0x48); emit_byte(gen, 0xC7); emit_byte(gen, 0xC1);
                emit_dword(gen, (uint32_t)ret_sz);
                /* rep movsb */
                emit_rep_movsb(gen);
                /* rax = &slot (return value) */
                emit_mov_rax_imm64(gen, (int64_t)(size_t)(gen->data + slot_off));
            } else if (node->child) {
                gen_expr(gen, node->child);
            } else {
                emit_mov_rax_imm64(gen, 0);
            }
            emit_epilogue(gen);
            break;
        }

        case HD_AST_BLOCK:
            for (int i = 0; i < node->n_stmts; i++)
                gen_stmt(gen, node->stmts[i]);
            break;

        /* if (cond) then [else else]
         *   eval cond → rax
         *   test rax, rax
         *   jz else_label             (5 bytes, placeholder)
         *   gen then_branch
         *   jmp end_label             (5 bytes, placeholder)  [if else exists]
         * else_label:
         *   gen else_branch           [if exists]
         * end_label:
         */
        case HD_AST_IF: {
            gen_expr(gen, node->cond);
            emit_test_rax_rax(gen);
            size_t jz_patch = emit_jcc_placeholder(gen, CC_E); /* jz else */
            gen_stmt(gen, node->then_branch);
            if (node->else_branch) {
                size_t jmp_patch = emit_jmp_placeholder(gen); /* jmp end */
                size_t else_label = gen->code_size;
                gen_stmt(gen, node->else_branch);
                size_t end_label = gen->code_size;
                patch_rel32(gen, jz_patch, else_label);
                patch_rel32(gen, jmp_patch, end_label);
            } else {
                size_t end_label = gen->code_size;
                patch_rel32(gen, jz_patch, end_label);
            }
            break;
        }

        /* while (cond) body
         * loop_top:
         *   eval cond → rax
         *   test rax, rax
         *   jz loop_end               (5 bytes, placeholder)
         *   gen body
         *   jmp loop_top              (5 bytes, back jump)
         * loop_end:
         */
        case HD_AST_WHILE: {
            size_t loop_top = gen->code_size;
            int depth = gen->loop_depth;
            gen_expr(gen, node->cond);
            emit_test_rax_rax(gen);
            size_t jz_patch = emit_jcc_placeholder(gen, CC_E); /* jz loop_end */
            gen->loop_depth++;
            gen->n_break_patches[depth] = 0;
            gen->n_continue_patches[depth] = 0;
            gen_stmt(gen, node->body);
            /* Continue target is loop_top (condition check) */
            size_t continue_label = loop_top;
            /* jmp loop_top (back jump) */
            size_t jmp_patch = emit_jmp_placeholder(gen);
            patch_rel32(gen, jmp_patch, loop_top);
            size_t loop_end = gen->code_size;
            patch_rel32(gen, jz_patch, loop_end);
            /* Patch all break statements in this loop to jump to loop_end */
            for (int i = 0; i < gen->n_break_patches[depth]; i++) {
                patch_rel32(gen, gen->break_patches[depth][i], loop_end);
            }
            /* Patch all continue statements to jump to continue_label */
            for (int i = 0; i < gen->n_continue_patches[depth]; i++) {
                patch_rel32(gen, gen->continue_patches[depth][i], continue_label);
            }
            gen->loop_depth--;
            break;
        }

        /* do body while (cond)
         * loop_top:
         *   gen body
         *   eval cond → rax
         *   test rax, rax
         *   jnz loop_top              (5 bytes, back jump)
         * loop_end:                   (break target)
         */
        case HD_AST_DO_WHILE: {
            size_t loop_top = gen->code_size;
            int depth = gen->loop_depth;
            gen->loop_depth++;
            gen->n_break_patches[depth] = 0;
            gen->n_continue_patches[depth] = 0;
            gen_stmt(gen, node->body);
            /* Continue target is the condition check */
            size_t continue_label = gen->code_size;
            gen_expr(gen, node->cond);
            emit_test_rax_rax(gen);
            size_t jnz_patch = emit_jcc_placeholder(gen, CC_NE); /* jnz loop_top */
            patch_rel32(gen, jnz_patch, loop_top);
            size_t loop_end = gen->code_size;
            /* Patch all break statements in this loop to jump to loop_end */
            for (int i = 0; i < gen->n_break_patches[depth]; i++) {
                patch_rel32(gen, gen->break_patches[depth][i], loop_end);
            }
            /* Patch all continue statements to jump to continue_label */
            for (int i = 0; i < gen->n_continue_patches[depth]; i++) {
                patch_rel32(gen, gen->continue_patches[depth][i], continue_label);
            }
            gen->loop_depth--;
            break;
        }

        /* for (init; cond; update) body
         *   gen init
         * loop_top:
         *   eval cond → rax
         *   test rax, rax
         *   jz loop_end               (5 bytes, placeholder)
         *   gen body
         * continue_label:
         *   gen update
         *   jmp loop_top              (5 bytes, back jump)
         * loop_end:
         */
        case HD_AST_FOR: {
            int depth = gen->loop_depth;
            /* init — can be an expression OR a var-declaration statement
             * (`for(int i=0; ...)`). Dispatch on kind. */
            if (node->init_expr) {
                if (node->init_expr->kind == HD_AST_VAR_DECL)
                    gen_stmt(gen, node->init_expr);
                else
                    gen_expr(gen, node->init_expr);
            }

            size_t loop_top = gen->code_size;

            /* condition */
            if (node->cond)
                gen_expr(gen, node->cond);
            else
                emit_mov_rax_imm64(gen, 1); /* no cond = infinite loop (true) */

            emit_test_rax_rax(gen);
            size_t jz_patch = emit_jcc_placeholder(gen, CC_E); /* jz loop_end */

            gen->loop_depth++;
            gen->n_break_patches[depth] = 0;
            gen->n_continue_patches[depth] = 0;

            /* body */
            if (node->body)
                gen_stmt(gen, node->body);

            /* continue target = update */
            size_t continue_label = gen->code_size;

            /* update */
            if (node->update)
                gen_expr(gen, node->update);

            /* jmp loop_top */
            size_t jmp_patch = emit_jmp_placeholder(gen);
            patch_rel32(gen, jmp_patch, loop_top);

            size_t loop_end = gen->code_size;
            patch_rel32(gen, jz_patch, loop_end);
            /* Patch all break statements in this loop to jump to loop_end */
            for (int i = 0; i < gen->n_break_patches[depth]; i++) {
                patch_rel32(gen, gen->break_patches[depth][i], loop_end);
            }
            /* Patch all continue statements to jump to continue_label */
            for (int i = 0; i < gen->n_continue_patches[depth]; i++) {
                patch_rel32(gen, gen->continue_patches[depth][i], continue_label);
            }
            gen->loop_depth--;
            break;
        }

        case HD_AST_VAR_DECL:
            /* Module-level var = global in the data section (persists across
             * evals). Inside a function body it's a stack-local. Note emit_prologue()
             * runs before gen_stmt for module evals, so has_prologue is unreliable
             * here — use in_function to tell them apart. */
            bool is_module_level = !gen->in_function || gen->module_scope;
           
            if (is_module_level) {
                /* Top-level variable: store in data section as global. Always
                 * allocate (even without an init) and size by the declared
                 * type, so `struct S s;` (no init) still reserves memory and
                 * records a symbol — previously the no-init case was skipped
                 * entirely, so later `s.a` created an implicit stack local and
                 * pointed at garbage (crash). */
                {
                    /* Use hd_type_alloc_size(), NOT hd_type_size(): a struct
                     * must be reserved at t->size*8 (cell-inflated) bytes so
                     * its members, which codegen addresses as
                     * `offset*8`, all fit. hd_type_size() is the true C size
                     * and is what `sizeof` reports -- using it here
                     * under-allocated and the last member aliased the next
                     * global. The stack-local path below already did this. */
                    int size = (int)hd_type_alloc_size(node->type);
                    if (size <= 0) size = 8;
                    size_t global_offset = gen->data_size;
                    while (gen->data_size % 8 != 0) emit_data_byte(gen, 0);
                    /* reserve `size` bytes (round up to 8) for the global */
                    int qwords = (size + 7) / 8;
                    for (int q = 0; q < qwords; q++) emit_data_qword(gen, 0);

                    /* Record in symbol table (negative offset = global) */
                    if (gen->symbols.n_locals < HD_MAX_LOCALS) {
                        strncpy(gen->symbols.locals[gen->symbols.n_locals].name,
                                node->ident, HD_MAX_IDENT_LEN - 1);
                        gen->symbols.locals[gen->symbols.n_locals].stack_offset = -(int)(global_offset + 1);
                        gen->symbols.locals[gen->symbols.n_locals].type = node->type;
                        gen->symbols.n_locals++;
                    }

                    /* String-initialized global array (`U8 g[] = "XYZ"`): the bytes
                     * were reserved above; fill them in. (The old path stored
                     * the literal's ADDRESS as the global's value, so reads
                     * got a pointer instead of the string.) */
                    if (node->init &&
                        node->init->kind == HD_AST_STRING_LIT &&
                        node->type && node->type->kind == HD_TYPE_ARRAY) {
                        size_t str_len = strlen(node->init->str_val);
                        size_t cap = (size_t)hd_type_alloc_size(node->type);
                        if (cap == 0 || cap > str_len + 1) cap = str_len + 1;
                        for (size_t i = 0; i < cap; i++)
                            gen->data[global_offset + i] = (i < str_len)
                                ? (uint8_t)node->init->str_val[i] : 0;
                    } else if (node->init) {
                        HDType *decl_t = node->type;
                        HDType *init_t = expr_static_type(gen, node->init);
                        bool is_brace = (node->init->kind == HD_AST_COMPOUND_LITERAL ||
                                         node->init->kind == HD_AST_BRACE_INIT) &&
                                        node->init->n_args > 0;
                        if (is_brace) {
                            /* Global array/struct initializer {e0,e1,...}: store each
                             * element into the data-section global at consecutive
                             * offsets, addressed via a RIP-relative base (mirrors the
                             * local-variable brace path below, but the base is the
                             * global's .data address, patched like the scalar store).
                             * Previously module-level init called gen_expr(init) +
                             * ONE qword store, so a brace array left the global
                             * zeroed (entry read 0 from buf[0]). */
                            int elem_size = 8;
                            if (decl_t && decl_t->base)
                                elem_size = (int)hd_type_size(decl_t->base);
                            if (elem_size < 1) elem_size = 8;
                            /* lea rdi, [rip + disp32]  (48 8D 3D disp32); base patch */
                            emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x3D);
                            size_t base_patch = gen->code_size;
                            emit_dword(gen, 0);
                            if (gen->n_global_patches < 128) {
                                gen->global_patches[gen->n_global_patches].code_patch_pos = base_patch;
                                gen->global_patches[gen->n_global_patches].global_offset = global_offset;
                                gen->n_global_patches++;
                            }
                            for (int ei = 0; ei < node->init->n_args; ei++) {
                                gen_expr(gen, node->init->args[ei]);
                                /* mov [rdi + ei*elem_size], rax */
                                if (ei * elem_size < 128) {
                                    emit_byte(gen, 0x48); emit_byte(gen, 0x89);
                                    emit_byte(gen, 0x47); emit_byte(gen, (uint8_t)(ei * elem_size));
                                } else {
                                    emit_byte(gen, 0x48); emit_byte(gen, 0x89);
                                    emit_byte(gen, 0x87); emit_dword(gen, (uint32_t)(ei * elem_size));
                                }
                            }
                        } else {
                            bool decay = decl_t && decl_t->kind == HD_TYPE_PTR &&
                                         init_t && init_t->kind == HD_TYPE_ARRAY;
                            if (decay) emit_base_addr(gen, node->init);
                            else       gen_expr(gen, node->init);
                            /* mov [rip + disp32], rax (patched after code_size known) */
                            size_t patch_pos = gen->code_size;
                            emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x05);
                            emit_dword(gen, 0);
                            if (gen->n_global_patches < 128) {
                                gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos + 3;
                                gen->global_patches[gen->n_global_patches].global_offset = global_offset;
                                gen->n_global_patches++;
                            }
                        }
                    }
                }
            } else {
                /* Local variable inside function: store on stack */
                {
                    /* Always allocate the slot (even without an init) so an
                     * uninitialized struct/array still has memory to point at.
                     * Sized by the declared type: an int x[3] array needs
                     * 24 bytes, a struct needs sizeof(struct). Previously
                     * every var got one 8-byte slot, so struct S s; s.a=42
                     * pointed at garbage and crashed. */
                    /* hd_type_alloc_size() covers the struct case (t->size*8)
                     * and delegates to hd_type_size() for everything else. */
                    int size = (int)hd_type_alloc_size(node->type);
                    if (size <= 0) size = 8;
                    /* A struct/array local must reserve its FULL size, not
                     * 8 bytes, or a member beyond offset 8 (`s.c`) writes
                     * past the slot into the saved rbp at [rbp+0] → corrupts
                     * the frame → crash on leave/ret. Round the reservation
                     * up to 8 so the +8 base pad stays consistent. The
                     * offset must ALSO grow by the slot size — a 12-byte
                     * struct at offset 8 occupies [rbp-8..rbp+3], stomping
                     * the saved rbp at [rbp+0]. */
                    int slot = (size < 8) ? 8 : ((size + 7) & ~7);
                    int offset = gen->symbols.stack_size + slot;
                    gen->symbols.stack_size += slot;
                    if (gen->symbols.n_locals < HD_MAX_LOCALS) {
                        strncpy(gen->symbols.locals[gen->symbols.n_locals].name,
                                node->ident, HD_MAX_IDENT_LEN - 1);
                        gen->symbols.locals[gen->symbols.n_locals].stack_offset = offset;
                        gen->symbols.locals[gen->symbols.n_locals].type = node->type;
                        gen->symbols.n_locals++;
                    }
                    if (node->init) {
                        /* String-initialized array (`U8 c[] = "XYZ"`): copy
                         * the literal's bytes (including the NUL) into the
                         * array slot. Without this the codegen stored the
                         * literal's ADDRESS in the slot, so write(1,c,4)
                         * printed pointer bytes instead of the string. */
                        if (node->init->kind == HD_AST_STRING_LIT &&
                            node->type && node->type->kind == HD_TYPE_ARRAY) {
                            size_t str_len = strlen(node->init->str_val);
                            size_t cap = (size_t)hd_type_alloc_size(node->type);
                            if (cap == 0 || cap > str_len + 1) cap = str_len + 1;
                            /* lea rax, [rbp - offset] (dest); mov rdi, rax */
                            emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                            emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                            emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC7);
                            /* rax = &literal in .data ; mov rsi, rax */
                            emit_string_lit_addr(gen, node->init->str_val, NULL);
                            emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC6);
                            /* mov rcx, cap */
                            emit_byte(gen, 0x48); emit_byte(gen, 0xC7); emit_byte(gen, 0xC1);
                            emit_dword(gen, (uint32_t)cap);
                            /* rep movsb */
                            emit_rep_movsb(gen);
                        } else if (node->init->kind == HD_AST_BRACE_INIT) {
                            int elem_size = 8;
                            if (node->type && node->type->base)
                                elem_size = (int)hd_type_size(node->type->base);
                            /* lea rax, [rbp - offset] (array base address) */
                            emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                            emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                            /* Save base in rdi */
                            emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC7); /* mov rdi, rax */
                            for (int ei = 0; ei < node->init->n_args; ei++) {
                                gen_expr(gen, node->init->args[ei]);
                                /* mov [rdi + ei*elem_size], rax */
                                if (ei * elem_size < 128) {
                                    emit_byte(gen, 0x48); emit_byte(gen, 0x89);
                                    emit_byte(gen, 0x47); emit_byte(gen, (uint8_t)(ei * elem_size));
                                } else {
                                    /* disp8 too small — use disp32: 48 89 87 disp32 */
                                    emit_byte(gen, 0x48); emit_byte(gen, 0x89);
                                    emit_byte(gen, 0x87); emit_dword(gen, (uint32_t)(ei * elem_size));
                                }
                            }
                        } else {
                            /* Array-to-pointer decay: `int* p = a;` or
                             * `int* p = a[0];` must store the ADDRESS of the
                             * array (or row), not load its first element.
                             * gen_expr would load the value — detect the case
                             * (declared type is PTR, init static type is ARRAY)
                             * and emit the base address instead. */
                            HDType *decl_t = node->type;
                            HDType *init_t = expr_static_type(gen, node->init);
                            bool decay = decl_t && decl_t->kind == HD_TYPE_PTR &&
                                         init_t && init_t->kind == HD_TYPE_ARRAY;
                            if (decay) emit_base_addr(gen, node->init);
                            else       gen_expr(gen, node->init);
                            /* mov [rbp - offset], rax: 48 89 85 disp32 */
                            emit_byte(gen, 0x48); /* REX.W */
                            emit_byte(gen, 0x89); /* mov */
                            emit_byte(gen, 0x85); /* [rbp+disp32] */
                            emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        }
                    }
                }
            }
            break;

        case HD_AST_FUNC_DECL:
                        /* Prototype (`int foo();` -- body == NULL) naming a
                         * registered extern: there is no body to emit and no
                         * function slot to create.  Emitting an empty body
                         * would register a JIT address that the ELF image
                         * doesn't contain, so the call would jump to garbage
                         * instead of the extern (this is what broke
                         * write()/exit() when the app declared the
                         * prototype).  Skip it; the call site falls through
                         * to the extern registration. */
                        if (node->body == NULL && gen_name_is_registered_extern(gen, node->ident))
                            break;
                        /* ELF link mode: generate the body into the SHARED code
                         * buffer (no per-function swap/copy) and record its
                         * offset; the emitter patches rel32 calls and global
                         * fixups against the final layout. */
                        if (gen->elf_link) gen->elf_func_start = gen->code_size;
                        /* Generate function body and save function pointer */
                        /* Save current code state */
                        uint8_t *saved_code = gen->code;
                        size_t saved_code_size = gen->code_size;
                        size_t saved_code_cap = gen->code_cap;
                        HDSymTab saved_symbols = gen->symbols;
                        int saved_n_functions = gen->n_functions;
                        int saved_n_global_patches = gen->n_global_patches;
                        HDFunction saved_functions[HD_MAX_FUNCTIONS];
                        memcpy(saved_functions, gen->functions, sizeof(HDFunction) * HD_MAX_FUNCTIONS);
          
                        if (!gen->elf_link) {
                        gen->code = NULL;
                        gen->code_size = 0;
                        gen->code_cap = 0;
                        }
                        /* Reset symbols BUT keep module-level globals (the
                         * entries with stack_offset <= 0, i.e. negative =
                         * data-section). Previously the whole table was
                         * memset, so a function body could NOT see globals
                         * declared earlier — `int g=7; int f(){return g;}`
                         * read a stack slot (implicit local) instead of the
                         * data section → returned 0. Keep the globals so the
                         * function can reference them (their RIP-relative
                         * loads get fixed up against the shared data base). */
                        {
                            HDSymTab keep = gen->symbols;
                            memset(&gen->symbols, 0, sizeof(HDSymTab));
                            for (int i = 0; i < keep.n_locals; i++)
                                if (keep.locals[i].stack_offset < 0 &&
                                    gen->symbols.n_locals < HD_MAX_LOCALS)
                                    gen->symbols.locals[gen->symbols.n_locals++] = keep.locals[i];
                        }
                        /* Record this function's own name so recursive calls
                         * can emit a rel32 placeholder patched after copy. */
                        strncpy(gen->current_function, node->ident, HD_MAX_IDENT_LEN - 1);
                        gen->current_function[HD_MAX_IDENT_LEN - 1] = '\0';
                        gen->n_self_call_patches = 0;
                        int fwd_before = gen->n_fwd_calls;   /* calls made in this body */
                        gen->module_scope = false;  /* body vars are locals again */

                        emit_prologue(gen);
                        /* Module-level global initializers must run before
                         * main's body.  In the ELF-link path the pre-pass only
                         * reserved .data and discarded the scratch init stores,
                         * so emit them here.  Boot mode emits them inline in
                         * source order, so skip it (gen->elf_link) to avoid
                         * double-initializing. */
                        if (gen->elf_link && gen->top_level_ast && node->ident &&
                            strcmp(node->ident, "main") == 0)
                            emit_global_inits(gen, gen->top_level_ast);
           
                        /* Add function parameters to symbol table before compiling body */
            for (int i = 0; i < node->n_params; i++) {
                /* A struct param reserves its FULL size (rounded to 8), so
                 * a member beyond offset 8 has a slot to land in; scalars
                 * keep the 8-byte slot. */
                size_t psz = 8;
                if (node->param_types && node->param_types[i]) {
                    if (node->param_types[i]->kind == HD_TYPE_STRUCT) {
                        /* Use padded cell-count for struct params — the caller
                         * passes by address and the callee copies the full
                         * cell-aligned struct. */
                        psz = (node->param_types[i]->size > 0 ? node->param_types[i]->size : 1) * 8;
                    } else {
                        size_t ts = hd_type_size(node->param_types[i]);
                        if (ts > 8) psz = (ts + 7) & ~(size_t)7;
                    }
                }
                int offset = gen->symbols.stack_size + (int)psz;
                gen->symbols.stack_size += (int)psz;
                if (gen->symbols.n_locals < HD_MAX_LOCALS) {
                    strncpy(gen->symbols.locals[gen->symbols.n_locals].name,
                            node->param_names[i], HD_MAX_IDENT_LEN - 1);
                    gen->symbols.locals[gen->symbols.n_locals].stack_offset = offset;
                    gen->symbols.locals[gen->symbols.n_locals].type =
                        (node->param_types && node->param_types[i])
                            ? node->param_types[i] : NULL;
                    gen->symbols.n_locals++;
                }
                /* Store parameter from register to stack slot */
                switch (i) {
                    case 0: /* rdi -> [rbp - offset] */
                        /* mov [rbp - offset], rdi: 48 89 BD disp32 */
                        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xBD);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    case 1: /* rsi -> [rbp - offset] */
                        /* mov [rbp - offset], rsi: 48 89 B5 disp32 */
                        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xB5);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    case 2: /* rdx -> [rbp - offset] */
                        /* mov [rbp - offset], rdx: 48 89 95 disp32 */
                        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x95);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    case 3: /* rcx -> [rbp - offset] */
                        /* mov [rbp - offset], rcx: 48 89 8D disp32 */
                        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x8D);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    case 4: /* r8 -> [rbp - offset] */
                        /* mov [rbp - offset], r8: 4C 89 85 disp32 */
                        emit_byte(gen, 0x4C); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    case 5: /* r9 -> [rbp - offset] */
                        /* mov [rbp - offset], r9: 4C 89 8D disp32 */
                        emit_byte(gen, 0x4C); emit_byte(gen, 0x89); emit_byte(gen, 0x8D);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    default: {
                        /* Stack args (i >= 6): SysV ABI puts the 6th arg at
                         * [rbp+16] (rbp+8 = return addr, rbp+16 = arg6), the
                         * 7th at [rbp+24], etc. The call site pushes stack
                         * args right-to-left, so arg i is at
                         *   [rbp + 16 + (i-6)*8].
                         * Load it into rax then store to the local slot.
                         *   mov rax, [rbp + disp] : 48 8B 85 disp32 */
                        int sdisp = 16 + (i - 6) * 8;
                        emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x85);
                        emit_dword(gen, (uint32_t)sdisp);
                        /* mov [rbp - offset], rax */
                        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
                        emit_dword(gen, (uint32_t)(-(int32_t)offset & 0xFFFFFFFF));
                        break;
                    }
                }
            }
            /* SECOND PASS — struct-by-value params >8B arrive as POINTERS
             * (the call site emits the struct's address). After ALL register
             * stores are done (first pass), dereference-copy each into its
             * stack slot so the body sees a by-value copy. Doing this inside
             * the first loop would clobber the later param registers (rsi/rdx/…)
             * that haven't been stored yet. For each struct param:
             *   lea rdi,[rbp-off]; mov rsi,[rdi]; mov rcx,psz; rep movsb
             * → [&slot] <- [incoming addr] (the address was stored at &slot). */
            for (int i = 0; i < node->n_params; i++) {
                if (!(node->param_types && node->param_types[i])) continue;
                HDType *pt = node->param_types[i];
                if (pt && pt->kind == HD_TYPE_STRUCT) {
                    int off = gen->symbols.locals[i].stack_offset;
                    /* Use padded size (cell-count * 8) for the copy — the
                     * caller's struct is cell-aligned. */
                    size_t psz = (pt->size > 0 ? (size_t)pt->size : 1) * 8;
                    if (psz <= 0) psz = 8;
                    /* lea rdi, [rbp - off] */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0xBD);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    /* rsi = [rdi]  (incoming address) */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x37);
                    /* mov rcx, psz */
                    emit_byte(gen, 0x48); emit_byte(gen, 0xC7); emit_byte(gen, 0xC1);
                    emit_dword(gen, (uint32_t)psz);
                    /* rep movsb */
                    emit_rep_movsb(gen);
                }
            }
           
            /* Allocate stack frame for locals */
            gen->in_function = true;
            if (node->body)
            gen_stmt(gen, node->body);
            gen->in_function = false;
            /* A void-returning function leaves rax undefined; zero it so
             * `void f(){} f();` yields 0 (not a stale register/garbage
             * address). Matches gcc's zeroing of a void function's result. */
            if (node->type && node->type->kind == HD_TYPE_VOID)
                emit_byte(gen, 0x31); emit_byte(gen, 0xC0);   /* xor eax, eax */
            emit_epilogue(gen);

            if (gen->elf_link) {
                /* Record this function's offset/size in the shared buffer.
                 * Global patches stay in gen->global_patches with absolute
                 * positions (no rollback), so the emitter can patch them
                 * against the final code size. */
                int slot = gen->n_functions;
                if (getenv("HOLYD_TRACE_FN") && !strcmp(node->ident, "f")) fprintf(stderr, "[ELFPATH] registering f (elf), slot=%d\n", slot);
                if (slot < HD_MAX_FUNCTIONS) {
                    strncpy(gen->functions[slot].name, node->ident, HD_MAX_IDENT_LEN - 1);
                    gen->functions[slot].name[HD_MAX_IDENT_LEN - 1] = '\0';
                    gen->functions[slot].code_size = gen->code_size - gen->elf_func_start;
                    gen->functions[slot].n_params = node->n_params;
                    gen->functions[slot].ret_type = node->type;
                    gen->functions[slot].param_defaults = (HDASTNode **)node->param_defaults; /* borrowed; for default-arg padding */
                    gen->elf_func_offsets[slot] = gen->elf_func_start;
                    if (gen->elf_n_funcs < slot + 1) gen->elf_n_funcs = slot + 1;
                    gen->n_functions = slot + 1;
                }
                gen->symbols = saved_symbols;
                break;
            }

            /* Allocate executable memory for this function */
            if (gen->code_size > 0 && gen->n_functions < HD_MAX_FUNCTIONS) {
            void *exec = jit_alloc_exec(gen->code_size);
            if (exec) {
            memcpy(exec, gen->code, gen->code_size);
                    /* Patch self-recursive calls: each placeholder was a
                     * `call rel32` inside this body. After copy, the call's
                     * target is exec+0 (the function's own start). disp32 is
                     * relative to the instruction AFTER the call, so
                     *   disp32 = -((size_t)patch_pos + 5)
                     * (5 = len of E8 + disp32). Patch into the exec copy. */
                    for (int si = 0; si < gen->n_self_call_patches; si++) {
                        size_t pos = gen->self_call_patches[si];
                        uint8_t *p = (uint8_t*)exec + pos;
                        if (pos + 5 <= gen->code_size) {
                            int32_t disp = (int32_t)(-(int32_t)(pos + 5));
                            p[0] = 0xE8;                      /* call rel32 */
                            memcpy(&p[1], &disp, sizeof(disp));
                        }
                    }
                    if (getenv("HOLYD_TRACE_FN") && !strcmp(node->ident, "f")) fprintf(stderr, "[NONELEF] registering f, code_size=%zu\n", gen->code_size);
                    /* Save function body code size BEFORE restoring main code buffer */
                    size_t func_body_size = gen->code_size;
                    /* Restore main code buffer */
                    gen->code = saved_code;
                    gen->code_size = saved_code_size;
                    gen->code_cap = saved_code_cap;
                    gen->symbols = saved_symbols;
                    gen->n_functions = saved_n_functions;
                    memcpy(gen->functions, saved_functions, sizeof(HDFunction) * HD_MAX_FUNCTIONS);
                  
                    /* Fill the pre-registered placeholder for this name in
                     * place instead of appending a duplicate. hd_compile_func
                     * registers every function name up-front (so calls can be
                     * resolved by name), and appending a second entry with the
                     * same name left two candidates -- which crashed the
                     * compiler inside the C runtime for any 3-function source
                     * with a non-trivial middle body. */
                    int slot = -1;
                    for (int e = 0; e < gen->n_functions; e++) {
                        /* Match by name even if the slot holds a prototype stub
                         * (func_ptr != NULL), so the definition overwrites the
                         * stub slot instead of appending a duplicate. */
                        if (strcmp(gen->functions[e].name, node->ident) == 0) {
                            slot = e;
                            break;
                        }
                    }
                    bool append_slot = (slot < 0);
                    if (append_slot) {
                        if (gen->n_functions >= HD_MAX_FUNCTIONS) break;
                        slot = gen->n_functions;
                        strncpy(gen->functions[slot].name, node->ident, HD_MAX_IDENT_LEN - 1);
                        gen->functions[slot].name[HD_MAX_IDENT_LEN - 1] = '\0';
                    }
                    gen->functions[slot].func_ptr = exec;
                    gen->functions[slot].code_size = func_body_size;
                    gen->functions[slot].n_params = node->n_params;
                    gen->functions[slot].ret_type = node->type;
                    gen->functions[slot].param_defaults = (HDASTNode **)node->param_defaults; /* borrowed; for default-arg padding */
                    /* Capture this function's global RIP fixups AFTER the
                     * restore (the memcpy above reset the array). The body
                     * was compiled into a fresh code buffer starting at 0, so
                     * patches recorded since this function began have
                     * code_patch_pos relative to the function's own code. */
                    {
                        int fn_gp = 0;
                        for (int gp = saved_n_global_patches;
                             gp < gen->n_global_patches && fn_gp < 128; gp++) {
                            gen->functions[slot].global_patches[fn_gp].code_patch_pos =
                                gen->global_patches[gp].code_patch_pos;
                            gen->functions[slot].global_patches[fn_gp].global_offset =
                                gen->global_patches[gp].global_offset;
                            fn_gp++;
                        }
                        gen->functions[slot].n_global_patches = fn_gp;
                    }
                    /* Roll back gen->n_global_patches to BEFORE this body so
                     * the function's patches (whose positions are relative to
                     * the function's OWN buffer) never leak into the main-code
                     * patch loop. */
                    gen->n_global_patches = saved_n_global_patches;
                    /* Calls this body made to functions compiled later have
                     * imm64 offsets relative to THIS body's buffer; record
                     * which function owns them so the resolver can find the
                     * exec copy. */
                    for (int fi = fwd_before; fi < gen->n_fwd_calls; fi++)
                        gen->fwd_calls[fi].owner = slot;
                    if (append_slot) gen->n_functions++;
                } else {
                    /* Restore on failure */
                    free(gen->code);
                    gen->code = saved_code;
                    gen->code_size = saved_code_size;
                    gen->code_cap = saved_code_cap;
                    gen->symbols = saved_symbols;
                    gen->n_global_patches = saved_n_global_patches;
                }
            }
            break;

        /* switch(expr){ case V: ... default: ... }
         *   eval expr -> rax
         *   push rax                    ; [rsp] = switch value
         *   ; dispatch chain — one per case:
         *   ;   eval case value -> rax
         *   ;   mov rdi, [rsp]          ; rdi = switch value
         *   ;   cmp rdi, rax            ; equality (order irrelevant)
         *   ;   je case_body_i          ; (patched to inline body)
         *   ; (no match)
         *   ;   jmp default_body  (or end if no default)
         *   case_body_0: ... (contiguous, fallthrough naturally)
         *   case_body_1: ...
         *   default_body: ...
         *   end: add rsp, 8             ; pop switch value
         * Break inside a case jumps to end (via break_patches at this depth).
         */
        case HD_AST_SWITCH: {
            int depth = gen->loop_depth;
            gen->loop_depth++;
            gen->n_break_patches[depth] = 0;
            gen->n_continue_patches[depth] = 0;

            gen_expr(gen, node->cond);      /* rax = switch value */
            emit_push_rax(gen);             /* [rsp] = switch value */

            HDASTNode *body = node->body;   /* block of CASE nodes */
            int n_cases = body ? body->n_stmts : 0;
            size_t je_patches[64];
            int n_je = 0;

            /* Dispatch chain — one compare+je per case. Keep the switch
             * value on [rsp] (the push above). Per case:
             *   gen case value -> rax; mov rdi, rax; mov rax,[rsp]; cmp rdi,rax
             * The case value may be a full expression (clobbers rax), so we
             * move it to rdi BEFORE reloading the switch value into rax. */
            /* `case LO...HI:` (HolyC range case) dispatches to `value in
             * [LO,HI]` instead of equality: skip when below LO or above HI,
             * else jump to the body. The hit jump goes into the same patch
             * array as the equality jumps; disp_is_jmp says which kind each
             * slot is so the patch pass can tell (both are rel32 to the body). */
            int disp_is_jmp[64];
            for (int i = 0; i < n_cases; i++) {
                HDASTNode *c = body->stmts[i];
                if (c->kind == HD_AST_CASE && c->cond) {
                    if (c->case_hi) {
                        size_t skips[2]; int ns = 0;
                        gen_expr(gen, c->cond);      /* rax = LO */
                        emit_mov_rdi_rax(gen);
                        emit_mov_rax_mem_rsp(gen);
                        emit_cmp_rax_rdi(gen);
                        if (ns < 2) skips[ns++] = emit_jcc_placeholder(gen, CC_L);
                        gen_expr(gen, c->case_hi);   /* rax = HI */
                        emit_mov_rdi_rax(gen);
                        emit_mov_rax_mem_rsp(gen);
                        emit_cmp_rax_rdi(gen);
                        if (ns < 2) skips[ns++] = emit_jcc_placeholder(gen, CC_NLE);
                        size_t hit = emit_jmp_placeholder(gen);
                        for (int k = 0; k < ns; k++) patch_rel32(gen, skips[k], gen->code_size);
                        if (n_je < 64) { disp_is_jmp[n_je] = 1; je_patches[n_je++] = hit; }
                    } else {
                        gen_expr(gen, c->cond);     /* rax = case value */
                        emit_mov_rdi_rax(gen);      /* rdi = case value */
                        emit_mov_rax_mem_rsp(gen);  /* rax = switch value */
                        emit_cmp_rax_rdi(gen);      /* cmp rdi, rax (equality) */
                        size_t je = emit_jcc_placeholder(gen, CC_E);
                        if (n_je < 64) { disp_is_jmp[n_je] = 0; je_patches[n_je++] = je; }
                    }
                }
            }

            /* no match: default or end */
            int default_idx = -1;
            for (int i = 0; i < n_cases; i++)
                if (body->stmts[i]->kind == HD_AST_CASE && !body->stmts[i]->cond)
                    default_idx = i;
            size_t default_jmp = emit_jmp_placeholder(gen);  /* jmp default/end */

            /* Pass 2: emit each case body inline (contiguous). Record the
             * body start so the dispatch je can target it. */
            size_t body_start[64];
            for (int i = 0; i < n_cases; i++) {
                body_start[i] = gen->code_size;
                HDASTNode *c = body->stmts[i];
                if (c->body)
                    for (int s = 0; s < c->body->n_stmts; s++)
                        gen_stmt(gen, c->body->stmts[s]);
            }

            size_t switch_end = gen->code_size;
            emit_add_rsp_8(gen);            /* pop switch value */
            switch_end = gen->code_size;    /* break targets AFTER the pop so
                                             * every exit path balances rsp */

            /* patch je targets */
            int j = 0;
            for (int i = 0; i < n_cases; i++)
                if (body->stmts[i]->kind == HD_AST_CASE && body->stmts[i]->cond) {
                    if (j < n_je) patch_rel32(gen, je_patches[j], body_start[i]);
                    j++;
                }
            /* patch the no-match jmp -> default body or end */
            patch_rel32(gen, default_jmp,
                        (default_idx >= 0) ? body_start[default_idx] : switch_end);
            /* patch breaks to switch_end */
            for (int i = 0; i < gen->n_break_patches[depth]; i++)
                patch_rel32(gen, gen->break_patches[depth][i], switch_end);
            gen->loop_depth--;
            break;
        }

        case HD_AST_CASE:
            /* CASE nodes are only handled inside SWITCH; a stray one emits
             * nothing (its body is emitted by the switch pass). */
            break;

        case HD_AST_GOTO:
            /* goto label; — emit a jmp placeholder. If the label was ALREADY
             * placed (backward goto) patch it now; else record it for the
             * forward patch when the label is placed. */
            if (gen->n_labels < 128 && gen->n_label_patches < 512) {
                int idx = -1;
                for (int i = 0; i < gen->n_labels; i++)
                    if (strcmp(gen->labels[i].name, node->ident) == 0) { idx = i; break; }
                if (idx < 0) {
                    idx = gen->n_labels++;
                    strncpy(gen->labels[idx].name, node->ident, HD_MAX_IDENT_LEN - 1);
                    gen->labels[idx].offset = -1;   /* unknown yet */
                }
                size_t patch = emit_jmp_placeholder(gen);
                if (gen->labels[idx].offset >= 0)
                    patch_rel32(gen, patch, gen->labels[idx].offset);
                else {
                    gen->label_patches[gen->n_label_patches].patch_pos = patch;
                    gen->label_patches[gen->n_label_patches].label_idx = idx;
                    gen->n_label_patches++;
                }
            }
            break;

        case HD_AST_LABEL:
            /* label: — record current code position; patch any pending
             * forward gotos that target this label. */
            if (gen->n_labels < 128) {
                int idx = -1;
                for (int i = 0; i < gen->n_labels; i++)
                    if (strcmp(gen->labels[i].name, node->ident) == 0) { idx = i; break; }
                if (idx < 0) {
                    idx = gen->n_labels++;
                    strncpy(gen->labels[idx].name, node->ident, HD_MAX_IDENT_LEN - 1);
                }
                gen->labels[idx].offset = (int)gen->code_size;
                /* patch any pending forward gotos */
                for (int i = 0; i < gen->n_label_patches; i++)
                    if (gen->label_patches[i].label_idx == idx)
                        patch_rel32(gen, gen->label_patches[i].patch_pos,
                                    gen->labels[idx].offset);
            }
            /* The parser attaches the labelled statement to the LABEL node
             * (hd_parse.c: n->body = parse_stmt()). Record the position first,
             * then emit the body so `goto` lands on the real instruction.
             * Dropping the body left `goto` jumping into nothing: the
             * "goto loop" probe spun forever and "goto forward" returned the
             * wrong value. The MIR interpreter already emitted n->body. */
            if (node->body) gen_stmt(gen, node->body);
            break;

        case HD_AST_BREAK:
            /* Emit jump to loop end - will be patched when loop ends */
            if (gen->loop_depth > 0 && gen->loop_depth <= 10) {
                int depth = gen->loop_depth - 1;
                if (gen->n_break_patches[depth] < 16) {
                    size_t patch = emit_jmp_placeholder(gen);
                    gen->break_patches[depth][gen->n_break_patches[depth]++] = patch;
                }
            }
            break;

        case HD_AST_CONTINUE:
            /* Emit jump to loop continue/condition - will be patched when loop ends */
            if (gen->loop_depth > 0 && gen->loop_depth <= 10) {
                int depth = gen->loop_depth - 1;
                if (gen->n_continue_patches[depth] < 16) {
                    size_t patch = emit_jmp_placeholder(gen);
                    gen->continue_patches[depth][gen->n_continue_patches[depth]++] = patch;
                }
            }
            break;

        default:
            /* Try as expression */
            return gen_expr(gen, node);
    }

    return 0;
}