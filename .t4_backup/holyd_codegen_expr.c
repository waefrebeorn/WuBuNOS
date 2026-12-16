/*
 * holyd_codegen_expr.c  --  HolyD Code Generator: Expression Generation
 * Generates x86-64 machine code for HolyD AST expressions.
 */

#include "holyd_codegen_internal.h"
#include <stdnoreturn.h>

/* Trap for an unresolved function call. The JIT emits a call to this (instead
 * of a raw `call 0`) when it cannot resolve an identifier to an internal
 * function or a registered extern. It never returns; it aborts with a clear
 * message so a missing HolyD builtin fails loudly instead of SIGSEGV-ing on a
 * null function pointer. Declared here so both call sites can reference it. */
_Noreturn void hd_trap_unresolved_call(const char *name);

_Noreturn void hd_trap_unresolved_call(const char *name) {
    fprintf(stderr, "holyd: trap: call to '%s' with no matching "
            "extern registered (crash avoided)\n",
            name ? : "<null>");
    fflush(stderr);
    abort();
}

/* -- Global (data-section) variable access helpers ---------------- */
/* A module-level var_decl lives in the data section (see VAR_DECL in
 * holyd_codegen_stmt.c). Its symbol offset is negative; the magnitude is the
 * byte offset into the data section (global_offset). We access it RIP-relative
 * and leave a patch point so the loader can relocate disp32 to
 * exec + code_size + global_offset. The load/store instructions are
 *   48 8B 05 disp32   (mov rax, [rip+disp32])
 *   48 89 05 disp32   (mov [rip+disp32], rax)
 * (7 bytes each; the disp32 starts at code_size + 3). The loader computes
 *   disp32 = code_size + global_offset - (code_patch_pos + 4)
 * where code_patch_pos is the disp32 start, i.e. code_size + 3, so the
 * effective -4 cancels the 7-byte instruction length to give a -7 RIP
 * adjustment — matching holyd's patch loop. */

void emit_global_load_rax(HDGen *gen, size_t global_offset) {
    if (gen->hedge_loads)
        emit_prefetch_rip(gen, global_offset);
    size_t patch_pos = gen->code_size + 3;   /* disp32 start */
    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x05);
    emit_dword(gen, 0);                       /* placeholder disp32 */
    if (gen->n_global_patches < 128) {
        gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
        gen->global_patches[gen->n_global_patches].global_offset = global_offset;
        gen->n_global_patches++;
    }
}

void emit_global_store_rax(HDGen *gen, size_t global_offset) {
    size_t patch_pos = gen->code_size + 3;   /* disp32 start */
    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x05);
    emit_dword(gen, 0);                       /* placeholder disp32 */
    if (gen->n_global_patches < 128) {
        gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
        gen->global_patches[gen->n_global_patches].global_offset = global_offset;
        gen->n_global_patches++;
    }
}

/* ---- shared variable load/store for ASSIGN + compound-assigns ----
 * A variable's symbol-table `stack_offset` is either POSITIVE (a stack
 * local inside a function body) or NON-POSITIVE (a module-level global
 * in the data section; `off < 0` means `global_offset = -off - 1`). The
 * IDENT-load / Inc/Dec / &x paths already dispatch on `off < 0` to the
 * RIP-relative emitters; ASSIGN and every compound-assign used to emit
 * `mov [rbp-off]` unconditionally — writing to a garbage high stack slot
 * for globals → heap corruption + SIGSEGV in hd_eval's free(). */

/* resolve a named variable: returns 1 if found, sets off (stack) or
 * *is_global (with global_offset = -off). Creates an implicit local on
 * first assignment if absent. Optionally returns the declared HDType
 * (populated from the VAR_DECL; NULL for implicit locals). */
int resolve_var(HDGen *gen, const char *name, int *off, int *is_global)
{
    for (int i = 0; i < gen->symbols.n_locals; i++) {
        if (strcmp(gen->symbols.locals[i].name, name) == 0) {
            *off = gen->symbols.locals[i].stack_offset;
            *is_global = (*off < 0);
            return 1;
        }
    }
    /* implicit declaration on first assignment → a new stack local */
    *off = gen->symbols.stack_size + 8;
    gen->symbols.stack_size += 8;
    *is_global = 0;
    if (gen->symbols.n_locals < HD_MAX_LOCALS) {
        strncpy(gen->symbols.locals[gen->symbols.n_locals].name,
                name, HD_MAX_IDENT_LEN - 1);
        gen->symbols.locals[gen->symbols.n_locals].stack_offset = *off;
        gen->symbols.locals[gen->symbols.n_locals].type = NULL;
        gen->symbols.n_locals++;
    }
    return 1;
}

/* resolve a variable's declared HDType (or NULL if implicit/untyped).
 * Used to decide array/struct base decay in lvalue/read codegen. */
static HDType *resolve_var_type(HDGen *gen, const char *name)
{
    for (int i = 0; i < gen->symbols.n_locals; i++) {
        if (strcmp(gen->symbols.locals[i].name, name) == 0)
            return gen->symbols.locals[i].type;
    }
    return NULL;
}

/* static type of an expression node: IDENT → symbol-table type; MEMBER →
 * the member's declared type; ARROW → pointee member type; INDEX → element
 * type; DEREF → pointee type. Used so nested access like q.p.x can resolve
 * x's offset inside struct P (the parser doesn't attach types to nodes). */
HDType *expr_static_type(HDGen *gen, const HDASTNode *node)
{
    if (!node) return NULL;
    switch (node->kind) {
        case HD_AST_IDENT:
            return resolve_var_type(gen, node->ident);
        case HD_AST_MEMBER: {
            HDType *bt = expr_static_type(gen, node->left);
            if (bt && (bt->kind == HD_TYPE_STRUCT || bt->kind == HD_TYPE_UNION)) {
                for (int i = 0; i < bt->n_members; i++)
                    if (strcmp(bt->members[i].name, node->ident) == 0)
                        return bt->members[i].type;
            }
            return NULL;
        }
        case HD_AST_ARROW: {
            HDType *bt = expr_static_type(gen, node->left);
            if (bt && bt->kind == HD_TYPE_PTR && bt->base &&
                (bt->base->kind == HD_TYPE_STRUCT || bt->base->kind == HD_TYPE_UNION)) {
                for (int i = 0; i < bt->base->n_members; i++)
                    if (strcmp(bt->base->members[i].name, node->ident) == 0)
                        return bt->base->members[i].type;
            }
            return NULL;
        }
        case HD_AST_INDEX: {
            HDType *bt = expr_static_type(gen, node->left);
            if (bt && (bt->kind == HD_TYPE_ARRAY || bt->kind == HD_TYPE_PTR) && bt->base)
                return bt->base;
            return NULL;
        }
        case HD_AST_DEREF: {
            HDType *bt = expr_static_type(gen, node->child);
            if (bt && bt->kind == HD_TYPE_PTR && bt->base) return bt->base;
            return NULL;
        }
        case HD_AST_ADD:
        case HD_AST_SUB: {
            /* Pointer arithmetic keeps the pointee type: *(x+1) on int x[]
             * must load 4 bytes, not 8. If either operand is a pointer or
             * an array (decayed), the result type is that pointer. */
            HDType *l = expr_static_type(gen, node->left);
            HDType *r = expr_static_type(gen, node->right);
            if (l && (l->kind == HD_TYPE_PTR || l->kind == HD_TYPE_ARRAY) && l->base)
                return l;
            if (r && (r->kind == HD_TYPE_PTR || r->kind == HD_TYPE_ARRAY) && r->base)
                return r;
            return NULL;
        }
        case HD_AST_FUNC_CALL: {
            /* Static type of a call = the callee's declared return type.
             * Look up the named function in the function table. This is what
             * lets `f().a` (member access on a struct-return call) resolve
             * the member's offset: expr_static_type(f().a) → int, but more
             * importantly the MEMBER codegen needs f's struct ret_type to
             * walk the base. */
            if (node->callee && node->callee->kind == HD_AST_IDENT) {
                for (int i = 0; i < gen->n_functions; i++)
                    if (strcmp(gen->functions[i].name, node->callee->ident) == 0)
                        return gen->functions[i].ret_type;
            }
            return NULL;
        }
        default:
            return NULL;
    }
}

/* load `rax = var` — RIP-relative for globals, [rbp-off] for locals */
static void emit_var_load(HDGen *gen, int off, int is_global)
{
    if (is_global) {
        emit_global_load_rax(gen, (size_t)(-off - 1));
    } else {
        if (gen->hedge_loads)
            emit_prefetch_rbp(gen, off);
        emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x85);
        emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
    }
}

/* store `rax -> var` — RIP-relative for globals, [rbp-off] for locals */
static void emit_var_store(HDGen *gen, int off, int is_global)
{
    if (is_global) {
        emit_global_store_rax(gen, (size_t)(-off - 1));
    } else {
        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
        emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
    }
}

/* ---- sized load/store for member/element access -------------------
 * A struct member or array element of a narrower type must be loaded/stored
 * with its OWN width, not a full 8-byte qword. `struct{int x;int y;}; s.x`
 * reads `mov eax,[&s+0]` (4 bytes, zero-extended) so it doesn't pull in the
 * adjacent `y`; writing must match. The INDEX path already sizes by element
 * width; MEMBER/ARROW did not (the 8-byte qword load of s.x returned
 * 22<<32|20, i.e. both x and y packed). */

/* value is in rdi, address in rax. size is the element/member byte width. */
static void emit_sized_store_rax_rdi(HDGen *gen, int size)
{
    if (size <= 1) {
        /* mov byte [rax], dil : 40 88 38 */
        emit_byte(gen, 0x40); emit_byte(gen, 0x88); emit_byte(gen, 0x38);
    } else if (size == 2) {
        /* mov word [rax], di : 66 89 38 */
        emit_byte(gen, 0x66); emit_byte(gen, 0x89); emit_byte(gen, 0x38);
    } else if (size == 4) {
        /* mov dword [rax], edi : 89 38 */
        emit_byte(gen, 0x89); emit_byte(gen, 0x38);
    } else {
        /* mov qword [rax], rdi : 48 89 38 */
        emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x38);
    }
}

/* load [rax+off] into rax, zero-extending to the element's width. */
static void emit_sized_load_rax_off(HDGen *gen, int off, int size)
{
    if (gen->hedge_loads)
        emit_prefetch_rax_off(gen, off);
    if (size <= 1) {
        /* movzx rax, byte [rax+disp32] : 48 0F B6 80 */
        emit_byte(gen, 0x48); emit_byte(gen, 0x0F); emit_byte(gen, 0xB6); emit_byte(gen, 0x80);
        emit_dword(gen, (uint32_t)off);
    } else if (size == 2) {
        /* movzx rax, word [rax+disp32] : 48 0F B7 80 */
        emit_byte(gen, 0x48); emit_byte(gen, 0x0F); emit_byte(gen, 0xB7); emit_byte(gen, 0x80);
        emit_dword(gen, (uint32_t)off);
    } else if (size == 4) {
        /* mov eax, dword [rax+disp32] : 8B 80 */
        emit_byte(gen, 0x8B); emit_byte(gen, 0x80);
        emit_dword(gen, (uint32_t)off);
    } else {
        /* mov rax, qword [rax+disp32] : 48 8B 80 */
        emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x80);
        emit_dword(gen, (uint32_t)off);
    }
}

/* emit_lvalue_addr: compute the ADDRESS of an lvalue (in rax). Supports
 * IDENT (lea stack-local / RIP-relative global), INDEX (base + idx*scale),
 * MEMBER (.field, struct value), ARROW (->field, struct pointer), and
 * DEREF (*ptr). Used by ASSIGN/compound-assign to store through a
 * non-trivial target — previously only IDENT targets were assignable, so
 * `x[0]=42`, `s.a=42`, `*p=42` were silently dropped (returned 0). */
static int emit_lvalue_addr(HDGen *gen, const HDASTNode *node);
void emit_base_addr(HDGen *gen, const HDASTNode *node);

/* element size for pointer arithmetic: given a pointer/array-typed operand,
 * return sizeof(elem) (1 if not a pointer/array or unknown). */
static int pointer_elem_scale(HDGen *gen, const HDASTNode *node)
{
    if (!node) return 1;
    HDType *t = node->type;
    if (!t && node->kind == HD_AST_IDENT)
        t = resolve_var_type(gen, node->ident);
    if (t) {
        if (t->kind == HD_TYPE_PTR && t->base) {
            size_t sz = hd_type_size(t->base);
            return (sz > 1) ? (int)sz : 1;
        }
        if (t->kind == HD_TYPE_ARRAY && t->base) {
            size_t sz = hd_type_size(t->base);
            return (sz > 1) ? (int)sz : 1;
        }
    }
    return 1;
}

/* scale rdi by `mul` (multiply in place): used to scale a pointer
 * index before adding/subtracting. */
static void scale_rdi(HDGen *gen, int mul)
{
    /* imul rdi, rdi, imm8: 48 6B FF imm8  (works for 2/4/8) */
    emit_byte(gen, 0x48); emit_byte(gen, 0x6B); emit_byte(gen, 0xFF);
    emit_byte(gen, (uint8_t)mul);
}

/* rax += psz (pointer ++) or rax -= psz (pointer --). inc=1 adds,
 * inc=0 subtracts. Uses `48 83 C0/` imm8 — 64-bit so a pointer's high
 * bits survive (the 32-bit `83 C0` form would zero them). */
static void emit_incdec_rax(HDGen *gen, int psz, int inc)
{
    emit_byte(gen, 0x48); emit_byte(gen, 0x83);
    emit_byte(gen, inc ? 0xC0 : 0xE8);   /* add rax,imm8 / sub rax,imm8 */
    emit_byte(gen, (uint8_t)psz);
}

static int emit_lvalue_addr(HDGen *gen, const HDASTNode *node)
{
    switch (node->kind) {
        case HD_AST_IDENT: {
            int off = 0, is_global = 0;
            resolve_var(gen, node->ident, &off, &is_global);
            if (is_global) {
                size_t go = (size_t)(-off - 1);
                /* Load VALUE from global: mov rax, [rip+disp32] */
                size_t patch_pos = gen->code_size + 3;
                emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x05);
                emit_dword(gen, 0);
                if (gen->n_global_patches < 128) {
                    gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
                    gen->global_patches[gen->n_global_patches].global_offset = go;
                    gen->n_global_patches++;
                }
            } else {
                /* lea rax, [rbp - off] */
                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
            }
            return 1;
        }
        case HD_AST_INDEX: {
            /* address = base + idx * scale; base is the array's ADDRESS
             * (a struct/array ident must decay to &x, not its value). */
            int scale = 1;
            HDType *bt = node->left->type;
            if (!bt)
                bt = expr_static_type(gen, node->left);
            if (bt) {
                if (bt->kind == HD_TYPE_PTR && bt->base)
                    scale = (hd_type_size(bt->base) > 1) ? (int)hd_type_size(bt->base) : 1;
                else if (bt->kind == HD_TYPE_ARRAY && bt->base)
                    scale = (hd_type_size(bt->base) > 1) ? (int)hd_type_size(bt->base) : 1;
            }
            emit_base_addr(gen, node->left); /* rax = &base (or ptr value) */
            emit_mov_rdi_rax(gen);           /* rdi = base address */
            gen_expr(gen, node->right);      /* rax = idx */
            if (scale == 8) emit_byte(gen, 0x48), emit_byte(gen, 0xC1), emit_byte(gen, 0xE0), emit_byte(gen, 0x03);
            else if (scale == 4) emit_byte(gen, 0x48), emit_byte(gen, 0xC1), emit_byte(gen, 0xE0), emit_byte(gen, 0x02);
            else if (scale == 2) emit_byte(gen, 0x48), emit_byte(gen, 0xC1), emit_byte(gen, 0xE0), emit_byte(gen, 0x01);
            /* rax = base + idx*scale: add rax, rdi */
            emit_byte(gen, 0x48); emit_byte(gen, 0x01); emit_byte(gen, 0xF8);
            return 1;
        }
        case HD_AST_DEREF: {
            gen_expr(gen, node->child);      /* rax = pointer (the address) */
            return 1;
        }
        case HD_AST_MEMBER:
        case HD_AST_ARROW: {
            /* evaluate base: for a struct-VALUE ident (s.a) we need &s,
             * for a struct-POINTER (p->a) we need the pointer's value. */
            emit_base_addr(gen, node->left);
            int off = 0;
            HDType *btype = node->left->type;
            if (!btype && node->left->kind == HD_AST_IDENT)
                btype = resolve_var_type(gen, node->left->ident);
            const HDType *st = (node->kind == HD_AST_ARROW && btype &&
                                btype->kind == HD_TYPE_PTR && btype->base)
                                    ? btype->base : btype;
            if (st && (st->kind == HD_TYPE_STRUCT || st->kind == HD_TYPE_UNION)) {
                for (int i = 0; i < st->n_members; i++) {
                    if (strcmp(st->members[i].name, node->ident) == 0) { off = (int)st->members[i].offset; break; }
                }
            }
            if (off != 0) {
                /* add rax, imm32 — offset is in cells, convert to bytes */
                emit_byte(gen, 0x48); emit_byte(gen, 0x05);
                emit_dword(gen, (uint32_t)(off * 8));
            }
            return 1;
        }
        default:
            return 0;
    }
}

/* emit_base_addr: emit the ADDRESS of a base expression into rax.
 * For a struct/array IDENT this is its location (&s, &x); for a pointer
 * IDENT it's the pointer's value (which IS the address). Generic
 * expressions are evaluated normally. Used by INDEX/MEMBER/ARROW so the
 * base decays to an address instead of loading the struct's value. */
void emit_base_addr(HDGen *gen, const HDASTNode *node)
{
    if (!node) { emit_mov_rax_imm64(gen, 0); return; }
    if (node->kind == HD_AST_IDENT) {
        /* resolve the declared type from the symbol table — the parser
         * doesn't attach a type to IDENT nodes, so fall back to the
         * symbol's recorded VAR_DECL type. */
        HDType *t = node->type;
        if (!t) t = resolve_var_type(gen, node->ident);
        bool is_container = (t && (t->kind == HD_TYPE_STRUCT ||
                                   t->kind == HD_TYPE_ARRAY ||
                                   t->kind == HD_TYPE_UNION));
        if (is_container) {
            /* &ident via lea */
            int off = 0, is_global = 0;
            resolve_var(gen, node->ident, &off, &is_global);
            if (is_global) {
                size_t go = (size_t)(-off - 1);
                size_t patch_pos = gen->code_size + 3;
                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x05);
                emit_dword(gen, 0);
                if (gen->n_global_patches < 128) {
                    gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
                    gen->global_patches[gen->n_global_patches].global_offset = go;
                    gen->n_global_patches++;
                }
            } else {
                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
            }
            return;
        }
        gen_expr(gen, node);
        return;
    }
    /* Nested composite lvalue: q.p (member), a[i] (index), *p (deref).
     * What we need depends on the static type:
     *   - pointer type   → LOAD the value (the pointer IS the address we
     *     want). This is the `q.p->a` case where q.p is a `struct P*`
     *     member — its ADDRESS (&q.p) would be wrong, we need q.p's VALUE.
     *   - struct/array/union → the ADDRESS (recurse emit_lvalue_addr).
     * Previously every composite was treated as needing its address, so
     * `q.p->a` (nested pointer member) computed &q.p and dereferenced a
     * garbage address. */
    HDType *nt = expr_static_type(gen, node);
    if (nt && nt->kind == HD_TYPE_PTR) {
        gen_expr(gen, node);   /* load the pointer value */
        return;
    }
    if (emit_lvalue_addr(gen, node))
        return;
    gen_expr(gen, node);
}

/* ====================================================================
 * EXPRESSION GENERATION
 * ==================================================================== */

/* The identifier behind an lvalue, with any HolyC postfix cast peeled off.
 * `dst(I64 *)++` increments dst by sizeof(I64), so the CAST's type must win
 * over the variable's declared type -- dst is a U8* in MiniCompiler.HC, and the
 * cast is what makes the step 8 rather than 1. Returns NULL when the operand is
 * not a plain variable. */
static const char *hd_lvalue_ident(HDASTNode *n, HDType **cast_type) {
    if (cast_type) *cast_type = NULL;
    while (n && n->kind == HD_AST_CAST) {
        if (cast_type && n->type) *cast_type = n->type;
        n = n->child;
    }
    return (n && n->kind == HD_AST_IDENT) ? n->ident : NULL;
}

int gen_expr(HDGen *gen, const HDASTNode *node) {
    if (!node) return 0;

    switch (node->kind) {
        /* Literals → mov rax, imm64 */
        case HD_AST_INT_LIT:
            emit_mov_rax_imm64(gen, node->int_val);
            break;

        case HD_AST_FLOAT_LIT:
            /* For now, store as I64 bit pattern */
            {
                union { double d; int64_t i; } u;
                u.d = node->float_val;
                emit_mov_rax_imm64(gen, u.i);
            }
            break;

        case HD_AST_BOOL_LIT:
            emit_mov_rax_imm64(gen, node->int_val ? 1 : 0);
            break;

        case HD_AST_CHAR_LIT:
            /* Character literal 'c' -> its ASCII value as I64 */
            emit_mov_rax_imm64(gen, (int64_t)(uint8_t)node->str_val[0]);
            break;

        case HD_AST_STRING_LIT:
            /* Store string in data section and emit pointer */
            {
                size_t str_len = strlen(node->str_val);
                size_t str_offset = gen->data_size;
                /* Emit string bytes + null terminator */
                for (size_t i = 0; i < str_len; i++) {
                    emit_data_byte(gen, (uint8_t)node->str_val[i]);
                }
                emit_data_byte(gen, 0); /* null terminator */
                /* Align to 8 bytes */
                while (gen->data_size % 8 != 0) {
                    emit_data_byte(gen, 0);
                }
                /* lea rax, [rip + disp32] patched to .data RVA + str_offset.
                 * (Previously: emit_mov_rax_imm64(gen, gen->data + str_offset) —
                 * an ABSOLUTE HOST pointer that only worked in the live JIT;
                 * across emit->map->run it read garbage. Same fix shape as the
                 * array-to-pointer decay global case below.) */
                size_t s_patch = gen->code_size + 3;
                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x05);
                emit_dword(gen, 0);
                if (gen->n_global_patches < 128) {
                    gen->global_patches[gen->n_global_patches].code_patch_pos = s_patch;
                    gen->global_patches[gen->n_global_patches].global_offset = str_offset;
                    gen->n_global_patches++;
                }
            }
            break;

        /* Identifiers  --  for now, look up in symbol table */
        case HD_AST_IDENT:
            if (gen->symbols.n_locals > 0) {
                /* Look up variable in symbol table */
                bool found = false;
                for (int i = 0; i < gen->symbols.n_locals; i++) {
                    if (strcmp(gen->symbols.locals[i].name, node->ident) == 0) {
                        int off = gen->symbols.locals[i].stack_offset;
                        /* Array-to-pointer decay: an ARRAY variable used in
                         * most expressions yields its ADDRESS (&x[0]), not
                         * its value. This is what makes `x+1` (pointer arith)
                         * and `x` (passed as pointer) work. The `&x` in
                         * emit_lvalue_addr uses lea; here we load address
                         * the same way. */
                        HDType *sym_type = gen->symbols.locals[i].type;
                        bool is_array = (sym_type && sym_type->kind == HD_TYPE_ARRAY);
                        if (is_array) {
                            if (off <= 0) {
                                /* global: lea rax, [rip + disp32] */
                                size_t go = (size_t)(-off - 1);
                                size_t patch_pos = gen->code_size + 3;
                                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x05);
                                emit_dword(gen, 0);
                                if (gen->n_global_patches < 128) {
                                    gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
                                    gen->global_patches[gen->n_global_patches].global_offset = go;
                                    gen->n_global_patches++;
                                }
                            } else {
                                /* lea rax, [rbp - off] */
                                emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                                emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                            }
                            found = true;
                            break;
                        }
                        if (off <= 0) {
                            /* Global variable in data section: symbol stack_offset
                             * is stored as -(global_offset + 1) (see VAR_DECL in
                             * holyd_codegen_stmt.c), so recover the real offset. */
                            int32_t global_off = -off - 1;   /* global_offset */
                            /* RIP after instruction = exec + gen->code_size + 7
                             * Data address = exec + gen->code_size + global_off
                             * disp32 = global_off - 7 (placeholder; will be patched at runtime) */
                            int32_t rip_disp = global_off - 7;
                            if (gen->hedge_loads)
                                emit_prefetch_rip(gen, (size_t)global_off);
                            size_t patch_pos = gen->code_size + 3; /* Position of disp32 in instruction */
                            emit_byte(gen, 0x48); /* REX.W */
                            emit_byte(gen, 0x8B); /* mov rax, r/m64 */
                            emit_byte(gen, 0x05); /* modrm: [rip + disp32] */
                            emit_dword(gen, (uint32_t)rip_disp);
                            
                            /* Store patch info for runtime fixup (same logic as VAR_DECL stores) */
                            if (gen->n_global_patches < 128) {
                                gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
                                gen->global_patches[gen->n_global_patches].global_offset = (size_t)global_off;
                                gen->n_global_patches++;
                            }
                        } else {
                            /* Local variable on stack: mov rax, [rbp - off] with disp32: 48 8B 85 disp32 */
                            if (gen->hedge_loads)
                                emit_prefetch_rbp(gen, off);
                            emit_byte(gen, 0x48); /* REX.W */
                            emit_byte(gen, 0x8B); /* mov rax, r/m64 */
                            emit_byte(gen, 0x85); /* modrm: disp32 with rbp */
                            emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    /* Not a variable but may be a FUNCTION name used as a value
                     * (e.g. `int (*op)(..)=add;` or `int (*fp)(..)=func;`
                     * assigns the function's address, and `op(20,22)` calls
                     * through it). Emit `mov rax, func_addr`. */
                    void *func_addr = NULL;
                    for (int i = 0; i < gen->n_functions; i++) {
                        if (strcmp(gen->functions[i].name, node->ident) == 0) {
                            func_addr = gen->functions[i].func_ptr;
                            break;
                        }
                    }
                    if (func_addr) {
                        emit_mov_rax_imm64(gen, (int64_t)(intptr_t)func_addr);
                    } else if (gen->n_self_call_patches < 32 &&
                               node->ident[0] &&
                               strcmp(node->ident, gen->current_function ? gen->current_function : "") == 0) {
                        /* Self-recursive reference as a value: resolve to the
                         * currently-compiling function's eventual exec address
                         * (patched after the body is copied). */
                        emit_mov_rax_imm64(gen, 0);  /* placeholder, patched by self-call fixup */
                    } else {
                        emit_mov_rax_imm64(gen, 0);
                    }
                }
            } else {
                /* No locals in scope: IDENT may be a function name used as a
                 * value (e.g. `add;` or `op = add;`). Check the function table
                 * before defaulting to 0. */
                void *func_addr = NULL;
                for (int i = 0; i < gen->n_functions; i++) {
                    if (strcmp(gen->functions[i].name, node->ident) == 0) {
                        func_addr = gen->functions[i].func_ptr;
                        break;
                    }
                }
                if (func_addr)
                    emit_mov_rax_imm64(gen, (int64_t)(intptr_t)func_addr);
                else
                    emit_mov_rax_imm64(gen, 0);
            }
            break;

        /* Negation */
        case HD_AST_NEG:
            gen_expr(gen, node->child);
            emit_neg_rax(gen);
            break;

        /* Logical NOT: test rax, rax; setz al; movzx rax, al */
        case HD_AST_NOT:
            gen_expr(gen, node->child);
            emit_test_rax_rax(gen);
            emit_setcc(gen, 0x94); /* sete */
            break;

        /* Bitwise NOT */
        case HD_AST_BITNOT:
            gen_expr(gen, node->child);
            emit_not_rax(gen);
            break;

        /* Pre-increment: ++expr */
        case HD_AST_PRE_INC: {
            HDType *inc_cast = NULL;
            const char *inc_id = hd_lvalue_ident(node->child, &inc_cast);
            if (inc_id) {
                bool found = false;
                int off = 0;
                for (int i = 0; i < gen->symbols.n_locals; i++) {
                    if (strcmp(gen->symbols.locals[i].name, inc_id) == 0) {
                        off = gen->symbols.locals[i].stack_offset;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                    break;
                }
                if (off <= 0) {  /* global in data section */
                    size_t go = (size_t)(-off - 1);
                    emit_global_load_rax(gen, go);   /* rax = *x */
                    /* Pointer ++ scales by element size; scalar adds 1. */
                    HDType *pt = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptr3 = (pt && pt->kind == HD_TYPE_PTR && pt->base);
                    if (is_ptr3)
                        emit_incdec_rax(gen, (int)hd_type_size(pt->base), 1);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC0); } /* inc rax */
                    /* 32-bit overflow truncation -- ints only; a pointer's
                     * high bits must survive (cdqe would zero-extend eax and
                     * destroy the address). */
                    if (!is_ptr3) {
                            emit_byte(gen, 0x48), emit_byte(gen, 0x63), emit_byte(gen, 0xC0);
                        }
                    emit_global_store_rax(gen, go);  /* *x = rax */
                } else {        /* stack local */
                    /* mov rax, [rbp - off] */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    /* Pointer ++ scales by element size; scalar adds 1. */
                    HDType *pt2 = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptr4 = (pt2 && pt2->kind == HD_TYPE_PTR && pt2->base);
                    if (is_ptr4)
                        emit_incdec_rax(gen, (int)hd_type_size(pt2->base), 1);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC0); } /* inc rax */
                    if (!is_ptr4) {
                            emit_byte(gen, 0x48), emit_byte(gen, 0x63), emit_byte(gen, 0xC0);
                        }
                    /* mov [rbp - off], rax */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                }
            } else {
                emit_mov_rax_imm64(gen, 0);
            }
            break;
        }

        /* Pre-decrement: --expr */
        case HD_AST_PRE_DEC: {
            HDType *inc_cast = NULL;
            const char *inc_id = hd_lvalue_ident(node->child, &inc_cast);
            if (inc_id) {
                bool found = false;
                int off = 0;
                for (int i = 0; i < gen->symbols.n_locals; i++) {
                    if (strcmp(gen->symbols.locals[i].name, inc_id) == 0) {
                        off = gen->symbols.locals[i].stack_offset;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                    break;
                }
                if (off <= 0) {  /* global in data section */
                    size_t go = (size_t)(-off - 1);
                    emit_global_load_rax(gen, go);   /* rax = *x */
                    /* Pointer -- scales by element size; scalar subtracts 1. */
                    HDType *pt = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptrd = (pt && pt->kind == HD_TYPE_PTR && pt->base);
                    if (is_ptrd)
                        emit_incdec_rax(gen, (int)hd_type_size(pt->base), 0);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC8); } /* dec rax */
                    if (!is_ptrd) {
                        emit_byte(gen, 0x48), emit_byte(gen, 0x63), emit_byte(gen, 0xC0);
                    }
                    emit_global_store_rax(gen, go);  /* *x = rax */
                } else {        /* stack local */
                    /* mov rax, [rbp - off] */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    /* Pointer -- scales by element size; scalar subtracts 1. */
                    HDType *pt2 = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptrd2 = (pt2 && pt2->kind == HD_TYPE_PTR && pt2->base);
                    if (is_ptrd2)
                        emit_incdec_rax(gen, (int)hd_type_size(pt2->base), 0);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC8); } /* dec rax */
                    if (!is_ptrd2) {
                        emit_byte(gen, 0x48), emit_byte(gen, 0x63), emit_byte(gen, 0xC0);
                    }
                    /* mov [rbp - off], rax */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                }
            } else {
                emit_mov_rax_imm64(gen, 0);
            }
            break;
        }

        /* Post-increment: expr++ */
        case HD_AST_POST_INC: {
            HDType *inc_cast = NULL;
            const char *inc_id = hd_lvalue_ident(node->child, &inc_cast);
            if (inc_id) {
                bool found = false;
                int off = 0;
                for (int i = 0; i < gen->symbols.n_locals; i++) {
                    if (strcmp(gen->symbols.locals[i].name, inc_id) == 0) {
                        off = gen->symbols.locals[i].stack_offset;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                    break;
                }
                if (off <= 0) {  /* global in data section */
                    size_t go = (size_t)(-off - 1);
                    emit_global_load_rax(gen, go);     /* rax = old */
                    emit_mov_rdi_rax(gen);             /* rdi = old */
                    HDType *pt = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptr = (pt && pt->kind == HD_TYPE_PTR && pt->base);
                    if (is_ptr)
                        emit_incdec_rax(gen, (int)hd_type_size(pt->base), 1);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC0); } /* inc rax */
                    if (!is_ptr) {
                            emit_byte(gen, 0x48); emit_byte(gen, 0x63); emit_byte(gen, 0xC0);
                        } /* cdqe: int result only */
                    emit_global_store_rax(gen, go);    /* *x = rax (new) */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF8); /* rax = rdi (old) */
                } else {        /* stack local */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    emit_mov_rdi_rax(gen);
                    HDType *pt2 = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptr2 = (pt2 && pt2->kind == HD_TYPE_PTR && pt2->base);
                    if (is_ptr2)
                        emit_incdec_rax(gen, (int)hd_type_size(pt2->base), 1);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC0); } /* inc rax */
                    if (!is_ptr2) {
                        emit_byte(gen, 0x48); emit_byte(gen, 0x63); emit_byte(gen, 0xC0);
                    } /* cdqe: int result only */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF8);
                }
            } else {
                /* Non-IDENT lvalue: a[i] or *p. */
                emit_base_addr(gen, node->child);   /* rax = &lvalue */
                emit_mov_rdi_rax(gen);              /* rdi = &lvalue */
                /* Determine element size for the load/store */
                int elsz = 8;
                HDType *t = expr_static_type(gen, node->child);
                if (t) elsz = (int)hd_type_size(t);
                if (elsz <= 4) {
                    /* 32-bit load (zero-extends to rax): 8B 07 */
                    emit_byte(gen, 0x8B); emit_byte(gen, 0x07);
                } else {
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x07);
                }
                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC6); /* rsi = rax (old) */
                emit_byte(gen, 0x48); emit_byte(gen, 0xFF); emit_byte(gen, 0xC0); /* inc rax */
                if (elsz <= 4) {
                        emit_byte(gen, 0x48), emit_byte(gen, 0x63), emit_byte(gen, 0xC0); /* cdqe: int only */
                    }
                if (elsz <= 4) {
                    emit_byte(gen, 0x89); emit_byte(gen, 0x07); /* mov [rdi], eax */
                } else {
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x07);
                }
                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF0); /* rax = rsi (old) */
            }
            break;
        }

        /* Post-decrement: expr-- */
        case HD_AST_POST_DEC: {
            HDType *inc_cast = NULL;
            const char *inc_id = hd_lvalue_ident(node->child, &inc_cast);
            if (inc_id) {
                bool found = false;
                int off = 0;
                for (int i = 0; i < gen->symbols.n_locals; i++) {
                    if (strcmp(gen->symbols.locals[i].name, inc_id) == 0) {
                        off = gen->symbols.locals[i].stack_offset;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                    break;
                }
                if (off <= 0) {  /* global in data section */
                    size_t go = (size_t)(-off - 1);
                    emit_global_load_rax(gen, go);     /* rax = old */
                    emit_mov_rdi_rax(gen);             /* rdi = old */
                    /* Pointer -- scales by element size; scalar subtracts 1. */
                    HDType *pt = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptr5 = (pt && pt->kind == HD_TYPE_PTR && pt->base);
                    if (is_ptr5)
                        emit_incdec_rax(gen, (int)hd_type_size(pt->base), 0);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC8); } /* dec rax */
                    /* 32-bit overflow truncation -- ints only; cdqe would
                     * destroy a pointer's high bits. */
                    if (!is_ptr5) {
                        emit_byte(gen, 0x48); emit_byte(gen, 0x63); emit_byte(gen, 0xC0);
                    }
                    emit_global_store_rax(gen, go);    /* *x = rax (new) */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF8); /* rax = rdi (old) */
                } else {        /* stack local */
                    /* mov rax, [rbp - off] (return old value) */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    /* mov rdi, rax (save old value) */
                    emit_mov_rdi_rax(gen);
                    /* Pointer -- scales by element size; scalar subtracts 1. */
                    HDType *pt2 = (inc_cast ? inc_cast : resolve_var_type(gen, inc_id));
                    bool is_ptr6 = (pt2 && pt2->kind == HD_TYPE_PTR && pt2->base);
                    if (is_ptr6)
                        emit_incdec_rax(gen, (int)hd_type_size(pt2->base), 0);
                    else { emit_byte(gen, 0x48), emit_byte(gen, 0xFF), emit_byte(gen, 0xC8); } /* dec rax */
                    if (!is_ptr6) {
                        emit_byte(gen, 0x48); emit_byte(gen, 0x63); emit_byte(gen, 0xC0);
                    }
                    /* mov [rbp - off], rax (store new value) */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                    /* mov rax, rdi (return old value) */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF8);
                }
            } else {
                /* Non-IDENT lvalue: a[i] or *p. */
                emit_base_addr(gen, node->child);   /* rax = &lvalue */
                emit_mov_rdi_rax(gen);              /* rdi = &lvalue */
                int elsz = 8;
                HDType *t = expr_static_type(gen, node->child);
                if (t) elsz = (int)hd_type_size(t);
                if (elsz <= 4) {
                    emit_byte(gen, 0x8B); emit_byte(gen, 0x07);
                } else {
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x07);
                }
                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC6); /* rsi = rax (old) */
                emit_byte(gen, 0x48); emit_byte(gen, 0xFF); emit_byte(gen, 0xC8); /* dec rax */
                if (elsz <= 4) {
                        emit_byte(gen, 0x48), emit_byte(gen, 0x63), emit_byte(gen, 0xC0); /* cdqe: int only */
                    }
                if (elsz <= 4) {
                    emit_byte(gen, 0x89); emit_byte(gen, 0x07);
                } else {
                    emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0x07);
                }
                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF0); /* rax = rsi (old) */
            }
            break;
        }

        /* Dereference: *expr */
        case HD_AST_DEREF: {
            gen_expr(gen, node->child);
            /* rax now contains pointer value. Load sized by the pointee type:
             * `int* p; *p` loads 4 bytes (dword), `long long*` loads 8, etc.
             * expr_static_type(DEREF) returns the pointee type. A byte-sized
             * load uses movzx so the upper bits are zero (movzx rax,byte). */
            HDType *pt_ = expr_static_type(gen, node->child);
            /* Pointee size: for a pointer OR an array-decayed expression,
             * load sized by the base element type. */
            size_t elsz = (pt_ && (pt_->kind == HD_TYPE_PTR ||
                                   pt_->kind == HD_TYPE_ARRAY) && pt_->base)
                              ? hd_type_size(pt_->base) : 8;
            if (gen->hedge_loads)
                emit_prefetch_rax(gen);
            if (elsz == 4) {
                emit_byte(gen, 0x8B); emit_byte(gen, 0x00);   /* mov eax,[rax] (zero-extends) */
            } else if (elsz == 2) {
                emit_byte(gen, 0x0F); emit_byte(gen, 0xB7); emit_byte(gen, 0x00); /* movzx eax, word [rax] */
            } else if (elsz == 1) {
                emit_byte(gen, 0x0F); emit_byte(gen, 0xB6); emit_byte(gen, 0x00); /* movzx eax, byte [rax] */
            } else {
                emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x00); /* mov rax, [rax] */
            }
            break;
        }

        /* Address-of: &expr */
        case HD_AST_ADDR: {
            HDType *inc_cast = NULL;
            const char *inc_id = hd_lvalue_ident(node->child, &inc_cast);
            if (inc_id) {
                bool found = false;
                int off = 0;
                for (int i = 0; i < gen->symbols.n_locals; i++) {
                    if (strcmp(gen->symbols.locals[i].name, inc_id) == 0) {
                        off = gen->symbols.locals[i].stack_offset;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                    break;
                }
                if (off <= 0) {  /* global: load its runtime address via RIP-relative lea */
                    size_t go = (size_t)(-off - 1);
                    size_t patch_pos = gen->code_size + 3;   /* disp32 start */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x05);
                    emit_dword(gen, 0);                       /* placeholder disp32 */
                    if (gen->n_global_patches < 128) {
                        gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
                        gen->global_patches[gen->n_global_patches].global_offset = go;
                        gen->n_global_patches++;
                    }
                } else {        /* stack local */
                    /* lea rax, [rbp - off] */
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                }
            } else {
                /* Non-IDENT lvalue (s.b, a[i], *p, p->x): compute its
                 * address via emit_lvalue_addr so `&s.b` gives the member's
                 * address, not garbage. */
                emit_lvalue_addr(gen, node->child);
            }
            break;
        }

        /* Cast: (type)expr — convert between F64 and integer when the
         * target type differs from the operand's natural type. Without
         * this, (int)42.9 emitted the raw F64 bit-pattern (garbage I64).
         * We decide purely from the cast-target type + operand AST kind
         * since intermed. float arith isn't tracked as a distinct lane. */
        case HD_AST_CAST: {
            bool to_int = node->type && node->type->kind != HD_TYPE_F64;
            bool from_f64 = node->child &&
                (node->child->kind == HD_AST_FLOAT_LIT ||
                 (node->child->type && node->child->type->kind == HD_TYPE_F64));
            gen_expr(gen, node->child);
            if (to_int && from_f64) emit_cvt_f64_to_i64(gen);
            else if (!to_int && !from_f64) emit_cvt_i64_to_f64(gen);
            /* to_int && from_int, or to_f64 && from_f64: no-op */
            break;
        }

        /* sizeof(type) or sizeof expr — emit the size as a constant. */
        case HD_AST_SIZEOF: {
            size_t sz = 0;
            if (node->type) {
                sz = hd_type_size(node->type);
            } else {
                HDType *st = node->child ? expr_static_type(gen, node->child) : NULL;
                sz = st ? hd_type_size(st) : 8;   /* default I64 size */
            }
            emit_mov_rax_imm64(gen, (int64_t)sz);
            break;
        }

        /* Array index: expr[index] */
        case HD_AST_INDEX: {
            /* Determine element scale: char/byte arrays index by 1, wider
             * types by their size. Default to 1 (byte) so `"hi"[0]` works;
             * int/pointer arrays use the type size. */
            int scale = 1;
            HDType *bt = node->left->type;
            if (!bt)
                bt = expr_static_type(gen, node->left);  /* handles nested
                    INDEX / IDENT / MEMBER: `a[0][0]` outer left is INDEX */
            if (bt) {
                if (bt->kind == HD_TYPE_PTR && bt->base) {
                    int esz = hd_type_size(bt->base);
                    scale = (esz > 1) ? esz : 1;
                } else if (bt->kind == HD_TYPE_ARRAY && bt->base) {
                    int esz = hd_type_size(bt->base);
                    scale = (esz > 1) ? esz : 1;
                }
            }
            /* Evaluate base: for an array ident this is its ADDRESS (&x),
             * for a pointer ident it's the pointer value. */
            emit_base_addr(gen, node->left);
            /* rax = base address */
            emit_mov_rdi_rax(gen);  /* save base in rdi */
            /* Evaluate index expression */
            gen_expr(gen, node->right);
            /* rax = index, rdi = base */
            if (scale == 8) {
                /* Scale index by 8 (I64 size): shl rax, 3 */
                emit_byte(gen, 0x48); emit_byte(gen, 0xC1); emit_byte(gen, 0xE0); emit_byte(gen, 0x03);
            } else if (scale == 4) {
                emit_byte(gen, 0x48); emit_byte(gen, 0xC1); emit_byte(gen, 0xE0); emit_byte(gen, 0x02);
            } else if (scale == 2) {
                emit_byte(gen, 0x48); emit_byte(gen, 0xC1); emit_byte(gen, 0xE0); emit_byte(gen, 0x01);
            }
            /* Add to base: add rdi, rax */
            emit_byte(gen, 0x48); emit_byte(gen, 0x01); emit_byte(gen, 0xC7);
            /* Load from address with the element width (char arrays load a
             * byte, int arrays load 8). Previously always loaded 8 bytes,
             * so `"hi"[0]` returned 0x6968 (both chars packed) instead of
             * 'h'=104. */
            if (scale == 1) {
                if (gen->hedge_loads)
                    emit_prefetch_rdi(gen);
                /* movzx rax, byte ptr [rdi]: 48 0F B6 07 */
                emit_byte(gen, 0x48); emit_byte(gen, 0x0F); emit_byte(gen, 0xB6); emit_byte(gen, 0x07);
            } else if (scale == 2) {
                if (gen->hedge_loads)
                    emit_prefetch_rdi(gen);
                /* movzx rax, word ptr [rdi]: 48 0F B7 07 */
                emit_byte(gen, 0x48); emit_byte(gen, 0x0F); emit_byte(gen, 0xB7); emit_byte(gen, 0x07);
            } else if (scale == 4) {
                if (gen->hedge_loads)
                    emit_prefetch_rdi(gen);
                /* mov rax, dword ptr [rdi]: 8B 07 */
                emit_byte(gen, 0x8B); emit_byte(gen, 0x07);
            } else {
                if (gen->hedge_loads)
                    emit_prefetch_rdi(gen);
                /* mov rax, qword ptr [rdi]: 48 8B 07 */
                emit_byte(gen, 0x48); emit_byte(gen, 0x8B); emit_byte(gen, 0x07);
            }
            break;
        }

        /* Struct declaration - no-op at expression level */
        case HD_AST_STRUCT_DECL:
            emit_mov_rax_imm64(gen, 0);
            break;

        /* Binary operations: eval left → rax, push it, eval right
         * (rax=right, may clobber rdi), pop rdi (rdi=left), xchg
         * (rax=left, rdi=right), op. The xchg is REQUIRED for the
         * non-commutative ops (SUB/DIV/MOD/SHR) — dropping it reverses
         * the operands (the 10-(3*2) = -4 bug the differential
         * harness caught on our own first fix). */
        case HD_AST_ADD:
            gen_expr(gen, node->left);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);            /* rax=left, rdi=right */
            /* Pointer arithmetic: if left is a pointer/array, right is an
             * index scaled by the element size — so `x+1` = &x[1], not
             * &x[0]+1. (Scales rdi before the add; rax is the address.) */
            int escale_add = pointer_elem_scale(gen, node->left);
            if (escale_add > 1) { scale_rdi(gen, escale_add); }
            emit_add_rax_rdi(gen);
            /* 32-bit overflow: cdqe for integer add (not pointer arithmetic) */
            if (escale_add <= 1) emit_cdqe(gen);
            break;

        case HD_AST_SUB:
            gen_expr(gen, node->left);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);            /* rax=left, rdi=right */
            int escale_sub = pointer_elem_scale(gen, node->left);
            if (escale_sub > 1) { scale_rdi(gen, escale_sub); }
            emit_sub_rax_rdi(gen);
            if (escale_sub <= 1) emit_cdqe(gen);
            break;

        case HD_AST_MUL:
            gen_expr(gen, node->left);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);
            emit_mul_rax_rdi(gen);
            /* No cdqe for mul — 64-bit result preserved */
            break;

        case HD_AST_DIV:
            gen_expr(gen, node->left);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);
            emit_div_rax_rdi(gen);
            break;

        case HD_AST_MOD:
            gen_expr(gen, node->left);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);
            emit_div_rax_rdi(gen);
            /* Remainder is in rdx, move to rax */
            emit_byte(gen, 0x48); emit_byte(gen, 0x89);
            emit_byte(gen, 0xD0); /* mov rax, rdx */
            break;

        /* Bitwise AND, OR, XOR */
        case HD_AST_BITAND:
            gen_expr(gen, node->left); emit_mov_rdi_rax(gen);
            /* save the LEFT operand across the right's evaluation —
             * the right may itself be a binop that clobbers rdi (the
             * 1|2&4 bug: the inner bitand destroyed rdi=left). push
             * left, gen right (rax=right), pop rdi (rdi=left), xchg. */
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);
            /* and rax, rdi: 48 21 F8 */
            emit_byte(gen, 0x48); emit_byte(gen, 0x21); emit_byte(gen, 0xF8);
            break;

        case HD_AST_BITOR:
            gen_expr(gen, node->left); emit_mov_rdi_rax(gen);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);
            /* or rax, rdi: 48 09 F8 */
            emit_byte(gen, 0x48); emit_byte(gen, 0x09); emit_byte(gen, 0xF8);
            break;

        case HD_AST_BITXOR:
            gen_expr(gen, node->left); emit_mov_rdi_rax(gen);
            emit_byte(gen, 0x50);              /* push rax (left) */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left restored) */
            emit_xchg_rax_rdi(gen);
            /* xor rax, rdi: 48 31 F8 */
            emit_byte(gen, 0x48); emit_byte(gen, 0x31); emit_byte(gen, 0xF8);
            break;

        /* Shift left/right */
        case HD_AST_SHL:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);            /* rax=left, rdi=right */
            /* mov rcx, rdi (shift count must be in cl): 48 89 F9 */
            emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF9);
            emit_byte(gen, 0x48); emit_byte(gen, 0xD3); emit_byte(gen, 0xE0); /* shl rax, cl */
            break;

        case HD_AST_SHR:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);            /* rax=left, rdi=right */
            emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xF9);
            emit_byte(gen, 0x48); emit_byte(gen, 0xD3); emit_byte(gen, 0xE8); /* shr rax, cl */
            break;

        /* Comparison ops: cmp rax, rdi then setcc */
        case HD_AST_EQ:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);
            emit_cmp_rax_rdi(gen);
            emit_setcc(gen, 0x94); /* sete */
            break;

        case HD_AST_NE:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);
            emit_cmp_rax_rdi(gen);
            emit_setcc(gen, 0x95); /* setne */
            break;

        case HD_AST_LT:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);
            emit_cmp_rax_rdi(gen);
            emit_setcc(gen, 0x9C); /* setl */
            break;

        case HD_AST_LE:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);
            emit_cmp_rax_rdi(gen);
            emit_setcc(gen, 0x9E); /* setle */
            break;

        case HD_AST_GT: {
            HDType *lt = expr_static_type(gen, node->left);
            bool l_unsigned = lt && (lt->kind == HD_TYPE_U8 || lt->kind == HD_TYPE_U16 || lt->kind == HD_TYPE_U32 || lt->kind == HD_TYPE_U64);
            HDType *rt = expr_static_type(gen, node->right);
            bool r_unsigned = rt && (rt->kind == HD_TYPE_U8 || rt->kind == HD_TYPE_U16 || rt->kind == HD_TYPE_U32 || rt->kind == HD_TYPE_U64);
            bool is_unsigned = l_unsigned || r_unsigned;
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);
            emit_cmp_rax_rdi(gen);
            emit_setcc(gen, is_unsigned ? 0x97 : 0x9F); /* seta : setg */
            break;
        }

        case HD_AST_GE:
            gen_expr(gen, node->left); emit_byte(gen, 0x50); /* push left */
            gen_expr(gen, node->right);
            emit_byte(gen, 0x5F);              /* pop rdi (left) */
            emit_xchg_rax_rdi(gen);
            emit_cmp_rax_rdi(gen);
            emit_setcc(gen, 0x9D); /* setge */
            break;

        /* Logical AND with short-circuit and proper backpatching:
         *   eval left → rax
         *   test rax, rax
         *   jz false_label          (5 bytes, placeholder)
         *   eval right → rax
         *   test rax, rax
         *   setne al; movzx rax, al  (convert to bool)
         *   jmp end_label            (5 bytes, placeholder)
         * false_label:
         *   xor rax, rax             (rax = 0)
         * end_label:
         */
        case HD_AST_AND: {
            gen_expr(gen, node->left);
            emit_test_rax_rax(gen);
            size_t jz_patch = emit_jcc_placeholder(gen, CC_E); /* jz false */
            gen_expr(gen, node->right);
            emit_test_rax_rax(gen);
            emit_setcc(gen, 0x95); /* setne al; movzx rax, al → bool result */
            size_t jmp_patch = emit_jmp_placeholder(gen); /* jmp end */
            size_t false_label = gen->code_size;
            emit_xor_rax_rax(gen);
            size_t end_label = gen->code_size;
            patch_rel32(gen, jz_patch, false_label);
            patch_rel32(gen, jmp_patch, end_label);
            break;
        }

        /* Logical OR with short-circuit and proper backpatching:
         *   eval left → rax
         *   test rax, rax
         *   jnz true_label           (5 bytes, placeholder)
         *   eval right → rax
         *   test rax, rax
         *   setne al; movzx rax, al   (convert to bool)
         *   jmp end_label             (5 bytes, placeholder)
         * true_label:
         *   mov rax, 1                (rax = 1)
         * end_label:
         */
        case HD_AST_OR: {
            gen_expr(gen, node->left);
            emit_test_rax_rax(gen);
            size_t jnz_patch = emit_jcc_placeholder(gen, CC_NE); /* jnz true */
            gen_expr(gen, node->right);
            emit_test_rax_rax(gen);
            emit_setcc(gen, 0x95); /* setne al; movzx → bool */
            size_t jmp_patch = emit_jmp_placeholder(gen); /* jmp end */
            size_t true_label = gen->code_size;
            emit_mov_rax_1(gen);
            size_t end_label = gen->code_size;
            patch_rel32(gen, jnz_patch, true_label);
            patch_rel32(gen, jmp_patch, end_label);
            break;
        }

        case HD_AST_ASSIGN: {
            /* Right-hand side → rax (for struct-by-value calls, rax = pointer
             * to the callee's static ret-slot; for everything else, rax is
             * the scalar value to store). */
            gen_expr(gen, node->right);
            HDType *lt = node->left ? expr_static_type(gen, node->left) : NULL;
            int lhs_sz = 0;
            if (lt && lt->kind == HD_TYPE_STRUCT) {
                lhs_sz = lt->size * 8;
                if (lhs_sz <= 0) lhs_sz = (int)hd_type_size(lt);
            }
            /* If LHS is a struct IDENT and the RHS expression is a CALL
             * (rax currently holds the callee's &ret-slot), do a rep movsb
             * copy. If RHS is also a struct literal/IDENT, the current
             * emit_var_store copies only 8 bytes — same 8-byte-leak bug for
             * rhs IDENT, but we leave it untouched for this wave. */
            bool rhs_is_call = node->right && node->right->kind == HD_AST_FUNC_CALL;
            /* rep movsb from the callee's &slot to &lhs for struct-return
             * calls of ANY size. (The legacy 8-byte-only arg passing is a
             * SEPARATE limitation — it only affects calling a >8B-returning
             * function, not the return+assign path here.) */
            bool sret_supported = lhs_sz > 0 && rhs_is_call &&
                                  node->left->kind == HD_AST_IDENT;
            if (sret_supported) {
                int off = 0, is_global = 0;
                resolve_var(gen, node->left->ident, &off, &is_global);
                /* rax currently holds &slot (from RETURN path). We need
                 * dst = &lhs, src = rax. Swap: push rax; lea rax, [rbp-off];
                 * pop rsi; xchg rax, rdi → rdi=&lhs, rsi=&slot. Then rcx=lhs_sz. */
                emit_byte(gen, 0x50);                              /* push rax (slot addr) */
                if (is_global) {
                    size_t go = (size_t)(-off - 1);
                    size_t patch_pos = gen->code_size + 3;
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x05);
                    emit_dword(gen, 0);
                    if (gen->n_global_patches < 128) {
                        gen->global_patches[gen->n_global_patches].code_patch_pos = patch_pos;
                        gen->global_patches[gen->n_global_patches].global_offset = go;
                        gen->n_global_patches++;
                    }
                } else {
                    emit_byte(gen, 0x48); emit_byte(gen, 0x8D); emit_byte(gen, 0x85);
                    emit_dword(gen, (uint32_t)(-(int32_t)off & 0xFFFFFFFF));
                }
                /* rax = &lhs */
                emit_byte(gen, 0x5E);                              /* pop rsi (slot addr) */
                /* rax currently holds &lhs (from lea), rsi = slot addr (from pop).
                 * rep movsb copies FROM rsi TO rdi. Set rdi = &lhs. */
                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC7); /* mov rdi, rax */
                /* mov rcx, lhs_sz */
                emit_byte(gen, 0x48); emit_byte(gen, 0xC7); emit_byte(gen, 0xC1);
                emit_dword(gen, (uint32_t)lhs_sz);
                /* rep movsb: [rdi=&lhs] <- [rsi=&slot], rcx bytes */
                emit_rep_movsb(gen);
                /* Restore rax = &slot for any chained rvalue uses. */
            } else if (node->left && node->left->kind == HD_AST_IDENT) {
                int off = 0, is_global = 0;
                resolve_var(gen, node->left->ident, &off, &is_global);
                emit_var_store(gen, off, is_global);
            } else if (node->left) {
                /* save value across address computation */
                emit_byte(gen, 0x50);            /* push rax (value) */
                emit_lvalue_addr(gen, node->left);  /* rax = address */
                emit_byte(gen, 0x5F);            /* pop rdi (value) */
                /* store with the target's element width (a 4-byte int member
                 * stores dword, so the adjacent member isn't clobbered). */
                HDType *lt2 = expr_static_type(gen, node->left);
                int esz = lt2 ? (int)hd_type_size(lt2) : 8;
                emit_sized_store_rax_rdi(gen, esz);
            }
            break;
        }

        /* Compound assignments: x op= y means x = x op y. Unified with
         * the shared resolve/load/store helpers so a GLOBAL (module-level
         * var, off<=0) is accessed RIP-relative — the old per-op code
         * emitted `mov [rbp-off]` unconditionally and corrupted the stack
         * for globals. Covers all 10 ops (+= -= *= /= %= <<= >>= &= |= ^=). */
        case HD_AST_ADD_ASSIGN:
        case HD_AST_SUB_ASSIGN:
        case HD_AST_MUL_ASSIGN:
        case HD_AST_DIV_ASSIGN:
        case HD_AST_MOD_ASSIGN:
        case HD_AST_SHL_ASSIGN:
        case HD_AST_SHR_ASSIGN:
        case HD_AST_AMP_ASSIGN:
        case HD_AST_PIPE_ASSIGN:
        case HD_AST_CARET_ASSIGN:
            if (node->left && node->left->kind == HD_AST_IDENT) {
                int off = 0, is_global = 0;
                resolve_var(gen, node->left->ident, &off, &is_global);
                /* rax = left */
                emit_var_load(gen, off, is_global);
                /* Push left onto the stack (NOT rdi): gen_expr(right) may
                 * internally use rdi for an INDEX base address (a[i]), which
                 * would clobber a left parked in rdi. Push/pop survives any
                 * right-side register usage. */
                emit_byte(gen, 0x50);                 /* push rax (left) */
                /* rax = right (may clobber any register) */
                gen_expr(gen, node->right);
                /* rdi = left, rax = right */
                emit_byte(gen, 0x5F);                 /* pop rdi */
                emit_xchg_rax_rdi(gen);               /* rax=left, rdi=right */
                /* rax op= rdi */
                switch (node->kind) {
                    case HD_AST_ADD_ASSIGN:     emit_add_rax_rdi(gen); break;
                    case HD_AST_SUB_ASSIGN:     emit_sub_rax_rdi(gen); break;
                    case HD_AST_MUL_ASSIGN:     emit_mul_rax_rdi(gen); break;
                    case HD_AST_DIV_ASSIGN:     emit_div_rax_rdi(gen); break;
                    case HD_AST_MOD_ASSIGN:     emit_mod_rax_rdi(gen); break;
                    case HD_AST_SHL_ASSIGN:     emit_shl_rax_rdi(gen); break;
                    case HD_AST_SHR_ASSIGN:     emit_shr_rax_rdi(gen); break;
                    case HD_AST_AMP_ASSIGN:     emit_and_rax_rdi(gen); break;
                    case HD_AST_PIPE_ASSIGN:    emit_or_rax_rdi(gen);  break;
                    case HD_AST_CARET_ASSIGN:   emit_xor_rax_rdi(gen); break;
                    default: break;
                }
                emit_var_store(gen, off, is_global);
            }
            break;

        /* Function call */
        case HD_AST_FUNC_CALL:
            /* System V AMD64 ABI: args in rdi, rsi, rdx, rcx, r8, r9 */
            {
                int n_args = node->n_args;
                /* Non-IDENT callee (s.fn, p->fn, (*fp), arr[i].fn): evaluate
                 * the function-pointer expression FIRST and park it on the
                 * stack, because arg setup clobbers the arg registers. A
                 * MEMBER/INDEX/ARROW/DEREF callee's gen_expr may use rdi/rsi
                 * internally for base addresses, which would destroy arg0/arg1
                 * if evaluated after. The pop-into-rax right before call restores
                 * it. */
                bool nonident_callee = node->callee &&
                                       node->callee->kind != HD_AST_IDENT;
                if (nonident_callee) {
                    gen_expr(gen, node->callee);   /* rax = fn pointer value */
                    emit_byte(gen, 0x50);          /* push rax */
                }
                /* System V AMD64 ABI: args 0-5 in registers, 6+ on stack (right-to-left) */
                if (n_args > 6) {
                    /* Evaluate and push stack args (6th, 7th, ...) right-to-left */
                    for (int i = n_args - 1; i >= 6; i--) {
                        gen_expr(gen, node->args[i]);
                        /* push rax: 50 */
                        emit_byte(gen, 0x50);
                    }
                }
                /* Evaluate register args right-to-left to avoid clobbering */
                for (int i = (n_args < 6 ? n_args - 1 : 5); i >= 0; i--) {
                    /* Struct-by-value arg >8B: the callee expects a POINTER
                     * (its param prologue deref-copies). Emit the address,
                     * not the packed value. */
                    HDType *arg_t = expr_static_type(gen, node->args[i]);
                    /* Struct-by-value arg: always pass by address (the callee
                     * does rep movsb to copy). This handles both small structs
                     * (≤8B packed) and large structs uniformly. The stack layout
                     * is cell-aligned (8B per member), so we must pass the address
                     * and let the callee copy the right number of bytes. */
                    if (arg_t && arg_t->kind == HD_TYPE_STRUCT) {
                        emit_base_addr(gen, node->args[i]);
                    } else {
                        gen_expr(gen, node->args[i]);
                    }
                    switch (i) {
                        case 0: emit_mov_rdi_rax(gen); break;  /* arg0 → rdi */
                        case 1: /* mov rsi, rax: 48 89 C6 */
                                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC6); break;
                        case 2: /* mov rdx, rax: 48 89 C2 */
                                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC2); break;
                        case 3: /* mov rcx, rax: 48 89 C1 */
                                emit_byte(gen, 0x48); emit_byte(gen, 0x89); emit_byte(gen, 0xC1); break;
                        case 4: /* mov r8, rax: 49 89 C0 */
                                emit_byte(gen, 0x49); emit_byte(gen, 0x89); emit_byte(gen, 0xC0); break;
                        case 5: /* mov r9, rax: 49 89 C1 */
                                emit_byte(gen, 0x49); emit_byte(gen, 0x89); emit_byte(gen, 0xC1); break;
                    }
                }
                /* Get function address from callee (should be ident or function pointer) */
                if (node->callee && node->callee->kind == HD_AST_IDENT) {
                    /* Look up function in function table */
                    void *func_addr = NULL;
                    /* hd_compile_func pre-registers every name with func_ptr
                     * NULL and then APPENDS the real entry once its body is
                     * generated, so the first name match can be the empty
                     * placeholder. Prefer a match that actually has code. */
                    for (int i = 0; i < gen->n_functions; i++) {
                        if (strcmp(gen->functions[i].name, node->callee->ident) == 0 &&
                            (gen->functions[i].func_ptr || !func_addr)) {
                            func_addr = gen->functions[i].func_ptr;
                            if (func_addr) break;
                        }
                    }
                    if (func_addr) {
                        /* mov rax, func_addr */
                        emit_mov_rax_imm64(gen, (int64_t)func_addr);
                        /* call rax: FF D0 */
                        emit_byte(gen, 0xFF); emit_byte(gen, 0xD0);
                    } else if (hd_note_forward_call(gen, node->callee->ident)) {
                        /* Name is registered but its body is not generated yet:
                         * `mov rax,0; call rax` + an imm64 patch record. */
                    } else {
                        /* Check extern C functions */
                        for (int i = 0; i < gen->n_extern_funcs; i++) {
                            if (strcmp(gen->extern_funcs[i].c_name, node->callee->ident) == 0) {
                                func_addr = gen->extern_funcs[i].func_addr;
                                break;
                            }
                        }
                        if (func_addr) {
                            emit_mov_rax_imm64(gen, (int64_t)func_addr);
                            emit_byte(gen, 0xFF); emit_byte(gen, 0xD0);
                        } else if (gen->n_self_call_patches < 32 &&
                                   node->callee->ident[0] != '\0' &&
                                   strcmp(node->callee->ident, gen->current_function) == 0) {
                            /* Self-recursive call: this function is still being
                             * compiled, so its address isn't registered yet.
                             * Emit `call rel32` (E8 + placeholder disp32=0) and
                             * record the position; patched to exec+0 after the
                             * body is copied to executable memory. */
                            size_t pos = gen->code_size;
                            emit_byte(gen, 0xE8);
                            emit_dword(gen, 0);   /* placeholder */
                            gen->self_call_patches[gen->n_self_call_patches++] = pos;
                        } else {
                            /* IDENT not in the function/extern tables: treat
                             * it as a function POINTER variable and call through
                             * its stored value (`op(20,22)` where `op` is a
                             * `typedef int(*)(int,int)`). Load the pointer, then
                             * `call rax` — a NULL stored value would have crashed
                             * at `call 0` before this path existed. */
                            emit_var_load(gen,
                                ({ int off=0,isg=0; resolve_var(gen, node->callee->ident, &off, &isg); off; }),
                                ({ int off=0,isg=0; resolve_var(gen, node->callee->ident, &off, &isg); isg; }));
                            emit_byte(gen, 0xFF); emit_byte(gen, 0xD0); /* call rax */
                        }
                    }
                } else {
                    /* Non-ident callee (e.g. function pointer member s.fn):
                     * the pointer was evaluated and pushed at the top of the
                     * call (nonident_callee path). Pop it into rax and call
                     * through it — a NULL stored value traps at call 0. */
                    emit_byte(gen, 0x58);          /* pop rax (fn ptr) */
                    emit_byte(gen, 0xFF); emit_byte(gen, 0xD0); /* call rax */
                }
            }
            break;

        /* Ternary: cond ? then : else */
        case HD_AST_TERNARY: {
            gen_expr(gen, node->cond);
            emit_test_rax_rax(gen);
            size_t jz_patch = emit_jcc_placeholder(gen, CC_E); /* jz else */
            gen_expr(gen, node->then_branch);
            size_t jmp_patch = emit_jmp_placeholder(gen); /* jmp end */
            size_t else_label = gen->code_size;
            gen_expr(gen, node->else_branch);
            size_t end_label = gen->code_size;
            patch_rel32(gen, jz_patch, else_label);
            patch_rel32(gen, jmp_patch, end_label);
            break;
        }

        /* Member access: expr.member */
        case HD_AST_MEMBER: {
            /* Evaluate base: struct-VALUE ident decays to &s (address);
             * other bases eval normally. */
            emit_base_addr(gen, node->left);
            /* rax now contains base address */
            /* Find member offset — resolve the base's struct type from the
             * symbol table (the parser doesn't attach types to IDENTs). */
            HDType *btype = expr_static_type(gen, node->left);
            if (btype && (btype->kind == HD_TYPE_STRUCT || btype->kind == HD_TYPE_UNION)) {
                HDType *st = btype;
                bool found = false;
                for (int i = 0; i < st->n_members; i++) {
                    if (strcmp(st->members[i].name, node->ident) == 0) {
                        int off = (int)st->members[i].offset * 8;  /* cells→bytes */
                        int msz = st->members[i].type
                                      ? (int)hd_type_size(st->members[i].type)
                                      : 8;
                        emit_sized_load_rax_off(gen, off, msz);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                }
            }
            break;
        }

        /* Arrow access: expr->member (ptr to struct) */
        case HD_AST_ARROW: {
            /* Evaluate base: a struct-pointer ident loads its value (which
             * IS the address); a struct-VALUE ident would decay to &s. */
            emit_base_addr(gen, node->left);
            /* rax now contains base address (already a pointer) */
            HDType *btype = expr_static_type(gen, node->left);
            HDType *st = NULL;
            if (btype && btype->kind == HD_TYPE_PTR && btype->base &&
                (btype->base->kind == HD_TYPE_STRUCT || btype->base->kind == HD_TYPE_UNION))
                st = btype->base;
            if (st) {
                bool found = false;
                for (int i = 0; i < st->n_members; i++) {
                    if (strcmp(st->members[i].name, node->ident) == 0) {
                        int off = (int)st->members[i].offset * 8;  /* cells→bytes */
                        int msz = st->members[i].type
                                      ? (int)hd_type_size(st->members[i].type)
                                      : 8;
                        emit_sized_load_rax_off(gen, off, msz);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    emit_mov_rax_imm64(gen, 0);
                }
            }
            break;
        }

        case HD_AST_BRACE_INIT:
            /* Braced initializer in expression context: if it has exactly
             * one element, evaluate that element (e.g. {-42} = -42).
             * Multi-element inits ({1,2,3}) have no single value; return 0. */
            if (node->n_args == 1 && node->args && node->args[0]) {
                gen_expr(gen, node->args[0]);
            } else {
                emit_mov_rax_imm64(gen, 0);
            }
            break;

        default:
    }

    return 0;
}