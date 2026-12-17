/*
 * holyd_parse.c  --  WuBuNOS HolyD Parser + AST Utilities
 *
 * Recursive descent parser: tokens → AST.
 * Ported from ZealOS/src/Compiler/ParseExp.ZC + ParseStatement.ZC
 *
 * Grammar (simplified):
 *   program     → decl*
 *   decl        → func_decl | var_decl | struct_decl
 *   func_decl   → type ident '(' params ')' block
 *   var_decl    → type ident ['=' expr] ';'
 *   block       → '{' stmt* '}'
 *   stmt        → if_stmt | while_stmt | for_stmt | return_stmt
 *               | expr_stmt | block | var_decl
 *   expr        → assign
 *   assign      → ternary ['=' assign]
 *   ternary     → logic_or ['?' expr ':' ternary]
 *   logic_or    → logic_and ('||' logic_and)*
 *   logic_and   → equality ('&&' equality)*
 *   equality    → comparison (('=='|'!=') comparison)*
 *   comparison  → addition (('<'|'>'|'<='|'>=') addition)*
 *   addition    → multiplication (('+'|'-') multiplication)*
 *   multiplication → unary (('*'|'/'|'%') unary)*
 *   unary       → ('-'|'!'|'~'|'*'|'&') unary | postfix
 *   postfix     → primary ('++'|'--'|'[' expr ']'|'.' ident|'(' args ')')*
 *   primary     → INT_LIT | FLOAT_LIT | STRING_LIT | IDENT | '(' expr ')'
 */

#include "holyd.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* -- AST Utilities ------------------------------------------------ */

/* Append an empty-argument hole (NULL) to a call node. The default-argument
 * pre-pass fills NULL holes positionally from the callee's param defaults.
 * (hd_ast_add_arg skips NULL, so holes are appended directly.) */
static void call_push_hole(HDASTNode *call) {
    if (call->n_args >= call->args_cap) {
        call->args_cap = call->args_cap ? call->args_cap * 2 : 4;
        HDASTNode **na = realloc(call->args, call->args_cap * sizeof(HDASTNode*));
        if (!na) return;
        call->args = na;
    }
    call->args[call->n_args++] = NULL;
}


/* -- AST Print (debug) -------------------------------------------- */


/* -- Type Size ---------------------------------------------------- */


/* -- Parser State ------------------------------------------------- */

static void parse_error(HDParser *p, const char *msg);

/* Public wrapper used by the semantic pass: prefixes the offending name. */
void parse_error_public(HDParser *p, const char *name, const char *msg)
{
    parse_error(p, msg);   /* forward decl below keeps this simple */
}

/* Report at an explicit source position (used by the semantic pass, where the
 * lexer has already reached EOF and cannot supply the node's line). */
void parse_error_at(HDParser *p, int line, int col, const char *name, const char *msg)
{
    if (p->n_errors < HD_MAX_ERRORS) {
        snprintf(p->errors[p->n_errors], 256, "line %d col %d: %s%s%s",
                 line, col, name && name[0] ? name : "",
                 name && name[0] ? ": " : "", msg);
        p->n_errors++;
    }
    p->has_error = true;
}

/* Create a node stamped with the current token's position, so diagnostics can
 * point at the offending construct instead of wherever the lexer ended up. */
static HDASTNode *pnew(HDParser *p, HDASTKind kind)
{
    HDASTNode *n = hd_ast_new(kind);
    if (n) { n->line = p->lex->line; n->col = p->lex->col; }
    return n;
}

static void parse_error(HDParser *p, const char *msg) {
    if (p->n_errors < HD_MAX_ERRORS) {
        snprintf(p->errors[p->n_errors], 256, "line %d col %d: %s",
                 p->lex->line, p->lex->col, msg);
        p->n_errors++;
    }
    p->has_error = true;
}

/* A hard error (failed _Static_assert, etc.) that must survive the block
 * parser's missing-semicolon error recovery. */
static void parse_fatal(HDParser *p, const char *msg) {
    parse_error(p, msg);
    p->fatal_error = true;
}

static HDTokenType peek(HDParser *p) {
    /* Liveness probe, on NON-PROGRESS rather than on total work. The old form counted
     * every peek() in the process and fired at 20 million, which took ~1.5 s and reported
     * whatever position the parser happened to be at when the counter crossed the line --
     * a byte offset with no relation to the construct that was stuck. Counting peeks at ONE
     * position finds the stall itself: 200k peeks without the lexer moving is a loop that
     * cannot advance, and the position printed is the token it is stuck on. */
    static unsigned long ticks;
    static size_t last_pos = (size_t)-1;
    static unsigned long stall;
    if (++ticks > 20000000UL) {
        fprintf(stderr, "[parse-peek] spun at pos=%zu tok=%d '%s' line=%d col=%d caller=%p\n",
                (size_t)p->lex->pos, (int)p->lex->tok.type,
                p->lex->tok.text, p->lex->line, p->lex->col,
                __builtin_return_address(0));
        fflush(stderr);
        /* Not exit(): a corpus run must survive one unparseable file and report
         * it. Failing the file also keeps the diagnostic attached to a name. */
        p->has_error = true;
        p->fatal_error = true;
        p->lex->has_error = true;   /* stops hd_parse_compilation_unit's loop */
        return HD_TOK_EOF;
    }
    if (p->lex->pos == last_pos) {
        if (++stall > 200000UL) {
            {
                const char *s = p->lex->src ? p->lex->src + p->lex->pos : "";
                int w = 0;
                while (w < 60 && s[w]) w++;
                fprintf(stderr, "[parse-stall] no lexer progress at pos=%zu tok=%d '%s' line=%d col=%d near:%.*s\n",
                        (size_t)p->lex->pos, (int)p->lex->tok.type,
                        p->lex->tok.text ? p->lex->tok.text : "?", p->lex->line, p->lex->col,
                        w, s);
            }
            fflush(stderr);
            stall = 0;
            p->has_error = true;
            p->fatal_error = true;
            p->lex->has_error = true;
            return HD_TOK_EOF;
        }
    } else {
        last_pos = p->lex->pos;
        stall = 0;
    }
    return p->lex->tok.type;
}

static HDTokenType peek(HDParser *p);

static HDTokenType advance(HDParser *p) {
    HDTokenType t = p->lex->tok.type;
    size_t pos_before = p->lex->pos;
    hd_lex_next(p->lex);
    /* End of input safety: if the lexer stops moving, no parser loop can ever
     * make progress, and any `while (peek != EOF)` recovery spins forever on the
     * final token. Force EOF so every such loop terminates. */
    if (p->lex->pos == pos_before && p->lex->tok.type == t)
        p->lex->tok.type = HD_TOK_EOF;
    return t;
}

static bool match(HDParser *p, HDTokenType type) {
    if (peek(p) == type) { advance(p); return true; }
    return false;
}

static void expect(HDParser *p, HDTokenType type) {
    if (peek(p) == type) { advance(p); return; }
    char msg[128];
    snprintf(msg, sizeof(msg), "expected token %d, got %d ('%s')", type, peek(p),
             p->lex->tok.text ? p->lex->tok.text : "");
    parse_error(p, msg);
}

/* -- Forward Declarations ----------------------------------------- */

static HDASTNode *parse_expr(HDParser *p);
static HDASTNode *parse_comma(HDParser *p);
static HDASTNode *parse_assign(HDParser *p);
static HDASTNode *parse_stmt(HDParser *p);
static HDASTNode *parse_decl(HDParser *p);
static HDASTNode *parse_block(HDParser *p);  /* forward-declared for ({ ... }) statement expr */

/* -- Parse Type --------------------------------------------------- */

static void parse_error_tok(HDParser *p, const char *msg) {
    char buf[192];
    snprintf(buf, sizeof buf, "%s (saw '%s', tok %d)", msg,
             p->lex->tok.text ? p->lex->tok.text : "", (int)peek(p));
    parse_error(p, buf);
}

static HDType *parse_type(HDParser *p) {
    /* Leading type qualifiers: `(volatile unsigned short*)`, `const char *`.
     * They do not change the type for our purposes, but leaving them in place
     * makes the switch below see a keyword it has no case for. */
    while (peek(p) == HD_KW_CONST || peek(p) == HD_KW_VOLATILE ||
           peek(p) == HD_KW_ATOMIC) {
        advance(p);
    }
    size_t entry_pos = p->lex->pos;
    HDType *t = (HDType *)calloc(1, sizeof(HDType));
    t->kind = HD_TYPE_I64; /* HolyD default */

    switch (peek(p)) {
        case HD_TOK_IDENT: {
            /* A typedef'd name is a type: `typedef int MyInt; MyInt x;`.
             * Look it up in the parser's typedef registry. */
            const char *id = p->lex->tok.text;
            int found_typedef = -1;
            for (int i = 0; i < p->n_typedefs; i++) {
                if (strcmp(p->typedef_names[i], id) == 0) { found_typedef = i; break; }
            }
            if (found_typedef >= 0) {
                HDType *rt = p->typedef_types[found_typedef];
                advance(p);
                /* do NOT return rt early — fall through so the pointer-star
                 * loop below wraps it (`typedef struct{int x;}S; S* p` must
                 * produce a PTR type, not skip the `*`). */
                free(t);              /* discard the default I64 placeholder */
                t = rt;
                break;
            }
            break;
        }
        case HD_KW_I0:   /* `void` lexes to I0 (HolyC has no void literal) */
        case HD_KW_U0:   t->kind = HD_TYPE_VOID; t->size = 0; advance(p); break;
        case HD_KW_COMPLEX: {
            /* _Complex type (C99) */
            advance(p);
            if (peek(p) == HD_KW_F64 || peek(p) == HD_KW_I32) {
                advance(p);
            }
            t->kind = HD_TYPE_F64;
            break;
        }
        case HD_KW_DECIMAL32:
        case HD_KW_DECIMAL64:
        case HD_KW_DECIMAL128: {
            /* Decimal floating-point types (GCC extension).
             * Treat as F64 (double) for our simplified implementation. */
            advance(p);
            t->kind = HD_TYPE_F64;
            break;
        }
        case HD_KW_ATOMIC: {
            /* _Atomic type qualifier (C11): _Atomic(T) or _Atomic T */
            advance(p); /* consume _Atomic */
            if (peek(p) == HD_TOK_LPAREN) {
                advance(p); /* consume ( */
                HDType *inner = parse_type(p);
                expect(p, HD_TOK_RPAREN);
                /* For now, _Atomic(T) lowers to T (atomic semantics no-op) */
                free(t);
                t = inner;
            } else {
                /* _Atomic T — parse the following type */
                HDType *inner = parse_type(p);
                free(t);
                t = inner;
            }
            break;
        }
        case HD_KW_I8:   t->kind = HD_TYPE_I8;   advance(p); break;
        case HD_KW_I16:  t->kind = HD_TYPE_I16;  advance(p); break;
        case HD_KW_I32:  t->kind = HD_TYPE_I32;  advance(p);
                         /* `int unsigned` == `unsigned int` */
                         if (peek(p) == HD_KW_U32) { t->kind = HD_TYPE_U32; advance(p); }
                         else if (peek(p) == HD_KW_U64) { t->kind = HD_TYPE_U64; advance(p); }
                         /* `int signed` == `int`, `signed int` == `int` */
                         else if (peek(p) == HD_KW_I32) advance(p);
                         /* `signed long` == `long` */
                         else if (peek(p) == HD_KW_I64) { t->kind = HD_TYPE_I64; advance(p);
                             if (peek(p) == HD_KW_I64) advance(p); /* long long */
                             else if (peek(p) == HD_KW_I32) advance(p); /* long int */
                         }
                         /* `int _Complex` / `float _Complex` (base type first) */
                         if (peek(p) == HD_KW_COMPLEX) { advance(p);
                             if (peek(p) == HD_KW_F64 || peek(p) == HD_KW_I32) advance(p);
                         }
                         break;
        case HD_KW_I64:  t->kind = HD_TYPE_I64;  advance(p);
                         /* `long long` = two I64 tokens (both 64-bit on
                          * x86-64). Consume the optional second `long` so
                          * `long long x;` / `sizeof(long long)` parse. */
                         if (peek(p) == HD_KW_I64) { advance(p);
                             /* `long long unsigned` */
                             if (peek(p) == HD_KW_U32) { t->kind = HD_TYPE_U64; advance(p); }
                             else if (peek(p) == HD_KW_U64) { t->kind = HD_TYPE_U64; advance(p); }
                             /* `long long int` — redundant trailing int */
                             else if (peek(p) == HD_KW_I32) advance(p);
                         }
                         /* `long int` == `long` — consume the redundant `int` */
                         else if (peek(p) == HD_KW_I32) { advance(p);
                             /* `long int unsigned` */
                             if (peek(p) == HD_KW_U32) { t->kind = HD_TYPE_U64; advance(p); }
                             else if (peek(p) == HD_KW_U64) { t->kind = HD_TYPE_U64; advance(p); }
                         }
                         /* `long double` == `double` (F64) */
                         else if (peek(p) == HD_KW_F64) { t->kind = HD_TYPE_F64; advance(p); }
                         /* `long unsigned` == `unsigned long` */
                         else if (peek(p) == HD_KW_U32) { t->kind = HD_TYPE_U64; advance(p);
                             /* `long unsigned long` */
                             if (peek(p) == HD_KW_I64) advance(p);
                             else if (peek(p) == HD_KW_I32) advance(p);
                         }
                         else if (peek(p) == HD_KW_U64) { t->kind = HD_TYPE_U64; advance(p); }
                         break;
        case HD_KW_U8:   t->kind = HD_TYPE_U8;   advance(p); break;
        case HD_KW_U16:  t->kind = HD_TYPE_U16;  advance(p); break;
        case HD_KW_U32:  t->kind = HD_TYPE_U32;  advance(p);
                         /* `unsigned long` == `unsigned long int` == `unsigned long` */
                         if (peek(p) == HD_KW_I64) {
                             advance(p);
                             t->kind = HD_TYPE_U64;  /* unsigned long is 64-bit */
                             /* `unsigned long long` */
                             if (peek(p) == HD_KW_I64) { advance(p);
                                 /* `unsigned long long int` — redundant trailing int */
                                 if (peek(p) == HD_KW_I32) advance(p);
                             }
                             else if (peek(p) == HD_KW_I32) { advance(p); }
                         }
                         else if (peek(p) == HD_KW_I32) { advance(p); }
                         /* `unsigned short` == `short` (I16) */
                         else if (peek(p) == HD_KW_I16) { t->kind = HD_TYPE_U16; advance(p); }
                         /* `unsigned char` == `char` (I8) */
                         else if (peek(p) == HD_KW_I8) { t->kind = HD_TYPE_U8; advance(p); }
                         break;
        case HD_KW_U64:  t->kind = HD_TYPE_U64;  advance(p);
                         /* `unsigned long` == `unsigned long int` */
                         if (peek(p) == HD_KW_I64 || peek(p) == HD_KW_I32) advance(p);
                         break;
        case HD_KW_F32:  t->kind = HD_TYPE_F32;  t->size = 4; advance(p); break;
        case HD_KW_F64:  t->kind = HD_TYPE_F64;  advance(p);
                         /* `double _Complex` (base type first) */
                         if (peek(p) == HD_KW_COMPLEX) { advance(p);
                             if (peek(p) == HD_KW_F64 || peek(p) == HD_KW_I32) advance(p);
                         }
                         break;
        case HD_KW_BOOL:  t->kind = HD_TYPE_BOOL; advance(p); break;
        case HD_KW_ENUM: {
            /* enum [Name] { A, B=2, C } — parse enumerators, register each
             * as a constant (GREEN=1) so later idents resolve. */
            advance(p); /* enum */
            char tag[HD_MAX_IDENT_LEN] = {0};
            if (peek(p) == HD_TOK_IDENT) {
                strncpy(tag, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                strncpy(t->name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                advance(p);
            }
            if (peek(p) == HD_TOK_LBRACE) {
                advance(p); /* { */
                int64_t val = 0;
                while (peek(p) != HD_TOK_RBRACE && peek(p) != HD_TOK_EOF) {
                    if (peek(p) == HD_TOK_IDENT) {
                        char cname[HD_MAX_IDENT_LEN];
                        strncpy(cname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                        advance(p);
                        if (match(p, HD_TOK_ASSIGN)) {
                            if (peek(p) == HD_TOK_INT) { val = p->lex->tok.int_val; advance(p); }
                        }
                        /* register enumerator constant */
                        if (p->n_enum_consts < 64) {
                            strncpy(p->enum_const_names[p->n_enum_consts], cname, HD_MAX_IDENT_LEN - 1);
                            p->enum_const_vals[p->n_enum_consts] = val;
                            p->n_enum_consts++;
                        }
                        val++;
                    }
                    if (peek(p) == HD_TOK_COMMA) advance(p);
                    else break;
                }
                expect(p, HD_TOK_RBRACE);
                t->kind = HD_TYPE_ENUM;
                t->size = 4;
                /* register the tag */
                if (tag[0] != '\0') {
                    for (int i = 0; i < p->n_named_types; i++)
                        if (strcmp(p->named_type_names[i], tag) == 0) { p->named_types[i] = t; goto struct_done; }
                    if (p->n_named_types < 64) {
                        strncpy(p->named_type_names[p->n_named_types], tag, HD_MAX_IDENT_LEN - 1);
                        p->named_types[p->n_named_types] = t;
                        p->n_named_types++;
                    }
                }
                goto struct_done;
            }
            t->kind = HD_TYPE_ENUM;
            t->size = 4;
            /* enum Color; reference */
            if (tag[0] != '\0') {
                for (int i = 0; i < p->n_named_types; i++)
                    if (strcmp(p->named_type_names[i], tag) == 0) { *t = *(p->named_types[i]); goto struct_done; }
            }
            break;
        }
        case HD_KW_STRUCT:
        case HD_KW_CLASS:   /* HolyC: class shares struct semantics (no vtables) */
        case HD_KW_UNION: {
            /* Struct/union type: (struct|union) Name { ... } or Name.
             * Same member grammar; a union overlaps all members at offset 0. */
            HDTypeKind comp_kind = (peek(p) == HD_KW_UNION) ? HD_TYPE_UNION : HD_TYPE_STRUCT;
            advance(p); /* struct | union */
            char tag[HD_MAX_IDENT_LEN] = {0};
            if (peek(p) == HD_TOK_IDENT) {
                strncpy(tag, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                strncpy(t->name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                advance(p);
            }
            if (peek(p) == HD_TOK_LBRACE) {
                /* Definition with members */
                advance(p); /* { */
                int64_t max_size = 0;
                int max_align = 1;
                t->bit_pos = 0;  /* initialize bit field tracking */
                while (peek(p) != HD_TOK_RBRACE && peek(p) != HD_TOK_EOF) {
                    size_t member_pos = p->lex->pos;
                    HDType *member_type = parse_type(p);
                    /* Progress guarantee: parse_type consumes nothing on a token it
                     * does not recognise (e.g. a member name after a comma), and the
                     * member loop would then spin forever. */
                    if (p->lex->pos == member_pos) {
                        parse_error(p, "expected member declaration");
                        advance(p);
                        continue;
                    }
                    /* Function-pointer member: `int (*fn)(int,int);` — the
                     * member name is inside `(*...)`, so after parse_type
                     * (which read `int`) the next token is `(` not IDENT.
                     * Detect `(*` and build a pointer-to-function type. */
                    bool mem_is_fnp = false;
                    if (peek(p) == HD_TOK_LPAREN) {
                        int saved_pos = p->lex->pos;
                        advance(p); /* ( */
                        if (peek(p) == HD_TOK_STAR) {
                            advance(p); /* * */
                            mem_is_fnp = true;
                        } else {
                            /* `(name)` — not a fn ptr, restore */
                            p->lex->pos = saved_pos;
                            hd_lex_next(p->lex);
                        }
                    }
                    /* Anonymous bit-field: `unsigned : N;` (padding, no name).
                     * Advance the bit layout exactly like a named bit-field
                     * (pack into the current word, respect 32-bit boundaries,
                     * grow the struct size) but register no member. Consume
                     * the trailing ';' here (this path is outside the named-
                     * member block that owns the shared expect(SEMI)). */
                    if (peek(p) == HD_TOK_COLON) {
                        advance(p); /* : */
                        int abw = 0;
                        if (peek(p) == HD_TOK_INT) { abw = (int)p->lex->tok.int_val; advance(p); }
                        if (abw > 0) {
                            int bit_offset = t->bit_pos;
                            int bits_available = 32 - (bit_offset % 32);
                            if (abw > bits_available)
                                t->bit_pos = (bit_offset + 31) & ~31;
                            else
                                t->bit_pos = bit_offset + abw;
                            int end_byte = (t->bit_pos + 7) / 8;
                            if (end_byte > (int)t->size) t->size = end_byte;
                        }
                        expect(p, HD_TOK_SEMI);
                        continue;
                    }
                    if (peek(p) != HD_TOK_IDENT) {
                        /* Anonymous struct/union member: `struct { int b; };`
                         * or `union { int b; };` with no member name (C11
                         * anonymous member). Flatten the inner members into
                         * the outer struct at the current offset so `foo.b`
                         * resolves directly. */
                        if (peek(p) == HD_TOK_SEMI && member_type &&
                            (member_type->kind == HD_TYPE_STRUCT ||
                             member_type->kind == HD_TYPE_UNION) &&
                            member_type->n_members > 0) {
                            advance(p); /* consume ; */
                            int base_off = (comp_kind == HD_TYPE_UNION) ? 0 : (int)t->size;
                            for (int am = 0; am < member_type->n_members &&
                                 t->n_members < HD_MAX_PARAMS; am++) {
                                t->members[t->n_members] = member_type->members[am];
                                t->members[t->n_members].offset += base_off;
                                t->n_members++;
                            }
                            if (comp_kind != HD_TYPE_UNION) {
                                int inner_bytes = (int)member_type->size;
                                t->size += (inner_bytes > 0 ? inner_bytes : 1);
                                t->align = 1;
                            }
                            continue;
                        }
                        parse_error(p, "expected member name");
                        break;
                    }
                    if (t->n_members < HD_MAX_PARAMS) {
                        strncpy(t->members[t->n_members].name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                        advance(p); /* consume member name */
                        /* Parse bit field width: `int name : N;` The width may
                         * be a constant expression (`(sizeof(int)*8-2)`,
                         * `(30-2)`), not just a literal. Fold simple integer
                         * arithmetic; if it can't be folded, default to 32
                         * (full-width int) so the member still parses. */
                        if (peek(p) == HD_TOK_COLON) {
                            advance(p); /* consume : */
                            int bw = 32;
                            if (peek(p) == HD_TOK_INT) {
                                bw = (int)p->lex->tok.int_val;
                                advance(p);
                            } else if (peek(p) == HD_TOK_LPAREN || peek(p) == HD_TOK_IDENT) {
                                /* Fold a constant arithmetic expression. */
                                long acc = 0; char op = 0; int have = 0;
                                while (peek(p) != HD_TOK_SEMI && peek(p) != HD_TOK_RBRACE
                                       && peek(p) != HD_TOK_EOF) {
                                    HDTokenType tk = peek(p);
                                    if (tk == HD_TOK_INT) {
                                        long v = (long)p->lex->tok.int_val;
                                        if (!have) { acc = v; have = 1; }
                                        else if (op=='+') acc+=v; else if (op=='-') acc-=v;
                                        else if (op=='*') acc*=v; else if (op=='/') acc = v?acc/v:0;
                                        op = 0; advance(p);
                                    } else if (tk == HD_TOK_PLUS) { op='+'; advance(p); }
                                    else if (tk == HD_TOK_MINUS) { op='-'; advance(p); }
                                    else if (tk == HD_TOK_STAR) { op='*'; advance(p); }
                                    else if (tk == HD_TOK_SLASH) { op='/'; advance(p); }
                                    else if (tk == HD_TOK_LPAREN || tk == HD_TOK_RPAREN) { advance(p); }
                                    else if (tk == HD_KW_U0 || tk == HD_KW_I32 || tk == HD_KW_I64
                                             || tk == HD_KW_U32 || tk == HD_KW_U64) { advance(p); }
                                    else if (tk == HD_KW_SIZEOF) {
                                        /* sizeof(type) -> byte size of type. */
                                        advance(p); /* consume sizeof */
                                        long szv = 8;
                                        if (peek(p) == HD_TOK_LPAREN) {
                                            advance(p);
                                            HDTokenType tt = peek(p);
                                            if (tt == HD_KW_I32 || tt == HD_KW_U32) szv = 4;
                                            else if (tt == HD_KW_I16 || tt == HD_KW_U16) szv = 2;
                                            else if (tt == HD_KW_I8 || tt == HD_KW_U8) szv = 1;
                                            else if (tt == HD_KW_I64 || tt == HD_KW_U64) szv = 8;
                                            /* skip until matching close paren */
                                            int depth = 1;
                                            while (peek(p) != HD_TOK_EOF && depth > 0) {
                                                if (peek(p) == HD_TOK_LPAREN) depth++;
                                                else if (peek(p) == HD_TOK_RPAREN) depth--;
                                                if (depth == 0) { advance(p); break; }
                                                advance(p);
                                            }
                                        }
                                        if (!have) { acc = szv; have = 1; }
                                        else if (op=='+') acc+=szv; else if (op=='-') acc-=szv;
                                        else if (op=='*') acc*=szv; else if (op=='/') acc = szv?acc/szv:0;
                                        op = 0;
                                    }
                                    else advance(p); /* other ident: skip */
                                }
                                if (have && acc > 0 && acc < 64) bw = (int)acc;
                            }
                            t->members[t->n_members].bit_width = bw;
                        }
                        if (mem_is_fnp) {
                            /* `int (*fn)(int,int)` — consume `)` then `(params)`.
                             * Build PTR(FUNC(...)). */
                            expect(p, HD_TOK_RPAREN);
                            if (peek(p) == HD_TOK_LPAREN) {
                                advance(p);
                                HDType *fn = (HDType *)calloc(1, sizeof(HDType));
                                fn->kind = HD_TYPE_FUNC;
                                fn->param_types = (HDType **)calloc(HD_MAX_PARAMS, sizeof(HDType *));
                                int pi = 0;
                                if (peek(p) != HD_TOK_RPAREN) {
                                    fn->param_types[pi] = parse_type(p);
                                    if (peek(p) == HD_TOK_IDENT) advance(p);
                                    pi++;
                                    while (match(p, HD_TOK_COMMA) && pi < HD_MAX_PARAMS) {
                                        fn->param_types[pi] = parse_type(p);
                                        if (peek(p) == HD_TOK_IDENT) advance(p);
                                        pi++;
                                    }
                                }
                                fn->n_params = pi;
                                expect(p, HD_TOK_RPAREN);
                                HDType *fpt = (HDType *)calloc(1, sizeof(HDType));
                                fpt->kind = HD_TYPE_PTR;
                                fpt->base = fn;
                                fpt->size = 8;
                                member_type = fpt;
                            } else {
                                /* `int (*fn)` — plain pointer-to-int */
                                HDType *pt = (HDType *)calloc(1, sizeof(HDType));
                                pt->kind = HD_TYPE_PTR;
                                pt->base = member_type;
                                pt->size = 8;
                                member_type = pt;
                            }
                        }
                        /* member may itself be an array: name[N] */
                        if (peek(p) == HD_TOK_LBRACKET) {
                            advance(p);
                            int asz = 0;
                            if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                            else if (peek(p) == HD_TOK_CHAR) { asz = (int)p->lex->tok.int_val; advance(p); }
                            expect(p, HD_TOK_RBRACKET);
                            HDType *ma = (HDType *)calloc(1, sizeof(HDType));
                            ma->kind = HD_TYPE_ARRAY;
                            ma->base = member_type;
                            ma->array_size = asz;
                            member_type = ma;
                        }
                        size_t msz = hd_type_size(member_type);
                        if (comp_kind == HD_TYPE_UNION) {
                            /* union: every member starts at offset 0; size = max */
                            t->members[t->n_members].offset = 0;
                            t->members[t->n_members].bit_offset = 0;
                            if ((int64_t)msz > max_size) max_size = (int64_t)msz;
                            if ((int64_t)msz > max_align) max_align = (int)msz;
                        } else {
                            int bw = t->members[t->n_members].bit_width;
                            if (bw > 0) {
                                /* Bit field: pack into current word */
                                int bit_offset = t->bit_pos;  /* current bit offset in bits */
                                int bits_available = 32 - (bit_offset % 32);
                                if (bw > bits_available) {
                                    /* Doesn't fit — align to next word boundary */
                                    t->bit_pos = (bit_offset + 31) & ~31;  /* round up to 32 */
                                    bit_offset = t->bit_pos;
                                }
                                t->members[t->n_members].bit_offset = bit_offset;
                                t->bit_pos = bit_offset + bw;
                                /* member_offsets is consumed as CELLS by the
                                 * codegen (mir_struct_member_offset does *8),
                                 * and the bitfield read/write shifts by the
                                 * full bit_offset within the loaded cell. So
                                 * the cell index is bit_offset/64; bitfields
                                 * in the first cell all share offset 0. */
                                t->members[t->n_members].offset = bit_offset / 64;
                                /* Update struct size if bit field extends past current size */
                                int end_byte = (t->bit_pos + 7) / 8;
                                if (end_byte > t->size) t->size = end_byte;
                            } else {
                                /* Regular member: byte offset */
                                t->members[t->n_members].offset = t->size;  /* byte offset */
                                t->members[t->n_members].bit_offset = 0;
                                /* For array members, compute cells as array_size * cells_per_element
                                 * to ensure each element gets its own cell. */
                                int member_cells;
                                if (member_type->kind == HD_TYPE_ARRAY && member_type->base) {
                                    int elem_cells = (int)((hd_type_size(member_type->base) + 7) / 8);
                                    if (elem_cells < 1) elem_cells = 1;
                                    member_cells = elem_cells * member_type->array_size;
                                } else if (member_type->kind == HD_TYPE_STRUCT || member_type->kind == HD_TYPE_UNION) {
                                    /* A struct/union member occupies its CELL count (the MIR
                                     * model addresses members as offset*8, one cell per
                                     * member). hd_type_size() returns the true C BYTE size
                                     * (2 ints = 8 bytes -> 1 cell), which would collapse a
                                     * 2-member inner struct into 1 cell and overlap the
                                     * next member. Use the inner struct's cell size
                                     * (member_type->size, which the parser keeps in cells). */
                                    member_cells = (int)member_type->size;
                                    if (member_cells < 1) {
                                        /* fall back: sum member cell sizes */
                                        int cells = 0;
                                        for (int im = 0; im < member_type->n_members; im++) {
                                            size_t imsz = hd_type_size(member_type->members[im].type);
                                            cells += (int)((imsz + 7) / 8);
                                        }
                                        member_cells = cells > 0 ? cells : 1;
                                    }
                                } else {
                                    member_cells = (int)((msz + 7) / 8);
                                }
                                t->size += member_cells;
                            }
                            t->align = 1;
                        }
                        t->members[t->n_members].type = member_type;
                        t->n_members++;
                    }
                    /* Additional declarators: `int a, b, c;` or `int *sp, fc, *sc, a[2];` */
                    while (match(p, HD_TOK_COMMA)) {
                        /* Check for pointer declarator: `*ident` */
                        HDType *extra_type = member_type;
                        if (peek(p) == HD_TOK_STAR) {
                            advance(p);
                            HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
                            ptr->kind = HD_TYPE_PTR;
                            ptr->base = member_type;
                            ptr->size = 8;
                            extra_type = ptr;
                        }
                        if (peek(p) != HD_TOK_IDENT) {
                            parse_error(p, "expected member name after comma");
                            break;
                        }
                        if (t->n_members < HD_MAX_PARAMS) {
                            strncpy(t->members[t->n_members].name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                            advance(p);
                            /* Array declarator: `ident[N]` */
                            if (peek(p) == HD_TOK_LBRACKET) {
                                advance(p);
                                int asz = 0;
                                if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                                else if (peek(p) == HD_TOK_CHAR) { asz = (int)p->lex->tok.int_val; advance(p); }
                                expect(p, HD_TOK_RBRACKET);
                                HDType *ma = (HDType *)calloc(1, sizeof(HDType));
                                ma->kind = HD_TYPE_ARRAY;
                                ma->base = extra_type;
                                ma->array_size = asz;
                                extra_type = ma;
                            }
                            /* Bit-field width on an additional declarator:
                             * `int a:4, b:4;` — parse `:N` and pack like the
                             * first declarator's bit-field path. */
                            int extra_bfw = 0;
                            if (peek(p) == HD_TOK_COLON) {
                                advance(p);
                                if (peek(p) == HD_TOK_INT) { extra_bfw = (int)p->lex->tok.int_val; advance(p); }
                            }
                            if (comp_kind == HD_TYPE_UNION) {
                                t->members[t->n_members].offset = 0;
                            } else if (extra_bfw > 0) {
                                /* Bit field: pack into current word (cell index). */
                                int bit_offset = t->bit_pos;
                                int bits_available = 64 - (bit_offset % 64);
                                if (extra_bfw > bits_available)
                                    t->bit_pos = (bit_offset + 63) & ~63;
                                t->members[t->n_members].bit_offset = t->bit_pos;
                                t->members[t->n_members].bit_width = extra_bfw;
                                t->members[t->n_members].offset = t->bit_pos / 64;
                                t->bit_pos += extra_bfw;
                                int end_byte = (t->bit_pos + 7) / 8;
                                if (end_byte > (int)t->size) t->size = end_byte;
                            } else {
                                t->members[t->n_members].offset = t->size;
                                size_t _msz = hd_type_size(extra_type);
                                t->size += (int)((_msz + 7) / 8);
                                t->align = 1;
                            }
                            t->members[t->n_members].type = extra_type;
                            t->n_members++;
                        }
                    }
                    expect(p, HD_TOK_SEMI);
                }
                expect(p, HD_TOK_RBRACE);
                t->kind = comp_kind;
                if (comp_kind == HD_TYPE_UNION) {
                    t->size = 1;  /* union = 1 int64 cell (all members overlap) */
                    t->align = 1;
                } else {
                    /* Trailing padding: the struct's size must be a multiple
                     * of its alignment (gcc rounds `{int (*fn)(int,int); int
                     * n;}` up to 16 because the pointer member aligns to 8).
                     * Without this, sizeof underestimated structs whose last
                     * member is narrower than an earlier wide member. */
                    if (t->align > 0 && (t->size % t->align) != 0)
                        t->size += t->align - (t->size % t->align);
                }
                /* register the tag so later `struct S x;` reuses this layout */
                if (tag[0] != '\0') {
                    for (int i = 0; i < p->n_named_types; i++) {
                        if (strcmp(p->named_type_names[i], tag) == 0) {
                            p->named_types[i] = t;  /* redefinition wins */
                            goto struct_done;
                        }
                    }
                    if (p->n_named_types < 64) {
                        strncpy(p->named_type_names[p->n_named_types], tag, HD_MAX_IDENT_LEN - 1);
                        p->named_types[p->n_named_types] = t;
                        p->n_named_types++;
                    }
                }
                goto struct_done;
            }
            t->kind = comp_kind;
            /* Forward/reference: `struct S x;` where S was defined earlier.
             * Reuse the registered layout instead of a fresh empty struct. */
            if (tag[0] != '\0') {
                for (int i = 0; i < p->n_named_types; i++) {
                    if (strcmp(p->named_type_names[i], tag) == 0) {
                        HDType *reg = p->named_types[i];
                        /* shallow-copy the layout into the fresh node */
                        *t = *reg;
                        t->name[0] = '\0';
                        strncpy(t->name, tag, HD_MAX_IDENT_LEN - 1);
                        goto struct_done;
                    }
                }
            }
            break;
        }
        default: break; /* Keep default I64 */
    }

    /* Multi-word type specifiers: `signed char`, `unsigned long`, `long long`.
     * The lexer maps `signed` to the same token as `int` and `unsigned` to
     * `unsigned int`, so a second type keyword immediately following means the
     * pair is one specifier and the second keyword carries the width. */
    if (p->lex->pos != entry_pos &&
        (t->kind == HD_TYPE_I32 || t->kind == HD_TYPE_U32 ||
         t->kind == HD_TYPE_I16 || t->kind == HD_TYPE_U16 ||
         t->kind == HD_TYPE_I64 || t->kind == HD_TYPE_U64) &&
        peek(p) >= HD_KW_I0 && peek(p) <= HD_KW_BOOL) {
        int was_unsigned = (t->kind == HD_TYPE_U32 || t->kind == HD_TYPE_U16 ||
                            t->kind == HD_TYPE_U64);
        size_t fold_pos = p->lex->pos;
        HDType *inner = parse_type(p);
        /* A keyword the switch does not consume would make this recurse forever
         * (observed as SIGSEGV via stack exhaustion). Keep the outer type if the
         * inner parse made no progress. */
        if (p->lex->pos == fold_pos) {
            free(inner);
            inner = NULL;
        }
        if (!inner) {
            return t;
        }
        if (was_unsigned) {
            switch (inner->kind) {
                case HD_TYPE_I8:  inner->kind = HD_TYPE_U8;  break;
                case HD_TYPE_I16: inner->kind = HD_TYPE_U16; break;
                case HD_TYPE_I64: inner->kind = HD_TYPE_U64; break;
                default: break;
            }
        }
        free(t);
        t = inner;
    }

struct_done:
    /* Pointer types: type * */
    while (peek(p) == HD_TOK_STAR) {
        advance(p);
        HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
        ptr->kind = HD_TYPE_PTR;
        ptr->base = t;
        t = ptr;
    }

    return t;
}

/* -- Parse Primary ------------------------------------------------ */

/* sizeof expr parses a cast; declared here so parse_primary can use it
 * before parse_cast's later forward-declaration. */
static HDASTNode *parse_cast(HDParser *p);

static HDASTNode *parse_primary(HDParser *p) {
    /* An enum constant ident is an int literal: `GREEN` → 1. */
    if (peek(p) == HD_TOK_IDENT) {
        for (int i = 0; i < p->n_enum_consts; i++) {
            if (strcmp(p->enum_const_names[i], p->lex->tok.text) == 0) {
                HDASTNode *n = pnew(p, HD_AST_INT_LIT);
                n->int_val = p->enum_const_vals[i];
                advance(p);
                return n;
            }
        }
    }
    switch (peek(p)) {
        case HD_TOK_INT: {
            HDASTNode *n = pnew(p, HD_AST_INT_LIT);
            n->int_val = p->lex->tok.int_val;
            /* Determine constant type from suffix and value per C rules */
            {
                HDType *t = (HDType *)calloc(1, sizeof(HDType));
                int64_t v = n->int_val;
                uint64_t uv = (uint64_t)v;  /* unsigned value for range checks */
                if (p->lex->tok.is_unsigned && p->lex->tok.is_long) {
                    t->kind = HD_TYPE_U64; t->size = 8;
                } else if (p->lex->tok.is_unsigned) {
                    if (uv <= 0xFFFFFFFFULL) { t->kind = HD_TYPE_U32; t->size = 4; }
                    else { t->kind = HD_TYPE_U64; t->size = 8; }
                } else if (p->lex->tok.is_long) {
                    t->kind = HD_TYPE_I64; t->size = 8;
                } else if (v >= -2147483648LL && v <= 2147483647LL) {
                    t->kind = HD_TYPE_I32; t->size = 4;
                } else if (v > 2147483647LL && v <= (int64_t)0xFFFFFFFFULL) {
                    t->kind = HD_TYPE_U32; t->size = 4;
                } else {
                    t->kind = HD_TYPE_I64; t->size = 8;
                }
                n->type = t;
            }
            advance(p);
            return n;
        }
        case HD_TOK_CHAR: {
            HDASTNode *n = pnew(p, HD_AST_CHAR_LIT);
            n->str_val[0] = p->lex->tok.str_val[0];
            n->int_val = (int64_t)(uint8_t)p->lex->tok.str_val[0];
            advance(p);
            return n;
        }
        case HD_TOK_FLOAT: {
            HDASTNode *n = pnew(p, HD_AST_FLOAT_LIT);
            n->float_val = p->lex->tok.float_val;
            HDType *ft = (HDType *)calloc(1, sizeof(HDType));
            ft->kind = HD_TYPE_F64; ft->size = 8;
            n->type = ft;
            advance(p);
            return n;
        }
        case HD_TOK_STRING: {
            HDASTNode *n = pnew(p, HD_AST_STRING_LIT);
            /* use str_val (the decoded string incl. escape sequences),
             * NOT text (which is the raw source span and can be empty
             * after a previous token's trailing-quote advance). */
            strncpy(n->str_val, p->lex->tok.str_val, HD_MAX_STRING_LEN - 1);
            advance(p);
            /* Adjacent string literal concatenation (C standard 5.1.1.2p6):
             * "a" "b" is a single string "ab". The lexer emits each literal
             * as its own STRING token; consume following STRING tokens and
             * append their decoded values. */
            while (p->lex->tok.type == HD_TOK_STRING) {
                size_t cur = strlen(n->str_val);
                if (cur < HD_MAX_STRING_LEN - 1)
                    strncat(n->str_val, p->lex->tok.str_val,
                            HD_MAX_STRING_LEN - 1 - cur);
                advance(p);
            }
            return n;
        }
        case HD_TOK_IDENT: {
            /* _Alignof(type) / _Alignof expr — C11 alignment query. Reuse the
             * SIZEOF node (alignment == size for the simple scalar types we
             * support). _Alignas is a declaration specifier, handled in
             * parse_type; if it appears as an expression we treat it as a
             * no-op cast. */
            if (strcmp(p->lex->tok.text, "_Alignof") == 0 ||
                strcmp(p->lex->tok.text, "alignof") == 0) {
                advance(p); /* _Alignof */
                HDASTNode *n = pnew(p, HD_AST_SIZEOF);
                if (peek(p) == HD_TOK_LPAREN) {
                    advance(p); /* ( */
                    int t = peek(p);
                    int is_type_kw = (t >= HD_KW_I0 && t <= HD_KW_VOLATILE);
                    if (is_type_kw) {
                        n->type = parse_type(p);
                        expect(p, HD_TOK_RPAREN);
                        return n;
                    }
                    n->child = parse_expr(p);
                    expect(p, HD_TOK_RPAREN);
                    return n;
                }
                n->child = parse_cast(p);
                return n;
            }
            if (strcmp(p->lex->tok.text, "_Alignas") == 0) {
                /* _Alignas(n) as an expression is a no-op; consume it. */
                advance(p);
                if (peek(p) == HD_TOK_LPAREN) {
                    int depth = 0;
                    do {
                        if (peek(p) == HD_TOK_LPAREN) depth++;
                        else if (peek(p) == HD_TOK_RPAREN) depth--;
                        advance(p);
                    } while (peek(p) != HD_TOK_EOF && depth > 0);
                }
                HDASTNode *n = pnew(p, HD_AST_INT_LIT);
                n->int_val = 0;
                return n;
            }
            /* _Generic(ctrl, T1: e1, ..., default: ed) — C17 type-generic
             * selection. Parse the controlling expr, determine its type kind,
             * then return the expression whose associated type matches (or the
             * default). All associations are parsed (for side-effect-free
             * validity) but only the selected one is emitted. */
            if (strcmp(p->lex->tok.text, "_Generic") == 0) {
                advance(p); /* _Generic */
                expect(p, HD_TOK_LPAREN);
                HDASTNode *ctrl = parse_assign(p);
                int ctrl_kind = (ctrl && ctrl->type) ? ctrl->type->kind : -1;
                expect(p, HD_TOK_COMMA);
                HDASTNode *selected = NULL;
                HDASTNode *default_expr = NULL;
                for (;;) {
                    if (peek(p) == HD_KW_DEFAULT) {
                        advance(p);
                        expect(p, HD_TOK_COLON);
                        default_expr = parse_assign(p);
                    } else {
                        HDType *assoc_t = parse_type(p);
                        int akind = assoc_t ? assoc_t->kind : -1;
                        expect(p, HD_TOK_COLON);
                        HDASTNode *e = parse_assign(p);
                        if (!selected && ctrl_kind >= 0 && akind == ctrl_kind)
                            selected = e;
                    }
                    if (peek(p) == HD_TOK_COMMA) { advance(p); continue; }
                    break;
                }
                expect(p, HD_TOK_RPAREN);
                HDASTNode *result = selected ? selected : default_expr;
                if (!result) { result = pnew(p, HD_AST_INT_LIT); result->int_val = 0; }
                return result;
            }
            HDASTNode *n = pnew(p, HD_AST_IDENT);
            strncpy(n->ident, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
            n->type = NULL;  /* Type will be resolved during codegen */
            advance(p);
            return n;
        }
        case HD_KW_SIZEOF: {
            /* sizeof(type) or sizeof expr — emit the type size as a literal.
             * After '(': if it's a type keyword, parse the type; otherwise
             * parse the inner expression and expect ')'. No backtracking —
             * capturing lex->pos mid-token points past the token, so a
             * pos-restore lands on the wrong char. */
            advance(p); /* sizeof */
            HDASTNode *n = pnew(p, HD_AST_SIZEOF);
            if (peek(p) == HD_TOK_LPAREN) {
                advance(p); /* ( */
                int t = peek(p);
                int is_type_kw = (t >= HD_KW_I0 && t <= HD_KW_VOLATILE);
                /* sizeof(typedef-name) is a type form, not an expression.
                 * Without this, `typedef int arr10[10]; sizeof(arr10)` parses
                 * the name as a variable reference and reports the wrong size. */
                int is_typedef_name = 0;
                if (!is_type_kw && t == HD_TOK_IDENT) {
                    for (int i = 0; i < p->n_typedefs; i++) {
                        if (strcmp(p->typedef_names[i], p->lex->tok.text) == 0) {
                            is_typedef_name = 1;
                            break;
                        }
                    }
                }
                if (is_type_kw || is_typedef_name) {
                    n->type = parse_type(p);
                    expect(p, HD_TOK_RPAREN);
                    return n;
                }
                n->child = parse_expr(p);     /* sizeof (expr) */
                expect(p, HD_TOK_RPAREN);
                return n;
            }
            n->child = parse_cast(p);   /* sizeof expr (no parens) */
            return n;
        }
        case HD_TOK_LPAREN: {
            advance(p); /* ( */
            /* GCC statement expression: ({ stmt1; stmt2; ...; expr; }) */
            if (peek(p) == HD_TOK_LBRACE) {
                /* Parse the block of statements */
                HDASTNode *block = parse_block(p);
                expect(p, HD_TOK_RPAREN);
                /* The value is the last expression statement in the block.
                 * Wrap in a STMT_EXPR node so codegen evaluates the block
                 * and returns the last expression's value. */
                HDASTNode *n = pnew(p, HD_AST_STMT_EXPR);
                n->child = block;
                return n;
            }
            HDASTNode *expr = parse_expr(p);
            expect(p, HD_TOK_RPAREN);
            return expr;
        }
        case HD_TOK_LBRACE: {
            /* Braced initializer: {expr, expr, ...} or designated:
             *   { .field = val, [index] = val, ... }
             * Returns a BRACE_INIT node containing the element expressions. */
            advance(p); /* consume { */
            HDASTNode *init = pnew(p, HD_AST_BRACE_INIT);
            if (!init) { p->has_error = true; return NULL; }
            while (peek(p) != HD_TOK_RBRACE && peek(p) != HD_TOK_EOF) {
                /* Check for designated initializer: .field = val or [index] = val */
                if (peek(p) == HD_TOK_DOT) {
                    /* .field = val */
                    advance(p); /* consume . */
                    if (peek(p) != HD_TOK_IDENT) {
                        parse_error(p, "expected field name after .");
                        break;
                    }
                    HDASTNode *desig = pnew(p, HD_AST_DESIG_INIT);
                    strncpy(desig->ident, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                    advance(p); /* consume field name */
                    expect(p, HD_TOK_ASSIGN);
                    desig->child = parse_assign(p);
                    hd_ast_add_arg(init, desig);
                } else if (peek(p) == HD_TOK_LBRACKET) {
                    /* [index] = val */
                    advance(p); /* consume [ */
                    int64_t idx = 0;
                    if (peek(p) == HD_TOK_INT) { idx = p->lex->tok.int_val; advance(p); }
                    else { parse_error(p, "expected constant index in []"); break; }
                    expect(p, HD_TOK_RBRACKET);
                    expect(p, HD_TOK_ASSIGN);
                    HDASTNode *desig = pnew(p, HD_AST_DESIG_INIT);
                    desig->ident[0] = '@'; /* marker: array index designator */
                    desig->int_val = idx;
                    desig->child = parse_assign(p);
                    hd_ast_add_arg(init, desig);
                } else if (peek(p) == HD_TOK_IDENT) {
                    /* Check for GCC extension: fieldname: val
                     * Save lexer state, advance, check for : */
                    int saved_pos = p->lex->pos;
                    int saved_line = p->lex->line;
                    int saved_col = p->lex->col;
                    HDToken saved_tok = p->lex->tok;
                    char saved_text[HD_MAX_IDENT_LEN];
                    strncpy(saved_text, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                    advance(p); /* consume field name */
                    if (peek(p) == HD_TOK_COLON) {
                        /* GCC extension: fieldname: val */
                        advance(p); /* consume : */
                        HDASTNode *desig = pnew(p, HD_AST_DESIG_INIT);
                        strncpy(desig->ident, saved_text, HD_MAX_IDENT_LEN - 1);
                        desig->child = parse_assign(p);
                        hd_ast_add_arg(init, desig);
                    } else {
                        /* Not a designator — restore lexer and parse as expression */
                        p->lex->pos = saved_pos;
                        p->lex->line = saved_line;
                        p->lex->col = saved_col;
                        p->lex->tok = saved_tok;
                        hd_ast_add_arg(init, parse_assign(p));
                    }
                } else {
                    hd_ast_add_arg(init, parse_assign(p));
                }
                if (peek(p) == HD_TOK_COMMA) {
                    advance(p);
                    if (peek(p) == HD_TOK_RBRACE) break;
                } else {
                    break;
                }
            }
            expect(p, HD_TOK_RBRACE);
            return init;
        }
        default:
            parse_error(p, "expected expression");
            return NULL;
    }
}

/* HolyC spells a cast as a SUFFIX: `dst(I64 *)++` means `((I64 *)dst)++`.
 * C's prefix form does not exist in HolyC, and the corpus uses the suffix one
 * (Demo/Lectures/MiniCompiler.HC). Distinguish it from a call by looking past
 * '(' for something that starts a type: a builtin type keyword, a typedef
 * name, or a struct/union named type. */
static bool hd_suffix_cast_ahead(HDParser *p) {
    if (peek(p) != HD_TOK_LPAREN) return false;
    int sp = p->lex->pos, sl = p->lex->line, sc = p->lex->col;
    HDToken saved = p->lex->tok;
    advance(p);                                   /* ( */
    HDTokenType tok = peek(p);
    bool is_type = false;
    if ((tok >= HD_KW_I0 && tok <= HD_KW_VOLATILE) || tok == HD_KW_ATOMIC) {
        is_type = true;
    } else if (tok == HD_TOK_IDENT) {
        const char *id = p->lex->tok.text;
        for (int i = 0; i < p->n_typedefs; i++)
            if (strcmp(p->typedef_names[i], id) == 0) { is_type = true; break; }
        if (!is_type)
            for (int i = 0; i < p->n_named_types; i++)
                if (strcmp(p->named_type_names[i], id) == 0) { is_type = true; break; }
    }
    p->lex->pos = sp; p->lex->line = sl; p->lex->col = sc;
    p->lex->tok = saved;
    return is_type;
}

static HDASTNode *parse_postfix(HDParser *p) {
    HDASTNode *expr = parse_primary(p);

    while (true) {
        if (hd_suffix_cast_ahead(p)) {
            /* HolyC postfix cast: expr(Type) */
            advance(p);                      /* ( */
            HDType *cast_type = parse_type(p);
            while (peek(p) == HD_TOK_STAR) {
                advance(p);
                HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
                ptr->kind = HD_TYPE_PTR;
                ptr->base = cast_type;
                ptr->size = 8;
                cast_type = ptr;
            }
            expect(p, HD_TOK_RPAREN);
            HDASTNode *cast = pnew(p, HD_AST_CAST);
            cast->child = expr;
            cast->type = cast_type;
            expr = cast;
        } else if (peek(p) == HD_TOK_LPAREN) {
            /* Function call */
            advance(p); /* ( */
            HDASTNode *call = pnew(p, HD_AST_FUNC_CALL);
            call->callee = expr;
            if (peek(p) != HD_TOK_RPAREN) {
                /* An empty slot (,, or leading ,) is a hole: push NULL; the
                 * default pre-pass fills it from that parameter's default. */
                if (peek(p) == HD_TOK_COMMA) call_push_hole(call);
                else hd_ast_add_arg(call, parse_assign(p));
                while (match(p, HD_TOK_COMMA)) {
                    if (peek(p) == HD_TOK_COMMA) { call_push_hole(call); continue; } /* empty slot */
                    if (peek(p) == HD_TOK_RPAREN) break; /* trailing comma */
                    hd_ast_add_arg(call, parse_assign(p));
                }
            }
            expect(p, HD_TOK_RPAREN);
            expr = call;
        } else if (peek(p) == HD_TOK_LBRACKET) {
            /* Array index */
            advance(p); /* [ */
            HDASTNode *idx = pnew(p, HD_AST_INDEX);
            idx->left = expr;
            idx->right = parse_expr(p);
            expect(p, HD_TOK_RBRACKET);
            expr = idx;
        } else if (peek(p) == HD_TOK_DOT) {
            /* Member access */
            advance(p); /* . */
            HDASTNode *mem = pnew(p, HD_AST_MEMBER);
            mem->left = expr;
            if (peek(p) == HD_TOK_IDENT) {
                strncpy(mem->ident, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                advance(p);
            }
            expr = mem;
        } else if (peek(p) == HD_TOK_ARROW) {
            /* Arrow access */
            advance(p); /* -> */
            HDASTNode *mem = pnew(p, HD_AST_ARROW);
            mem->left = expr;
            if (peek(p) == HD_TOK_IDENT) {
                strncpy(mem->ident, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                advance(p);
            }
            expr = mem;
        } else if (peek(p) == HD_TOK_PLUS_PLUS) {
            advance(p);
            HDASTNode *inc = pnew(p, HD_AST_POST_INC);
            inc->child = expr;
            expr = inc;
        } else if (peek(p) == HD_TOK_MINUS_MINUS) {
            advance(p);
            HDASTNode *dec = pnew(p, HD_AST_POST_DEC);
            dec->child = expr;
            expr = dec;
        } else {
            break;
        }
    }

    return expr;
}

/* -- Parse Unary -------------------------------------------------- */

static HDASTNode *parse_unary(HDParser *p) {
    if (peek(p) == HD_TOK_MINUS) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_NEG);
        n->child = parse_unary(p);
        return n;
    }
    if (peek(p) == HD_TOK_BANG) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_NOT);
        n->child = parse_unary(p);
        return n;
    }
    if (peek(p) == HD_TOK_TILDE) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_BITNOT);
        n->child = parse_unary(p);
        return n;
    }
    if (peek(p) == HD_TOK_STAR) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_DEREF);
        n->child = parse_unary(p);
        return n;
    }
    if (peek(p) == HD_TOK_AMP) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_ADDR);
        n->child = parse_unary(p);
        return n;
    }
    /* Handle casts and grouped expressions: (type) expr or (expr) */
    if (peek(p) == HD_TOK_LPAREN) {
        return parse_cast(p);
    }
    if (peek(p) == HD_TOK_PLUS_PLUS) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_PRE_INC);
        n->child = parse_unary(p);
        return n;
    }
    if (peek(p) == HD_TOK_MINUS_MINUS) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_PRE_DEC);
        n->child = parse_unary(p);
        return n;
    }
    /* __real__ and __imag__ — GCC extensions for complex number parts.
     * __real__ x returns the real part, __imag__ x returns the imaginary part.
     * Since we treat _Complex as just double, __real__ x = x, __imag__ x = 0. */
    if (peek(p) == HD_KW_REAL || peek(p) == HD_KW_IMAG) {
        HDTokenType op = peek(p);
        advance(p);
        HDASTNode *operand = parse_unary(p);
        if (op == HD_KW_REAL) {
            return operand; /* __real__ x → x */
        } else {
            /* __imag__ x → 0 (imaginary part is always 0 in our simplified model) */
            HDASTNode *zero = pnew(p, HD_AST_INT_LIT);
            zero->int_val = 0;
            (void)operand;
            return zero;
        }
    }
    return parse_postfix(p);
}

/* -- Parse Binary (precedence climbing) --------------------------- */

typedef struct { HDTokenType tok; HDASTKind ast; } BinOp;

static const BinOp mul_ops[] = {
    {HD_TOK_STAR,  HD_AST_MUL}, {HD_TOK_SLASH, HD_AST_DIV}, {HD_TOK_PERCENT, HD_AST_MOD},
    {HD_TOK_EOF,   0},
};
static const BinOp add_ops[] = {
    {HD_TOK_PLUS,  HD_AST_ADD}, {HD_TOK_MINUS, HD_AST_SUB},
    {HD_TOK_EOF,   0},
};
static const BinOp shift_ops[] = {
    {HD_TOK_SHL,   HD_AST_SHL}, {HD_TOK_SHR, HD_AST_SHR},
    {HD_TOK_EOF,   0},
};
static const BinOp cmp_ops[] = {
    {HD_TOK_LT,    HD_AST_LT}, {HD_TOK_GT, HD_AST_GT},
    {HD_TOK_LE,    HD_AST_LE}, {HD_TOK_GE, HD_AST_GE},
    {HD_TOK_EOF,   0},
};
static const BinOp eq_ops[] = {
    {HD_TOK_EQ,    HD_AST_EQ}, {HD_TOK_NE, HD_AST_NE},
    {HD_TOK_EOF,   0},
};
static const BinOp bitand_ops[] = {{HD_TOK_AMP, HD_AST_BITAND}, {HD_TOK_EOF, 0}};
static const BinOp bitxor_ops[] = {{HD_TOK_CARET, HD_AST_BITXOR}, {HD_TOK_EOF, 0}};
static const BinOp bitor_ops[]  = {{HD_TOK_PIPE, HD_AST_BITOR}, {HD_TOK_EOF, 0}};

static HDASTNode *parse_binop(HDParser *p, HDASTNode *(*higher)(HDParser*), const BinOp *ops) {
    HDASTNode *left = higher(p);
    while (true) {
        bool found = false;
        for (int i = 0; ops[i].tok != HD_TOK_EOF; i++) {
            if (peek(p) == ops[i].tok) {
                advance(p);
                HDASTNode *n = pnew(p, ops[i].ast);
                n->left = left;
                n->right = higher(p);
                left = n;
                found = true;
                break;
            }
        }
        if (!found) break;
    }
    return left;
}

/* -- Parse Cast ----------------------------------------------------- */
static HDASTNode *parse_cast(HDParser *p);

/* Power (backtick `): highest precedence, right-associative, tighter than mul. */
static HDASTNode *parse_pow(HDParser *p) {
    HDASTNode *left = parse_cast(p);
    if (peek(p) == HD_TOK_BACKTICK) {
        advance(p);
        HDASTNode *right = parse_pow(p);      /* right-assoc: 2`3`4 == 2`(3`4) */
        HDASTNode *n = pnew(p, HD_AST_POW);
        n->left = left; n->right = right;
        return n;
    }
    return left;
}

static HDASTNode *parse_mul(HDParser *p)      { return parse_binop(p, parse_pow, mul_ops); }

/* -- Parse Cast ----------------------------------------------------- */
static HDASTNode *parse_cast(HDParser *p) {
    if (peek(p) == HD_TOK_LPAREN) {
        /* Look ahead to see if this is a cast: (type) expr */
        /* Save lexer state for backtracking */
        int saved_pos = p->lex->pos;
        int saved_line = p->lex->line;
        int saved_col = p->lex->col;
        advance(p); /* consume ( */
        
        /* Check if next token is a type keyword or identifier (typedef name) */
        bool is_type = false;
        HDTokenType tok = peek(p);
        /* Qualifiers start a type too: `(volatile unsigned short*)0x7f14` and
         * `(const char*)0`. Omitting them here made the cast look like a
         * parenthesized expression and the parse died at the base type. */
        if (tok == HD_KW_CONST || tok == HD_KW_VOLATILE || tok == HD_KW_I0 ||
            tok == HD_KW_I8 || tok == HD_KW_I16 || tok == HD_KW_I32 ||
            tok == HD_KW_I64 || tok == HD_KW_U0 || tok == HD_KW_U8 || tok == HD_KW_U16 ||
            tok == HD_KW_U32 || tok == HD_KW_U64 || tok == HD_KW_F64 ||
            tok == HD_KW_BOOL || tok == HD_KW_STRUCT || tok == HD_KW_CLASS || tok == HD_KW_UNION ||
            tok == HD_KW_ENUM || tok == HD_KW_TYPEDEF || tok == HD_KW_COMPLEX ||
            tok == HD_KW_DECIMAL32 || tok == HD_KW_DECIMAL64 || tok == HD_KW_DECIMAL128 ||
            tok == HD_KW_ATOMIC) {
            is_type = true;
        }
        /* An IDENT after `(` is only a cast if it's a typedef name or an enum
         * tag — otherwise it's a parenthesized expression like `(x)` or
         * `(x+1)`, NOT a cast `(Type)x`. Previously any leading IDENT was
         * treated as a type, so `(x)` was mis-tokenized as a cast and the
         * inner `x` was lost, causing "expected RPAREN, got IDENT". */
        if (tok == HD_TOK_IDENT) {
            const char *id = p->lex->tok.text;
            bool is_typedef = false, is_tag = false;
            for (int i = 0; i < p->n_typedefs; i++)
                if (strcmp(p->typedef_names[i], id) == 0) { is_typedef = true; is_type = true; break; }
            if (!is_type)
                for (int i = 0; i < p->n_named_types; i++)
                    if (strcmp(p->named_type_names[i], id) == 0) { is_tag = true; is_type = true; break; }
            /* The RPAREN/STAR disambiguation is ONLY for struct/union/enum TAGS:
             * a tag can be SHADOWED by a variable of the same name, so
             * `(s.b-8)` is an expression, not a cast. A typedef name is never
             * shadowed this way and its operand can be any expression (e.g.
             * `(fn)f`), so do NOT require RPAREN/STAR after a typedef. */
            if (is_type && is_tag) {
                int sp = p->lex->pos, sl = p->lex->line, sc = p->lex->col;
                advance(p);
                int nxt = peek(p);
                p->lex->pos = sp; p->lex->line = sl; p->lex->col = sc;
                hd_lex_next(p->lex);
                if (nxt != HD_TOK_RPAREN && nxt != HD_TOK_STAR) is_type = false;
            }
        }
        
        if (is_type) {
            /* This is a cast - parse the type */
            HDType *cast_type = parse_type(p);
            /* Handle pointer types in casts: (int*), (void*), etc. */
            while (peek(p) == HD_TOK_STAR) {
                advance(p);
                HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
                ptr->kind = HD_TYPE_PTR;
                ptr->base = cast_type;
                ptr->size = 8;
                cast_type = ptr;
            }
            expect(p, HD_TOK_RPAREN);

            /* Check for compound literal: (type){ initializer } */
            if (peek(p) == HD_TOK_LBRACE) {
                advance(p); /* consume { */
                /* Parse initializer list: expr1, expr2, ... or .field=val, ... */
                int elem_count = 0;
                int args_cap = 8;
                HDASTNode **elems = (HDASTNode **)calloc(sizeof(HDASTNode *), args_cap);
                char elem_field_names[64][HD_MAX_IDENT_LEN]; /* designated initializer field names */
                int elem_field_set[64]; /* 1 if this element has a designated field name */

                memset(elem_field_names, 0, sizeof(elem_field_names));
                memset(elem_field_set, 0, sizeof(elem_field_set));

                while (peek(p) != HD_TOK_RBRACE && elem_count < 64) {
                    /* Handle designated initializers: .field = expr */
                    if (peek(p) == HD_TOK_DOT) {
                        /* A designator is a PATH: `.f.a = 1` names the member `a`
                         * inside member `f`. Consuming only the first component
                         * left the parser at the second '.', which then failed
                         * with "expected expression". Collect the whole path,
                         * dot-separated, plus any [] subscripts. */
                        size_t off = 0;
                        elem_field_names[elem_count][0] = 0;
                        elem_field_set[elem_count] = 1;
                        while (peek(p) == HD_TOK_DOT) {
                            advance(p); /* . */
                            if (peek(p) != HD_TOK_IDENT) break;
                            if (off && off < HD_MAX_IDENT_LEN - 2)
                                elem_field_names[elem_count][off++] = '.';
                            size_t l = strlen(p->lex->tok.text);
                            if (off + l > HD_MAX_IDENT_LEN - 2) l = HD_MAX_IDENT_LEN - 2 - off;
                            memcpy(elem_field_names[elem_count] + off, p->lex->tok.text, l);
                            off += l;
                            elem_field_names[elem_count][off] = 0;
                            advance(p);
                            while (peek(p) == HD_TOK_LBRACKET) {
                                advance(p);
                                if (peek(p) != HD_TOK_RBRACKET) parse_expr(p);
                                expect(p, HD_TOK_RBRACKET);
                            }
                        }
                        if (peek(p) == HD_TOK_ASSIGN) advance(p); /* skip = */
                    }
                    HDASTNode *elem = parse_assign(p);  /* NOT parse_expr: parse_expr=parse_comma would eat the element-separator commas */
                    if (elem_count >= args_cap) {
                        args_cap *= 2;
                        elems = (HDASTNode **)realloc(elems, sizeof(HDASTNode *) * args_cap);
                    }
                    elems[elem_count++] = elem;
                    if (peek(p) == HD_TOK_COMMA) advance(p);
                }
                expect(p, HD_TOK_RBRACE);

                HDASTNode *cl = pnew(p, HD_AST_COMPOUND_LITERAL);
                cl->type = cast_type;
                cl->int_val = elem_count;
                cl->args = elems;
                cl->n_args = elem_count;
                cl->args_cap = args_cap;
                /* Store designated initializer field names in cl->str_val area */
                /* We use a different approach: store in the ident area of child nodes */
                for (int i = 0; i < elem_count; i++) {
                    if (elem_field_set[i] && elems[i]) {
                        strncpy(elems[i]->ident, elem_field_names[i], HD_MAX_IDENT_LEN - 1);
                    }
                }
                return cl;
            }

            HDASTNode *expr = parse_cast(p);  /* right-associative for nested casts */
            HDASTNode *n = pnew(p, HD_AST_CAST);
            n->child = expr;
            n->type = cast_type;
            return n;
        }
        /* Not a cast: restore to the `(` itself and parse as a normal
         * parenthesized expression via parse_postfix. parse_postfix calls
         * parse_primary's LPAREN case (which parses `(expr)` and returns the
         * inner node) and then applies trailing postfix (.field, [idx], ->)
         * — so `(*p).a` keeps `.a`. The caller's binop loop then applies
         * `*4` to `(2+3)*4`. saved_pos points PAST the `(` (the lexer
         * already consumed it), so rewind one char to land on `(`. */
        p->lex->pos = saved_pos - 1;
        p->lex->line = saved_line;
        p->lex->col = saved_col;
        hd_lex_next(p->lex);
        return parse_postfix(p);
    }
    return parse_unary(p);
}
static HDASTNode *parse_add(HDParser *p)      { return parse_binop(p, parse_mul, add_ops); }
static HDASTNode *parse_shift(HDParser *p)    { return parse_binop(p, parse_add, shift_ops); }
static HDASTNode *parse_cmp(HDParser *p) {
    /* HolyC chained comparison: "5<i<j+1<20" means "5<i && i<j+1 && j+1<20"
     * (HolyC.DD, "Allows 5<i<j+1<20 instead of 5<i && i<j+1 && j+1<20").
     * C's left-associative reading is a different, silently wrong program:
     * for i=2, `4<3<2` evaluates (4<3)<2 -> 1 under C but must be 0 here.
     * The middle operand is cloned because both comparisons own it. */
    HDASTNode *first = parse_shift(p);
    if (!first) return NULL;

    HDASTKind kind = 0;
    for (int i = 0; cmp_ops[i].tok != HD_TOK_EOF; i++)
        if (peek(p) == cmp_ops[i].tok) { kind = cmp_ops[i].ast; break; }
    if (!kind) return first;

    HDASTNode *chain = NULL;
    HDASTNode *prev = first;
    bool first_link = true;
    while (kind) {
        advance(p);
        HDASTNode *rhs = parse_shift(p);
        if (!rhs) { p->has_error = true; break; }
        HDASTNode *cmp = pnew(p, kind);
        cmp->left = first_link ? prev : hd_ast_clone(prev);
        cmp->right = rhs;
        if (!chain) {
            chain = cmp;
        } else {
            HDASTNode *and = pnew(p, HD_AST_AND);
            and->left = chain;
            and->right = cmp;
            chain = and;
        }
        first_link = false;
        prev = rhs;
        kind = 0;
        for (int i = 0; cmp_ops[i].tok != HD_TOK_EOF; i++)
            if (peek(p) == cmp_ops[i].tok) { kind = cmp_ops[i].ast; break; }
    }
    return chain ? chain : first;
}
static HDASTNode *parse_eq(HDParser *p)       { return parse_binop(p, parse_cmp, eq_ops); }
static HDASTNode *parse_bitand(HDParser *p)   { return parse_binop(p, parse_eq, bitand_ops); }
static HDASTNode *parse_bitxor(HDParser *p)   { return parse_binop(p, parse_bitand, bitxor_ops); }
static HDASTNode *parse_bitor(HDParser *p)    { return parse_binop(p, parse_bitxor, bitor_ops); }

/* logic_and, logic_or */
static HDASTNode *parse_logic_and(HDParser *p) {
    HDASTNode *left = parse_bitor(p);
    while (peek(p) == HD_TOK_AND) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_AND);
        n->left = left; n->right = parse_bitor(p);
        left = n;
    }
    return left;
}

/* Logical XOR (^^): between && and ||. Boolean operands, result 0/1. */
static HDASTNode *parse_logic_xor(HDParser *p) {
    HDASTNode *left = parse_logic_and(p);
    while (peek(p) == HD_TOK_LXOR) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_LXOR);
        n->left = left; n->right = parse_logic_and(p);
        left = n;
    }
    return left;
}

static HDASTNode *parse_logic_or(HDParser *p) {
    HDASTNode *left = parse_logic_xor(p);
    while (peek(p) == HD_TOK_OR) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_OR);
        n->left = left; n->right = parse_logic_xor(p);
        left = n;
    }
    return left;
}

/* -- Parse Ternary ------------------------------------------------ */

static HDASTNode *parse_ternary(HDParser *p) {
    HDASTNode *expr = parse_logic_or(p);
    if (peek(p) == HD_TOK_QUESTION) {
        advance(p);
        HDASTNode *n = pnew(p, HD_AST_TERNARY);
        n->cond = expr;
        /* The middle operand is a full expression (comma operator allowed);
         * the else operand is right-associative. */
        n->then_branch = parse_expr(p);
        expect(p, HD_TOK_COLON);
        n->else_branch = parse_ternary(p);
        return n;
    }
    return expr;
}

/* -- Parse Assignment --------------------------------------------- */

static HDASTNode *parse_assign(HDParser *p) {
    HDASTNode *left = parse_ternary(p);

    HDASTKind assign_kind = 0;
    switch (peek(p)) {
        case HD_TOK_ASSIGN:       assign_kind = HD_AST_ASSIGN; break;
        case HD_TOK_PLUS_ASSIGN:  assign_kind = HD_AST_ADD_ASSIGN; break;
        case HD_TOK_MINUS_ASSIGN: assign_kind = HD_AST_SUB_ASSIGN; break;
        case HD_TOK_STAR_ASSIGN:  assign_kind = HD_AST_MUL_ASSIGN; break;
        case HD_TOK_SLASH_ASSIGN: assign_kind = HD_AST_DIV_ASSIGN; break;
        case HD_TOK_PERCENT_ASSIGN: assign_kind = HD_AST_MOD_ASSIGN; break;
        case HD_TOK_SHL_ASSIGN:   assign_kind = HD_AST_SHL_ASSIGN; break;
        case HD_TOK_SHR_ASSIGN:   assign_kind = HD_AST_SHR_ASSIGN; break;
        case HD_TOK_AMP_ASSIGN:   assign_kind = HD_AST_AMP_ASSIGN; break;
        case HD_TOK_PIPE_ASSIGN:  assign_kind = HD_AST_PIPE_ASSIGN; break;
        case HD_TOK_CARET_ASSIGN: assign_kind = HD_AST_CARET_ASSIGN; break;
        default: return left;
    }

    advance(p);
    HDASTNode *n = pnew(p, assign_kind);
    n->left = left;
    n->right = parse_assign(p);
    /* The RHS sub-parse returns NULL for an unrecoverable token (an
     * "Unexpected character" from the lexer, say). Dereferencing it here is a
     * SIGSEGV on real kernel sources -- 9 of TempleOS's 475 .HC files crashed
     * the parser exactly this way. */
    if (!n->right) {
        p->has_error = true;
        parse_error(p, "expected expression after assignment");
        return NULL;
    }
    /* Inherit LHS type for compound assignment type conversion */
    n->type = left->type;
    return n;
}

/* -- Parse Expression --------------------------------------------- */

static HDASTNode *parse_expr(HDParser *p) {
    return parse_comma(p);
}

/* -- Parse Comma (lowest precedence binary) ------------------------ */

static HDASTNode *parse_comma(HDParser *p) {
    HDASTNode *left = parse_assign(p);
    while (left && peek(p) == HD_TOK_COMMA) {
        advance(p);
        HDASTNode *right = parse_assign(p);
        if (!right) { p->has_error = true; break; }   /* NULL RHS: do not deref */
        HDASTNode *n = pnew(p, HD_AST_COMMA);
        n->left = left;
        n->right = right;
        n->type = right->type; /* comma expr has type of right operand */
        left = n;
    }
    return left;
}

/* -- Parse Block -------------------------------------------------- */

HDASTNode *parse_block(HDParser *p) {
    expect(p, HD_TOK_LBRACE);
    HDASTNode *block = pnew(p, HD_AST_BLOCK);
    if (!block) { p->has_error = true; return NULL; }
    while (peek(p) != HD_TOK_RBRACE && peek(p) != HD_TOK_EOF) {
        int start_pos = p->lex->pos;
        /* Peek ahead: if the next non-statement token is '}', this is the
         * last statement in the block. Allow omitting the trailing semicolon
         * for expression statements (HolyD block-as-expression syntax). */
        hd_ast_add_stmt(block, parse_stmt(p));
        if (!p->has_error && p->lex->pos == start_pos) {
            parse_error(p, "unexpected token in block");
            break;
        }
        if (p->has_error) {
            /* If the error is a missing semicolon before '}', clear it —
             * the last statement in a block doesn't need one. A fatal error
             * (failed _Static_assert) is NOT clearable. */
            if (peek(p) == HD_TOK_RBRACE && !p->fatal_error) {
                p->has_error = false;
                p->n_errors = 0;
            } else {
                break;
            }
        }
    }
    expect(p, HD_TOK_RBRACE);
    return block;
}

HDASTNode *hd_parse_block(HDParser *p) {
    return parse_block(p);
}

/* -- Parse Statement ---------------------------------------------- */

static HDASTNode *parse_stmt(HDParser *p) {
    /* Null statement: ';' — just consume and return a no-op */
    if (peek(p) == HD_TOK_SEMI) {
        advance(p);
        return pnew(p, HD_AST_EXPR_STMT);  /* no-op expr stmt */
    }
    /* _Static_assert(constant, "msg") — compile-time assertion. If the constant
     * is a compile-time-known false, this is a compile ERROR. */
    if (peek(p) == HD_TOK_IDENT &&
        strcmp(p->lex->tok.text, "_Static_assert") == 0) {
        advance(p);                       /* consume _Static_assert */
        expect(p, HD_TOK_LPAREN);
        /* _Static_assert's first operand is an integer constant expression.
         * Read a bare integer literal directly (the common case); otherwise
         * parse the full expression and treat any constant-false as a failure. */
        long long cval = 0; int have_const = 0;
        if (peek(p) == HD_TOK_INT) {
            cval = p->lex->tok.int_val;
            have_const = 1;
        }
        HDASTNode *cond = parse_expr(p);
        /* optional string message */
        if (peek(p) == HD_TOK_STRING) advance(p);
        else if (peek(p) == HD_TOK_COMMA) { advance(p); if (peek(p) == HD_TOK_STRING) advance(p); }
        expect(p, HD_TOK_RPAREN);
        /* enforce: a compile-time-known false assertion fails to compile */
        if (have_const && cval == 0)
            parse_fatal(p, "static assertion failed");
        else if (!have_const && cond && cond->int_val == 0 &&
                 (cond->kind == HD_AST_INT_LIT || cond->kind == HD_AST_EQ ||
                  cond->kind == HD_AST_NE || cond->kind == HD_AST_LT ||
                  cond->kind == HD_AST_GT || cond->kind == HD_AST_LE ||
                  cond->kind == HD_AST_GE))
            parse_fatal(p, "static assertion failed");
        match(p, HD_TOK_SEMI);
        return pnew(p, HD_AST_EXPR_STMT);  /* no-op on success */
    }
    /* If statement */
    if (match(p, HD_KW_IF)) {
        HDASTNode *n = pnew(p, HD_AST_IF);
        expect(p, HD_TOK_LPAREN);
        n->cond = parse_expr(p);
        expect(p, HD_TOK_RPAREN);
        n->then_branch = parse_stmt(p);
        if (match(p, HD_KW_ELSE))
            n->else_branch = parse_stmt(p);
        return n;
    }

    /* While statement */
    if (match(p, HD_KW_WHILE)) {
        HDASTNode *n = pnew(p, HD_AST_WHILE);
        expect(p, HD_TOK_LPAREN);
        n->cond = parse_expr(p);
        expect(p, HD_TOK_RPAREN);
        n->body = parse_stmt(p);
        return n;
    }

    /* Do-while statement: do body while(cond); */
    if (match(p, HD_KW_DO)) {
        HDASTNode *n = pnew(p, HD_AST_DO_WHILE);
        n->body = parse_stmt(p);
        if (match(p, HD_KW_WHILE)) {
            expect(p, HD_TOK_LPAREN);
            n->cond = parse_expr(p);
            expect(p, HD_TOK_RPAREN);
        } else {
            n->cond = NULL;  /* infinite loop if no while-clause */
        }
        match(p, HD_TOK_SEMI);
        return n;
    }

    /* Switch statement: switch(expr) { case VAL: ... default: ... } */
    if (match(p, HD_KW_SWITCH)) {
        HDASTNode *n = pnew(p, HD_AST_SWITCH);
        /* HolyC `switch [] (expr)`: the [] marks the value is known in range so
         * the bounds check can be skipped. Accept the marker and compile as a
         * normal switch (correct for in-range values; the [] is a hint). */
        if (peek(p) == HD_TOK_LBRACKET) {
            advance(p); /* [ */
            if (peek(p) == HD_TOK_RBRACKET) advance(p); /* ] */
        }
        expect(p, HD_TOK_LPAREN);
        n->cond = parse_expr(p);
        expect(p, HD_TOK_RPAREN);
        /* Parse the body as a sequence of case/default labels + statements.
         * We collect case nodes (cond=value or NULL for default) in n->body's
         * stmts array. */
        HDASTNode *body = pnew(p, HD_AST_BLOCK);
        expect(p, HD_TOK_LBRACE);
        HDASTNode *current = NULL;   /* the case node being filled */
        int last_case_val = 0; bool last_case_valid = false;  /* for numberless `case:` auto-increment */
        while (peek(p) != HD_TOK_RBRACE && peek(p) != HD_TOK_EOF) {
            if (match(p, HD_KW_CASE)) {
                current = pnew(p, HD_AST_CASE);
                if (peek(p) == HD_TOK_COLON) {
                    /* Numberless `case:` auto-increments to the next higher int
                     * after the previous case (HolyC: "a no case number causes
                     * next higher int case"). 0 if there was no previous case. */
                    int val = last_case_valid ? last_case_val + 1 : 0;
                    current->cond = pnew(p, HD_AST_INT_LIT);
                    current->cond->int_val = val;
                    current->case_hi = NULL;
                    last_case_val = val; last_case_valid = true;
                } else {
                    current->cond = parse_expr(p);
                    if (peek(p) == HD_TOK_ELLIPSIS) {
                        advance(p);
                        current->case_hi = parse_expr(p);
                        /* last value for auto-increment = range HI (if literal) */
                        if (current->case_hi && current->case_hi->kind == HD_AST_INT_LIT) {
                            last_case_val = current->case_hi->int_val; last_case_valid = true;
                        }
                    } else if (current->cond && current->cond->kind == HD_AST_INT_LIT) {
                        last_case_val = current->cond->int_val; last_case_valid = true;
                    }
                }
                expect(p, HD_TOK_COLON);
                current->body = pnew(p, HD_AST_BLOCK);
                hd_ast_add_stmt(body, current);
            } else if (match(p, HD_KW_DEFAULT)) {
                expect(p, HD_TOK_COLON);
                current = pnew(p, HD_AST_CASE);
                current->cond = NULL;   /* default */
                current->body = pnew(p, HD_AST_BLOCK);
                hd_ast_add_stmt(body, current);
            } else {
                if (!current) {
                    parse_error(p, "statement before first case in switch");
                    break;
                }
                /* PROGRESS GUARD. A statement the parser cannot consume returns without
                 * advancing, and this loop then spins on the same token until the peek()
                 * liveness probe fires 20 million calls later -- which reports a byte
                 * position and nothing else. Corpora contain such constructs (a label, a
                 * HolyC idiom), so refuse the file BY NAME OF THE TOKEN instead of spinning. */
                size_t before = p->lex->pos;
                hd_ast_add_stmt(current->body, parse_stmt(p));
                /* An ERROR must leave the loop. A statement that failed without consuming
                 * anything (here: an expression statement ending in '{') left has_error set,
                 * the loop asked for the next statement at the same token, failed the same
                 * way, and spun forever -- PrsStmt.HC, the last unparseable file in the
                 * TempleOS corpus, was blocked on exactly this. Recovery belongs to the
                 * caller, which is what parse_block() already does. */
                if (p->has_error) break;
                if (p->lex->pos == before) {
                    char msg[160];
                    snprintf(msg, sizeof msg, "no progress parsing a statement in switch (token '%s')",
                             p->lex->tok.text ? p->lex->tok.text : "?");
                    parse_error(p, msg);
                    if (peek(p) != HD_TOK_EOF) advance(p);
                    break;
                }
            }
        }
        expect(p, HD_TOK_RBRACE);
        n->body = body;
        return n;
    }

    /* For statement */
    if (match(p, HD_KW_FOR)) {
        HDASTNode *n = pnew(p, HD_AST_FOR);
        expect(p, HD_TOK_LPAREN);
        /* C11 allows a DECLARATION in the for-init (`for(int i=0; ...)`)
         * which starts with a type keyword, not an expression. parse_expr
         * would fail on `int i=0` (HD_KW_I32 isn't an expr). Detect a
         * type-keyword start and route to hd_parse_decl instead. */
        HDTokenType itok = peek(p);
        bool type_start = (itok == HD_KW_I8 || itok == HD_KW_I16 ||
                           itok == HD_KW_I32 || itok == HD_KW_I64 ||
                           itok == HD_KW_U8  || itok == HD_KW_U16 ||
                           itok == HD_KW_U32 || itok == HD_KW_U64 ||
                           itok == HD_KW_F64 || itok == HD_KW_BOOL ||
                           itok == HD_KW_U0);
        if (type_start)
            n->init_expr = hd_parse_decl(p);   /* consumes decl + trailing ; */
        else if (peek(p) == HD_TOK_SEMI) {
            n->init_expr = NULL;               /* empty init: for(; ...) */
            expect(p, HD_TOK_SEMI);            /* consume the ; */
        } else {
            n->init_expr = parse_expr(p);
            expect(p, HD_TOK_SEMI);
        }
        /* Null condition: for(; ;) — infinite loop */
        if (peek(p) == HD_TOK_SEMI) {
            n->cond = NULL;  /* NULL cond = infinite loop */
            advance(p);  /* consume ; */
        } else {
            n->cond = parse_expr(p);
            expect(p, HD_TOK_SEMI);
        }
        /* Null update: for(;;) */
        if (peek(p) == HD_TOK_RPAREN) {
            n->update = NULL;
        } else {
            n->update = parse_expr(p);
        }
        expect(p, HD_TOK_RPAREN);
        n->body = parse_stmt(p);
        return n;
    }

    /* Return statement */
    if (match(p, HD_KW_RETURN)) {
        HDASTNode *n = pnew(p, HD_AST_RETURN);
        if (peek(p) != HD_TOK_SEMI)
            n->child = parse_expr(p);
        expect(p, HD_TOK_SEMI);
        return n;
    }

    /* Break */
    if (match(p, HD_KW_BREAK)) {
        expect(p, HD_TOK_SEMI);
        return pnew(p, HD_AST_BREAK);
    }

    /* Continue */
    if (match(p, HD_KW_CONTINUE)) {
        expect(p, HD_TOK_SEMI);
        return pnew(p, HD_AST_CONTINUE);
    }

    /* goto label; */
    if (match(p, HD_KW_GOTO)) {
        HDASTNode *n = pnew(p, HD_AST_GOTO);
        if (peek(p) != HD_TOK_IDENT) {
            parse_error(p, "goto requires a label name");
            return n;
        }
        strncpy(n->ident, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
        advance(p);
        expect(p, HD_TOK_SEMI);
        return n;
    }

    /* Label: `ident:` — a statement label. Detect by peeking the token
     * after the current IDENT. We save the whole token + lexer position,
     * advance, and restore by direct assignment (a pos-restore + re-lex
     * lands on the wrong char because lex->pos mid-token points past the
     * token — same trap as sizeof). */
    if (peek(p) == HD_TOK_IDENT) {
        HDToken saved_tok = p->lex->tok;
        int saved_pos = p->lex->pos;
        advance(p);              /* ident */
        bool is_label = (peek(p) == HD_TOK_COLON);
        if (is_label) {
            HDASTNode *n = pnew(p, HD_AST_LABEL);
            strncpy(n->ident, saved_tok.text, HD_MAX_IDENT_LEN - 1);
            advance(p);          /* : */
            /* Attach the following statement to the label */
            HDASTNode *body = parse_stmt(p);
            if (body) {
                n->body = body;
            }
            return n;
        }
        /* not a label: restore token + position to before `ident` */
        p->lex->tok = saved_tok;
        p->lex->pos = saved_pos;
    }

    /* Block */
    if (peek(p) == HD_TOK_LBRACE) {
        return parse_block(p);
    }

    /* Variable declaration (type followed by ident) */
    {
        HDTokenType _t = peek(p);
        if ((_t >= HD_KW_I0 && _t <= HD_KW_VOLATILE) || _t == HD_KW_ATOMIC) {
            return hd_parse_decl(p);
        }
    }

    /* A typedef'd name IS a type — `Point p;` is a decl. */
    if (peek(p) == HD_TOK_IDENT) {
        for (int i = 0; i < p->n_typedefs; i++) {
            if (strcmp(p->typedef_names[i], p->lex->tok.text) == 0)
                return hd_parse_decl(p);
        }
        /* Also treat enum-constant idents as constants (PARSE as const decl
         * so the codegen records them as module-level globals). */
        for (int i = 0; i < p->n_enum_consts; i++) {
            if (strcmp(p->enum_const_names[i], p->lex->tok.text) == 0)
                return hd_parse_decl(p);
        }
    }

    /* Expression statement */
    HDASTNode *expr = parse_expr(p);
    expect(p, HD_TOK_SEMI);
    HDASTNode *n = pnew(p, HD_AST_EXPR_STMT);
    n->child = expr;
    return n;
}

/* -- Parse Declaration -------------------------------------------- */

HDASTNode *hd_parse_decl(HDParser *p) {
    /* Handle `typedef`: `typedef <type> <name>;` — parse the type, take the
     * name, register it in the typedef registry so later declarations use it
     * as a type. Returns a no-op decl node. */
    if (match(p, HD_KW_TYPEDEF)) {
        HDType *base = parse_type(p);

        /* Declarator after the base type. The original path only accepted a
         * bare IDENT name, so `typedef I64 (*fn)(I64)` / `typedef I64 *p`
         * left peek != IDENT and the typedef was silently dropped (n_typedefs
         * stayed 0), which later made `(fn)f` parse as a parenthesized
         * expression instead of a cast. Mirror the non-typedef declarator
         * handling (lines 2283-2360) so pointer / function-pointer /
         * pointer-to-array typedef names are registered. */
        char tdname[HD_MAX_IDENT_LEN];
        tdname[0] = '\0';
        if (peek(p) == HD_TOK_STAR) {
            advance(p); /* * */
            if (peek(p) != HD_TOK_IDENT) { parse_error(p, "expected ident after '*' in typedef"); return NULL; }
            strncpy(tdname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1); tdname[HD_MAX_IDENT_LEN - 1] = '\0';
            advance(p); /* name */
            HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
            ptr->kind = HD_TYPE_PTR; ptr->base = base; ptr->size = 8; base = ptr;
        } else if (peek(p) == HD_TOK_LPAREN) {
            int sp = p->lex->pos, sl = p->lex->line, sc = p->lex->col;
            advance(p); /* ( */
            if (peek(p) == HD_TOK_STAR) {
                /* (*name)(params) function pointer, or (*name)[N] pointer-to-array */
                advance(p); /* * */
                if (peek(p) != HD_TOK_IDENT) { parse_error(p, "expected ident after '(*' in typedef"); return NULL; }
                strncpy(tdname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1); tdname[HD_MAX_IDENT_LEN - 1] = '\0';
                advance(p); /* name */
                expect(p, HD_TOK_RPAREN); /* ) */
                if (peek(p) == HD_TOK_LPAREN) {
                    /* function pointer (*name)(params) */
                    advance(p); /* ( */
                    HDType *fn_type = (HDType *)calloc(1, sizeof(HDType));
                    fn_type->kind = HD_TYPE_FUNC;
                    fn_type->param_types = (HDType **)calloc(HD_MAX_PARAMS, sizeof(HDType *));
                    fn_type->n_params = 0;
                    if (peek(p) != HD_TOK_RPAREN) {
                        while (fn_type->n_params < HD_MAX_PARAMS && peek(p) != HD_TOK_RPAREN) {
                            HDType *pt = parse_type(p);
                            if (peek(p) == HD_TOK_IDENT) advance(p); /* skip param name */
                            fn_type->param_types[fn_type->n_params] = pt;
                            fn_type->n_params++;
                            if (peek(p) == HD_TOK_COMMA) { advance(p); continue; }
                            break;
                        }
                    }
                    expect(p, HD_TOK_RPAREN); /* ) */
                    HDType *fpt = (HDType *)calloc(1, sizeof(HDType));
                    fpt->kind = HD_TYPE_PTR; fpt->base = fn_type; fpt->size = 8;
                    base = fpt;
                } else if (peek(p) == HD_TOK_LBRACKET) {
                    /* (*name)[N] — pointer to (multi-dim) array */
                    int dims[16], nd = 0;
                    while (peek(p) == HD_TOK_LBRACKET && nd < 16) {
                        advance(p); /* [ */
                        int asz = 0;
                        if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                        expect(p, HD_TOK_RBRACKET);
                        dims[nd++] = asz;
                    }
                    HDType *inner = base;
                    for (int di = nd - 1; di >= 0; di--) {
                        HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                        arr->kind = HD_TYPE_ARRAY; arr->base = inner;
                        arr->array_size = dims[di];
                        arr->size = (dims[di] > 0) ? hd_type_size(inner) * dims[di] : hd_type_size(inner);
                        inner = arr;
                    }
                    HDType *pta = (HDType *)calloc(1, sizeof(HDType));
                    pta->kind = HD_TYPE_PTR; pta->base = inner; pta->size = 8;
                    base = pta;
                } else {
                    /* (*name) with no params/array — plain pointer */
                    HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
                    ptr->kind = HD_TYPE_PTR; ptr->base = base; ptr->size = 8; base = ptr;
                }
            } else {
                /* (name) — backtrack, plain name */
                p->lex->pos = sp; p->lex->line = sl; p->lex->col = sc;
                hd_lex_next(p->lex);
                if (peek(p) != HD_TOK_IDENT) { parse_error(p, "expected identifier in typedef"); return NULL; }
                strncpy(tdname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1); tdname[HD_MAX_IDENT_LEN - 1] = '\0';
                advance(p);
            }
        } else if (peek(p) == HD_TOK_IDENT) {
            strncpy(tdname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1); tdname[HD_MAX_IDENT_LEN - 1] = '\0';
            advance(p);
        } else {
            parse_error(p, "expected typedef name");
            return NULL;
        }

        if (p->n_typedefs < 64) {
            strncpy(p->typedef_names[p->n_typedefs], tdname, HD_MAX_IDENT_LEN - 1);
            p->typedef_types[p->n_typedefs] = base;
            p->n_typedefs++;
        }
        /* Array suffix on the name: `typedef int arr_t[i]` / `[N]` (VLA if
         * size is a variable). Wrap the base type in an ARRAY type. */
        while (peek(p) == HD_TOK_LBRACKET) {
            advance(p);
            HDType *arr = (HDType *)calloc(1, sizeof(HDType));
            arr->kind = HD_TYPE_ARRAY;
            arr->base = base;
            if (peek(p) == HD_TOK_INT) {
                arr->array_size = (int)p->lex->tok.int_val;
                advance(p);
            } else {
                arr->array_size = 0;   /* variable-length (VLA) */
                if (peek(p) != HD_TOK_RBRACKET) parse_expr(p);
            }
            arr->size = hd_type_size(base) * (arr->array_size > 0 ? arr->array_size : 1);
            base = arr;
            /* update the typedef registry entry to the array type */
            p->typedef_types[p->n_typedefs - 1] = base;
            expect(p, HD_TOK_RBRACKET);
        }
        expect(p, HD_TOK_SEMI);
        HDASTNode *n = pnew(p, HD_AST_STRUCT_DECL); /* no-op */
        n->type = base;
        /* For typedef'd structs/unions with empty tag, set the ident
         * so the MIR generator can register the type by name */
        if (base->kind == HD_TYPE_STRUCT || base->kind == HD_TYPE_UNION) {
            if (base->name[0] == '\0') {
                strncpy(base->name, tdname, HD_MAX_IDENT_LEN - 1);
            }
            strncpy(n->ident, base->name, HD_MAX_IDENT_LEN - 1);
        }
        return n;
    }

    /* Handle `static` storage class: mark the declaration as static so the
     * MIR generator can allocate it in global memory with a guard variable
     * for one-time initialization. */
    if (match(p, HD_KW_STATIC)) {
        HDASTNode *decl = hd_parse_decl(p);
        if (decl && decl->kind == HD_AST_VAR_DECL)
            decl->is_static = 1;
        return decl;
    }

    /* Handle `const`/`volatile`/`_Atomic` qualifiers: strip and parse as normal decl.
     * These affect type checking which the JIT doesn't enforce. */
    if (match(p, HD_KW_CONST) || match(p, HD_KW_VOLATILE) || match(p, HD_KW_ATOMIC)) {
        return hd_parse_decl(p);
    }

    /* Handle extern declarations: extern "C" func(...) or extern type name; */
    if (match(p, HD_KW_EXTERN)) {
        /* Check for extern "C" function declaration */
        if (peek(p) == HD_TOK_STRING) {
        /* Expect "C" string literal */
        if (!match(p, HD_TOK_STRING)) {
            parse_error(p, "expected extern string literal (e.g., \"C\")");
            return NULL;
        }
        /* Verify it's "C" */
        if (strcmp(p->lex->tok.text, "\"C\"") != 0 && strcmp(p->lex->tok.text, "C") != 0) {
            parse_error(p, "only extern \"C\" is supported");
            return NULL;
        }

        /* Parse return type */
        HDType *ret_type = parse_type(p);
        if (!ret_type) {
            parse_error(p, "expected return type after extern \"C\"");
            return NULL;
        }

        /* Expect function name */
        if (peek(p) != HD_TOK_IDENT) {
            parse_error(p, "expected function name");
            return NULL;
        }
        char func_name[HD_MAX_IDENT_LEN];
        strncpy(func_name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
        advance(p);

        /* Expect ( for parameters */
        expect(p, HD_TOK_LPAREN);

        /* Create extern declaration AST node */
        HDASTNode *ext = pnew(p, HD_AST_EXTERN_DECL);
        ext->extern_ret_type = ret_type;
        strncpy(ext->extern_c_name, func_name, HD_MAX_IDENT_LEN - 1);
        ext->extern_n_params = 0;

        /* Parse parameters */
        int pi = 0;
        if (peek(p) != HD_TOK_RPAREN) {
            /* `void` alone means zero parameters */
            if (peek(p) == HD_KW_U0 && p->lex->pos < (int)strlen(p->lex->src)) {
                /* Look ahead: is the next non-void token ')'? */
                int saved_pos = p->lex->pos;
                advance(p); /* consume void */
                if (peek(p) == HD_TOK_RPAREN) {
                    advance(p); /* consume ) */
                    ext->extern_n_params = 0;
                    goto done_extern_params;
                }
                /* Not void ) — rewind */
                p->lex->pos = saved_pos;
            }
            ext->extern_param_types[pi] = parse_type(p);
            if (peek(p) == HD_TOK_IDENT) {
                /* Skip parameter name */
                advance(p);
            }
            pi++;
            while (match(p, HD_TOK_COMMA) && pi < HD_MAX_PARAMS) {
                ext->extern_param_types[pi] = parse_type(p);
                if (peek(p) == HD_TOK_IDENT) {
                    advance(p);
                }
                pi++;
            }
        }
        ext->extern_n_params = pi;

        expect(p, HD_TOK_RPAREN);

done_extern_params:

        /* Optional -> ret_type for explicit return type */
        if (match(p, HD_TOK_ARROW)) {
            HDType *explicit_ret = parse_type(p);
            if (explicit_ret) ext->extern_ret_type = explicit_ret;
        }

        expect(p, HD_TOK_SEMI);
        return ext;
        } /* end extern "C" */
        /* extern variable declaration: extern type name; */
        HDASTNode *decl = hd_parse_decl(p);
        if (decl && decl->kind == HD_AST_VAR_DECL) {
            decl->is_extern = 1;
        }
        return decl;
    }

    HDType *type = parse_type(p);

    /* Handle storage class specifiers after type: "int static long x" */
    int is_static = 0, is_extern = 0;
    while (peek(p) == HD_KW_STATIC || peek(p) == HD_KW_EXTERN) {
        if (match(p, HD_KW_STATIC)) { is_static = 1; }
        else if (match(p, HD_KW_EXTERN)) { is_extern = 1; }
        /* After static/extern, there may be more type specifiers like "long" */
        if (peek(p) >= HD_KW_I0 && peek(p) <= HD_KW_VOLATILE) {
            type = parse_type(p);
        }
    }

    /* Check if this is a struct/union/enum type definition without a variable name */
    if (type->kind == HD_TYPE_STRUCT || type->kind == HD_TYPE_UNION || type->kind == HD_TYPE_ENUM) {
        if (peek(p) == HD_TOK_SEMI) {
            /* Type definition like "struct Point { ... };"
             * For an ENUM, also emit the enumerator constants as module-level
             * globals so `int c = GREEN;` resolves GREEN to 1. */
            advance(p);
            HDASTNode *n = pnew(p, type->kind == HD_TYPE_ENUM ? HD_AST_BLOCK : HD_AST_STRUCT_DECL);
            n->type = type;
            if (type->kind == HD_TYPE_ENUM && p->n_enum_consts > 0) {
                /* build a BLOCK: enum decl + one const VAR_DECL per enumerator */
                int nconsts = p->n_enum_consts;
                /* NOTE: do NOT clear n_enum_consts — later declarations may
                 * reference these enum constants (e.g. `enum Color c = GREEN;`).
                 * The constants remain available for lookup. */
                for (int c = 0; c < nconsts; c++) {
                    HDASTNode *vd = pnew(p, HD_AST_VAR_DECL);
                    strncpy(vd->ident, p->enum_const_names[c], HD_MAX_IDENT_LEN - 1);
                    HDASTNode *init = pnew(p, HD_AST_INT_LIT);
                    init->int_val = p->enum_const_vals[c];
                    vd->init = init;
                    vd->type = type;
                    hd_ast_add_stmt(n, vd);
                }
                HDASTNode *ed = pnew(p, HD_AST_STRUCT_DECL);
                ed->type = type;
                hd_ast_add_stmt(n, ed);
            }
            return n;
        }
    }

    if (peek(p) != HD_TOK_IDENT && peek(p) != HD_TOK_STAR && peek(p) != HD_TOK_LPAREN) {
        parse_error_tok(p, "expected identifier");
        return NULL;
    }

    int is_func_ptr = 0;
    /* Declarator parsing — three forms we support:
     *   int *p           → is_ptr=1, plain pointer var
     *   int (*p)(a,b)    → is_func_ptr=1, pointer-to-function var
     *   int name(a,b)    → FUNC_DECL (handled below by peek==LPAREN check)
     *   int name         → plain var
     * Parenthesized `(name)` for plain function decls is uncommon and
     * treated as identical to the non-paren form. */
    int is_ptr = 0;
    int is_ptr_to_array = 0;  /* `int (*p)[N]` — pointer to array (type already built) */
    char name[HD_MAX_IDENT_LEN];

    if (peek(p) == HD_TOK_STAR) {
        /* `int *p` — simple pointer */
        is_ptr = 1;
        advance(p); /* * */
        if (peek(p) != HD_TOK_IDENT) {
            parse_error(p, "expected ident after '*'");
            return NULL;
        }
        strncpy(name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
        name[HD_MAX_IDENT_LEN - 1] = '\0';
        advance(p); /* name */
    } else if (peek(p) == HD_TOK_LPAREN) {
        /* Could be `(*name)(params)` (function pointer) or `(name)` (fn decl).
         * Lookahead: the token after '(' tells us which. */
        int saved_pos = p->lex->pos;
        advance(p); /* ( */
        if (peek(p) == HD_TOK_STAR) {
            /* `(*name)` — function pointer declarator */
            advance(p); /* * */
            if (peek(p) != HD_TOK_IDENT) {
                parse_error(p, "expected ident after '(*'");
                return NULL;
            }
            strncpy(name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
            name[HD_MAX_IDENT_LEN - 1] = '\0';
            advance(p); /* name */
            expect(p, HD_TOK_RPAREN);
            if (peek(p) == HD_TOK_LPAREN) {
                is_func_ptr = 1;
            } else if (peek(p) == HD_TOK_LBRACKET) {
                /* `(*p)[N]` or `(*p)[N][M]...` — pointer to (multi-dim) array.
                 * Build PTR(ARRAY(...)) directly; the generic array-declarator
                 * path would wrongly produce ARRAY(PTR(base), N). Consume ALL
                 * bracket dims so `double (*p)[3][5]` parses (was: one [N]
                 * only, leaving the second [5] unconsumed -> parse failure). */
                is_ptr_to_array = 1;
                HDType *inner = type;
                int dims[16], nd = 0;
                while (peek(p) == HD_TOK_LBRACKET && nd < 16) {
                    advance(p); /* [ */
                    int asz = 0;
                    if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                    else if (peek(p) == HD_TOK_CHAR) { asz = (int)p->lex->tok.int_val; advance(p); }
                    expect(p, HD_TOK_RBRACKET);
                    dims[nd++] = asz;
                }
                /* Build nested arrays from the innermost dim outward. */
                for (int di = nd - 1; di >= 0; di--) {
                    HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                    arr->kind = HD_TYPE_ARRAY;
                    arr->base = inner;
                    arr->array_size = dims[di];
                    arr->size = (dims[di] > 0) ? hd_type_size(inner) * dims[di]
                                               : hd_type_size(inner);
                    inner = arr;
                }
                HDType *pt = (HDType *)calloc(1, sizeof(HDType));
                pt->kind = HD_TYPE_PTR;
                pt->base = inner;
                pt->size = 8;
                type = pt;
            } else {
                /* `(*p)` with no params — treat as plain pointer */
                is_ptr = 1;
            }
        } else {
            /* `(name)` — backtrack, treat as plain name (func decl or var) */
            p->lex->pos = saved_pos;
            p->lex->line = 0;
            hd_lex_next(p->lex);
            if (peek(p) != HD_TOK_IDENT) {
                parse_error_tok(p, "expected identifier");
                return NULL;
            }
            strncpy(name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
            name[HD_MAX_IDENT_LEN - 1] = '\0';
            advance(p); /* name */
        }
    } else {
        /* Plain: `int name` or `int name(params)` */
        /* Type-only declaration: `struct S { int x; };`, `enum E {...};`, or a
         * stray `int;`. There is no declarator to name, and reporting
         * "expected identifier" here was the single largest diagnostic class. */
        if (peek(p) == HD_TOK_SEMI) {
            advance(p);
            HDASTNode *empty = pnew(p, HD_AST_BLOCK);
            empty->no_scope_pop = 1;
            return empty;
        }
        if (peek(p) != HD_TOK_IDENT) {
            parse_error_tok(p, "expected identifier");
            return NULL;
        }
        strncpy(name, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
        name[HD_MAX_IDENT_LEN - 1] = '\0';
        advance(p); /* name */

        /* Function definition: `int name(params) { body }` — NOT a function
         * pointer variable (`int (*name)(params)` is handled by is_func_ptr).
         * Codegen already emits HD_AST_FUNC_DECL bodies, so parsing them makes
         * real C programs (and the gauntlet's `int main(){...}` TUs) build. */
        if (peek(p) == HD_TOK_LPAREN && !is_func_ptr) {
            HDASTNode *fn = pnew(p, HD_AST_FUNC_DECL);
            fn->type = type;
            strncpy(fn->ident, name, HD_MAX_IDENT_LEN - 1);
            fn->n_params = 0;
            int fn_params_void_consumed = 0;  /* set when (void) consumed ')' */
            advance(p); /* ( */
            /* `void` alone in the param list means zero parameters: `int foo(void)`.
             * Without this, `void` is parsed as a parameter *type* (HD_TYPE_VOID)
             * and the function gets a spurious first parameter that corrupts the
             * argument registers and memory allocation. */
            if (peek(p) == HD_KW_U0) {
                advance(p); /* consume void */
                if (peek(p) == HD_TOK_RPAREN) {
                    advance(p); /* consume ) */
                    fn->n_params = 0;
                    fn_params_void_consumed = 1;
                    goto done_params;
                }
                /* Not `void )` — it's a parameter named or typed with void.
                 * Put the token back by re-parsing from the saved position. */
                /* We already consumed `void`; fall through to normal parsing
                 * which will treat it as a parameter type. */
            }
            /* Handle variadic: `void f(...)` or `void f(int n, ...)`. The `...`
             * (HD_TOK_ELLIPSIS) marks the end of fixed parameters. */
            if (peek(p) == HD_TOK_ELLIPSIS) {
                advance(p); /* consume ... */
                fn->n_params = 0; /* variadic — params handled at runtime */
                fn->is_variadic = 1;
                expect(p, HD_TOK_RPAREN);
                fn_params_void_consumed = 1;
                goto done_params;
            }
            if (peek(p) != HD_TOK_RPAREN) {
                /* K&R detection: a bare identifier (not a type keyword) as the
                 * first parameter means an old-style definition
                 * `int f(a, b) int a; int b; { }`. Collect the names, then the
                 * caller parses the declaration list after ')'. */
                int first_is_typedef = 0;
                if (peek(p) == HD_TOK_IDENT) {
                    const char *pid = p->lex->tok.text;
                    for (int ti = 0; ti < p->n_typedefs; ti++)
                        if (strcmp(p->typedef_names[ti], pid) == 0) { first_is_typedef = 1; break; }
                }
                if (peek(p) == HD_TOK_IDENT && !first_is_typedef) {
                    fn->is_knr = 1;
                    while (fn->n_params < HD_MAX_PARAMS) {
                        if (peek(p) != HD_TOK_IDENT) break;
                        strncpy(fn->param_names[fn->n_params], p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                        fn->param_names[fn->n_params][HD_MAX_IDENT_LEN - 1] = '\0';
                        fn->param_types[fn->n_params] = NULL;  /* filled from decl list */
                        advance(p);
                        fn->n_params++;
                        if (peek(p) == HD_TOK_COMMA) { advance(p); continue; }
                        break;
                    }
                    goto done_params;   /* skip normal param parsing */
                }
                HDType *pt = parse_type(p);
                char pname[HD_MAX_IDENT_LEN] = {0};
                /* Detect function pointer parameter by scanning source for '(*'
                 * pattern. This avoids backtracking issues with the lexer. */
                if (peek(p) == HD_TOK_LPAREN && p->lex->pos < (int)strlen(p->lex->src) && p->lex->src[p->lex->pos] == '*') {
                    /* Function pointer: type(*name)(params) — skip the whole thing */
                    /* Skip (* */
                    advance(p); /* ( */
                    advance(p); /* * */
                    if (peek(p) == HD_TOK_IDENT) {
                        strncpy(pname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                        advance(p);
                    }
                    expect(p, HD_TOK_RPAREN);
                    if (peek(p) == HD_TOK_LBRACKET) {
                        /* (*name)[N][M]... — pointer to (multi-dim) array, NOT a
                         * function pointer. Build PTR(ARRAY(...)); consuming the
                         * dims here prevents them being mis-parsed (which left
                         * the param typed as a bare double* and broke
                         * double(*)[N] param subtraction / sizeof). */
                        int pdims[16], pnd = 0;
                        while (peek(p) == HD_TOK_LBRACKET && pnd < 16) {
                            advance(p);
                            int asz = 0;
                            if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                            expect(p, HD_TOK_RBRACKET);
                            pdims[pnd++] = asz;
                        }
                        HDType *pinner = pt;
                        for (int di = pnd - 1; di >= 0; di--) {
                            HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                            arr->kind = HD_TYPE_ARRAY;
                            arr->base = pinner;
                            arr->array_size = pdims[di];
                            arr->size = (pdims[di] > 0) ? hd_type_size(pinner) * pdims[di]
                                                        : hd_type_size(pinner);
                            pinner = arr;
                        }
                        HDType *pta = (HDType *)calloc(1, sizeof(HDType));
                        pta->kind = HD_TYPE_PTR;
                        pta->base = pinner;
                        pta->size = 8;
                        pt = pta;
                        goto param_type_done;
                    }
                    /* Skip parameter list (params) */
                    if (peek(p) == HD_TOK_LPAREN) {
                        advance(p);
                        int depth = 1;
                        while (depth > 0 && peek(p) != HD_TOK_EOF) {
                            if (peek(p) == HD_TOK_LPAREN) depth++;
                            else if (peek(p) == HD_TOK_RPAREN) depth--;
                            if (depth > 0) advance(p);
                        }
                        if (peek(p) == HD_TOK_RPAREN) advance(p);
                    }
                    /* Build function pointer type */
                    HDType *fn_type = (HDType *)calloc(1, sizeof(HDType));
                    fn_type->kind = HD_TYPE_FUNC;
                    fn_type->param_types = (HDType **)calloc(HD_MAX_PARAMS, sizeof(HDType *));
                    fn_type->n_params = 0;
                    HDType *fpt = (HDType *)calloc(1, sizeof(HDType));
                    fpt->kind = HD_TYPE_PTR;
                    fpt->base = fn_type;
                    fpt->size = 8;
                    pt = fpt;
                } else if (peek(p) == HD_TOK_IDENT) {
                    strncpy(pname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                    advance(p);
                }
                /* Parse optional array dimensions: int a[5] -> adjust to pointer */
                /* For multi-dimensional: int a[2][3] -> int (*a)[3] */
                if (peek(p) == HD_TOK_LBRACKET) {
                    /* Collect all dimension tokens first */
                    int dims[8];
                    int ndims = 0;
                    while (peek(p) == HD_TOK_LBRACKET && ndims < 8) {
                        advance(p); /* [ */
                        if (peek(p) == HD_TOK_INT) {
                            dims[ndims++] = p->lex->tok.int_val;
                            advance(p);
                        } else if (peek(p) == HD_TOK_IDENT) {
                            dims[ndims++] = 0; /* variable-length, treat as 0 */
                            advance(p);
                        } else {
                            dims[ndims++] = 0; /* empty [] */
                        }
                        expect(p, HD_TOK_RBRACKET);
                    }
                    /* Build type from innermost dimension outward.
                     * int a[2][3] -> PTR(ARRAY(I32, 3))
                     * int a[5] -> PTR(I32) */
                    HDType *inner = pt;
                    for (int di = ndims - 1; di >= 1; di--) {
                        HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                        arr->kind = HD_TYPE_ARRAY;
                        arr->base = inner;
                        arr->array_size = dims[di];
                        arr->size = hd_type_size(inner) * dims[di];
                        inner = arr;
                    }
                    /* Outermost dimension becomes pointer */
                    HDType *ptr = (HDType *)calloc(1, sizeof(HDType));
                    ptr->kind = HD_TYPE_PTR;
                    ptr->base = inner;
                    ptr->size = 8;
                    pt = ptr;
                }
                param_type_done:
                if (match(p, HD_TOK_ASSIGN)) fn->param_defaults[fn->n_params] = parse_assign(p);
                fn->param_types[fn->n_params] = pt;
                strncpy(fn->param_names[fn->n_params], pname, HD_MAX_IDENT_LEN - 1);
                fn->n_params++;
                while (match(p, HD_TOK_COMMA) && fn->n_params < HD_MAX_PARAMS) {
                    /* Handle variadic: `void f(int n, ...)`. The fixed params
                     * parsed BEFORE the `...` are real parameters and MUST be
                     * kept (n_params already counts them) — resetting to 0
                     * here discards them and the callee never binds them. */
                    if (peek(p) == HD_TOK_ELLIPSIS) {
                        advance(p);
                        fn->is_variadic = 1;
                        expect(p, HD_TOK_RPAREN);
                        fn_params_void_consumed = 1;
                        goto done_params;
                    }
                    pt = parse_type(p);
                    pname[0] = '\0';
                    /* Check for function pointer / pointer-to-array in subsequent
                     * params. `(*name)(...)` is a function pointer; `(*name)[N]...`
                     * is a pointer to (multi-dim) array. Distinguish by the token
                     * after `(*name)`. */
                    if (peek(p) == HD_TOK_LPAREN && p->lex->pos < (int)strlen(p->lex->src) && p->lex->src[p->lex->pos] == '*') {
                        advance(p); /* ( */
                        advance(p); /* * */
                        if (peek(p) == HD_TOK_IDENT) {
                            strncpy(pname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                            pname[HD_MAX_IDENT_LEN - 1] = '\0';
                            advance(p);
                        }
                        expect(p, HD_TOK_RPAREN);
                        if (peek(p) == HD_TOK_LBRACKET) {
                            /* (*name)[N][M]... — pointer to (multi-dim) array. */
                            int pdims[16], pnd = 0;
                            while (peek(p) == HD_TOK_LBRACKET && pnd < 16) {
                                advance(p);
                                int asz = 0;
                                if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                                expect(p, HD_TOK_RBRACKET);
                                pdims[pnd++] = asz;
                            }
                            HDType *pinner = pt;
                            for (int di = pnd - 1; di >= 0; di--) {
                                HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                                arr->kind = HD_TYPE_ARRAY;
                                arr->base = pinner;
                                arr->array_size = pdims[di];
                                arr->size = (pdims[di] > 0) ? hd_type_size(pinner) * pdims[di]
                                                            : hd_type_size(pinner);
                                pinner = arr;
                            }
                            HDType *pta = (HDType *)calloc(1, sizeof(HDType));
                            pta->kind = HD_TYPE_PTR;
                            pta->base = pinner;
                            pta->size = 8;
                            pt = pta;
                        } else {
                            /* function pointer: skip the param list */
                            if (peek(p) == HD_TOK_LPAREN) {
                                advance(p);
                                int depth2 = 1;
                                while (depth2 > 0 && peek(p) != HD_TOK_EOF) {
                                    if (peek(p) == HD_TOK_LPAREN) depth2++;
                                    else if (peek(p) == HD_TOK_RPAREN) depth2--;
                                    if (depth2 > 0) advance(p);
                                }
                                if (peek(p) == HD_TOK_RPAREN) advance(p);
                            }
                            HDType *fn2 = (HDType *)calloc(1, sizeof(HDType));
                            fn2->kind = HD_TYPE_FUNC;
                            fn2->param_types = (HDType **)calloc(HD_MAX_PARAMS, sizeof(HDType *));
                            fn2->n_params = 0;
                            HDType *fpt2 = (HDType *)calloc(1, sizeof(HDType));
                            fpt2->kind = HD_TYPE_PTR;
                            fpt2->base = fn2;
                            fpt2->size = 8;
                            pt = fpt2;
                        }
                    } else if (peek(p) == HD_TOK_IDENT) {
                        strncpy(pname, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                        advance(p);
                    }
                    /* Array dimensions on a NON-first parameter: `int a, int b[5]`
                     * or `int n, int arr[]`. parse_type read only the base type;
                     * consume the [N] dims here and convert the param to a
                     * pointer (C array-parameter decay), mirroring the first
                     * parameter's handling above. Without this the trailing []
                     * is left unconsumed and expect(RPAREN) fails. */
                    if (peek(p) == HD_TOK_LBRACKET) {
                        int dims2[8], nd2 = 0;
                        while (peek(p) == HD_TOK_LBRACKET && nd2 < 8) {
                            advance(p);
                            if (peek(p) == HD_TOK_INT) { dims2[nd2++] = (int)p->lex->tok.int_val; advance(p); }
                            else if (peek(p) == HD_TOK_IDENT) { dims2[nd2++] = 0; advance(p); }
                            else if (peek(p) != HD_TOK_RBRACKET) {
                                /* VLA dim with an expression / side effect
                                 * (e.g. array[i++]): parse+discard it, size 0. */
                                (void)parse_expr(p);
                                dims2[nd2++] = 0;
                            }
                            else dims2[nd2++] = 0;
                            expect(p, HD_TOK_RBRACKET);
                        }
                        HDType *inner2 = pt;
                        for (int di = nd2 - 1; di >= 1; di--) {
                            HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                            arr->kind = HD_TYPE_ARRAY; arr->base = inner2;
                            arr->array_size = dims2[di];
                            arr->size = hd_type_size(inner2) * (dims2[di] > 0 ? dims2[di] : 1);
                            inner2 = arr;
                        }
                        HDType *ptr2 = (HDType *)calloc(1, sizeof(HDType));
                        ptr2->kind = HD_TYPE_PTR; ptr2->base = inner2; ptr2->size = 8;
                        pt = ptr2;
                    }
                    if (match(p, HD_TOK_ASSIGN)) fn->param_defaults[fn->n_params] = parse_assign(p);
                    fn->param_types[fn->n_params] = pt;
                    strncpy(fn->param_names[fn->n_params], pname, HD_MAX_IDENT_LEN - 1);
                    fn->n_params++;
                }
            }
        done_params:
        /* The void) shortcut (goto done_params) already consumed ')'.
         * For all other paths we still need to consume ')'. */
        if (!fn_params_void_consumed) {
            expect(p, HD_TOK_RPAREN);  /* consume the closing paren */
        }
        /* K&R declaration list: `int a; int b;` between ) and { — assign the
         * declared types to the matching parameter names; unlisted params
         * default to int. */
        if (fn->is_knr && peek(p) != HD_TOK_LBRACE) {
            /* A K&R declaration list runs until '{'. Stop at '}' too: parse_type()
             * does not consume a brace, so a stray '}' here looped forever, calling
             * parse_type and allocating an HDType on every iteration. */
            while (peek(p) != HD_TOK_LBRACE && peek(p) != HD_TOK_RBRACE &&
                   peek(p) != HD_TOK_EOF) {
                size_t knr_pos = p->lex->pos;
                HDType *dt = parse_type(p);
                for (;;) {
                    if (peek(p) != HD_TOK_IDENT) break;
                    char dn[HD_MAX_IDENT_LEN];
                    strncpy(dn, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                    dn[HD_MAX_IDENT_LEN - 1] = '\0';
                    advance(p);
                    for (int k = 0; k < (int)fn->n_params; k++) {
                        if (strcmp(fn->param_names[k], dn) == 0) { fn->param_types[k] = dt; break; }
                    }
                    while (peek(p) == HD_TOK_LBRACKET) { advance(p); if (peek(p) != HD_TOK_RBRACKET) parse_expr(p); expect(p, HD_TOK_RBRACKET); }
                    if (peek(p) == HD_TOK_COMMA) { advance(p); continue; }
                    break;
                }
                match(p, HD_TOK_SEMI);
                if (p->lex->pos == knr_pos) {
                    parse_error(p, "expected K&R parameter declaration");
                    advance(p);
                }
            }
            for (int k = 0; k < (int)fn->n_params; k++) {
                if (!fn->param_types[k]) {
                    fn->param_types[k] = (HDType *)calloc(1, sizeof(HDType));
                    fn->param_types[k]->kind = HD_TYPE_I64;
                }
            }
        }
            if (peek(p) == HD_TOK_LBRACE) {
                fn->body = parse_block(p);
            } else {
                /* declaration without body: `int foo(int);` — consume ; */
                expect(p, HD_TOK_SEMI);
            }
            return fn;
        }
    }

    /* Function pointer variable: `int (*op)(params) [= init] ;`
     * Build a pointer-to-function type; the RHS `add` will later emit the
     * function's address via the function-table lookup in gen_expr. */
    if (is_func_ptr) {
        HDType *fn = (HDType *)calloc(1, sizeof(HDType));
        fn->kind = HD_TYPE_FUNC;
        fn->param_types = (HDType **)calloc(HD_MAX_PARAMS, sizeof(HDType *));
        /* parse params list */
        advance(p); /* ( */
        int pi = 0;
        if (peek(p) != HD_TOK_RPAREN) {
            fn->param_types[pi] = parse_type(p);
            if (peek(p) == HD_TOK_IDENT) advance(p);
            pi++;
            while (match(p, HD_TOK_COMMA) && pi < HD_MAX_PARAMS) {
                fn->param_types[pi] = parse_type(p);
                if (peek(p) == HD_TOK_IDENT) advance(p);
                pi++;
            }
        }
        fn->n_params = pi;
        expect(p, HD_TOK_RPAREN);
        HDType *pt = (HDType *)calloc(1, sizeof(HDType));
        pt->kind = HD_TYPE_PTR; pt->base = fn; pt->size = 8;
        type = pt;
        HDASTNode *var = pnew(p, HD_AST_VAR_DECL);
        strncpy(var->ident, name, HD_MAX_IDENT_LEN - 1);
        var->type = type;
        if (match(p, HD_TOK_ASSIGN)) {
            /* `int b = ;` is a syntax error; without this the empty
             * initializer was accepted silently and no diagnostic fired. */
            if (peek(p) == HD_TOK_SEMI)
                parse_error(p, "expected expression after '='");
            else
                var->init = parse_expr(p);
        }
        expect(p, HD_TOK_SEMI);
        return var;
    }

    /* Simple pointer variable: `int *p = expr ;` — wrap base type in PTR. */
    if (is_ptr && !is_ptr_to_array) {
        HDType *pt = (HDType *)calloc(1, sizeof(HDType));
        pt->kind = HD_TYPE_PTR; pt->base = type; pt->size = 8;
        type = pt;
    }

    /* Function declaration: type name(params) { body } */
    if (peek(p) == HD_TOK_LPAREN) {
        advance(p); /* ( */
        HDASTNode *func = pnew(p, HD_AST_FUNC_DECL);
        strncpy(func->ident, name, HD_MAX_IDENT_LEN - 1);
        func->type = type;

        /* Parse parameters */
        int pi = 0;
        if (peek(p) != HD_TOK_RPAREN) {
            func->param_types[pi] = parse_type(p);
            if (peek(p) == HD_TOK_IDENT) {
                strncpy(func->param_names[pi], p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                advance(p);
            }
            pi++;
            while (match(p, HD_TOK_COMMA) && pi < HD_MAX_PARAMS) {
                func->param_types[pi] = parse_type(p);
                if (peek(p) == HD_TOK_IDENT) {
                    strncpy(func->param_names[pi], p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
                    advance(p);
                }
                pi++;
            }
        }
        func->n_params = pi;
        expect(p, HD_TOK_RPAREN);

        /* Parse body */
        func->body = parse_block(p);
        return func;
    }

    /* Variable declaration: type name [= expr] ;  (also type name[N] for
     * arrays). Also handles multiple declarators: type a=0,b=1,c=2 ; */
    /* The BASE scalar element type, captured BEFORE the first declarator's
     * array brackets mutate `type` into an ARRAY type. Additional declarators
     * (`, b`) must start from this scalar type, not the mutated array type —
     * otherwise `int a[2], b;` gives b the array type and it reads as a
     * pointer (garbage). */
    HDType *elem_type = type;
    /* First declarator */
    HDASTNode *first_var = pnew(p, HD_AST_VAR_DECL);
    strncpy(first_var->ident, name, HD_MAX_IDENT_LEN - 1);
    if (is_static) first_var->is_static = 1;
    if (is_extern) first_var->is_extern = 1;
    int dbg_decl = 1;

    /* Array declarator: name[N][M]... or name[expr]... (VLA) */
    int dims[8], n_dims = 0;
    int vla_dims[8]; /* 1 if this dim is VLA (runtime expr) */
    HDASTNode *vla_exprs[8]; /* expression nodes for VLA dims */
    memset(vla_dims, 0, sizeof(vla_dims));
    memset(vla_exprs, 0, sizeof(vla_exprs));
    while (!is_ptr_to_array && peek(p) == HD_TOK_LBRACKET) {
        advance(p); /* [ */
        int arr_size = 0;
        if (peek(p) != HD_TOK_RBRACKET) {
            HDTokenType st = peek(p);
            if (st == HD_TOK_INT) { arr_size = (int)p->lex->tok.int_val; advance(p); }
            else if (st == HD_TOK_CHAR) { arr_size = (int)p->lex->tok.int_val; advance(p); }
            else {
                /* VLA: runtime expression for array size */
                HDASTNode *sz_expr = parse_expr(p);
                vla_dims[n_dims] = 1;
                vla_exprs[n_dims] = sz_expr;
                arr_size = 0; /* placeholder; real size is runtime */
            }
        }
        expect(p, HD_TOK_RBRACKET);
        if (n_dims < 8) dims[n_dims++] = arr_size;
    }
    if (n_dims > 0) {
        HDType *base_type = type;
        for (int d = n_dims - 1; d >= 0; d--) {
            HDType *arr = (HDType *)calloc(1, sizeof(HDType));
            arr->kind = HD_TYPE_ARRAY;
            arr->base = base_type;
            arr->array_size = dims[d];
            arr->size = (dims[d] > 0) ? hd_type_size(base_type) * dims[d]
                                      : hd_type_size(base_type);
            base_type = arr;
        }
        type = base_type;
    }
    first_var->type = type;

    /* VLA: if any dim was a runtime expression, convert to heap allocation */
    {
        int has_vla = 0;
        for (int d = 0; d < n_dims; d++) if (vla_dims[d]) has_vla = 1;
        if (has_vla) {
            /* Build total element count expression: dim[0] * dim[1] * ... */
            HDASTNode *total_expr = NULL;
            for (int d = 0; d < n_dims; d++) {
                HDASTNode *dim_node;
                if (vla_dims[d] && vla_exprs[d]) {
                    dim_node = vla_exprs[d];
                } else {
                    dim_node = pnew(p, HD_AST_INT_LIT);
                    dim_node->int_val = dims[d];
                }
                if (total_expr == NULL) {
                    total_expr = dim_node;
                } else {
                    HDASTNode *mul = pnew(p, HD_AST_MUL);
                    mul->left = total_expr;
                    mul->right = dim_node;
                    total_expr = mul;
                }
            }
            /* Change type from array to pointer */
            HDType *ptr_type = (HDType *)calloc(1, sizeof(HDType));
            ptr_type->kind = HD_TYPE_PTR;
            ptr_type->base = type->base; /* point to element type */
            ptr_type->size = 8;
            first_var->type = ptr_type;
            first_var->is_vla = 1;
            first_var->vla_size_expr = total_expr;
        }
    }

    if (match(p, HD_TOK_ASSIGN)) {
        first_var->init = parse_assign(p);
        /* Infer an unspecified array dimension (`int a[] = {...}` or
         * `char s[] = "..."`) from the initializer, and recompute the byte
         * size. Without this, sizeof(a) on an inferred-size array is wrong
         * (it stayed at the 1-element placeholder size set above). */
        if (first_var->init && first_var->type &&
            first_var->type->kind == HD_TYPE_ARRAY &&
            first_var->type->array_size == 0) {
            int ne = 0;
            if (first_var->init->kind == HD_AST_BRACE_INIT) {
                ne = first_var->init->n_args;
            } else if (first_var->init->kind == HD_AST_STRING_LIT &&
                       first_var->type->base &&
                       (first_var->type->base->kind == HD_TYPE_I8 ||
                        first_var->type->base->kind == HD_TYPE_U8)) {
                ne = (int)strlen(first_var->init->str_val) + 1;  /* incl NUL */
            }
            if (ne > 0) {
                first_var->type->array_size = ne;
                first_var->type->size =
                    hd_type_size(first_var->type->base) * ne;
            }
        }
    }

    /* Additional declarators: , name [= expr] */
    HDASTNode *block = NULL;
    while (match(p, HD_TOK_COMMA)) {
        HDASTNode *var = pnew(p, HD_AST_VAR_DECL);
        /* Pointer declarator: `, *q` or `, **q`. Consume the stars and
         * wrap the base element type in that many PTR levels (mirrors the
         * first declarator's `int *p` handling). Without this, `int *p, *q;`
         * or `int a, *b;` hit the "expected ident after comma" error. */
        int extra_ptrs = 0;
        while (peek(p) == HD_TOK_STAR) { advance(p); extra_ptrs++; }
        if (peek(p) != HD_TOK_IDENT) { parse_error(p, "expected ident after comma"); break; }
        strncpy(var->ident, p->lex->tok.text, HD_MAX_IDENT_LEN - 1);
        advance(p);
        int d2[8], n2 = 0;
        while (peek(p) == HD_TOK_LBRACKET) {
            advance(p);
            int asz = 0;
            if (peek(p) != HD_TOK_RBRACKET) {
                if (peek(p) == HD_TOK_INT) { asz = (int)p->lex->tok.int_val; advance(p); }
                else if (peek(p) == HD_TOK_CHAR) { asz = (int)p->lex->tok.int_val; advance(p); }
            }
            expect(p, HD_TOK_RBRACKET);
            if (n2 < 8) d2[n2++] = asz;
        }
        HDType *vtype = elem_type;
        if (n2 > 0) {
            HDType *bt = vtype;
            for (int d = n2 - 1; d >= 0; d--) {
                HDType *arr = (HDType *)calloc(1, sizeof(HDType));
                arr->kind = HD_TYPE_ARRAY; arr->base = bt;
                arr->array_size = d2[d];
                arr->size = (d2[d] > 0) ? hd_type_size(bt) * d2[d] : hd_type_size(bt);
                bt = arr;
            }
            vtype = bt;
        }
        /* Wrap in PTR levels for `, *q` / `, **q` declarators. */
        for (int pi = 0; pi < extra_ptrs; pi++) {
            HDType *pt = (HDType *)calloc(1, sizeof(HDType));
            pt->kind = HD_TYPE_PTR; pt->base = vtype; pt->size = 8;
            vtype = pt;
        }
        var->type = vtype;
        if (match(p, HD_TOK_ASSIGN)) {
            var->init = parse_assign(p);
            /* Infer unspecified array dim from init count (see first decl). */
            if (var->init && var->type &&
                var->type->kind == HD_TYPE_ARRAY &&
                var->type->array_size == 0 &&
                var->init->kind == HD_AST_BRACE_INIT) {
                int ne = var->init->n_args;
                if (ne > 0) {
                    var->type->array_size = ne;
                    var->type->size = hd_type_size(var->type->base) * ne;
                }
            }
        }
        if (!block) {
            block = pnew(p, HD_AST_BLOCK);
            block->no_scope_pop = 1;  /* don't push scope — vars are in parent scope */
            hd_ast_add_stmt(block, first_var);
        }
        hd_ast_add_stmt(block, var);
    }

    expect(p, HD_TOK_SEMI);
    return block ? block : first_var;
}

/* -- Parse Compilation Unit --------------------------------------- */

void hd_parse_init(HDParser *p, HDLexer *lex) {
    memset(p, 0, sizeof(*p));
    p->lex = lex;
}

HDASTNode *hd_parse_compilation_unit(HDParser *p) {
    HDASTNode *unit = pnew(p, HD_AST_BLOCK);

    /* Error recovery: one bad declaration must not abort the file. Report the
     * diagnostic, resynchronise at the next `;` (or the enclosing brace) and
     * keep parsing, so N independent syntax errors yield N diagnostics. */
    long guard = 0;
    while (peek(p) != HD_TOK_EOF) {
        /* A lexer error (bad byte, unterminated literal) leaves the token
         * stream pinned at EOF; continuing just cascades NULL sub-parses. */
        if (p->lex->has_error) break;
        if (++guard > 20000) {
            fprintf(stderr, "[parse-loop] stalled at pos=%zu tok=%d line=%d\n",
                    (size_t)p->lex->pos, (int)peek(p), p->lex->line);
            break;
        }
        int before = p->n_errors;
        int pos_before = p->lex->pos;
        HDASTNode *decl = hd_parse_decl(p);
        if (decl) hd_ast_add_stmt(unit, decl);
        else if (p->n_errors == before && !p->has_error)
            parse_error(p, "expected declaration");
        if (p->has_error) {
            /* Some failure paths set has_error without recording a message
             * (e.g. a NULL initializer). Count it, or the file silently loses a
             * diagnostic -- three bad initialisers reported two. */
            if (p->n_errors == before)
                parse_error(p, "syntax error");
            if (p->fatal_error) break;          /* _Static_assert etc: cannot continue */
            p->has_error = false;               /* keep n_errors, resume parsing */
            /* Progress-only recovery: the failing declaration has usually
             * already consumed to its ';', and bulk-skipping to the next one ate
             * the FOLLOWING declaration (three bad initialisers reported two).
             * Only force progress when the parser did not move at all. */
            if (p->lex->pos == pos_before && peek(p) != HD_TOK_EOF)
                advance(p);
            continue;
        }
        if (!decl) break;
        /* Hard progress guarantee: a declaration that returns a node without
         * consuming a token would loop here forever (seen with a trailing '}'
         * at end of input). Report and move on. */
        if (p->lex->pos == pos_before) {
            parse_error(p, "unexpected token");
            p->has_error = false;
            advance(p);
        }
    }

    return unit;
}

HDASTNode *hd_parse_expr(HDParser *p) {
    return parse_expr(p);
}

HDASTNode *hd_parse_stmt(HDParser *p) {
    return parse_stmt(p);
}

HDTokenType hd_parse_peek(HDParser *p) {
    return peek(p);
}


