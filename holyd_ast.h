/*
 * holyd_ast.h  --  HolyD AST Node Definitions and Utilities
 * Self-contained, C11, minimal includes.
 */
#ifndef WUBUNOS_HOLYC_AST_H
#define WUBUNOS_HOLYC_AST_H

#include "holyd_types.h"

/* AST node definition (opaque in types, concrete here) */
struct HDASTNode {
    HDASTKind kind;
    int line;                  /* 1-based source line of the node's first token */
    int col;                   /* 1-based column */
    HDASTNode *child;          /* For unary/ternary/return/expr_stmt */
    HDASTNode *left;           /* For binary */
    HDASTNode *right;          /* For binary */
    HDASTNode *cond;           /* For if/while/for/ternary; case value */
    HDASTNode *case_hi;        /* For a HolyC range case: case LO...HI */
    HDASTNode *then_branch;    /* For if */
    HDASTNode *else_branch;    /* For if */
    HDASTNode *init_expr;      /* For for */
    HDASTNode *update;         /* For for */
    HDASTNode *body;           /* For while/for/do_while/func_decl/block */
    HDASTNode **stmts;         /* For block */
    int n_stmts;
    int stmts_cap;
    int args_cap;

    /* For var_decl / func_decl */
    char ident[HD_MAX_IDENT_LEN];
    HDType *ast_type;
    HDASTNode *init;           /* For var_decl */
    HDASTNode **params;        /* For func_decl */
    char param_names[HD_MAX_PARAMS][HD_MAX_IDENT_LEN];
    HDType *param_types[HD_MAX_PARAMS];
    int n_params;
    HDASTNode *param_defaults[HD_MAX_PARAMS]; /* For func_decl: default-value expr per param (NULL if none) */
    int is_variadic;           /* For func_decl: 1 if ... parameter */
    int is_knr;                /* For func_decl: 1 if K&R old-style definition */

    /* For VLA (variable-length array) declarations */
    int is_vla;                /* 1 if this var_decl is a VLA */
    HDASTNode *vla_size_expr;  /* runtime expression for VLA total element count */

    /* For static storage class */
    int is_static;             /* 1 if this var_decl has static storage class */
    int is_extern;             /* 1 if this var_decl has extern storage class */

    /* For extern_decl */
    char extern_c_name[HD_MAX_IDENT_LEN];
    HDType *extern_ret_type;
    HDType *extern_param_types[HD_MAX_PARAMS];
    int extern_n_params;

    /* For call and compound literal */
    HDASTNode **args;
    int n_args;

    /* For string/char literals */
    char str_val[HD_MAX_STRING_LEN];

    /* For int/float literals */
    int64_t int_val;
    double float_val;

    /* Type info for codegen */
    HDType *type;

    /* Function call target */
    void *func_ptr;
    HDASTNode *callee;

    /* Scope control: if set, BLOCK does not pop scope on exit */
    int no_scope_pop;
};

/* AST utilities */
HDASTNode *hd_ast_new(HDASTKind kind);
void hd_ast_free(HDASTNode *node);

void hd_pad_default_args(HDASTNode *ast);
HDASTNode *hd_ast_clone(const HDASTNode *node);   /* deep copy; needed by chained comparisons */
void hd_ast_add_stmt(HDASTNode *block, HDASTNode *stmt);
void hd_ast_add_arg(HDASTNode *call, HDASTNode *arg);
void hd_ast_add_param(HDASTNode *func, HDASTNode *param, const char *name, HDType *type);
void hd_ast_print(const HDASTNode *node, int indent);

#endif /* WUBUNOS_HOLYC_AST_H */