# Non-ident callee (function-pointer via member/deref/index) — PRE-EXISTING bug

## Status
PRE-EXISTING (reproduced on the OLD build before any of this session's fixes),
NOT fixed here, and NOT fixable by the IDENT nested-clobber staging fix
(which is guarded to IDENT callees only and leaves the non-ident path original).

## What is broken
Calls where the callee is a NON-IDENT expression that evaluates to a function
pointer — i.e. member (`s.fp(...)`), array element (`calls[0](...)`), or
dereference (`(*fp)(...)`, `(*g2)(...)`) — do not work correctly:

- 2-arg literal: `s.fp(3,5)` / `calls[0](3,5)` / `(*fp)(3,5)` → **crash (139)**
- 2-arg mixed: `s.fp(3,y)` → rc=0, empty
- 1-arg: `(*fp1)(41)`, `s.fp(41)`, `(*g2)(41)` → rc=0, empty (not the right value)

By contrast, IDENT callees work:
- direct function `g(3,5)` → correct
- fn_ptr VAR (IDENT) `g2(3,5)` → correct (8)
- fn_ptr VAR (IDENT) 1-arg `g2(41)` → correct

## Root cause (partial)
The non-ident callee path (`holyd_codegen_expr.c` ~1761-1766) does
`gen_expr(callee)` then `push rax`, then pops into `rax` and `call rax`
(~1903-1910). The non-ident MEMBER/INDEX/DEREF expression evaluation appears
to yield a wrong/empty result even when used as a plain *value*
(`fn p = s.fp; return p == g1;` → empty, not 1; `fn p = s.fp; return p(41);`
→ empty). So the bug is likely in the non-ident MEMBER/INDEX/DEREF value
evaluation (wrong pointer/load) or in the non-ident push/pop/call path —
not in argument staging (staging does not fix it).

## Repro (minimal, in _dtest/)
```
typedef I64 (*fn)(I64,I64); fn g2; I64 g(I64 a, I64 b){return a+b;}
I64 main(){ g2=g; return (*g2)(3,5); }        // non-ident global deref 2-arg
typedef struct { fn fp; } S; I64 g1(I64 a){return a+1;}
I64 main(){ S s; s.fp=g1; return s.fp(41); }  // non-ident MEMBER 1-arg
```

## Impact
Function-pointer calls through non-ident callees (member/array/deref) are
broken. Direct calls and fn_ptr-VAR calls work. This is orthogonal to the
IDENT nested-clobber fix (commit aae3de2 / clean tree).

## Suggested next step (separate task)
Trace whether the non-ident MEMBER/INDEX/DEREF value evaluation loads the
function-pointer value correctly (vs. its address), or whether the non-ident
push/pop/call path is at fault — then fix that path independently. Do not
confuse with the IDENT nested-clobber staging fix.
