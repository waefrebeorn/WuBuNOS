# HolyC conformance — TempleOS's own sources as the corpus

holyd is a HolyC compiler. The C corpora already in `test_gauntlet/depot`
(gcc-torture, c-testsuite, llvm, lacc, wcc, fujitsu) measure C, and HolyC is not
C: no `main()`, top-level statements execute on load, postfix casts
`dst(I64 *)++`, range cases `case 0...7:`, chained comparisons, default
arguments anywhere, `#exe{}` compile-time blocks, and a preprocessor fused into
the lexer. None of that appears in a C suite.

The corpus is therefore HolyC itself, and it is public domain:

- `cia-foundation/TempleOS`, branch `archive`, V5.03 — **475 `.HC` files**,
  3.6 MB: kernel, compiler, window manager, games, demos.

Gate: `make holyc` (`tools/holyc_suite.py`), which builds
`tools/holyd_parse_files.c` from the same sources the compiler ships and parses
every `.HC` after `wubu_preprocess()`.

A second gate, `make holyc-exec` (`tools/holyc_exec_suite.py`), compiles each
fixture in-process through `tools/holyd_run.c` and asserts the **value** it
computes. Parsing is not semantics: every file in the corpus parsed while
`4<3<2` still returned 1.

```bash
./scripts/fetch_templeos_corpus.sh     # shallow + sparse clone, .HC only, gitignored
make holyc
make holyc-exec
python3 tools/holyc_suite.py Kernel Compiler   # a subtree only
```

## Scores

Conditions: Windows 11, gcc 16.1.0 (MinGW/UCRT), `-O1`, per-file 60 s timeout,
corpus at `externals/templeos`, measured 2026-11-29.

```
make holyc       parse: 447/449 code files (26 doctext files excluded, 2 syntax failures)
make holyc-exec  semantics: 34/34 fixtures
```

Parse fidelity only. `.HC` files have no `main()` — HolyC runs top-level
statements when a file loads — so "compile and run" is not a gate that applies
to them; the probe lexes and parses, which is where every downstream bug starts.

The 26 excluded files interleave DolDoc markup (`$BG,0$`, `$SP,"<1>",BI=1$`)
with code. In TempleOS a `.HC` file is simultaneously a document and source, and
the loader separates the two; a bare-file parser cannot. They are reported
separately rather than counted as parser failures, the same way PUC's `all.lua`
is excluded from the Lua score.

## Progression this pass

| stage | parse | crash | hang |
|---|---|---|---|
| first run (no preprocessor) | 271/475 | 9 files | 3 files |
| + preprocessor wired into the HolyC path | 437/475 | 9 | 3 |
| + NULL-subparse guards | 446/475 | 0 | 3 |
| + HolyC range case `case LO...HI:` | 447/475 | 0 | 2 |
| + non-fatal liveness bailout | 447/475 (449 code) | 0 | 0 |

## Defects found and fixed (each with its evidence)

1. **Nine files segfaulted the parser.** `parse_assign` dereferenced the RHS
   sub-node without checking it: any unrecoverable token (`x = @;`) made the
   expression parser return NULL and `n->type = left->type` walked off it.
   Confirmed under gdb at `holyd_parse.c:1513`, fixed in `parse_assign` and
   `parse_comma`; a lexer error now also stops the declaration loop instead of
   cascading NULLs.
2. **The preprocessor was never in the HolyC path.** 172 of 475 files open with
   `#include`/`#define` and the lexer has no `#` token. `wubu_preprocess()` is
   now applied before lexing in the probe **and** in `tools/holyd_emit_elf.c` —
   the emitter could not compile a single kernel file before this.
3. **`case 0...7:` hung the parser.** Three files use HolyC range cases. The
   lexer also ate the first dot as `0.` (a float), so the parser saw `..7`; the
   lexer now refuses a `.` that is followed by another `.`, the parser stores the
   upper bound (`case_hi`), and codegen dispatches `LO <= v <= HI` with a
   `jl`/`jng`/`jmp` pair in the existing compare-je chain.
4. **A stuck parse killed the whole run.** `peek()`'s liveness probe called
   `exit(9)`; it now marks the file failed and returns EOF, so a corpus run
   survives and the diagnostic keeps a file name attached.
5. **`a<b<c` was C's, not HolyC's — silently wrong.** HolyC.DD: "Allows
   `5<i<j+1<20` instead of `5<i && i<j+1 && j+1<20`". holyd evaluated
   left-associatively, so `4<3<2` gave **1** (C's `(4<3)<2`) where HolyC says
   **0**. `parse_cmp` now folds a run of relational operators into
   `cmp(a,op,b) && cmp(b,op2,c) && ...`, cloning the shared middle operand
   (`hd_ast_clone`) so `hd_ast_free` cannot double-free it. Every kernel guard
   written as `0 <= i < n` was affected. Found by the exec suite, not by parsing.
6. **No Windows build of the JIT shim, hence no HolyC runtime gate at all.**
   `tools/std_jit_stub.c` was POSIX-only (`mmap`), and the OS `jit.c` needs
   `sysconf`/`RTLD_NOW`, so `holyd_emit_elf` could not even link here. The stub
   now allocates `PAGE_EXECUTE_READWRITE` with `VirtualAlloc`.
7. **The ELF export does not produce a standalone binary.** `holyd_emit_elf`
   patches an inter-function call to `movabs $0x1f32cc80000` — the address the
   JIT handed out *inside the compiling process*. A dumped `.elf` therefore runs
   only in the process that produced it, and `holyd_elf_run` crashes for any
   program with more than one function (SIGSEGV at 0xC0000005; `main` alone
   works). `hd_compile_func` returns NULL for `main`, so the only in-process
   entry point is `hd_eval`. **This is why the exec suite drives `hd_eval`.**
   Fixing it means rewriting call rel32s against the image base at dump time.

## Multi-function programs: forward calls fixed, a deeper crash remains

`hd_compile_func` pre-registers every function name with `func_ptr == NULL`,
then appends the real entry once its body is generated. A call to a function
defined earlier hit the *placeholder* first, found a NULL address, and fell
through to the "call through a function-pointer variable" path — loading an
unrelated local and jumping to it. Any multi-function HolyC program therefore
died with 0xC0000005 (`I64 f(x){return x*2;} I64 main(){return f(21);}`).

Fixed in three places:
- `hd_note_forward_call()` records the call site (imm64 of `mov rax,imm; call
  rax`) when the name is known but has no address yet; `FUNC_DECL` stamps which
  function's buffer owns it.
- `hd_patch_forward_calls()` fills those sites in once every body exists —
  called from `hd_eval` and `hd_compile_func`.
- name lookups now prefer an entry that actually has code, instead of the
  pre-registered placeholder.

Verified: two- and three-function programs that call earlier-defined functions
now return correct values (42, 11, 20, 10, 10, 18, 9 across the shapes tested).

**Still broken, and it is NOT this change:** programs whose middle function has
a non-trivial body (e.g. `add3` + `twice` + `main`) still die with a fault
inside `ucrtbase.dll` while *compiling* — before any generated code runs. The
same sources crash identically at commit `261564c` (checked by building the
previous commit in a worktree), so this is a pre-existing heap corruption in the
multi-function compile path, not a regression from the forward-call work.
Reproducers: `add3(a,b,c)` + `twice(x)` + `main(){add3(1,2,7)}` crashes;
`add3` + `unused(x){return x;}` + the same `main` works. Next probe is the
`gen->functions` save/restore dance in `HD_AST_FUNC_DECL` (it memcpy's the whole
`HDFunction` array per body) plus the per-function `jit_alloc_exec` copy.

## Remaining two, with the construct identified

- `Demo/Lectures/MiniCompiler.HC` — postfix cast `dst(I64 *)++`: HolyC casts
  are `expr(Type)`, not C's prefix `(Type)expr`. The parser accepts neither.
- `Compiler/PrsStmt.HC` — not yet bisected to a construct; it hits the liveness
  bailout at a `} else {` following a `switch` body, so it is likely a
  statement-terminator difference rather than a missing token.

## Codegen status, stated plainly

The range-case dispatch compiles in principle but **has not been executed**: the
whole ELF emit path (`tools/holyd_emit_elf.c`) needs `jit_alloc_exec` and the
only providers are `tools/std_jit_stub.c` (POSIX `getpagesize`) and the OS
`jit.c` (POSIX `sysconf`/`RTLD_NOW`). That is the same Win32 exec-alloc shim
that would unblock `test_fuzz_diff` and `test_selfhost_battery`. Until it lands,
range-case codegen is parser-verified only — do not read the 447 as "codegen
correct".

## Ranked next steps

1. **Relocate the ELF export.** Inter-function calls are absolute JIT addresses,
   so `holyd_emit_elf` output is not a runnable artifact off this process. The
   rewrite is mechanical — the emitter already knows each function's offset and
   patch list (`hd_fn_image`), so `call` sites can be rebased to image-relative
   `call rel32` at dump time. This is the remaining blocker for "holyd produces
   a binary you can run", which is what the parity goal actually requires.
2. **Postfix casts** (`expr(Type)`) — the last unparseable *language* construct
   in the corpus (`Demo/Lectures/MiniCompiler.HC`); `#exe{}` blocks (18 files)
   and inline `asm` (39 files) are next.
3. **`hd_compile_func` returns NULL for `main`** — whole-program compile-and-run
   is only reachable through `hd_eval` today, which is why the exec suite feeds
   it blocks rather than functions. Wiring that entry point makes function
   fixtures (default arguments, recursion, varargs) testable.
