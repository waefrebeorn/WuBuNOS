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

```bash
./scripts/fetch_templeos_corpus.sh     # shallow + sparse clone, .HC only, gitignored
make holyc
python3 tools/holyc_suite.py Kernel Compiler   # a subtree only
```

## Score

Conditions: Windows 11, gcc 16.1.0 (MinGW/UCRT), `-O1`, per-file 60 s timeout,
corpus at `externals/templeos`, measured 2026-11-29.

```
parse: 447/449 code files (26 doctext files excluded, 2 syntax failures)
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

1. **Win32 exec-alloc shim** — unblocks the ELF emit path, a runtime gate for
   HolyC codegen, and the two blocked compiler suites.
2. **Postfix casts** (`expr(Type)`) — the last unparseable *language* construct
   in the corpus; `#exe{}` blocks (18 files) and inline `asm` (39 files) are the
   next two after it.
3. **A semantic HolyC fixture set** independent of the corpus: range cases,
   chained comparisons, default arguments, top-level statements, each with an
   expected value taken from `HolyC.DD` — the corpus proves syntax, not meaning.
