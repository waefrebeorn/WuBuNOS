# The Win64 boundary: generated code is System V, the host is Microsoft

The HolyD code generator emits System V AMD64 instructions and calling convention:

- arguments in `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`, 6+ on the stack
- `rdi`, `rsi`, `rdx`, `rcx`, `r8`–`r11`, `rax` are **volatile** (caller-saved)
- result in `rax`

A host C compiler on Windows follows the Microsoft x64 convention instead:

- arguments in `rcx`, `rdx`, `r8`, `r9`
- `rdi`, `rsi`, `rbx`, `rbp`, `r12`–`r15` are **nonvolatile** (callee-saved)
- 32 bytes of shadow space must be reserved by the caller

Inside generated code this difference is invisible, because both sides of a
generated call agree. It appears at the two boundaries, and it appears as heap
corruption, not as a wrong-register bug.

## Boundary 1 — C calls generated code

`hd_eval` did `((int64_t (*)(void))exec)()`. The generated chunk used `rdi`/`rsi`
to pass arguments, so on return those two registers held the callee's leftovers.
The C compiler on Windows is entitled to keep live values in `rdi`/`rsi` across
that call. It kept `pp` (the preprocessed source) there.

Symptom: `int f(int a,int b){return b;} f(0,42);` died with
`0xC0000374 STATUS_HEAP_CORRUPTION` reported inside `free(pp)` — with the corrupting
write nowhere near the heap and no watchpoint on the block ever firing, because the
"write" was a register the host assumed was preserved.

Fix: `hd_jit_invoke()` in `holyd_codegen_api.c` pushes `rdi`/`rsi`, aligns the
stack to 16, calls, restores, returns `rax`. Every host-to-generated call goes
through `JIT_CALL()`.

## Boundary 2 — generated code calls a host extern

`strlen`, `strcmp`, `strcpy`, `memcpy`, `memset`, `memcmp`, `Print`,
`FpWriteFile` are registered as extern addresses the JIT calls directly. Generated
code puts the first argument in `rdi`; the MSVC-ABI function reads `rcx`.

Symptom: the self-hosting battery reported `strlen`, `strcmp`, `memcpy` as CRASH
while every arithmetic probe passed — the callee read an uninitialised `rcx` as a
pointer.

Fix: `holyd_runtime.c` emits SysV→MS shims (`hdabi_*`) as top-level asm: shuffle
`rdi,rsi,rdx,rcx` into `rcx,rdx,r8,r9`, `sub rsp,0x28`, `call target`. The JIT
registers the shim addresses on `_WIN32` and the plain C wrappers everywhere else.
A C wrapper cannot be used as the shim: it would be entered with the same wrong
registers.

## Rules

- Never call a generated pointer from C without a shim that saves the
  MS-nonvolatile registers the codegen touches (`rdi`, `rsi`).
- Never register a C function as a JIT extern on Windows without a SysV→MS shim.
- Alignment: the shim reserves `0x28` (32 bytes shadow + 8 to keep the 16-byte
  alignment the generated prologue assumes).
- A "heap corruption" report inside `free()` is not evidence about the heap. On
  this target it was a clobbered callee-saved register twice.

## Measured effect

`test_selfhost_battery`: 124 pass / 1 wrong / 30 crash → **155 pass / 0 wrong / 0 crash**.
`make test` also builds and returns 0 for the first time on MinGW, because the two
gates that used `fork`/`pipe`/`select` for crash isolation now re-run the binary in
a child mode (`--child <seed|index> <outfile>`).
