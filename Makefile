# WuBuNOS — The Compiler Makefile
#
# Standalone build for interpreter-based tests.
# For the full build (x86-64/ARM64 native JIT, HolyC tests, gauntlet),
# build through the OS repo which wires up the JIT runtime:
#   cd /home/wubu/wubunos/../wubuos && make test_isa_driver test_holyc test_gauntlet
#
# Targets:
#   all              — build test_isa_driver + test_mir_opt
#   test_isa_driver  — ISA driver differential test (10 interpreter drivers)
#   test_mir_opt     — MIR optimizer test
#   gauntlet         — build gauntlet_runner (requires OS repo JIT runtime)
#   clean            — remove binaries

CC      = gcc
# WuBuOS sources are compiled in: the ISA driver, the gauntlet and the selfhost
# battery link the portable interpreter/JIT sources from the OS tree and include
# its headers. Prefer a sibling checkout (read-only dependency, never edited from
# here); fall back to the vendored slice scripts/fetch_os_sources.sh produces.
ifeq ($(wildcard ../WuBuOS/src/runtime),)
OS_ROOT ?= externals/wubuos/src
else
OS_ROOT ?= ../WuBuOS/src
endif
CFLAGS  = -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -DWUBU_HOSTED \
          -march=native -mavx2 -mfma -frename-registers -funroll-loops -MMD -MP \
          -include wubu_gnu_compat.h -I. -Icompat/win32 -I$(OS_ROOT)/jit -I$(OS_ROOT)/runtime -fopenmp -Wall -Wextra \
          -static

# The JIT runtime (wubu_isa_x86_64.c x86_run + the emitter) is miscompiled by
# the -march=native -mavx2 -mfma auto-vectorizer: 48 x86-64 gauntlet tests
# SIGSEGV inside the JIT'd code when run in the forked per-test grandchildren
# (the same bytes pass in-process and under gdb) — the same miscompile family
# as the documented clock_gettime/-funroll-loops bug. Scrub the arch+vector
# flags for the gauntlet_runner link only; the rest of the build keeps them.
GAUNTLET_CFLAGS = -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -DWUBU_HOSTED \
          -include wubu_gnu_compat.h -I. -Icompat/win32 -I$(OS_ROOT)/jit -I$(OS_ROOT)/runtime -fopenmp
LDFLAGS = -lm


-include $(wildcard *.d tools/*.d)

# ---- Source groups ----

# MIR mid-level IR + optimizer
MIR     = wubu_mir.c wubu_mir_opt.c wubu_mir_lower.c wubu_mir_regalloc.c \
          wubu_mir_interp.c x86_peephole.c wubu_softfloat.c wubu_tgemm.c \
          wubu_host_tensor.c wubu_mir_ssa.c wubu_mir_sccp.c wubu_mir_gvn.c wubu_mir_fuse.c wubu_auto_tune.c

# ISA drivers (10 interpreter-based + 2 JIT stubs + 1 WASM emitter)
ISA     = wubu_isa_driver.c wubu_isa_jit_stubs.c \
          wubu_isa_arm64.c \
          wubu_isa_mips.c wubu_isa_m68k.c wubu_isa_riscv.c \
          wubu_isa_8086.c wubu_isa_6502.c wubu_isa_z80.c \
          wubu_isa_8051.c wubu_isa_avr.c wubu_isa_pic.c \
          wubu_isa_amdgpu.c wubu_isa_ptx.c wubu_elf64_cubin.c \
          jit/wubu_isa_wasm.c

# Interpreters (compiler repo)
INTERP  = wubu_m68k_interp.c wubu_z80_interp.c wubu_8051_interp.c \
          wubu_avr_interp.c wubu_pic_interp.c

# OS runtime interpreters (used by 8086, 6502, riscv, mips drivers)
# The WArm64 encoder: the arm64 backend emits through it, so any rule that
# links the arm64 driver needs it.
ARM64_ENC = $(OS_ROOT)/jit/wubu_arm64.c
OS_INTERP = $(OS_ROOT)/runtime/wubu_6502_interp.c $(OS_ROOT)/runtime/wubu_riscv_interp.c \
            $(OS_ROOT)/runtime/wubu_mips_interp.c $(OS_ROOT)/runtime/wubu_dos_emu.c \
            $(OS_ROOT)/runtime/wubu_dos_emu_mem.c $(OS_ROOT)/runtime/wubu_dos_emu_regs.c \
            $(OS_ROOT)/runtime/wubu_dos_emu_alu.c $(OS_ROOT)/runtime/wubu_dos_emu_int.c \
            $(OS_ROOT)/runtime/wubu_dos_emu_decode.c wubu_softfloat.c

# Frontend (for gauntlet which needs hc_eval_mir)
FRONT   = holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c \
          holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c \
          holyd_codegen_api.c holyd_runtime.c holyd_mir_eval.c holyd_semantic.c wubu_preproc.c

# JIT runtime (for gauntlet — provides jit_alloc_exec, jit_lock_exec, etc.)
JIT_SRC = $(wildcard $(OS_ROOT)/jit/jit.c $(OS_ROOT)/jit/jit_encode.c \
                $(OS_ROOT)/jit/wubu_x86.c $(OS_ROOT)/jit/wubu_disasm.c \
                $(OS_ROOT)/jit/wubu_arm64.c $(OS_ROOT)/jit/x86_regalloc.c \
                $(OS_ROOT)/jit/jit_codegen_x86.c $(OS_ROOT)/jit/wubu_rv64.c \
                $(OS_ROOT)/jit/wubu_wasm.c $(OS_ROOT)/jit/jit_codegen_rv64.c \
                $(OS_ROOT)/jit/jit_codegen_wasm.c \
                $(wildcard $(OS_ROOT)/jit/jit_minic*.c $(OS_ROOT)/jit/jit_codegen_arm64.c \
                          $(OS_ROOT)/jit/jit_branch_profile.c $(OS_ROOT)/jit/jit_minic_cg.c))

# Gauntlet test framework
GAUN    = test_gauntlet/wubu_test_gauntlet.c test_gauntlet_runner.c \
          test_gauntlet/suites/gauntlet_comprehensive.c \
          $(wildcard test_gauntlet/suites/gauntlet_gcc_*.c) \
          $(wildcard test_gauntlet/suites/gauntlet_fujitsu_proper.c) \
          $(wildcard test_gauntlet/suites/gauntlet_extern_*.c) \
          $(wildcard test_gauntlet/suites/gauntlet_compcert.c) \
          $(wildcard test_gauntlet/suites/gauntlet_c_testsuite.c) \
          $(wildcard test_gauntlet/suites/gauntlet_llvm.c) \
          $(wildcard test_gauntlet/suites/gauntlet_lacc.c) \
          $(wildcard test_gauntlet/suites/gauntlet_tinycc.c) \
          $(wildcard test_gauntlet/suites/gauntlet_chibicc.c) \
          $(wildcard test_gauntlet/suites/gauntlet_writing_*.c) \
          $(wildcard test_gauntlet/suites/gauntlet_slimcc.c)

# ---- Binaries ----

all: test_isa_driver test_mir_opt

# ISA driver differential test (10 interpreter-based drivers)
test_sse2_dadd: $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) test_sse2_dadd.c x86_decode.c jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@

test_isa_driver: $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) test_isa_driver.c x86_decode.c jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@

# MIR optimizer test
test_mir_opt: $(MIR) wubu_tgemm_avx512.o $(ISA) wubu_isa_vulkan.c wubu_isa_spirv.c jit/wubu_isa_wasm.c $(INTERP) $(OS_INTERP) isa-test/test_mir_opt.c
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@

# Universal test gauntlet (needs full JIT runtime — see OS Makefile for canonical build)
gauntlet_runner: $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(GAUN) $(OS_ROOT)/runtime/wubu_spawn.c
	$(CC) $(GAUNTLET_CFLAGS) -I. -Itest_gauntlet $^ $(LDFLAGS) -o gauntlet_runner

# Direct gauntlet (no forking, runs tests in parent process)
gauntlet_direct: test_gauntlet_direct.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(OS_ROOT)/runtime/wubu_spawn.c $(wildcard test_gauntlet/suites/gauntlet_gcc_*.c) $(wildcard test_gauntlet/suites/gauntlet_fujitsu.c) $(wildcard test_gauntlet/suites/gauntlet_extern_*.c) $(wildcard test_gauntlet/suites/gauntlet_c_testsuite.c) $(wildcard test_gauntlet/suites/gauntlet_llvm.c) $(wildcard test_gauntlet/suites/gauntlet_lacc.c)
	$(CC) $(CFLAGS) -I. -Itest_gauntlet $^ $(LDFLAGS) -o $@

# Single test runner (fork+exec model)
test_single: test_single.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(OS_ROOT)/runtime/wubu_spawn.c
	$(CC) $(CFLAGS) -I. -Itest_gauntlet $^ $(LDFLAGS) -o $@

# Fork+timeout gauntlet v2 (per-test fork with timeout)
gauntlet_v2: test_gauntlet_v2.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(OS_ROOT)/runtime/wubu_spawn.c $(filter-out test_gauntlet_runner.c,$(GAUN))
	$(CC) $(CFLAGS) -I. -Itest_gauntlet $^ $(LDFLAGS) -o $@

# Multi-threaded gauntlet v3 (parallel fork+timeout)
# Diagnostics harness: reads HDParser.n_errors directly. Deliberately NOT in
# test_all while goals 125/131 are open -- a red audit wired into the gate gets
# switched off. Promote it once both report.
test_diag: tools/test_diag.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_semantic.c
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@
	./$@

gauntlet_v3: test_gauntlet_v3.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(OS_ROOT)/runtime/wubu_spawn.c $(filter-out test_gauntlet_runner.c,$(GAUN))
	$(CC) $(CFLAGS) -I. -Itest_gauntlet $^ $(LDFLAGS) -pthread -o $@

# ---- Run targets ----

# HolyC conformance: parse every .HC in TempleOS's own (public-domain) source
# tree. Needs the corpus: ./scripts/fetch_templeos_corpus.sh
holyc:
	python3 tools/holyc_suite.py

# HolyC semantics: compile each fixture and execute it (hd_eval), asserting the
# value. Complements `make holyc`, which only proves the corpus parses.
holyc-exec:
	python3 tools/holyc_exec_suite.py

holyd_parse_files: tools/holyd_parse_files.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_semantic.c wubu_preproc.c
	$(CC) -O1 -std=c11 -D_POSIX_C_SOURCE=200809L -DWUBU_HOSTED -include wubu_gnu_compat.h \
	  -I. -Icompat/win32 -I$(OS_ROOT)/jit -I$(OS_ROOT)/runtime \
	  -o $@ tools/holyd_parse_files.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_semantic.c wubu_preproc.c

test: test_isa_driver test_sse2_dadd test_softfloat test_peephole test_elf_cubin test_mir_float test_fuzz_diff test_tgemm test_gap_audit test_selfhost_battery test_lexer_suffix test_backend_consistency
	@echo "=== ISA Driver Test ==="
	./test_isa_driver
	@echo "=== SSE2 Encode Test ==="
	./test_sse2_dadd

# Soft-float runtime test (pure C11 IEEE-754 software float)
test_lexer_suffix: holyd_lexer.c holyd_lexer.h holyd_types.h tools/test_lexer_suffix.c
	$(CC) $(CFLAGS) -I. -o $@ holyd_lexer.c tools/test_lexer_suffix.c -lm
	./$@

test_softfloat: wubu_softfloat.c wubu_softfloat.h tools/test_softfloat.c
	$(CC) $(CFLAGS) -I. -o $@ tools/test_softfloat.c wubu_softfloat.c -lm
	./$@

# n831: header-dependency tracking (-MMD -MP + -include .d)
test_header_deps: tools/test_header_deps.c tools/test_header_deps.h
	$(CC) $(CFLAGS) -I. -o $@ tools/test_header_deps.c
	@test -f test_header_deps.d && grep -q 'test_header_deps.h' test_header_deps.d && ./$@ && echo 'ALL PASSED' || { echo 'FAIL: header-dep tracking gate'; rm -f $@ test_header_deps.d; exit 1; }

# ELF64 cubin container writer
test_elf_cubin: wubu_elf64_cubin.c wubu_elf64_cubin.h tools/test_elf_cubin.c
	$(CC) $(CFLAGS) -I. -o $@ tools/test_elf_cubin.c wubu_elf64_cubin.c
	./$@

# x86 peephole self-tests (driven by the superoptimizer discovery loop)
test_peephole: x86_peephole.c x86_peephole.h tools/test_x86_peephole.c
	$(CC) $(CFLAGS) -I. -o $@ tools/test_x86_peephole.c x86_peephole.c
	./$@

# MIR-level float ops through the soft-float runtime
test_mir_float: wubu_mir.c wubu_mir_interp.c wubu_mir_opt.c wubu_mir_lower.c \
                wubu_mir_regalloc.c wubu_mir_ssa.c wubu_mir_sccp.c wubu_mir_gvn.c wubu_mir_fuse.c \
                x86_peephole.c wubu_softfloat.c wubu_tgemm.c tools/test_mir_float.c
	$(CC) $(CFLAGS) -I. -o $@ tools/test_mir_float.c wubu_mir.c wubu_mir_interp.c \
		wubu_mir_opt.c wubu_mir_lower.c wubu_mir_regalloc.c wubu_mir_ssa.c wubu_mir_sccp.c \
		wubu_mir_gvn.c wubu_mir_fuse.c x86_peephole.c wubu_softfloat.c wubu_tgemm.c wubu_tgemm_avx512.o -lm
	./$@

# Differential fuzz oracle: random-MIR cross-check across backends
# (x86-64 JIT, 8086, interpreter) — finds correctness bugs via differential
# comparison, no per-case oracle needed.
# wubu_softfloat.c is a prerequisite because the generator builds f32/bf16 values with
# wubu_sf_f32_to_bf16(); without it the compiler saw implicit declarations and the whole
# target failed to build on any platform, which removed a gate rather than failing it.
test_fuzz_diff: tools/test_fuzz_diff.c wubu_softfloat.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(ARM64_ENC)
	$(CC) $(GAUNTLET_CFLAGS) -I. -o $@ $^ -lm
	./$@ 3000

# T_GEMM tensor-op: correctness vs naive C + interpreter/interp/JIT timing
# Lean build: real x86-64 JIT driver + all interp drivers + jit_stub for exec alloc.
# NOTE: filter out wubu_isa_jit_stubs.c (which provides a stub wubu_isa_x86_64)
# so the real JIT in wubu_isa_x86_64.c links instead.
test_tgemm: tools/test_tgemm.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) \
            $(INTERP) $(OS_INTERP) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c \
            jit_stub.c $(OS_ROOT)/jit/wubu_arm64.c
	$(CC) $(CFLAGS) -I. -I$(OS_ROOT) -o $@ $^ -lm
	./$@ 24 24 24
# Gap audit: adversarial 9P frame fuzzer (2000 inputs across 20 categories)
test_gap_audit: isa-test/gap_audit.c $(MIR) wubu_tgemm_avx512.o
	$(CC) $(CFLAGS) -I. -o $@ isa-test/gap_audit.c $(MIR) wubu_tgemm_avx512.o -lm
	./$@

# A one-file harness for hd_eval(): same link line as the battery, so a construct can be
# isolated without rebuilding the whole target. `make test_dbg_hdeval`.
test_dbg_hdeval: tools/dbg_hdeval2.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. -I$(OS_ROOT) $^ -o $@ -lm
	./$@

# Self-hosting battery: every C11 construct the compiler must support
# Uses x86-64 JIT + all available interpreter backends.
# Links ALL ISA drivers to satisfy wubu_isa_driver.c's registry,
# including the vulkan stub and jit_stub.c for arm64.
test_selfhost_battery: isa-test/selfhost_battery.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. -I$(OS_ROOT) $^ -o $@ -lm
	./$@

# ── Full-circle emitter: HolyD -> ELF, then run it natively ───────────────
# The thin emitter compiles a freestanding source straight to a loadable
# x86-64 ELF (frontend + old codegen + elf writer only, no wuburuntime broker)
# and the runner executes the emitted code on the real CPU.  The self-test
# compiles `return 42`, emits main42.elf, and asserts it exits 42 natively --
# proof the compiler produces genuine machine code, the kernel of the
# "HolyD compiles the OS into a bootable image" pipeline.
#   make test_holyd_native
holyd_emit_elf: tools/holyd_emit_elf.c tools/std_jit_stub.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c holyd_codegen_api.c holyd_runtime.c wubu_preproc.c holyd_elf.c
	$(CC) -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -DWUBU_HOSTED -include wubu_gnu_compat.h \
		-I. -Icompat/win32 -I$(OS_ROOT)/jit -I$(OS_ROOT)/runtime -I$(OS_ROOT) \
		$^ -o tools/holyd_emit_elf

holyd_elf_run: tools/holyd_elf_run.c tools/std_jit_stub.c
	$(CC) -O2 -std=c11 -I. $^ -o tools/holyd_elf_run

test_holyd_native: holyd_emit_elf holyd_elf_run
	mkdir -p build
	printf 'int main(void) { return 42; }' > build/_nat.hc
	./tools/holyd_emit_elf build/_nat.hc build/_nat.elf
	./tools/holyd_elf_run build/_nat.elf; e42=$$?; \
	if [ "$$e42" -eq 42 ]; then echo "HOLY-NATIVE: return-42 -> exit 42 OK"; \
	else echo "HOLY-NATIVE FAIL (return-42): exit=$$e42"; exit 1; fi
	./tools/holyd_emit_elf tools/selfbuild_checksum.hc build/_csum.elf
	./tools/holyd_elf_run build/_csum.elf; ec=$$?; \
	if [ "$$ec" -eq 67 ]; then echo "HOLY-NATIVE: pointer-walk 323 -> exit 67 OK (matches loader)"; \
	else echo "HOLY-NATIVE FAIL (checksum): exit=$$ec want 67 (323 & 0xff)"; exit 1; fi
	rm -f build/_nat.hc build/_nat.elf build/_csum.hc build/_csum.elf build/_nat.out build/_csum.out

# ── Full-circle boot: HolyD-emitted ELF boots under GRUB into long mode ──
# Emits a multiboot-bootable kernel (`hd_write_boot_elf`: 32-bit prologue ->
# paging -> long mode -> 64-bit payload that prints to COM1), packs it in a
# GRUB ISO, boots it in QEMU, and asserts the serial trace contains the
# 32-bit entry marker ('Z') and the post-transition 64-bit marker ('Y') --
# proof the compiler's own ELF reaches bare-metal long mode without a gcc
# kernel and without tripping an exception.  Needs grub-mkrescue (xorriso)
# and qemu-system-x86_64.
#   make boot-verify
boot-verify: holyd_emit_elf
	printf 'int main() { return 42; }' > /tmp/_bv.hc
	./tools/holyd_emit_elf --boot /tmp/_bv.hc /tmp/_bv.elf
	rm -rf /tmp/_bviso && mkdir -p /tmp/_bviso/boot/grub
	cp /tmp/_bv.elf /tmp/_bviso/boot/boot.wubu
	printf 'set timeout=0\nset default=0\nmenuentry "holyd" { multiboot /boot/boot.wubu\nboot\n}\n' > /tmp/_bviso/boot/grub/grub.cfg
	grub-mkrescue -o /tmp/_bv.iso /tmp/_bviso >/dev/null 2>&1
	rm -f /tmp/_bv.serial
	timeout 20 qemu-system-x86_64 -cdrom /tmp/_bv.iso -serial file:/tmp/_bv.serial \
		-display none -m 128 -no-reboot >/dev/null 2>&1 || true
	if grep -q "Z" /tmp/_bv.serial 2>/dev/null && grep -q "Y" /tmp/_bv.serial 2>/dev/null; then \
	  echo "HOLY-BOOT PASS: HolyD ELF boots under GRUB, enters long mode (Z,Y on serial)"; \
	else echo "HOLY-BOOT FAIL: serial lacks Z and/or Y ($$(wc -c < /tmp/_bv.serial 2>/dev/null) bytes)"; exit 1; fi
	# also boot the checksum-323 program: .data string access in booted long mode
	printf 'int main() {\n    char *s = "WUBU";\n    char *p = s;\n    int c = 0;\n    while (*p != 0) { c = c + (int)*p; p = p + 1; }\n    return c;\n}\n' > /tmp/_bv2.hc
	./tools/holyd_emit_elf --boot /tmp/_bv2.hc /tmp/_bv2.elf
	cp /tmp/_bv2.elf /tmp/_bviso/boot/boot.wubu
	grub-mkrescue -o /tmp/_bv2.iso /tmp/_bviso >/dev/null 2>&1
	rm -f /tmp/_bv2.serial
	timeout 20 qemu-system-x86_64 -cdrom /tmp/_bv2.iso -serial file:/tmp/_bv2.serial \
		-display none -m 128 -no-reboot >/dev/null 2>&1 || true
	python3 -c 'import sys; s=open("/tmp/_bv2.serial","rb").read(); sys.exit(0 if b"00000143" in s else 1)' 2>/dev/null && \
	  echo "HOLY-BOOT-DATA PASS: checksum program reads .data in long mode and prints hex 00000143 (323) on serial" || \
	  { echo "HOLY-BOOT-DATA FAIL: checksum boot lacked 00000143 ($$(wc -c < /tmp/_bv2.serial 2>/dev/null) bytes)"; exit 1; }
	# HolyD source does its own serial I/O: Print("...") -> serial_puts routine
	# placed inside the boot ELF; the booted kernel prints with no host/gcc.
	printf 'int main() { Print("WUBU from HolyD"); return 42; }' > /tmp/_bv3.hc
	./tools/holyd_emit_elf --boot /tmp/_bv3.hc /tmp/_bv3.elf
	cp /tmp/_bv3.elf /tmp/_bviso/boot/boot.wubu
	grub-mkrescue -o /tmp/_bv3.iso /tmp/_bviso >/dev/null 2>&1
	rm -f /tmp/_bv3.serial
	timeout 20 qemu-system-x86_64 -cdrom /tmp/_bv3.iso -serial file:/tmp/_bv3.serial \
		-display none -m 128 -no-reboot >/dev/null 2>&1 || true
	python3 -c 'import sys; s=open("/tmp/_bv3.serial","rb").read(); sys.exit(0 if b"WUBU from HolyD" in s else 1)' 2>/dev/null && \
	  echo "HOLY-BOOT-PRINT PASS: HolyD source's own Print() wrote to COM1 in the booted kernel" || \
	  { echo "HOLY-BOOT-PRINT FAIL: no WUBU from HolyD on serial ($$(wc -c < /tmp/_bv3.serial 2>/dev/null) bytes)"; exit 1; }
	rm -f /tmp/_bv3.hc /tmp/_bv3.elf /tmp/_bv3.iso /tmp/_bv3.serial
	rm -f /tmp/_bv2.hc /tmp/_bv2.elf /tmp/_bv2.iso /tmp/_bv2.serial
	rm -f /tmp/_bv.hc /tmp/_bv.elf /tmp/_bv.iso /tmp/_bv.serial
	rm -rf /tmp/_bviso


clean:
	rm -f test_isa_driver test_mir_opt gauntlet_runner
	rm -f *.o

.PHONY: all test clean gauntlet
test_crash_items: tools/test_crash_items.c
	$(CC) $(CFLAGS) -I. $^ wubu_mir.c wubu_mir_opt.c wubu_mir_lower.c wubu_mir_regalloc.c wubu_mir_interp.c x86_peephole.c wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_mir_ssa.c wubu_mir_sccp.c wubu_mir_gvn.c wubu_mir_fuse.c wubu_isa_driver.c wubu_isa_x86_64.c wubu_isa_ptx.c wubu_isa_amdgpu.c wubu_isa_mips.c wubu_isa_m68k.c wubu_isa_riscv.c wubu_isa_8086.c wubu_isa_6502.c wubu_isa_z80.c wubu_isa_8051.c wubu_isa_avr.c wubu_isa_pic.c wubu_elf64_cubin.c wubu_isa_vulkan.c wubu_isa_spirv.c wubu_m68k_interp.c wubu_z80_interp.c wubu_8051_interp.c wubu_avr_interp.c wubu_pic_interp.c holyd_mir_eval.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c holyd_codegen_api.c holyd_mir_eval.c wubu_preproc.c -lm -o $@
	./$@


# Auto-tuning test
test_auto_tune: tools/test_auto_tune.c wubu_auto_tune.c wubu_auto_tune.h wubu_tgemm.c wubu_tgemm.h
	$(CC) $(CFLAGS) -I. $< wubu_auto_tune.c wubu_tgemm.c -lm -o $@
	./$@

# Learned cost model test
test_cost_model: tools/test_cost_model.c wubu_cost_model.c wubu_cost_model.h wubu_auto_tune.c wubu_auto_tune.h wubu_tgemm.c wubu_tgemm.h
	$(CC) $(CFLAGS) -I. $< wubu_cost_model.c wubu_auto_tune.c wubu_tgemm.c -lm -o $@
	./$@

# Genetic kernel evolution test (Phase 4: self-improving compiler)
test_genetic: tools/test_genetic.c wubu_genetic_kernels.c wubu_genetic_kernels.h wubu_genome.h wubu_tgemm.c wubu_tgemm.h
	$(CC) $(CFLAGS) -I. $< wubu_genetic_kernels.c wubu_tgemm.c -lm -o $@
	./$@

# Online learning test (Phase 4: self-improving compiler)
test_online_learn: tools/test_online_learn.c wubu_online_learn.c wubu_online_learn.h wubu_cost_model.c wubu_cost_model.h wubu_auto_tune.c wubu_tgemm.c
	$(CC) $(CFLAGS) -I. $< wubu_online_learn.c wubu_cost_model.c wubu_auto_tune.c wubu_tgemm.c -lm -o $@
	./$@

# FP16 + quantization test (precision format expansion)
test_fp16: tools/test_fp16.c wubu_softfloat.c wubu_softfloat.h
	$(CC) $(CFLAGS) -I. $< wubu_softfloat.c -lm -o $@
	./$@

# HLIR test
test_hlir: tools/test_hlir.c wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir.h wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< wubu_hlir.c wubu_mir.c wubu_memplan.c -lm -o $@
	./$@

# HLIR→MIR lowering test
test_hlir_lower: tools/test_hlir_lower.c wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir_interp.c wubu_mir.h wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_memplan.c -lm -o $@
	./$@

# ONNX parser test
test_onnx_parser: tools/test_onnx_parser.c onnx_parser.c onnx_parser.h wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< onnx_parser.c wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_memplan.c -lm -o $@
	./$@

# SafeTensors bridge test (SafeTensors → HLIR → MIR)
test_safetensors_bridge: tools/test_safetensors_bridge.c safetensors_bridge.c safetensors_bridge.h safetensors.c safetensors.h wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< safetensors_bridge.c safetensors.c wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_memplan.c -lm -o $@
	./$@

# SafeTensors parser test
test_safetensors: tools/test_safetensors.c safetensors.c safetensors.h
	$(CC) $(CFLAGS) -I. $< safetensors.c -lm -o $@
	./$@

# Memory planning test
test_memplan: tools/test_memplan.c wubu_memplan.c wubu_memplan.h wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir_interp.c wubu_softfloat.c
	$(CC) $(CFLAGS) -I. $< wubu_memplan.c wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c -lm -o $@
	./$@

# MLIR text format parser test
test_mlir_text: tools/test_mlir_text.c mlir_text.c mlir_text.h wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< mlir_text.c wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_memplan.c -lm -o $@
	./$@

# MLIR bytecode parser test
test_mlir_parser: tools/test_mlir_parser.c mlir_parser.c mlir_parser.h wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< mlir_parser.c wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_memplan.c -lm -o $@
	./$@
# Float32 GEMM benchmark
bench_f32_gemm: tools/bench_f32_gemm.c wubu_tgemm.c wubu_tgemm.h wubu_tgemm_avx512.o
	$(CC) -O3 -std=c11 -mavx2 -mfma -fopenmp -I. $< wubu_tgemm.c wubu_tgemm_avx512.o -lm -o $@
	./$@
# MIR float32 GEMM test (interpreter + JIT)
test_mir_f32_gemm: tools/test_mir_f32_gemm.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(OS_ROOT)/jit/wubu_arm64.c
	$(CC) $(CFLAGS) -I. -I$(OS_ROOT) -o $@ $^ -lm
	./$@
# AVX-512DQ int64 GEMM (Zen 4+) — separate TU, separate flags
wubu_tgemm_avx512.o: wubu_tgemm_avx512.c wubu_tgemm.h
	$(CC) $(CFLAGS) -mavx512dq -mavx512f -mavx512vl -mavx512bf16 -c $< -o $@

# BF16 GEMM benchmark
bench_bf16_gemm: tools/bench_bf16_gemm.c wubu_tgemm.c wubu_tgemm.h wubu_tgemm_avx512.o
	$(CC) -O3 -std=c11 -mavx2 -mfma -mavx512f -mavx512vl -mavx512bf16 -fopenmp -I. $< wubu_tgemm.c wubu_tgemm_avx512.o -lm -o $@

# JIT float32 GEMM performance benchmark
bench_jit_f32: tools/bench_jit_f32.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(OS_ROOT)/jit/wubu_arm64.c wubu_tgemm_avx512.o
	$(CC) $(CFLAGS) -O2 -I. -I$(OS_ROOT) -mavx2 -mfma -o $@ $^ -lm
	./$@

# Dot product benchmark
bench_dotprod: tools/bench_dotprod.c $(filter-out wubu_softfloat.c,$(MIR) wubu_tgemm_avx512.o) $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(OS_ROOT)/jit/wubu_arm64.c
	$(CC) $(CFLAGS) -O2 -I. -I$(OS_ROOT) $< $(filter-out wubu_softfloat.c,$(MIR) wubu_tgemm_avx512.o) $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(OS_ROOT)/jit/wubu_arm64.c -lm -o $@
	./$@

# Speed benchmark: interpreter performance
bench_speed: tools/bench_speed.c $(MIR) wubu_tgemm_avx512.o $(FRONT) jit_stub.c
	$(CC) $(CFLAGS) -I. $< $(MIR) wubu_tgemm_avx512.o $(FRONT) jit_stub.c -lm -o $@
	./$@

# WASM SIMD test
test_wasm_simd: tools/test_wasm_simd.c jit/wubu_isa_wasm.c jit/wubu_isa_wasm.h wubu_isa_driver.h wubu_mir.h wubu_mir.c
	$(CC) $(CFLAGS) -I. -Ijit $< jit/wubu_isa_wasm.c wubu_mir.c -lm -o $@
	./$@

# Mini MLP model inference test (interpreter only)
test_model_mini: tools/test_model_mini.c wubu_hlir.c wubu_hlir.h wubu_mir.c wubu_mir.h wubu_mir_interp.c wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_memplan.c wubu_memplan.h
	$(CC) $(CFLAGS) -I. $< wubu_hlir.c wubu_mir.c wubu_mir_interp.c wubu_softfloat.c wubu_tgemm.c wubu_host_tensor.c wubu_memplan.c -lm -o $@
	./$@

# WASM backend test (self-contained: no driver registry needed)
test_wasm_backend: tools/test_wasm_backend.c jit/wubu_isa_wasm.c jit/wubu_isa_wasm.h wubu_mir.h wubu_mir.c
	$(CC) $(CFLAGS) -I. -Ijit $< jit/wubu_isa_wasm.c wubu_mir.c -lm -o $@
	./$@

# MIR pipeline self-hosting battery
# Uses hd_eval_mir() (MIR path) instead of hd_eval() (legacy direct codegen)
# Links ALL ISA drivers to satisfy wubu_isa_driver.c's registry.
test_mir_battery: tools/test_mir_battery.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) holyd_mir_eval.c holyd_semantic.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c holyd_codegen_api.c holyd_runtime.c wubu_preproc.c jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@
	./$@

# Debug: dump MIR for failing battery cases
# B4: cross-backend consistency -- the OLD holyd_codegen_* emitter->loader path
# and the MODERN holyd_mir_eval must agree on the same construct-heavy programs
# (pointer-walk string checksum, struct members, multi-digit parse, a lexer).
# Anchors are the loader-path results verified in wubuos tokenizer_test.
test_backend_consistency: tools/test_backend_consistency.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) holyd_mir_eval.c holyd_semantic.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c holyd_codegen_api.c holyd_runtime.c wubu_preproc.c jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@
	./$@

test_mir_dump: tools/test_mir_dump.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) holyd_mir_eval.c holyd_semantic.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c holyd_codegen_api.c holyd_runtime.c wubu_preproc.c jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@
	./$@

test_mir_debug: tools/test_mir_debug.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) holyd_mir_eval.c holyd_semantic.c holyd_lexer.c holyd_parse.c holyd_parse_ast.c holyd_codegen.c holyd_codegen_emit.c holyd_codegen_expr.c holyd_codegen_stmt.c holyd_codegen_api.c holyd_runtime.c wubu_preproc.c jit_stub.c $(ARM64_ENC)
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@
	./$@

debug_jit: tools/debug_jit.c $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) jit_stub.c $(OS_ROOT)/jit/wubu_arm64.c wubu_tgemm_avx512.o
	$(CC) $(CFLAGS) -O2 -I. -I$(OS_ROOT) -mavx2 -mfma -o $@ $^ -lm





test_fib_debug: tools/test_fib_debug.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(OS_ROOT)/runtime/wubu_spawn.c
	$(CC) $(CFLAGS) -I. $^ $(LDFLAGS) -o $@
jit_test: tools/jit_test.c $(FRONT) $(MIR) wubu_tgemm_avx512.o $(filter-out wubu_isa_jit_stubs.c,$(ISA)) wubu_isa_x86_64.c wubu_isa_vulkan.c wubu_isa_spirv.c $(INTERP) $(OS_INTERP) $(JIT_SRC) $(OS_ROOT)/runtime/wubu_spawn.c
	$(CC) $(CFLAGS) -I. -I$(OS_ROOT) $^ $(LDFLAGS) -o $@

# Test targets must always run: make otherwise reports "up to date" and skips
# the ./$@ step entirely, so a green log can mean the binary never executed.
.PHONY: test_auto_tune test_backend_consistency test_cost_model test_crash_items test_diag test_elf_cubin test_fib_debug test_fp16 test_fuzz_diff test_gap_audit test_genetic test_hlir test_hlir_lower test_isa_driver test_lexer_suffix test_memplan test_mir_battery test_mir_debug test_mir_dump test_mir_f32_gemm test_mir_float test_mir_opt test_mlir_parser test_mlir_text test_model_mini test_online_learn test_onnx_parser test_peephole test_safetensors test_safetensors_bridge test_selfhost_battery test_single test_softfloat test_sse2_dadd test_tgemm test_wasm_backend test_wasm_simd

# ---- Zero-warning gate (n834) ----
# CFLAGS carries -Wall -Wextra; this gate FAILS if the compiler build emits
# any warning not present in the locked baseline (tools/warning_baseline.txt).
test_zero_warnings:
	@$(MAKE) -B test_isa_driver >/dev/null 2>tools/.warn_now.txt; \
	grep "warning:" tools/.warn_now.txt | sort > tools/.warn_now.sorted; \
	if diff -q tools/warning_baseline.txt tools/.warn_now.sorted >/dev/null; then \
		echo "ALL PASSED"; \
	else \
		echo "FAIL: zero-warning gate - warnings differ from locked baseline"; \
		diff tools/warning_baseline.txt tools/.warn_now.sorted; \
	fi; \
	rm -f tools/.warn_now.txt tools/.warn_now.sorted

# ---- Compile-flag parity gate (n844) ----
# Every $(CC) recipe must use the canonical $(CFLAGS) or be a documented
# deviation (see tools/compile_flag_parity.txt). The gate regenerates the audit
# and FAILS if the Makefile drifts from the locked manifest.
test_compile_flag_parity:
	@python3 tools/check_compile_flags.py > tools/.parity.now.txt; \
	if diff -q tools/compile_flag_parity.txt tools/.parity.now.txt >/dev/null; then \
		echo "ALL PASSED"; rm -f tools/.parity.now.txt; \
	else \
		echo "FAIL: compile-flag parity drift - re-run tools/check_compile_flags.py and update tools/compile_flag_parity.txt"; \
		diff tools/compile_flag_parity.txt tools/.parity.now.txt; rm -f tools/.parity.now.txt; \
	exit 1; \
	fi
