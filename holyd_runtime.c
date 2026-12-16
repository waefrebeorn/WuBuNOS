/*
 * holyd_runtime.c  --  WuBuOS HolyD personality runtime (host effects)
 *
 * Implements the small set of HolyD / TempleOS library functions the
 * era demo and the desktop HolyD terminal actually call:
 *   - Print(const char *)        -> host stdout
 *   - FpWriteFile(name, contents) -> host file create+write
 *
 * These are REAL host operations, not stubs. They are registered as extern
 * C functions with the HolyD JIT (see holyd_codegen_api.c) so a compiled
 * `Print("...")` / `FpWriteFile(...)` becomes a real host call instead of a
 * null-pointer `call 0` (the previous behaviour, which SIGSEGV'd).
 *
 * C11, self-contained; depends only on holyd_codegen.h for the registration
 * API. ABI: System V AMD64 (args in rdi, rsi, ...; result in rax).
 */

#include "holyd_codegen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -- SysV -> Microsoft x64 argument shims (Windows host) --------------------
 *
 * Generated code passes arguments System V style (rdi, rsi, rdx, rcx, r8, r9).
 * Every host extern it calls -- Print, FpWriteFile, strlen, memcpy ... -- was
 * compiled by the MSVC-ABI compiler, which reads the first four in rcx, rdx,
 * r8, r9 and requires 32 bytes of shadow space. Calling one directly from
 * generated code therefore hands it garbage: `strlen(x)` read rcx, and the
 * self-hosting battery reported strlen/strcmp/memcpy as CRASH while every
 * pure-arithmetic probe passed.
 *
 * These stubs shuffle the first four arguments into the Microsoft registers,
 * reserve the shadow space, call the real function and return its rax. They
 * are emitted as top-level asm so the address handed to the JIT is the shim
 * itself (a C wrapper would be entered with the same wrong registers). */
#if defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
#define WUBU_ABI_SHIM 1

/* Declared so the address-taking code below sees real symbols; the bodies are
 * the asm labels emitted immediately after. */
void hdabi_print(void);  void hdabi_fpwrite(void);
void hdabi_strlen(void); void hdabi_strcmp(void); void hdabi_strcpy(void);
void hdabi_memcpy(void); void hdabi_memset(void); void hdabi_memcmp(void);

#define WUBU_SYSV_STUB(shim, target) \
    ".text\n" \
    ".globl " #shim "\n" \
    ".def " #shim "; .scl 2; .type 32; .endef\n" \
    #shim ":\n" \
    "  movq %rdx, %r10\n" \
    "  movq %rcx, %r11\n" \
    "  movq %rdi, %rcx\n" \
    "  movq %rsi, %rdx\n" \
    "  movq %r10, %r8\n" \
    "  movq %r11, %r9\n" \
    "  subq $0x28, %rsp\n" \
    "  call " #target "\n" \
    "  addq $0x28, %rsp\n" \
    "  ret\n"

__asm__(WUBU_SYSV_STUB(hdabi_print,     wubu_print)
        WUBU_SYSV_STUB(hdabi_fpwrite,   wubu_fp_write_file)
        WUBU_SYSV_STUB(hdabi_strlen,    strlen)
        WUBU_SYSV_STUB(hdabi_strcmp,    strcmp)
        WUBU_SYSV_STUB(hdabi_strcpy,    strcpy)
        WUBU_SYSV_STUB(hdabi_memcpy,    memcpy)
        WUBU_SYSV_STUB(hdabi_memset,    memset)
        WUBU_SYSV_STUB(hdabi_memcmp,    memcmp));

void *hdabi_addr_print(void)    { return (void *)hdabi_print; }
void *hdabi_addr_fpwrite(void)  { return (void *)hdabi_fpwrite; }
void *hdabi_addr_strlen(void)   { return (void *)hdabi_strlen; }
void *hdabi_addr_strcmp(void)   { return (void *)hdabi_strcmp; }
void *hdabi_addr_strcpy(void)   { return (void *)hdabi_strcpy; }
void *hdabi_addr_memcpy(void)   { return (void *)hdabi_memcpy; }
void *hdabi_addr_memset(void)   { return (void *)hdabi_memset; }
void *hdabi_addr_memcmp(void)   { return (void *)hdabi_memcmp; }
#else
#define HD_EXTERN(fn) ((void *)(fn))
#endif

/* -- HolyD runtime host functions --------------------------------- */

/* Print(const char *s) -- emit a NUL-terminated string to stdout. */
int64_t wubu_print(const char *s) {
    if (!s) return -1;
    fputs(s, stdout);
    fflush(stdout);
    return (int64_t)strlen(s);
}

/* FpWriteFile(const char *name, const char *contents) -- create/truncate
 * the named file and write the contents into it. Returns byte count on
 * success, -1 on failure. */
int64_t wubu_fp_write_file(const char *name, const char *contents) {
    if (!name || !contents) return -1;
    FILE *f = fopen(name, "wb");
    if (!f) return -1;
    size_t len = strlen(contents);
    size_t got = fwrite(contents, 1, len, f);
    fclose(f);
    return (got == len) ? (int64_t)len : -1;
}

/* -- libc string/memory functions the kernel + desktop C code calls.
 * These are real host libc calls, registered so a compiled `strlen(s)`,
 * `strcmp(a,b)`, `memcpy(d,s,n)`, `memset(p,v,n)` resolves to the actual
 * libc symbol instead of the unresolved trap. Each wrapper keeps the SysV
 * register ABI (rdi/rsi/rdx/rcx, result in rax) with a cdecl-clean
 * signature. */

int64_t wubu_strlen(const char *s)    { return (int64_t)strlen(s); }
int64_t wubu_strcmp(const char *a, const char *b) { return strcmp(a, b); }
int64_t wubu_strcpy(char *d, const char *s) { return (int64_t)(uintptr_t)strcpy(d, s); }
int64_t wubu_memcpy(void *d, const void *s, size_t n) {
    memcpy(d, s, n); return (int64_t)(uintptr_t)d;
}
int64_t wubu_memset(void *p, int v, size_t n) {
    memset(p, v, n); return (int64_t)(uintptr_t)p;
}
int64_t wubu_memcmp(const void *a, const void *b, size_t n) {
    return memcmp(a, b, n);
}

/* -- Extern registration ------------------------------------------ */

/* Register the HolyD personality runtime functions with a codegen context
 * so the JIT resolves `Print` / `FpWriteFile` to real host addresses. */
#include <math.h>   /* pow() for the hd_pow_d runtime helper */

/* Runtime helpers for the HolyC backtick power operator (and logical xor codegen). */
int64_t hd_ipow(int64_t b, int64_t e) {
    if (e < 0) return 0;                 /* negative exponent -> 0 (integer domain) */
    int64_t result = 1;
    while (e > 0) {
        if (e & 1) result *= b;
        b *= b;
        e >>= 1;
    }
    return result;
}
double hd_pow_d(double a, double b) { return pow(a, b); }

void hd_register_holyd_runtime(HDGen *gen) {
    if (!gen) return;
    if (gen->n_extern_funcs >= 32) return;

    gen->extern_funcs[gen->n_extern_funcs].c_name[0] = '\0';
    strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, "Print",
            HD_MAX_IDENT_LEN - 1);
    gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
#ifdef WUBU_ABI_SHIM
    gen->extern_funcs[gen->n_extern_funcs].func_addr = hdabi_addr_print();
#else
    gen->extern_funcs[gen->n_extern_funcs].func_addr = (void *)wubu_print;
#endif
    gen->n_extern_funcs++;

    if (gen->n_extern_funcs >= 32) return;
    strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, "FpWriteFile",
            HD_MAX_IDENT_LEN - 1);
    gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
#ifdef WUBU_ABI_SHIM
    gen->extern_funcs[gen->n_extern_funcs].func_addr = hdabi_addr_fpwrite();
#else
    gen->extern_funcs[gen->n_extern_funcs].func_addr = (void *)wubu_fp_write_file;
#endif
    gen->n_extern_funcs++;

    /* -i_make_shit_code: every language's favorite function, registered
     * so ANY submitted language's most common call resolves instead of
     * a null-pointer SIGSEGV (we ballin). */
    if (gen->n_extern_funcs >= 32) return;
    strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, "print",
            HD_MAX_IDENT_LEN - 1);
    gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
#ifdef WUBU_ABI_SHIM
    gen->extern_funcs[gen->n_extern_funcs].func_addr = hdabi_addr_print();
#else
    gen->extern_funcs[gen->n_extern_funcs].func_addr = (void *)wubu_print;
#endif
    gen->n_extern_funcs++;

    if (gen->n_extern_funcs >= 32) return;
    strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, "puts",
            HD_MAX_IDENT_LEN - 1);
    gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
#ifdef WUBU_ABI_SHIM
    gen->extern_funcs[gen->n_extern_funcs].func_addr = hdabi_addr_print();
#else
    gen->extern_funcs[gen->n_extern_funcs].func_addr = (void *)wubu_print;
#endif
    gen->n_extern_funcs++;

    /* libc string/memory functions every kernel driver + the desktop use.
     * On a Windows host these are the SysV->MS argument shims, not the C
     * wrappers: generated code passes args in rdi/rsi, the wrappers read
     * rcx/rdx. Everywhere else the wrappers are the SysV entry point. */
    struct { const char *name; void *addr; } const libc[] = {
#ifdef WUBU_ABI_SHIM
        { "strlen",  hdabi_addr_strlen()  },
        { "strcmp",  hdabi_addr_strcmp()  },
        { "strcpy",  hdabi_addr_strcpy()  },
        { "memcpy",  hdabi_addr_memcpy()  },
        { "memset",  hdabi_addr_memset()  },
        { "memcmp",  hdabi_addr_memcmp()  },
#else
        { "strlen",  (void *)wubu_strlen  },
        { "strcmp",  (void *)wubu_strcmp  },
        { "strcpy",  (void *)wubu_strcpy  },
        { "memcpy",  (void *)wubu_memcpy  },
        { "memset",  (void *)wubu_memset  },
        { "memcmp",  (void *)wubu_memcmp  },
#endif
    };
    for (size_t i = 0; i < sizeof(libc) / sizeof(libc[0]); i++) {
        if (gen->n_extern_funcs >= 32) return;
        strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, libc[i].name,
                HD_MAX_IDENT_LEN - 1);
        gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
        gen->extern_funcs[gen->n_extern_funcs].func_addr = libc[i].addr;
        gen->n_extern_funcs++;
    }

    /* Backtick power helpers (plain C, no ABI shim — callable directly). */
    static const struct { const char *name; void *addr; } pow_helpers[] = {
        { "hd_ipow", (void *)hd_ipow },
        { "hd_pow_d", (void *)hd_pow_d },
    };
    for (size_t i = 0; i < sizeof(pow_helpers) / sizeof(pow_helpers[0]); i++) {
        if (gen->n_extern_funcs >= 32) return;
        strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, pow_helpers[i].name,
                HD_MAX_IDENT_LEN - 1);
        gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
        gen->extern_funcs[gen->n_extern_funcs].func_addr = pow_helpers[i].addr;
        gen->n_extern_funcs++;
    }
}

/* Boot-image runtime: the print builtins resolve to the serial_puts routine
 * the boot ELF places at HD_SERIAL_PUTS_OFF, so compiled HolyD code does real
 * COM1 output in the booted kernel.  Same SysV ABI as wubu_print (arg0 in
 * rdi). */
void hd_register_boot_runtime(HDGen *gen, uintptr_t serial_puts_addr) {
    if (!gen || serial_puts_addr == 0) return;
    static const char *const names[] = { "print", "Print", "puts" };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (gen->n_extern_funcs >= 32) return;
        strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, names[i],
                HD_MAX_IDENT_LEN - 1);
        gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
        gen->extern_funcs[gen->n_extern_funcs].func_addr = (void *)serial_puts_addr;
        gen->n_extern_funcs++;
    }
}

/* Freestanding syscall stubs for non-boot ELF emits (tools/holyd_emit_elf
 * without --boot, and `holyd -emit-elf`).  hd_write_elf places real
 * machine-code write(2)/exit(2) stubs at fixed VAs inside the image (see
 * holyd_elf.c and the layout constants in holyd_codegen.h).  Registering them
 * here makes the codegen emit direct calls to those addresses instead of
 * treating `write` as an unresolved function-pointer variable and calling
 * through a garbage pointer (#GP).  SysV ABI: write(fd,buf,n) in
 * rdi/rsi/rdx with the byte count in rax; exit(n) in rdi, never returns. */
void hd_register_freestanding_stubs(HDGen *gen) {
    if (!gen) return;
    static const struct { const char *name; uintptr_t addr; } stubs[] = {
        { "write", (uintptr_t)HD_ELF_WRITE_STUB_VA },
        { "Write", (uintptr_t)HD_ELF_WRITE_STUB_VA },
        { "exit",  (uintptr_t)HD_ELF_EXIT_STUB_VA  },
        { "Exit",  (uintptr_t)HD_ELF_EXIT_STUB_VA  },
    };
    for (size_t i = 0; i < sizeof(stubs) / sizeof(stubs[0]); i++) {
        if (gen->n_extern_funcs >= 32) return;
        gen->extern_funcs[gen->n_extern_funcs].c_name[0] = '\0';
        strncpy(gen->extern_funcs[gen->n_extern_funcs].c_name, stubs[i].name,
                HD_MAX_IDENT_LEN - 1);
        gen->extern_funcs[gen->n_extern_funcs].c_name[HD_MAX_IDENT_LEN - 1] = '\0';
        gen->extern_funcs[gen->n_extern_funcs].func_addr = (void *)stubs[i].addr;
        gen->n_extern_funcs++;
    }
}
