/* holyd_run.c -- compile a HolyC source to native code and RUN it.
 *
 * The gate that the parse suite cannot be: parse proves holyd accepted the
 * file, this proves what holyd computed. holyd compiles in-process and hands
 * back a function pointer, so nothing is written to disk and nothing needs
 * relocating -- which also sidesteps the one real limitation of the ELF export
 * path (function calls are patched to absolute JIT addresses at emit time, so
 * a dumped .elf only runs inside the process that produced it).
 *
 *   holyd_run file.HC            # compile main(), run it, print its value
 *   holyd_run -e 'expr'          # evaluate one expression
 *   holyd_run file.HC --func f   # call a different entry point
 *
 * Exit code: the returned value & 0xff (0..255), or 2 on compile failure, so a
 * shell can assert on it directly.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "holyd_types.h"

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

void *hd_compile_func(const char *source, const char *func_name);
int64_t hd_eval(const char *source);

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    return buf;
}

#if defined(_WIN32)
/* holyd emits System V code: rdi/rsi/rdx/rcx/r8/r9 are scratch there, but on
 * Win64 rdi/rsi/rbx/r12-r15 are CALLEE-saved. Calling generated code straight
 * from C therefore corrupts the caller's own locals -- which surfaced as a
 * fault inside the C runtime (heap/printf) *after* the compiled function had
 * returned the right value. Save them in our own data and restore after. */
/* `used`: only the asm below refers to it, so the optimiser would drop it. */
__attribute__((used)) static int64_t g_hd_saved[7];
__attribute__((naked))
static int64_t hd_call_preserving(void *fn) {
    __asm__(
        "movq %rbx, g_hd_saved+0(%rip)\n"
        "movq %rsi, g_hd_saved+8(%rip)\n"
        "movq %rdi, g_hd_saved+16(%rip)\n"
        "movq %r12, g_hd_saved+24(%rip)\n"
        "movq %r13, g_hd_saved+32(%rip)\n"
        "movq %r14, g_hd_saved+40(%rip)\n"
        "movq %r15, g_hd_saved+48(%rip)\n"
        /* Every emitted body opens with sub $0x100 (or more) and then uses the
         * space below RSP, so the callee needs a real budget, not 16 bytes of
         * alignment slack. Sizing this too small silently overwrote the C
         * caller's locals and faulted later inside ucrtbase. */
        "sub $65600, %rsp\n"
        "call *%rcx\n"
        "add $65600, %rsp\n"
        "movq g_hd_saved+0(%rip), %rbx\n"
        "movq g_hd_saved+8(%rip), %rsi\n"
        "movq g_hd_saved+16(%rip), %rdi\n"
        "movq g_hd_saved+24(%rip), %r12\n"
        "movq g_hd_saved+32(%rip), %r13\n"
        "movq g_hd_saved+40(%rip), %r14\n"
        "movq g_hd_saved+48(%rip), %r15\n"
        "ret\n");
}
static LONG WINAPI hd_fault_filter(EXCEPTION_POINTERS *ep) {
    void *rip = (void *)ep->ContextRecord->Rip;
    /* Name the module that owns RIP: a fault inside ucrtbase/ntdll is a
     * corrupted caller, one inside a 0x0000-prefixed private mapping is the
     * compiled code itself. */
    char modname[MAX_PATH] = "?";
    HMODULE mods[256]; DWORD need = 0;
    HANDLE hp = GetCurrentProcess();
    if (EnumProcessModules(hp, mods, sizeof mods, &need)) {
        DWORD n = need / sizeof(HMODULE);
        for (DWORD i = 0; i < n; i++) {
            MODULEINFO mi;
            if (GetModuleInformation(hp, mods[i], &mi, sizeof mi) &&
                (uint8_t *)rip >= (uint8_t *)mi.lpBaseOfDll &&
                (uint8_t *)rip < (uint8_t *)mi.lpBaseOfDll + mi.SizeOfImage) {
                GetModuleFileNameA(mods[i], modname, sizeof modname);
                break;
            }
        }
    }
    fprintf(stderr, "fault at rip=%p code=0x%lx module=%s access=%s %p\n",
            rip, (unsigned long)ep->ExceptionRecord->ExceptionCode, modname,
            ep->ExceptionRecord->ExceptionInformation[0] ? "write" : "read",
            (void *)ep->ExceptionRecord->ExceptionInformation[1]);
    /* A raw stack scan: with no __try there is no other way to say WHICH call
     * of ours corrupted what. Resolve these with addr2line against the exe. */
    fprintf(stderr, "  image base %p\n", (void *)GetModuleHandleA(NULL));
    void *frames[16];
    USHORT nf = RtlCaptureStackBackTrace(1, 16, frames, NULL);
    for (USHORT i = 0; i < nf; i++)
        fprintf(stderr, "  #%u %p\n", (unsigned)i, frames[i]);
    fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

int main(int argc, char **argv) {
    const char *path = NULL, *func = "main", *expr = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-e") && i + 1 < argc) expr = argv[++i];
        else if (!strcmp(argv[i], "--func") && i + 1 < argc) func = argv[++i];
        else path = argv[i];
    }
    if (!path && !expr) {
        fprintf(stderr, "usage: holyd_run file.HC [--func name]\n"
                        "       holyd_run -e 'expression'\n");
        return 2;
    }

    if (expr) {
        int64_t v = hd_eval(expr);
        printf("%lld\n", (long long)v);
        return (int)(v & 0xff);
    }

    char *src = slurp(path);
    if (!src) { fprintf(stderr, "cannot read %s\n", path); return 2; }

#if defined(_WIN32)
    /* A JIT'd body that faults kills the process with a bare 0xC0000005 and no
     * address. Report RIP instead: "the compiled code jumped to X" is a
     * different bug from "the compiler crashed". MinGW has no __try, so this
     * is the process-wide last-chance filter. */
    SetUnhandledExceptionFilter(hd_fault_filter);
#endif
    int64_t (*fn)(void) = (int64_t (*)(void))hd_compile_func(src, func);
    if (!fn) {
        /* A parse/codegen failure is a result, not a crash: report the entry
         * point that was missing so a fixture suite can name the gap. */
        fprintf(stderr, "compile failed: no function '%s' in %s\n", func, path);
        free(src);
        return 2;
    }
    if (getenv("HOLYD_TRACE")) { fprintf(stderr, "compiled ok fn=%p\n", (void *)fn); fflush(stderr); }
#if defined(_WIN32)
    int64_t r = hd_call_preserving((void *)fn);
#else
    int64_t r = fn();
#endif
    if (getenv("HOLYD_TRACE")) { fprintf(stderr, "ran fn()\n"); fflush(stderr); }
    printf("%lld\n", (long long)r);
    fflush(stdout);
    free(src);
    return (int)(r & 0xff);
}
