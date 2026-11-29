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

    int64_t (*fn)(void) = (int64_t (*)(void))hd_compile_func(src, func);
    if (!fn) {
        /* A parse/codegen failure is a result, not a crash: report the entry
         * point that was missing so a fixture suite can name the gap. */
        fprintf(stderr, "compile failed: no function '%s' in %s\n", func, path);
        free(src);
        return 2;
    }
    int64_t r = fn();
    printf("%lld\n", (long long)r);
    fflush(stdout);
    free(src);
    return (int)(r & 0xff);
}
