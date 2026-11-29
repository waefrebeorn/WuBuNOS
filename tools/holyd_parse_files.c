/*
 * holyd_parse_files.c -- parse-only conformance probe for the HolyC corpus.
 *
 * The analogue of `gcc -fsyntax-only`: lex and parse each file, never emit or
 * run. Exit 0 if every file parses, 1 if any fails.
 *
 *   holyd_parse_files [-q] file.HC [more.HC ...]
 *   holyd_parse_files [-q] --list files.txt
 *
 * -q prints only the failures (the corpus runner wants the failure lines, not
 * 475 PASS lines). --raw skips the preprocessor.
 *
 * Preprocessing is the default because the HolyC corpus is unreadable without
 * it: 172 of TempleOS's 475 .HC files open with #include/#define and the lexer
 * has no '#' token. The HolyC preprocessor is fused into the lexer in TempleOS,
 * so running wubu_preprocess() here is the same position in the pipeline.
 *
 * Why parse-only: TempleOS .HC sources have no main() and run top-level
 * statements on load, so a "compile and execute" gate does not apply to them.
 * Syntax/declaration coverage is what a corpus can measure today.
 */
#include "holyd.h"
#include "wubu_preproc.h"   /* #define/#include/#ifdef before the lexer */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_quiet = 0;

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    char *b = (char *)malloc((size_t)n + 1);
    if (!b) { fclose(f); return NULL; }
    size_t got = fread(b, 1, (size_t)n, f);
    b[got] = 0;
    fclose(f);
    return b;
}

/* Returns 0 when the file parses. On failure prints
 *   FAIL <file>: <stage>: <message>   (one line, so the driver can group) */
static int g_raw = 0;

static int parse_one(const char *path) {
    char *src = slurp(path);
    if (!src) { printf("FAIL %s: io: cannot read\n", path); return 1; }

    char *pp = NULL;
    if (!g_raw) { pp = wubu_preprocess(src); if (pp) { free(src); src = pp; } }

    HDLexer lex;
    hd_lex_init(&lex, src);
    if (lex.has_error) {
        printf("FAIL %s: lex: %s\n", path, lex.error[0] ? lex.error : "(no message)");
        free(src);
        return 1;
    }

    HDParser parse;
    hd_parse_init(&parse, &lex);
    HDASTNode *ast = hd_parse_compilation_unit(&parse);
    int bad = parse.has_error || !ast;
    if (bad)
        printf("FAIL %s: parse: %s\n", path,
               parse.has_error ? "syntax error" : "no AST");
    else if (!g_quiet)
        printf("PASS %s\n", path);

    hd_ast_free(ast);
    free(src);
    return bad;
}

int main(int argc, char **argv) {
    int argi = 1;
    if (argi < argc && strcmp(argv[argi], "-q") == 0) { g_quiet = 1; argi++; }
    if (argi < argc && strcmp(argv[argi], "--raw") == 0) { g_raw = 1; argi++; }

    int files = 0, fails = 0;

    if (argi < argc && strcmp(argv[argi], "--list") == 0) {
        if (argi + 1 >= argc) { fprintf(stderr, "usage: --list <file-of-paths>\n"); return 2; }
        FILE *lf = fopen(argv[argi + 1], "r");
        if (!lf) { fprintf(stderr, "cannot read %s\n", argv[argi + 1]); return 2; }
        char line[2048];
        while (fgets(line, sizeof line, lf)) {
            size_t n = strlen(line);
            while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
            if (!n) continue;
            files++;
            fails += parse_one(line);
        }
        fclose(lf);
    } else {
        for (; argi < argc; argi++) { files++; fails += parse_one(argv[argi]); }
    }

    fprintf(stderr, "holyd_parse_files: %d files, %d parse, %d fail\n",
            files, files - fails, fails);
    return fails ? 1 : 0;
}
