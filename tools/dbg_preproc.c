/* Does wubu_preprocess corrupt its own heap? Runs the preprocessor alone, twice, and
 * frees both results -- no parser, no codegen, no JIT in the picture. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_preproc.h"

int main(int argc, char **argv) {
    const char *srcs[] = {
        "7;",
        "int f(int a){return a;} f(42);",
        "int f(int a,int b){return 7;} 0;",
        "int f(int a,int b){return 7;} f(1,2);",
        "int f(int a,int b){return a+b;} f(1,2);",
        argc > 1 ? argv[1] : "x;",
    };
    for (size_t i = 0; i < sizeof srcs / sizeof srcs[0]; i++) {
        printf("[%zu] ", i);
        fflush(stdout);
        char *a = wubu_preprocess(srcs[i]);
        printf("pp=%s ", a ? "ok" : "NULL");
        fflush(stdout);
        char *b = wubu_preprocess(srcs[i]);
        printf("pp2=%s ", b ? "ok" : "NULL");
        fflush(stdout);
        free(a);
        free(b);
        printf("freed\n");
        fflush(stdout);
    }
    return 0;
}
