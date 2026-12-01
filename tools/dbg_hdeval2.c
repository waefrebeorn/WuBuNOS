/* Which part of "two parameters" corrupts the heap? Definitions alone, calls alone, or both. */
#include <stdio.h>
#include <stdint.h>
extern int64_t hd_eval(const char *source);

static void t(const char *src, long long want) {
    int64_t v = hd_eval(src);
    printf("got=%-6lld want=%-4lld %s  <- %s\n", (long long)v, want,
           v == want ? "OK" : "FAIL", src);
    fflush(stdout);
}

int main(void) {
    /* One source per run, chosen by argv[1], so the dumped code is exactly one program. */
    if (getenv("WUBU_ONE")) { t(getenv("WUBU_ONE"), atol(getenv("WUBU_ONE_WANT") ? getenv("WUBU_ONE_WANT") : "42")); return 0; }
    t("int f(int a){return a;} f(42);", 42);            /* one param: known good   */
    t("int f(int a,int b){return a+b;} 0;", 0);          /* definition, never called */
    t("int f(int a,int b){return a;} f(42,0);", 42);     /* two params, first used  */
    t("int f(int a,int b){return b;} f(0,42);", 42);     /* two params, second used */
    t("int f(int a,int b){return a+b;} f(20,22);", 42);  /* two params, both        */
    return 0;
}
