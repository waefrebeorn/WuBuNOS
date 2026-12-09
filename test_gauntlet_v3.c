/*
 * test_gauntlet_v3.c — Multi-process gauntlet runner.
 * Forks N worker processes, each runs a subset of tests sequentially.
 * Results written to temp files, merged at the end.
 *
 * Usage: ./gauntlet_v3 [--suite <name>] [--jobs <N>]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <signal.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/types.h>
#include <malloc.h>
#include "wubu_test_gauntlet.h"
#include "wubu_isa_driver.h"
#include "holyd_mir_eval.h"

typedef struct {
    const char *name;
    const char *source;
    int64_t expected;
} test_info_t;

#define MAX_TESTS 25000
#define MAX_JOBS 12

static test_info_t all_tests[MAX_TESTS];
static int n_tests = 0;

/* Check if source code is obviously truncated/invalid C.
 * Returns 1 if the test should be skipped. */
static int is_invalid_test(const char *source) {
    if (!source || !source[0]) return 1;
    const char *p = source;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p == '{') return 1;
    int depth = 0;
    int has_main = 0;
    const char *m = source;
    while (*m) {
        if (*m == '{') depth++;
        else if (*m == '}') depth--;
        if (depth < 0) return 1;
        if (strncmp(m, "main", 4) == 0 && (m == source || !((m-1)[0] >= 'a' && (m-1)[0] <= 'z')) &&
            !((m+4)[0] >= 'a' && (m+4)[0] <= 'z')) has_main = 1;
        m++;
    }
    if (depth != 0) return 1;
    if (!has_main) return 1;
    return 0;
}

static int run_single_test_nofree(const char *name, const char *source, int64_t expected) {
    wubu_mir_prog_t prog;
    memset(&prog, 0, sizeof(prog));
    int build_result = hd_build_mir(source, &prog);
    if (build_result != 0) {
        if (getenv("HD_DIAG")) {
            fprintf(stderr, "diag %s: %s\n", name ? name : "?", hd_last_diag());
            /* HD_DIAG=2 also saves the exact source the harness ran. Extracting a
             * test by name from the suite files has produced text that does not
             * match what is executed, which wastes a debugging cycle every time. */
            if (getenv("HD_DIAG")[0] == '2' && name) {
                char path[256];
                snprintf(path, sizeof path, "/tmp/failcases/%s.c", name);
                FILE *fp = fopen(path, "wb");
                if (fp) { fwrite(source, 1, strlen(source), fp); fclose(fp); }
            }
        }
        return 2;
    }
    const wubu_isa_driver_t *drv = wubu_isa_find("x86-64");
    int64_t result = drv ? hd_run_prog(&prog, drv) : wubu_mir_interp(&prog);
    /* Linux exit codes are 8-bit (0-255). The expected values from the test
     * suite are OS-level exit codes, so truncate the JIT result to match. */
    int64_t exit_code = result & 0xFF;
    return (exit_code == expected) ? 0 : 1;
}

/* Worker process: run tests [start, end), write results to file */
static void worker_process(int start, int end, const char *result_file) {
/* Force all allocations through mmap to avoid lock contention */
mallopt(M_MMAP_THRESHOLD, 0);

FILE *f = fopen(result_file, "w");
if (!f) _exit(1);

for (int i = start; i < end; i++) {
    /* Skip obviously truncated/invalid tests */
    if (is_invalid_test(all_tests[i].source)) {
        fprintf(f, "3 %s\n", all_tests[i].name);
        fflush(f);
        continue;
    }
    /* Run test in a forked child for crash isolation */
    pid_t pid = fork();
    if (pid == 0) {
        /* Child: run test, write result, exit */
        /* The compile/execute path prints its own chatter to stdout; inherited, that chatter became
           the harness's report channel -- one 25 s run wrote 19.4 GB to stdout. The child's stdout
           is not output anybody reads, so point it at /dev/null and keep stderr for diagnostics. */
        FILE *dn = fopen("/dev/null", "w");
        if (dn) { dup2(fileno(dn), STDOUT_FILENO); fclose(dn); }
        signal(SIGSEGV, SIG_DFL);
        signal(SIGBUS, SIG_DFL);
        signal(SIGILL, SIG_DFL);
        signal(SIGFPE, SIG_DFL);
        signal(SIGABRT, SIG_DFL);
        int rc = run_single_test_nofree(all_tests[i].name, all_tests[i].source,
                                        all_tests[i].expected);
        /* Write result to a per-test file */
        char tmpfile[256];
        snprintf(tmpfile, sizeof(tmpfile), "/tmp/gv3_%d_%d.out", getpid(), i);
        FILE *tf = fopen(tmpfile, "w");
        if (tf) { fprintf(tf, "%d\n", rc); fclose(tf); }
        _exit(0);
    }
    if (pid < 0) {
        fprintf(f, "2 %s\n", all_tests[i].name);
        fflush(f);
        continue;
    }
    /* Wait with 5s timeout (most tests complete in <100ms) */
    int status, waited = 0;
    for (int t = 0; t < 50; t++) {
        pid_t wp = waitpid(pid, &status, WNOHANG);
        if (wp == pid) { waited = 1; break; }
        if (wp == -1) break;
        usleep(100000);
    }
    if (!waited) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        fprintf(f, "2 %s\n", all_tests[i].name);
        fflush(f);
    } else {
        /* Read result from per-test file */
        char tmpfile[256];
        snprintf(tmpfile, sizeof(tmpfile), "/tmp/gv3_%d_%d.out", pid, i);
        FILE *tf = fopen(tmpfile, "r");
        int rc = 2; /* default: error */
        if (tf) {
            if (fscanf(tf, "%d", &rc) != 1) rc = 2;
            fclose(tf);
            unlink(tmpfile);
        }
        fprintf(f, "%d %s\n", rc, all_tests[i].name);
        fflush(f);
    }
    /* Progress every 100 tests */
    if ((i - start) % 100 == 0) {
        fprintf(stderr, "  worker [%d,%d): %d/%d\n", start, end, i - start, end - start);
    }
}
fclose(f);
_exit(0);
}

int main(int argc, char **argv) {
    /* Single-file mode: run exactly one source through the same path the suite
     * uses, so a captured /tmp/failcases file reproduces the harness exactly. */
    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { perror("open"); return 2; }
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        char *src = malloc((size_t)n + 1);
        size_t rd = fread(src, 1, (size_t)n, f); src[rd] = 0; fclose(f);
        int rc = run_single_test_nofree(argv[1], src, 0);
        printf("rc=%d diag=[%s]\n", rc, hd_last_diag());
        return 0;
    }
    const test_entry_t *suites[] = {
        gauntlet_gcc_torture_tests,
        gauntlet_extern_gcc_tests,
        gauntlet_c_testsuite_tests,
        gauntlet_llvm_tests,
        gauntlet_lacc_tests,
        gauntlet_fujitsu_proper_tests,
        gauntlet_chibicc_tests,
        gauntlet_compcert_tests,
        gauntlet_comprehensive_tests,
        gauntlet_gcc_compile_tests,
        gauntlet_gcc_dg_tests,
        gauntlet_slimcc_tests,
        gauntlet_tinycc_tests,
        gauntlet_writing_c_compiler_full_tests,
    };
    const uint32_t counts[] = {
        gauntlet_gcc_torture_test_count,
        gauntlet_extern_gcc_test_count,
        gauntlet_c_testsuite_test_count,
        gauntlet_llvm_test_count,
        gauntlet_lacc_test_count,
        gauntlet_fujitsu_proper_test_count,
        gauntlet_chibicc_test_count,
        gauntlet_compcert_test_count,
        gauntlet_comprehensive_test_count,
        gauntlet_gcc_compile_test_count,
        gauntlet_gcc_dg_test_count,
        gauntlet_slimcc_test_count,
        gauntlet_tinycc_test_count,
        gauntlet_writing_c_compiler_full_test_count,
    };
    const char *names[] = {
        "gcc_torture", "extern_gcc", "c_testsuite", "llvm", "lacc", "fujitsu_proper",
        "chibicc", "compcert", "comprehensive", "gcc_compile", "gcc_dg",
        "slimcc", "tinycc", "writing_c_compiler_full",
    };

    const char *only_suite = NULL;
    int n_jobs = 6;
    for (int ai = 1; ai < argc; ai++) {
        if (strcmp(argv[ai], "--suite") == 0 && ai + 1 < argc) only_suite = argv[ai + 1];
        if (strcmp(argv[ai], "--jobs") == 0 && ai + 1 < argc) n_jobs = atoi(argv[ai + 1]);
    }
    if (n_jobs < 1) n_jobs = 1;
    if (n_jobs > MAX_JOBS) n_jobs = MAX_JOBS;

    int n_suites = sizeof(suites) / sizeof(suites[0]);
    for (int s = 0; s < n_suites; s++) {
        if (only_suite && strcmp(names[s], only_suite) != 0) continue;
        for (uint32_t i = 0; i < counts[s] && n_tests < MAX_TESTS; i++) {
            all_tests[n_tests].name = suites[s][i].name;
            all_tests[n_tests].source = suites[s][i].source;
            all_tests[n_tests].expected = suites[s][i].expected;
            n_tests++;
        }
    }

    /* 4431 tests x 14 targets is a full-day run, so it cannot be part of any tier. WUBU_GAUNTLET_LIMIT
       samples the first n tests -- but the corpus is ordered by suite, so the first 30 tests are all
       gcc_torture and an "85% pass rate" from them says nothing about the other twelve corpora.
       WUBU_GAUNTLET_STRIDE=k keeps every k-th test instead, spreading the sample across all suites.
       Both are ceilings a caller sets, never a hardcoded shortening of the suite. */
    const char *gstride = getenv("WUBU_GAUNTLET_STRIDE");
    if (gstride && atoi(gstride) > 1) {
        int k = atoi(gstride), n = 0;
        for (int i = 0; i < n_tests; i += k) all_tests[n++] = all_tests[i];
        fprintf(stderr, "  (stride %d: kept %d of %d tests)\n", k, n, n_tests);
        n_tests = n;
    }
    const char *glim = getenv("WUBU_GAUNTLET_LIMIT");
    if (glim && atoi(glim) > 0 && atoi(glim) < n_tests) {
        n_tests = atoi(glim);
        fprintf(stderr, "  (limited to first %d tests)\n", n_tests);
    }
    fprintf(stderr, "Loaded %d tests, running with %d workers\n", n_tests, n_jobs);

    /* Divide tests among workers */
    int tests_per_worker = n_tests / n_jobs;
    int remainder = n_tests % n_jobs;
    int start = 0;

    pid_t worker_pids[MAX_JOBS];
    char result_files[MAX_JOBS][64];

    for (int w = 0; w < n_jobs; w++) {
        int count = tests_per_worker + (w < remainder ? 1 : 0);
        int end = start + count;
        snprintf(result_files[w], sizeof(result_files[w]), "/tmp/gv3_results_%d.txt", w);

        pid_t pid = fork();
        if (pid == 0) {
            /* Child: run tests, write results to file */
            worker_process(start, end, result_files[w]);
            _exit(0); /* should not reach */
        }
        if (pid < 0) {
            perror("fork");
            exit(1);
        }

        worker_pids[w] = pid;
        start = end;
    }

    /* Collect results from all workers */
    uint32_t total_pass = 0, total_fail = 0, total_err = 0, total_skip = 0;
    char line[1024];

    /* Reap with waitpid(-1): waiting on worker_pids[0..n] IN ORDER leaves every worker that
       finishes early as a zombie until worker 0 exits. A watcher saw 8 of them at 65 s old with
       the parent blocked in do_wait -- that is this loop, not a transient exit window. */
    for (int w = 0; w < n_jobs; w++) waitpid(-1, NULL, 0);
    for (int w = 0; w < n_jobs; w++) {
        int status = 0;

        FILE *f = fopen(result_files[w], "r");
        if (!f) {
            fprintf(stderr, "  worker %d: no result file\n", w);
            continue;
        }

        int worker_pass = 0, worker_fail = 0, worker_err = 0, worker_skip = 0;
        while (fgets(line, sizeof(line), f)) {
            int rc;
            char test_name[256];
            if (sscanf(line, " %d %255s", &rc, test_name) >= 1) {
                if (rc == 0) { worker_pass++; total_pass++; }
                else if (rc == 1) {
                    worker_fail++; total_fail++;
                    if (worker_fail <= 50)
                        printf("  FAIL %s\n", test_name);
                }
                else if (rc == 3) { worker_skip++; total_skip++; }
                else { worker_err++; total_err++; }
            }
        }
        fclose(f);
        unlink(result_files[w]);

        fprintf(stderr, "  worker %d done: pass=%d fail=%d err=%d skip=%d\n",
                w, worker_pass, worker_fail, worker_err, worker_skip);
    }

    printf("\n{\"pass\":%u,\"fail\":%u,\"error\":%u,\"skip\":%u,\"total\":%d,\"valid_total\":%u,\"valid_pass_rate\":%.1f}\n",
           total_pass, total_fail, total_err, total_skip, n_tests,
           total_pass + total_fail + total_err,
           (total_pass + total_fail + total_err) > 0 ?
           100.0 * total_pass / (total_pass + total_fail + total_err) : 0.0);

    return 0;
}
