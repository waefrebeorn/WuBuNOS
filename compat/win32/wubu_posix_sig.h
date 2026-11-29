/* compat/win32/wubu_posix_sig.h -- the POSIX alarm/sigaction seam MinGW lacks.
 *
 * test_isa_driver arms a 5 s SIGALRM watchdog around every backend case and
 * jumps back through sigsetjmp when it fires. MinGW/UCRT (with _POSIX_C_SOURCE
 * set) declares neither struct sigaction's body, SIGALRM, sigjmp_buf nor
 * alarm(). Provide the surface so the driver compiles unchanged.
 *
 * The watchdog itself is inert on Windows: a timer callback longjmp-ing across
 * threads is undefined, and TerminateThread would leave the driver's state
 * corrupt. Callers must therefore rely on a process-level timeout here, which
 * is what the gauntlet runner does anyway (wubu_spawn + reaping).
 */
#ifndef WUBU_POSIX_SIG_H
#define WUBU_POSIX_SIG_H

#if defined(_WIN32)

#include <setjmp.h>
#include <signal.h>

#ifndef SIGALRM
#define SIGALRM 14
#endif

#define sigjmp_buf jmp_buf
#define sigsetjmp(env, savemask) ((void)(savemask), setjmp(env))
#define siglongjmp(env, val) longjmp((env), (val))

#ifndef WUBU_HAVE_STRUCT_SIGACTION
struct sigaction {
    void (*sa_handler)(int);
    unsigned long sa_mask[2];
    int sa_flags;
};
#endif

static __inline int wubu_win_sigaction(int sig, const struct sigaction *act,
                                       struct sigaction *old) {
    (void)sig;
    if (old) *old = (struct sigaction){0};
    (void)act;
    return 0;
}
#define sigaction(sig, act, old) wubu_win_sigaction((sig), (act), (old))

static __inline unsigned wubu_win_alarm(unsigned seconds) {
    (void)seconds;      /* inert: see the note above */
    return 0;
}
#define alarm(seconds) wubu_win_alarm(seconds)

#endif /* _WIN32 */

#endif /* WUBU_POSIX_SIG_H */
