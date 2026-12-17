/* std_jit_stub.c -- 3-symbol JIT stub for thin builds.
 * The old codegen references jit_alloc_exec/free/lock_exec but the emit-elf
 * path never executes code, only writes bytes.  Serve those three with
 * executable memory from the OS so the compiler links standalone without
 * dragging in the whole OS JIT + minic + spawn chain.
 *
 * Windows matters here: this file used to be POSIX-only, so on the host this
 * project is developed on holyd_emit_elf could not link at all -- which is
 * exactly why HolyC codegen had no runtime gate. VirtualAlloc with
 * PAGE_EXECUTE_READWRITE is the same W^X-free grant mmap gives on POSIX. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(_WIN32)

#include <windows.h>

static size_t hd_page_round(size_t n) {
    SYSTEM_INFO si;
    size_t g;
    GetSystemInfo(&si);
    g = si.dwPageSize ? (size_t)si.dwPageSize : 4096;
    if (!n) return g;
    return (n + g - 1) / g * g;
}

void *jit_alloc_exec(size_t size) {
    return VirtualAlloc(NULL, hd_page_round(size),
                        MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
}
void *jit_alloc_exec_at(void *base, size_t size) {
    return VirtualAlloc(base, hd_page_round(size),
                        MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
}
void jit_free_exec(void *p, size_t size) { (void)size; if (p) VirtualFree(p, 0, MEM_RELEASE); }
void *jit_lock_exec(void *p, size_t size) {
    DWORD old;
    if (p) VirtualProtect(p, hd_page_round(size), PAGE_EXECUTE_READ, &old);
    return p;
}

#else

#define _POSIX_C_SOURCE 200809L
#include <sys/mman.h>
#include <unistd.h>

void *jit_alloc_exec(size_t size) {
    size = (size + 4095) & ~(size_t)4095;
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
void *jit_alloc_exec_at(void *base, size_t size) {
    size = (size + 4095) & ~(size_t)4095;
    void *p = mmap(base, size, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
void jit_free_exec(void *p, size_t size) {
    if (p) munmap(p, size ? ((size + 4095) & ~(size_t)4095) : getpagesize());
}
void jit_lock_exec(void *p, size_t size) { (void)p; (void)size; }

#endif
