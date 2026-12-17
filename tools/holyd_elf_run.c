/* holyd_elf_run.c -- execute a holyd-emitted ELF's code on the native CPU.
 *
 * Reads the first PT_LOAD (code + data) from the emitted ELF, places it in
 * executable memory, and calls the entry point. The process exit code is the
 * compiled main()'s return value (RAX), which is what makes this a semantic
 * gate rather than a parse gate: it proves what holyd *computed*, not merely
 * that it accepted the source.
 *
 * Portable on purpose. It was POSIX-only (<elf.h>, mmap, a System V naked-call
 * trampoline), which is why HolyC codegen had no executable check on Windows --
 * the host this project is developed on. The ELF header is parsed by hand now
 * (twelve fields, no header file needed) and the trampoline picks the argument
 * registers per ABI; jit_alloc_exec comes from tools/std_jit_stub.c, which
 * allocates executable pages on both OSes.
 *
 * The emitter chooses its own virtual addresses; mapping at them is not
 * guaranteed on either OS, so the image is mapped wherever the allocator puts
 * it and called by offset. holyd's generated code addresses nothing in its own
 * image by absolute vaddr, so the base is irrelevant -- the fixtures in
 * tools/holyc_exec_suite.py demonstrate that by running from a random base.
 *
 * Usage: holyd_elf_run file.elf   ->  prints exit=<n>, returns n & 0xff
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

void *jit_alloc_exec(size_t size);
void *jit_alloc_exec_at(void *base, size_t size);
void jit_free_exec(void *ptr, size_t size);

#if defined(_WIN32)
/* Win64: arg1=RCX, arg2=RDX, and 32 bytes of shadow space at the call. */
__attribute__((naked))
static int64_t call_entry(void *fn, void *stack) {
    __asm__(
        "push %rbp\n"
        "mov %rsp, %rbp\n"
        "mov %rdx, %rsp\n"
        "sub $256, %rsp\n"
        "sub $32, %rsp\n"
        "xor %rax, %rax\n"
        "call *%rcx\n"
        "mov %rbp, %rsp\n"
        "pop %rbp\n"
        "ret\n");
}
#else
__attribute__((naked))
static int64_t call_entry(void *fn, void *stack) {
    __asm__(
        "push %rbp\n"
        "mov %rsp, %rbp\n"
        "mov %rsi, %rsp\n"
        "sub $256, %rsp\n"
        "xor %rax, %rax\n"
        "call *%rdi\n"
        "mov %rbp, %rsp\n"
        "pop %rbp\n"
        "ret\n");
}
#endif

#define PT_LOAD 1
#define EM_X86_64 62

static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s file.elf\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *img = malloc((size_t)n);
    if (fread(img, 1, (size_t)n, f) != (size_t)n) { fclose(f); return 2; }
    fclose(f);

    if (n < 64 || memcmp(img, "\177ELF", 4) != 0) { fprintf(stderr, "not an ELF\n"); return 2; }
    uint16_t machine = rd16(img + 0x12);
    uint16_t phentsize = rd16(img + 0x36);
    uint16_t phnum = rd16(img + 0x38);
    uint64_t phoff = rd64(img + 0x20);
    uint64_t entry = rd64(img + 0x18);
    if (machine != EM_X86_64) {
        fprintf(stderr, "not an x86-64 ELF (e_machine=%u)\n", machine);
        return 2;
    }

    void *code = NULL;
    size_t code_sz = 0;
    uintptr_t base = 0;
    for (uint16_t i = 0; i < phnum; i++) {
        const uint8_t *ph = img + phoff + (size_t)i * phentsize;
        if (rd32(ph + 0) != PT_LOAD) continue;
        uint64_t off = rd64(ph + 8), vaddr = rd64(ph + 16);
        uint64_t filesz = rd64(ph + 32), memsz = rd64(ph + 40);
        base = vaddr & ~(uintptr_t)0xfff;
        size_t lead = (size_t)(vaddr & 0xfff);
        code_sz = (size_t)memsz + lead;
        /* Map the code at the ELF's own vaddr so absolute addresses embedded in
           the code resolve. fn-ptr globals store a function's absolute vaddr,
           and the indirect call jumps through it -- with a random JIT base that
           address is unmapped. (Direct calls are relative and were fine.) */
        code = jit_alloc_exec_at((void *)base, code_sz);
        if (!code) code = jit_alloc_exec(code_sz);   /* fall back to random base */
        if (!code) { fprintf(stderr, "cannot allocate %zu bytes\n", code_sz); return 2; }
        memcpy((char *)code + lead, img + off, (size_t)filesz);
        break;
    }
    if (!code) { fprintf(stderr, "no PT_LOAD\n"); return 2; }
    if (!entry) { fprintf(stderr, "no entry point\n"); return 3; }

    void *fn = (char *)code + (size_t)(entry - base);

    size_t stack_sz = 1u << 20;
    void *stack = jit_alloc_exec(stack_sz);
    if (!stack) { fprintf(stderr, "cannot allocate stack\n"); return 2; }
    void *sp = (void *)(((uintptr_t)stack + stack_sz - 64) & ~(uintptr_t)15);

    int64_t r = call_entry(fn, sp);
    char buf[32];
    int wn = snprintf(buf, sizeof(buf), "exit=%lld\n", (long long)r);
    fwrite(buf, 1, (size_t)(wn < 0 ? 0 : wn), stdout);
    fflush(stdout);
    return (int)(r & 0xff);
}
