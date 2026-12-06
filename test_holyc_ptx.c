/*
 * test_holyc_ptx.c -- HolyC PTX backend behaviour gate.
 *
 * The target referenced this file but it did not exist, so `make test_holyc_ptx`
 * could never build.  The backend is pure code GENERATION (no GPU needed to emit
 * PTX text), so the gate asserts the emitted assembly -- version/target header,
 * kernel entry + params, the m16n8k16 tensor-core MMA, and the epilogue --
 * plus the compile/exec contracts.
 *
 * C11, hosted.  Exit 0 = all gates passed.
 */
#include "holyd_ptx.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#ifdef HAS_CUDA
#include <cuda.h>
#endif

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; printf("  [PASS] %s\n", msg); } \
    else      { g_fail++; printf("  [FAIL] %s\n", msg); } \
} while (0)

#define HAS(hay, needle) (strstr((hay), (needle)) != NULL)

static void test_generator(void) {
    printf("\n[PTX Generator]\n");
    PTXGen gen;
    ptx_gen_init(&gen);
    CHECK(gen.code == NULL && gen.code_size == 0 && gen.code_cap == 0,
          "ptx_gen_init zeroes the generator");
    CHECK(gen.target_arch == HD_TARGET_PTX,
          "ptx_gen_init selects the PTX target architecture");

    ptx_emit(&gen, ".version 7.8\n");
    CHECK(gen.code != NULL &&
          gen.code_size == strlen(".version 7.8\n"),
          "ptx_emit appends and tracks the size");
    CHECK(gen.code[gen.code_size] == '\0', "ptx_emit NUL-terminates the buffer");

    /* Growth: emit past the initial 4096 cap and confirm no overflow. */
    ptx_gen_init(&gen);
    int ok = 1;
    for (int i = 0; i < 2000; i++) {
        ptx_emit(&gen, "    /* padding line %d */\n", i);
        if (gen.code[gen.code_size] != '\0') { ok = 0; break; }
    }
    CHECK(ok && gen.code_cap > 4096,
          "ptx_emit grows the buffer past the initial capacity");
    free(gen.code);
}

static void test_emitters(void) {
    printf("\n[PTX Emitters]\n");
    PTXGen gen;

    ptx_gen_init(&gen);
    ptx_emit_header(&gen);
    CHECK(HAS(gen.code, ".version 7.8"), "header emits the PTX version");
    CHECK(HAS(gen.code, ".target sm_80"), "header targets sm_80 (Ampere)");
    CHECK(HAS(gen.code, ".address_size 64"), "header declares 64-bit addressing");
    free(gen.code);

    ptx_gen_init(&gen);
    ptx_emit_matmul_kernel_prologue(&gen, "gpu_matmul");
    CHECK(HAS(gen.code, ".visible .entry gpu_matmul("),
          "prologue emits a visible entry point with the kernel name");
    CHECK(HAS(gen.code, ".param .b64 A_ptr") &&
          HAS(gen.code, ".param .u32 K"),
          "prologue declares the A/B/C pointer and M/N/K params");
    free(gen.code);

    ptx_gen_init(&gen);
    ptx_emit_epilogue(&gen);
    CHECK(HAS(gen.code, "}\n"), "epilogue closes the kernel body");
    free(gen.code);

    ptx_gen_init(&gen);
    ptx_emit_mma_f16_m16n8k16(&gen, "Ra", "Rb", "Rc");
    CHECK(HAS(gen.code, "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"),
          "mma emitter emits the m16n8k16 FP16xFP16->FP32 tensor-core instruction");
    CHECK(HAS(gen.code, "{Ra0, Ra1, Ra2, Ra3}"), "mma emitter names the A-fragment registers");
    CHECK(HAS(gen.code, "{Rb0, Rb1}"), "mma emitter names the B-fragment registers");
    CHECK(HAS(gen.code, "{Rc0, Rc1, Rc2, Rc3}"), "mma emitter names the accumulator registers");
    free(gen.code);
}

static void test_compile(void) {
    printf("\n[Holyd -> PTX Compile]\n");
    CHECK(hd_compile_ptx(NULL) == NULL, "NULL source is rejected");

    char *ptx = hd_compile_ptx("return 42;");
    CHECK(ptx != NULL, "hd_compile_ptx returns generated PTX text");
    if (ptx) {
        CHECK(HAS(ptx, ".version 7.8"), "compiled PTX carries the version header");
        CHECK(HAS(ptx, ".target sm_80"), "compiled PTX carries the target");
        CHECK(HAS(ptx, ".entry gpu_matmul("), "compiled PTX defines the matmul kernel");
        CHECK(HAS(ptx, "mma.sync.aligned.m16n8k16"),
              "compiled PTX contains the tensor-core MMA");
        size_t n = strlen(ptx);
        CHECK(n > 0 && ptx[n] == '\0', "compiled PTX is NUL-terminated");
        free(ptx);
    }
}

static void test_runtime_contract(void) {
    printf("\n[PTX Runtime Contract]\n");
    CHECK(hd_exec_ptx(NULL, NULL, 0) == -1, "NULL PTX/args is rejected");
    /* The builtin used to (void)-cast every arg and return 0. It must
     * now REJECT invalid input honestly (-1), never fake success. */
    CHECK(hd_builtin_gpu_matmul(0, 0, 0, 0, 0, 0) == -1,
          "GpuMatMul built-in rejects NULL/zero args");
    static uint16_t dummy[4096];
    static float dummy_c[4096];
    CHECK(hd_builtin_gpu_matmul((int64_t)(uintptr_t)dummy,
                                (int64_t)(uintptr_t)dummy,
                                (int64_t)(uintptr_t)dummy_c,
                                15, 16, 32) == -1,
          "GpuMatMul built-in rejects M%16!=0");
    CHECK(hd_builtin_gpu_matmul((int64_t)(uintptr_t)dummy,
                                (int64_t)(uintptr_t)dummy,
                                (int64_t)(uintptr_t)dummy_c,
                                16, 16, 16) == 0,
          "GpuMatMul built-in computes 16x16x16 (device or CPU-ref)");
}

#ifdef HAS_CUDA
/* float->half for exactly-representable small values (test data only). */
static uint16_t test_f32_to_half(float f) {
    union { float f; uint32_t u; } v; v.f = f;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int exp = (int)((v.u >> 23) & 0xffu) - 112;
    uint32_t mant = v.u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

/* Real GPU numeric gate: the tensor-core kernel must produce the
 * EXACT integer matmul (small-int inputs are exact in f16/f32, so any
 * fragment-layout error shows up as a wrong value, not rounding).
 * The old gate only checked launch rc==0 and never read C back. */
static void test_gpu_exec(void) {
    printf("\n[PTX GPU Execution]\n");
    if (cuInit(0) != CUDA_SUCCESS) { printf("  [skip] no CUDA driver\n"); return; }

    CUdevice dev;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) { printf("  [skip] no device\n"); return; }

    CUcontext ctx = NULL;
    if (cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) {
        printf("  [skip] cannot create a context\n");
        return;
    }

    char name[128];
    cuDeviceGetName(name, sizeof(name), dev);
    printf("        device: %s\n", name);

    /* Multi-tile shape: 32x16x32 (2 m-tiles x 2 n-tiles x K-step 2). */
    enum { M = 32, N = 16, K = 32 };
    static uint16_t hA[M * K], hB[K * N];
    static float hC[M * N], expect[M * N];
    for (int m = 0; m < M; m++)
        for (int k = 0; k < K; k++) {
            int v = ((m * 3 + k * 7) % 5) - 2;
            hA[m * K + k] = test_f32_to_half((float)v);
        }
    for (int n = 0; n < N; n++)          /* B col-major: idx n*K+k */
        for (int k = 0; k < K; k++) {
            int v = ((k * 5 + n * 11) % 3) - 1;
            hB[n * K + k] = test_f32_to_half((float)v);
        }
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int acc = 0;
            for (int k = 0; k < K; k++)
                acc += (((m * 3 + k * 7) % 5) - 2) * (((k * 5 + n * 11) % 3) - 1);
            expect[m * N + n] = (float)acc;
        }

    CUdeviceptr dA = 0, dB = 0, dC = 0;
    int ok = (cuMemAlloc(&dA, sizeof(hA)) == CUDA_SUCCESS) &&
             (cuMemAlloc(&dB, sizeof(hB)) == CUDA_SUCCESS) &&
             (cuMemAlloc(&dC, sizeof(hC)) == CUDA_SUCCESS);
    CHECK(ok, "device memory allocated for A/B/C (exact sizes)");
    if (!ok) { cuCtxDestroy(ctx); return; }

    memset(hC, 0xFF, sizeof(hC));  /* poison: proves the kernel wrote C */
    ok = cuMemcpyHtoD(dA, hA, sizeof(hA)) == CUDA_SUCCESS &&
         cuMemcpyHtoD(dB, hB, sizeof(hB)) == CUDA_SUCCESS &&
         cuMemcpyHtoD(dC, hC, sizeof(hC)) == CUDA_SUCCESS;
    CHECK(ok, "inputs copied to device");

    char *ptx = hd_compile_ptx("return 42;");
    CHECK(ptx != NULL, "PTX generated for the GPU path");

    unsigned Mu = M, Nu = N, Ku = K;
    void *args[6] = { &dA, &dB, &dC, &Mu, &Nu, &Ku };
    int rc = ptx ? hd_exec_ptx(ptx, args, 6) : -1;
    CHECK(rc == 0, "hd_exec_ptx launches the mma kernel (derived grid)");

    /* Bad dims must be rejected, not launched. */
    unsigned badM = 15;
    void *bad_args[6] = { &dA, &dB, &dC, &badM, &Nu, &Ku };
    CHECK(ptx && hd_exec_ptx(ptx, bad_args, 6) == -1,
          "hd_exec_ptx rejects M%16!=0");

    memset(hC, 0, sizeof(hC));
    ok = cuMemcpyDtoH(hC, dC, sizeof(hC)) == CUDA_SUCCESS;
    CHECK(ok, "result copied back from device");
    int exact = ok;
    int bad_i = -1;
    for (int i = 0; i < M * N; i++)
        if (hC[i] != expect[i]) { exact = 0; bad_i = i; break; }
    if (!exact && bad_i >= 0)
        printf("        first mismatch C[%d]=%f want %f\n", bad_i, hC[bad_i], expect[bad_i]);
    CHECK(exact, "tensor-core kernel result is EXACT vs CPU reference (32x16x32)");

    /* The HolyD builtin end-to-end (host buffers in/out). */
    memset(hC, 0xFF, sizeof(hC));
    int64_t brc = hd_builtin_gpu_matmul((int64_t)(uintptr_t)hA,
                                        (int64_t)(uintptr_t)hB,
                                        (int64_t)(uintptr_t)hC, M, N, K);
    CHECK(brc == 0, "hd_builtin_gpu_matmul runs end-to-end");
    exact = (brc == 0);
    bad_i = -1;
    for (int i = 0; i < M * N; i++)
        if (hC[i] != expect[i]) { exact = 0; bad_i = i; break; }
    if (!exact && bad_i >= 0)
        printf("        builtin first mismatch C[%d]=%f want %f\n", bad_i, hC[bad_i], expect[bad_i]);
    CHECK(exact, "hd_builtin_gpu_matmul result is EXACT");

    cuMemFree(dA); cuMemFree(dB); cuMemFree(dC);
    cuCtxDestroy(ctx);
    free(ptx);
}
#else
static void test_gpu_exec(void) {
    printf("\n[PTX GPU Execution]\n");
    void *args[6] = {0};
    CHECK(hd_exec_ptx("// stub\n", args, 6) == -1,
          "exec without a CUDA driver returns -1");
}
#endif

int main(void) {
    printf("=== HolyC PTX backend behaviour gate ===\n");
    test_generator();
    test_emitters();
    test_compile();
    test_runtime_contract();
    test_gpu_exec();
    printf("\n=== holyc_ptx: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
