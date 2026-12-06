/* 
 * holyd_ptx.c  --  PTX Backend for HolyD Compiler
 * 
 * Emits PTX assembly for NVIDIA GPU Tensor Cores.
 * Targets NVIDIA Volta/Ampere/Hopper via MMA instructions.
 */

#include "holyd.h"
#include "holyd_ptx.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdarg.h>

/* CUDA driver API -- required by the HAS_CUDA execution path below.  The
 * toolkit headers live in /usr/include/cuda.h (no /usr/local/cuda prefix on
 * this host). */
#ifdef HAS_CUDA
#include <cuda.h>
#endif

/* Initialize PTX generator */
void ptx_gen_init(PTXGen *gen) {
    memset(gen, 0, sizeof(*gen));
    gen->target_arch = HD_TARGET_PTX;
}

/* Emit PTX string */
void ptx_emit(PTXGen *gen, const char *fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    int len = vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    
    if (gen->code_size + len + 1 >= gen->code_cap) {
        gen->code_cap = gen->code_cap ? gen->code_cap * 2 : 4096;
        gen->code = realloc(gen->code, gen->code_cap);
    }
    memcpy(gen->code + gen->code_size, buf, len);
    gen->code_size += len;
    gen->code[gen->code_size] = '\0';
}

/* Emit PTX version and target */
void ptx_emit_header(PTXGen *gen) {
    ptx_emit(gen, ".version 7.8\n");
    ptx_emit(gen, ".target sm_80\n");  /* Ampere (A100), supports mma.m16n8k16 */
    ptx_emit(gen, ".address_size 64\n\n");
}

/* Emit PTX function prologue for matrix multiply kernel */
void ptx_emit_matmul_kernel_prologue(PTXGen *gen, const char *name) {
    ptx_emit(gen, ".visible .entry %s(\n", name);
    ptx_emit(gen, "    .param .b64 A_ptr,\n");
    ptx_emit(gen, "    .param .b64 B_ptr,\n");
    ptx_emit(gen, "    .param .b64 C_ptr,\n");
    ptx_emit(gen, "    .param .u32 M,\n");
    ptx_emit(gen, "    .param .u32 N,\n");
    ptx_emit(gen, "    .param .u32 K\n");
    ptx_emit(gen, ") {\n");
}

/* Emit PTX epilogue */
void ptx_emit_epilogue(PTXGen *gen) {
    ptx_emit(gen, "}\n");
}

/* Emit one warp-level FP16 tensor-core MMA (PTX ISA 9.7.13.4.8,
 * m16n8k16 fragment layouts). Operand register PREFIXES:
 *   a: four .b32 regs a0..a3, each an .f16x2 pair
 *      (row = lane>>2 / +8, col = (lane%4)*2 [+8], low half first)
 *   b: two .b32 regs b0..b1, each an .f16x2 pair
 *      (row(k) = (lane%4)*2 [+8], col(n) = lane>>2)
 *   c: four .f32 accumulator regs c0..c3 (in-place accumulate)
 * The destination and the accumulator operand are the same regs. */
void ptx_emit_mma_f16_m16n8k16(PTXGen *gen,
                               const char *a, const char *b, const char *c) {
    ptx_emit(gen,
        "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n"
        "        {%s0, %s1, %s2, %s3},\n"
        "        {%s0, %s1, %s2, %s3},\n"
        "        {%s0, %s1},\n"
        "        {%s0, %s1, %s2, %s3};\n",
        c, c, c, c, a, a, a, a, b, b, c, c, c, c);
}

/* Emit one .f16x2 fragment load: reg = base[(row * K_dim) + k0 + col]
 * (two adjacent halves). A is row-major over K; B is column-major over
 * K (element (k,n) at n*K + k), so the same addressing serves both
 * with (row = m-tile row | n-tile col, col = k offset). */
static void ptx_emit_ld_pair(PTXGen *gen, const char *reg,
                             const char *base_reg, const char *row_reg,
                             const char *col_reg) {
    ptx_emit(gen, "    mul.lo.u32 r_tmp, %s, K_dim;\n", row_reg);
    ptx_emit(gen, "    add.u32 r_tmp, r_tmp, k0;\n");
    ptx_emit(gen, "    add.u32 r_tmp, r_tmp, %s;\n", col_reg);
    ptx_emit(gen, "    cvt.u64.u32 rd_addr, r_tmp;\n");
    ptx_emit(gen, "    shl.b64 rd_addr, rd_addr, 1;\n"); /* *sizeof(f16) */
    ptx_emit(gen, "    add.u64 rd_addr, rd_addr, %s;\n", base_reg);
    ptx_emit(gen, "    ld.global.b32 %s, [rd_addr];\n", reg);
}

/* Emit one accumulator store: C[(row * N_dim) + tile_n + col] = reg. */
static void ptx_emit_st_c(PTXGen *gen, const char *reg,
                          const char *row_reg, const char *col_reg) {
    ptx_emit(gen, "    mul.lo.u32 r_tmp, %s, N_dim;\n", row_reg);
    ptx_emit(gen, "    add.u32 r_tmp, r_tmp, tile_n;\n");
    ptx_emit(gen, "    add.u32 r_tmp, r_tmp, %s;\n", col_reg);
    ptx_emit(gen, "    cvt.u64.u32 rd_addr, r_tmp;\n");
    ptx_emit(gen, "    shl.b64 rd_addr, rd_addr, 2;\n"); /* *sizeof(f32) */
    ptx_emit(gen, "    add.u64 rd_addr, rd_addr, C_addr;\n");
    ptx_emit(gen, "    st.global.f32 [rd_addr], %s;\n", reg);
}

/* Emit a CORRECT FP16 tensor-core matmul kernel:
 *   C[M][N] (f32, row-major) = A[M][K] (f16, row-major) * B[K][N] (f16, col-major)
 * One warp (32 threads) computes one 16x8 tile with
 * mma.sync.aligned.m16n8k16, looping over K in steps of 16.
 * Grid: x = N/8 tiles, y = M/16 tiles (hd_exec_ptx derives this). Requires
 * M%16==0, N%8==0, K%16==0 (enforced host-side in hd_exec_ptx and
 * hd_builtin_gpu_matmul). Fragment lanes follow PTX ISA 9.7.13.4.8. */
void ptx_emit_holyd_gpu_matmul(PTXGen *gen) {
    ptx_emit_header(gen);
    ptx_emit_matmul_kernel_prologue(gen, "gpu_matmul");

    ptx_emit(gen, "    .reg .b64 A_addr, B_addr, C_addr, rd_addr;\n");
    ptx_emit(gen, "    .reg .u32 M_dim, N_dim, K_dim;\n");
    ptx_emit(gen, "    .reg .u32 lane, gid, tig, tile_m, tile_n, k0, r_tmp;\n");
    ptx_emit(gen, "    .reg .u32 a_row_lo, a_row_hi, a_col_lo, a_col_hi, b_ncol, c_col;\n");
    ptx_emit(gen, "    .reg .b32 Ra0, Ra1, Ra2, Ra3, Rb0, Rb1;\n");
    ptx_emit(gen, "    .reg .f32 Rc0, Rc1, Rc2, Rc3;\n");
    ptx_emit(gen, "    .reg .pred p_kend;\n\n");

    ptx_emit(gen, "    ld.param.u64 A_addr, [A_ptr];\n");
    ptx_emit(gen, "    ld.param.u64 B_addr, [B_ptr];\n");
    ptx_emit(gen, "    ld.param.u64 C_addr, [C_ptr];\n");
    ptx_emit(gen, "    ld.param.u32 M_dim, [M];\n");
    ptx_emit(gen, "    ld.param.u32 N_dim, [N];\n");
    ptx_emit(gen, "    ld.param.u32 K_dim, [K];\n\n");

    /* Special registers can neither be arithmetic operands nor appear
     * in expressions -- move them into general registers first. */
    ptx_emit(gen, "    mov.u32 lane, %%tid.x;\n");
    ptx_emit(gen, "    shr.u32 gid, lane, 2;\n");
    ptx_emit(gen, "    and.b32 tig, lane, 3;\n");
    ptx_emit(gen, "    mov.u32 r_tmp, %%ctaid.x;\n");
    ptx_emit(gen, "    mul.lo.u32 tile_n, r_tmp, 8;\n");
    ptx_emit(gen, "    mov.u32 r_tmp, %%ctaid.y;\n");
    ptx_emit(gen, "    mul.lo.u32 tile_m, r_tmp, 16;\n");
    ptx_emit(gen, "    add.u32 a_row_lo, tile_m, gid;\n");
    ptx_emit(gen, "    add.u32 a_row_hi, a_row_lo, 8;\n");
    ptx_emit(gen, "    mul.lo.u32 a_col_lo, tig, 2;\n");
    ptx_emit(gen, "    add.u32 a_col_hi, a_col_lo, 8;\n");
    ptx_emit(gen, "    add.u32 b_ncol, tile_n, gid;\n");
    ptx_emit(gen, "    add.u32 c_col, a_col_lo, 1;\n\n");

    ptx_emit(gen, "    mov.f32 Rc0, 0f00000000;\n");
    ptx_emit(gen, "    mov.f32 Rc1, 0f00000000;\n");
    ptx_emit(gen, "    mov.f32 Rc2, 0f00000000;\n");
    ptx_emit(gen, "    mov.f32 Rc3, 0f00000000;\n");
    ptx_emit(gen, "    mov.u32 k0, 0;\n\n");

    ptx_emit(gen, "L_kloop:\n");
    ptx_emit(gen, "    setp.ge.u32 p_kend, k0, K_dim;\n");
    ptx_emit(gen, "    @p_kend bra L_kdone;\n");
    /* A fragments: rows a_row_lo/hi, k-cols a_col_lo/hi (+k0). */
    ptx_emit_ld_pair(gen, "Ra0", "A_addr", "a_row_lo", "a_col_lo");
    ptx_emit_ld_pair(gen, "Ra1", "A_addr", "a_row_hi", "a_col_lo");
    ptx_emit_ld_pair(gen, "Ra2", "A_addr", "a_row_lo", "a_col_hi");
    ptx_emit_ld_pair(gen, "Ra3", "A_addr", "a_row_hi", "a_col_hi");
    /* B fragments (col-major): n-col b_ncol, k-rows a_col_lo/hi == tig*2[+8]. */
    ptx_emit_ld_pair(gen, "Rb0", "B_addr", "b_ncol", "a_col_lo");
    ptx_emit_ld_pair(gen, "Rb1", "B_addr", "b_ncol", "a_col_hi");
    ptx_emit_mma_f16_m16n8k16(gen, "Ra", "Rb", "Rc");
    ptx_emit(gen, "    add.u32 k0, k0, 16;\n");
    ptx_emit(gen, "    bra L_kloop;\n\n");
    ptx_emit(gen, "L_kdone:\n");

    /* Accumulator stores: c0/c1 rows gid, c2/c3 rows gid+8. */
    ptx_emit_st_c(gen, "Rc0", "a_row_lo", "a_col_lo");
    ptx_emit_st_c(gen, "Rc1", "a_row_lo", "c_col");
    ptx_emit_st_c(gen, "Rc2", "a_row_hi", "a_col_lo");
    ptx_emit_st_c(gen, "Rc3", "a_row_hi", "c_col");

    ptx_emit_epilogue(gen);
}

/* Public API: Compile HolyD source to PTX for GPU execution */
char *hd_compile_ptx(const char *source) {
    if (!source) return NULL;
    PTXGen gen;
    ptx_gen_init(&gen);
    ptx_emit_holyd_gpu_matmul(&gen);
    
    char *result = malloc(gen.code_size + 1);
    memcpy(result, gen.code, gen.code_size);
    result[gen.code_size] = '\0';
    free(gen.code);
    return result;
}

/* PTX runtime execution via CUDA driver API.
 * args layout (addresses of values): [0]=&A(dptr) [1]=&B(dptr) [2]=&C(dptr)
 * [3]=&M(u32) [4]=&N(u32) [5]=&K(u32). Grid/block are DERIVED from M/N:
 * one warp (32 threads) per 16x8 output tile. Reuses the caller's
 * current context if one exists; otherwise creates+destroys its own.
 * Returns 0 on success, -1 on any failure (bad dims included). */
int hd_exec_ptx(const char *ptx_code, void **args, int num_args) {
    if (!ptx_code || !args || num_args < 6) return -1;
    uint32_t M = *(const uint32_t *)args[3];
    uint32_t N = *(const uint32_t *)args[4];
    uint32_t K = *(const uint32_t *)args[5];
    if (!M || !N || !K || (M % 16) || (N % 8) || (K % 16)) return -1;

#ifdef HAS_CUDA
    static int cuda_init = 0;
    if (!cuda_init) {
        if (cuInit(0) != CUDA_SUCCESS) return -1;
        cuda_init = 1;
    }

    CUcontext ctx = NULL;
    int created_ctx = 0;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || !ctx) {
        CUdevice device;
        if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) return -1;
        if (cuCtxCreate(&ctx, 0, device) != CUDA_SUCCESS) return -1;
        created_ctx = 1;
    }

    CUmodule module = NULL;
    CUresult res = cuModuleLoadData(&module, ptx_code);
    CUfunction kernel = NULL;
    if (res == CUDA_SUCCESS)
        res = cuModuleGetFunction(&kernel, module, "gpu_matmul");

    if (res == CUDA_SUCCESS) {
        /* kernelParams[i] must be the ADDRESS OF the i-th parameter
         * value. The caller's args already hold those addresses
         * (args[i] = &param_i), so pass the slot VALUES. */
        void *cu_args[6];
        for (int i = 0; i < 6; i++) cu_args[i] = args[i];
        res = cuLaunchKernel(kernel,
            N / 8, M / 16, 1,   /* grid: one warp per 16x8 tile */
            32, 1, 1,          /* block: exactly one warp */
            0, NULL, cu_args, NULL);
        if (res == CUDA_SUCCESS) res = cuCtxSynchronize();
    }

    if (module) cuModuleUnload(module);
    if (created_ctx) cuCtxDestroy(ctx);
    return (res == CUDA_SUCCESS) ? 0 : -1;
#else
    /* No CUDA available — return error */
    (void)ptx_code;
    return -1;
#endif
}

#ifndef HAS_CUDA
/* IEEE 754 half -> float (exact widening; subnormals normalized). */
static float hd_half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (!mant) {
            bits = sign;
        } else {
            exp = 1;
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}
#endif

/* HolyD built-in: GpuMatMul(ptr A, ptr B, ptr C, I64 M, I64 N, I64 K)
 * Contract: A is host f16[M*K] row-major, B is host f16[K*N]
 * column-major, C is host f32[M*N] row-major. Requires M%16==0,
 * N%8==0, K%16==0. With CUDA: device buffers + tensor-core kernel +
 * copy-back. Without: an exact host reference loop over the same
 * layout. Returns 0 on success, -1 on bad args / any device error. */
int64_t hd_builtin_gpu_matmul(int64_t A, int64_t B, int64_t C,
                              int64_t M, int64_t N, int64_t K) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 ||
        (M % 16) || (N % 8) || (K % 16))
        return -1;

#ifdef HAS_CUDA
    if (cuInit(0) != CUDA_SUCCESS) return -1;
    CUdevice device;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) return -1;
    CUcontext ctx = NULL;
    if (cuCtxCreate(&ctx, 0, device) != CUDA_SUCCESS) return -1;

    const size_t a_bytes = (size_t)(M * K) * 2;
    const size_t b_bytes = (size_t)(K * N) * 2;
    const size_t c_bytes = (size_t)(M * N) * 4;
    CUdeviceptr dA = 0, dB = 0, dC = 0;
    int rc = -1;
    char *ptx = NULL;
    if (cuMemAlloc(&dA, a_bytes) == CUDA_SUCCESS &&
        cuMemAlloc(&dB, b_bytes) == CUDA_SUCCESS &&
        cuMemAlloc(&dC, c_bytes) == CUDA_SUCCESS &&
        cuMemcpyHtoD(dA, (const void *)(uintptr_t)A, a_bytes) == CUDA_SUCCESS &&
        cuMemcpyHtoD(dB, (const void *)(uintptr_t)B, b_bytes) == CUDA_SUCCESS &&
        (ptx = hd_compile_ptx("gpu_matmul")) != NULL) {
        uint32_t m32 = (uint32_t)M, n32 = (uint32_t)N, k32 = (uint32_t)K;
        void *kargs[6] = { &dA, &dB, &dC, &m32, &n32, &k32 };
        if (hd_exec_ptx(ptx, kargs, 6) == 0 &&
            cuMemcpyDtoH((void *)(uintptr_t)C, dC, c_bytes) == CUDA_SUCCESS)
            rc = 0;
    }
    free(ptx);
    if (dA) cuMemFree(dA);
    if (dB) cuMemFree(dB);
    if (dC) cuMemFree(dC);
    cuCtxDestroy(ctx);
    return rc;
#else
    const uint16_t *a = (const uint16_t *)(uintptr_t)A;
    const uint16_t *b = (const uint16_t *)(uintptr_t)B;
    float *c = (float *)(uintptr_t)C;
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; k++)
                acc += hd_half_to_float(a[m * K + k]) *
                       hd_half_to_float(b[n * K + k]); /* col-major B */
            c[m * N + n] = acc;
        }
    }
    return 0;
#endif
}
