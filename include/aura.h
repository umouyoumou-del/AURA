/*
 * AURA: Aether Unified Runtime Architecture (C99 ABI)
 *
 * Universal multi-ISA CPU operator library covering >99% of modern & legacy CPUs:
 * - x86_64: AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2 (runtime CPUID dispatch)
 * - ARM64 : SVE > NEON+DotProd > NEON (Apple Silicon, Graviton, Kunpeng, Snapdragon)
 * - RISC-V: RVV 1.0 (vector-length-agnostic)
 * - LoongArch64: LSX (128-bit SIMD)
 * - Universal fallback: 4x4 register-tiled portable OpenMP scalar
 *
 * Runtime override: set env `AURA_FORCE_ISA=<name>` or call `aura_select_isa()`.
 */
#ifndef AURA_H
#define AURA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define AURA_API __declspec(dllexport)
#else
#define AURA_API __attribute__((visibility("default")))
#endif

typedef enum {
    AURA_ISA_SCALAR       = 0,
    AURA_ISA_SSE2         = 1,
    AURA_ISA_SSE42        = 2,
    AURA_ISA_AVX          = 3,
    AURA_ISA_AVX2_FMA     = 4,
    AURA_ISA_AVX512F      = 5,
    AURA_ISA_NEON         = 6,
    AURA_ISA_NEON_DOTPROD = 7,
    AURA_ISA_SVE          = 8,
    AURA_ISA_RVV          = 9,
    AURA_ISA_LOONG_LSX    = 10
} aura_isa_t;

typedef struct {
    int isa;              /* active aura_isa_t */
    const char* isa_name; /* e.g. "avx512f", "avx2_fma", "avx", "sse42", "sse2", "neon", "sve", "rvv", "lsx", "scalar_omp" */
    const char* arch;     /* "x86_64", "arm64", "riscv64", "loongarch64", "generic" */
    uint32_t isa_mask;    /* bitmask of (1u << aura_isa_t) supported by this CPU */
    int logical_cores;
    int active_threads;
} aura_info_t;

/* Hardware info, ISA selection & thread control */
AURA_API void aura_info(aura_info_t* out);
AURA_API int  aura_select_isa(int isa); /* returns 0 on success, -1 if unsupported on this CPU */
AURA_API const char* aura_isa_name(int isa);
AURA_API int  aura_set_threads(int num_threads);

/* Dense & LLM FP32 operators */
/* C[M, N] = A[M, K] @ B[N, K]^T */
AURA_API void aura_gemm_f32(
    const float* A, const float* B, float* C,
    int M, int N, int K);

AURA_API void aura_rmsnorm_f32(
    const float* x, const float* weight, float* out,
    int rows, int dim, float eps);

AURA_API void aura_silu_mul_f32(
    const float* gate, const float* up, float* out,
    int n);

AURA_API void aura_softmax_f32(
    const float* x, float* out,
    int rows, int cols);

/* In-place RoPE on [tokens, heads, head_dim] */
AURA_API void aura_rope_f32(
    float* x, const float* cos_tab, const float* sin_tab,
    int tokens, int heads, int head_dim);

/* Quantized LLM operators (GGUF Q8_0 & Q4_K) */
AURA_API void aura_quantize_q8_0(
    const float* src, uint8_t* dst,
    int rows, int cols);

AURA_API void aura_dequant_q8_0(
    const uint8_t* packed, float* out,
    int rows, int cols);

AURA_API void aura_gemv_q8_0(
    const uint8_t* packed_w, const float* x, float* out,
    int rows, int cols, int tokens);

AURA_API void aura_dequant_q4_k(
    const uint8_t* packed, float* out,
    int rows, int cols);

AURA_API void aura_gemv_q4_k(
    const uint8_t* packed_w, const float* x, float* out,
    int rows, int cols, int tokens);

/* Fused SwiGLU MoE expert */
AURA_API void aura_moe_swiglu_q4_k(
    const uint8_t* gate_q4k,
    const uint8_t* up_q4k,
    const uint8_t* down_q8_0,
    const float* x,
    float* out,
    int inter_dim,
    int hidden_dim,
    int tokens);

#ifdef __cplusplus
}
#endif

#endif /* AURA_H */
