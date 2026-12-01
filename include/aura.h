/*
 * AURA: Aether Unified Runtime Architecture (C99 ABI)
 *
 * High-performance, runtime multi-ISA dispatched CPU operator library
 * (AVX-512F > AVX2+FMA > SSE4.2 > ARM NEON > Portable OpenMP Scalar).
 * One binary runs across all x86_64/ARM64 bare-metal hosts and VMs with
 * register-tiled GEMM and zero-temp in-register fused quantized GEMV/MoE.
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
    AURA_ISA_SCALAR  = 0,
    AURA_ISA_SSE42   = 1,
    AURA_ISA_AVX2    = 2,
    AURA_ISA_AVX512  = 3,
    AURA_ISA_NEON    = 4
} aura_isa_t;

typedef struct {
    int isa;              /* aura_isa_t */
    const char* isa_name; /* "avx512f", "avx2_fma", "sse42", "neon", "scalar_omp" */
    int logical_cores;
    int active_threads;
} aura_info_t;

/* Hardware info & thread control */
AURA_API void aura_info(aura_info_t* out);
AURA_API int  aura_set_threads(int num_threads);

/* Dense & LLM FP32 operators */
/* C[M, N] = A[M, K] @ B[N, K]^T (cache-blocked + 4x4 register-tiled SIMD) */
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

/* Quantized LLM operators (GGUF Q8_0 & Q4_K, in-register fused SIMD) */
AURA_API void aura_quantize_q8_0(
    const float* src, uint8_t* dst,
    int rows, int cols);

AURA_API void aura_dequant_q8_0(
    const uint8_t* packed, float* out,
    int rows, int cols);

/* out[tokens, rows] = x[tokens, cols] @ W_q8_0[rows, cols]^T */
AURA_API void aura_gemv_q8_0(
    const uint8_t* packed_w, const float* x, float* out,
    int rows, int cols, int tokens);

AURA_API void aura_dequant_q4_k(
    const uint8_t* packed, float* out,
    int rows, int cols);

AURA_API void aura_gemv_q4_k(
    const uint8_t* packed_w, const float* x, float* out,
    int rows, int cols, int tokens);

/* Fused SwiGLU MoE expert: out = (silu(x @ W_gate^T) * (x @ W_up^T)) @ W_down^T */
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
