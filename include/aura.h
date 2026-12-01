/*
 * AURA v0.3: Aether Unified Runtime Architecture (C99 ABI)
 *
 * Universal multi-ISA CPU operator library covering >99% of CPUs:
 * - x86_64: AVX-512 VNNI > AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2
 * - ARM64 : SVE > NEON+DotProd > NEON
 * - RISC-V: RVV 1.0
 * - LoongArch64: LSX
 * - Universal fallback: 4x4 register-tiled portable OpenMP scalar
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
    AURA_ISA_AVX512_VNNI  = 6,
    AURA_ISA_NEON         = 7,
    AURA_ISA_NEON_DOTPROD = 8,
    AURA_ISA_SVE          = 9,
    AURA_ISA_RVV          = 10,
    AURA_ISA_LOONG_LSX    = 11
} aura_isa_t;

typedef struct {
    int isa;
    const char* isa_name;
    const char* arch;
    uint32_t isa_mask;
    int logical_cores;
    int active_threads;
} aura_info_t;

/* Hardware info, ISA selection & thread control */
AURA_API void aura_info(aura_info_t* out);
AURA_API int  aura_select_isa(int isa);
AURA_API const char* aura_isa_name(int isa);
AURA_API int  aura_set_threads(int num_threads);

/* Dense & LLM FP32 operators */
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

AURA_API void aura_rope_f32(
    float* x, const float* cos_tab, const float* sin_tab,
    int tokens, int heads, int head_dim);

/* FlashAttention / GQA Scaled Dot-Product Attention (online softmax, O(head_dim) scratch)
 * Q: [q_len, n_heads, head_dim]
 * K: [kv_len, n_kv_heads, head_dim]
 * V: [kv_len, n_kv_heads, head_dim]
 * O: [q_len, n_heads, head_dim]
 * scale <= 0 uses 1/sqrt(head_dim).
 */
AURA_API void aura_sdpa_f32(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
    float scale, int is_causal);

/* MLA / Asymmetric-head-dim FlashAttention (qk_dim != v_dim, e.g. DeepSeek-V2 192/128) */
AURA_API void aura_sdpa_mla_f32(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int qk_dim, int v_dim,
    float scale, int is_causal);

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
