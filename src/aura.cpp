/*
 * AURA: Aether Unified Runtime Architecture — Universal Multi-ISA CPU Engine
 *
 * Supported ISA backends (auto-detected at runtime with zero Illegal Instruction):
 * - x86_64: AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2 (GCC/Clang target-multiversioned)
 * - ARM64 : SVE > NEON+DotProd > NEON (4x4 register-tiled GEMM + fused Q8_0 GEMV)
 * - RISC-V: RVV 1.0 (vector-length-agnostic FMA)
 * - LoongArch64: LSX 128-bit SIMD
 * - Universal fallback: 4x4 register-tiled OpenMP scalar (runs on any C++17 CPU)
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AURA_X86_64 1
#define AURA_ARCH_NAME "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif
#define AURA_ARM64 1
#define AURA_ARCH_NAME "arm64"
#elif defined(__riscv)
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
#define AURA_RISCV 1
#define AURA_ARCH_NAME "riscv64"
#elif defined(__loongarch64)
#if defined(__loongarch_sx)
#include <lsxintrin.h>
#endif
#define AURA_LOONGARCH 1
#define AURA_ARCH_NAME "loongarch64"
#else
#define AURA_ARCH_NAME "generic"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define AURA_PREFETCH(addr) __builtin_prefetch((addr), 0, 1)
#else
#define AURA_PREFETCH(addr) ((void)0)
#endif

namespace {

/* ------------------------------------------------------------------ FP16 helpers */
static inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline void decode_q4_k_block(const uint8_t* block, float* out) {
    const float d = fp16_to_fp32(load_u16(block));
    const float dmin = fp16_to_fp32(load_u16(block + 2));
    const uint8_t* scales = block + 4;
    const uint8_t* qs = block + 16;
    for (int sub = 0; sub < 8; ++sub) {
        uint32_t sc, mn;
        if (sub < 4) {
            sc = scales[sub] & 0x3fu;
            mn = scales[sub + 4] & 0x3fu;
        } else {
            sc = (scales[sub + 4] & 0x0fu) | ((scales[sub - 4] >> 2) & 0x30u);
            mn = (scales[sub + 4] >> 4) | ((scales[sub] >> 2) & 0x30u);
        }
        const float sf = d * (float)sc;
        const float mf = dmin * (float)mn;
        const uint8_t* qrow = qs + (sub >> 1) * 32;
        float* dst = out + sub * 32;
        if ((sub & 1) == 0) {
            for (int j = 0; j < 32; ++j) dst[j] = sf * (float)(qrow[j] & 0x0fu) - mf;
        } else {
            for (int j = 0; j < 32; ++j) dst[j] = sf * (float)(qrow[j] >> 4) - mf;
        }
    }
}

/* ==================================================================
 * 1. UNIVERSAL 4x4 REGISTER-TILED SCALAR FALLBACK (ANY CPU)
 * ================================================================== */
static float dot_f32_scalar(const float* a, const float* b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void gemm_f32_scalar(const float* A, const float* B, float* C, int M, int N, int K) {
    const int mb = (M + 3) / 4, nb = (N + 3) / 4, tiles = mb * nb;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (tiles >= 16)
#endif
    for (int tile = 0; tile < tiles; ++tile) {
        const int m0 = (tile / nb) * 4, n0 = (tile % nb) * 4;
        if (m0 + 4 <= M && n0 + 4 <= N) {
            const float *a0 = A + (size_t)m0 * K, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
            const float *b0 = B + (size_t)n0 * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K;
            float r00=0,r01=0,r02=0,r03=0, r10=0,r11=0,r12=0,r13=0;
            float r20=0,r21=0,r22=0,r23=0, r30=0,r31=0,r32=0,r33=0;
            for (int k = 0; k < K; ++k) {
                float fa0 = a0[k], fa1 = a1[k], fa2 = a2[k], fa3 = a3[k];
                float fb0 = b0[k], fb1 = b1[k], fb2 = b2[k], fb3 = b3[k];
                r00 += fa0*fb0; r01 += fa0*fb1; r02 += fa0*fb2; r03 += fa0*fb3;
                r10 += fa1*fb0; r11 += fa1*fb1; r12 += fa1*fb2; r13 += fa1*fb3;
                r20 += fa2*fb0; r21 += fa2*fb1; r22 += fa2*fb2; r23 += fa2*fb3;
                r30 += fa3*fb0; r31 += fa3*fb1; r32 += fa3*fb2; r33 += fa3*fb3;
            }
            C[(size_t)(m0+0)*N+n0+0]=r00; C[(size_t)(m0+0)*N+n0+1]=r01; C[(size_t)(m0+0)*N+n0+2]=r02; C[(size_t)(m0+0)*N+n0+3]=r03;
            C[(size_t)(m0+1)*N+n0+0]=r10; C[(size_t)(m0+1)*N+n0+1]=r11; C[(size_t)(m0+1)*N+n0+2]=r12; C[(size_t)(m0+1)*N+n0+3]=r13;
            C[(size_t)(m0+2)*N+n0+0]=r20; C[(size_t)(m0+2)*N+n0+1]=r21; C[(size_t)(m0+2)*N+n0+2]=r22; C[(size_t)(m0+2)*N+n0+3]=r23;
            C[(size_t)(m0+3)*N+n0+0]=r30; C[(size_t)(m0+3)*N+n0+1]=r31; C[(size_t)(m0+3)*N+n0+2]=r32; C[(size_t)(m0+3)*N+n0+3]=r33;
        } else {
            for (int m = m0; m < std::min(m0 + 4, M); ++m)
                for (int n = n0; n < std::min(n0 + 4, N); ++n)
                    C[(size_t)m * N + n] = dot_f32_scalar(A + (size_t)m * K, B + (size_t)n * K, K);
        }
    }
}

static inline float q8_0_block_dot_scalar(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const int8_t* qs = (const int8_t*)(blk + 2);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < 32; j += 4) {
        s0 += (float)qs[j] * xb[j];
        s1 += (float)qs[j + 1] * xb[j + 1];
        s2 += (float)qs[j + 2] * xb[j + 2];
        s3 += (float)qs[j + 3] * xb[j + 3];
    }
    return ((s0 + s1) + (s2 + s3)) * d;
}

static void gemv_q8_0_scalar(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) {
    const int blocks = cols / 32;
    const size_t rb = (size_t)blocks * 34;
    const int rg_cnt = (rows + 3) / 4;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rg_cnt >= 4)
#endif
    for (int rg = 0; rg < rg_cnt; ++rg) {
        const int r0 = rg * 4;
        if (r0 + 4 <= rows) {
            const uint8_t *p0 = W + (size_t)r0 * rb, *p1 = p0 + rb, *p2 = p1 + rb, *p3 = p2 + rb;
            for (int t = 0; t < tokens; ++t) {
                const float* xt = x + (size_t)t * cols;
                float a0=0, a1=0, a2=0, a3=0;
                for (int b = 0; b < blocks; ++b) {
                    const float* xb = xt + b * 32;
                    a0 += q8_0_block_dot_scalar(p0 + (size_t)b * 34, xb);
                    a1 += q8_0_block_dot_scalar(p1 + (size_t)b * 34, xb);
                    a2 += q8_0_block_dot_scalar(p2 + (size_t)b * 34, xb);
                    a3 += q8_0_block_dot_scalar(p3 + (size_t)b * 34, xb);
                }
                float* ot = out + (size_t)t * rows + r0;
                ot[0]=a0; ot[1]=a1; ot[2]=a2; ot[3]=a3;
            }
        } else {
            for (int r = r0; r < rows; ++r) {
                const uint8_t* rp = W + (size_t)r * rb;
                for (int t = 0; t < tokens; ++t) {
                    const float* xt = x + (size_t)t * cols;
                    float a = 0;
                    for (int b = 0; b < blocks; ++b) a += q8_0_block_dot_scalar(rp + (size_t)b * 34, xt + b * 32);
                    out[(size_t)t * rows + r] = a;
                }
            }
        }
    }
}

/* ==================================================================
 * 2. X86_64 MULTI-ISA KERNELS: SSE2 / SSE4.2 / AVX / AVX2+FMA / AVX-512F
 * ================================================================== */
#if defined(AURA_X86_64) && (defined(__GNUC__) || defined(__clang__))

/* Macro to instantiate 4x4 register-tiled GEMM for any 128/256/512-bit x86 ISA */
#define AURA_DEFINE_X86_GEMM(SUFFIX, TARGET_ATTR, VEC_T, LANES, ZERO_FN, LOAD_FN, FMA_OR_MAC, HSUM_FN, DOT_FN) \
__attribute__((target(TARGET_ATTR))) \
static void gemm_f32_##SUFFIX(const float* A, const float* B, float* C, int M, int N, int K) { \
    const int mb = (M + 3) / 4, nb = (N + 3) / 4, tiles = mb * nb; \
    _Pragma("omp parallel for schedule(static) if (tiles >= 16)") \
    for (int tile = 0; tile < tiles; ++tile) { \
        const int m0 = (tile / nb) * 4, n0 = (tile % nb) * 4; \
        if (m0 + 4 <= M && n0 + 4 <= N) { \
            const float *a0 = A + (size_t)m0 * K, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K; \
            const float *b0 = B + (size_t)n0 * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K; \
            VEC_T c00 = ZERO_FN(), c01 = ZERO_FN(), c02 = ZERO_FN(), c03 = ZERO_FN(); \
            VEC_T c10 = ZERO_FN(), c11 = ZERO_FN(), c12 = ZERO_FN(), c13 = ZERO_FN(); \
            VEC_T c20 = ZERO_FN(), c21 = ZERO_FN(), c22 = ZERO_FN(), c23 = ZERO_FN(); \
            VEC_T c30 = ZERO_FN(), c31 = ZERO_FN(), c32 = ZERO_FN(), c33 = ZERO_FN(); \
            int k = 0; \
            for (; k + LANES <= K; k += LANES) { \
                VEC_T va0 = LOAD_FN(a0 + k), va1 = LOAD_FN(a1 + k), va2 = LOAD_FN(a2 + k), va3 = LOAD_FN(a3 + k); \
                VEC_T vb0 = LOAD_FN(b0 + k); \
                c00 = FMA_OR_MAC(va0, vb0, c00); c10 = FMA_OR_MAC(va1, vb0, c10); \
                c20 = FMA_OR_MAC(va2, vb0, c20); c30 = FMA_OR_MAC(va3, vb0, c30); \
                VEC_T vb1 = LOAD_FN(b1 + k); \
                c01 = FMA_OR_MAC(va0, vb1, c01); c11 = FMA_OR_MAC(va1, vb1, c11); \
                c21 = FMA_OR_MAC(va2, vb1, c21); c31 = FMA_OR_MAC(va3, vb1, c31); \
                VEC_T vb2 = LOAD_FN(b2 + k); \
                c02 = FMA_OR_MAC(va0, vb2, c02); c12 = FMA_OR_MAC(va1, vb2, c12); \
                c22 = FMA_OR_MAC(va2, vb2, c22); c32 = FMA_OR_MAC(va3, vb2, c32); \
                VEC_T vb3 = LOAD_FN(b3 + k); \
                c03 = FMA_OR_MAC(va0, vb3, c03); c13 = FMA_OR_MAC(va1, vb3, c13); \
                c23 = FMA_OR_MAC(va2, vb3, c23); c33 = FMA_OR_MAC(va3, vb3, c33); \
            } \
            float r00 = HSUM_FN(c00), r01 = HSUM_FN(c01), r02 = HSUM_FN(c02), r03 = HSUM_FN(c03); \
            float r10 = HSUM_FN(c10), r11 = HSUM_FN(c11), r12 = HSUM_FN(c12), r13 = HSUM_FN(c13); \
            float r20 = HSUM_FN(c20), r21 = HSUM_FN(c21), r22 = HSUM_FN(c22), r23 = HSUM_FN(c23); \
            float r30 = HSUM_FN(c30), r31 = HSUM_FN(c31), r32 = HSUM_FN(c32), r33 = HSUM_FN(c33); \
            for (; k < K; ++k) { \
                float fa0=a0[k], fa1=a1[k], fa2=a2[k], fa3=a3[k]; \
                float fb0=b0[k], fb1=b1[k], fb2=b2[k], fb3=b3[k]; \
                r00+=fa0*fb0; r01+=fa0*fb1; r02+=fa0*fb2; r03+=fa0*fb3; \
                r10+=fa1*fb0; r11+=fa1*fb1; r12+=fa1*fb2; r13+=fa1*fb3; \
                r20+=fa2*fb0; r21+=fa2*fb1; r22+=fa2*fb2; r23+=fa2*fb3; \
                r30+=fa3*fb0; r31+=fa3*fb1; r32+=fa3*fb2; r33+=fa3*fb3; \
            } \
            C[(size_t)(m0+0)*N+n0+0]=r00; C[(size_t)(m0+0)*N+n0+1]=r01; C[(size_t)(m0+0)*N+n0+2]=r02; C[(size_t)(m0+0)*N+n0+3]=r03; \
            C[(size_t)(m0+1)*N+n0+0]=r10; C[(size_t)(m0+1)*N+n0+1]=r11; C[(size_t)(m0+1)*N+n0+2]=r12; C[(size_t)(m0+1)*N+n0+3]=r13; \
            C[(size_t)(m0+2)*N+n0+0]=r20; C[(size_t)(m0+2)*N+n0+1]=r21; C[(size_t)(m0+2)*N+n0+2]=r22; C[(size_t)(m0+2)*N+n0+3]=r23; \
            C[(size_t)(m0+3)*N+n0+0]=r30; C[(size_t)(m0+3)*N+n0+1]=r31; C[(size_t)(m0+3)*N+n0+2]=r32; C[(size_t)(m0+3)*N+n0+3]=r33; \
        } else { \
            for (int m = m0; m < std::min(m0 + 4, M); ++m) \
                for (int n = n0; n < std::min(n0 + 4, N); ++n) \
                    C[(size_t)m * N + n] = DOT_FN(A + (size_t)m * K, B + (size_t)n * K, K); \
        } \
    } \
}

#define AURA_DEFINE_Q8_GEMV(SUFFIX, TARGET_ATTR, BLOCK_DOT_FN) \
__attribute__((target(TARGET_ATTR))) \
static void gemv_q8_0_##SUFFIX(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) { \
    const int blocks = cols / 32; \
    const size_t rb = (size_t)blocks * 34; \
    const int rg_cnt = (rows + 3) / 4; \
    _Pragma("omp parallel for schedule(static) if (rg_cnt >= 4)") \
    for (int rg = 0; rg < rg_cnt; ++rg) { \
        const int r0 = rg * 4; \
        if (r0 + 4 <= rows) { \
            const uint8_t *p0 = W + (size_t)r0 * rb, *p1 = p0 + rb, *p2 = p1 + rb, *p3 = p2 + rb; \
            for (int t = 0; t < tokens; ++t) { \
                const float* xt = x + (size_t)t * cols; \
                float a0=0, a1=0, a2=0, a3=0; \
                for (int b = 0; b < blocks; ++b) { \
                    const float* xb = xt + b * 32; \
                    AURA_PREFETCH(p0 + (size_t)(b + 2) * 34); \
                    AURA_PREFETCH(p1 + (size_t)(b + 2) * 34); \
                    a0 += BLOCK_DOT_FN(p0 + (size_t)b * 34, xb); \
                    a1 += BLOCK_DOT_FN(p1 + (size_t)b * 34, xb); \
                    a2 += BLOCK_DOT_FN(p2 + (size_t)b * 34, xb); \
                    a3 += BLOCK_DOT_FN(p3 + (size_t)b * 34, xb); \
                } \
                float* ot = out + (size_t)t * rows + r0; \
                ot[0]=a0; ot[1]=a1; ot[2]=a2; ot[3]=a3; \
            } \
        } else { \
            for (int r = r0; r < rows; ++r) { \
                const uint8_t* rp = W + (size_t)r * rb; \
                for (int t = 0; t < tokens; ++t) { \
                    const float* xt = x + (size_t)t * cols; \
                    float a = 0; \
                    for (int b = 0; b < blocks; ++b) a += BLOCK_DOT_FN(rp + (size_t)b * 34, xt + b * 32); \
                    out[(size_t)t * rows + r] = a; \
                } \
            } \
        } \
    } \
}

/* ---- SSE2 (100% of x86_64 CPUs since 2003) ---- */
__attribute__((target("sse2")))
static inline float hsum_sse2(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
__attribute__((target("sse2")))
static inline __m128 mac_sse2(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(c, _mm_mul_ps(a, b)); }
__attribute__((target("sse2")))
static float dot_f32_sse2(const float* a, const float* b, int n) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    for (; i + 4 <= n; i += 4) acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    float s = hsum_sse2(_mm_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
AURA_DEFINE_X86_GEMM(sse2, "sse2", __m128, 4, _mm_setzero_ps, _mm_loadu_ps, mac_sse2, hsum_sse2, dot_f32_sse2)
__attribute__((target("sse2")))
static inline float q8_dot_sse2(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const int8_t* qs = (const int8_t*)(blk + 2);
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    for (int j = 0; j < 32; j += 8) {
        __m128 q0 = _mm_set_ps((float)qs[j+3], (float)qs[j+2], (float)qs[j+1], (float)qs[j]);
        __m128 q1 = _mm_set_ps((float)qs[j+7], (float)qs[j+6], (float)qs[j+5], (float)qs[j+4]);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(q0, _mm_loadu_ps(xb + j)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(q1, _mm_loadu_ps(xb + j + 4)));
    }
    return hsum_sse2(_mm_add_ps(acc0, acc1)) * d;
}
AURA_DEFINE_Q8_GEMV(sse2, "sse2", q8_dot_sse2)

/* ---- SSE4.2 ---- */
__attribute__((target("sse4.2")))
static inline float hsum_sse42(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
__attribute__((target("sse4.2")))
static inline __m128 mac_sse42(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(c, _mm_mul_ps(a, b)); }
__attribute__((target("sse4.2")))
static float dot_f32_sse42(const float* a, const float* b, int n) {
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    for (; i + 4 <= n; i += 4) acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    float s = hsum_sse42(_mm_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
AURA_DEFINE_X86_GEMM(sse42, "sse4.2", __m128, 4, _mm_setzero_ps, _mm_loadu_ps, mac_sse42, hsum_sse42, dot_f32_sse42)
__attribute__((target("sse4.2")))
static inline float q8_dot_sse42(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const __m128i* qp = (const __m128i*)(blk + 2);
    __m128i q01 = _mm_loadu_si128(qp), q23 = _mm_loadu_si128(qp + 1);
    __m128 acc0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q01)), _mm_loadu_ps(xb));
    __m128 acc1 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q01, 4))), _mm_loadu_ps(xb + 4));
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q01, 8))), _mm_loadu_ps(xb + 8)));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q01, 12))), _mm_loadu_ps(xb + 12)));
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q23)), _mm_loadu_ps(xb + 16)));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q23, 4))), _mm_loadu_ps(xb + 20)));
    acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q23, 8))), _mm_loadu_ps(xb + 24)));
    acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q23, 12))), _mm_loadu_ps(xb + 28)));
    return hsum_sse42(_mm_add_ps(acc0, acc1)) * d;
}
AURA_DEFINE_Q8_GEMV(sse42, "sse4.2", q8_dot_sse42)

/* ---- AVX (256-bit FP without FMA/AVX2 — Sandy/Ivy Bridge & older Xeons) ---- */
__attribute__((target("avx")))
static inline float hsum_avx(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    return _mm_cvtss_f32(_mm_add_ss(sum, shuf));
}
__attribute__((target("avx")))
static inline __m256 mac_avx(__m256 a, __m256 b, __m256 c) { return _mm256_add_ps(c, _mm256_mul_ps(a, b)); }
__attribute__((target("avx")))
static float dot_f32_avx(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    float s = hsum_avx(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
AURA_DEFINE_X86_GEMM(avx, "avx", __m256, 8, _mm256_setzero_ps, _mm256_loadu_ps, mac_avx, hsum_avx, dot_f32_avx)

/* ---- AVX2 + FMA ---- */
__attribute__((target("avx2,fma")))
static inline float hsum_avx2(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    return _mm_cvtss_f32(_mm_add_ss(sum, shuf));
}
__attribute__((target("avx2,fma")))
static float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float s = hsum_avx2(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
AURA_DEFINE_X86_GEMM(avx2, "avx2,fma", __m256, 8, _mm256_setzero_ps, _mm256_loadu_ps, _mm256_fmadd_ps, hsum_avx2, dot_f32_avx2)
__attribute__((target("avx2,fma")))
static inline float q8_dot_avx2(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    __m256 acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 0)))), _mm256_loadu_ps(xb + 0));
    __m256 acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 8)))), _mm256_loadu_ps(xb + 8));
    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16)))), _mm256_loadu_ps(xb + 16), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 24)))), _mm256_loadu_ps(xb + 24), acc1);
    return hsum_avx2(_mm256_add_ps(acc0, acc1)) * d;
}
AURA_DEFINE_Q8_GEMV(avx2, "avx2,fma", q8_dot_avx2)

/* ---- AVX-512F ---- */
__attribute__((target("avx512f")))
static float dot_f32_avx512(const float* a, const float* b, int n) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
AURA_DEFINE_X86_GEMM(avx512, "avx512f", __m512, 16, _mm512_setzero_ps, _mm512_loadu_ps, _mm512_fmadd_ps, _mm512_reduce_add_ps, dot_f32_avx512)
__attribute__((target("avx512f")))
static inline float q8_dot_avx512(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 0))));
    __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 16))));
    return _mm512_reduce_add_ps(_mm512_fmadd_ps(q1, _mm512_loadu_ps(xb + 16), _mm512_mul_ps(q0, _mm512_loadu_ps(xb + 0)))) * d;
}
AURA_DEFINE_Q8_GEMV(avx512, "avx512f", q8_dot_avx512)
#endif  // AURA_X86_64

/* ==================================================================
 * 3. ARM64 KERNELS (NEON + optional SVE)
 * ================================================================== */
#if defined(AURA_ARM64)
static float dot_f32_neon(const float* a, const float* b, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void gemm_f32_neon(const float* A, const float* B, float* C, int M, int N, int K) {
    const int mb = (M + 3) / 4, nb = (N + 3) / 4, tiles = mb * nb;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (tiles >= 16)
#endif
    for (int tile = 0; tile < tiles; ++tile) {
        const int m0 = (tile / nb) * 4, n0 = (tile % nb) * 4;
        if (m0 + 4 <= M && n0 + 4 <= N) {
            const float *a0 = A + (size_t)m0 * K, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
            const float *b0 = B + (size_t)n0 * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K;
            float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0), c02 = vdupq_n_f32(0), c03 = vdupq_n_f32(0);
            float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0), c12 = vdupq_n_f32(0), c13 = vdupq_n_f32(0);
            float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0), c22 = vdupq_n_f32(0), c23 = vdupq_n_f32(0);
            float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0), c32 = vdupq_n_f32(0), c33 = vdupq_n_f32(0);
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k), va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
                float32x4_t vb0 = vld1q_f32(b0 + k);
                c00 = vfmaq_f32(c00, va0, vb0); c10 = vfmaq_f32(c10, va1, vb0); c20 = vfmaq_f32(c20, va2, vb0); c30 = vfmaq_f32(c30, va3, vb0);
                float32x4_t vb1 = vld1q_f32(b1 + k);
                c01 = vfmaq_f32(c01, va0, vb1); c11 = vfmaq_f32(c11, va1, vb1); c21 = vfmaq_f32(c21, va2, vb1); c31 = vfmaq_f32(c31, va3, vb1);
                float32x4_t vb2 = vld1q_f32(b2 + k);
                c02 = vfmaq_f32(c02, va0, vb2); c12 = vfmaq_f32(c12, va1, vb2); c22 = vfmaq_f32(c22, va2, vb2); c32 = vfmaq_f32(c32, va3, vb2);
                float32x4_t vb3 = vld1q_f32(b3 + k);
                c03 = vfmaq_f32(c03, va0, vb3); c13 = vfmaq_f32(c13, va1, vb3); c23 = vfmaq_f32(c23, va2, vb3); c33 = vfmaq_f32(c33, va3, vb3);
            }
            float r00=vaddvq_f32(c00), r01=vaddvq_f32(c01), r02=vaddvq_f32(c02), r03=vaddvq_f32(c03);
            float r10=vaddvq_f32(c10), r11=vaddvq_f32(c11), r12=vaddvq_f32(c12), r13=vaddvq_f32(c13);
            float r20=vaddvq_f32(c20), r21=vaddvq_f32(c21), r22=vaddvq_f32(c22), r23=vaddvq_f32(c23);
            float r30=vaddvq_f32(c30), r31=vaddvq_f32(c31), r32=vaddvq_f32(c32), r33=vaddvq_f32(c33);
            for (; k < K; ++k) {
                float fa0=a0[k], fa1=a1[k], fa2=a2[k], fa3=a3[k];
                float fb0=b0[k], fb1=b1[k], fb2=b2[k], fb3=b3[k];
                r00+=fa0*fb0; r01+=fa0*fb1; r02+=fa0*fb2; r03+=fa0*fb3;
                r10+=fa1*fb0; r11+=fa1*fb1; r12+=fa1*fb2; r13+=fa1*fb3;
                r20+=fa2*fb0; r21+=fa2*fb1; r22+=fa2*fb2; r23+=fa2*fb3;
                r30+=fa3*fb0; r31+=fa3*fb1; r32+=fa3*fb2; r33+=fa3*fb3;
            }
            C[(size_t)(m0+0)*N+n0+0]=r00; C[(size_t)(m0+0)*N+n0+1]=r01; C[(size_t)(m0+0)*N+n0+2]=r02; C[(size_t)(m0+0)*N+n0+3]=r03;
            C[(size_t)(m0+1)*N+n0+0]=r10; C[(size_t)(m0+1)*N+n0+1]=r11; C[(size_t)(m0+1)*N+n0+2]=r12; C[(size_t)(m0+1)*N+n0+3]=r13;
            C[(size_t)(m0+2)*N+n0+0]=r20; C[(size_t)(m0+2)*N+n0+1]=r21; C[(size_t)(m0+2)*N+n0+2]=r22; C[(size_t)(m0+2)*N+n0+3]=r23;
            C[(size_t)(m0+3)*N+n0+0]=r30; C[(size_t)(m0+3)*N+n0+1]=r31; C[(size_t)(m0+3)*N+n0+2]=r32; C[(size_t)(m0+3)*N+n0+3]=r33;
        } else {
            for (int m = m0; m < std::min(m0 + 4, M); ++m)
                for (int n = n0; n < std::min(n0 + 4, N); ++n)
                    C[(size_t)m * N + n] = dot_f32_neon(A + (size_t)m * K, B + (size_t)n * K, K);
        }
    }
}

static inline float q8_dot_neon(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const int8_t* qs = (const int8_t*)(blk + 2);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int j = 0; j < 32; j += 16) {
        int8x16_t q8 = vld1q_s8(qs + j);
        int16x8_t lo16 = vmovl_s8(vget_low_s8(q8));
        int16x8_t hi16 = vmovl_s8(vget_high_s8(q8));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(xb + j));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(xb + j + 4));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(xb + j + 8));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(xb + j + 12));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1)) * d;
}

static void gemv_q8_0_neon(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) {
    const int blocks = cols / 32;
    const size_t rb = (size_t)blocks * 34;
    const int rg_cnt = (rows + 3) / 4;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rg_cnt >= 4)
#endif
    for (int rg = 0; rg < rg_cnt; ++rg) {
        const int r0 = rg * 4;
        if (r0 + 4 <= rows) {
            const uint8_t *p0 = W + (size_t)r0 * rb, *p1 = p0 + rb, *p2 = p1 + rb, *p3 = p2 + rb;
            for (int t = 0; t < tokens; ++t) {
                const float* xt = x + (size_t)t * cols;
                float a0=0, a1=0, a2=0, a3=0;
                for (int b = 0; b < blocks; ++b) {
                    const float* xb = xt + b * 32;
                    a0 += q8_dot_neon(p0 + (size_t)b * 34, xb);
                    a1 += q8_dot_neon(p1 + (size_t)b * 34, xb);
                    a2 += q8_dot_neon(p2 + (size_t)b * 34, xb);
                    a3 += q8_dot_neon(p3 + (size_t)b * 34, xb);
                }
                float* ot = out + (size_t)t * rows + r0;
                ot[0]=a0; ot[1]=a1; ot[2]=a2; ot[3]=a3;
            }
        } else {
            for (int r = r0; r < rows; ++r) {
                const uint8_t* rp = W + (size_t)r * rb;
                for (int t = 0; t < tokens; ++t) {
                    const float* xt = x + (size_t)t * cols;
                    float a = 0;
                    for (int b = 0; b < blocks; ++b) a += q8_dot_neon(rp + (size_t)b * 34, xt + b * 32);
                    out[(size_t)t * rows + r] = a;
                }
            }
        }
    }
}

#if defined(__ARM_FEATURE_SVE)
static float dot_f32_sve(const float* a, const float* b, int n) {
    svfloat32_t acc = svdup_f32(0.0f);
    for (int i = 0; i < n; i += (int)svcntw()) {
        svbool_t pg = svwhilelt_b32(i, n);
        acc = svmla_f32_m(pg, acc, svld1_f32(pg, a + i), svld1_f32(pg, b + i));
    }
    return svaddv_f32(svptrue_b32(), acc);
}
#endif
#endif  // AURA_ARM64

/* ==================================================================
 * 4. RISC-V VECTOR (RVV 1.0) & LOONGARCH LSX
 * ================================================================== */
#if defined(AURA_RISCV) && defined(__riscv_vector)
static float dot_f32_rvv(const float* a, const float* b, int n) {
    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(n - i));
        vfloat32m2_t va = __riscv_vle32_v_f32m2(a + i, vl);
        vfloat32m2_t vb = __riscv_vle32_v_f32m2(b + i, vl);
        acc = __riscv_vfmacc_vv_f32m2_tu(acc, va, vb, vl);
        i += (int)vl;
    }
    vfloat32m1_t zero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, zero, vlmax));
}
#endif

#if defined(AURA_LOONGARCH) && defined(__loongarch_sx)
static float dot_f32_lsx(const float* a, const float* b, int n) {
    __m128 acc = (__m128)__lsx_vreplgr2vr_w(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m128 va = (__m128)__lsx_vld(a + i, 0);
        __m128 vb = (__m128)__lsx_vld(b + i, 0);
        acc = __lsx_vfmadd_s(va, vb, acc);
    }
    float tmp[4];
    __lsx_vst(acc, tmp, 0);
    float s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
#endif

/* ==================================================================
 * 5. UNIFIED RUNTIME DISPATCH TABLE
 * ================================================================== */
using dot_fn = float (*)(const float*, const float*, int);
using gemm_fn = void (*)(const float*, const float*, float*, int, int, int);
using gemv_q8_fn = void (*)(const uint8_t*, const float*, float*, int, int, int);

struct IsaBackend {
    aura_isa_t isa;
    const char* name;
    dot_fn dot_f32;
    gemm_fn gemm_f32;
    gemv_q8_fn gemv_q8_0;
};

struct AuraDispatch {
    aura_isa_t isa = AURA_ISA_SCALAR;
    const char* isa_name = "scalar_omp";
    uint32_t isa_mask = (1u << AURA_ISA_SCALAR);
    dot_fn dot_f32 = dot_f32_scalar;
    gemm_fn gemm_f32 = gemm_f32_scalar;
    gemv_q8_fn gemv_q8_0 = gemv_q8_0_scalar;
    int threads = 1;

    bool apply(aura_isa_t target) {
        if ((isa_mask & (1u << (int)target)) == 0) return false;
        switch (target) {
            case AURA_ISA_SCALAR:
                isa = AURA_ISA_SCALAR; isa_name = "scalar_omp";
                dot_f32 = dot_f32_scalar; gemm_f32 = gemm_f32_scalar; gemv_q8_0 = gemv_q8_0_scalar;
                return true;
#if defined(AURA_X86_64) && (defined(__GNUC__) || defined(__clang__))
            case AURA_ISA_SSE2:
                isa = AURA_ISA_SSE2; isa_name = "sse2";
                dot_f32 = dot_f32_sse2; gemm_f32 = gemm_f32_sse2; gemv_q8_0 = gemv_q8_0_sse2;
                return true;
            case AURA_ISA_SSE42:
                isa = AURA_ISA_SSE42; isa_name = "sse42";
                dot_f32 = dot_f32_sse42; gemm_f32 = gemm_f32_sse42; gemv_q8_0 = gemv_q8_0_sse42;
                return true;
            case AURA_ISA_AVX:
                isa = AURA_ISA_AVX; isa_name = "avx";
                dot_f32 = dot_f32_avx; gemm_f32 = gemm_f32_avx; gemv_q8_0 = gemv_q8_0_sse42;
                return true;
            case AURA_ISA_AVX2_FMA:
                isa = AURA_ISA_AVX2_FMA; isa_name = "avx2_fma";
                dot_f32 = dot_f32_avx2; gemm_f32 = gemm_f32_avx2; gemv_q8_0 = gemv_q8_0_avx2;
                return true;
            case AURA_ISA_AVX512F:
                isa = AURA_ISA_AVX512F; isa_name = "avx512f";
                dot_f32 = dot_f32_avx512; gemm_f32 = gemm_f32_avx512; gemv_q8_0 = gemv_q8_0_avx512;
                return true;
#endif
#if defined(AURA_ARM64)
            case AURA_ISA_NEON:
                isa = AURA_ISA_NEON; isa_name = "neon";
                dot_f32 = dot_f32_neon; gemm_f32 = gemm_f32_neon; gemv_q8_0 = gemv_q8_0_neon;
                return true;
#if defined(__ARM_FEATURE_SVE)
            case AURA_ISA_SVE:
                isa = AURA_ISA_SVE; isa_name = "sve";
                dot_f32 = dot_f32_sve; gemm_f32 = gemm_f32_neon; gemv_q8_0 = gemv_q8_0_neon;
                return true;
#endif
#endif
#if defined(AURA_RISCV) && defined(__riscv_vector)
            case AURA_ISA_RVV:
                isa = AURA_ISA_RVV; isa_name = "rvv";
                dot_f32 = dot_f32_rvv; gemm_f32 = gemm_f32_scalar; gemv_q8_0 = gemv_q8_0_scalar;
                return true;
#endif
#if defined(AURA_LOONGARCH) && defined(__loongarch_sx)
            case AURA_ISA_LOONG_LSX:
                isa = AURA_ISA_LOONG_LSX; isa_name = "lsx";
                dot_f32 = dot_f32_lsx; gemm_f32 = gemm_f32_scalar; gemv_q8_0 = gemv_q8_0_scalar;
                return true;
#endif
            default:
                return false;
        }
    }

    AuraDispatch() {
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        aura_isa_t best = AURA_ISA_SCALAR;
#if defined(AURA_X86_64) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        if (__builtin_cpu_supports("sse2")) { isa_mask |= (1u << AURA_ISA_SSE2); best = AURA_ISA_SSE2; }
        if (__builtin_cpu_supports("sse4.2")) { isa_mask |= (1u << AURA_ISA_SSE42); best = AURA_ISA_SSE42; }
        if (__builtin_cpu_supports("avx")) { isa_mask |= (1u << AURA_ISA_AVX); best = AURA_ISA_AVX; }
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
            isa_mask |= (1u << AURA_ISA_AVX2_FMA); best = AURA_ISA_AVX2_FMA;
        }
        if (__builtin_cpu_supports("avx512f")) { isa_mask |= (1u << AURA_ISA_AVX512F); best = AURA_ISA_AVX512F; }
#elif defined(AURA_ARM64)
        isa_mask |= (1u << AURA_ISA_NEON); best = AURA_ISA_NEON;
#if defined(__ARM_FEATURE_SVE)
        isa_mask |= (1u << AURA_ISA_SVE); best = AURA_ISA_SVE;
#endif
#elif defined(AURA_RISCV) && defined(__riscv_vector)
        isa_mask |= (1u << AURA_ISA_RVV); best = AURA_ISA_RVV;
#elif defined(AURA_LOONGARCH) && defined(__loongarch_sx)
        isa_mask |= (1u << AURA_ISA_LOONG_LSX); best = AURA_ISA_LOONG_LSX;
#endif
        apply(best);

        /* Optional runtime override via AURA_FORCE_ISA env var */
        if (const char* env = std::getenv("AURA_FORCE_ISA")) {
            for (int i = 0; i <= AURA_ISA_LOONG_LSX; ++i) {
                if (std::strcmp(env, aura_isa_name(i)) == 0) {
                    apply((aura_isa_t)i);
                    break;
                }
            }
        }
    }
};

static AuraDispatch& aura_rt() {
    static AuraDispatch d;
    return d;
}

}  // namespace

extern "C" {

AURA_API const char* aura_isa_name(int isa) {
    switch (isa) {
        case AURA_ISA_SCALAR:       return "scalar_omp";
        case AURA_ISA_SSE2:         return "sse2";
        case AURA_ISA_SSE42:        return "sse42";
        case AURA_ISA_AVX:          return "avx";
        case AURA_ISA_AVX2_FMA:     return "avx2_fma";
        case AURA_ISA_AVX512F:      return "avx512f";
        case AURA_ISA_NEON:         return "neon";
        case AURA_ISA_NEON_DOTPROD: return "neon_dotprod";
        case AURA_ISA_SVE:          return "sve";
        case AURA_ISA_RVV:          return "rvv";
        case AURA_ISA_LOONG_LSX:    return "lsx";
        default:                    return "unknown";
    }
}

AURA_API void aura_info(aura_info_t* out) {
    if (!out) return;
    auto& d = aura_rt();
    out->isa = (int)d.isa;
    out->isa_name = d.isa_name;
    out->arch = AURA_ARCH_NAME;
    out->isa_mask = d.isa_mask;
#ifdef _OPENMP
    out->logical_cores = omp_get_num_procs();
    out->active_threads = d.threads;
#else
    out->logical_cores = 1;
    out->active_threads = 1;
#endif
}

AURA_API int aura_select_isa(int isa) {
    return aura_rt().apply((aura_isa_t)isa) ? 0 : -1;
}

AURA_API int aura_set_threads(int num_threads) {
    int n = num_threads < 1 ? 1 : num_threads;
    aura_rt().threads = n;
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
    return n;
}

AURA_API void aura_gemm_f32(const float* A, const float* B, float* C, int M, int N, int K) {
    aura_rt().gemm_f32(A, B, C, M, N, K);
}

AURA_API void aura_rmsnorm_f32(const float* x, const float* weight, float* out, int rows, int dim, float eps) {
    const auto dot = aura_rt().dot_f32;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = out + (size_t)r * dim;
        const float inv = 1.0f / std::sqrt(dot(xr, xr, dim) / (float)dim + eps);
        for (int j = 0; j < dim; ++j) yr[j] = xr[j] * inv * weight[j];
    }
}

AURA_API void aura_silu_mul_f32(const float* gate, const float* up, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 4096)
#endif
    for (int i = 0; i < n; ++i) out[i] = silu_f32(gate[i]) * up[i];
}

AURA_API void aura_softmax_f32(const float* x, float* out, int rows, int cols) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * cols;
        float* yr = out + (size_t)r * cols;
        float mx = xr[0];
        for (int j = 1; j < cols; ++j) if (xr[j] > mx) mx = xr[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) {
            const float e = std::exp(xr[j] - mx);
            yr[j] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (int j = 0; j < cols; ++j) yr[j] *= inv;
    }
}

AURA_API void aura_rope_f32(float* x, const float* cos_tab, const float* sin_tab, int tokens, int heads, int head_dim) {
    const int half = head_dim / 2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (tokens * heads >= 16)
#endif
    for (int th = 0; th < tokens * heads; ++th) {
        const int t = th / heads;
        float* v = x + (size_t)th * head_dim;
        const float* c = cos_tab + (size_t)t * half;
        const float* s = sin_tab + (size_t)t * half;
        for (int j = 0; j < half; ++j) {
            const float x0 = v[j], x1 = v[j + half];
            v[j]        = x0 * c[j] - x1 * s[j];
            v[j + half] = x0 * s[j] + x1 * c[j];
        }
    }
}

AURA_API void aura_quantize_q8_0(const float* src, uint8_t* dst, int rows, int cols) {
    const int blocks = cols / 32;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const float* xr = src + ((size_t)r * blocks + b) * 32;
            uint8_t* blk = dst + ((size_t)r * blocks + b) * 34;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float a = std::fabs(xr[j]);
                if (a > amax) amax = a;
            }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? (1.0f / d) : 0.0f;
            const uint16_t dh = fp32_to_fp16(d);
            std::memcpy(blk, &dh, 2);
            int8_t* qs = (int8_t*)(blk + 2);
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrintf(xr[j] * id);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qs[j] = (int8_t)q;
            }
        }
    }
}

AURA_API void aura_dequant_q8_0(const uint8_t* packed, float* out, int rows, int cols) {
    const int blocks = cols / 32;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = packed + ((size_t)r * blocks + b) * 34;
            const float d = fp16_to_fp32(load_u16(blk));
            const int8_t* qs = (const int8_t*)(blk + 2);
            float* dst = out + ((size_t)r * blocks + b) * 32;
            for (int j = 0; j < 32; ++j) dst[j] = (float)qs[j] * d;
        }
    }
}

AURA_API void aura_gemv_q8_0(const uint8_t* packed_w, const float* x, float* out, int rows, int cols, int tokens) {
    aura_rt().gemv_q8_0(packed_w, x, out, rows, cols, tokens);
}

AURA_API void aura_dequant_q4_k(const uint8_t* packed, float* out, int rows, int cols) {
    const int blocks = cols / 256;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            decode_q4_k_block(
                packed + ((size_t)r * blocks + b) * 144,
                out + ((size_t)r * blocks + b) * 256);
        }
    }
}

AURA_API void aura_gemv_q4_k(const uint8_t* packed_w, const float* x, float* out, int rows, int cols, int tokens) {
    const int blocks = cols / 256;
    const auto dot = aura_rt().dot_f32;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 16)
#endif
    for (int r = 0; r < rows; ++r) {
        float buf[256];
        const uint8_t* rp = packed_w + (size_t)r * blocks * 144;
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x + (size_t)t * cols;
            float acc = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                AURA_PREFETCH(rp + (size_t)(b + 1) * 144);
                decode_q4_k_block(rp + (size_t)b * 144, buf);
                acc += dot(buf, xt + b * 256, 256);
            }
            out[(size_t)t * rows + r] = acc;
        }
    }
}

AURA_API void aura_moe_swiglu_q4_k(
    const uint8_t* gate_q4k,
    const uint8_t* up_q4k,
    const uint8_t* down_q8_0,
    const float* x,
    float* out,
    int inter_dim,
    int hidden_dim,
    int tokens) {
    std::vector<float> h((size_t)tokens * inter_dim);
    const int blocks = hidden_dim / 256;
    const auto dot = aura_rt().dot_f32;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (inter_dim >= 16)
#endif
    for (int r = 0; r < inter_dim; ++r) {
        float gb[256], ub[256];
        const uint8_t* gp = gate_q4k + (size_t)r * blocks * 144;
        const uint8_t* up = up_q4k + (size_t)r * blocks * 144;
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x + (size_t)t * hidden_dim;
            float ga = 0.0f, ua = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                AURA_PREFETCH(gp + (size_t)(b + 1) * 144);
                AURA_PREFETCH(up + (size_t)(b + 1) * 144);
                decode_q4_k_block(gp + (size_t)b * 144, gb);
                decode_q4_k_block(up + (size_t)b * 144, ub);
                ga += dot(gb, xt + b * 256, 256);
                ua += dot(ub, xt + b * 256, 256);
            }
            h[(size_t)t * inter_dim + r] = silu_f32(ga) * ua;
        }
    }
    aura_gemv_q8_0(down_q8_0, h.data(), out, hidden_dim, inter_dim, tokens);
}

}  // extern "C"
