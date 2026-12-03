/*
 * AURA v0.2: Aether Unified Runtime Architecture — Extreme Multi-ISA CPU Engine
 *
 * Optimizations in v0.2:
 * 1. BLIS/GotoBLAS Outer-Product FP32 GEMM with B-panel transpose packing & K-blocking:
 *    - AVX-512F: 6x32 outer-product micro-kernel (12 ZMM accumulators, zero hsum)
 *    - AVX2+FMA: 6x16 outer-product micro-kernel (12 YMM accumulators, zero hsum)
 *    - SSE4.2  : 4x8  outer-product micro-kernel (8 XMM accumulators, zero hsum)
 * 2. Zero-Temp In-Register Fused Q4_K GEMV (SSE4.2 / AVX2+FMA / AVX-512F):
 *    - Unpacks 4-bit nibbles directly in SIMD registers using algebraic split
 *      sum((sf*q - mf)*x) = sf*sum(q*x) - mf*sum(x), zero float[256] temp buffer!
 * 3. Vectorized SIMD fast_exp (5th-order polynomial, <1e-6 rel err) powering
 *    Softmax, SiLU*Up, RMSNorm, and RoPE across AVX-512F / AVX2+FMA / SSE4.2.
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

static inline float silu_f32_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline void unpack_q4k_scales(const uint8_t* scales, uint32_t sc[8], uint32_t mn[8]) {
    for (int sub = 0; sub < 4; ++sub) {
        sc[sub] = scales[sub] & 0x3fu;
        mn[sub] = scales[sub + 4] & 0x3fu;
    }
    for (int sub = 4; sub < 8; ++sub) {
        sc[sub] = (scales[sub + 4] & 0x0fu) | ((scales[sub - 4] >> 2) & 0x30u);
        mn[sub] = (scales[sub + 4] >> 4) | ((scales[sub] >> 2) & 0x30u);
    }
}

static inline void decode_q4_k_block(const uint8_t* block, float* out) {
    const float d = fp16_to_fp32(load_u16(block));
    const float dmin = fp16_to_fp32(load_u16(block + 2));
    uint32_t sc[8], mn[8];
    unpack_q4k_scales(block + 4, sc, mn);
    const uint8_t* qs = block + 16;
    for (int sub = 0; sub < 8; ++sub) {
        const float sf = d * (float)sc[sub];
        const float mf = dmin * (float)mn[sub];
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
 * 1. UNIVERSAL SCALAR FALLBACK KERNELS
 * ================================================================== */
static float dot_f32_scalar(const float* a, const float* b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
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
                    C[(size_t)m * N + n] = dot_f32_scalar(A + (size_t)m * K, B + (size_t)n * K, K);
        }
    }
}

static inline float q8_0_block_dot_scalar(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const int8_t* qs = (const int8_t*)(blk + 2);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < 32; j += 4) {
        s0 += (float)qs[j] * xb[j]; s1 += (float)qs[j + 1] * xb[j + 1];
        s2 += (float)qs[j + 2] * xb[j + 2]; s3 += (float)qs[j + 3] * xb[j + 3];
    }
    return ((s0 + s1) + (s2 + s3)) * d;
}

static inline float q4_k_block_dot_scalar(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const float dmin = fp16_to_fp32(load_u16(blk + 2));
    uint32_t sc[8], mn[8];
    unpack_q4k_scales(blk + 4, sc, mn);
    const uint8_t* qs = blk + 16;
    float sum = 0.0f;
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t* qr = qs + pair * 32;
        const float* xlo = xb + (pair * 2) * 32;
        const float* xhi = xb + (pair * 2 + 1) * 32;
        float qx_lo = 0, sx_lo = 0, qx_hi = 0, sx_hi = 0;
        for (int j = 0; j < 32; ++j) {
            const uint8_t b = qr[j];
            qx_lo += (float)(b & 0x0fu) * xlo[j];
            sx_lo += xlo[j];
            qx_hi += (float)(b >> 4) * xhi[j];
            sx_hi += xhi[j];
        }
        sum += (d * (float)sc[pair * 2]) * qx_lo - (dmin * (float)mn[pair * 2]) * sx_lo;
        sum += (d * (float)sc[pair * 2 + 1]) * qx_hi - (dmin * (float)mn[pair * 2 + 1]) * sx_hi;
    }
    return sum;
}

static void gemv_q8_0_scalar(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) {
    const int blocks = cols / 32;
    const size_t rb = (size_t)blocks * 34;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 16)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = W + (size_t)r * rb;
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x + (size_t)t * cols;
            float a = 0;
            for (int b = 0; b < blocks; ++b) a += q8_0_block_dot_scalar(rp + (size_t)b * 34, xt + b * 32);
            out[(size_t)t * rows + r] = a;
        }
    }
}

static void gemv_q4_k_scalar(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) {
    const int blocks = cols / 256;
    const size_t rb = (size_t)blocks * 144;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 16)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = W + (size_t)r * rb;
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x + (size_t)t * cols;
            float a = 0;
            for (int b = 0; b < blocks; ++b) a += q4_k_block_dot_scalar(rp + (size_t)b * 144, xt + b * 256);
            out[(size_t)t * rows + r] = a;
        }
    }
}

static void silu_mul_scalar(const float* gate, const float* up, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 4096)
#endif
    for (int i = 0; i < n; ++i) out[i] = silu_f32_scalar(gate[i]) * up[i];
}

static void softmax_scalar(const float* x, float* out, int rows, int cols) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * cols;
        float* yr = out + (size_t)r * cols;
        float mx = xr[0];
        for (int j = 1; j < cols; ++j) if (xr[j] > mx) mx = xr[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) { float e = std::exp(xr[j] - mx); yr[j] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int j = 0; j < cols; ++j) yr[j] *= inv;
    }
}

static void rmsnorm_scalar(const float* x, const float* w, float* out, int rows, int dim, float eps) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = out + (size_t)r * dim;
        float inv = 1.0f / std::sqrt(dot_f32_scalar(xr, xr, dim) / (float)dim + eps);
        for (int j = 0; j < dim; ++j) yr[j] = xr[j] * inv * w[j];
    }
}

/* Shared B-panel packer: packs B[n0..n0+nr-1, k0..k0+kc-1] transposed into bp[kc, NR] */
static inline void pack_b_panel(const float* B, float* bp, int /*N*/, int K, int n0, int nr, int k0, int kc, int NR) {
    for (int k = 0; k < kc; ++k) {
        float* dst = bp + (size_t)k * NR;
        int j = 0;
        for (; j < nr; ++j) dst[j] = B[(size_t)(n0 + j) * K + (k0 + k)];
        for (; j < NR; ++j) dst[j] = 0.0f;
    }
}

/* ==================================================================
 * 2. X86_64 MULTI-ISA KERNELS: SSE2 / SSE4.2 / AVX / AVX2+FMA / AVX-512F
 * ================================================================== */
#if defined(AURA_X86_64) && (defined(__GNUC__) || defined(__clang__))

#define AURA_DEFINE_4ROW_GEMV(NAME, TARGET_ATTR, BLK_BYTES, BLK_ELEMS, BLOCK_DOT_FN) \
__attribute__((target(TARGET_ATTR))) \
static void NAME(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) { \
    const int blocks = cols / BLK_ELEMS; \
    const size_t rb = (size_t)blocks * BLK_BYTES; \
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
                    const float* xb = xt + b * BLK_ELEMS; \
                    AURA_PREFETCH(p0 + (size_t)(b + 2) * BLK_BYTES); \
                    AURA_PREFETCH(p1 + (size_t)(b + 2) * BLK_BYTES); \
                    a0 += BLOCK_DOT_FN(p0 + (size_t)b * BLK_BYTES, xb); \
                    a1 += BLOCK_DOT_FN(p1 + (size_t)b * BLK_BYTES, xb); \
                    a2 += BLOCK_DOT_FN(p2 + (size_t)b * BLK_BYTES, xb); \
                    a3 += BLOCK_DOT_FN(p3 + (size_t)b * BLK_BYTES, xb); \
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
                    for (int b = 0; b < blocks; ++b) a += BLOCK_DOT_FN(rp + (size_t)b * BLK_BYTES, xt + b * BLK_ELEMS); \
                    out[(size_t)t * rows + r] = a; \
                } \
            } \
        } \
    } \
}

/* ---- SSE2 ---- */
__attribute__((target("sse2")))
static inline float hsum_sse2(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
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
__attribute__((target("sse2")))
static void gemm_f32_sse2_inner4x4(const float* A, const float* B, float* C, int M, int N, int K) {
    const int mb = (M + 3) / 4, nb = (N + 3) / 4, tiles = mb * nb;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (tiles >= 16)
#endif
    for (int tile = 0; tile < tiles; ++tile) {
        const int m0 = (tile / nb) * 4, n0 = (tile % nb) * 4;
        if (m0 + 4 <= M && n0 + 4 <= N) {
            const float *a0 = A + (size_t)m0 * K, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
            const float *b0 = B + (size_t)n0 * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K;
            __m128 c00=_mm_setzero_ps(), c01=_mm_setzero_ps(), c02=_mm_setzero_ps(), c03=_mm_setzero_ps();
            __m128 c10=_mm_setzero_ps(), c11=_mm_setzero_ps(), c12=_mm_setzero_ps(), c13=_mm_setzero_ps();
            __m128 c20=_mm_setzero_ps(), c21=_mm_setzero_ps(), c22=_mm_setzero_ps(), c23=_mm_setzero_ps();
            __m128 c30=_mm_setzero_ps(), c31=_mm_setzero_ps(), c32=_mm_setzero_ps(), c33=_mm_setzero_ps();
            int k = 0;
            for (; k + 4 <= K; k += 4) {
                __m128 va0=_mm_loadu_ps(a0+k), va1=_mm_loadu_ps(a1+k), va2=_mm_loadu_ps(a2+k), va3=_mm_loadu_ps(a3+k);
                __m128 vb0=_mm_loadu_ps(b0+k);
                c00=_mm_add_ps(c00,_mm_mul_ps(va0,vb0)); c10=_mm_add_ps(c10,_mm_mul_ps(va1,vb0));
                c20=_mm_add_ps(c20,_mm_mul_ps(va2,vb0)); c30=_mm_add_ps(c30,_mm_mul_ps(va3,vb0));
                __m128 vb1=_mm_loadu_ps(b1+k);
                c01=_mm_add_ps(c01,_mm_mul_ps(va0,vb1)); c11=_mm_add_ps(c11,_mm_mul_ps(va1,vb1));
                c21=_mm_add_ps(c21,_mm_mul_ps(va2,vb1)); c31=_mm_add_ps(c31,_mm_mul_ps(va3,vb1));
                __m128 vb2=_mm_loadu_ps(b2+k);
                c02=_mm_add_ps(c02,_mm_mul_ps(va0,vb2)); c12=_mm_add_ps(c12,_mm_mul_ps(va1,vb2));
                c22=_mm_add_ps(c22,_mm_mul_ps(va2,vb2)); c32=_mm_add_ps(c32,_mm_mul_ps(va3,vb2));
                __m128 vb3=_mm_loadu_ps(b3+k);
                c03=_mm_add_ps(c03,_mm_mul_ps(va0,vb3)); c13=_mm_add_ps(c13,_mm_mul_ps(va1,vb3));
                c23=_mm_add_ps(c23,_mm_mul_ps(va2,vb3)); c33=_mm_add_ps(c33,_mm_mul_ps(va3,vb3));
            }
            float r00=hsum_sse2(c00), r01=hsum_sse2(c01), r02=hsum_sse2(c02), r03=hsum_sse2(c03);
            float r10=hsum_sse2(c10), r11=hsum_sse2(c11), r12=hsum_sse2(c12), r13=hsum_sse2(c13);
            float r20=hsum_sse2(c20), r21=hsum_sse2(c21), r22=hsum_sse2(c22), r23=hsum_sse2(c23);
            float r30=hsum_sse2(c30), r31=hsum_sse2(c31), r32=hsum_sse2(c32), r33=hsum_sse2(c33);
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
                    C[(size_t)m * N + n] = dot_f32_sse2(A + (size_t)m * K, B + (size_t)n * K, K);
        }
    }
}

__attribute__((target("sse2")))
static void gemm_f32_sse2(const float* A, const float* B, float* C, int M, int N, int K) {
    /* Adaptive routing: high-core small-M avoids multi-barrier B-packing overhead */
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif
    if (nthr >= 8 && M < 256) {
        gemm_f32_sse2_inner4x4(A, B, C, M, N, K);
        return;
    }
    /* 4x8 outer-product BLIS GEMM on SSE2 (zero hsum!) */
    constexpr int MR = 4, NR = 8, KC = 256;
    const int n_panels = (N + NR - 1) / NR;
    const int m_panels = (M + MR - 1) / MR;
    std::memset(C, 0, (size_t)M * N * sizeof(float));
    static thread_local std::vector<float> bp_all;
    const size_t need = (size_t)n_panels * KC * NR;
    if (bp_all.size() < need) bp_all.resize(need);
    float* bp_ptr = bp_all.data();
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = std::min(KC, K - k0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n_panels >= 8)
#endif
        for (int np = 0; np < n_panels; ++np) {
            const int n0 = np * NR;
            pack_b_panel(B, bp_ptr + (size_t)np * KC * NR, N, K, n0, std::min(NR, N - n0), k0, kc, NR);
        }
        const int total_tiles = m_panels * n_panels;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (total_tiles >= 16)
#endif
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int mp = tile / n_panels, np = tile % n_panels;
            const int m0 = mp * MR, n0 = np * NR;
            const int mr = std::min(MR, M - m0), nr = std::min(NR, N - n0);
            const float* bp = bp_ptr + (size_t)np * KC * NR;
            if (mr == 4 && nr == 8) {
                const float *a0 = A + (size_t)(m0+0)*K + k0, *a1 = a0 + K, *a2 = a1 + K, *a3 = a2 + K;
                __m128 c00 = _mm_loadu_ps(C+(size_t)(m0+0)*N+n0), c01 = _mm_loadu_ps(C+(size_t)(m0+0)*N+n0+4);
                __m128 c10 = _mm_loadu_ps(C+(size_t)(m0+1)*N+n0), c11 = _mm_loadu_ps(C+(size_t)(m0+1)*N+n0+4);
                __m128 c20 = _mm_loadu_ps(C+(size_t)(m0+2)*N+n0), c21 = _mm_loadu_ps(C+(size_t)(m0+2)*N+n0+4);
                __m128 c30 = _mm_loadu_ps(C+(size_t)(m0+3)*N+n0), c31 = _mm_loadu_ps(C+(size_t)(m0+3)*N+n0+4);
                for (int k = 0; k < kc; ++k) {
                    __m128 b0 = _mm_loadu_ps(bp + k * 8);
                    __m128 b1 = _mm_loadu_ps(bp + k * 8 + 4);
                    __m128 va = _mm_set1_ps(a0[k]); c00 = _mm_add_ps(c00, _mm_mul_ps(va, b0)); c01 = _mm_add_ps(c01, _mm_mul_ps(va, b1));
                    va = _mm_set1_ps(a1[k]);        c10 = _mm_add_ps(c10, _mm_mul_ps(va, b0)); c11 = _mm_add_ps(c11, _mm_mul_ps(va, b1));
                    va = _mm_set1_ps(a2[k]);        c20 = _mm_add_ps(c20, _mm_mul_ps(va, b0)); c21 = _mm_add_ps(c21, _mm_mul_ps(va, b1));
                    va = _mm_set1_ps(a3[k]);        c30 = _mm_add_ps(c30, _mm_mul_ps(va, b0)); c31 = _mm_add_ps(c31, _mm_mul_ps(va, b1));
                }
                _mm_storeu_ps(C+(size_t)(m0+0)*N+n0, c00); _mm_storeu_ps(C+(size_t)(m0+0)*N+n0+4, c01);
                _mm_storeu_ps(C+(size_t)(m0+1)*N+n0, c10); _mm_storeu_ps(C+(size_t)(m0+1)*N+n0+4, c11);
                _mm_storeu_ps(C+(size_t)(m0+2)*N+n0, c20); _mm_storeu_ps(C+(size_t)(m0+2)*N+n0+4, c21);
                _mm_storeu_ps(C+(size_t)(m0+3)*N+n0, c30); _mm_storeu_ps(C+(size_t)(m0+3)*N+n0+4, c31);
            } else {
                for (int m = 0; m < mr; ++m) {
                    const float* am = A + (size_t)(m0 + m) * K + k0;
                    float* cm = C + (size_t)(m0 + m) * N + n0;
                    for (int k = 0; k < kc; ++k) {
                        float a = am[k];
                        const float* bk = bp + k * NR;
                        for (int n = 0; n < nr; ++n) cm[n] += a * bk[n];
                    }
                }
            }
        }
    }
}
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
AURA_DEFINE_4ROW_GEMV(gemv_q8_0_sse2, "sse2", 34, 32, q8_dot_sse2)

/* ---- SSE4.2 (BLIS 4x8 GEMM + fused Q8_0 + fused Q4_K + fast_exp) ---- */
__attribute__((target("sse4.2")))
static inline float hsum_sse42(__m128 v) {
    __m128 shuf = _mm_movehdup_ps(v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, shuf));
}
__attribute__((target("sse4.2")))
static inline __m128 fast_exp_sse42(__m128 x) {
    x = _mm_max_ps(_mm_min_ps(x, _mm_set1_ps(88.37626266f)), _mm_set1_ps(-88.37626266f));
    __m128 fx = _mm_round_ps(_mm_mul_ps(x, _mm_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(fx, _mm_set1_ps(0.6931471805599453f)));
    __m128 p = _mm_set1_ps(1.9875691500e-4f);
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.3981999507e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(8.3334519073e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(4.1665795894e-2f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.6666665459e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(5.0000001201e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, _mm_mul_ps(r, r)), _mm_add_ps(r, _mm_set1_ps(1.0f)));
    __m128i emm0 = _mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(fx), _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(p, _mm_castsi128_ps(emm0));
}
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
AURA_DEFINE_4ROW_GEMV(gemv_q8_0_sse42, "sse4.2", 34, 32, q8_dot_sse42)

__attribute__((target("sse4.2")))
static inline float q4k_dot_sse42(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const float dmin = fp16_to_fp32(load_u16(blk + 2));
    uint32_t sc[8], mn[8];
    unpack_q4k_scales(blk + 4, sc, mn);
    const uint8_t* qs = blk + 16;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int pair = 0; pair < 4; ++pair) {
        const __m128i* qp = (const __m128i*)(qs + pair * 32);
        const float* xlo = xb + (pair * 2) * 32;
        const float* xhi = xb + (pair * 2 + 1) * 32;
        __m128 qx_lo = _mm_setzero_ps(), sx_lo = _mm_setzero_ps();
        __m128 qx_hi = _mm_setzero_ps(), sx_hi = _mm_setzero_ps();
        for (int half = 0; half < 2; ++half) {
            __m128i raw = _mm_loadu_si128(qp + half);
            __m128i lo = _mm_and_si128(raw, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            const float* xl = xlo + half * 16;
            const float* xh = xhi + half * 16;
            for (int k = 0; k < 4; ++k) {
                __m128 vl = _mm_loadu_ps(xl + k * 4);
                __m128 vh = _mm_loadu_ps(xh + k * 4);
                qx_lo = _mm_add_ps(qx_lo, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(lo)), vl));
                sx_lo = _mm_add_ps(sx_lo, vl);
                qx_hi = _mm_add_ps(qx_hi, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(hi)), vh));
                sx_hi = _mm_add_ps(sx_hi, vh);
                lo = _mm_srli_si128(lo, 4);
                hi = _mm_srli_si128(hi, 4);
            }
        }
        sum += (d * (float)sc[pair * 2]) * hsum_sse42(qx_lo) - (dmin * (float)mn[pair * 2]) * hsum_sse42(sx_lo);
        sum += (d * (float)sc[pair * 2 + 1]) * hsum_sse42(qx_hi) - (dmin * (float)mn[pair * 2 + 1]) * hsum_sse42(sx_hi);
    }
    return sum;
}
AURA_DEFINE_4ROW_GEMV(gemv_q4_k_sse42, "sse4.2", 144, 256, q4k_dot_sse42)

__attribute__((target("sse4.2")))
static void silu_mul_sse42(const float* gate, const float* up, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 4096)
#endif
    for (int i = 0; i < (n & ~3); i += 4) {
        __m128 g = _mm_loadu_ps(gate + i);
        __m128 u = _mm_loadu_ps(up + i);
        __m128 e = fast_exp_sse42(_mm_sub_ps(_mm_setzero_ps(), g));
        __m128 s = _mm_div_ps(g, _mm_add_ps(_mm_set1_ps(1.0f), e));
        _mm_storeu_ps(out + i, _mm_mul_ps(s, u));
    }
    for (int i = n & ~3; i < n; ++i) out[i] = silu_f32_scalar(gate[i]) * up[i];
}

__attribute__((target("sse4.2")))
static void softmax_sse42(const float* x, float* out, int rows, int cols) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * cols;
        float* yr = out + (size_t)r * cols;
        float mx = xr[0];
        for (int j = 1; j < cols; ++j) if (xr[j] > mx) mx = xr[j];
        __m128 vmx = _mm_set1_ps(mx), vsum = _mm_setzero_ps();
        int j = 0;
        for (; j + 4 <= cols; j += 4) {
            __m128 e = fast_exp_sse42(_mm_sub_ps(_mm_loadu_ps(xr + j), vmx));
            _mm_storeu_ps(yr + j, e);
            vsum = _mm_add_ps(vsum, e);
        }
        float sum = hsum_sse42(vsum);
        for (; j < cols; ++j) { float e = std::exp(xr[j] - mx); yr[j] = e; sum += e; }
        __m128 vinv = _mm_set1_ps(1.0f / sum);
        j = 0;
        for (; j + 4 <= cols; j += 4) _mm_storeu_ps(yr + j, _mm_mul_ps(_mm_loadu_ps(yr + j), vinv));
        for (; j < cols; ++j) yr[j] *= (1.0f / sum);
    }
}

__attribute__((target("sse4.2")))
static void rmsnorm_sse42(const float* x, const float* w, float* out, int rows, int dim, float eps) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = out + (size_t)r * dim;
        float inv = 1.0f / std::sqrt(dot_f32_sse42(xr, xr, dim) / (float)dim + eps);
        __m128 vinv = _mm_set1_ps(inv);
        int j = 0;
        for (; j + 4 <= dim; j += 4) {
            _mm_storeu_ps(yr + j, _mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xr + j), vinv), _mm_loadu_ps(w + j)));
        }
        for (; j < dim; ++j) yr[j] = xr[j] * inv * w[j];
    }
}

/* ---- AVX (256-bit FP without FMA/AVX2) ---- */
__attribute__((target("avx")))
static inline float hsum_avx(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    return _mm_cvtss_f32(_mm_add_ss(sum, shuf));
}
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
__attribute__((target("avx")))
static void gemm_f32_avx(const float* A, const float* B, float* C, int M, int N, int K) {
    /* 6x16 outer-product BLIS GEMM on AVX */
    constexpr int MR = 6, NR = 16, KC = 256;
    const int n_panels = (N + NR - 1) / NR, m_panels = (M + MR - 1) / MR;
    std::memset(C, 0, (size_t)M * N * sizeof(float));
    static thread_local std::vector<float> bp_all;
    const size_t need = (size_t)n_panels * KC * NR;
    if (bp_all.size() < need) bp_all.resize(need);
    float* bp_ptr = bp_all.data();
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = std::min(KC, K - k0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n_panels >= 8)
#endif
        for (int np = 0; np < n_panels; ++np) {
            const int n0 = np * NR;
            pack_b_panel(B, bp_ptr + (size_t)np * KC * NR, N, K, n0, std::min(NR, N - n0), k0, kc, NR);
        }
        const int total_tiles = m_panels * n_panels;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (total_tiles >= 16)
#endif
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int mp = tile / n_panels, np = tile % n_panels;
            const int m0 = mp * MR, n0 = np * NR;
            const int mr = std::min(MR, M - m0), nr = std::min(NR, N - n0);
            const float* bp = bp_ptr + (size_t)np * KC * NR;
            if (mr == 6 && nr == 16) {
                const float *a0 = A+(size_t)(m0+0)*K+k0, *a1 = a0+K, *a2 = a1+K, *a3 = a2+K, *a4 = a3+K, *a5 = a4+K;
                __m256 c00=_mm256_loadu_ps(C+(size_t)(m0+0)*N+n0), c01=_mm256_loadu_ps(C+(size_t)(m0+0)*N+n0+8);
                __m256 c10=_mm256_loadu_ps(C+(size_t)(m0+1)*N+n0), c11=_mm256_loadu_ps(C+(size_t)(m0+1)*N+n0+8);
                __m256 c20=_mm256_loadu_ps(C+(size_t)(m0+2)*N+n0), c21=_mm256_loadu_ps(C+(size_t)(m0+2)*N+n0+8);
                __m256 c30=_mm256_loadu_ps(C+(size_t)(m0+3)*N+n0), c31=_mm256_loadu_ps(C+(size_t)(m0+3)*N+n0+8);
                __m256 c40=_mm256_loadu_ps(C+(size_t)(m0+4)*N+n0), c41=_mm256_loadu_ps(C+(size_t)(m0+4)*N+n0+8);
                __m256 c50=_mm256_loadu_ps(C+(size_t)(m0+5)*N+n0), c51=_mm256_loadu_ps(C+(size_t)(m0+5)*N+n0+8);
                for (int k = 0; k < kc; ++k) {
                    __m256 b0 = _mm256_loadu_ps(bp + k * 16), b1 = _mm256_loadu_ps(bp + k * 16 + 8);
                    __m256 va = _mm256_broadcast_ss(a0 + k); c00 = _mm256_add_ps(c00, _mm256_mul_ps(va, b0)); c01 = _mm256_add_ps(c01, _mm256_mul_ps(va, b1));
                    va = _mm256_broadcast_ss(a1 + k);        c10 = _mm256_add_ps(c10, _mm256_mul_ps(va, b0)); c11 = _mm256_add_ps(c11, _mm256_mul_ps(va, b1));
                    va = _mm256_broadcast_ss(a2 + k);        c20 = _mm256_add_ps(c20, _mm256_mul_ps(va, b0)); c21 = _mm256_add_ps(c21, _mm256_mul_ps(va, b1));
                    va = _mm256_broadcast_ss(a3 + k);        c30 = _mm256_add_ps(c30, _mm256_mul_ps(va, b0)); c31 = _mm256_add_ps(c31, _mm256_mul_ps(va, b1));
                    va = _mm256_broadcast_ss(a4 + k);        c40 = _mm256_add_ps(c40, _mm256_mul_ps(va, b0)); c41 = _mm256_add_ps(c41, _mm256_mul_ps(va, b1));
                    va = _mm256_broadcast_ss(a5 + k);        c50 = _mm256_add_ps(c50, _mm256_mul_ps(va, b0)); c51 = _mm256_add_ps(c51, _mm256_mul_ps(va, b1));
                }
                _mm256_storeu_ps(C+(size_t)(m0+0)*N+n0, c00); _mm256_storeu_ps(C+(size_t)(m0+0)*N+n0+8, c01);
                _mm256_storeu_ps(C+(size_t)(m0+1)*N+n0, c10); _mm256_storeu_ps(C+(size_t)(m0+1)*N+n0+8, c11);
                _mm256_storeu_ps(C+(size_t)(m0+2)*N+n0, c20); _mm256_storeu_ps(C+(size_t)(m0+2)*N+n0+8, c21);
                _mm256_storeu_ps(C+(size_t)(m0+3)*N+n0, c30); _mm256_storeu_ps(C+(size_t)(m0+3)*N+n0+8, c31);
                _mm256_storeu_ps(C+(size_t)(m0+4)*N+n0, c40); _mm256_storeu_ps(C+(size_t)(m0+4)*N+n0+8, c41);
                _mm256_storeu_ps(C+(size_t)(m0+5)*N+n0, c50); _mm256_storeu_ps(C+(size_t)(m0+5)*N+n0+8, c51);
            } else {
                for (int m = 0; m < mr; ++m) {
                    const float* am = A + (size_t)(m0 + m) * K + k0;
                    float* cm = C + (size_t)(m0 + m) * N + n0;
                    for (int k = 0; k < kc; ++k) {
                        float a = am[k]; const float* bk = bp + k * NR;
                        for (int n = 0; n < nr; ++n) cm[n] += a * bk[n];
                    }
                }
            }
        }
    }
}

/* ---- AVX2 + FMA (BLIS 6x16 GEMM + fused Q8_0 + fused Q4_K + fast_exp) ---- */
__attribute__((target("avx2,fma")))
static inline float hsum_avx2(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    return _mm_cvtss_f32(_mm_add_ss(sum, shuf));
}
__attribute__((target("avx2,fma")))
static inline __m256 fast_exp_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.37626266f)), _mm256_set1_ps(-88.37626266f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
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
__attribute__((target("avx2,fma")))
static void gemm_f32_avx2(const float* A, const float* B, float* C, int M, int N, int K) {
    constexpr int MR = 6, NR = 16, KC = 256;
    const int n_panels = (N + NR - 1) / NR, m_panels = (M + MR - 1) / MR;
    std::memset(C, 0, (size_t)M * N * sizeof(float));
    static thread_local std::vector<float> bp_all;
    const size_t need = (size_t)n_panels * KC * NR;
    if (bp_all.size() < need) bp_all.resize(need);
    float* bp_ptr = bp_all.data();
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = std::min(KC, K - k0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n_panels >= 8)
#endif
        for (int np = 0; np < n_panels; ++np) {
            const int n0 = np * NR;
            pack_b_panel(B, bp_ptr + (size_t)np * KC * NR, N, K, n0, std::min(NR, N - n0), k0, kc, NR);
        }
        const int total_tiles = m_panels * n_panels;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (total_tiles >= 16)
#endif
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int mp = tile / n_panels, np = tile % n_panels;
            const int m0 = mp * MR, n0 = np * NR;
            const int mr = std::min(MR, M - m0), nr = std::min(NR, N - n0);
            const float* bp = bp_ptr + (size_t)np * KC * NR;
            if (mr == 6 && nr == 16) {
                const float *a0 = A+(size_t)(m0+0)*K+k0, *a1 = a0+K, *a2 = a1+K, *a3 = a2+K, *a4 = a3+K, *a5 = a4+K;
                __m256 c00=_mm256_loadu_ps(C+(size_t)(m0+0)*N+n0), c01=_mm256_loadu_ps(C+(size_t)(m0+0)*N+n0+8);
                __m256 c10=_mm256_loadu_ps(C+(size_t)(m0+1)*N+n0), c11=_mm256_loadu_ps(C+(size_t)(m0+1)*N+n0+8);
                __m256 c20=_mm256_loadu_ps(C+(size_t)(m0+2)*N+n0), c21=_mm256_loadu_ps(C+(size_t)(m0+2)*N+n0+8);
                __m256 c30=_mm256_loadu_ps(C+(size_t)(m0+3)*N+n0), c31=_mm256_loadu_ps(C+(size_t)(m0+3)*N+n0+8);
                __m256 c40=_mm256_loadu_ps(C+(size_t)(m0+4)*N+n0), c41=_mm256_loadu_ps(C+(size_t)(m0+4)*N+n0+8);
                __m256 c50=_mm256_loadu_ps(C+(size_t)(m0+5)*N+n0), c51=_mm256_loadu_ps(C+(size_t)(m0+5)*N+n0+8);
                for (int k = 0; k < kc; ++k) {
                    __m256 b0 = _mm256_loadu_ps(bp + k * 16), b1 = _mm256_loadu_ps(bp + k * 16 + 8);
                    __m256 va = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                    va = _mm256_broadcast_ss(a1 + k);        c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                    va = _mm256_broadcast_ss(a2 + k);        c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                    va = _mm256_broadcast_ss(a3 + k);        c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
                    va = _mm256_broadcast_ss(a4 + k);        c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
                    va = _mm256_broadcast_ss(a5 + k);        c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
                }
                _mm256_storeu_ps(C+(size_t)(m0+0)*N+n0, c00); _mm256_storeu_ps(C+(size_t)(m0+0)*N+n0+8, c01);
                _mm256_storeu_ps(C+(size_t)(m0+1)*N+n0, c10); _mm256_storeu_ps(C+(size_t)(m0+1)*N+n0+8, c11);
                _mm256_storeu_ps(C+(size_t)(m0+2)*N+n0, c20); _mm256_storeu_ps(C+(size_t)(m0+2)*N+n0+8, c21);
                _mm256_storeu_ps(C+(size_t)(m0+3)*N+n0, c30); _mm256_storeu_ps(C+(size_t)(m0+3)*N+n0+8, c31);
                _mm256_storeu_ps(C+(size_t)(m0+4)*N+n0, c40); _mm256_storeu_ps(C+(size_t)(m0+4)*N+n0+8, c41);
                _mm256_storeu_ps(C+(size_t)(m0+5)*N+n0, c50); _mm256_storeu_ps(C+(size_t)(m0+5)*N+n0+8, c51);
            } else {
                for (int m = 0; m < mr; ++m) {
                    const float* am = A + (size_t)(m0 + m) * K + k0;
                    float* cm = C + (size_t)(m0 + m) * N + n0;
                    for (int k = 0; k < kc; ++k) {
                        float a = am[k]; const float* bk = bp + k * NR;
                        for (int n = 0; n < nr; ++n) cm[n] += a * bk[n];
                    }
                }
            }
        }
    }
}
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
AURA_DEFINE_4ROW_GEMV(gemv_q8_0_avx2, "avx2,fma", 34, 32, q8_dot_avx2)

__attribute__((target("avx2,fma")))
static inline float q4k_dot_avx2(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const float dmin = fp16_to_fp32(load_u16(blk + 2));
    uint32_t sc[8], mn[8];
    unpack_q4k_scales(blk + 4, sc, mn);
    const uint8_t* qs = blk + 16;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t* qr = qs + pair * 32;
        const float* xlo = xb + (pair * 2) * 32;
        const float* xhi = xb + (pair * 2 + 1) * 32;
        __m256 qx_lo = _mm256_setzero_ps(), sx_lo = _mm256_setzero_ps();
        __m256 qx_hi = _mm256_setzero_ps(), sx_hi = _mm256_setzero_ps();
        for (int k = 0; k < 32; k += 8) {
            __m128i raw = _mm_loadl_epi64((const __m128i*)(qr + k));
            __m128i lo = _mm_and_si128(raw, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            __m256 vl = _mm256_loadu_ps(xlo + k);
            __m256 vh = _mm256_loadu_ps(xhi + k);
            qx_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vl, qx_lo);
            sx_lo = _mm256_add_ps(sx_lo, vl);
            qx_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vh, qx_hi);
            sx_hi = _mm256_add_ps(sx_hi, vh);
        }
        sum += (d * (float)sc[pair * 2]) * hsum_avx2(qx_lo) - (dmin * (float)mn[pair * 2]) * hsum_avx2(sx_lo);
        sum += (d * (float)sc[pair * 2 + 1]) * hsum_avx2(qx_hi) - (dmin * (float)mn[pair * 2 + 1]) * hsum_avx2(sx_hi);
    }
    return sum;
}
AURA_DEFINE_4ROW_GEMV(gemv_q4_k_avx2, "avx2,fma", 144, 256, q4k_dot_avx2)

__attribute__((target("avx2,fma")))
static void silu_mul_avx2(const float* gate, const float* up, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 4096)
#endif
    for (int i = 0; i < (n & ~7); i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), g));
        __m256 s = _mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, u));
    }
    for (int i = n & ~7; i < n; ++i) out[i] = silu_f32_scalar(gate[i]) * up[i];
}

__attribute__((target("avx2,fma")))
static void softmax_avx2(const float* x, float* out, int rows, int cols) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * cols;
        float* yr = out + (size_t)r * cols;
        float mx = xr[0];
        for (int j = 1; j < cols; ++j) if (xr[j] > mx) mx = xr[j];
        __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= cols; j += 8) {
            __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(xr + j), vmx));
            _mm256_storeu_ps(yr + j, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum = hsum_avx2(vsum);
        for (; j < cols; ++j) { float e = std::exp(xr[j] - mx); yr[j] = e; sum += e; }
        __m256 vinv = _mm256_set1_ps(1.0f / sum);
        j = 0;
        for (; j + 8 <= cols; j += 8) _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_loadu_ps(yr + j), vinv));
        for (; j < cols; ++j) yr[j] *= (1.0f / sum);
    }
}

__attribute__((target("avx2,fma")))
static void rmsnorm_avx2(const float* x, const float* w, float* out, int rows, int dim, float eps) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = out + (size_t)r * dim;
        float inv = 1.0f / std::sqrt(dot_f32_avx2(xr, xr, dim) / (float)dim + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        int j = 0;
        for (; j + 8 <= dim; j += 8) {
            _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + j), vinv), _mm256_loadu_ps(w + j)));
        }
        for (; j < dim; ++j) yr[j] = xr[j] * inv * w[j];
    }
}

/* ---- AVX-512F (BLIS 6x32 GEMM + fused Q8_0 + fused Q4_K + fast_exp) ---- */
__attribute__((target("avx512f")))
static inline __m512 fast_exp_avx512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(88.37626266f)), _mm512_set1_ps(-88.37626266f));
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.6931471805599453f), x);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i emm0 = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(emm0));
}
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
__attribute__((target("avx512f")))
static void gemm_f32_avx512(const float* A, const float* B, float* C, int M, int N, int K) {
    /* 6x32 outer-product BLIS GEMM on AVX-512F (12 ZMM accumulators, zero hsum!) */
    constexpr int MR = 6, NR = 32, KC = 256;
    const int n_panels = (N + NR - 1) / NR, m_panels = (M + MR - 1) / MR;
    std::memset(C, 0, (size_t)M * N * sizeof(float));
    static thread_local std::vector<float> bp_all;
    const size_t need = (size_t)n_panels * KC * NR;
    if (bp_all.size() < need) bp_all.resize(need);
    float* bp_ptr = bp_all.data();
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = std::min(KC, K - k0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (n_panels >= 8)
#endif
        for (int np = 0; np < n_panels; ++np) {
            const int n0 = np * NR;
            pack_b_panel(B, bp_ptr + (size_t)np * KC * NR, N, K, n0, std::min(NR, N - n0), k0, kc, NR);
        }
        const int total_tiles = m_panels * n_panels;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (total_tiles >= 16)
#endif
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int mp = tile / n_panels, np = tile % n_panels;
            const int m0 = mp * MR, n0 = np * NR;
            const int mr = std::min(MR, M - m0), nr = std::min(NR, N - n0);
            const float* bp = bp_ptr + (size_t)np * KC * NR;
            if (mr == 6 && nr == 32) {
                const float *a0 = A+(size_t)(m0+0)*K+k0, *a1 = a0+K, *a2 = a1+K, *a3 = a2+K, *a4 = a3+K, *a5 = a4+K;
                __m512 c00=_mm512_loadu_ps(C+(size_t)(m0+0)*N+n0), c01=_mm512_loadu_ps(C+(size_t)(m0+0)*N+n0+16);
                __m512 c10=_mm512_loadu_ps(C+(size_t)(m0+1)*N+n0), c11=_mm512_loadu_ps(C+(size_t)(m0+1)*N+n0+16);
                __m512 c20=_mm512_loadu_ps(C+(size_t)(m0+2)*N+n0), c21=_mm512_loadu_ps(C+(size_t)(m0+2)*N+n0+16);
                __m512 c30=_mm512_loadu_ps(C+(size_t)(m0+3)*N+n0), c31=_mm512_loadu_ps(C+(size_t)(m0+3)*N+n0+16);
                __m512 c40=_mm512_loadu_ps(C+(size_t)(m0+4)*N+n0), c41=_mm512_loadu_ps(C+(size_t)(m0+4)*N+n0+16);
                __m512 c50=_mm512_loadu_ps(C+(size_t)(m0+5)*N+n0), c51=_mm512_loadu_ps(C+(size_t)(m0+5)*N+n0+16);
                for (int k = 0; k < kc; ++k) {
                    __m512 b0 = _mm512_loadu_ps(bp + k * 32), b1 = _mm512_loadu_ps(bp + k * 32 + 16);
                    __m512 va = _mm512_set1_ps(a0[k]); c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                    va = _mm512_set1_ps(a1[k]);        c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                    va = _mm512_set1_ps(a2[k]);        c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                    va = _mm512_set1_ps(a3[k]);        c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                    va = _mm512_set1_ps(a4[k]);        c40 = _mm512_fmadd_ps(va, b0, c40); c41 = _mm512_fmadd_ps(va, b1, c41);
                    va = _mm512_set1_ps(a5[k]);        c50 = _mm512_fmadd_ps(va, b0, c50); c51 = _mm512_fmadd_ps(va, b1, c51);
                }
                _mm512_storeu_ps(C+(size_t)(m0+0)*N+n0, c00); _mm512_storeu_ps(C+(size_t)(m0+0)*N+n0+16, c01);
                _mm512_storeu_ps(C+(size_t)(m0+1)*N+n0, c10); _mm512_storeu_ps(C+(size_t)(m0+1)*N+n0+16, c11);
                _mm512_storeu_ps(C+(size_t)(m0+2)*N+n0, c20); _mm512_storeu_ps(C+(size_t)(m0+2)*N+n0+16, c21);
                _mm512_storeu_ps(C+(size_t)(m0+3)*N+n0, c30); _mm512_storeu_ps(C+(size_t)(m0+3)*N+n0+16, c31);
                _mm512_storeu_ps(C+(size_t)(m0+4)*N+n0, c40); _mm512_storeu_ps(C+(size_t)(m0+4)*N+n0+16, c41);
                _mm512_storeu_ps(C+(size_t)(m0+5)*N+n0, c50); _mm512_storeu_ps(C+(size_t)(m0+5)*N+n0+16, c51);
            } else {
                for (int m = 0; m < mr; ++m) {
                    const float* am = A + (size_t)(m0 + m) * K + k0;
                    float* cm = C + (size_t)(m0 + m) * N + n0;
                    for (int k = 0; k < kc; ++k) {
                        float a = am[k]; const float* bk = bp + k * NR;
                        for (int n = 0; n < nr; ++n) cm[n] += a * bk[n];
                    }
                }
            }
        }
    }
}
__attribute__((target("avx512f")))
static inline float q8_dot_avx512(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const uint8_t* qs = blk + 2;
    __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 0))));
    __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(qs + 16))));
    return _mm512_reduce_add_ps(_mm512_fmadd_ps(q1, _mm512_loadu_ps(xb + 16), _mm512_mul_ps(q0, _mm512_loadu_ps(xb + 0)))) * d;
}
AURA_DEFINE_4ROW_GEMV(gemv_q8_0_avx512, "avx512f", 34, 32, q8_dot_avx512)

__attribute__((target("avx512f")))
static inline float q4k_dot_avx512(const uint8_t* blk, const float* xb) {
    const float d = fp16_to_fp32(load_u16(blk));
    const float dmin = fp16_to_fp32(load_u16(blk + 2));
    uint32_t sc[8], mn[8];
    unpack_q4k_scales(blk + 4, sc, mn);
    const uint8_t* qs = blk + 16;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    float sum = 0.0f;
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t* qr = qs + pair * 32;
        const float* xlo = xb + (pair * 2) * 32;
        const float* xhi = xb + (pair * 2 + 1) * 32;
        __m512 qx_lo = _mm512_setzero_ps(), sx_lo = _mm512_setzero_ps();
        __m512 qx_hi = _mm512_setzero_ps(), sx_hi = _mm512_setzero_ps();
        for (int k = 0; k < 32; k += 16) {
            __m128i raw = _mm_loadu_si128((const __m128i*)(qr + k));
            __m128i lo = _mm_and_si128(raw, mask_lo);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
            __m512 vl = _mm512_loadu_ps(xlo + k);
            __m512 vh = _mm512_loadu_ps(xhi + k);
            qx_lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), vl, qx_lo);
            sx_lo = _mm512_add_ps(sx_lo, vl);
            qx_hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), vh, qx_hi);
            sx_hi = _mm512_add_ps(sx_hi, vh);
        }
        sum += (d * (float)sc[pair * 2]) * _mm512_reduce_add_ps(qx_lo) - (dmin * (float)mn[pair * 2]) * _mm512_reduce_add_ps(sx_lo);
        sum += (d * (float)sc[pair * 2 + 1]) * _mm512_reduce_add_ps(qx_hi) - (dmin * (float)mn[pair * 2 + 1]) * _mm512_reduce_add_ps(sx_hi);
    }
    return sum;
}
AURA_DEFINE_4ROW_GEMV(gemv_q4_k_avx512, "avx512f", 144, 256, q4k_dot_avx512)

__attribute__((target("avx512f")))
static void silu_mul_avx512(const float* gate, const float* up, float* out, int n) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n >= 4096)
#endif
    for (int i = 0; i < (n & ~15); i += 16) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 u = _mm512_loadu_ps(up + i);
        __m512 e = fast_exp_avx512(_mm512_sub_ps(_mm512_setzero_ps(), g));
        __m512 s = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
        _mm512_storeu_ps(out + i, _mm512_mul_ps(s, u));
    }
    for (int i = n & ~15; i < n; ++i) out[i] = silu_f32_scalar(gate[i]) * up[i];
}

__attribute__((target("avx512f")))
static void softmax_avx512(const float* x, float* out, int rows, int cols) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * cols;
        float* yr = out + (size_t)r * cols;
        float mx = xr[0];
        for (int j = 1; j < cols; ++j) if (xr[j] > mx) mx = xr[j];
        __m512 vmx = _mm512_set1_ps(mx), vsum = _mm512_setzero_ps();
        int j = 0;
        for (; j + 16 <= cols; j += 16) {
            __m512 e = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(xr + j), vmx));
            _mm512_storeu_ps(yr + j, e);
            vsum = _mm512_add_ps(vsum, e);
        }
        float sum = _mm512_reduce_add_ps(vsum);
        for (; j < cols; ++j) { float e = std::exp(xr[j] - mx); yr[j] = e; sum += e; }
        __m512 vinv = _mm512_set1_ps(1.0f / sum);
        j = 0;
        for (; j + 16 <= cols; j += 16) _mm512_storeu_ps(yr + j, _mm512_mul_ps(_mm512_loadu_ps(yr + j), vinv));
        for (; j < cols; ++j) yr[j] *= (1.0f / sum);
    }
}

__attribute__((target("avx512f")))
static void rmsnorm_avx512(const float* x, const float* w, float* out, int rows, int dim, float eps) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        float* yr = out + (size_t)r * dim;
        float inv = 1.0f / std::sqrt(dot_f32_avx512(xr, xr, dim) / (float)dim + eps);
        __m512 vinv = _mm512_set1_ps(inv);
        int j = 0;
        for (; j + 16 <= dim; j += 16) {
            _mm512_storeu_ps(yr + j, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xr + j), vinv), _mm512_loadu_ps(w + j)));
        }
        for (; j < dim; ++j) yr[j] = xr[j] * inv * w[j];
    }
}

/* ---- AVX-512 VNNI (pure INT8 vpdpbusd Q8_0 GEMV, 2 blocks/iter, zero inner hsum) ---- */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
static void gemv_q8_0_avx512_vnni(const uint8_t* W, const float* x, float* out, int rows, int cols, int tokens) {
    const int blocks = cols / 32;
    const size_t rb = (size_t)blocks * 34;
    static thread_local std::vector<uint8_t> x_abs;
    static thread_local std::vector<uint32_t> x_neg;
    static thread_local std::vector<float> x_sc;
    if (x_abs.size() < (size_t)tokens * cols) x_abs.resize((size_t)tokens * cols);
    if (x_neg.size() < (size_t)tokens * blocks) x_neg.resize((size_t)tokens * blocks);
    if (x_sc.size() < (size_t)tokens * blocks) x_sc.resize((size_t)tokens * blocks);
    for (int t = 0; t < tokens; ++t) {
        const float* xt = x + (size_t)t * cols;
        for (int b = 0; b < blocks; ++b) {
            const float* xb = xt + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) { float a = std::fabs(xb[j]); if (a > amax) amax = a; }
            float dx = amax / 127.0f;
            float idx = dx > 0.0f ? (1.0f / dx) : 0.0f;
            x_sc[(size_t)t * blocks + b] = dx;
            uint8_t* dst = x_abs.data() + (size_t)t * cols + b * 32;
            uint32_t mask = 0;
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::lrintf(xb[j] * idx);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                if (q < 0) { mask |= (1u << j); dst[j] = (uint8_t)(-q); }
                else { dst[j] = (uint8_t)q; }
            }
            x_neg[(size_t)t * blocks + b] = mask;
        }
    }
    const uint8_t* x_abs_ptr = x_abs.data();
    const uint32_t* x_neg_ptr = x_neg.data();
    const float* x_sc_ptr = x_sc.data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows >= 16)
#endif
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rp = W + (size_t)r * rb;
        const __m512i z512 = _mm512_setzero_si512();
        const __m512i min127 = _mm512_set1_epi8(-127);
        for (int t = 0; t < tokens; ++t) {
            const uint8_t* xa = x_abs_ptr + (size_t)t * cols;
            const uint32_t* xn = x_neg_ptr + (size_t)t * blocks;
            const float* xs = x_sc_ptr + (size_t)t * blocks;
            __m512 vacc = _mm512_setzero_ps();
            int b = 0;
            for (; b + 1 < blocks; b += 2) {
                const uint8_t* blk0 = rp + (size_t)b * 34;
                const uint8_t* blk1 = blk0 + 34;
                AURA_PREFETCH(blk1 + 68);
                const float s0 = fp16_to_fp32(load_u16(blk0)) * xs[b];
                const float s1 = fp16_to_fp32(load_u16(blk1)) * xs[b + 1];
                __m256i w0 = _mm256_loadu_si256((const __m256i*)(blk0 + 2));
                __m256i w1 = _mm256_loadu_si256((const __m256i*)(blk1 + 2));
                __m512i w512 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                w512 = _mm512_max_epi8(w512, min127);
                __mmask64 nm = ((__mmask64)xn[b + 1] << 32) | (__mmask64)xn[b];
                w512 = _mm512_mask_sub_epi8(w512, nm, z512, w512);
                __m512i x512 = _mm512_loadu_si512((const __m512i*)(xa + b * 32));
                __m512i prod = _mm512_dpbusd_epi32(z512, x512, w512);
                __m512 vscale = _mm512_mask_broadcastss_ps(_mm512_set1_ps(s0), 0xFF00, _mm_set_ss(s1));
                vacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), vscale, vacc);
            }
            float acc = _mm512_reduce_add_ps(vacc);
            for (; b < blocks; ++b) {
                const uint8_t* blk = rp + (size_t)b * 34;
                const float s0 = fp16_to_fp32(load_u16(blk)) * xs[b];
                __m256i w0 = _mm256_max_epi8(_mm256_loadu_si256((const __m256i*)(blk + 2)), _mm256_set1_epi8(-127));
                w0 = _mm256_mask_sub_epi8(w0, (__mmask32)xn[b], _mm256_setzero_si256(), w0);
                __m256i x0 = _mm256_loadu_si256((const __m256i*)(xa + b * 32));
                __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), x0, w0);
                acc += (float)_mm512_mask_reduce_add_epi32(0x00FF, _mm512_castsi256_si512(prod)) * s0;
            }
            out[(size_t)t * rows + r] = acc;
        }
    }
}
#endif  // AURA_X86_64

/* ==================================================================
 * 3. ARM64 / RISC-V / LOONGARCH KERNELS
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
#endif

#if defined(AURA_RISCV) && defined(__riscv_vector)
static float dot_f32_rvv(const float* a, const float* b, int n) {
    size_t vlmax = __riscv_vsetvlmax_e32m2();
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(n - i));
        acc = __riscv_vfmacc_vv_f32m2_tu(acc, __riscv_vle32_v_f32m2(a + i, vl), __riscv_vle32_v_f32m2(b + i, vl), vl);
        i += (int)vl;
    }
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax));
}
#endif

#if defined(AURA_LOONGARCH) && defined(__loongarch_sx)
static float dot_f32_lsx(const float* a, const float* b, int n) {
    __m128 acc = (__m128)__lsx_vreplgr2vr_w(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) acc = __lsx_vfmadd_s((__m128)__lsx_vld(a + i, 0), (__m128)__lsx_vld(b + i, 0), acc);
    float tmp[4]; __lsx_vst(acc, tmp, 0);
    float s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
#endif

/* ==================================================================
 * 4. UNIFIED RUNTIME DISPATCH TABLE
 * ================================================================== */
using dot_fn = float (*)(const float*, const float*, int);
using gemm_fn = void (*)(const float*, const float*, float*, int, int, int);
using gemv_q_fn = void (*)(const uint8_t*, const float*, float*, int, int, int);
using silu_mul_fn = void (*)(const float*, const float*, float*, int);
using softmax_fn = void (*)(const float*, float*, int, int);
using rmsnorm_fn = void (*)(const float*, const float*, float*, int, int, float);

struct AuraDispatch {
    aura_isa_t isa = AURA_ISA_SCALAR;
    const char* isa_name = "scalar_omp";
    uint32_t isa_mask = (1u << AURA_ISA_SCALAR);
    dot_fn dot_f32 = dot_f32_scalar;
    gemm_fn gemm_f32 = gemm_f32_scalar;
    gemv_q_fn gemv_q8_0 = gemv_q8_0_scalar;
    gemv_q_fn gemv_q4_k = gemv_q4_k_scalar;
    silu_mul_fn silu_mul = silu_mul_scalar;
    softmax_fn softmax = softmax_scalar;
    rmsnorm_fn rmsnorm = rmsnorm_scalar;
    int threads = 1;

    bool apply(aura_isa_t target) {
        if ((isa_mask & (1u << (int)target)) == 0) return false;
        switch (target) {
            case AURA_ISA_SCALAR:
                isa = AURA_ISA_SCALAR; isa_name = "scalar_omp";
                dot_f32 = dot_f32_scalar; gemm_f32 = gemm_f32_scalar;
                gemv_q8_0 = gemv_q8_0_scalar; gemv_q4_k = gemv_q4_k_scalar;
                silu_mul = silu_mul_scalar; softmax = softmax_scalar; rmsnorm = rmsnorm_scalar;
                return true;
#if defined(AURA_X86_64) && (defined(__GNUC__) || defined(__clang__))
            case AURA_ISA_SSE2:
                isa = AURA_ISA_SSE2; isa_name = "sse2";
                dot_f32 = dot_f32_sse2; gemm_f32 = gemm_f32_sse2;
                gemv_q8_0 = gemv_q8_0_sse2; gemv_q4_k = gemv_q4_k_scalar;
                silu_mul = silu_mul_scalar; softmax = softmax_scalar; rmsnorm = rmsnorm_scalar;
                return true;
            case AURA_ISA_SSE42:
                isa = AURA_ISA_SSE42; isa_name = "sse42";
                dot_f32 = dot_f32_sse42; gemm_f32 = gemm_f32_sse2;
                gemv_q8_0 = gemv_q8_0_sse42; gemv_q4_k = gemv_q4_k_sse42;
                silu_mul = silu_mul_sse42; softmax = softmax_sse42; rmsnorm = rmsnorm_sse42;
                return true;
            case AURA_ISA_AVX:
                isa = AURA_ISA_AVX; isa_name = "avx";
                dot_f32 = dot_f32_avx; gemm_f32 = gemm_f32_avx;
                gemv_q8_0 = gemv_q8_0_sse42; gemv_q4_k = gemv_q4_k_sse42;
                silu_mul = silu_mul_sse42; softmax = softmax_sse42; rmsnorm = rmsnorm_sse42;
                return true;
            case AURA_ISA_AVX2_FMA:
                isa = AURA_ISA_AVX2_FMA; isa_name = "avx2_fma";
                dot_f32 = dot_f32_avx2; gemm_f32 = gemm_f32_avx2;
                gemv_q8_0 = gemv_q8_0_avx2; gemv_q4_k = gemv_q4_k_avx2;
                silu_mul = silu_mul_avx2; softmax = softmax_avx2; rmsnorm = rmsnorm_avx2;
                return true;
            case AURA_ISA_AVX512F:
                isa = AURA_ISA_AVX512F; isa_name = "avx512f";
                dot_f32 = dot_f32_avx512; gemm_f32 = gemm_f32_avx512;
                gemv_q8_0 = gemv_q8_0_avx512; gemv_q4_k = gemv_q4_k_avx512;
                silu_mul = silu_mul_avx512; softmax = softmax_avx512; rmsnorm = rmsnorm_avx512;
                return true;
            case AURA_ISA_AVX512_VNNI:
                isa = AURA_ISA_AVX512_VNNI; isa_name = "avx512_vnni";
                dot_f32 = dot_f32_avx512; gemm_f32 = gemm_f32_avx512;
                gemv_q8_0 = gemv_q8_0_avx512_vnni; gemv_q4_k = gemv_q4_k_avx512;
                silu_mul = silu_mul_avx512; softmax = softmax_avx512; rmsnorm = rmsnorm_avx512;
                return true;
#endif
#if defined(AURA_ARM64)
            case AURA_ISA_NEON:
                isa = AURA_ISA_NEON; isa_name = "neon";
                dot_f32 = dot_f32_neon; gemm_f32 = gemm_f32_scalar;
                gemv_q8_0 = gemv_q8_0_scalar; gemv_q4_k = gemv_q4_k_scalar;
                silu_mul = silu_mul_scalar; softmax = softmax_scalar; rmsnorm = rmsnorm_scalar;
                return true;
#if defined(__ARM_FEATURE_SVE)
            case AURA_ISA_SVE:
                isa = AURA_ISA_SVE; isa_name = "sve";
                dot_f32 = dot_f32_sve;
                return true;
#endif
#endif
#if defined(AURA_RISCV) && defined(__riscv_vector)
            case AURA_ISA_RVV:
                isa = AURA_ISA_RVV; isa_name = "rvv";
                dot_f32 = dot_f32_rvv;
                return true;
#endif
#if defined(AURA_LOONGARCH) && defined(__loongarch_sx)
            case AURA_ISA_LOONG_LSX:
                isa = AURA_ISA_LOONG_LSX; isa_name = "lsx";
                dot_f32 = dot_f32_lsx;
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
        if (__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw")) { isa_mask |= (1u << AURA_ISA_AVX512_VNNI); best = AURA_ISA_AVX512_VNNI; }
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

        if (const char* env = std::getenv("AURA_FORCE_ISA")) {
            for (int i = 0; i <= AURA_ISA_LOONG_LSX; ++i) {
                if (std::strcmp(env, aura_isa_name(i)) == 0) { apply((aura_isa_t)i); break; }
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
        case AURA_ISA_AVX512_VNNI:  return "avx512_vnni";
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
    aura_rt().rmsnorm(x, weight, out, rows, dim, eps);
}

AURA_API void aura_silu_mul_f32(const float* gate, const float* up, float* out, int n) {
    aura_rt().silu_mul(gate, up, out, n);
}

AURA_API void aura_softmax_f32(const float* x, float* out, int rows, int cols) {
    aura_rt().softmax(x, out, rows, cols);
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


AURA_API void aura_sdpa_mla_f32(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int qk_dim, int v_dim,
    float scale, int is_causal) {
    if (q_len <= 0 || kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 || qk_dim <= 0 || v_dim <= 0) return;
    const float sm_scale = (scale > 0.0f) ? scale : (1.0f / std::sqrt((float)qk_dim));
    const int group = std::max(1, n_heads / n_kv_heads);
    const auto dot = aura_rt().dot_f32;
    const int total = q_len * n_heads;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (total >= 8)
#endif
    for (int qh = 0; qh < total; ++qh) {
        const int q = qh / n_heads;
        const int h = qh % n_heads;
        const int kvh = h / group;
        const int max_k = is_causal ? std::min(kv_len, q + 1 + (kv_len - q_len)) : kv_len;
        const float* qp = Q + (size_t)qh * qk_dim;
        float* op = O + (size_t)qh * v_dim;
        std::memset(op, 0, (size_t)v_dim * sizeof(float));
        float m_i = -1e30f;
        float l_i = 0.0f;
        for (int k = 0; k < max_k; ++k) {
            const float* kp = K + ((size_t)k * n_kv_heads + kvh) * qk_dim;
            const float* vp = V + ((size_t)k * n_kv_heads + kvh) * v_dim;
            const float s = dot(qp, kp, qk_dim) * sm_scale;
            if (s > m_i) {
                const float alpha = std::exp(m_i - s);
                l_i = l_i * alpha + 1.0f;
                for (int d = 0; d < v_dim; ++d) op[d] = op[d] * alpha + vp[d];
                m_i = s;
            } else {
                const float w = std::exp(s - m_i);
                l_i += w;
                for (int d = 0; d < v_dim; ++d) op[d] += w * vp[d];
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < v_dim; ++d) op[d] *= inv_l;
    }
}

AURA_API void aura_sdpa_f32(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
    float scale, int is_causal) {
    aura_sdpa_mla_f32(Q, K, V, O, q_len, kv_len, n_heads, n_kv_heads, head_dim, head_dim, scale, is_causal);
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
    aura_rt().gemv_q4_k(packed_w, x, out, rows, cols, tokens);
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
    const size_t total = (size_t)tokens * inter_dim;
    thread_local std::vector<float> g_buf, u_buf, h_buf;
    if (g_buf.size() < total) {
        g_buf.resize(total);
        u_buf.resize(total);
        h_buf.resize(total);
    }
    aura_gemv_q4_k(gate_q4k, x, g_buf.data(), inter_dim, hidden_dim, tokens);
    aura_gemv_q4_k(up_q4k, x, u_buf.data(), inter_dim, hidden_dim, tokens);
    aura_silu_mul_f32(g_buf.data(), u_buf.data(), h_buf.data(), (int)total);
    aura_gemv_q8_0(down_q8_0, h_buf.data(), out, hidden_dim, inter_dim, tokens);
}

}  // extern "C"
