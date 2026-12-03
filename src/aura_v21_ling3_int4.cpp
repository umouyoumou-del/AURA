/*
 * AURA v2.1.0: Compressed-Tensors Pack-Quantized INT4, Clamped SwiGLU Grouped MoE
 *              Forward + Exact Activation-Free Input-Gradient Backward & SIMD Host AdamW
 *              (Ling-3.0 / MimiCat V1 124B-A5.1B Engine)
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AURA_V21_X86 1
#endif

namespace {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline int current_isa() {
    aura_info_t st{};
    aura_info(&st);
    return st.isa;
}

static inline int current_threads() {
    aura_info_t st{};
    aura_info(&st);
    return st.active_threads > 0 ? st.active_threads : 1;
}

/* --------------------------------------------------------------------------
 * Scalar / portable helpers for compressed-tensors pack-quantized INT4
 * w_packed: [N, K / 8] int32_t where word j holds 8 unsigned nibbles (q + 8)
 * w_scale : [N, K / group_size] uint16_t IEEE BF16
 * -------------------------------------------------------------------------- */

static void dequant_row_scalar(
    const int32_t* w_row,
    const uint16_t* s_row,
    float* out_row,
    int K,
    int group_size)
{
    const int words_per_group = group_size / 8;
    const int n_groups = K / group_size;
    for (int g = 0; g < n_groups; ++g) {
        const float sc = bf16_to_f32(s_row[g]);
        const int32_t* wp = w_row + g * words_per_group;
        float* op = out_row + g * group_size;
        for (int w = 0; w < words_per_group; ++w) {
            const uint32_t uword = static_cast<uint32_t>(wp[w]);
            for (int i = 0; i < 8; ++i) {
                const int q = static_cast<int>((uword >> (4 * i)) & 0xFu) - 8;
                op[w * 8 + i] = static_cast<float>(q) * sc;
            }
        }
    }
}

#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2,fma")))
static void dequant_row_avx2(
    const int32_t* w_row,
    const uint16_t* s_row,
    float* out_row,
    int K,
    int group_size)
{
    const int words_per_group = group_size / 8;
    const int n_groups = K / group_size;
    const __m256i v_shifts = _mm256_set_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    const __m256i v_mask15 = _mm256_set1_epi32(0xF);
    const __m256i v_eight  = _mm256_set1_epi32(8);

    for (int g = 0; g < n_groups; ++g) {
        const __m256 v_sc = _mm256_set1_ps(bf16_to_f32(s_row[g]));
        const int32_t* wp = w_row + g * words_per_group;
        float* op = out_row + g * group_size;
        for (int w = 0; w < words_per_group; ++w) {
            __m256i vw = _mm256_set1_epi32(wp[w]);
            __m256i vq = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(vw, v_shifts), v_mask15), v_eight);
            __m256 vf  = _mm256_mul_ps(_mm256_cvtepi32_ps(vq), v_sc);
            _mm256_storeu_ps(op + w * 8, vf);
        }
    }
}

__attribute__((target("avx512f,fma")))
static void dequant_row_avx512(
    const int32_t* w_row,
    const uint16_t* s_row,
    float* out_row,
    int K,
    int group_size)
{
    const int words_per_group = group_size / 8;
    const int n_groups = K / group_size;
    const __m512i v_shifts = _mm512_set_epi32(
        28, 24, 20, 16, 12, 8, 4, 0,
        28, 24, 20, 16, 12, 8, 4, 0);
    const __m512i v_mask15 = _mm512_set1_epi32(0xF);
    const __m512i v_eight  = _mm512_set1_epi32(8);

    for (int g = 0; g < n_groups; ++g) {
        const float sc = bf16_to_f32(s_row[g]);
        const __m512 v_sc = _mm512_set1_ps(sc);
        const int32_t* wp = w_row + g * words_per_group;
        float* op = out_row + g * group_size;
        int w = 0;
        for (; w + 1 < words_per_group; w += 2) {
            __m256i lo = _mm256_set1_epi32(wp[w]);
            __m256i hi = _mm256_set1_epi32(wp[w + 1]);
            __m512i vw = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            __m512i vq = _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw, v_shifts), v_mask15), v_eight);
            __m512 vf  = _mm512_mul_ps(_mm512_cvtepi32_ps(vq), v_sc);
            _mm512_storeu_ps(op + w * 8, vf);
        }
        for (; w < words_per_group; ++w) {
            const uint32_t uword = static_cast<uint32_t>(wp[w]);
            for (int i = 0; i < 8; ++i) {
                const int q = static_cast<int>((uword >> (4 * i)) & 0xFu) - 8;
                op[w * 8 + i] = static_cast<float>(q) * sc;
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

/* Unpack 1 row of W once for up to 4 rows of X simultaneously (AVX2+FMA) */
__attribute__((target("avx2,fma")))
static void dot_pack_int4_rows_avx2(
    const int32_t* w_row,
    const uint16_t* s_row,
    const float* x_base,
    int bm,
    int K,
    int group_size,
    float out_vals[4])
{
    const int words_per_group = group_size / 8;
    const int n_groups = K / group_size;
    const __m256i v_shifts = _mm256_set_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    const __m256i v_mask15 = _mm256_set1_epi32(0xF);
    const __m256i v_eight  = _mm256_set1_epi32(8);

    if (bm == 1) {
        __m256 acc0 = _mm256_setzero_ps();
        for (int g = 0; g < n_groups; ++g) {
            __m256 gacc0 = _mm256_setzero_ps();
            const int32_t* wp = w_row + g * words_per_group;
            const float* xp0 = x_base + g * group_size;
            for (int w = 0; w < words_per_group; ++w) {
                __m256i vw = _mm256_set1_epi32(wp[w]);
                __m256i vq = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(vw, v_shifts), v_mask15), v_eight);
                __m256 vf  = _mm256_cvtepi32_ps(vq);
                gacc0 = _mm256_fmadd_ps(vf, _mm256_loadu_ps(xp0 + w * 8), gacc0);
            }
            acc0 = _mm256_fmadd_ps(gacc0, _mm256_set1_ps(bf16_to_f32(s_row[g])), acc0);
        }
        out_vals[0] = hsum256_ps(acc0);
        return;
    }

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    const float* x0 = x_base;
    const float* x1 = (bm > 1) ? (x_base + K) : x_base;
    const float* x2 = (bm > 2) ? (x_base + 2 * K) : x_base;
    const float* x3 = (bm > 3) ? (x_base + 3 * K) : x_base;

    for (int g = 0; g < n_groups; ++g) {
        __m256 g0 = _mm256_setzero_ps();
        __m256 g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps();
        __m256 g3 = _mm256_setzero_ps();
        const int32_t* wp = w_row + g * words_per_group;
        const int base_k = g * group_size;
        for (int w = 0; w < words_per_group; ++w) {
            __m256i vw = _mm256_set1_epi32(wp[w]);
            __m256i vq = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(vw, v_shifts), v_mask15), v_eight);
            __m256 vf  = _mm256_cvtepi32_ps(vq);
            const int off = base_k + w * 8;
            g0 = _mm256_fmadd_ps(vf, _mm256_loadu_ps(x0 + off), g0);
            if (bm > 1) g1 = _mm256_fmadd_ps(vf, _mm256_loadu_ps(x1 + off), g1);
            if (bm > 2) g2 = _mm256_fmadd_ps(vf, _mm256_loadu_ps(x2 + off), g2);
            if (bm > 3) g3 = _mm256_fmadd_ps(vf, _mm256_loadu_ps(x3 + off), g3);
        }
        const __m256 v_sc = _mm256_set1_ps(bf16_to_f32(s_row[g]));
        acc0 = _mm256_fmadd_ps(g0, v_sc, acc0);
        if (bm > 1) acc1 = _mm256_fmadd_ps(g1, v_sc, acc1);
        if (bm > 2) acc2 = _mm256_fmadd_ps(g2, v_sc, acc2);
        if (bm > 3) acc3 = _mm256_fmadd_ps(g3, v_sc, acc3);
    }
    out_vals[0] = hsum256_ps(acc0);
    if (bm > 1) out_vals[1] = hsum256_ps(acc1);
    if (bm > 2) out_vals[2] = hsum256_ps(acc2);
    if (bm > 3) out_vals[3] = hsum256_ps(acc3);
}

/* Unpack 1 row of W once for up to 4 rows of X simultaneously (AVX-512F) */
__attribute__((target("avx512f,fma")))
static void dot_pack_int4_rows_avx512(
    const int32_t* w_row,
    const uint16_t* s_row,
    const float* x_base,
    int bm,
    int K,
    int group_size,
    float out_vals[4])
{
    const int words_per_group = group_size / 8;
    const int n_groups = K / group_size;
    const __m512i v_shifts = _mm512_set_epi32(
        28, 24, 20, 16, 12, 8, 4, 0,
        28, 24, 20, 16, 12, 8, 4, 0);
    const __m512i v_mask15 = _mm512_set1_epi32(0xF);
    const __m512i v_eight  = _mm512_set1_epi32(8);

    if (bm == 1 && (words_per_group % 2 == 0)) {
        __m512 acc0 = _mm512_setzero_ps();
        for (int g = 0; g < n_groups; ++g) {
            __m512 g0 = _mm512_setzero_ps();
            const int32_t* wp = w_row + g * words_per_group;
            const float* xp0 = x_base + g * group_size;
            for (int w = 0; w < words_per_group; w += 2) {
                __m256i lo = _mm256_set1_epi32(wp[w]);
                __m256i hi = _mm256_set1_epi32(wp[w + 1]);
                __m512i vw = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                __m512i vq = _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw, v_shifts), v_mask15), v_eight);
                __m512 vf  = _mm512_cvtepi32_ps(vq);
                g0 = _mm512_fmadd_ps(vf, _mm512_loadu_ps(xp0 + w * 8), g0);
            }
            acc0 = _mm512_fmadd_ps(g0, _mm512_set1_ps(bf16_to_f32(s_row[g])), acc0);
        }
        out_vals[0] = _mm512_reduce_add_ps(acc0);
        return;
    }

    if (words_per_group % 2 != 0) {
        dot_pack_int4_rows_avx2(w_row, s_row, x_base, bm, K, group_size, out_vals);
        return;
    }

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    const float* x0 = x_base;
    const float* x1 = (bm > 1) ? (x_base + K) : x_base;
    const float* x2 = (bm > 2) ? (x_base + 2 * K) : x_base;
    const float* x3 = (bm > 3) ? (x_base + 3 * K) : x_base;

    for (int g = 0; g < n_groups; ++g) {
        __m512 g0 = _mm512_setzero_ps();
        __m512 g1 = _mm512_setzero_ps();
        __m512 g2 = _mm512_setzero_ps();
        __m512 g3 = _mm512_setzero_ps();
        const int32_t* wp = w_row + g * words_per_group;
        const int base_k = g * group_size;
        for (int w = 0; w < words_per_group; w += 2) {
            __m256i lo = _mm256_set1_epi32(wp[w]);
            __m256i hi = _mm256_set1_epi32(wp[w + 1]);
            __m512i vw = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            __m512i vq = _mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw, v_shifts), v_mask15), v_eight);
            __m512 vf  = _mm512_cvtepi32_ps(vq);
            const int off = base_k + w * 8;
            g0 = _mm512_fmadd_ps(vf, _mm512_loadu_ps(x0 + off), g0);
            if (bm > 1) g1 = _mm512_fmadd_ps(vf, _mm512_loadu_ps(x1 + off), g1);
            if (bm > 2) g2 = _mm512_fmadd_ps(vf, _mm512_loadu_ps(x2 + off), g2);
            if (bm > 3) g3 = _mm512_fmadd_ps(vf, _mm512_loadu_ps(x3 + off), g3);
        }
        const __m512 v_sc = _mm512_set1_ps(bf16_to_f32(s_row[g]));
        acc0 = _mm512_fmadd_ps(g0, v_sc, acc0);
        if (bm > 1) acc1 = _mm512_fmadd_ps(g1, v_sc, acc1);
        if (bm > 2) acc2 = _mm512_fmadd_ps(g2, v_sc, acc2);
        if (bm > 3) acc3 = _mm512_fmadd_ps(g3, v_sc, acc3);
    }
    out_vals[0] = _mm512_reduce_add_ps(acc0);
    if (bm > 1) out_vals[1] = _mm512_reduce_add_ps(acc1);
    if (bm > 2) out_vals[2] = _mm512_reduce_add_ps(acc2);
    if (bm > 3) out_vals[3] = _mm512_reduce_add_ps(acc3);
}

/* Transposed group kernel: accumulates y[0..bm-1, g*gs .. (g+1)*gs] = sum_n x[0..bm-1, n] * W[n, group g] */
__attribute__((target("avx512f,fma")))
static void trans_group_avx512(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int g)
{
    const int words_per_group = group_size / 8;
    const int w_stride = K / 8;
    const int s_stride = K / group_size;
    const int k0 = g * group_size;
    const __m512i v_shifts = _mm512_set_epi32(
        28, 24, 20, 16, 12, 8, 4, 0,
        28, 24, 20, 16, 12, 8, 4, 0);
    const __m512i v_mask15 = _mm512_set1_epi32(0xF);
    const __m512i v_eight  = _mm512_set1_epi32(8);

    /* Fast path when group_size == 32 (2 ZMMs per row) */
    if (group_size == 32) {
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int bm = std::min(4, M - m0);
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
            for (int n = 0; n < N; ++n) {
                const float sc = bf16_to_f32(w_scale_bf16[static_cast<size_t>(n) * s_stride + g]);
                const __m512 v_sc = _mm512_set1_ps(sc);
                const int32_t* wp = w_packed + static_cast<size_t>(n) * w_stride + g * 4;

                __m512i vw0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(wp[0])), _mm256_set1_epi32(wp[1]), 1);
                __m512i vw1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(wp[2])), _mm256_set1_epi32(wp[3]), 1);
                __m512 wf0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw0, v_shifts), v_mask15), v_eight)), v_sc);
                __m512 wf1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw1, v_shifts), v_mask15), v_eight)), v_sc);

                __m512 vx0 = _mm512_set1_ps(x[static_cast<size_t>(m0) * N + n]);
                a00 = _mm512_fmadd_ps(vx0, wf0, a00);
                a01 = _mm512_fmadd_ps(vx0, wf1, a01);
                if (bm > 1) {
                    __m512 vx1 = _mm512_set1_ps(x[static_cast<size_t>(m0 + 1) * N + n]);
                    a10 = _mm512_fmadd_ps(vx1, wf0, a10);
                    a11 = _mm512_fmadd_ps(vx1, wf1, a11);
                }
                if (bm > 2) {
                    __m512 vx2 = _mm512_set1_ps(x[static_cast<size_t>(m0 + 2) * N + n]);
                    a20 = _mm512_fmadd_ps(vx2, wf0, a20);
                    a21 = _mm512_fmadd_ps(vx2, wf1, a21);
                }
                if (bm > 3) {
                    __m512 vx3 = _mm512_set1_ps(x[static_cast<size_t>(m0 + 3) * N + n]);
                    a30 = _mm512_fmadd_ps(vx3, wf0, a30);
                    a31 = _mm512_fmadd_ps(vx3, wf1, a31);
                }
            }
            _mm512_storeu_ps(y + static_cast<size_t>(m0) * K + k0, a00);
            _mm512_storeu_ps(y + static_cast<size_t>(m0) * K + k0 + 16, a01);
            if (bm > 1) {
                _mm512_storeu_ps(y + static_cast<size_t>(m0 + 1) * K + k0, a10);
                _mm512_storeu_ps(y + static_cast<size_t>(m0 + 1) * K + k0 + 16, a11);
            }
            if (bm > 2) {
                _mm512_storeu_ps(y + static_cast<size_t>(m0 + 2) * K + k0, a20);
                _mm512_storeu_ps(y + static_cast<size_t>(m0 + 2) * K + k0 + 16, a21);
            }
            if (bm > 3) {
                _mm512_storeu_ps(y + static_cast<size_t>(m0 + 3) * K + k0, a30);
                _mm512_storeu_ps(y + static_cast<size_t>(m0 + 3) * K + k0 + 16, a31);
            }
        }
        return;
    }

    /* General group_size multiple of 16 */
    std::vector<float> tile(static_cast<size_t>(M) * group_size, 0.0f);
    for (int n = 0; n < N; ++n) {
        const float sc = bf16_to_f32(w_scale_bf16[static_cast<size_t>(n) * s_stride + g]);
        const __m512 v_sc = _mm512_set1_ps(sc);
        const int32_t* wp = w_packed + static_cast<size_t>(n) * w_stride + g * words_per_group;
        int w = 0;
        for (; w + 1 < words_per_group; w += 2) {
            __m512i vw = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(wp[w])), _mm256_set1_epi32(wp[w + 1]), 1);
            __m512 wf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(_mm512_srlv_epi32(vw, v_shifts), v_mask15), v_eight)), v_sc);
            for (int m = 0; m < M; ++m) {
                float* dst = tile.data() + static_cast<size_t>(m) * group_size + w * 8;
                __m512 cur = _mm512_loadu_ps(dst);
                cur = _mm512_fmadd_ps(_mm512_set1_ps(x[static_cast<size_t>(m) * N + n]), wf, cur);
                _mm512_storeu_ps(dst, cur);
            }
        }
        for (; w < words_per_group; ++w) {
            const uint32_t uword = static_cast<uint32_t>(wp[w]);
            float w8[8];
            for (int i = 0; i < 8; ++i) {
                w8[i] = static_cast<float>(static_cast<int>((uword >> (4 * i)) & 0xFu) - 8) * sc;
            }
            for (int m = 0; m < M; ++m) {
                const float xm = x[static_cast<size_t>(m) * N + n];
                float* dst = tile.data() + static_cast<size_t>(m) * group_size + w * 8;
                for (int i = 0; i < 8; ++i) dst[i] += xm * w8[i];
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        std::memcpy(y + static_cast<size_t>(m) * K + k0,
                    tile.data() + static_cast<size_t>(m) * group_size,
                    static_cast<size_t>(group_size) * sizeof(float));
    }
}

#endif /* AURA_V21_X86 */

static void dot_pack_int4_rows_scalar(
    const int32_t* w_row,
    const uint16_t* s_row,
    const float* x_base,
    int bm,
    int K,
    int group_size,
    float out_vals[4])
{
    const int words_per_group = group_size / 8;
    const int n_groups = K / group_size;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < n_groups; ++g) {
        const float sc = bf16_to_f32(s_row[g]);
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int32_t* wp = w_row + g * words_per_group;
        const int base_k = g * group_size;
        for (int w = 0; w < words_per_group; ++w) {
            const uint32_t uword = static_cast<uint32_t>(wp[w]);
            for (int i = 0; i < 8; ++i) {
                const float qf = static_cast<float>(static_cast<int>((uword >> (4 * i)) & 0xFu) - 8);
                const int col = base_k + w * 8 + i;
                for (int r = 0; r < bm; ++r) {
                    gacc[r] += qf * x_base[static_cast<size_t>(r) * K + col];
                }
            }
        }
        for (int r = 0; r < bm; ++r) acc[r] += gacc[r] * sc;
    }
    for (int r = 0; r < bm; ++r) out_vals[r] = acc[r];
}

static void trans_group_scalar(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int g)
{
    const int words_per_group = group_size / 8;
    const int w_stride = K / 8;
    const int s_stride = K / group_size;
    const int k0 = g * group_size;
    std::vector<float> tile(static_cast<size_t>(M) * group_size, 0.0f);
    std::vector<float> w_grp(static_cast<size_t>(group_size));

    for (int n = 0; n < N; ++n) {
        const float sc = bf16_to_f32(w_scale_bf16[static_cast<size_t>(n) * s_stride + g]);
        const int32_t* wp = w_packed + static_cast<size_t>(n) * w_stride + g * words_per_group;
        for (int w = 0; w < words_per_group; ++w) {
            const uint32_t uword = static_cast<uint32_t>(wp[w]);
            for (int i = 0; i < 8; ++i) {
                w_grp[w * 8 + i] = static_cast<float>(static_cast<int>((uword >> (4 * i)) & 0xFu) - 8) * sc;
            }
        }
        for (int m = 0; m < M; ++m) {
            const float xm = x[static_cast<size_t>(m) * N + n];
            if (xm == 0.0f) continue;
            float* dst = tile.data() + static_cast<size_t>(m) * group_size;
            for (int j = 0; j < group_size; ++j) {
                dst[j] += xm * w_grp[j];
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        std::memcpy(y + static_cast<size_t>(m) * K + k0,
                    tile.data() + static_cast<size_t>(m) * group_size,
                    static_cast<size_t>(group_size) * sizeof(float));
    }
}

/* Single-threaded inner GEMM used inside expert-parallel OpenMP regions */
static void gemm_pack_int4_st(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int trans_w,
    int isa)
{
    if (trans_w == 0) {
        const int w_stride = K / 8;
        const int s_stride = K / group_size;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int bm = std::min(4, M - m0);
            const float* x_base = x + static_cast<size_t>(m0) * K;
            for (int n = 0; n < N; ++n) {
                float vals[4];
                const int32_t* w_row = w_packed + static_cast<size_t>(n) * w_stride;
                const uint16_t* s_row = w_scale_bf16 + static_cast<size_t>(n) * s_stride;
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
                if (isa >= AURA_ISA_AVX512F) {
                    dot_pack_int4_rows_avx512(w_row, s_row, x_base, bm, K, group_size, vals);
                } else if (isa >= AURA_ISA_AVX2_FMA) {
                    dot_pack_int4_rows_avx2(w_row, s_row, x_base, bm, K, group_size, vals);
                } else
#endif
                {
                    dot_pack_int4_rows_scalar(w_row, s_row, x_base, bm, K, group_size, vals);
                }
                for (int r = 0; r < bm; ++r) {
                    y[static_cast<size_t>(m0 + r) * N + n] = vals[r];
                }
            }
        }
    } else {
        const int n_groups = K / group_size;
        for (int g = 0; g < n_groups; ++g) {
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
            if (isa >= AURA_ISA_AVX512F) {
                trans_group_avx512(w_packed, w_scale_bf16, x, y, M, N, K, group_size, g);
                continue;
            }
#endif
            trans_group_scalar(w_packed, w_scale_bf16, x, y, M, N, K, group_size, g);
        }
    }
}

struct RoutedPlan {
    std::vector<int> counts;
    std::vector<int> offsets;
    std::vector<int> pair_tok;
    std::vector<int> pair_idx;
    std::vector<float> pair_wt;
    std::vector<int> active_experts;
    int max_count = 0;
};

static int build_routed_plan(
    const int32_t* topk_idx,
    const float* topk_weights,
    int n_tokens,
    int top_k,
    int n_experts,
    RoutedPlan& plan)
{
    const int total_pairs = n_tokens * top_k;
    plan.counts.assign(static_cast<size_t>(n_experts), 0);
    for (int p = 0; p < total_pairs; ++p) {
        const int e = topk_idx[p];
        if (e < 0 || e >= n_experts) return -1;
        plan.counts[e]++;
    }
    plan.offsets.resize(static_cast<size_t>(n_experts) + 1, 0);
    plan.active_experts.clear();
    plan.active_experts.reserve(static_cast<size_t>(std::min(n_experts, total_pairs)));
    plan.max_count = 0;
    for (int e = 0; e < n_experts; ++e) {
        plan.offsets[e + 1] = plan.offsets[e] + plan.counts[e];
        if (plan.counts[e] > 0) {
            plan.active_experts.push_back(e);
            if (plan.counts[e] > plan.max_count) plan.max_count = plan.counts[e];
        }
    }
    std::sort(plan.active_experts.begin(), plan.active_experts.end(),
              [&](int a, int b) { return plan.counts[a] > plan.counts[b]; });

    std::vector<int> cur = plan.offsets;
    plan.pair_tok.resize(static_cast<size_t>(total_pairs));
    plan.pair_idx.resize(static_cast<size_t>(total_pairs));
    plan.pair_wt.resize(static_cast<size_t>(total_pairs));
    for (int t = 0; t < n_tokens; ++t) {
        for (int s = 0; s < top_k; ++s) {
            const int p = t * top_k + s;
            const int e = topk_idx[p];
            const int dst = cur[e]++;
            plan.pair_tok[dst] = t;
            plan.pair_idx[dst] = p;
            plan.pair_wt[dst] = topk_weights[p];
        }
    }
    return 0;
}

} /* anonymous namespace */

extern "C" {

AURA_API int aura_dequant_pack_int4_bf16_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    float* out_f32,
    int rows,
    int cols,
    int group_size)
{
    if (!w_packed || !w_scale_bf16 || !out_f32 ||
        rows <= 0 || cols <= 0 || (cols % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 || (cols % group_size) != 0) {
        return -1;
    }
    const int isa = current_isa();
    const int n_threads = current_threads();
    const int w_stride = cols / 8;
    const int s_stride = cols / group_size;

#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (rows >= 8)
#endif
    for (int r = 0; r < rows; ++r) {
        const int32_t* wr = w_packed + static_cast<size_t>(r) * w_stride;
        const uint16_t* sr = w_scale_bf16 + static_cast<size_t>(r) * s_stride;
        float* dst = out_f32 + static_cast<size_t>(r) * cols;
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
        if (isa >= AURA_ISA_AVX512F) {
            dequant_row_avx512(wr, sr, dst, cols, group_size);
        } else if (isa >= AURA_ISA_AVX2_FMA) {
            dequant_row_avx2(wr, sr, dst, cols, group_size);
        } else
#endif
        {
            dequant_row_scalar(wr, sr, dst, cols, group_size);
        }
    }
    return 0;
}

AURA_API int aura_gemm_pack_int4_bf16_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int trans_w)
{
    if (!w_packed || !w_scale_bf16 || !x || !y ||
        M <= 0 || N <= 0 || K <= 0 || (K % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 || (K % group_size) != 0) {
        return -1;
    }
    const int isa = current_isa();
    const int n_threads = current_threads();

    if (trans_w == 0) {
        const int w_stride = K / 8;
        const int s_stride = K / group_size;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_threads) schedule(static) if (N >= 8)
#endif
        for (int n = 0; n < N; ++n) {
            const int32_t* w_row = w_packed + static_cast<size_t>(n) * w_stride;
            const uint16_t* s_row = w_scale_bf16 + static_cast<size_t>(n) * s_stride;
            for (int m0 = 0; m0 < M; m0 += 4) {
                const int bm = std::min(4, M - m0);
                const float* x_base = x + static_cast<size_t>(m0) * K;
                float vals[4];
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
                if (isa >= AURA_ISA_AVX512F) {
                    dot_pack_int4_rows_avx512(w_row, s_row, x_base, bm, K, group_size, vals);
                } else if (isa >= AURA_ISA_AVX2_FMA) {
                    dot_pack_int4_rows_avx2(w_row, s_row, x_base, bm, K, group_size, vals);
                } else
#endif
                {
                    dot_pack_int4_rows_scalar(w_row, s_row, x_base, bm, K, group_size, vals);
                }
                for (int r = 0; r < bm; ++r) {
                    y[static_cast<size_t>(m0 + r) * N + n] = vals[r];
                }
            }
        }
    } else {
        const int n_groups = K / group_size;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_threads) schedule(static) if (n_groups >= 2)
#endif
        for (int g = 0; g < n_groups; ++g) {
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
            if (isa >= AURA_ISA_AVX512F) {
                trans_group_avx512(w_packed, w_scale_bf16, x, y, M, N, K, group_size, g);
                continue;
            }
#endif
            trans_group_scalar(w_packed, w_scale_bf16, x, y, M, N, K, group_size, g);
        }
    }
    return 0;
}

AURA_API int aura_moe_ling3_int4_grouped_f32(
    const int32_t* gu_packed,
    const uint16_t* gu_scale_bf16,
    const int32_t* down_packed,
    const uint16_t* down_scale_bf16,
    const float* x,
    const int32_t* topk_idx,
    const float* topk_weights,
    float* out,
    int n_tokens,
    int hidden_size,
    int inter_size,
    int n_experts,
    int top_k,
    int group_size,
    float swiglu_limit)
{
    if (!gu_packed || !gu_scale_bf16 || !down_packed || !down_scale_bf16 ||
        !x || !topk_idx || !topk_weights || !out ||
        n_tokens <= 0 || hidden_size <= 0 || inter_size <= 0 ||
        n_experts <= 0 || top_k <= 0 ||
        (hidden_size % 8) != 0 || (inter_size % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 ||
        (hidden_size % group_size) != 0 || (inter_size % group_size) != 0) {
        return -1;
    }

    RoutedPlan plan;
    if (build_routed_plan(topk_idx, topk_weights, n_tokens, top_k, n_experts, plan) != 0) {
        return -1;
    }

    std::memset(out, 0, static_cast<size_t>(n_tokens) * hidden_size * sizeof(float));
    const int n_act = static_cast<int>(plan.active_experts.size());
    if (n_act == 0) return 0;

    const int isa = current_isa();
    const int n_threads = current_threads();
    const bool has_limit = (swiglu_limit > 0.0f);
    const size_t gu_q_exp_stride = static_cast<size_t>(2 * inter_size) * (hidden_size / 8);
    const size_t gu_s_exp_stride = static_cast<size_t>(2 * inter_size) * (hidden_size / group_size);
    const size_t d_q_exp_stride  = static_cast<size_t>(hidden_size) * (inter_size / 8);
    const size_t d_s_exp_stride  = static_cast<size_t>(hidden_size) * (inter_size / group_size);

    auto apply_swiglu = [&](const float* gu_buf, float* act_buf, int cnt) {
        for (int r = 0; r < cnt; ++r) {
            const float* g_ptr = gu_buf + static_cast<size_t>(r) * (2 * inter_size);
            const float* u_ptr = g_ptr + inter_size;
            float* a_ptr = act_buf + static_cast<size_t>(r) * inter_size;
            for (int f = 0; f < inter_size; ++f) {
                const float gv = g_ptr[f];
                float a = gv / (1.0f + std::exp(-gv));
                float u = u_ptr[f];
                if (has_limit) {
                    if (a > swiglu_limit) a = swiglu_limit;
                    if (u > swiglu_limit) u = swiglu_limit;
                    else if (u < -swiglu_limit) u = -swiglu_limit;
                }
                a_ptr[f] = a * u;
            }
        }
    };

    if (n_act == 1 || n_threads == 1) {
        std::vector<float> x_e(static_cast<size_t>(plan.max_count) * hidden_size);
        std::vector<float> gu_e(static_cast<size_t>(plan.max_count) * 2 * inter_size);
        std::vector<float> act_e(static_cast<size_t>(plan.max_count) * inter_size);
        std::vector<float> y_e(static_cast<size_t>(plan.max_count) * hidden_size);

        for (int idx = 0; idx < n_act; ++idx) {
            const int e = plan.active_experts[idx];
            const int cnt = plan.counts[e];
            const int off = plan.offsets[e];
            for (int r = 0; r < cnt; ++r) {
                const int tok = plan.pair_tok[off + r];
                std::memcpy(x_e.data() + static_cast<size_t>(r) * hidden_size,
                            x + static_cast<size_t>(tok) * hidden_size,
                            static_cast<size_t>(hidden_size) * sizeof(float));
            }
            aura_gemm_pack_int4_bf16_f32(
                gu_packed + static_cast<size_t>(e) * gu_q_exp_stride,
                gu_scale_bf16 + static_cast<size_t>(e) * gu_s_exp_stride,
                x_e.data(), gu_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 0);
            apply_swiglu(gu_e.data(), act_e.data(), cnt);
            aura_gemm_pack_int4_bf16_f32(
                down_packed + static_cast<size_t>(e) * d_q_exp_stride,
                down_scale_bf16 + static_cast<size_t>(e) * d_s_exp_stride,
                act_e.data(), y_e.data(), cnt, hidden_size, inter_size, group_size, 0);
            for (int r = 0; r < cnt; ++r) {
                const int tok = plan.pair_tok[off + r];
                const float wt = plan.pair_wt[off + r];
                float* dst = out + static_cast<size_t>(tok) * hidden_size;
                const float* src = y_e.data() + static_cast<size_t>(r) * hidden_size;
                for (int d = 0; d < hidden_size; ++d) dst[d] += wt * src[d];
            }
        }
        return 0;
    }

    const size_t total_out_elems = static_cast<size_t>(n_tokens) * hidden_size;
    const bool use_priv_out = (total_out_elems <= 262144u);
    std::vector<std::vector<float>> all_priv_out;
    if (use_priv_out) {
        all_priv_out.resize(static_cast<size_t>(n_threads));
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        std::vector<float> x_e(static_cast<size_t>(plan.max_count) * hidden_size);
        std::vector<float> gu_e(static_cast<size_t>(plan.max_count) * 2 * inter_size);
        std::vector<float> act_e(static_cast<size_t>(plan.max_count) * inter_size);
        std::vector<float> y_e(static_cast<size_t>(plan.max_count) * hidden_size);
        float* priv_ptr = nullptr;
        if (use_priv_out) {
            all_priv_out[static_cast<size_t>(tid)].assign(total_out_elems, 0.0f);
            priv_ptr = all_priv_out[static_cast<size_t>(tid)].data();
        }

#ifdef _OPENMP
        #pragma omp for schedule(static, 1)
#endif
        for (int idx = 0; idx < n_act; ++idx) {
            const int e = plan.active_experts[idx];
            const int cnt = plan.counts[e];
            const int off = plan.offsets[e];
            for (int r = 0; r < cnt; ++r) {
                const int tok = plan.pair_tok[off + r];
                std::memcpy(x_e.data() + static_cast<size_t>(r) * hidden_size,
                            x + static_cast<size_t>(tok) * hidden_size,
                            static_cast<size_t>(hidden_size) * sizeof(float));
            }
            gemm_pack_int4_st(
                gu_packed + static_cast<size_t>(e) * gu_q_exp_stride,
                gu_scale_bf16 + static_cast<size_t>(e) * gu_s_exp_stride,
                x_e.data(), gu_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 0, isa);
            apply_swiglu(gu_e.data(), act_e.data(), cnt);
            gemm_pack_int4_st(
                down_packed + static_cast<size_t>(e) * d_q_exp_stride,
                down_scale_bf16 + static_cast<size_t>(e) * d_s_exp_stride,
                act_e.data(), y_e.data(), cnt, hidden_size, inter_size, group_size, 0, isa);

            if (use_priv_out) {
                for (int r = 0; r < cnt; ++r) {
                    const int tok = plan.pair_tok[off + r];
                    const float wt = plan.pair_wt[off + r];
                    float* dst = priv_ptr + static_cast<size_t>(tok) * hidden_size;
                    const float* src = y_e.data() + static_cast<size_t>(r) * hidden_size;
                    for (int d = 0; d < hidden_size; ++d) dst[d] += wt * src[d];
                }
            } else {
                for (int r = 0; r < cnt; ++r) {
                    const int tok = plan.pair_tok[off + r];
                    const float wt = plan.pair_wt[off + r];
                    float* dst = out + static_cast<size_t>(tok) * hidden_size;
                    const float* src = y_e.data() + static_cast<size_t>(r) * hidden_size;
                    for (int d = 0; d < hidden_size; ++d) {
                        const float val = wt * src[d];
#ifdef _OPENMP
                        #pragma omp atomic
#endif
                        dst[d] += val;
                    }
                }
            }
        }

    }
    if (use_priv_out) {
        for (int t = 0; t < n_threads; ++t) {
            const auto& pv = all_priv_out[static_cast<size_t>(t)];
            if (pv.empty()) continue;
            for (size_t i = 0; i < total_out_elems; ++i) out[i] += pv[i];
        }
    }
    return 0;
}

AURA_API int aura_moe_ling3_int4_bwd_dx_f32(
    const int32_t* gu_packed,
    const uint16_t* gu_scale_bf16,
    const int32_t* down_packed,
    const uint16_t* down_scale_bf16,
    const float* x,
    const float* d_out,
    const int32_t* topk_idx,
    const float* topk_weights,
    float* out_dx,
    float* out_dwts,
    int n_tokens,
    int hidden_size,
    int inter_size,
    int n_experts,
    int top_k,
    int group_size,
    float swiglu_limit)
{
    if (!gu_packed || !gu_scale_bf16 || !down_packed || !down_scale_bf16 ||
        !x || !d_out || !topk_idx || !topk_weights || !out_dx ||
        n_tokens <= 0 || hidden_size <= 0 || inter_size <= 0 ||
        n_experts <= 0 || top_k <= 0 ||
        (hidden_size % 8) != 0 || (inter_size % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 ||
        (hidden_size % group_size) != 0 || (inter_size % group_size) != 0) {
        return -1;
    }

    RoutedPlan plan;
    if (build_routed_plan(topk_idx, topk_weights, n_tokens, top_k, n_experts, plan) != 0) {
        return -1;
    }

    std::memset(out_dx, 0, static_cast<size_t>(n_tokens) * hidden_size * sizeof(float));
    if (out_dwts) {
        std::memset(out_dwts, 0, static_cast<size_t>(n_tokens) * top_k * sizeof(float));
    }
    const int n_act = static_cast<int>(plan.active_experts.size());
    if (n_act == 0) return 0;

    const int isa = current_isa();
    const int n_threads = current_threads();
    const bool has_limit = (swiglu_limit > 0.0f);
    const size_t gu_q_exp_stride = static_cast<size_t>(2 * inter_size) * (hidden_size / 8);
    const size_t gu_s_exp_stride = static_cast<size_t>(2 * inter_size) * (hidden_size / group_size);
    const size_t d_q_exp_stride  = static_cast<size_t>(hidden_size) * (inter_size / 8);
    const size_t d_s_exp_stride  = static_cast<size_t>(hidden_size) * (inter_size / group_size);

    /* Computes d_gu [cnt, 2*F] and optional dwts per pair using <d_out, act @ W_down^T> == <d_out @ W_down, act> */
    auto swiglu_bwd = [&](const float* gu_buf, const float* v_buf, float* d_gu_buf, int off, int cnt) {
        for (int r = 0; r < cnt; ++r) {
            const float wt = plan.pair_wt[off + r];
            const int pidx = plan.pair_idx[off + r];
            const float* g_ptr = gu_buf + static_cast<size_t>(r) * (2 * inter_size);
            const float* u_ptr = g_ptr + inter_size;
            const float* v_ptr = v_buf + static_cast<size_t>(r) * inter_size;
            float* dg_ptr = d_gu_buf + static_cast<size_t>(r) * (2 * inter_size);
            float* du_ptr = dg_ptr + inter_size;
            double dw_sum = 0.0;
            for (int f = 0; f < inter_size; ++f) {
                const float gv = g_ptr[f];
                const float uv = u_ptr[f];
                const float sig = 1.0f / (1.0f + std::exp(-gv));
                const float silu_g = gv * sig;
                const float dsilu = sig * (1.0f + gv * (1.0f - sig));
                float a = silu_g;
                float da_dg = dsilu;
                float u_cl = uv;
                float du_du = 1.0f;
                if (has_limit) {
                    if (silu_g > swiglu_limit) {
                        a = swiglu_limit;
                        da_dg = 0.0f;
                    }
                    if (uv > swiglu_limit) {
                        u_cl = swiglu_limit;
                        du_du = 0.0f;
                    } else if (uv < -swiglu_limit) {
                        u_cl = -swiglu_limit;
                        du_du = 0.0f;
                    }
                }
                const float act = a * u_cl;
                const float vf = v_ptr[f];
                dw_sum += static_cast<double>(act) * static_cast<double>(vf);
                const float d_act = wt * vf;
                dg_ptr[f] = d_act * u_cl * da_dg;
                du_ptr[f] = d_act * a * du_du;
            }
            if (out_dwts) {
                out_dwts[pidx] = static_cast<float>(dw_sum);
            }
        }
    };

    const size_t total_dx_elems = static_cast<size_t>(n_tokens) * hidden_size;
    const bool use_priv_dx = (total_dx_elems <= 262144u);
    std::vector<std::vector<float>> all_priv_dx;
    if (use_priv_dx) {
        all_priv_dx.resize(static_cast<size_t>(n_threads));
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads) if (n_act > 1 && n_threads > 1)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        std::vector<float> x_e(static_cast<size_t>(plan.max_count) * hidden_size);
        std::vector<float> dy_e(static_cast<size_t>(plan.max_count) * hidden_size);
        std::vector<float> gu_e(static_cast<size_t>(plan.max_count) * 2 * inter_size);
        std::vector<float> v_e(static_cast<size_t>(plan.max_count) * inter_size);
        std::vector<float> d_gu_e(static_cast<size_t>(plan.max_count) * 2 * inter_size);
        std::vector<float> dx_e(static_cast<size_t>(plan.max_count) * hidden_size);
        float* priv_dx_ptr = nullptr;
        if (use_priv_dx) {
            all_priv_dx[static_cast<size_t>(tid)].assign(total_dx_elems, 0.0f);
            priv_dx_ptr = all_priv_dx[static_cast<size_t>(tid)].data();
        }

#ifdef _OPENMP
        #pragma omp for schedule(static, 1)
#endif
        for (int idx = 0; idx < n_act; ++idx) {
            const int e = plan.active_experts[idx];
            const int cnt = plan.counts[e];
            const int off = plan.offsets[e];
            for (int r = 0; r < cnt; ++r) {
                const int tok = plan.pair_tok[off + r];
                std::memcpy(x_e.data() + static_cast<size_t>(r) * hidden_size,
                            x + static_cast<size_t>(tok) * hidden_size,
                            static_cast<size_t>(hidden_size) * sizeof(float));
                std::memcpy(dy_e.data() + static_cast<size_t>(r) * hidden_size,
                            d_out + static_cast<size_t>(tok) * hidden_size,
                            static_cast<size_t>(hidden_size) * sizeof(float));
            }

            if (n_act == 1 && n_threads > 1) {
                aura_gemm_pack_int4_bf16_f32(
                    gu_packed + static_cast<size_t>(e) * gu_q_exp_stride,
                    gu_scale_bf16 + static_cast<size_t>(e) * gu_s_exp_stride,
                    x_e.data(), gu_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 0);
                aura_gemm_pack_int4_bf16_f32(
                    down_packed + static_cast<size_t>(e) * d_q_exp_stride,
                    down_scale_bf16 + static_cast<size_t>(e) * d_s_exp_stride,
                    dy_e.data(), v_e.data(), cnt, hidden_size, inter_size, group_size, 1);
                swiglu_bwd(gu_e.data(), v_e.data(), d_gu_e.data(), off, cnt);
                aura_gemm_pack_int4_bf16_f32(
                    gu_packed + static_cast<size_t>(e) * gu_q_exp_stride,
                    gu_scale_bf16 + static_cast<size_t>(e) * gu_s_exp_stride,
                    d_gu_e.data(), dx_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 1);
            } else {
                gemm_pack_int4_st(
                    gu_packed + static_cast<size_t>(e) * gu_q_exp_stride,
                    gu_scale_bf16 + static_cast<size_t>(e) * gu_s_exp_stride,
                    x_e.data(), gu_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 0, isa);
                gemm_pack_int4_st(
                    down_packed + static_cast<size_t>(e) * d_q_exp_stride,
                    down_scale_bf16 + static_cast<size_t>(e) * d_s_exp_stride,
                    dy_e.data(), v_e.data(), cnt, hidden_size, inter_size, group_size, 1, isa);
                swiglu_bwd(gu_e.data(), v_e.data(), d_gu_e.data(), off, cnt);
                gemm_pack_int4_st(
                    gu_packed + static_cast<size_t>(e) * gu_q_exp_stride,
                    gu_scale_bf16 + static_cast<size_t>(e) * gu_s_exp_stride,
                    d_gu_e.data(), dx_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 1, isa);
            }

            if (use_priv_dx) {
                for (int r = 0; r < cnt; ++r) {
                    const int tok = plan.pair_tok[off + r];
                    float* dst = priv_dx_ptr + static_cast<size_t>(tok) * hidden_size;
                    const float* src = dx_e.data() + static_cast<size_t>(r) * hidden_size;
                    for (int d = 0; d < hidden_size; ++d) dst[d] += src[d];
                }
            } else {
                for (int r = 0; r < cnt; ++r) {
                    const int tok = plan.pair_tok[off + r];
                    float* dst = out_dx + static_cast<size_t>(tok) * hidden_size;
                    const float* src = dx_e.data() + static_cast<size_t>(r) * hidden_size;
                    for (int d = 0; d < hidden_size; ++d) {
                        const float val = src[d];
#ifdef _OPENMP
                        #pragma omp atomic
#endif
                        dst[d] += val;
                    }
                }
            }
        }

    }
    if (use_priv_dx) {
        for (int t = 0; t < n_threads; ++t) {
            const auto& pv = all_priv_dx[static_cast<size_t>(t)];
            if (pv.empty()) continue;
            for (size_t i = 0; i < total_dx_elems; ++i) out_dx[i] += pv[i];
        }
    }
    return 0;
}

#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,fma")))
static void adamw_chunk_avx512(
    float* p, const float* g, float* m, float* v, size_t len,
    float b1, float b2, float one_m_b1, float one_m_b2,
    float decay, int has_wd, float neg_lr_inv_c1, float inv_c2, float eps, float grad_scale)
{
    const __m512 vb1 = _mm512_set1_ps(b1);
    const __m512 vb2 = _mm512_set1_ps(b2);
    const __m512 v1b1 = _mm512_set1_ps(one_m_b1);
    const __m512 v1b2 = _mm512_set1_ps(one_m_b2);
    const __m512 vdec = _mm512_set1_ps(decay);
    const __m512 vnlr = _mm512_set1_ps(neg_lr_inv_c1);
    const __m512 vic2 = _mm512_set1_ps(inv_c2);
    const __m512 veps = _mm512_set1_ps(eps);
    const __m512 vgsc = _mm512_set1_ps(grad_scale);

    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        __m512 vg = _mm512_mul_ps(_mm512_loadu_ps(g + i), vgsc);
        __m512 vm = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(m + i), _mm512_mul_ps(v1b1, vg));
        __m512 vv = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(v + i), _mm512_mul_ps(v1b2, _mm512_mul_ps(vg, vg)));
        _mm512_storeu_ps(m + i, vm);
        _mm512_storeu_ps(v + i, vv);
        __m512 vp = _mm512_loadu_ps(p + i);
        if (has_wd) vp = _mm512_mul_ps(vp, vdec);
        __m512 denom = _mm512_add_ps(_mm512_sqrt_ps(_mm512_mul_ps(vv, vic2)), veps);
        vp = _mm512_add_ps(vp, _mm512_div_ps(_mm512_mul_ps(vnlr, vm), denom));
        _mm512_storeu_ps(p + i, vp);
    }
    for (; i < len; ++i) {
        const float gi = g[i] * grad_scale;
        const float mi = b1 * m[i] + one_m_b1 * gi;
        const float vi = b2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float pi = has_wd ? (p[i] * decay) : p[i];
        p[i] = pi + (neg_lr_inv_c1 * mi) / (std::sqrt(vi * inv_c2) + eps);
    }
}
#endif

AURA_API int aura_opt_adamw_step_f32(
    float* param,
    const float* grad,
    float* exp_avg,
    float* exp_avg_sq,
    size_t count,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step,
    float grad_scale)
{
    if (!param || !grad || !exp_avg || !exp_avg_sq || count == 0 || step <= 0) {
        return -1;
    }
    const double c1_d = 1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(step));
    const double c2_d = 1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(step));
    if (c1_d <= 0.0 || c2_d <= 0.0) return -1;

    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float decay = 1.0f - lr * weight_decay;
    const int has_wd = (weight_decay != 0.0f) ? 1 : 0;
    const float neg_lr_inv_c1 = static_cast<float>(-static_cast<double>(lr) / c1_d);
    const float inv_c2 = static_cast<float>(1.0 / c2_d);
    const int isa = current_isa();
    const int n_threads = current_threads();

    if (count < 16384 || n_threads <= 1) {
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
        if (isa >= AURA_ISA_AVX512F) {
            adamw_chunk_avx512(param, grad, exp_avg, exp_avg_sq, count,
                               beta1, beta2, one_m_b1, one_m_b2,
                               decay, has_wd, neg_lr_inv_c1, inv_c2, eps, grad_scale);
            return 0;
        }
#endif
        for (size_t i = 0; i < count; ++i) {
            const float gi = grad[i] * grad_scale;
            const float mi = beta1 * exp_avg[i] + one_m_b1 * gi;
            const float vi = beta2 * exp_avg_sq[i] + one_m_b2 * gi * gi;
            exp_avg[i] = mi;
            exp_avg_sq[i] = vi;
            float pi = has_wd ? (param[i] * decay) : param[i];
            param[i] = pi + (neg_lr_inv_c1 * mi) / (std::sqrt(vi * inv_c2) + eps);
        }
        return 0;
    }

    const size_t chunk = (count + static_cast<size_t>(n_threads) - 1) / static_cast<size_t>(n_threads);
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(static)
#endif
    for (int t = 0; t < n_threads; ++t) {
        const size_t s = static_cast<size_t>(t) * chunk;
        if (s >= count) continue;
        const size_t len = std::min(chunk, count - s);
#if defined(AURA_V21_X86) && (defined(__GNUC__) || defined(__clang__))
        if (isa >= AURA_ISA_AVX512F) {
            adamw_chunk_avx512(param + s, grad + s, exp_avg + s, exp_avg_sq + s, len,
                               beta1, beta2, one_m_b1, one_m_b2,
                               decay, has_wd, neg_lr_inv_c1, inv_c2, eps, grad_scale);
            continue;
        }
#endif
        for (size_t i = s; i < s + len; ++i) {
            const float gi = grad[i] * grad_scale;
            const float mi = beta1 * exp_avg[i] + one_m_b1 * gi;
            const float vi = beta2 * exp_avg_sq[i] + one_m_b2 * gi * gi;
            exp_avg[i] = mi;
            exp_avg_sq[i] = vi;
            float pi = has_wd ? (param[i] * decay) : param[i];
            param[i] = pi + (neg_lr_inv_c1 * mi) / (std::sqrt(vi * inv_c2) + eps);
        }
    }
    return 0;
}

} /* extern "C" */
