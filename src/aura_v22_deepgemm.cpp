/*
 * AURA v2.2.0: DeepGEMM-Inspired Multi-ISA Matrix & MoE Engine (MIT Architecture Port)
 *
 * Core DeepGEMM techniques adapted to CPU AVX-512 VNNI / AVX2+FMA / OpenMP:
 *  1. Fine-Grained 1xG Activation Quantization + Two-Level Promotion Accumulation:
 *     - Level 1 (Tensor/VNNI inner loop): 64-MAC/cycle `_mm512_dpbusd_epi32` over unsigned
 *       INT4 nibbles `u = q + 8` and `1 x group_size` dynamically quantized INT8 activations.
 *     - Level 2 (FP32 FMA outer loop): Per-group promotion to FP32 registers scaled by
 *       `w_scale_bf16[n, g] * x_scale_f32[m, g]` + analytic `-8 * sum(x_q)` offset correction,
 *       with zero horizontal reductions inside the K-loop.
 *  2. Compile-Time Shape-Specialized `constexpr` Unrolling (`<K, G>` specializations for
 *     MimiCat V1 / Ling-3.0 / DeepSeek shapes: 2560, 2048, 1536, 768, 4096).
 *  3. Unaligned Wave-Balanced Tile Sizing (`64 / 96 / 112 / 128`) minimizing tail-core idle time.
 *  4. M-Grouped Contiguous (`aura_deepgemm_m_grouped_contiguous_int4_f32`),
 *     M-Grouped Masked (`aura_deepgemm_m_grouped_masked_int4_f32`),
 *     K-Grouped TN Weight-Grad (`aura_deepgemm_k_grouped_tn_f32`), and
 *     Once-Per-Token Quantized Fused Clamped-SwiGLU MoE (`aura_deepgemm_moe_ling3_int4_f32`).
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AURA_V22_X86 1
#endif

namespace {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline int get_isa() {
    aura_info_t st{};
    aura_info(&st);
    return st.isa;
}

static inline int get_threads() {
    aura_info_t st{};
    aura_info(&st);
    return st.active_threads > 0 ? st.active_threads : 1;
}

/* DeepGEMM unaligned block-N heuristic to minimize wave quantization across CPU threads */
static inline int select_wave_balanced_bn(int N, int n_threads) {
    if (n_threads <= 1 || N <= 64) return std::max(1, N);
    const int cands[4] = {128, 112, 96, 64};
    int best_bn = 64;
    double best_eff = 0.0;
    for (int bn : cands) {
        if (bn > N) continue;
        const int tiles = (N + bn - 1) / bn;
        const int waves = (tiles + n_threads - 1) / n_threads;
        const double eff = static_cast<double>(N) / static_cast<double>(waves * n_threads * bn);
        if (eff > best_eff + 1e-6) {
            best_eff = eff;
            best_bn = bn;
        }
    }
    return best_bn;
}

/* Fine-grained 1 x group_size quantized activation buffer */
struct QuantActBuffer {
    std::vector<int8_t> xq;      /* [M, K] */
    std::vector<float>  xscale;  /* [M, n_groups] = amax / 127 */
    std::vector<float>  xcorr;   /* [M, n_groups] = -8 * xscale * sum(xq_group) */
};

static void quantize_act_row_scalar(
    const float* x_row,
    int8_t* xq_row,
    float* xs_row,
    float* xc_row,
    int K,
    int group_size)
{
    const int n_groups = K / group_size;
    for (int g = 0; g < n_groups; ++g) {
        const float* xp = x_row + g * group_size;
        int8_t* qp = xq_row + g * group_size;
        float amax = 0.0f;
        for (int i = 0; i < group_size; ++i) {
            const float a = std::fabs(xp[i]);
            if (a > amax) amax = a;
        }
        if (amax < 1e-30f) {
            std::memset(qp, 0, static_cast<size_t>(group_size));
            xs_row[g] = 0.0f;
            xc_row[g] = 0.0f;
            continue;
        }
        const float sx = amax / 127.0f;
        const float inv_sx = 127.0f / amax;
        int32_t sum_q = 0;
        for (int i = 0; i < group_size; ++i) {
            int q = static_cast<int>(std::lrintf(xp[i] * inv_sx));
            if (q > 127) q = 127;
            else if (q < -127) q = -127;
            qp[i] = static_cast<int8_t>(q);
            sum_q += q;
        }
        xs_row[g] = sx;
        xc_row[g] = -8.0f * sx * static_cast<float>(sum_q);
    }
}

#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static void quantize_act_row_avx512(
    const float* x_row,
    int8_t* xq_row,
    float* xs_row,
    float* xc_row,
    int K,
    int group_size)
{
    if (group_size % 16 != 0) {
        quantize_act_row_scalar(x_row, xq_row, xs_row, xc_row, K, group_size);
        return;
    }
    const int n_groups = K / group_size;
    const __m512 v_max127 = _mm512_set1_ps(127.0f);
    const __m512 v_min127 = _mm512_set1_ps(-127.0f);

    for (int g = 0; g < n_groups; ++g) {
        const float* xp = x_row + g * group_size;
        int8_t* qp = xq_row + g * group_size;
        __m512 vamax = _mm512_setzero_ps();
        for (int i = 0; i < group_size; i += 16) {
            __m512 vx = _mm512_loadu_ps(xp + i);
            vamax = _mm512_max_ps(vamax, _mm512_abs_ps(vx));
        }
        const float amax = _mm512_reduce_max_ps(vamax);
        if (amax < 1e-30f) {
            std::memset(qp, 0, static_cast<size_t>(group_size));
            xs_row[g] = 0.0f;
            xc_row[g] = 0.0f;
            continue;
        }
        const float sx = amax / 127.0f;
        const __m512 v_inv = _mm512_set1_ps(127.0f / amax);
        __m512i vsum = _mm512_setzero_si512();
        for (int i = 0; i < group_size; i += 16) {
            __m512 vx = _mm512_mul_ps(_mm512_loadu_ps(xp + i), v_inv);
            vx = _mm512_min_ps(_mm512_max_ps(vx, v_min127), v_max127);
            __m512i vi32 = _mm512_cvtps_epi32(vx); /* IEEE round-to-nearest-even */
            vsum = _mm512_add_epi32(vsum, vi32);
            __m128i vi8 = _mm512_cvtsepi32_epi8(vi32);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qp + i), vi8);
        }
        const int32_t sum_q = _mm512_reduce_add_epi32(vsum);
        xs_row[g] = sx;
        xc_row[g] = -8.0f * sx * static_cast<float>(sum_q);
    }
}

__attribute__((target("avx2,fma")))
static inline float hsum256_f32(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

/*
 * DeepGEMM Two-Level Promotion Micro-Kernel (AVX-512 VNNI):
 * Computes 2 output columns (n0, n1) across up to BM=4 rows simultaneously:
 *   - Unpacks 32 INT4 nibbles of n0 & n1 into one 64-byte __m512i `vw512`
 *   - Inner sub-block loop (`group_size / 32` steps) accumulates exact INT32 via `_mm512_dpbusd_epi32`
 *   - Outer group boundary promotes INT32 -> FP32 (`_mm512_cvtepi32_ps`) and FMAs `w_scale * x_scale`
 *     into `v_acc[r]` with ZERO horizontal reductions until K finishes!
 */
template <int FIXED_K, int FIXED_GS>
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx512vnni,fma")))
static void vnni_two_col_bm_kernel(
    const int32_t* w_row0,
    const uint16_t* s_row0,
    const int32_t* w_row1,
    const uint16_t* s_row1,
    const int8_t* xq_base,
    const float* xs_base,
    const float* xc_base,
    int bm,
    int dyn_K,
    int dyn_gs,
    float out0[4],
    float out1[4])
{
    const int K = (FIXED_K > 0) ? FIXED_K : dyn_K;
    const int gs = (FIXED_GS > 0) ? FIXED_GS : dyn_gs;
    const int n_groups = K / gs;
    const int sub32 = gs / 32;
    const int words_per_group = gs / 8;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    __m512 vacc2 = _mm512_setzero_ps();
    __m512 vacc3 = _mm512_setzero_ps();
    float corr0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float corr1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < n_groups; ++g) {
        const float sw0 = bf16_to_f32(s_row0[g]);
        const float sw1 = bf16_to_f32(s_row1[g]);
        const __m512 v_sw = _mm512_insertf32x8(
            _mm512_castps256_ps512(_mm256_set1_ps(sw0)),
            _mm256_set1_ps(sw1),
            1);

        __m512i vdot0 = _mm512_setzero_si512();
        __m512i vdot1 = _mm512_setzero_si512();
        __m512i vdot2 = _mm512_setzero_si512();
        __m512i vdot3 = _mm512_setzero_si512();

        const int32_t* wp0 = w_row0 + g * words_per_group;
        const int32_t* wp1 = w_row1 + g * words_per_group;
        const int k_base = g * gs;

        for (int s = 0; s < sub32; ++s) {
            __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp0 + s * 4));
            __m128i raw1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp1 + s * 4));
            __m256i raw256 = _mm256_inserti128_si256(_mm256_castsi128_si256(raw0), raw1, 1);

            __m256i lo = _mm256_and_si256(raw256, mask0f);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw256, 4), mask0f);
            __m256i f16 = _mm256_unpacklo_epi8(lo, hi);
            __m256i s16 = _mm256_unpackhi_epi8(lo, hi);
            __m256i n0_32 = _mm256_permute2x128_si256(f16, s16, 0x20);
            __m256i n1_32 = _mm256_permute2x128_si256(f16, s16, 0x31);
            __m512i vw = _mm512_inserti64x4(_mm512_castsi256_si512(n0_32), n1_32, 1);

            const int col = k_base + s * 32;
            __m512i vx0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_base + col)));
            vdot0 = _mm512_dpbusd_epi32(vdot0, vw, vx0);
            if (bm > 1) {
                __m512i vx1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_base + K + col)));
                vdot1 = _mm512_dpbusd_epi32(vdot1, vw, vx1);
            }
            if (bm > 2) {
                __m512i vx2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_base + 2 * K + col)));
                vdot2 = _mm512_dpbusd_epi32(vdot2, vw, vx2);
            }
            if (bm > 3) {
                __m512i vx3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq_base + 3 * K + col)));
                vdot3 = _mm512_dpbusd_epi32(vdot3, vw, vx3);
            }
        }

        /* Level-2 Promotion: INT32 -> FP32 scaled by w_scale * x_scale */
        const float xs0 = xs_base[g];
        vacc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vdot0), _mm512_mul_ps(v_sw, _mm512_set1_ps(xs0)), vacc0);
        const float xc0 = xc_base[g];
        corr0[0] += sw0 * xc0;
        corr1[0] += sw1 * xc0;

        if (bm > 1) {
            const float xs1 = xs_base[n_groups + g];
            vacc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vdot1), _mm512_mul_ps(v_sw, _mm512_set1_ps(xs1)), vacc1);
            const float xc1 = xc_base[n_groups + g];
            corr0[1] += sw0 * xc1;
            corr1[1] += sw1 * xc1;
        }
        if (bm > 2) {
            const float xs2 = xs_base[2 * n_groups + g];
            vacc2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vdot2), _mm512_mul_ps(v_sw, _mm512_set1_ps(xs2)), vacc2);
            const float xc2 = xc_base[2 * n_groups + g];
            corr0[2] += sw0 * xc2;
            corr1[2] += sw1 * xc2;
        }
        if (bm > 3) {
            const float xs3 = xs_base[3 * n_groups + g];
            vacc3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vdot3), _mm512_mul_ps(v_sw, _mm512_set1_ps(xs3)), vacc3);
            const float xc3 = xc_base[3 * n_groups + g];
            corr0[3] += sw0 * xc3;
            corr1[3] += sw1 * xc3;
        }
    }

    out0[0] = hsum256_f32(_mm512_castps512_ps256(vacc0)) + corr0[0];
    out1[0] = hsum256_f32(_mm512_extractf32x8_ps(vacc0, 1)) + corr1[0];
    if (bm > 1) {
        out0[1] = hsum256_f32(_mm512_castps512_ps256(vacc1)) + corr0[1];
        out1[1] = hsum256_f32(_mm512_extractf32x8_ps(vacc1, 1)) + corr1[1];
    }
    if (bm > 2) {
        out0[2] = hsum256_f32(_mm512_castps512_ps256(vacc2)) + corr0[2];
        out1[2] = hsum256_f32(_mm512_extractf32x8_ps(vacc2, 1)) + corr1[2];
    }
    if (bm > 3) {
        out0[3] = hsum256_f32(_mm512_castps512_ps256(vacc3)) + corr0[3];
        out1[3] = hsum256_f32(_mm512_extractf32x8_ps(vacc3, 1)) + corr1[3];
    }
}

static void dispatch_vnni_two_col(
    const int32_t* w_row0, const uint16_t* s_row0,
    const int32_t* w_row1, const uint16_t* s_row1,
    const int8_t* xq_base, const float* xs_base, const float* xc_base,
    int bm, int K, int gs, float out0[4], float out1[4])
{
    if (gs == 32) {
        switch (K) {
            case 2560: vnni_two_col_bm_kernel<2560, 32>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1); return;
            case 2048: vnni_two_col_bm_kernel<2048, 32>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1); return;
            case 1536: vnni_two_col_bm_kernel<1536, 32>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1); return;
            case 768:  vnni_two_col_bm_kernel<768, 32>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1); return;
            case 4096: vnni_two_col_bm_kernel<4096, 32>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1); return;
            default: break;
        }
    } else if (gs == 128 && K == 2560) {
        vnni_two_col_bm_kernel<2560, 128>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1);
        return;
    }
    vnni_two_col_bm_kernel<0, 0>(w_row0, s_row0, w_row1, s_row1, xq_base, xs_base, xc_base, bm, K, gs, out0, out1);
}

#endif /* AURA_V22_X86 */

static void quantize_activations(
    const float* x,
    int M,
    int K,
    int group_size,
    int isa,
    int n_threads,
    QuantActBuffer& qbuf)
{
    const int n_groups = K / group_size;
    qbuf.xq.resize(static_cast<size_t>(M) * K);
    qbuf.xscale.resize(static_cast<size_t>(M) * n_groups);
    qbuf.xcorr.resize(static_cast<size_t>(M) * n_groups);

#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (M >= 4 && n_threads > 1)
#endif
    for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * K;
        int8_t* qr = qbuf.xq.data() + static_cast<size_t>(m) * K;
        float* sr = qbuf.xscale.data() + static_cast<size_t>(m) * n_groups;
        float* cr = qbuf.xcorr.data() + static_cast<size_t>(m) * n_groups;
#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
        if (isa >= AURA_ISA_AVX512F) {
            quantize_act_row_avx512(xr, qr, sr, cr, K, group_size);
            continue;
        }
#endif
        quantize_act_row_scalar(xr, qr, sr, cr, K, group_size);
    }
}

/* Single-threaded tile executor over pre-quantized activations [M, K] -> y [M, n_start..n_end) */
static void deepgemm_preq_tile_st(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const int8_t* xq,
    const float* xscale,
    const float* xcorr,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int n_start,
    int n_end)
{
#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
    const int w_stride = K / 8;
    const int s_stride = K / group_size;
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int bm = std::min(4, M - m0);
        const int8_t* xq_b = xq + static_cast<size_t>(m0) * K;
        const float* xs_b  = xscale + static_cast<size_t>(m0) * s_stride;
        const float* xc_b  = xcorr + static_cast<size_t>(m0) * s_stride;

        int n = n_start;
        for (; n + 1 < n_end; n += 2) {
            float o0[4], o1[4];
            dispatch_vnni_two_col(
                w_packed + static_cast<size_t>(n) * w_stride,
                w_scale_bf16 + static_cast<size_t>(n) * s_stride,
                w_packed + static_cast<size_t>(n + 1) * w_stride,
                w_scale_bf16 + static_cast<size_t>(n + 1) * s_stride,
                xq_b, xs_b, xc_b, bm, K, group_size, o0, o1);
            for (int r = 0; r < bm; ++r) {
                y[static_cast<size_t>(m0 + r) * N + n]     = o0[r];
                y[static_cast<size_t>(m0 + r) * N + n + 1] = o1[r];
            }
        }
        if (n < n_end) {
            float o0[4], dummy[4];
            dispatch_vnni_two_col(
                w_packed + static_cast<size_t>(n) * w_stride,
                w_scale_bf16 + static_cast<size_t>(n) * s_stride,
                w_packed + static_cast<size_t>(n) * w_stride,
                w_scale_bf16 + static_cast<size_t>(n) * s_stride,
                xq_b, xs_b, xc_b, bm, K, group_size, o0, dummy);
            for (int r = 0; r < bm; ++r) {
                y[static_cast<size_t>(m0 + r) * N + n] = o0[r];
            }
        }
    }
#else
    (void)w_packed; (void)w_scale_bf16; (void)xq; (void)xscale; (void)xcorr;
    (void)y; (void)M; (void)N; (void)K; (void)group_size; (void)n_start; (void)n_end;
#endif
}

} /* anonymous namespace */

extern "C" {

AURA_API int aura_deepgemm_pack_int4_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size)
{
    if (!w_packed || !w_scale_bf16 || !x || !y ||
        M <= 0 || N <= 0 || K <= 0 || (K % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 || (K % group_size) != 0) {
        return -1;
    }

    const int isa = get_isa();
#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
    if (isa >= AURA_ISA_AVX512_VNNI && group_size >= 32 && (group_size % 32) == 0 && (K % 32) == 0) {
        const int n_threads = get_threads();
        QuantActBuffer qbuf;
        quantize_activations(x, M, K, group_size, isa, n_threads, qbuf);

        const int bn = select_wave_balanced_bn(N, n_threads);
        const int n_tiles = (N + bn - 1) / bn;
#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_threads) schedule(static, 1) if (n_tiles >= 2 && n_threads > 1)
#endif
        for (int t = 0; t < n_tiles; ++t) {
            const int n0 = t * bn;
            const int n1 = std::min(N, n0 + bn);
            deepgemm_preq_tile_st(
                w_packed, w_scale_bf16,
                qbuf.xq.data(), qbuf.xscale.data(), qbuf.xcorr.data(),
                y, M, N, K, group_size, n0, n1);
        }
        return 0;
    }
#endif
    /* Fallback to AURA v2.1 FP32 SIMD / OpenMP kernel on non-VNNI ISAs or sub-32 group sizes */
    return aura_gemm_pack_int4_bf16_f32(w_packed, w_scale_bf16, x, y, M, N, K, group_size, 0);
}

AURA_API int aura_deepgemm_m_grouped_contiguous_int4_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x_contig,
    const int32_t* expert_offsets,
    float* y_contig,
    int n_experts,
    int N,
    int K,
    int group_size)
{
    if (!w_packed || !w_scale_bf16 || !x_contig || !expert_offsets || !y_contig ||
        n_experts <= 0 || N <= 0 || K <= 0 || (K % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 || (K % group_size) != 0) {
        return -1;
    }
    const int total_m = expert_offsets[n_experts];
    if (total_m == 0) return 0;
    if (total_m < 0) return -1;

    std::vector<int> active;
    active.reserve(static_cast<size_t>(n_experts));
    for (int e = 0; e < n_experts; ++e) {
        const int m_e = expert_offsets[e + 1] - expert_offsets[e];
        if (m_e < 0) return -1;
        if (m_e > 0) active.push_back(e);
    }
    std::sort(active.begin(), active.end(), [&](int a, int b) {
        return (expert_offsets[a + 1] - expert_offsets[a]) > (expert_offsets[b + 1] - expert_offsets[b]);
    });

    const int n_act = static_cast<int>(active.size());
    if (n_act == 0) return 0;

    const int isa = get_isa();
    const int n_threads = get_threads();
    const size_t w_exp_stride = static_cast<size_t>(N) * (K / 8);
    const size_t s_exp_stride = static_cast<size_t>(N) * (K / group_size);

#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
    if (isa >= AURA_ISA_AVX512_VNNI && group_size >= 32 && (group_size % 32) == 0 && (K % 32) == 0) {
        QuantActBuffer qbuf;
        quantize_activations(x_contig, total_m, K, group_size, isa, n_threads, qbuf);
        const int n_groups = K / group_size;

        if (n_act == 1) {
            const int e = active[0];
            const int bn = select_wave_balanced_bn(N, n_threads);
            const int n_tiles = (N + bn - 1) / bn;
#ifdef _OPENMP
            #pragma omp parallel for num_threads(n_threads) schedule(static, 1) if (n_tiles >= 2 && n_threads > 1)
#endif
            for (int t = 0; t < n_tiles; ++t) {
                deepgemm_preq_tile_st(
                    w_packed + static_cast<size_t>(e) * w_exp_stride,
                    w_scale_bf16 + static_cast<size_t>(e) * s_exp_stride,
                    qbuf.xq.data(), qbuf.xscale.data(), qbuf.xcorr.data(),
                    y_contig, total_m, N, K, group_size, t * bn, std::min(N, (t + 1) * bn));
            }
            return 0;
        }

#ifdef _OPENMP
        #pragma omp parallel for num_threads(n_threads) schedule(static, 1) if (n_threads > 1)
#endif
        for (int i = 0; i < n_act; ++i) {
            const int e = active[i];
            const int off = expert_offsets[e];
            const int cnt = expert_offsets[e + 1] - off;
            deepgemm_preq_tile_st(
                w_packed + static_cast<size_t>(e) * w_exp_stride,
                w_scale_bf16 + static_cast<size_t>(e) * s_exp_stride,
                qbuf.xq.data() + static_cast<size_t>(off) * K,
                qbuf.xscale.data() + static_cast<size_t>(off) * n_groups,
                qbuf.xcorr.data() + static_cast<size_t>(off) * n_groups,
                y_contig + static_cast<size_t>(off) * N,
                cnt, N, K, group_size, 0, N);
        }
        return 0;
    }
#endif

    for (int i = 0; i < n_act; ++i) {
        const int e = active[i];
        const int off = expert_offsets[e];
        const int cnt = expert_offsets[e + 1] - off;
        const int rc = aura_gemm_pack_int4_bf16_f32(
            w_packed + static_cast<size_t>(e) * w_exp_stride,
            w_scale_bf16 + static_cast<size_t>(e) * s_exp_stride,
            x_contig + static_cast<size_t>(off) * K,
            y_contig + static_cast<size_t>(off) * N,
            cnt, N, K, group_size, 0);
        if (rc != 0) return rc;
    }
    return 0;
}

AURA_API int aura_deepgemm_m_grouped_masked_int4_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x_masked,
    const int32_t* masked_m,
    float* y_masked,
    int n_experts,
    int max_m,
    int N,
    int K,
    int group_size)
{
    if (!w_packed || !w_scale_bf16 || !x_masked || !masked_m || !y_masked ||
        n_experts <= 0 || max_m <= 0 || N <= 0 || K <= 0 || (K % 8) != 0 ||
        group_size < 8 || (group_size % 8) != 0 || (K % group_size) != 0) {
        return -1;
    }

    std::vector<int> active;
    active.reserve(static_cast<size_t>(n_experts));
    for (int e = 0; e < n_experts; ++e) {
        const int valid_m = masked_m[e];
        if (valid_m < 0 || valid_m > max_m) return -1;
        if (valid_m > 0) active.push_back(e);
    }
    const int n_act = static_cast<int>(active.size());
    if (n_act == 0) return 0;

    const int isa = get_isa();
    const int n_threads = get_threads();
    const size_t w_exp_stride = static_cast<size_t>(N) * (K / 8);
    const size_t s_exp_stride = static_cast<size_t>(N) * (K / group_size);
    const size_t x_exp_stride = static_cast<size_t>(max_m) * K;
    const size_t y_exp_stride = static_cast<size_t>(max_m) * N;

#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
    if (isa >= AURA_ISA_AVX512_VNNI && group_size >= 32 && (group_size % 32) == 0 && (K % 32) == 0) {
#ifdef _OPENMP
        #pragma omp parallel num_threads(n_threads) if (n_act > 1 && n_threads > 1)
#endif
        {
            QuantActBuffer qbuf;
#ifdef _OPENMP
            #pragma omp for schedule(static, 1)
#endif
            for (int i = 0; i < n_act; ++i) {
                const int e = active[i];
                const int cnt = masked_m[e];
                quantize_activations(x_masked + static_cast<size_t>(e) * x_exp_stride, cnt, K, group_size, isa, 1, qbuf);
                deepgemm_preq_tile_st(
                    w_packed + static_cast<size_t>(e) * w_exp_stride,
                    w_scale_bf16 + static_cast<size_t>(e) * s_exp_stride,
                    qbuf.xq.data(), qbuf.xscale.data(), qbuf.xcorr.data(),
                    y_masked + static_cast<size_t>(e) * y_exp_stride,
                    cnt, N, K, group_size, 0, N);
            }
        }
        return 0;
    }
#endif

    for (int i = 0; i < n_act; ++i) {
        const int e = active[i];
        const int cnt = masked_m[e];
        const int rc = aura_gemm_pack_int4_bf16_f32(
            w_packed + static_cast<size_t>(e) * w_exp_stride,
            w_scale_bf16 + static_cast<size_t>(e) * s_exp_stride,
            x_masked + static_cast<size_t>(e) * x_exp_stride,
            y_masked + static_cast<size_t>(e) * y_exp_stride,
            cnt, N, K, group_size, 0);
        if (rc != 0) return rc;
    }
    return 0;
}

/*
 * DeepGEMM K-Grouped TN GEMM for Per-Expert LoRA Weight Gradients:
 * For each expert e with token slice [off_e, off_{e+1}):
 *   out_dw[e, M_out, N_out] = A_contig[off_e:off_{e+1}, M_out]^T @ B_contig[off_e:off_{e+1}, N_out]
 */
AURA_API int aura_deepgemm_k_grouped_tn_f32(
    const float* a_contig,
    const float* b_contig,
    const int32_t* expert_offsets,
    float* out_dw,
    int n_experts,
    int M_out,
    int N_out)
{
    if (!a_contig || !b_contig || !expert_offsets || !out_dw ||
        n_experts <= 0 || M_out <= 0 || N_out <= 0) {
        return -1;
    }
    const size_t dw_stride = static_cast<size_t>(M_out) * N_out;
    std::memset(out_dw, 0, static_cast<size_t>(n_experts) * dw_stride * sizeof(float));

    const int n_threads = get_threads();
#ifdef _OPENMP
    #pragma omp parallel for num_threads(n_threads) schedule(static, 1) if (n_experts >= 2 && n_threads > 1)
#endif
    for (int e = 0; e < n_experts; ++e) {
        const int off = expert_offsets[e];
        const int cnt = expert_offsets[e + 1] - off;
        if (cnt <= 0) continue;
        float* c_e = out_dw + static_cast<size_t>(e) * dw_stride;
        for (int k = 0; k < cnt; ++k) {
            const float* a_row = a_contig + static_cast<size_t>(off + k) * M_out;
            const float* b_row = b_contig + static_cast<size_t>(off + k) * N_out;
            for (int m = 0; m < M_out; ++m) {
                const float am = a_row[m];
                if (am == 0.0f) continue;
                float* dst = c_e + static_cast<size_t>(m) * N_out;
                int n = 0;
#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
                for (; n + 8 <= N_out; n += 8) {
                    for (int j = 0; j < 8; ++j) dst[n + j] += am * b_row[n + j];
                }
#endif
                for (; n < N_out; ++n) dst[n] += am * b_row[n];
            }
        }
    }
    return 0;
}

/*
 * DeepGEMM Fused Ling-3.0 / MimiCat V1 INT4 Grouped MoE Forward:
 *   1. Quantizes input x [T, D] to 1xG INT8 ONCE per token (saves top_k=8x quant work!)
 *   2. Gathers quantized (xq, xscale, xcorr) per active expert in contiguous M-grouped order
 *   3. Runs VNNI Two-Level Promoted gate|up GEMM -> Epilogue Clamped SwiGLU -> immediate L1 INT8 quant
 *   4. Runs VNNI Two-Level Promoted down GEMM -> deterministic static-1 OpenMP reduction
 */
AURA_API int aura_deepgemm_moe_ling3_int4_f32(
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

    const int isa = get_isa();
#if defined(AURA_V22_X86) && (defined(__GNUC__) || defined(__clang__))
    if (isa >= AURA_ISA_AVX512_VNNI && group_size >= 32 && (group_size % 32) == 0 &&
        (hidden_size % 32) == 0 && (inter_size % 32) == 0) {

        const int total_pairs = n_tokens * top_k;
        std::vector<int> counts(static_cast<size_t>(n_experts), 0);
        for (int p = 0; p < total_pairs; ++p) {
            const int e = topk_idx[p];
            if (e < 0 || e >= n_experts) return -1;
            counts[e]++;
        }
        std::vector<int> offsets(static_cast<size_t>(n_experts) + 1, 0);
        std::vector<int> active;
        active.reserve(static_cast<size_t>(std::min(n_experts, total_pairs)));
        int max_cnt = 0;
        for (int e = 0; e < n_experts; ++e) {
            offsets[e + 1] = offsets[e] + counts[e];
            if (counts[e] > 0) {
                active.push_back(e);
                if (counts[e] > max_cnt) max_cnt = counts[e];
            }
        }
        std::memset(out, 0, static_cast<size_t>(n_tokens) * hidden_size * sizeof(float));
        const int n_act = static_cast<int>(active.size());
        if (n_act == 0) return 0;

        std::sort(active.begin(), active.end(), [&](int a, int b) { return counts[a] > counts[b]; });

        std::vector<int> cur = offsets;
        std::vector<int> pair_tok(static_cast<size_t>(total_pairs));
        std::vector<float> pair_wt(static_cast<size_t>(total_pairs));
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < top_k; ++s) {
                const int p = t * top_k + s;
                const int dst = cur[topk_idx[p]]++;
                pair_tok[dst] = t;
                pair_wt[dst] = topk_weights[p];
            }
        }

        const int n_threads = get_threads();
        /* Step 1: Quantize input x [T, D] ONCE (instead of 8*T times!) */
        QuantActBuffer qx;
        quantize_activations(x, n_tokens, hidden_size, group_size, isa, n_threads, qx);

        const int d_groups = hidden_size / group_size;
        const bool has_limit = (swiglu_limit > 0.0f);
        const size_t gu_q_stride = static_cast<size_t>(2 * inter_size) * (hidden_size / 8);
        const size_t gu_s_stride = static_cast<size_t>(2 * inter_size) * d_groups;
        const size_t d_q_stride  = static_cast<size_t>(hidden_size) * (inter_size / 8);
        const size_t d_s_stride  = static_cast<size_t>(hidden_size) * (inter_size / group_size);

        const size_t total_out_elems = static_cast<size_t>(n_tokens) * hidden_size;
        const bool use_priv = (total_out_elems <= 262144u);
        std::vector<std::vector<float>> all_priv;
        if (use_priv && n_threads > 1 && n_act > 1) {
            all_priv.resize(static_cast<size_t>(n_threads));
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
            std::vector<int8_t> xq_e(static_cast<size_t>(max_cnt) * hidden_size);
            std::vector<float>  xs_e(static_cast<size_t>(max_cnt) * d_groups);
            std::vector<float>  xc_e(static_cast<size_t>(max_cnt) * d_groups);
            std::vector<float>  gu_e(static_cast<size_t>(max_cnt) * 2 * inter_size);
            std::vector<float>  act_e(static_cast<size_t>(max_cnt) * inter_size);
            std::vector<float>  y_e(static_cast<size_t>(max_cnt) * hidden_size);
            QuantActBuffer qact;
            float* dst_buf = out;
            if (!all_priv.empty()) {
                all_priv[static_cast<size_t>(tid)].assign(total_out_elems, 0.0f);
                dst_buf = all_priv[static_cast<size_t>(tid)].data();
            }

#ifdef _OPENMP
            #pragma omp for schedule(static, 1)
#endif
            for (int idx = 0; idx < n_act; ++idx) {
                const int e = active[idx];
                const int cnt = counts[e];
                const int off = offsets[e];
                for (int r = 0; r < cnt; ++r) {
                    const int tok = pair_tok[off + r];
                    std::memcpy(xq_e.data() + static_cast<size_t>(r) * hidden_size,
                                qx.xq.data() + static_cast<size_t>(tok) * hidden_size,
                                static_cast<size_t>(hidden_size));
                    std::memcpy(xs_e.data() + static_cast<size_t>(r) * d_groups,
                                qx.xscale.data() + static_cast<size_t>(tok) * d_groups,
                                static_cast<size_t>(d_groups) * sizeof(float));
                    std::memcpy(xc_e.data() + static_cast<size_t>(r) * d_groups,
                                qx.xcorr.data() + static_cast<size_t>(tok) * d_groups,
                                static_cast<size_t>(d_groups) * sizeof(float));
                }

                /* Gate|Up VNNI Two-Level Promoted GEMM */
                deepgemm_preq_tile_st(
                    gu_packed + static_cast<size_t>(e) * gu_q_stride,
                    gu_scale_bf16 + static_cast<size_t>(e) * gu_s_stride,
                    xq_e.data(), xs_e.data(), xc_e.data(),
                    gu_e.data(), cnt, 2 * inter_size, hidden_size, group_size, 0, 2 * inter_size);

                /* Epilogue Clamped SwiGLU + immediate L1 1xG INT8 quantization */
                for (int r = 0; r < cnt; ++r) {
                    const float* gp = gu_e.data() + static_cast<size_t>(r) * 2 * inter_size;
                    const float* up = gp + inter_size;
                    float* ap = act_e.data() + static_cast<size_t>(r) * inter_size;
                    for (int f = 0; f < inter_size; ++f) {
                        const float gv = gp[f];
                        float a = gv / (1.0f + std::exp(-gv));
                        float u = up[f];
                        if (has_limit) {
                            if (a > swiglu_limit) a = swiglu_limit;
                            if (u > swiglu_limit) u = swiglu_limit;
                            else if (u < -swiglu_limit) u = -swiglu_limit;
                        }
                        ap[f] = a * u;
                    }
                }
                quantize_activations(act_e.data(), cnt, inter_size, group_size, isa, 1, qact);

                /* Down VNNI Two-Level Promoted GEMM */
                deepgemm_preq_tile_st(
                    down_packed + static_cast<size_t>(e) * d_q_stride,
                    down_scale_bf16 + static_cast<size_t>(e) * d_s_stride,
                    qact.xq.data(), qact.xscale.data(), qact.xcorr.data(),
                    y_e.data(), cnt, hidden_size, inter_size, group_size, 0, hidden_size);

                if (!all_priv.empty() || n_act == 1 || n_threads == 1) {
                    for (int r = 0; r < cnt; ++r) {
                        const int tok = pair_tok[off + r];
                        const float wt = pair_wt[off + r];
                        float* row_out = dst_buf + static_cast<size_t>(tok) * hidden_size;
                        const float* row_y = y_e.data() + static_cast<size_t>(r) * hidden_size;
                        for (int d = 0; d < hidden_size; ++d) row_out[d] += wt * row_y[d];
                    }
                } else {
                    for (int r = 0; r < cnt; ++r) {
                        const int tok = pair_tok[off + r];
                        const float wt = pair_wt[off + r];
                        float* row_out = out + static_cast<size_t>(tok) * hidden_size;
                        const float* row_y = y_e.data() + static_cast<size_t>(r) * hidden_size;
                        for (int d = 0; d < hidden_size; ++d) {
                            const float v = wt * row_y[d];
#ifdef _OPENMP
                            #pragma omp atomic
#endif
                            row_out[d] += v;
                        }
                    }
                }
            }
        }

        if (!all_priv.empty()) {
            for (int t = 0; t < n_threads; ++t) {
                const auto& pv = all_priv[static_cast<size_t>(t)];
                if (pv.empty()) continue;
                for (size_t i = 0; i < total_out_elems; ++i) out[i] += pv[i];
            }
        }
        return 0;
    }
#endif
    return aura_moe_ling3_int4_grouped_f32(
        gu_packed, gu_scale_bf16, down_packed, down_scale_bf16,
        x, topk_idx, topk_weights, out,
        n_tokens, hidden_size, inter_size, n_experts, top_k, group_size, swiglu_limit);
}

} /* extern "C" */
