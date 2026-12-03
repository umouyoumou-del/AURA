/*
 * AURA v0.4 Scientific Computing Core (FP64, Zero External Dependencies)
 *
 * Modules:
 * 1. Multi-ISA FP64 DGEMM (AVX-512F 4x16, AVX2+FMA 4x8, SSE2 4x4, NEON 4x4, OpenMP Scalar)
 * 2. Dense Linear Algebra: LU with partial pivoting, Cholesky, Householder QR & Least Squares,
 *    Symmetric Tridiagonal Implicit-QR Eigensolver, One-Sided Hestenes-Jacobi Thin SVD
 * 3. Spectral / FFT: 1D/2D/Real FP64 FFT (Cooley-Tukey Radix-2 + Bluestein arbitrary length)
 * 4. Sparse (CSR): OpenMP SpMV, Jacobi-Preconditioned CG, Restarted GMRES(m)
 * 5. Numerical Calculus & Statistics: Dormand-Prince RK45 Adaptive ODE,
 *    Adaptive Gauss-Kronrod G7-K15 Quadrature, Neumaier/Welford Compensated Statistics
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define AURA_SCI_X86_64 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define AURA_SCI_ARM64 1
#endif

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;

/* ============================================================================
 * 1. Multi-ISA FP64 DGEMM
 * ============================================================================ */

static void dgemm_micro_scalar(
    int mr, int nr, int K,
    const double* A, int lda,
    const double* Bpack,
    double* C, int ldc,
    double alpha) {
    double acc[4][4] = {{0.0}};
    for (int k = 0; k < K; ++k) {
        const double* bp = Bpack + (size_t)k * 4;
        for (int i = 0; i < mr; ++i) {
            const double a = A[(size_t)i * lda + k];
            for (int j = 0; j < nr; ++j) {
                acc[i][j] += a * bp[j];
            }
        }
    }
    for (int i = 0; i < mr; ++i) {
        for (int j = 0; j < nr; ++j) {
            C[(size_t)i * ldc + j] += alpha * acc[i][j];
        }
    }
}

#if defined(AURA_SCI_X86_64)
__attribute__((target("sse2")))
static void dgemm_micro_4x4_sse2(
    int K, const double* A, int lda, const double* Bpack,
    double* C, int ldc, double alpha) {
    __m128d c00 = _mm_setzero_pd(), c01 = _mm_setzero_pd();
    __m128d c10 = _mm_setzero_pd(), c11 = _mm_setzero_pd();
    __m128d c20 = _mm_setzero_pd(), c21 = _mm_setzero_pd();
    __m128d c30 = _mm_setzero_pd(), c31 = _mm_setzero_pd();
    const double* a0 = A;
    const double* a1 = A + lda;
    const double* a2 = A + 2 * lda;
    const double* a3 = A + 3 * lda;
    for (int k = 0; k < K; ++k) {
        __m128d b0 = _mm_loadu_pd(Bpack + (size_t)k * 4);
        __m128d b1 = _mm_loadu_pd(Bpack + (size_t)k * 4 + 2);
        __m128d v0 = _mm_set1_pd(a0[k]);
        __m128d v1 = _mm_set1_pd(a1[k]);
        __m128d v2 = _mm_set1_pd(a2[k]);
        __m128d v3 = _mm_set1_pd(a3[k]);
        c00 = _mm_add_pd(c00, _mm_mul_pd(v0, b0));
        c01 = _mm_add_pd(c01, _mm_mul_pd(v0, b1));
        c10 = _mm_add_pd(c10, _mm_mul_pd(v1, b0));
        c11 = _mm_add_pd(c11, _mm_mul_pd(v1, b1));
        c20 = _mm_add_pd(c20, _mm_mul_pd(v2, b0));
        c21 = _mm_add_pd(c21, _mm_mul_pd(v2, b1));
        c30 = _mm_add_pd(c30, _mm_mul_pd(v3, b0));
        c31 = _mm_add_pd(c31, _mm_mul_pd(v3, b1));
    }
    __m128d va = _mm_set1_pd(alpha);
    double* r0 = C;
    double* r1 = C + ldc;
    double* r2 = C + 2 * ldc;
    double* r3 = C + 3 * ldc;
    _mm_storeu_pd(r0,     _mm_add_pd(_mm_loadu_pd(r0),     _mm_mul_pd(va, c00)));
    _mm_storeu_pd(r0 + 2, _mm_add_pd(_mm_loadu_pd(r0 + 2), _mm_mul_pd(va, c01)));
    _mm_storeu_pd(r1,     _mm_add_pd(_mm_loadu_pd(r1),     _mm_mul_pd(va, c10)));
    _mm_storeu_pd(r1 + 2, _mm_add_pd(_mm_loadu_pd(r1 + 2), _mm_mul_pd(va, c11)));
    _mm_storeu_pd(r2,     _mm_add_pd(_mm_loadu_pd(r2),     _mm_mul_pd(va, c20)));
    _mm_storeu_pd(r2 + 2, _mm_add_pd(_mm_loadu_pd(r2 + 2), _mm_mul_pd(va, c21)));
    _mm_storeu_pd(r3,     _mm_add_pd(_mm_loadu_pd(r3),     _mm_mul_pd(va, c30)));
    _mm_storeu_pd(r3 + 2, _mm_add_pd(_mm_loadu_pd(r3 + 2), _mm_mul_pd(va, c31)));
}

__attribute__((target("avx2,fma")))
static void dgemm_micro_4x8_avx2(
    int K, const double* A, int lda, const double* Bpack,
    double* C, int ldc, double alpha) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
    const double* a0 = A;
    const double* a1 = A + lda;
    const double* a2 = A + 2 * lda;
    const double* a3 = A + 3 * lda;
    for (int k = 0; k < K; ++k) {
        __m256d b0 = _mm256_loadu_pd(Bpack + (size_t)k * 8);
        __m256d b1 = _mm256_loadu_pd(Bpack + (size_t)k * 8 + 4);
        __m256d v0 = _mm256_set1_pd(a0[k]);
        __m256d v1 = _mm256_set1_pd(a1[k]);
        __m256d v2 = _mm256_set1_pd(a2[k]);
        __m256d v3 = _mm256_set1_pd(a3[k]);
        c00 = _mm256_fmadd_pd(v0, b0, c00);
        c01 = _mm256_fmadd_pd(v0, b1, c01);
        c10 = _mm256_fmadd_pd(v1, b0, c10);
        c11 = _mm256_fmadd_pd(v1, b1, c11);
        c20 = _mm256_fmadd_pd(v2, b0, c20);
        c21 = _mm256_fmadd_pd(v2, b1, c21);
        c30 = _mm256_fmadd_pd(v3, b0, c30);
        c31 = _mm256_fmadd_pd(v3, b1, c31);
    }
    __m256d va = _mm256_set1_pd(alpha);
    double* r0 = C;
    double* r1 = C + ldc;
    double* r2 = C + 2 * ldc;
    double* r3 = C + 3 * ldc;
    _mm256_storeu_pd(r0,     _mm256_fmadd_pd(va, c00, _mm256_loadu_pd(r0)));
    _mm256_storeu_pd(r0 + 4, _mm256_fmadd_pd(va, c01, _mm256_loadu_pd(r0 + 4)));
    _mm256_storeu_pd(r1,     _mm256_fmadd_pd(va, c10, _mm256_loadu_pd(r1)));
    _mm256_storeu_pd(r1 + 4, _mm256_fmadd_pd(va, c11, _mm256_loadu_pd(r1 + 4)));
    _mm256_storeu_pd(r2,     _mm256_fmadd_pd(va, c20, _mm256_loadu_pd(r2)));
    _mm256_storeu_pd(r2 + 4, _mm256_fmadd_pd(va, c21, _mm256_loadu_pd(r2 + 4)));
    _mm256_storeu_pd(r3,     _mm256_fmadd_pd(va, c30, _mm256_loadu_pd(r3)));
    _mm256_storeu_pd(r3 + 4, _mm256_fmadd_pd(va, c31, _mm256_loadu_pd(r3 + 4)));
}

__attribute__((target("avx512f")))
static void dgemm_micro_4x16_avx512(
    int K, const double* A, int lda, const double* Bpack,
    double* C, int ldc, double alpha) {
    __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd();
    __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd();
    __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd();
    __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd();
    const double* a0 = A;
    const double* a1 = A + lda;
    const double* a2 = A + 2 * lda;
    const double* a3 = A + 3 * lda;
    for (int k = 0; k < K; ++k) {
        __m512d b0 = _mm512_loadu_pd(Bpack + (size_t)k * 16);
        __m512d b1 = _mm512_loadu_pd(Bpack + (size_t)k * 16 + 8);
        __m512d v0 = _mm512_set1_pd(a0[k]);
        __m512d v1 = _mm512_set1_pd(a1[k]);
        __m512d v2 = _mm512_set1_pd(a2[k]);
        __m512d v3 = _mm512_set1_pd(a3[k]);
        c00 = _mm512_fmadd_pd(v0, b0, c00);
        c01 = _mm512_fmadd_pd(v0, b1, c01);
        c10 = _mm512_fmadd_pd(v1, b0, c10);
        c11 = _mm512_fmadd_pd(v1, b1, c11);
        c20 = _mm512_fmadd_pd(v2, b0, c20);
        c21 = _mm512_fmadd_pd(v2, b1, c21);
        c30 = _mm512_fmadd_pd(v3, b0, c30);
        c31 = _mm512_fmadd_pd(v3, b1, c31);
    }
    __m512d va = _mm512_set1_pd(alpha);
    double* r0 = C;
    double* r1 = C + ldc;
    double* r2 = C + 2 * ldc;
    double* r3 = C + 3 * ldc;
    _mm512_storeu_pd(r0,     _mm512_fmadd_pd(va, c00, _mm512_loadu_pd(r0)));
    _mm512_storeu_pd(r0 + 8, _mm512_fmadd_pd(va, c01, _mm512_loadu_pd(r0 + 8)));
    _mm512_storeu_pd(r1,     _mm512_fmadd_pd(va, c10, _mm512_loadu_pd(r1)));
    _mm512_storeu_pd(r1 + 8, _mm512_fmadd_pd(va, c11, _mm512_loadu_pd(r1 + 8)));
    _mm512_storeu_pd(r2,     _mm512_fmadd_pd(va, c20, _mm512_loadu_pd(r2)));
    _mm512_storeu_pd(r2 + 8, _mm512_fmadd_pd(va, c21, _mm512_loadu_pd(r2 + 8)));
    _mm512_storeu_pd(r3,     _mm512_fmadd_pd(va, c30, _mm512_loadu_pd(r3)));
    _mm512_storeu_pd(r3 + 8, _mm512_fmadd_pd(va, c31, _mm512_loadu_pd(r3 + 8)));
}
#endif

#if defined(AURA_SCI_ARM64)
static void dgemm_micro_4x4_neon(
    int K, const double* A, int lda, const double* Bpack,
    double* C, int ldc, double alpha) {
    float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0);
    float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0);
    float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0);
    float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0);
    const double* a0 = A;
    const double* a1 = A + lda;
    const double* a2 = A + 2 * lda;
    const double* a3 = A + 3 * lda;
    for (int k = 0; k < K; ++k) {
        float64x2_t b0 = vld1q_f64(Bpack + (size_t)k * 4);
        float64x2_t b1 = vld1q_f64(Bpack + (size_t)k * 4 + 2);
        c00 = vfmaq_n_f64(c00, b0, a0[k]);
        c01 = vfmaq_n_f64(c01, b1, a0[k]);
        c10 = vfmaq_n_f64(c10, b0, a1[k]);
        c11 = vfmaq_n_f64(c11, b1, a1[k]);
        c20 = vfmaq_n_f64(c20, b0, a2[k]);
        c21 = vfmaq_n_f64(c21, b1, a2[k]);
        c30 = vfmaq_n_f64(c30, b0, a3[k]);
        c31 = vfmaq_n_f64(c31, b1, a3[k]);
    }
    double* r0 = C;
    double* r1 = C + ldc;
    double* r2 = C + 2 * ldc;
    double* r3 = C + 3 * ldc;
    vst1q_f64(r0,     vfmaq_n_f64(vld1q_f64(r0),     c00, alpha));
    vst1q_f64(r0 + 2, vfmaq_n_f64(vld1q_f64(r0 + 2), c01, alpha));
    vst1q_f64(r1,     vfmaq_n_f64(vld1q_f64(r1),     c10, alpha));
    vst1q_f64(r1 + 2, vfmaq_n_f64(vld1q_f64(r1 + 2), c11, alpha));
    vst1q_f64(r2,     vfmaq_n_f64(vld1q_f64(r2),     c20, alpha));
    vst1q_f64(r2 + 2, vfmaq_n_f64(vld1q_f64(r2 + 2), c21, alpha));
    vst1q_f64(r3,     vfmaq_n_f64(vld1q_f64(r3),     c30, alpha));
    vst1q_f64(r3 + 2, vfmaq_n_f64(vld1q_f64(r3 + 2), c31, alpha));
}
#endif

static inline double dot_f64(const double* a, const double* b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

/* ============================================================================
 * 2. FFT Internal Helpers (Radix-2 Cooley-Tukey + Bluestein arbitrary length)
 * ============================================================================ */

static void fft_pow2_inplace(double* re, double* im, int n, int inverse) {
    /* Bit-reversal permutation */
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const double ang = sign * 2.0 * PI / (double)len;
        const double wlen_re = std::cos(ang);
        const double wlen_im = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; ++j) {
                const int u = i + j;
                const int v = u + half;
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                const double ur = re[u];
                const double ui = im[u];
                re[u] = ur + vr;
                im[u] = ui + vi;
                re[v] = ur - vr;
                im[v] = ui - vi;
                const double nwr = wr * wlen_re - wi * wlen_im;
                const double nwi = wr * wlen_im + wi * wlen_re;
                wr = nwr;
                wi = nwi;
            }
        }
    }
    if (inverse) {
        const double inv_n = 1.0 / (double)n;
        for (int i = 0; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

static void fft_1d_impl(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int n, int inverse) {
    if (n == 1) {
        out_re[0] = in_re[0];
        out_im[0] = in_im ? in_im[0] : 0.0;
        return;
    }
    /* Power of two fast path */
    if ((n & (n - 1)) == 0) {
        if (out_re != in_re) std::memcpy(out_re, in_re, (size_t)n * sizeof(double));
        if (in_im) {
            if (out_im != in_im) std::memcpy(out_im, in_im, (size_t)n * sizeof(double));
        } else {
            std::memset(out_im, 0, (size_t)n * sizeof(double));
        }
        fft_pow2_inplace(out_re, out_im, n, inverse);
        return;
    }
    /* Bluestein chirp-z algorithm for arbitrary length n */
    int m = 1;
    while (m < 2 * n - 1) m <<= 1;

    std::vector<double> cos_t(n), sin_t(n);
    const double sign = inverse ? 1.0 : -1.0;
    for (int k = 0; k < n; ++k) {
        const long long kk = (long long)k * (long long)k % (2LL * n);
        const double ang = sign * PI * (double)kk / (double)n;
        cos_t[k] = std::cos(ang);
        sin_t[k] = std::sin(ang);
    }

    std::vector<double> a_re(m, 0.0), a_im(m, 0.0);
    std::vector<double> b_re(m, 0.0), b_im(m, 0.0);
    for (int k = 0; k < n; ++k) {
        const double xr = in_re[k];
        const double xi = in_im ? in_im[k] : 0.0;
        /* a[k] = x[k] * exp(sign * i * pi * k^2 / n) */
        a_re[k] = xr * cos_t[k] - xi * sin_t[k];
        a_im[k] = xr * sin_t[k] + xi * cos_t[k];
    }
    /* b[k] = exp(-sign * i * pi * k^2 / n) = conj(chirp[k]) */
    b_re[0] = cos_t[0];
    b_im[0] = -sin_t[0];
    for (int k = 1; k < n; ++k) {
        b_re[k] = cos_t[k];
        b_im[k] = -sin_t[k];
        b_re[m - k] = cos_t[k];
        b_im[m - k] = -sin_t[k];
    }

    fft_pow2_inplace(a_re.data(), a_im.data(), m, 0);
    fft_pow2_inplace(b_re.data(), b_im.data(), m, 0);
    for (int k = 0; k < m; ++k) {
        const double r = a_re[k] * b_re[k] - a_im[k] * b_im[k];
        const double i = a_re[k] * b_im[k] + a_im[k] * b_re[k];
        a_re[k] = r;
        a_im[k] = i;
    }
    fft_pow2_inplace(a_re.data(), a_im.data(), m, 1);

    const double scale = inverse ? (1.0 / (double)n) : 1.0;
    for (int k = 0; k < n; ++k) {
        const double r = a_re[k] * cos_t[k] - a_im[k] * sin_t[k];
        const double i = a_re[k] * sin_t[k] + a_im[k] * cos_t[k];
        out_re[k] = r * scale;
        out_im[k] = i * scale;
    }
}

/* ============================================================================
 * 3. Gauss-Kronrod G7-K15 Quadrature Helper
 * ============================================================================ */

static void gk15_eval(
    aura_integrand_fn f, void* user_data,
    double a, double b,
    double& out_k15, double& out_err) {
    /* Standard QUADPACK Gauss-Kronrod G7-K15 abscissae and weights on [-1, 1] */
    static const double xgk[8] = {
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
        0.864864423359769072789712788640926,
        0.741531185599394439863864773280788,
        0.586087235467691130294144838258730,
        0.405845151377397166906606412076961,
        0.207784955007898467600689403773245,
        0.000000000000000000000000000000000
    };
    static const double wgk[8] = {
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714
    };
    static const double wg[4] = {
        0.129484966168869693270611432679082,
        0.279705391489276667901467771423780,
        0.381830050505118944950369775488975,
        0.417959183673469387755102040816327
    };

    const double center = 0.5 * (a + b);
    const double half = 0.5 * (b - a);
    const double fc = f(center, user_data);
    double res_g = wg[3] * fc;
    double res_k = wgk[7] * fc;
    for (int j = 0; j < 7; ++j) {
        const double dx = half * xgk[j];
        const double fsum = f(center - dx, user_data) + f(center + dx, user_data);
        res_k += wgk[j] * fsum;
        if (j & 1) {
            res_g += wg[j >> 1] * fsum;
        }
    }
    out_k15 = res_k * half;
    out_err = std::fabs((res_k - res_g) * half);
}

static void quad_adaptive(
    aura_integrand_fn f, void* user_data,
    double a, double b, double tol, int depth, int max_depth,
    double& out_val, double& out_err) {
    double val, err;
    gk15_eval(f, user_data, a, b, val, err);
    if (err <= tol || depth >= max_depth || std::fabs(b - a) <= 1e-15 * (1.0 + std::fabs(a))) {
        out_val = val;
        out_err = err;
        return;
    }
    const double mid = 0.5 * (a + b);
    double v1 = 0.0, e1 = 0.0, v2 = 0.0, e2 = 0.0;
    quad_adaptive(f, user_data, a, mid, 0.5 * tol, depth + 1, max_depth, v1, e1);
    quad_adaptive(f, user_data, mid, b, 0.5 * tol, depth + 1, max_depth, v2, e2);
    out_val = v1 + v2;
    out_err = e1 + e2;
}

} /* anonymous namespace */

extern "C" {

/* ============================================================================
 * 1. FP64 Dense Linear Algebra Implementations
 * ============================================================================ */

AURA_API void aura_dgemm(
    const double* A, const double* B, double* C,
    int M, int N, int K,
    double alpha, double beta) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return;

    aura_info_t info;
    aura_info(&info);
    const int isa = info.isa;
    const int nthreads = info.active_threads > 0 ? info.active_threads : 1;

    /* Scale/zero C by beta */
    if (beta == 0.0) {
        std::memset(C, 0, (size_t)M * (size_t)N * sizeof(double));
    } else if (beta != 1.0) {
        const size_t total = (size_t)M * (size_t)N;
        #pragma omp parallel for schedule(static) num_threads(nthreads) if(total >= 16384)
        for (size_t idx = 0; idx < total; ++idx) {
            C[idx] *= beta;
        }
    }
    if (alpha == 0.0) return;

    int NR = 4;
#if defined(AURA_SCI_X86_64)
    if (isa >= AURA_ISA_AVX512F) {
        NR = 16;
    } else if (isa >= AURA_ISA_AVX2_FMA) {
        NR = 8;
    } else if (isa >= AURA_ISA_SSE2) {
        NR = 4;
    }
#elif defined(AURA_SCI_ARM64)
    if (isa >= AURA_ISA_NEON) {
        NR = 4;
    }
#endif
    const int MR = 4;
    const int KB = 128;
    const int NB = (NR == 16) ? 128 : ((NR == 8) ? 96 : 64);

    for (int k0 = 0; k0 < K; k0 += KB) {
        const int kb = std::min(KB, K - k0);
        for (int j0 = 0; j0 < N; j0 += NB) {
            const int nb = std::min(NB, N - j0);
            const int n_panels = (nb + NR - 1) / NR;
            std::vector<double> Bpack((size_t)n_panels * (size_t)kb * (size_t)NR, 0.0);

            /* Pack B[k0:k0+kb, j0:j0+nb] into NR-wide contiguous panels */
            for (int p = 0; p < n_panels; ++p) {
                const int jcol = j0 + p * NR;
                const int nr = std::min(NR, j0 + nb - jcol);
                double* dst = Bpack.data() + (size_t)p * (size_t)kb * (size_t)NR;
                for (int k = 0; k < kb; ++k) {
                    const double* src = B + (size_t)(k0 + k) * N + jcol;
                    double* drow = dst + (size_t)k * NR;
                    for (int j = 0; j < nr; ++j) drow[j] = src[j];
                }
            }

            const int m_blocks = (M + MR - 1) / MR;
            #pragma omp parallel for schedule(static) num_threads(nthreads) if((long long)M * nb * kb >= 65536)
            for (int mb = 0; mb < m_blocks; ++mb) {
                const int i = mb * MR;
                const int mr = std::min(MR, M - i);
                const double* Ap = A + (size_t)i * K + k0;
                for (int p = 0; p < n_panels; ++p) {
                    const int j = j0 + p * NR;
                    const int nr = std::min(NR, j0 + nb - j);
                    const double* Bp = Bpack.data() + (size_t)p * (size_t)kb * (size_t)NR;
                    double* Cp = C + (size_t)i * N + j;
                    if (mr == 4 && nr == NR) {
#if defined(AURA_SCI_X86_64)
                        if (NR == 16) {
                            dgemm_micro_4x16_avx512(kb, Ap, K, Bp, Cp, N, alpha);
                        } else if (NR == 8) {
                            dgemm_micro_4x8_avx2(kb, Ap, K, Bp, Cp, N, alpha);
                        } else if (isa >= AURA_ISA_SSE2) {
                            dgemm_micro_4x4_sse2(kb, Ap, K, Bp, Cp, N, alpha);
                        } else {
                            dgemm_micro_scalar(mr, nr, kb, Ap, K, Bp, Cp, N, alpha);
                        }
#elif defined(AURA_SCI_ARM64)
                        if (isa >= AURA_ISA_NEON) {
                            dgemm_micro_4x4_neon(kb, Ap, K, Bp, Cp, N, alpha);
                        } else {
                            dgemm_micro_scalar(mr, nr, kb, Ap, K, Bp, Cp, N, alpha);
                        }
#else
                        dgemm_micro_scalar(mr, nr, kb, Ap, K, Bp, Cp, N, alpha);
#endif
                    } else {
                        for (int ii = 0; ii < mr; ++ii) {
                            const double* arow = Ap + (size_t)ii * K;
                            double* crow = Cp + (size_t)ii * N;
                            for (int k = 0; k < kb; ++k) {
                                const double av = alpha * arow[k];
                                const double* brow = Bp + (size_t)k * NR;
                                for (int jj = 0; jj < nr; ++jj) {
                                    crow[jj] += av * brow[jj];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

AURA_API int aura_dlu_solve(
    const double* A, const double* B, double* X,
    int n, int nrhs) {
    if (!A || !B || !X || n <= 0 || nrhs <= 0) return -1;

    std::vector<double> LU(A, A + (size_t)n * n);
    std::vector<int> piv(n);
    std::iota(piv.begin(), piv.end(), 0);

    for (int k = 0; k < n; ++k) {
        int p = k;
        double maxv = std::fabs(LU[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const double v = std::fabs(LU[(size_t)i * n + k]);
            if (v > maxv) {
                maxv = v;
                p = i;
            }
        }
        if (maxv <= 1e-15) return -1;
        if (p != k) {
            std::swap(piv[k], piv[p]);
            double* rk = LU.data() + (size_t)k * n;
            double* rp = LU.data() + (size_t)p * n;
            for (int j = 0; j < n; ++j) std::swap(rk[j], rp[j]);
        }
        const double inv_diag = 1.0 / LU[(size_t)k * n + k];
        const double* row_k = LU.data() + (size_t)k * n;
        for (int i = k + 1; i < n; ++i) {
            double* row_i = LU.data() + (size_t)i * n;
            const double factor = row_i[k] * inv_diag;
            row_i[k] = factor;
            for (int j = k + 1; j < n; ++j) {
                row_i[j] -= factor * row_k[j];
            }
        }
    }

    /* Apply permutation P * B -> X */
    for (int i = 0; i < n; ++i) {
        std::memcpy(X + (size_t)i * nrhs, B + (size_t)piv[i] * nrhs, (size_t)nrhs * sizeof(double));
    }

    /* Forward substitution L * Y = P * B */
    for (int i = 0; i < n; ++i) {
        const double* li = LU.data() + (size_t)i * n;
        double* xi = X + (size_t)i * nrhs;
        for (int j = 0; j < i; ++j) {
            const double lij = li[j];
            const double* xj = X + (size_t)j * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= lij * xj[r];
        }
    }

    /* Backward substitution U * X = Y */
    for (int i = n - 1; i >= 0; --i) {
        const double* ui = LU.data() + (size_t)i * n;
        double* xi = X + (size_t)i * nrhs;
        for (int j = i + 1; j < n; ++j) {
            const double uij = ui[j];
            const double* xj = X + (size_t)j * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= uij * xj[r];
        }
        const double inv_diag = 1.0 / ui[i];
        for (int r = 0; r < nrhs; ++r) xi[r] *= inv_diag;
    }
    return 0;
}

AURA_API int aura_dcholesky(const double* A, double* L, int n) {
    if (!A || !L || n <= 0) return -1;
    std::memset(L, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double* li = L + (size_t)i * n;
        for (int j = 0; j <= i; ++j) {
            const double* lj = L + (size_t)j * n;
            double sum = A[(size_t)i * n + j] - dot_f64(li, lj, j);
            if (i == j) {
                if (sum <= 0.0) return -1;
                li[j] = std::sqrt(sum);
            } else {
                li[j] = sum / lj[j];
            }
        }
    }
    return 0;
}

AURA_API int aura_dcholesky_solve(
    const double* A, const double* B, double* X,
    int n, int nrhs) {
    if (!A || !B || !X || n <= 0 || nrhs <= 0) return -1;
    std::vector<double> L((size_t)n * n);
    if (aura_dcholesky(A, L.data(), n) != 0) return -1;

    std::memcpy(X, B, (size_t)n * nrhs * sizeof(double));
    /* Forward L * Y = B */
    for (int i = 0; i < n; ++i) {
        const double* li = L.data() + (size_t)i * n;
        double* xi = X + (size_t)i * nrhs;
        for (int j = 0; j < i; ++j) {
            const double lij = li[j];
            const double* xj = X + (size_t)j * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= lij * xj[r];
        }
        const double inv_d = 1.0 / li[i];
        for (int r = 0; r < nrhs; ++r) xi[r] *= inv_d;
    }
    /* Backward L^T * X = Y */
    for (int i = n - 1; i >= 0; --i) {
        double* xi = X + (size_t)i * nrhs;
        for (int j = i + 1; j < n; ++j) {
            const double lji = L[(size_t)j * n + i];
            const double* xj = X + (size_t)j * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= lji * xj[r];
        }
        const double inv_d = 1.0 / L[(size_t)i * n + i];
        for (int r = 0; r < nrhs; ++r) xi[r] *= inv_d;
    }
    return 0;
}

AURA_API int aura_dqr(
    const double* A, double* Q, double* R,
    int m, int n) {
    if (!A || !Q || !R || m <= 0 || n <= 0 || m < n) return -1;

    std::vector<double> W(A, A + (size_t)m * n);
    std::vector<double> tau(n, 0.0);
    std::vector<double> v(m, 0.0);

    /* Householder QR factorization in-place on W */
    for (int k = 0; k < n; ++k) {
        double norm2 = 0.0;
        for (int i = k; i < m; ++i) {
            const double val = W[(size_t)i * n + k];
            norm2 += val * val;
        }
        const double norm = std::sqrt(norm2);
        if (norm == 0.0) {
            tau[k] = 0.0;
            continue;
        }
        const double x0 = W[(size_t)k * n + k];
        const double alpha = (x0 >= 0.0) ? -norm : norm;
        const double v0 = x0 - alpha;
        v[k] = 1.0;
        double vnorm2 = 1.0;
        for (int i = k + 1; i < m; ++i) {
            v[i] = W[(size_t)i * n + k] / v0;
            vnorm2 += v[i] * v[i];
        }
        const double beta = 2.0 / vnorm2;
        tau[k] = beta;
        W[(size_t)k * n + k] = alpha;
        for (int i = k + 1; i < m; ++i) W[(size_t)i * n + k] = v[i];

        /* Apply H_k = I - beta * v * v^T to trailing columns j = k+1..n-1 */
        for (int j = k + 1; j < n; ++j) {
            double dot = W[(size_t)k * n + j];
            for (int i = k + 1; i < m; ++i) {
                dot += v[i] * W[(size_t)i * n + j];
            }
            const double scale = beta * dot;
            W[(size_t)k * n + j] -= scale;
            for (int i = k + 1; i < m; ++i) {
                W[(size_t)i * n + j] -= scale * v[i];
            }
        }
    }

    /* Extract R[n,n] */
    std::memset(R, 0, (size_t)n * n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            R[(size_t)i * n + j] = W[(size_t)i * n + j];
        }
    }

    /* Accumulate thin Q[m,n] backward from I_{m,n} */
    std::memset(Q, 0, (size_t)m * n * sizeof(double));
    for (int i = 0; i < n; ++i) Q[(size_t)i * n + i] = 1.0;

    for (int k = n - 1; k >= 0; --k) {
        const double beta = tau[k];
        if (beta == 0.0) continue;
        v[k] = 1.0;
        for (int i = k + 1; i < m; ++i) v[i] = W[(size_t)i * n + k];
        for (int j = k; j < n; ++j) {
            double dot = Q[(size_t)k * n + j];
            for (int i = k + 1; i < m; ++i) {
                dot += v[i] * Q[(size_t)i * n + j];
            }
            const double scale = beta * dot;
            Q[(size_t)k * n + j] -= scale;
            for (int i = k + 1; i < m; ++i) {
                Q[(size_t)i * n + j] -= scale * v[i];
            }
        }
    }
    return 0;
}

AURA_API int aura_dlstsq(
    const double* A, const double* B, double* X,
    int m, int n, int nrhs) {
    if (!A || !B || !X || m <= 0 || n <= 0 || nrhs <= 0 || m < n) return -1;
    std::vector<double> Q((size_t)m * n);
    std::vector<double> R((size_t)n * n);
    if (aura_dqr(A, Q.data(), R.data(), m, n) != 0) return -1;

    /* Compute Y = Q^T * B  [n, nrhs] */
    std::vector<double> Y((size_t)n * nrhs, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < m; ++k) {
            const double qki = Q[(size_t)k * n + i];
            const double* bk = B + (size_t)k * nrhs;
            double* yi = Y.data() + (size_t)i * nrhs;
            for (int r = 0; r < nrhs; ++r) yi[r] += qki * bk[r];
        }
    }

    /* Back-substitute R * X = Y */
    std::memcpy(X, Y.data(), (size_t)n * nrhs * sizeof(double));
    for (int i = n - 1; i >= 0; --i) {
        const double diag = R[(size_t)i * n + i];
        if (std::fabs(diag) <= 1e-14) return -1;
        double* xi = X + (size_t)i * nrhs;
        for (int j = i + 1; j < n; ++j) {
            const double rij = R[(size_t)i * n + j];
            const double* xj = X + (size_t)j * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= rij * xj[r];
        }
        const double inv_d = 1.0 / diag;
        for (int r = 0; r < nrhs; ++r) xi[r] *= inv_d;
    }
    return 0;
}

AURA_API int aura_deigh_sym(
    const double* A, double* evals, double* evecs, int n) {
    if (!A || !evals || !evecs || n <= 0) return -1;
    if (n == 1) {
        evals[0] = A[0];
        evecs[0] = 1.0;
        return 0;
    }

    /* Copy symmetric matrix into evecs (will become Householder Q, then eigenvectors) */
    std::vector<double> Z((size_t)n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Z[(size_t)i * n + j] = 0.5 * (A[(size_t)i * n + j] + A[(size_t)j * n + i]);
        }
    }
    std::vector<double> d(n, 0.0);
    std::vector<double> e(n, 0.0);

    /* Step 1: Householder reduction to symmetric tridiagonal form (tred2) */
    for (int i = n - 1; i > 0; --i) {
        double scale = 0.0;
        for (int k = 0; k < i; ++k) scale += std::fabs(Z[(size_t)i * n + k]);
        if (scale == 0.0) {
            e[i] = Z[(size_t)i * n + (i - 1)];
            d[i] = 0.0;
        } else {
            double h = 0.0;
            for (int k = 0; k < i; ++k) {
                Z[(size_t)i * n + k] /= scale;
                h += Z[(size_t)i * n + k] * Z[(size_t)i * n + k];
            }
            double f = Z[(size_t)i * n + (i - 1)];
            double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
            e[i] = scale * g;
            h -= f * g;
            Z[(size_t)i * n + (i - 1)] = f - g;
            double f_sum = 0.0;
            for (int j = 0; j < i; ++j) {
                Z[(size_t)j * n + i] = Z[(size_t)i * n + j] / h;
                double gj = 0.0;
                for (int k = 0; k <= j; ++k) gj += Z[(size_t)j * n + k] * Z[(size_t)i * n + k];
                for (int k = j + 1; k < i; ++k) gj += Z[(size_t)k * n + j] * Z[(size_t)i * n + k];
                e[j] = gj / h;
                f_sum += e[j] * Z[(size_t)i * n + j];
            }
            const double hh = f_sum / (h + h);
            for (int j = 0; j < i; ++j) {
                f = Z[(size_t)i * n + j];
                g = e[j] - hh * f;
                e[j] = g;
                for (int k = 0; k <= j; ++k) {
                    Z[(size_t)j * n + k] -= (f * e[k] + g * Z[(size_t)i * n + k]);
                }
            }
            d[i] = h;
        }
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (int j = 0; j < i; ++j) {
                double g = 0.0;
                for (size_t k = 0; k < (size_t)i; ++k) g += Z[(size_t)i * n + k] * Z[k * (size_t)n + j];
                for (size_t k = 0; k < (size_t)i; ++k) Z[k * (size_t)n + j] -= g * Z[k * (size_t)n + i];
            }
        }
        d[i] = Z[(size_t)i * n + i];
        Z[(size_t)i * n + i] = 1.0;
        for (int j = 0; j < i; ++j) {
            Z[(size_t)i * n + j] = 0.0;
            Z[(size_t)j * n + i] = 0.0;
        }
    }

    /* Step 2: Implicit QL algorithm with Wilkinson shifts (tql2) */
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        int m = l;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (++iter > 100) return -1;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = std::hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; ++k) {
                        const double z1 = Z[(size_t)k * n + (i + 1)];
                        const double z0 = Z[(size_t)k * n + i];
                        Z[(size_t)k * n + (i + 1)] = s * z0 + c * z1;
                        Z[(size_t)k * n + i]       = c * z0 - s * z1;
                    }
                }
                if (r == 0.0 && iter > 0) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    /* Sort eigenvalues ascending and reorder eigenvector columns */
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return d[a] < d[b]; });
    for (int col = 0; col < n; ++col) {
        evals[col] = d[idx[col]];
        for (int row = 0; row < n; ++row) {
            evecs[(size_t)row * n + col] = Z[(size_t)row * n + idx[col]];
        }
    }
    return 0;
}

AURA_API int aura_dsvd(
    const double* A, double* U, double* S, double* Vt,
    int m, int n) {
    if (!A || !U || !S || !Vt || m <= 0 || n <= 0) return -1;

    /* If m < n, compute SVD of A^T = U_t * S * Vt_t, then U = Vt_t^T, Vt = U_t^T */
    if (m < n) {
        std::vector<double> At((size_t)n * m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                At[(size_t)j * m + i] = A[(size_t)i * n + j];
        std::vector<double> Ut((size_t)n * m);
        std::vector<double> Vtt((size_t)m * m);
        int rc = aura_dsvd(At.data(), Ut.data(), S, Vtt.data(), n, m);
        if (rc != 0) return rc;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                U[(size_t)i * m + j] = Vtt[(size_t)j * m + i];
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                Vt[(size_t)i * n + j] = Ut[(size_t)j * m + i];
        return 0;
    }

    /* One-sided Hestenes-Jacobi SVD for m >= n:
     * Maintain columns of B (m x n, stored column-major for cache locality)
     * and V (n x n, column-major). Orthogonalize column pairs until converged. */
    std::vector<double> B((size_t)n * m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            B[(size_t)j * m + i] = A[(size_t)i * n + j];

    std::vector<double> V((size_t)n * n, 0.0);
    for (int j = 0; j < n; ++j) V[(size_t)j * n + j] = 1.0;

    const int max_sweeps = 60;
    const double eps = 1e-15;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int converged = 1;
        for (int p = 0; p < n - 1; ++p) {
            double* bp = B.data() + (size_t)p * m;
            double* vp = V.data() + (size_t)p * n;
            for (int q = p + 1; q < n; ++q) {
                double* bq = B.data() + (size_t)q * m;
                double* vq = V.data() + (size_t)q * n;
                const double app = dot_f64(bp, bp, m);
                const double aqq = dot_f64(bq, bq, m);
                const double apq = dot_f64(bp, bq, m);
                if (std::fabs(apq) <= eps * std::sqrt(app * aqq)) continue;
                converged = 0;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::hypot(1.0, tau)))
                    : (-1.0 / (-tau + std::hypot(1.0, tau)));
                const double c = 1.0 / std::hypot(1.0, t);
                const double s = t * c;
                for (int i = 0; i < m; ++i) {
                    const double x = bp[i], y = bq[i];
                    bp[i] = c * x - s * y;
                    bq[i] = s * x + c * y;
                }
                for (int i = 0; i < n; ++i) {
                    const double x = vp[i], y = vq[i];
                    vp[i] = c * x - s * y;
                    vq[i] = s * x + c * y;
                }
            }
        }
        if (converged) break;
    }

    /* Compute column norms = singular values and sort descending */
    std::vector<double> sig(n);
    for (int j = 0; j < n; ++j) {
        const double* bj = B.data() + (size_t)j * m;
        sig[j] = std::sqrt(dot_f64(bj, bj, m));
    }
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sig[a] > sig[b]; });

    for (int col = 0; col < n; ++col) {
        const int src = idx[col];
        const double s = sig[src];
        S[col] = s;
        const double* bcol = B.data() + (size_t)src * m;
        const double* vcol = V.data() + (size_t)src * n;
        if (s > 1e-15) {
            const double inv_s = 1.0 / s;
            for (int i = 0; i < m; ++i) U[(size_t)i * n + col] = bcol[i] * inv_s;
        } else {
            for (int i = 0; i < m; ++i) U[(size_t)i * n + col] = 0.0;
        }
        for (int j = 0; j < n; ++j) Vt[(size_t)col * n + j] = vcol[j];
    }
    return 0;
}

/* ============================================================================
 * 2. Spectral / FFT Implementations
 * ============================================================================ */

AURA_API int aura_fft_1d_f64(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int n, int inverse) {
    if (!in_re || !out_re || !out_im || n <= 0) return -1;
    fft_1d_impl(in_re, in_im, out_re, out_im, n, inverse ? 1 : 0);
    return 0;
}

AURA_API int aura_rfft_1d_f64(
    const double* in,
    double* out_re, double* out_im,
    int n) {
    if (!in || !out_re || !out_im || n <= 0) return -1;
    std::vector<double> tre(n), tim(n);
    fft_1d_impl(in, nullptr, tre.data(), tim.data(), n, 0);
    const int nout = n / 2 + 1;
    std::memcpy(out_re, tre.data(), (size_t)nout * sizeof(double));
    std::memcpy(out_im, tim.data(), (size_t)nout * sizeof(double));
    return 0;
}

AURA_API int aura_fft_2d_f64(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int rows, int cols, int inverse) {
    if (!in_re || !out_re || !out_im || rows <= 0 || cols <= 0) return -1;

    aura_info_t info;
    aura_info(&info);
    const int nthreads = info.active_threads > 0 ? info.active_threads : 1;

    std::vector<double> tmp_re((size_t)rows * cols);
    std::vector<double> tmp_im((size_t)rows * cols);

    /* 1D FFT along rows */
    #pragma omp parallel for schedule(static) num_threads(nthreads) if((long long)rows * cols >= 4096)
    for (int r = 0; r < rows; ++r) {
        const double* ri = in_re + (size_t)r * cols;
        const double* ii = in_im ? (in_im + (size_t)r * cols) : nullptr;
        fft_1d_impl(ri, ii, tmp_re.data() + (size_t)r * cols, tmp_im.data() + (size_t)r * cols, cols, inverse ? 1 : 0);
    }

    /* 1D FFT along columns */
    #pragma omp parallel for schedule(static) num_threads(nthreads) if((long long)rows * cols >= 4096)
    for (int c = 0; c < cols; ++c) {
        std::vector<double> col_re(rows), col_im(rows), res_re(rows), res_im(rows);
        for (int r = 0; r < rows; ++r) {
            col_re[r] = tmp_re[(size_t)r * cols + c];
            col_im[r] = tmp_im[(size_t)r * cols + c];
        }
        fft_1d_impl(col_re.data(), col_im.data(), res_re.data(), res_im.data(), rows, inverse ? 1 : 0);
        for (int r = 0; r < rows; ++r) {
            out_re[(size_t)r * cols + c] = res_re[r];
            out_im[(size_t)r * cols + c] = res_im[r];
        }
    }
    return 0;
}

/* ============================================================================
 * 3. Sparse (CSR) & Krylov Solvers Implementations
 * ============================================================================ */

AURA_API void aura_spmv_csr_f64(
    int n_rows,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x,
    double* y) {
    if (n_rows <= 0 || !indptr || !indices || !data || !x || !y) return;
    aura_info_t info;
    aura_info(&info);
    const int nthreads = info.active_threads > 0 ? info.active_threads : 1;

    #pragma omp parallel for schedule(static) num_threads(nthreads) if(n_rows >= 1024)
    for (int r = 0; r < n_rows; ++r) {
        const int32_t start = indptr[r];
        const int32_t end = indptr[r + 1];
        double sum = 0.0;
        for (int32_t k = start; k < end; ++k) {
            sum += data[k] * x[indices[k]];
        }
        y[r] = sum;
    }
}

AURA_API int aura_cg_csr_f64(
    int n,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* b,
    double* x,
    double tol,
    int max_iter,
    int* out_iters,
    double* out_res) {
    if (n <= 0 || !indptr || !indices || !data || !b || !x || max_iter <= 0) return -1;

    /* Extract Jacobi inverse diagonal preconditioner */
    std::vector<double> inv_diag(n, 1.0);
    for (int r = 0; r < n; ++r) {
        for (int32_t k = indptr[r]; k < indptr[r + 1]; ++k) {
            if (indices[k] == r && std::fabs(data[k]) > 1e-15) {
                inv_diag[r] = 1.0 / data[k];
                break;
            }
        }
    }

    const double bnorm = std::sqrt(dot_f64(b, b, n));
    if (bnorm == 0.0) {
        std::memset(x, 0, (size_t)n * sizeof(double));
        if (out_iters) *out_iters = 0;
        if (out_res) *out_res = 0.0;
        return 0;
    }

    std::vector<double> r(n), z(n), p(n), Ap(n);
    aura_spmv_csr_f64(n, indptr, indices, data, x, Ap.data());
    for (int i = 0; i < n; ++i) {
        r[i] = b[i] - Ap[i];
        z[i] = inv_diag[i] * r[i];
        p[i] = z[i];
    }

    double rz_old = dot_f64(r.data(), z.data(), n);
    double rel_res = std::sqrt(dot_f64(r.data(), r.data(), n)) / bnorm;
    if (rel_res <= tol) {
        if (out_iters) *out_iters = 0;
        if (out_res) *out_res = rel_res;
        return 0;
    }

    int iter = 0;
    for (iter = 1; iter <= max_iter; ++iter) {
        aura_spmv_csr_f64(n, indptr, indices, data, p.data(), Ap.data());
        const double pAp = dot_f64(p.data(), Ap.data(), n);
        if (std::fabs(pAp) <= 1e-30) break;
        const double alpha = rz_old / pAp;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }
        rel_res = std::sqrt(dot_f64(r.data(), r.data(), n)) / bnorm;
        if (rel_res <= tol) {
            if (out_iters) *out_iters = iter;
            if (out_res) *out_res = rel_res;
            return 0;
        }
        for (int i = 0; i < n; ++i) z[i] = inv_diag[i] * r[i];
        const double rz_new = dot_f64(r.data(), z.data(), n);
        const double beta = rz_new / rz_old;
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        rz_old = rz_new;
    }

    if (out_iters) *out_iters = iter > max_iter ? max_iter : iter;
    if (out_res) *out_res = rel_res;
    return 1;
}

AURA_API int aura_gmres_csr_f64(
    int n,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* b,
    double* x,
    int restart,
    double tol,
    int max_iter,
    int* out_iters,
    double* out_res) {
    if (n <= 0 || !indptr || !indices || !data || !b || !x || max_iter <= 0) return -1;
    const int m = (restart > 0 && restart < n) ? restart : std::min(n, 30);

    std::vector<double> inv_diag(n, 1.0);
    for (int r = 0; r < n; ++r) {
        for (int32_t k = indptr[r]; k < indptr[r + 1]; ++k) {
            if (indices[k] == r && std::fabs(data[k]) > 1e-15) {
                inv_diag[r] = 1.0 / data[k];
                break;
            }
        }
    }

    const double bnorm = std::sqrt(dot_f64(b, b, n));
    if (bnorm == 0.0) {
        std::memset(x, 0, (size_t)n * sizeof(double));
        if (out_iters) *out_iters = 0;
        if (out_res) *out_res = 0.0;
        return 0;
    }

    std::vector<double> V((size_t)(m + 1) * n);
    std::vector<double> H((size_t)(m + 1) * m);
    std::vector<double> cs(m), sn(m), g(m + 1), w(n), z(n), r(n);

    int total_iters = 0;
    double rel_res = 1.0;

    while (total_iters < max_iter) {
        aura_spmv_csr_f64(n, indptr, indices, data, x, w.data());
        for (int i = 0; i < n; ++i) r[i] = b[i] - w[i];
        const double beta = std::sqrt(dot_f64(r.data(), r.data(), n));
        rel_res = beta / bnorm;
        if (rel_res <= tol) {
            if (out_iters) *out_iters = total_iters;
            if (out_res) *out_res = rel_res;
            return 0;
        }

        const double inv_beta = 1.0 / beta;
        for (int i = 0; i < n; ++i) V[i] = r[i] * inv_beta;
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;
        std::fill(H.begin(), H.end(), 0.0);

        int j_used = 0;
        for (int j = 0; j < m && total_iters < max_iter; ++j) {
            ++total_iters;
            j_used = j + 1;
            const double* vj = V.data() + (size_t)j * n;
            /* Right Jacobi preconditioning: w = A * M^{-1} * v_j */
            for (int i = 0; i < n; ++i) z[i] = inv_diag[i] * vj[i];
            aura_spmv_csr_f64(n, indptr, indices, data, z.data(), w.data());

            /* Modified Gram-Schmidt */
            for (int i = 0; i <= j; ++i) {
                const double* vi = V.data() + (size_t)i * n;
                const double hij = dot_f64(w.data(), vi, n);
                H[(size_t)i * m + j] = hij;
                for (int k = 0; k < n; ++k) w[k] -= hij * vi[k];
            }
            const double h_next = std::sqrt(dot_f64(w.data(), w.data(), n));
            H[(size_t)(j + 1) * m + j] = h_next;
            if (h_next > 1e-15) {
                double* vj1 = V.data() + (size_t)(j + 1) * n;
                const double inv_h = 1.0 / h_next;
                for (int k = 0; k < n; ++k) vj1[k] = w[k] * inv_h;
            }

            /* Apply previous Givens rotations to column j of H */
            for (int i = 0; i < j; ++i) {
                const double t = cs[i] * H[(size_t)i * m + j] + sn[i] * H[(size_t)(i + 1) * m + j];
                H[(size_t)(i + 1) * m + j] = -sn[i] * H[(size_t)i * m + j] + cs[i] * H[(size_t)(i + 1) * m + j];
                H[(size_t)i * m + j] = t;
            }
            const double hjj = H[(size_t)j * m + j];
            const double hj1 = H[(size_t)(j + 1) * m + j];
            const double denom = std::hypot(hjj, hj1);
            if (denom > 0.0) {
                cs[j] = hjj / denom;
                sn[j] = hj1 / denom;
            } else {
                cs[j] = 1.0;
                sn[j] = 0.0;
            }
            H[(size_t)j * m + j] = cs[j] * hjj + sn[j] * hj1;
            H[(size_t)(j + 1) * m + j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];

            rel_res = std::fabs(g[j + 1]) / bnorm;
            if (rel_res <= tol) break;
        }

        /* Back-solve H[0:j_used, 0:j_used] * y = g[0:j_used] */
        std::vector<double> y(j_used, 0.0);
        for (int i = j_used - 1; i >= 0; --i) {
            double s = g[i];
            for (int k = i + 1; k < j_used; ++k) s -= H[(size_t)i * m + k] * y[k];
            const double diag = H[(size_t)i * m + i];
            y[i] = (std::fabs(diag) > 1e-30) ? (s / diag) : 0.0;
        }
        /* x += M^{-1} * V[:, 0:j_used] * y */
        for (int j = 0; j < j_used; ++j) {
            const double* vj = V.data() + (size_t)j * n;
            const double yj = y[j];
            for (int i = 0; i < n; ++i) x[i] += inv_diag[i] * vj[i] * yj;
        }

        if (rel_res <= tol) {
            if (out_iters) *out_iters = total_iters;
            if (out_res) *out_res = rel_res;
            return 0;
        }
    }

    if (out_iters) *out_iters = total_iters;
    if (out_res) *out_res = rel_res;
    return 1;
}

/* ============================================================================
 * 4. Adaptive ODE (Dormand-Prince RK45), Quadrature & Statistics
 * ============================================================================ */

AURA_API int aura_rk45_solve(
    aura_ode_rhs_fn rhs,
    void* user_data,
    int dim,
    double t0,
    double t1,
    const double* y0,
    double* y_out,
    double rtol,
    double atol,
    int max_steps,
    int* out_steps) {
    if (!rhs || !y0 || !y_out || dim <= 0 || max_steps <= 0) return -1;
    std::memcpy(y_out, y0, (size_t)dim * sizeof(double));
    if (t1 == t0) {
        if (out_steps) *out_steps = 0;
        return 0;
    }

    const double dir = (t1 > t0) ? 1.0 : -1.0;
    double t = t0;
    double h = 0.01 * (t1 - t0);
    if (std::fabs(h) > 0.1 * std::fabs(t1 - t0)) h = 0.1 * (t1 - t0);

    std::vector<double> k1(dim), k2(dim), k3(dim), k4(dim), k5(dim), k6(dim), k7(dim);
    std::vector<double> yt(dim), y5(dim);

    /* Dormand-Prince 5(4) coefficients */
    constexpr double a21 = 1.0 / 5.0;
    constexpr double a31 = 3.0 / 40.0,       a32 = 9.0 / 40.0;
    constexpr double a41 = 44.0 / 45.0,      a42 = -56.0 / 15.0,      a43 = 32.0 / 9.0;
    constexpr double a51 = 19372.0 / 6561.0, a52 = -25360.0 / 2187.0, a53 = 64448.0 / 6561.0, a54 = -212.0 / 729.0;
    constexpr double a61 = 9017.0 / 3168.0,  a62 = -355.0 / 33.0,     a63 = 46732.0 / 5247.0, a64 = 49.0 / 176.0, a65 = -5103.0 / 18656.0;
    constexpr double b1 = 35.0 / 384.0, b3 = 500.0 / 1113.0, b4 = 125.0 / 192.0, b5 = -2187.0 / 6784.0, b6 = 11.0 / 84.0;
    /* Error coefficients e_i = b_i - b*_i */
    constexpr double e1 = 71.0 / 57600.0, e3 = -71.0 / 16695.0, e4 = 71.0 / 1920.0,
                     e5 = -17253.0 / 339200.0, e6 = 22.0 / 525.0, e7 = -1.0 / 40.0;

    rhs(t, y_out, k1.data(), user_data);
    int steps = 0;

    while (dir * (t1 - t) > 1e-14 * (1.0 + std::fabs(t1)) && steps < max_steps) {
        if (dir * (t + h - t1) > 0.0) h = t1 - t;

        for (int i = 0; i < dim; ++i) yt[i] = y_out[i] + h * a21 * k1[i];
        rhs(t + 0.2 * h, yt.data(), k2.data(), user_data);

        for (int i = 0; i < dim; ++i) yt[i] = y_out[i] + h * (a31 * k1[i] + a32 * k2[i]);
        rhs(t + 0.3 * h, yt.data(), k3.data(), user_data);

        for (int i = 0; i < dim; ++i) yt[i] = y_out[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        rhs(t + 0.8 * h, yt.data(), k4.data(), user_data);

        for (int i = 0; i < dim; ++i) yt[i] = y_out[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        rhs(t + (8.0 / 9.0) * h, yt.data(), k5.data(), user_data);

        for (int i = 0; i < dim; ++i) yt[i] = y_out[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        rhs(t + h, yt.data(), k6.data(), user_data);

        for (int i = 0; i < dim; ++i) {
            y5[i] = y_out[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i]);
        }
        rhs(t + h, y5.data(), k7.data(), user_data);

        double err2 = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double ei = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
            const double sc = atol + rtol * std::max(std::fabs(y_out[i]), std::fabs(y5[i]));
            const double r = ei / sc;
            err2 += r * r;
        }
        const double err = std::sqrt(err2 / (double)dim);

        if (err <= 1.0) {
            t += h;
            std::memcpy(y_out, y5.data(), (size_t)dim * sizeof(double));
            k1.swap(k7); /* FSAL property */
            ++steps;
            const double factor = (err == 0.0) ? 5.0 : std::min(5.0, std::max(0.2, 0.9 * std::pow(err, -0.2)));
            h *= factor;
        } else {
            const double factor = std::max(0.1, std::min(0.5, 0.9 * std::pow(err, -0.25)));
            h *= factor;
        }
    }

    if (out_steps) *out_steps = steps;
    return (dir * (t1 - t) <= 1e-12 * (1.0 + std::fabs(t1))) ? 0 : 1;
}

AURA_API int aura_quad_gl(
    aura_integrand_fn f,
    void* user_data,
    double a,
    double b,
    double tol,
    int max_depth,
    double* out_val,
    double* out_err) {
    if (!f || !out_val) return -1;
    if (tol <= 0.0) tol = 1e-12;
    if (max_depth <= 0) max_depth = 20;
    double val = 0.0, err = 0.0;
    quad_adaptive(f, user_data, a, b, tol, 0, max_depth, val, err);
    *out_val = val;
    if (out_err) *out_err = err;
    return 0;
}

AURA_API void aura_stats_f64(const double* x, int n, aura_stats_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!x || n <= 0) return;

    /* Neumaier compensated sum + Welford variance + scaled L2 norm */
    double sum = 0.0, comp = 0.0;
    double mean = 0.0, m2 = 0.0;
    double minv = x[0], maxv = x[0];
    double scale = 0.0, ssq = 1.0;

    for (int i = 0; i < n; ++i) {
        const double v = x[i];
        /* Neumaier sum */
        const double t = sum + v;
        if (std::fabs(sum) >= std::fabs(v)) {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
        /* Welford online mean/variance */
        const double delta = v - mean;
        mean += delta / (double)(i + 1);
        m2 += delta * (v - mean);
        /* Min / max */
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
        /* Overflow-safe L2 norm */
        const double av = std::fabs(v);
        if (av > 0.0) {
            if (scale < av) {
                const double r = scale / av;
                ssq = 1.0 + ssq * r * r;
                scale = av;
            } else {
                const double r = av / scale;
                ssq += r * r;
            }
        }
    }

    out->sum = sum + comp;
    out->mean = out->sum / (double)n;
    out->variance = m2 / (double)n;
    out->std_dev = std::sqrt(out->variance);
    out->min_val = minv;
    out->max_val = maxv;
    out->l2_norm = scale * std::sqrt(ssq);
}

} /* extern "C" */
