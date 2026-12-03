#include "aura.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// ============================================================================
// Internal helpers: Dense Cholesky, Box/Simplex Projection
// ============================================================================

bool cholesky_factor(int n, const double* A, std::vector<double>& L) {
    L.assign((size_t)n * (size_t)n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) {
                s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            }
            if (i == j) {
                if (s <= 1e-15) return false;
                L[(size_t)i * n + j] = std::sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    return true;
}

void cholesky_solve(int n, const std::vector<double>& L, const double* rhs, double* x) {
    for (int i = 0; i < n; ++i) {
        double s = rhs[i];
        for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = x[i];
        for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
}

void project_box_sum(int n, const double* v, const double* lb, const double* ub,
                     int use_sum_eq, double eq_sum, double* out) {
    if (!use_sum_eq) {
        for (int i = 0; i < n; ++i) {
            double val = v[i];
            if (lb && val < lb[i]) val = lb[i];
            if (ub && val > ub[i]) val = ub[i];
            out[i] = val;
        }
        return;
    }
    double lo = -1e18, hi = 1e18;
    double l_min = 1e18, u_max = -1e18;
    for (int i = 0; i < n; ++i) {
        double li = lb ? lb[i] : -1e9;
        double ui = ub ? ub[i] : 1e9;
        l_min = std::min(l_min, v[i] - ui);
        u_max = std::max(u_max, v[i] - li);
    }
    lo = l_min - 1.0;
    hi = u_max + 1.0;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (lo + hi);
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            double val = v[i] - mid;
            if (lb && val < lb[i]) val = lb[i];
            if (ub && val > ub[i]) val = ub[i];
            s += val;
        }
        if (s > eq_sum) lo = mid;
        else hi = mid;
    }
    double lam = 0.5 * (lo + hi);
    for (int i = 0; i < n; ++i) {
        double val = v[i] - lam;
        if (lb && val < lb[i]) val = lb[i];
        if (ub && val > ub[i]) val = ub[i];
        out[i] = val;
    }
}

// ============================================================================
// Standard normal PDF / CDF for Implied Volatility
// ============================================================================
inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}
inline double norm_pdf(double x) {
    return 0.39894228040143267794 * std::exp(-0.5 * x * x);
}

// ============================================================================
// BN254 Scalar Field Fr Arithmetic (256-bit Montgomery)
// r = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001
// ============================================================================
struct Fr {
    uint64_t d[4];
};

static constexpr uint64_t FR_MOD[4] = {
    0x43e1f593f0000001ULL,
    0x2833e84879b97091ULL,
    0xb85045b68181585dULL,
    0x30644e72e131a029ULL
};
// R^2 mod r (where R = 2^256)
static constexpr uint64_t FR_R2[4] = {
    0x1bb8e645ae216da7ULL,
    0x53fe3ab1e35c59e3ULL,
    0x8c49833d53bb8085ULL,
    0x0216d0b17f4e44a5ULL
};
// -r^{-1} mod 2^64
static constexpr uint64_t FR_INV = 0xc2e1f593efffffffULL;

inline bool fr_gte_mod(const uint64_t a[4]) {
    for (int i = 3; i >= 0; --i) {
        if (a[i] > FR_MOD[i]) return true;
        if (a[i] < FR_MOD[i]) return false;
    }
    return true;
}

inline void fr_sub_mod(uint64_t a[4]) {
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 sub = (unsigned __int128)FR_MOD[i] + borrow;
        if ((unsigned __int128)a[i] >= sub) {
            a[i] = (uint64_t)((unsigned __int128)a[i] - sub);
            borrow = 0;
        } else {
            a[i] = (uint64_t)(((unsigned __int128)1 << 64) + a[i] - sub);
            borrow = 1;
        }
    }
}

inline Fr fr_add(const Fr& a, const Fr& b) {
    Fr r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.d[i] + b.d[i] + carry;
        r.d[i] = (uint64_t)s;
        carry = s >> 64;
    }
    if (carry || fr_gte_mod(r.d)) fr_sub_mod(r.d);
    return r;
}

inline Fr fr_sub(const Fr& a, const Fr& b) {
    Fr r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 sub = (unsigned __int128)b.d[i] + borrow;
        if ((unsigned __int128)a.d[i] >= sub) {
            r.d[i] = (uint64_t)((unsigned __int128)a.d[i] - sub);
            borrow = 0;
        } else {
            r.d[i] = (uint64_t)(((unsigned __int128)1 << 64) + a.d[i] - sub);
            borrow = 1;
        }
    }
    if (borrow) {
        unsigned __int128 carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 s = (unsigned __int128)r.d[i] + FR_MOD[i] + carry;
            r.d[i] = (uint64_t)s;
            carry = s >> 64;
        }
    }
    return r;
}

inline Fr fr_mont_mul(const Fr& a, const Fr& b) {
    uint64_t t[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 p = (unsigned __int128)a.d[i] * b.d[j] + t[j] + carry;
            t[j] = (uint64_t)p;
            carry = p >> 64;
        }
        unsigned __int128 hi = (unsigned __int128)t[4] + carry;
        t[4] = (uint64_t)hi;
        uint64_t extra = (uint64_t)(hi >> 64);

        uint64_t m = t[0] * FR_INV;
        unsigned __int128 c2 = ((unsigned __int128)m * FR_MOD[0] + t[0]) >> 64;
        for (int j = 1; j < 4; ++j) {
            unsigned __int128 p = (unsigned __int128)m * FR_MOD[j] + t[j] + c2;
            t[j - 1] = (uint64_t)p;
            c2 = p >> 64;
        }
        unsigned __int128 s = (unsigned __int128)t[4] + c2;
        t[3] = (uint64_t)s;
        t[4] = extra + (uint64_t)(s >> 64);
    }
    Fr out;
    for (int i = 0; i < 4; ++i) out.d[i] = t[i];
    if (t[4] || fr_gte_mod(out.d)) fr_sub_mod(out.d);
    return out;
}

inline Fr fr_to_mont(const Fr& a) {
    Fr r2 = {{FR_R2[0], FR_R2[1], FR_R2[2], FR_R2[3]}};
    return fr_mont_mul(a, r2);
}

inline Fr fr_from_mont(const Fr& a) {
    Fr one = {{1, 0, 0, 0}};
    return fr_mont_mul(a, one);
}

// ============================================================================
// BLAKE3 Reference Implementation (Official IV, 7 rounds, multi-chunk tree)
// ============================================================================
static constexpr uint32_t B3_IV[8] = {
    0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
    0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U
};
static constexpr uint8_t B3_MSG_PERM[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
};
static constexpr uint32_t B3_CHUNK_START = 1U << 0;
static constexpr uint32_t B3_CHUNK_END   = 1U << 1;
static constexpr uint32_t B3_PARENT      = 1U << 2;
static constexpr uint32_t B3_ROOT        = 1U << 3;

inline uint32_t b3_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

inline void b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = b3_rotr(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = b3_rotr(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = b3_rotr(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = b3_rotr(s[b] ^ s[c], 7);
}

inline void b3_round(uint32_t s[16], const uint32_t m[16]) {
    b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    b3_g(s, 3, 4,  9, 14, m[14], m[15]);
}

void b3_compress(const uint32_t cv[8], const uint32_t block_words[16],
                 uint64_t counter, uint32_t block_len, uint32_t flags,
                 uint32_t out[16]) {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        (uint32_t)counter, (uint32_t)(counter >> 32), block_len, flags
    };
    uint32_t m[16];
    std::memcpy(m, block_words, 64);
    for (int r = 0; r < 7; ++r) {
        b3_round(s, m);
        if (r < 6) {
            uint32_t perm[16];
            for (int i = 0; i < 16; ++i) perm[i] = m[B3_MSG_PERM[i]];
            std::memcpy(m, perm, 64);
        }
    }
    for (int i = 0; i < 8; ++i) {
        out[i] = s[i] ^ s[i + 8];
        out[i + 8] = s[i + 8] ^ cv[i];
    }
}

inline uint32_t load_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline void store_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

void b3_hash_one(const uint8_t* data, size_t len, uint8_t out_hash[32]) {
    struct Node {
        uint32_t cv[8];
        uint32_t block[16];
        uint64_t counter;
        uint32_t block_len;
        uint32_t flags;
    };
    auto node_cv = [](const Node& nd, uint32_t dst[8]) {
        uint32_t tmp[16];
        b3_compress(nd.cv, nd.block, nd.counter, nd.block_len, nd.flags, tmp);
        std::memcpy(dst, tmp, 32);
    };
    auto make_parent = [](const uint32_t left[8], const uint32_t right[8]) -> Node {
        Node nd;
        std::memcpy(nd.cv, B3_IV, 32);
        std::memcpy(nd.block, left, 32);
        std::memcpy(nd.block + 8, right, 32);
        nd.counter = 0;
        nd.block_len = 64;
        nd.flags = B3_PARENT;
        return nd;
    };

    uint32_t cv_stack[54][8];
    int stack_len = 0;
    size_t pos = 0;
    uint64_t chunk_idx = 0;

    auto chunk_output = [&](const uint8_t* chunk_data, size_t chunk_len, uint64_t cidx) -> Node {
        uint32_t cv[8];
        std::memcpy(cv, B3_IV, 32);
        size_t offset = 0;
        int blk_idx = 0;
        while (true) {
            size_t take = std::min((size_t)64, chunk_len - offset);
            uint8_t buf[64];
            std::memset(buf, 0, 64);
            if (take > 0) std::memcpy(buf, chunk_data + offset, take);
            uint32_t bw[16];
            for (int i = 0; i < 16; ++i) bw[i] = load_le32(buf + 4 * i);
            uint32_t flags = (blk_idx == 0) ? B3_CHUNK_START : 0U;
            bool is_last = (offset + take >= chunk_len);
            if (is_last) {
                Node nd;
                std::memcpy(nd.cv, cv, 32);
                std::memcpy(nd.block, bw, 64);
                nd.counter = cidx;
                nd.block_len = (uint32_t)take;
                nd.flags = flags | B3_CHUNK_END;
                return nd;
            }
            uint32_t out16[16];
            b3_compress(cv, bw, cidx, (uint32_t)take, flags, out16);
            std::memcpy(cv, out16, 32);
            offset += take;
            blk_idx++;
        }
    };

    if (len <= 1024) {
        Node root = chunk_output(data, len, 0);
        uint32_t out16[16];
        b3_compress(root.cv, root.block, root.counter, root.block_len, root.flags | B3_ROOT, out16);
        for (int i = 0; i < 8; ++i) store_le32(out_hash + 4 * i, out16[i]);
        return;
    }

    while (len - pos > 1024) {
        Node nd = chunk_output(data + pos, 1024, chunk_idx);
        uint32_t new_cv[8];
        node_cv(nd, new_cv);
        uint64_t total_chunks = chunk_idx + 1;
        while ((total_chunks & 1ULL) == 0ULL && stack_len > 0) {
            Node p = make_parent(cv_stack[stack_len - 1], new_cv);
            stack_len--;
            node_cv(p, new_cv);
            total_chunks >>= 1;
        }
        std::memcpy(cv_stack[stack_len++], new_cv, 32);
        pos += 1024;
        chunk_idx++;
    }
    Node cur = chunk_output(data + pos, len - pos, chunk_idx);
    while (stack_len > 0) {
        uint32_t right_cv[8];
        node_cv(cur, right_cv);
        cur = make_parent(cv_stack[stack_len - 1], right_cv);
        stack_len--;
    }
    uint32_t out16[16];
    b3_compress(cur.cv, cur.block, cur.counter, cur.block_len, cur.flags | B3_ROOT, out16);
    for (int i = 0; i < 8; ++i) store_le32(out_hash + 4 * i, out16[i]);
}

// ============================================================================
// Bilinear image sampling for Pyramidal Optical Flow
// ============================================================================
inline float sample_gray(const std::vector<float>& img, int w, int h, float x, float y) {
    if (x < 0.0f) x = 0.0f;
    if (y < 0.0f) y = 0.0f;
    if (x > (float)(w - 1)) x = (float)(w - 1);
    if (y > (float)(h - 1)) y = (float)(h - 1);
    int x0 = (int)x, y0 = (int)y;
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    float v00 = img[(size_t)y0 * w + x0];
    float v10 = img[(size_t)y0 * w + x1];
    float v01 = img[(size_t)y1 * w + x0];
    float v11 = img[(size_t)y1 * w + x1];
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
           (v01 * (1.0f - fx) + v11 * fx) * fy;
}

} // anonymous namespace

extern "C" {

// ============================================================================
// 1. Box / Simplex-Constrained Convex QP Solver via ADMM + Cached Cholesky
// ============================================================================
AURA_API int aura_opt_qp_admm(
    int n,
    const double* P,
    const double* q,
    const double* lb,
    const double* ub,
    int use_sum_eq,
    double eq_sum,
    double rho,
    int max_iter,
    double tol,
    double* out_x,
    double* out_obj,
    int* out_iters) {
    if (n <= 0 || !P || !q || !out_x) return -1;
    if (rho <= 0.0) rho = 1.0;
    if (max_iter <= 0) max_iter = 2000;
    if (tol <= 0.0) tol = 1e-8;

    std::vector<double> M((size_t)n * (size_t)n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            M[(size_t)i * n + j] = 0.5 * (P[(size_t)i * n + j] + P[(size_t)j * n + i]);
        }
        M[(size_t)i * n + i] += rho;
    }
    std::vector<double> L;
    if (!cholesky_factor(n, M.data(), L)) {
        // Add small jitter if near-singular
        for (int i = 0; i < n; ++i) M[(size_t)i * n + i] += 1e-8;
        if (!cholesky_factor(n, M.data(), L)) return -2;
    }

    std::vector<double> x(n, 0.0), z(n, 0.0), z_prev(n, 0.0), u(n, 0.0), rhs(n, 0.0), v(n, 0.0);
    project_box_sum(n, x.data(), lb, ub, use_sum_eq, eq_sum, z.data());

    int it = 0;
    for (it = 1; it <= max_iter; ++it) {
        for (int i = 0; i < n; ++i) rhs[i] = rho * (z[i] - u[i]) - q[i];
        cholesky_solve(n, L, rhs.data(), x.data());

        z_prev = z;
        for (int i = 0; i < n; ++i) v[i] = x[i] + u[i];
        project_box_sum(n, v.data(), lb, ub, use_sum_eq, eq_sum, z.data());

        double r_norm2 = 0.0, s_norm2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double r = x[i] - z[i];
            u[i] += r;
            r_norm2 += r * r;
            double dz = z[i] - z_prev[i];
            s_norm2 += dz * dz;
        }
        if (std::sqrt(r_norm2) <= tol && rho * std::sqrt(s_norm2) <= tol) break;
    }

    for (int i = 0; i < n; ++i) out_x[i] = z[i];
    double obj = 0.0;
    for (int i = 0; i < n; ++i) {
        double px = 0.0;
        for (int j = 0; j < n; ++j) px += P[(size_t)i * n + j] * z[j];
        obj += 0.5 * z[i] * px + q[i] * z[i];
    }
    if (out_obj) *out_obj = obj;
    if (out_iters) *out_iters = it;
    return 0;
}

// ============================================================================
// 2. Natural Cubic Spline Fitting & OpenMP Batch Evaluation
// ============================================================================
AURA_API int aura_sci_interp_cubic_spline(
    int n_knots,
    const double* x,
    const double* y,
    int n_eval,
    const double* xq,
    double* out_y,
    double* out_dy) {
    if (n_knots < 2 || !x || !y || n_eval < 0 || (n_eval > 0 && (!xq || !out_y))) return -1;
    std::vector<double> h(n_knots - 1);
    for (int i = 0; i < n_knots - 1; ++i) {
        h[i] = x[i + 1] - x[i];
        if (h[i] <= 0.0) return -2;
    }

    std::vector<double> m(n_knots, 0.0);
    if (n_knots > 2) {
        int k = n_knots - 2;
        std::vector<double> a(k), b(k), c(k), rhs(k);
        for (int i = 0; i < k; ++i) {
            a[i] = h[i];
            b[i] = 2.0 * (h[i] + h[i + 1]);
            c[i] = h[i + 1];
            rhs[i] = 6.0 * ((y[i + 2] - y[i + 1]) / h[i + 1] - (y[i + 1] - y[i]) / h[i]);
        }
        // Thomas algorithm
        for (int i = 1; i < k; ++i) {
            double w = a[i] / b[i - 1];
            b[i] -= w * c[i - 1];
            rhs[i] -= w * rhs[i - 1];
        }
        m[k] = rhs[k - 1] / b[k - 1];
        for (int i = k - 2; i >= 0; --i) {
            m[i + 1] = (rhs[i] - c[i] * m[i + 2]) / b[i];
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < n_eval; ++j) {
        double qv = xq[j];
        int idx;
        if (qv <= x[0]) idx = 0;
        else if (qv >= x[n_knots - 1]) idx = n_knots - 2;
        else {
            auto it = std::upper_bound(x, x + n_knots, qv);
            idx = (int)(it - x) - 1;
            if (idx < 0) idx = 0;
            if (idx >= n_knots - 1) idx = n_knots - 2;
        }
        double hi = h[idx];
        double t = qv - x[idx];
        double u = x[idx + 1] - qv;
        double val = (m[idx] * u * u * u + m[idx + 1] * t * t * t) / (6.0 * hi)
                   + (y[idx] / hi - m[idx] * hi / 6.0) * u
                   + (y[idx + 1] / hi - m[idx + 1] * hi / 6.0) * t;
        out_y[j] = val;
        if (out_dy) {
            double dval = (-m[idx] * u * u + m[idx + 1] * t * t) / (2.0 * hi)
                        + (y[idx + 1] - y[idx]) / hi
                        - (m[idx + 1] - m[idx]) * hi / 6.0;
            out_dy[j] = dval;
        }
    }
    return 0;
}

// ============================================================================
// 3. Safeguarded Newton-Raphson + Bisection Implied Volatility Batch Solver
// ============================================================================
AURA_API int aura_fin_implied_vol_batch(
    int n,
    const double* spot,
    const double* strike,
    const double* r,
    const double* q,
    const double* T,
    const double* mkt_price,
    const int32_t* is_call,
    double init_guess,
    double tol,
    int max_iter,
    double* out_iv) {
    if (n <= 0 || !spot || !strike || !r || !q || !T || !mkt_price || !is_call || !out_iv) return -1;
    if (tol <= 0.0) tol = 1e-10;
    if (max_iter <= 0) max_iter = 60;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        double S = spot[i], K = strike[i], ri = r[i], qi = q[i], ti = T[i], mp = mkt_price[i];
        int call = is_call[i];
        if (S <= 0.0 || K <= 0.0 || ti <= 0.0 || mp <= 0.0) {
            out_iv[i] = 0.0;
            continue;
        }
        double disc_q = std::exp(-qi * ti);
        double disc_r = std::exp(-ri * ti);
        double sqrt_t = std::sqrt(ti);
        double lo = 1e-6, hi = 5.0;
        double sigma = (init_guess > 1e-4 && init_guess < 4.5) ? init_guess
                       : std::min(2.0, std::max(0.05, std::sqrt(2.0 * 3.14159265358979323846 / ti) * (mp / S)));

        auto bs_price_vega = [&](double sig, double& price, double& vega) {
            double st = sig * sqrt_t;
            double d1 = (std::log(S / K) + (ri - qi + 0.5 * sig * sig) * ti) / st;
            double d2 = d1 - st;
            if (call) {
                price = S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2);
            } else {
                price = K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1);
            }
            vega = S * disc_q * norm_pdf(d1) * sqrt_t;
        };

        for (int it = 0; it < max_iter; ++it) {
            double p = 0.0, vega = 0.0;
            bs_price_vega(sigma, p, vega);
            double diff = p - mp;
            if (diff < 0.0) lo = sigma;
            else hi = sigma;
            double step_s = (vega > 1e-14) ? (diff / vega) : (sigma - 0.5 * (lo + hi));
            if (std::fabs(diff) <= tol && std::fabs(step_s) <= tol) break;
            double next_s = (vega > 1e-14) ? (sigma - step_s) : 0.5 * (lo + hi);
            if (next_s <= lo || next_s >= hi || !std::isfinite(next_s)) {
                next_s = 0.5 * (lo + hi);
            }
            if (std::fabs(next_s - sigma) <= tol * 0.1 && (hi - lo) <= tol * 10.0) {
                sigma = next_s;
                break;
            }
            sigma = next_s;
        }
        out_iv[i] = sigma;
    }
    return 0;
}

// ============================================================================
// 4. Markowitz Mean-Variance Efficient Frontier (via ADMM Simplex+Box QP)
// ============================================================================
AURA_API int aura_fin_markowitz_frontier(
    int n_assets,
    const double* mu,
    const double* cov,
    int n_portfolios,
    const double* risk_aversions,
    double w_min,
    double w_max,
    double rf,
    double* out_weights,
    double* out_ret,
    double* out_vol,
    double* out_sharpe) {
    if (n_assets <= 0 || !mu || !cov || n_portfolios <= 0 || !risk_aversions || !out_weights) return -1;
    std::vector<double> lb(n_assets, w_min), ub(n_assets, w_max);
    double tr = 0.0;
    for (int i = 0; i < n_assets; ++i) tr += cov[(size_t)i * n_assets + i];
    double rho = std::max(1e-4, tr / (double)n_assets);

    for (int p = 0; p < n_portfolios; ++p) {
        double gamma = std::max(1e-6, risk_aversions[p]);
        std::vector<double> P((size_t)n_assets * (size_t)n_assets);
        std::vector<double> q(n_assets);
        for (int i = 0; i < n_assets * n_assets; ++i) P[i] = gamma * cov[i];
        for (int i = 0; i < n_assets; ++i) q[i] = -mu[i];
        double* w = out_weights + (size_t)p * n_assets;
        int iters = 0;
        double obj = 0.0;
        aura_opt_qp_admm(n_assets, P.data(), q.data(), lb.data(), ub.data(),
                         1, 1.0, rho * gamma, 3000, 1e-9, w, &obj, &iters);
        double ret = 0.0, var = 0.0;
        for (int i = 0; i < n_assets; ++i) {
            ret += w[i] * mu[i];
            for (int j = 0; j < n_assets; ++j) var += w[i] * cov[(size_t)i * n_assets + j] * w[j];
        }
        double vol = std::sqrt(std::max(var, 0.0));
        if (out_ret) out_ret[p] = ret;
        if (out_vol) out_vol[p] = vol;
        if (out_sharpe) out_sharpe[p] = (vol > 1e-12) ? (ret - rf) / vol : 0.0;
    }
    return 0;
}

// ============================================================================
// 5. Product Quantization (PQ-M x K) Codebook + ADC Search
// ============================================================================
AURA_API int aura_vec_pq_build_search_f32(
    int n_db,
    int n_q,
    int dim,
    int k,
    int n_sub,
    int ks,
    int kmeans_iters,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists) {
    if (n_db <= 0 || n_q <= 0 || dim <= 0 || k <= 0 || n_sub <= 0 || (dim % n_sub) != 0) return -1;
    if (ks <= 1 || ks > 256) return -2;
    if (k > n_db) k = n_db;
    int dsub = dim / n_sub;
    if (kmeans_iters <= 0) kmeans_iters = 12;

    std::vector<float> centroids((size_t)n_sub * ks * dsub, 0.0f);
    std::vector<uint8_t> codes((size_t)n_db * n_sub, 0);

    // Train M independent subspace codebooks in parallel
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int m = 0; m < n_sub; ++m) {
        float* C = centroids.data() + (size_t)m * ks * dsub;
        // Deterministic spread initialization
        for (int c = 0; c < ks; ++c) {
            int idx = (int)(((int64_t)c * n_db) / ks) % n_db;
            const float* src = db + (size_t)idx * dim + (size_t)m * dsub;
            std::memcpy(C + (size_t)c * dsub, src, (size_t)dsub * sizeof(float));
        }
        std::vector<int> assign(n_db, 0);
        std::vector<float> sum((size_t)ks * dsub, 0.0f);
        std::vector<int> cnt(ks, 0);

        for (int it = 0; it < kmeans_iters; ++it) {
            std::fill(sum.begin(), sum.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int i = 0; i < n_db; ++i) {
                const float* v = db + (size_t)i * dim + (size_t)m * dsub;
                int best_c = 0;
                float best_d = std::numeric_limits<float>::max();
                for (int c = 0; c < ks; ++c) {
                    const float* cc = C + (size_t)c * dsub;
                    float d2 = 0.0f;
                    for (int d = 0; d < dsub; ++d) {
                        float diff = v[d] - cc[d];
                        d2 += diff * diff;
                    }
                    if (d2 < best_d) {
                        best_d = d2;
                        best_c = c;
                    }
                }
                assign[i] = best_c;
                cnt[best_c]++;
                float* sc = sum.data() + (size_t)best_c * dsub;
                for (int d = 0; d < dsub; ++d) sc[d] += v[d];
            }
            for (int c = 0; c < ks; ++c) {
                if (cnt[c] > 0) {
                    float inv = 1.0f / (float)cnt[c];
                    float* cc = C + (size_t)c * dsub;
                    const float* sc = sum.data() + (size_t)c * dsub;
                    for (int d = 0; d < dsub; ++d) cc[d] = sc[d] * inv;
                }
            }
        }
        for (int i = 0; i < n_db; ++i) {
            codes[(size_t)i * n_sub + m] = (uint8_t)assign[i];
        }
    }

    // Asymmetric Distance Computation (ADC) batch query
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int qi = 0; qi < n_q; ++qi) {
        const float* qv = queries + (size_t)qi * dim;
        std::vector<float> lut((size_t)n_sub * ks, 0.0f);
        for (int m = 0; m < n_sub; ++m) {
            const float* qsub = qv + (size_t)m * dsub;
            const float* C = centroids.data() + (size_t)m * ks * dsub;
            float* lutm = lut.data() + (size_t)m * ks;
            for (int c = 0; c < ks; ++c) {
                const float* cc = C + (size_t)c * dsub;
                float d2 = 0.0f;
                for (int d = 0; d < dsub; ++d) {
                    float diff = qsub[d] - cc[d];
                    d2 += diff * diff;
                }
                lutm[c] = d2;
            }
        }

        using Pair = std::pair<float, int>;
        std::priority_queue<Pair> heap;
        for (int i = 0; i < n_db; ++i) {
            const uint8_t* code = codes.data() + (size_t)i * n_sub;
            float dist = 0.0f;
            for (int m = 0; m < n_sub; ++m) {
                dist += lut[(size_t)m * ks + code[m]];
            }
            if ((int)heap.size() < k) {
                heap.push({dist, i});
            } else if (dist < heap.top().first) {
                heap.pop();
                heap.push({dist, i});
            }
        }
        for (int r = k - 1; r >= 0; --r) {
            out_dists[(size_t)qi * k + r] = heap.top().first;
            out_ids[(size_t)qi * k + r] = heap.top().second;
            heap.pop();
        }
    }
    return 0;
}

// ============================================================================
// 6. zkSNARK KZG Polynomial Commitment & Opening Proof on BN254 G1
// ============================================================================
AURA_API int aura_zk_kzg_commit_bn254(
    int n_coeffs,
    const uint64_t* srs_x,
    const uint64_t* srs_y,
    const uint64_t* coeffs,
    int window_bits,
    uint64_t out_x[4],
    uint64_t out_y[4],
    int* out_is_inf) {
    return aura_zk_msm_bn254(n_coeffs, srs_x, srs_y, coeffs, window_bits, out_x, out_y, out_is_inf);
}

AURA_API int aura_zk_kzg_open_bn254(
    int n_coeffs,
    const uint64_t* srs_x,
    const uint64_t* srs_y,
    const uint64_t* coeffs,
    const uint64_t z_point[4],
    int window_bits,
    uint64_t out_eval[4],
    uint64_t out_proof_x[4],
    uint64_t out_proof_y[4],
    int* out_proof_is_inf) {
    if (n_coeffs <= 0 || !srs_x || !srs_y || !coeffs || !z_point || !out_eval || !out_proof_x || !out_proof_y) return -1;

    Fr z_raw;
    for (int j = 0; j < 4; ++j) z_raw.d[j] = z_point[j];
    while (fr_gte_mod(z_raw.d)) fr_sub_mod(z_raw.d);
    Fr z_m = fr_to_mont(z_raw);

    if (n_coeffs == 1) {
        for (int j = 0; j < 4; ++j) {
            out_eval[j] = coeffs[j];
            out_proof_x[j] = 0;
            out_proof_y[j] = 0;
        }
        if (out_proof_is_inf) *out_proof_is_inf = 1;
        return 0;
    }

    // Synthetic division (Ruffini's rule) from highest degree down:
    // q_{d-1} = c_d, q_{i-1} = c_i + z * q_i, eval = c_0 + z * q_0
    int deg = n_coeffs - 1;
    std::vector<uint64_t> q_coeffs((size_t)deg * 4, 0);

    Fr acc;
    for (int j = 0; j < 4; ++j) acc.d[j] = coeffs[(size_t)deg * 4 + j];
    while (fr_gte_mod(acc.d)) fr_sub_mod(acc.d);
    Fr acc_m = fr_to_mont(acc);

    for (int i = deg - 1; i >= 0; --i) {
        Fr q_std = fr_from_mont(acc_m);
        for (int j = 0; j < 4; ++j) q_coeffs[(size_t)i * 4 + j] = q_std.d[j];

        Fr ci;
        for (int j = 0; j < 4; ++j) ci.d[j] = coeffs[(size_t)i * 4 + j];
        while (fr_gte_mod(ci.d)) fr_sub_mod(ci.d);
        Fr ci_m = fr_to_mont(ci);
        acc_m = fr_add(ci_m, fr_mont_mul(acc_m, z_m));
    }

    Fr eval_std = fr_from_mont(acc_m);
    for (int j = 0; j < 4; ++j) out_eval[j] = eval_std.d[j];

    return aura_zk_msm_bn254(deg, srs_x, srs_y, q_coeffs.data(), window_bits,
                             out_proof_x, out_proof_y, out_proof_is_inf);
}

// ============================================================================
// 7. BLAKE3 Cryptographic Hash Batch (OpenMP)
// ============================================================================
AURA_API int aura_crypto_blake3_batch(
    int n_msgs,
    const uint8_t* const* msgs,
    const int32_t* msg_lens,
    uint8_t* out_digests) {
    if (n_msgs <= 0 || !msgs || !msg_lens || !out_digests) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int i = 0; i < n_msgs; ++i) {
        b3_hash_one(msgs[i], (size_t)std::max(0, (int)msg_lens[i]), out_digests + (size_t)i * 32);
    }
    return 0;
}

// ============================================================================
// 8. Pyramidal Lucas-Kanade Dense Optical Flow (OpenMP)
// ============================================================================
AURA_API int aura_vid_optical_flow_lk(
    int w, int h,
    const float* img0_gray,
    const float* img1_gray,
    int n_levels,
    int win_r,
    int n_iters,
    float* out_u,
    float* out_v) {
    if (w < 4 || h < 4 || !img0_gray || !img1_gray || !out_u || !out_v) return -1;
    if (n_levels < 1) n_levels = 1;
    if (n_levels > 6) n_levels = 6;
    if (win_r < 1) win_r = 2;
    if (n_iters < 1) n_iters = 5;

    std::vector<std::vector<float>> pyr0(n_levels), pyr1(n_levels);
    std::vector<int> pw(n_levels), ph(n_levels);
    pw[0] = w; ph[0] = h;
    pyr0[0].assign(img0_gray, img0_gray + (size_t)w * h);
    pyr1[0].assign(img1_gray, img1_gray + (size_t)w * h);

    for (int lv = 1; lv < n_levels; ++lv) {
        int cw = std::max(4, pw[lv - 1] / 2);
        int ch = std::max(4, ph[lv - 1] / 2);
        pw[lv] = cw; ph[lv] = ch;
        pyr0[lv].resize((size_t)cw * ch);
        pyr1[lv].resize((size_t)cw * ch);
        int ow = pw[lv - 1], oh = ph[lv - 1];
        for (int y = 0; y < ch; ++y) {
            int sy = std::min(2 * y, oh - 1);
            int sy1 = std::min(2 * y + 1, oh - 1);
            for (int x = 0; x < cw; ++x) {
                int sx = std::min(2 * x, ow - 1);
                int sx1 = std::min(2 * x + 1, ow - 1);
                pyr0[lv][(size_t)y * cw + x] = 0.25f * (
                    pyr0[lv - 1][(size_t)sy * ow + sx] + pyr0[lv - 1][(size_t)sy * ow + sx1] +
                    pyr0[lv - 1][(size_t)sy1 * ow + sx] + pyr0[lv - 1][(size_t)sy1 * ow + sx1]);
                pyr1[lv][(size_t)y * cw + x] = 0.25f * (
                    pyr1[lv - 1][(size_t)sy * ow + sx] + pyr1[lv - 1][(size_t)sy * ow + sx1] +
                    pyr1[lv - 1][(size_t)sy1 * ow + sx] + pyr1[lv - 1][(size_t)sy1 * ow + sx1]);
            }
        }
    }

    std::vector<float> flow_u((size_t)pw[n_levels - 1] * ph[n_levels - 1], 0.0f);
    std::vector<float> flow_v((size_t)pw[n_levels - 1] * ph[n_levels - 1], 0.0f);

    for (int lv = n_levels - 1; lv >= 0; --lv) {
        int cw = pw[lv], ch = ph[lv];
        if (lv < n_levels - 1) {
            int nw = pw[lv + 1], nh = ph[lv + 1];
            std::vector<float> up_u((size_t)cw * ch), up_v((size_t)cw * ch);
            float sx = (float)nw / (float)cw;
            float sy = (float)nh / (float)ch;
            for (int y = 0; y < ch; ++y) {
                for (int x = 0; x < cw; ++x) {
                    up_u[(size_t)y * cw + x] = 2.0f * sample_gray(flow_u, nw, nh, x * sx, y * sy);
                    up_v[(size_t)y * cw + x] = 2.0f * sample_gray(flow_v, nw, nh, x * sx, y * sy);
                }
            }
            flow_u.swap(up_u);
            flow_v.swap(up_v);
        }

        const auto& I0 = pyr0[lv];
        const auto& I1 = pyr1[lv];
        std::vector<float> Ix((size_t)cw * ch, 0.0f), Iy((size_t)cw * ch, 0.0f);
        for (int y = 1; y < ch - 1; ++y) {
            for (int x = 1; x < cw - 1; ++x) {
                Ix[(size_t)y * cw + x] = 0.5f * (I0[(size_t)y * cw + (x + 1)] - I0[(size_t)y * cw + (x - 1)]);
                Iy[(size_t)y * cw + x] = 0.5f * (I0[(size_t)(y + 1) * cw + x] - I0[(size_t)(y - 1) * cw + x]);
            }
        }

        for (int it = 0; it < n_iters; ++it) {
            std::vector<float> next_u = flow_u, next_v = flow_v;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int y = win_r; y < ch - win_r; ++y) {
                for (int x = win_r; x < cw - win_r; ++x) {
                    float u0 = flow_u[(size_t)y * cw + x];
                    float v0 = flow_v[(size_t)y * cw + x];
                    double sxx = 1e-4, syy = 1e-4, sxy = 0.0, sxt = 0.0, syt = 0.0;
                    for (int dy = -win_r; dy <= win_r; ++dy) {
                        for (int dx = -win_r; dx <= win_r; ++dx) {
                            int px = x + dx, py = y + dy;
                            double gx = Ix[(size_t)py * cw + px];
                            double gy = Iy[(size_t)py * cw + px];
                            double gt = (double)sample_gray(I1, cw, ch, (float)px + u0, (float)py + v0)
                                      - (double)I0[(size_t)py * cw + px];
                            sxx += gx * gx;
                            syy += gy * gy;
                            sxy += gx * gy;
                            sxt += gx * gt;
                            syt += gy * gt;
                        }
                    }
                    double det = sxx * syy - sxy * sxy;
                    if (det > 1e-5) {
                        double du = (-syy * sxt + sxy * syt) / det;
                        double dv = ( sxy * sxt - sxx * syt) / det;
                        du = std::max(-2.0, std::min(2.0, du));
                        dv = std::max(-2.0, std::min(2.0, dv));
                        next_u[(size_t)y * cw + x] = u0 + (float)du;
                        next_v[(size_t)y * cw + x] = v0 + (float)dv;
                    }
                }
            }
            flow_u.swap(next_u);
            flow_v.swap(next_v);
        }
    }

    std::memcpy(out_u, flow_u.data(), (size_t)w * h * sizeof(float));
    std::memcpy(out_v, flow_v.data(), (size_t)w * h * sizeof(float));
    return 0;
}

// ============================================================================
// 9. 5G NR DMRS Pilot-Aided LS/MMSE Channel Estimation & 1-Tap Equalization
// ============================================================================
AURA_API int aura_phy5g_channel_est_ls_mmse(
    int n_sym,
    int n_sc,
    int pilot_step,
    const double* rx_re,
    const double* rx_im,
    const double* pilot_tx_re,
    const double* pilot_tx_im,
    double noise_var,
    double corr_len,
    double* out_h_re,
    double* out_h_im,
    double* out_eq_re,
    double* out_eq_im) {
    if (n_sym <= 0 || n_sc <= 0 || pilot_step < 1 || !rx_re || !rx_im || !pilot_tx_re || !pilot_tx_im || !out_h_re || !out_h_im) return -1;
    if (corr_len <= 0.0) corr_len = (double)pilot_step * 4.0;

    std::vector<int> p_idx;
    for (int sc = 0; sc < n_sc; sc += pilot_step) p_idx.push_back(sc);
    if (p_idx.back() != n_sc - 1) p_idx.push_back(n_sc - 1);
    int n_p = (int)p_idx.size();

    // Precompute Wiener-MMSE smoother matrix W = R_pp * (R_pp + noise_var * I)^{-1}
    std::vector<double> Rpp((size_t)n_p * n_p, 0.0);
    std::vector<double> A((size_t)n_p * n_p, 0.0);
    for (int i = 0; i < n_p; ++i) {
        for (int j = 0; j < n_p; ++j) {
            double c = std::exp(-std::fabs((double)(p_idx[i] - p_idx[j])) / corr_len);
            Rpp[(size_t)i * n_p + j] = c;
            A[(size_t)i * n_p + j] = c + ((i == j) ? std::max(noise_var, 1e-9) : 0.0);
        }
    }
    std::vector<double> L;
    bool use_mmse = (noise_var > 0.0) && cholesky_factor(n_p, A.data(), L);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int s = 0; s < n_sym; ++s) {
        std::vector<double> hls_re(n_p), hls_im(n_p), hp_re(n_p), hp_im(n_p);
        for (int pi = 0; pi < n_p; ++pi) {
            int sc = p_idx[pi];
            size_t idx = (size_t)s * n_sc + sc;
            double yr = rx_re[idx], yi = rx_im[idx];
            double xr = pilot_tx_re[(size_t)s * n_p + pi];
            double xi = pilot_tx_im[(size_t)s * n_p + pi];
            double denom = xr * xr + xi * xi + 1e-18;
            hls_re[pi] = (yr * xr + yi * xi) / denom;
            hls_im[pi] = (yi * xr - yr * xi) / denom;
        }
        if (use_mmse) {
            std::vector<double> tmp_re(n_p), tmp_im(n_p);
            cholesky_solve(n_p, L, hls_re.data(), tmp_re.data());
            cholesky_solve(n_p, L, hls_im.data(), tmp_im.data());
            for (int i = 0; i < n_p; ++i) {
                double sr = 0.0, si = 0.0;
                for (int j = 0; j < n_p; ++j) {
                    double r = Rpp[(size_t)i * n_p + j];
                    sr += r * tmp_re[j];
                    si += r * tmp_im[j];
                }
                hp_re[i] = sr;
                hp_im[i] = si;
            }
        } else {
            hp_re = hls_re;
            hp_im = hls_im;
        }

        // Linear interpolation across subcarriers
        for (int pi = 0; pi < n_p - 1; ++pi) {
            int sc0 = p_idx[pi], sc1 = p_idx[pi + 1];
            double inv_span = 1.0 / (double)std::max(1, sc1 - sc0);
            for (int sc = sc0; sc <= sc1; ++sc) {
                double t = (double)(sc - sc0) * inv_span;
                size_t idx = (size_t)s * n_sc + sc;
                out_h_re[idx] = (1.0 - t) * hp_re[pi] + t * hp_re[pi + 1];
                out_h_im[idx] = (1.0 - t) * hp_im[pi] + t * hp_im[pi + 1];
            }
        }
        if (n_p == 1) {
            for (int sc = 0; sc < n_sc; ++sc) {
                out_h_re[(size_t)s * n_sc + sc] = hp_re[0];
                out_h_im[(size_t)s * n_sc + sc] = hp_im[0];
            }
        }

        // 1-tap MMSE equalization
        if (out_eq_re && out_eq_im) {
            for (int sc = 0; sc < n_sc; ++sc) {
                size_t idx = (size_t)s * n_sc + sc;
                double hr = out_h_re[idx], hi = out_h_im[idx];
                double yr = rx_re[idx], yi = rx_im[idx];
                double denom = hr * hr + hi * hi + noise_var + 1e-18;
                out_eq_re[idx] = (hr * yr + hi * yi) / denom;
                out_eq_im[idx] = (hr * yi - hi * yr) / denom;
            }
        }
    }
    return 0;
}

// ============================================================================
// 10. Linearized Receding-Horizon 2D Unicycle Trajectory-Tracking MPC
// ============================================================================
AURA_API int aura_rob_mpc_2d_track(
    const double cur_state[3],
    int horizon,
    const double* ref_xyth,
    const double* ref_vw,
    double dt,
    double q_pos,
    double q_theta,
    double r_v,
    double r_w,
    double v_min, double v_max,
    double w_min, double w_max,
    double* out_v,
    double* out_w) {
    if (!cur_state || horizon <= 0 || !ref_xyth || !ref_vw || !out_v || !out_w) return -1;
    int nu = 2 * horizon;
    int nx = 3 * horizon;

    // Initial error e0 = cur_state - ref[0]
    double e0[3];
    e0[0] = cur_state[0] - ref_xyth[0];
    e0[1] = cur_state[1] - ref_xyth[1];
    double dth = cur_state[2] - ref_xyth[2];
    while (dth > 3.14159265358979323846) dth -= 2.0 * 3.14159265358979323846;
    while (dth < -3.14159265358979323846) dth += 2.0 * 3.14159265358979323846;
    e0[2] = dth;

    // Linearized matrices A_k (3x3), B_k (3x2) along reference
    std::vector<double> A_list((size_t)horizon * 9, 0.0);
    std::vector<double> B_list((size_t)horizon * 6, 0.0);
    for (int k = 0; k < horizon; ++k) {
        double th = ref_xyth[3 * k + 2];
        double vr = ref_vw[2 * k + 0];
        double ct = std::cos(th), st = std::sin(th);
        double* Ak = A_list.data() + (size_t)k * 9;
        Ak[0] = 1.0; Ak[2] = -vr * st * dt;
        Ak[4] = 1.0; Ak[5] =  vr * ct * dt;
        Ak[8] = 1.0;
        double* Bk = B_list.data() + (size_t)k * 6;
        Bk[0] = ct * dt; Bk[1] = 0.0;
        Bk[2] = st * dt; Bk[3] = 0.0;
        Bk[4] = 0.0;     Bk[5] = dt;
    }

    // Condensed prediction: E = Sx * e0 + Su * dU
    std::vector<double> Sx((size_t)nx * 3, 0.0);
    std::vector<double> Su((size_t)nx * nu, 0.0);

    for (int k = 0; k < horizon; ++k) {
        const double* Ak = A_list.data() + (size_t)k * 9;
        const double* Bk = B_list.data() + (size_t)k * 6;
        // Sx block k = A_k * Sx_{k-1} (or A_0)
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                if (k == 0) {
                    Sx[(size_t)r * 3 + c] = Ak[r * 3 + c];
                } else {
                    double s = 0.0;
                    for (int m = 0; m < 3; ++m) s += Ak[r * 3 + m] * Sx[(size_t)(3 * (k - 1) + m) * 3 + c];
                    Sx[(size_t)(3 * k + r) * 3 + c] = s;
                }
            }
        }
        // Su blocks j <= k
        for (int j = 0; j < k; ++j) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 2; ++c) {
                    double s = 0.0;
                    for (int m = 0; m < 3; ++m) s += Ak[r * 3 + m] * Su[(size_t)(3 * (k - 1) + m) * nu + (2 * j + c)];
                    Su[(size_t)(3 * k + r) * nu + (2 * j + c)] = s;
                }
            }
        }
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 2; ++c) {
                Su[(size_t)(3 * k + r) * nu + (2 * k + c)] = Bk[r * 2 + c];
            }
        }
    }

    std::vector<double> e_free(nx, 0.0);
    for (int i = 0; i < nx; ++i) {
        e_free[i] = Sx[(size_t)i * 3 + 0] * e0[0] + Sx[(size_t)i * 3 + 1] * e0[1] + Sx[(size_t)i * 3 + 2] * e0[2];
    }
    std::vector<double> Q_diag(nx);
    for (int k = 0; k < horizon; ++k) {
        double term_mult = (k == horizon - 1) ? 2.0 : 1.0;
        Q_diag[3 * k + 0] = q_pos * term_mult;
        Q_diag[3 * k + 1] = q_pos * term_mult;
        Q_diag[3 * k + 2] = q_theta * term_mult;
    }

    // P = Su^T Q Su + R, q = Su^T Q e_free
    std::vector<double> P((size_t)nu * nu, 0.0);
    std::vector<double> q_vec(nu, 0.0);
    for (int i = 0; i < nu; ++i) {
        for (int j = i; j < nu; ++j) {
            double s = 0.0;
            for (int m = 0; m < nx; ++m) s += Su[(size_t)m * nu + i] * Q_diag[m] * Su[(size_t)m * nu + j];
            P[(size_t)i * nu + j] = s;
            P[(size_t)j * nu + i] = s;
        }
        P[(size_t)i * nu + i] += ((i % 2) == 0) ? r_v : r_w;
        double qs = 0.0;
        for (int m = 0; m < nx; ++m) qs += Su[(size_t)m * nu + i] * Q_diag[m] * e_free[m];
        q_vec[i] = qs;
    }

    std::vector<double> lb(nu), ub(nu), du(nu, 0.0);
    for (int k = 0; k < horizon; ++k) {
        lb[2 * k + 0] = v_min - ref_vw[2 * k + 0];
        ub[2 * k + 0] = v_max - ref_vw[2 * k + 0];
        lb[2 * k + 1] = w_min - ref_vw[2 * k + 1];
        ub[2 * k + 1] = w_max - ref_vw[2 * k + 1];
    }

    double obj = 0.0;
    int iters = 0;
    aura_opt_qp_admm(nu, P.data(), q_vec.data(), lb.data(), ub.data(),
                     0, 0.0, 1.0, 2000, 1e-7, du.data(), &obj, &iters);

    for (int k = 0; k < horizon; ++k) {
        out_v[k] = ref_vw[2 * k + 0] + du[2 * k + 0];
        out_w[k] = ref_vw[2 * k + 1] + du[2 * k + 1];
    }
    return 0;
}

} // extern "C"
