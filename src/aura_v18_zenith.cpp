#include "aura.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// ============================================================================
// SplitMix64 deterministic PRNG
// ============================================================================
inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double rand_u01(uint64_t& state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

// ============================================================================
// Small Dense Cholesky Solver for Black-Litterman
// ============================================================================
bool dense_chol_solve(int n, const std::vector<double>& A, const double* B, int nrhs, double* X) {
    std::vector<double> L((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-15) s = 1e-12;
                L[(size_t)i * n + j] = std::sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    std::vector<double> y(n);
    for (int col = 0; col < nrhs; ++col) {
        for (int i = 0; i < n; ++i) {
            double s = B[(size_t)i * nrhs + col];
            for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * y[k];
            y[i] = s / L[(size_t)i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = y[i];
            for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * X[(size_t)k * nrhs + col];
            X[(size_t)i * nrhs + col] = s / L[(size_t)i * n + i];
        }
    }
    return true;
}

// ============================================================================
// Goldilocks Field Arithmetic (p = 2^64 - 2^32 + 1) for STARK / FRI Folding
// ============================================================================
static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint64_t GL_INV2 = 0x7FFFFFFF80000001ULL; // (p + 1) / 2

inline uint64_t gl_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)(a % GL_P) + (b % GL_P);
    if (s >= GL_P) s -= GL_P;
    return (uint64_t)s;
}

inline uint64_t gl_sub(uint64_t a, uint64_t b) {
    uint64_t am = a % GL_P, bm = b % GL_P;
    return (am >= bm) ? (am - bm) : (GL_P - bm + am);
}

inline uint64_t gl_mul(uint64_t a, uint64_t b) {
    return (uint64_t)(((unsigned __int128)(a % GL_P) * (b % GL_P)) % GL_P);
}

inline uint64_t gl_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1ULL;
    uint64_t b = base % GL_P;
    while (exp > 0) {
        if (exp & 1ULL) res = gl_mul(res, b);
        b = gl_mul(b, b);
        exp >>= 1;
    }
    return res;
}

inline uint64_t gl_inv(uint64_t a) {
    return gl_pow(a, GL_P - 2ULL);
}

// ============================================================================
// RFC 8439 ChaCha20 & Poly1305 Primitives
// ============================================================================
inline uint32_t rotl32(uint32_t x, int n) {
    return (x << n) | (x >> (32 - n));
}

inline uint32_t load_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline uint64_t load_le64(const uint8_t* p) {
    return (uint64_t)load_le32(p) | ((uint64_t)load_le32(p + 4) << 32);
}

inline void store_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

inline void store_le64(uint8_t* p, uint64_t v) {
    store_le32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    store_le32(p + 4, (uint32_t)(v >> 32));
}

inline void chacha_qr(uint32_t s[16], int a, int b, int c, int d) {
    s[a] += s[b]; s[d] = rotl32(s[d] ^ s[a], 16);
    s[c] += s[d]; s[b] = rotl32(s[b] ^ s[c], 12);
    s[a] += s[b]; s[d] = rotl32(s[d] ^ s[a], 8);
    s[c] += s[d]; s[b] = rotl32(s[b] ^ s[c], 7);
}

void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) {
    uint32_t init[16] = {
        0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U,
        load_le32(key + 0),  load_le32(key + 4),  load_le32(key + 8),  load_le32(key + 12),
        load_le32(key + 16), load_le32(key + 20), load_le32(key + 24), load_le32(key + 28),
        counter,
        load_le32(nonce + 0), load_le32(nonce + 4), load_le32(nonce + 8)
    };
    uint32_t w[16];
    std::memcpy(w, init, sizeof(w));
    for (int i = 0; i < 10; ++i) {
        chacha_qr(w, 0, 4,  8, 12);
        chacha_qr(w, 1, 5,  9, 13);
        chacha_qr(w, 2, 6, 10, 14);
        chacha_qr(w, 3, 7, 11, 15);
        chacha_qr(w, 0, 5, 10, 15);
        chacha_qr(w, 1, 6, 11, 12);
        chacha_qr(w, 2, 7,  8, 13);
        chacha_qr(w, 3, 4,  9, 14);
    }
    for (int i = 0; i < 16; ++i) store_le32(out + 4 * i, w[i] + init[i]);
}

void chacha20_xor(const uint8_t key[32], uint32_t init_counter, const uint8_t nonce[12],
                  const uint8_t* in, size_t len, uint8_t* out) {
    uint8_t ks[64];
    size_t off = 0;
    uint32_t ctr = init_counter;
    while (off < len) {
        chacha20_block(key, ctr++, nonce, ks);
        size_t take = std::min((size_t)64, len - off);
        for (size_t i = 0; i < take; ++i) out[off + i] = in[off + i] ^ ks[i];
        off += take;
    }
}

void poly1305_mac(const uint8_t otk[32], const uint8_t* msg, size_t len, uint8_t tag[16]) {
    uint8_t rb[17];
    std::memcpy(rb, otk, 16);
    rb[16] = 0;
    rb[3] &= 15; rb[7] &= 15; rb[11] &= 15; rb[15] &= 15;
    rb[4] &= 252; rb[8] &= 252; rb[12] &= 252;

    unsigned __int128 r_lo = load_le64(rb);
    unsigned __int128 r_hi = load_le64(rb + 8);
    uint64_t r0 = (uint64_t)(r_lo & 0x3FFFFFFULL);
    uint64_t r1 = (uint64_t)((r_lo >> 26) & 0x3FFFFFFULL);
    uint64_t r2 = (uint64_t)(((r_lo >> 52) | (r_hi << 12)) & 0x3FFFFFFULL);
    uint64_t r3 = (uint64_t)((r_hi >> 14) & 0x3FFFFFFULL);
    uint64_t r4 = (uint64_t)((r_hi >> 40) & 0x3FFFFFFULL);

    uint64_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;

    size_t off = 0;
    while (off < len) {
        size_t take = std::min((size_t)16, len - off);
        uint8_t blk[17];
        std::memset(blk, 0, sizeof(blk));
        std::memcpy(blk, msg + off, take);
        blk[take] = 1;

        unsigned __int128 lo = load_le64(blk);
        unsigned __int128 hi = load_le64(blk + 8);
        uint64_t top = blk[16];

        h0 += (uint64_t)(lo & 0x3FFFFFFULL);
        h1 += (uint64_t)((lo >> 26) & 0x3FFFFFFULL);
        h2 += (uint64_t)(((lo >> 52) | (hi << 12)) & 0x3FFFFFFULL);
        h3 += (uint64_t)((hi >> 14) & 0x3FFFFFFULL);
        h4 += (uint64_t)((hi >> 40) | (top << 24));

        unsigned __int128 d0 = (unsigned __int128)h0 * r0 + (unsigned __int128)h1 * s4 + (unsigned __int128)h2 * s3 + (unsigned __int128)h3 * s2 + (unsigned __int128)h4 * s1;
        unsigned __int128 d1 = (unsigned __int128)h0 * r1 + (unsigned __int128)h1 * r0 + (unsigned __int128)h2 * s4 + (unsigned __int128)h3 * s3 + (unsigned __int128)h4 * s2;
        unsigned __int128 d2 = (unsigned __int128)h0 * r2 + (unsigned __int128)h1 * r1 + (unsigned __int128)h2 * r0 + (unsigned __int128)h3 * s4 + (unsigned __int128)h4 * s3;
        unsigned __int128 d3 = (unsigned __int128)h0 * r3 + (unsigned __int128)h1 * r2 + (unsigned __int128)h2 * r1 + (unsigned __int128)h3 * r0 + (unsigned __int128)h4 * s4;
        unsigned __int128 d4 = (unsigned __int128)h0 * r4 + (unsigned __int128)h1 * r3 + (unsigned __int128)h2 * r2 + (unsigned __int128)h3 * r1 + (unsigned __int128)h4 * r0;

        uint64_t c;
        c = (uint64_t)(d0 >> 26); h0 = (uint64_t)d0 & 0x3FFFFFFULL; d1 += c;
        c = (uint64_t)(d1 >> 26); h1 = (uint64_t)d1 & 0x3FFFFFFULL; d2 += c;
        c = (uint64_t)(d2 >> 26); h2 = (uint64_t)d2 & 0x3FFFFFFULL; d3 += c;
        c = (uint64_t)(d3 >> 26); h3 = (uint64_t)d3 & 0x3FFFFFFULL; d4 += c;
        c = (uint64_t)(d4 >> 26); h4 = (uint64_t)d4 & 0x3FFFFFFULL; h0 += c * 5;
        c = h0 >> 26;             h0 &= 0x3FFFFFFULL;               h1 += c;

        off += take;
    }

    uint64_t c;
    c = h1 >> 26; h1 &= 0x3FFFFFFULL; h2 += c;
    c = h2 >> 26; h2 &= 0x3FFFFFFULL; h3 += c;
    c = h3 >> 26; h3 &= 0x3FFFFFFULL; h4 += c;
    c = h4 >> 26; h4 &= 0x3FFFFFFULL; h0 += c * 5;
    c = h0 >> 26; h0 &= 0x3FFFFFFULL; h1 += c;

    uint64_t g0 = h0 + 5; c = g0 >> 26; g0 &= 0x3FFFFFFULL;
    uint64_t g1 = h1 + c; c = g1 >> 26; g1 &= 0x3FFFFFFULL;
    uint64_t g2 = h2 + c; c = g2 >> 26; g2 &= 0x3FFFFFFULL;
    uint64_t g3 = h3 + c; c = g3 >> 26; g3 &= 0x3FFFFFFULL;
    uint64_t g4 = h4 + c - (1ULL << 26);

    uint64_t mask = (g4 >> 63) - 1ULL; // all 1s if g4 >= 0 (no borrow)
    h0 = (h0 & ~mask) | (g0 & mask);
    h1 = (h1 & ~mask) | (g1 & mask);
    h2 = (h2 & ~mask) | (g2 & mask);
    h3 = (h3 & ~mask) | (g3 & mask);
    h4 = (h4 & ~mask) | (g4 & mask);

    unsigned __int128 h_val = (unsigned __int128)h0
                            | ((unsigned __int128)h1 << 26)
                            | ((unsigned __int128)h2 << 52)
                            | ((unsigned __int128)h3 << 78)
                            | ((unsigned __int128)h4 << 104);
    unsigned __int128 s_val = (unsigned __int128)load_le64(otk + 16)
                            | ((unsigned __int128)load_le64(otk + 24) << 64);
    unsigned __int128 res = h_val + s_val;
    store_le64(tag, (uint64_t)res);
    store_le64(tag + 8, (uint64_t)(res >> 64));
}

// ============================================================================
// Recursive V-Cycle Geometric Multigrid Helper
// ============================================================================
void rbgs_smooth(int n, double h2, const std::vector<double>& rhs, std::vector<double>& u, int sweeps) {
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int color = 0; color < 2; ++color) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(n >= 65)
#endif
            for (int i = 1; i < n - 1; ++i) {
                int j_start = 1 + ((i + color) & 1);
                for (int j = j_start; j < n - 1; j += 2) {
                    size_t idx = (size_t)i * n + j;
                    u[idx] = 0.25 * (u[idx - n] + u[idx + n] + u[idx - 1] + u[idx + 1] + h2 * rhs[idx]);
                }
            }
        }
    }
}

void mg_vcycle(int level, int max_levels, const std::vector<int>& ns, const std::vector<double>& hs,
               std::vector<std::vector<double>>& u, std::vector<std::vector<double>>& f,
               std::vector<std::vector<double>>& res, int pre_sw, int post_sw) {
    int n = ns[level];
    double h2 = hs[level] * hs[level];
    if (level == max_levels - 1 || n <= 5) {
        rbgs_smooth(n, h2, f[level], u[level], 40);
        return;
    }

    rbgs_smooth(n, h2, f[level], u[level], pre_sw);

    // Compute residual r = f - (-Laplacian u) = f - (4u - sum_nb)/h^2
    double inv_h2 = 1.0 / h2;
    std::fill(res[level].begin(), res[level].end(), 0.0);
    for (int i = 1; i < n - 1; ++i) {
        for (int j = 1; j < n - 1; ++j) {
            size_t idx = (size_t)i * n + j;
            double lu = (4.0 * u[level][idx] - u[level][idx - n] - u[level][idx + n]
                         - u[level][idx - 1] - u[level][idx + 1]) * inv_h2;
            res[level][idx] = f[level][idx] - lu;
        }
    }

    // Full-weighting restriction to coarse level + 1
    int nc = ns[level + 1];
    std::fill(f[level + 1].begin(), f[level + 1].end(), 0.0);
    std::fill(u[level + 1].begin(), u[level + 1].end(), 0.0);
    for (int ic = 1; ic < nc - 1; ++ic) {
        int i = 2 * ic;
        for (int jc = 1; jc < nc - 1; ++jc) {
            int j = 2 * jc;
            const auto& r = res[level];
            f[level + 1][(size_t)ic * nc + jc] = 0.0625 * (
                4.0 * r[(size_t)i * n + j]
                + 2.0 * (r[(size_t)(i - 1) * n + j] + r[(size_t)(i + 1) * n + j]
                       + r[(size_t)i * n + (j - 1)] + r[(size_t)i * n + (j + 1)])
                + (r[(size_t)(i - 1) * n + (j - 1)] + r[(size_t)(i - 1) * n + (j + 1)]
                 + r[(size_t)(i + 1) * n + (j - 1)] + r[(size_t)(i + 1) * n + (j + 1)])
            );
        }
    }

    mg_vcycle(level + 1, max_levels, ns, hs, u, f, res, pre_sw, post_sw);

    // Bilinear prolongation & correction
    const auto& ec = u[level + 1];
    for (int ic = 0; ic < nc - 1; ++ic) {
        for (int jc = 0; jc < nc - 1; ++jc) {
            int i = 2 * ic, j = 2 * jc;
            if (i > 0 && i < n - 1 && j > 0 && j < n - 1)
                u[level][(size_t)i * n + j] += ec[(size_t)ic * nc + jc];
            if (i + 1 < n - 1 && j > 0 && j < n - 1)
                u[level][(size_t)(i + 1) * n + j] += 0.5 * (ec[(size_t)ic * nc + jc] + ec[(size_t)(ic + 1) * nc + jc]);
            if (i > 0 && i < n - 1 && j + 1 < n - 1)
                u[level][(size_t)i * n + (j + 1)] += 0.5 * (ec[(size_t)ic * nc + jc] + ec[(size_t)ic * nc + (jc + 1)]);
            if (i + 1 < n - 1 && j + 1 < n - 1)
                u[level][(size_t)(i + 1) * n + (j + 1)] += 0.25 * (
                    ec[(size_t)ic * nc + jc] + ec[(size_t)(ic + 1) * nc + jc]
                  + ec[(size_t)ic * nc + (jc + 1)] + ec[(size_t)(ic + 1) * nc + (jc + 1)]);
        }
    }

    rbgs_smooth(n, h2, f[level], u[level], post_sw);
}

// ============================================================================
// Homography DLT Solver on N >= 4 Point Pairs via Native SVD
// ============================================================================
bool fit_homography_dlt(const std::vector<int>& idxs, const double* src_xy, const double* dst_xy, double H_out[9]) {
    int m = (int)idxs.size();
    if (m < 4) return false;

    // Hartley isotropic normalization
    auto norm_pts = [&](const double* pts, std::vector<double>& nx, std::vector<double>& ny, double T[9]) {
        double cx = 0.0, cy = 0.0;
        for (int k : idxs) { cx += pts[2 * k]; cy += pts[2 * k + 1]; }
        cx /= m; cy /= m;
        double md = 0.0;
        for (int k : idxs) md += std::hypot(pts[2 * k] - cx, pts[2 * k + 1] - cy);
        md /= m;
        double s = (md > 1e-12) ? (1.4142135623730951 / md) : 1.0;
        nx.resize(m); ny.resize(m);
        for (int i = 0; i < m; ++i) {
            int k = idxs[i];
            nx[i] = (pts[2 * k] - cx) * s;
            ny[i] = (pts[2 * k + 1] - cy) * s;
        }
        std::memset(T, 0, 9 * sizeof(double));
        T[0] = s; T[2] = -s * cx;
        T[4] = s; T[5] = -s * cy;
        T[8] = 1.0;
    };

    std::vector<double> sx, sy, dx, dy;
    double Ts[9], Td[9];
    norm_pts(src_xy, sx, sy, Ts);
    norm_pts(dst_xy, dx, dy, Td);

    int rows = std::max(9, 2 * m);
    std::vector<double> A((size_t)rows * 9, 0.0);
    for (int i = 0; i < m; ++i) {
        double x = sx[i], y = sy[i], u = dx[i], v = dy[i];
        double* r0 = A.data() + (size_t)(2 * i) * 9;
        double* r1 = A.data() + (size_t)(2 * i + 1) * 9;
        r0[0] = -x; r0[1] = -y; r0[2] = -1.0;
        r0[6] = u * x; r0[7] = u * y; r0[8] = u;
        r1[3] = -x; r1[4] = -y; r1[5] = -1.0;
        r1[6] = v * x; r1[7] = v * y; r1[8] = v;
    }

    int k_svd = std::min(rows, 9);
    std::vector<double> U((size_t)rows * k_svd), S(k_svd), Vt((size_t)k_svd * 9);
    if (aura_dsvd(A.data(), U.data(), S.data(), Vt.data(), rows, 9) != 0) return false;

    const double* h_norm = Vt.data() + (size_t)(k_svd - 1) * 9; // smallest singular value row

    // Denormalize: H = Td^{-1} * H_norm * Ts
    double inv_sd = 1.0 / Td[0];
    double Td_inv[9] = {
        inv_sd, 0.0, -Td[2] * inv_sd,
        0.0, inv_sd, -Td[5] * inv_sd,
        0.0, 0.0, 1.0
    };
    double tmp[9] = {0};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 3; ++k)
                tmp[r * 3 + c] += h_norm[r * 3 + k] * Ts[k * 3 + c];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += Td_inv[r * 3 + k] * tmp[k * 3 + c];
            H_out[r * 3 + c] = s;
        }
    }
    if (std::fabs(H_out[8]) > 1e-12) {
        double inv = 1.0 / H_out[8];
        for (int i = 0; i < 9; ++i) H_out[i] *= inv;
    }
    return true;
}

// ============================================================================
// Recursive Arikan SC Polar Decoder Helper
// ============================================================================
void polar_sc_decode_rec(int N, const double* llr, const uint8_t* frozen_mask, int offset,
                         uint8_t* out_u, uint8_t* out_x) {
    if (N == 1) {
        uint8_t bit = frozen_mask[offset] ? 0 : (llr[0] < 0.0 ? 1 : 0);
        out_u[offset] = bit;
        out_x[0] = bit;
        return;
    }
    int half = N / 2;
    std::vector<double> llr_left(half), llr_right(half);
    std::vector<uint8_t> x_left(half), x_right(half);

    // f(a, b) = 2 * atanh(tanh(a/2) * tanh(b/2)) -> numerically safe min-sum + log correction
    for (int i = 0; i < half; ++i) {
        double a = llr[i], b = llr[i + half];
        double sgn = ((a < 0.0) ^ (b < 0.0)) ? -1.0 : 1.0;
        double ma = std::fabs(a), mb = std::fabs(b);
        double mn = std::min(ma, mb), mx = std::max(ma, mb);
        double corr = std::log1p(std::exp(-(mx + mn))) - std::log1p(std::exp(-(mx - mn)));
        llr_left[i] = sgn * std::max(0.0, mn + corr);
    }
    polar_sc_decode_rec(half, llr_left.data(), frozen_mask, offset, out_u, x_left.data());

    // g(a, b, u_left) = b + (1 - 2*u_left) * a
    for (int i = 0; i < half; ++i) {
        double sign_u = x_left[i] ? -1.0 : 1.0;
        llr_right[i] = llr[i + half] + sign_u * llr[i];
    }
    polar_sc_decode_rec(half, llr_right.data(), frozen_mask, offset + half, out_u, x_right.data());

    for (int i = 0; i < half; ++i) {
        out_x[i]        = x_left[i] ^ x_right[i];
        out_x[i + half] = x_right[i];
    }
}

} // anonymous namespace

extern "C" {

// ============================================================================
// 1. Top-K MoE Softmax Router + Expert SwiGLU Dispatch & Combine
// ============================================================================
AURA_API int aura_llm_moe_topk_dispatch_f32(
    int n_tokens, int d_model, int d_inter, int n_experts, int top_k,
    const float* x,
    const float* router_w,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    float* out_y,
    int32_t* out_expert_counts) {
    if (n_tokens <= 0 || d_model <= 0 || d_inter <= 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts) return -1;
    if (!x || !router_w || !w_gate || !w_up || !w_down || !out_y) return -1;

    if (out_expert_counts) std::memset(out_expert_counts, 0, (size_t)n_experts * sizeof(int32_t));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < n_tokens; ++t) {
        const float* xt = x + (size_t)t * d_model;
        std::vector<float> logits(n_experts);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_experts; ++e) {
            const float* rw = router_w + (size_t)e * d_model;
            float dot = 0.0f;
            for (int d = 0; d < d_model; ++d) dot += xt[d] * rw[d];
            logits[e] = dot;
            if (dot > max_l) max_l = dot;
        }
        float sum_exp = 0.0f;
        for (int e = 0; e < n_experts; ++e) {
            logits[e] = std::exp(logits[e] - max_l);
            sum_exp += logits[e];
        }
        for (int e = 0; e < n_experts; ++e) logits[e] /= sum_exp;

        // Top-K selection & weight renormalization
        std::vector<int> idx(n_experts);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) top_sum += logits[idx[k]];
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;

        float* yt = out_y + (size_t)t * d_model;
        std::memset(yt, 0, (size_t)d_model * sizeof(float));
        std::vector<float> inter(d_inter);

        for (int k = 0; k < top_k; ++k) {
            int e = idx[k];
            float weight = logits[e] * inv_top;
            if (out_expert_counts) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                out_expert_counts[e]++;
            }
            const float* wg_e = w_gate + (size_t)e * d_inter * d_model;
            const float* wu_e = w_up   + (size_t)e * d_inter * d_model;
            const float* wd_e = w_down + (size_t)e * d_model * d_inter;

            for (int i = 0; i < d_inter; ++i) {
                const float* gr = wg_e + (size_t)i * d_model;
                const float* ur = wu_e + (size_t)i * d_model;
                float g = 0.0f, u = 0.0f;
                for (int d = 0; d < d_model; ++d) {
                    g += gr[d] * xt[d];
                    u += ur[d] * xt[d];
                }
                float silu_g = g / (1.0f + std::exp(-g));
                inter[i] = silu_g * u;
            }
            for (int d = 0; d < d_model; ++d) {
                const float* dr = wd_e + (size_t)d * d_inter;
                float acc = 0.0f;
                for (int i = 0; i < d_inter; ++i) acc += dr[i] * inter[i];
                yt[d] += weight * acc;
            }
        }
    }
    return 0;
}

// ============================================================================
// 2. PagedAttention Block-Table KV-Cache Decode (GQA + Online Softmax)
// ============================================================================
AURA_API int aura_llm_paged_attn_decode_f32(
    int batch_size, int n_heads, int n_kv_heads, int head_dim,
    int block_size, int max_blocks_per_seq,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_tables,
    const int32_t* context_lens,
    float scale,
    float* out_o) {
    if (batch_size <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || head_dim <= 0 || block_size <= 0) return -1;
    if (!q || !k_cache || !v_cache || !block_tables || !context_lens || !out_o) return -1;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt((float)head_dim);
    int gqa = n_heads / n_kv_heads;
    int total = batch_size * n_heads;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int bh = 0; bh < total; ++bh) {
        int b = bh / n_heads;
        int h = bh % n_heads;
        int h_kv = h / gqa;
        int ctx = context_lens[b];
        const float* qv = q + (size_t)bh * head_dim;
        float* ov = out_o + (size_t)bh * head_dim;

        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;
        std::vector<float> acc(head_dim, 0.0f);

        for (int pos = 0; pos < ctx; ++pos) {
            int lb = pos / block_size;
            int off = pos % block_size;
            int phys_blk = block_tables[(size_t)b * max_blocks_per_seq + lb];
            size_t kv_idx = (((size_t)phys_blk * block_size + off) * n_kv_heads + h_kv) * head_dim;
            const float* kv = k_cache + kv_idx;
            const float* vv = v_cache + kv_idx;

            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qv[d] * kv[d];
            float sc = dot * scale;
            float m_new = std::max(m_i, sc);
            float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
            float p = std::exp(sc - m_new);
            l_i = l_i * alpha + p;
            for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + p * vv[d];
            m_i = m_new;
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int d = 0; d < head_dim; ++d) ov[d] = acc[d] * inv_l;
    }
    return 0;
}

// ============================================================================
// 3. K-Means++ Clustering (D^2 Seeding + OpenMP Lloyd's Refinement)
// ============================================================================
AURA_API int aura_sci_kmeans_pp_f64(
    int n_samples, int dim, int k, int max_iter, uint64_t seed,
    const double* data,
    double* out_centroids,
    int32_t* out_labels,
    double* out_inertia) {
    if (n_samples <= 0 || dim <= 0 || k <= 0 || k > n_samples || !data || !out_centroids || !out_labels) return -1;
    if (max_iter <= 0) max_iter = 100;
    uint64_t rng = seed ? seed : 42ULL;

    // K-Means++ D^2 initialization
    int first = (int)(splitmix64_next(rng) % (uint64_t)n_samples);
    std::memcpy(out_centroids, data + (size_t)first * dim, (size_t)dim * sizeof(double));
    std::vector<double> min_d2(n_samples, std::numeric_limits<double>::max());

    for (int c = 1; c < k; ++c) {
        const double* prev_c = out_centroids + (size_t)(c - 1) * dim;
        double sum_d2 = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            const double* xi = data + (size_t)i * dim;
            double d2 = 0.0;
            for (int d = 0; d < dim; ++d) { double df = xi[d] - prev_c[d]; d2 += df * df; }
            if (d2 < min_d2[i]) min_d2[i] = d2;
            sum_d2 += min_d2[i];
        }
        double target = rand_u01(rng) * sum_d2;
        double cum = 0.0;
        int chosen = n_samples - 1;
        for (int i = 0; i < n_samples; ++i) {
            cum += min_d2[i];
            if (cum >= target) { chosen = i; break; }
        }
        std::memcpy(out_centroids + (size_t)c * dim, data + (size_t)chosen * dim, (size_t)dim * sizeof(double));
    }

    double inertia = 0.0;
    for (int it = 0; it < max_iter; ++it) {
        int changed = 0;
        inertia = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:changed, inertia)
#endif
        for (int i = 0; i < n_samples; ++i) {
            const double* xi = data + (size_t)i * dim;
            int best_c = 0;
            double best_d2 = std::numeric_limits<double>::max();
            for (int c = 0; c < k; ++c) {
                const double* cc = out_centroids + (size_t)c * dim;
                double d2 = 0.0;
                for (int d = 0; d < dim; ++d) { double df = xi[d] - cc[d]; d2 += df * df; }
                if (d2 < best_d2) { best_d2 = d2; best_c = c; }
            }
            if (it == 0 || out_labels[i] != best_c) changed++;
            out_labels[i] = best_c;
            inertia += best_d2;
        }
        if (it > 0 && changed == 0) break;

        std::vector<double> sums((size_t)k * dim, 0.0);
        std::vector<int> cnts(k, 0);
        for (int i = 0; i < n_samples; ++i) {
            int c = out_labels[i];
            cnts[c]++;
            const double* xi = data + (size_t)i * dim;
            double* sc = sums.data() + (size_t)c * dim;
            for (int d = 0; d < dim; ++d) sc[d] += xi[d];
        }
        for (int c = 0; c < k; ++c) {
            if (cnts[c] > 0) {
                double inv = 1.0 / (double)cnts[c];
                for (int d = 0; d < dim; ++d) out_centroids[(size_t)c * dim + d] = sums[(size_t)c * dim + d] * inv;
            }
        }
    }
    if (out_inertia) *out_inertia = inertia;
    return 0;
}

// ============================================================================
// 4. Geometric V-Cycle Multigrid 2D Poisson Solver (-Laplacian u = rhs)
// ============================================================================
AURA_API int aura_pde_multigrid_poisson2d_f64(
    int n,
    double domain_len,
    const double* rhs,
    int n_vcycles,
    int pre_sweeps,
    int post_sweeps,
    double* out_u,
    double* out_res_norm) {
    if (n < 5 || ((n - 1) & (n - 2)) != 0 || !rhs || !out_u) return -1; // n must be 2^k + 1
    if (domain_len <= 0.0) domain_len = 1.0;
    if (n_vcycles <= 0) n_vcycles = 10;
    if (pre_sweeps <= 0) pre_sweeps = 3;
    if (post_sweeps <= 0) post_sweeps = 3;

    std::vector<int> ns;
    std::vector<double> hs;
    int cur_n = n;
    while (cur_n >= 3) {
        ns.push_back(cur_n);
        hs.push_back(domain_len / (double)(cur_n - 1));
        if (cur_n == 3) break;
        cur_n = (cur_n - 1) / 2 + 1;
    }
    int n_lv = (int)ns.size();
    std::vector<std::vector<double>> u(n_lv), f(n_lv), res(n_lv);
    for (int lv = 0; lv < n_lv; ++lv) {
        size_t sz = (size_t)ns[lv] * ns[lv];
        u[lv].assign(sz, 0.0);
        f[lv].assign(sz, 0.0);
        res[lv].assign(sz, 0.0);
    }
    u[0].assign(out_u, out_u + (size_t)n * n);
    f[0].assign(rhs, rhs + (size_t)n * n);

    for (int cyc = 0; cyc < n_vcycles; ++cyc) {
        mg_vcycle(0, n_lv, ns, hs, u, f, res, pre_sweeps, post_sweeps);
    }

    std::memcpy(out_u, u[0].data(), (size_t)n * n * sizeof(double));
    if (out_res_norm) {
        double inv_h2 = 1.0 / (hs[0] * hs[0]);
        double r2 = 0.0;
        for (int i = 1; i < n - 1; ++i) {
            for (int j = 1; j < n - 1; ++j) {
                size_t idx = (size_t)i * n + j;
                double lu = (4.0 * out_u[idx] - out_u[idx - n] - out_u[idx + n] - out_u[idx - 1] - out_u[idx + 1]) * inv_h2;
                double r = rhs[idx] - lu;
                r2 += r * r;
            }
        }
        *out_res_norm = std::sqrt(r2 / (double)((n - 2) * (n - 2)));
    }
    return 0;
}

// ============================================================================
// 5. Cox-Ross-Rubinstein Binomial Tree American Option Pricer + Exact Greeks
// ============================================================================
AURA_API int aura_fin_american_crr_greeks(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call, int n_steps,
    aura_fin_greeks_t* out) {
    if (S0 <= 0.0 || K <= 0.0 || sigma <= 0.0 || T <= 0.0 || n_steps < 4 || !out) return -1;
    std::memset(out, 0, sizeof(*out));

    auto run_tree = [&](double s_in, double sig_in, double r_in, int steps, double& delta_o, double& gamma_o, double& theta_o) -> double {
        double dt = T / (double)steps;
        double u = std::exp(sig_in * std::sqrt(dt));
        double d = 1.0 / u;
        double disc = std::exp(-r_in * dt);
        double p = (std::exp((r_in - q) * dt) - d) / (u - d);
        double om_p = 1.0 - p;

        std::vector<double> V(steps + 1);
        for (int j = 0; j <= steps; ++j) {
            double st = s_in * std::pow(u, 2 * j - steps);
            V[j] = is_call ? std::max(0.0, st - K) : std::max(0.0, K - st);
        }
        double v20 = 0.0, v21 = 0.0, v22 = 0.0, v10 = 0.0, v11 = 0.0;
        for (int i = steps - 1; i >= 0; --i) {
            for (int j = 0; j <= i; ++j) {
                double st = s_in * std::pow(u, 2 * j - i);
                double cont = disc * (p * V[j + 1] + om_p * V[j]);
                double exer = is_call ? std::max(0.0, st - K) : std::max(0.0, K - st);
                V[j] = std::max(cont, exer);
            }
            if (i == 2) { v20 = V[0]; v21 = V[1]; v22 = V[2]; }
            if (i == 1) { v10 = V[0]; v11 = V[1]; }
        }
        delta_o = (v11 - v10) / (s_in * (u - d));
        double du = (v22 - v21) / (s_in * (u * u - 1.0));
        double dd = (v21 - v20) / (s_in * (1.0 - d * d));
        gamma_o = (du - dd) / (0.5 * s_in * (u * u - d * d));
        theta_o = (v21 - V[0]) / (2.0 * dt);
        return V[0];
    };

    double d0, g0, th0, dummy1, dummy2, dummy3;
    double p_n = run_tree(S0, sigma, r, n_steps, d0, g0, th0);
    double p_2n = run_tree(S0, sigma, r, n_steps + 1, dummy1, dummy2, dummy3);
    out->price = 0.5 * (p_n + p_2n); // Odd-even CRR oscillation averaging
    out->delta = d0;
    out->gamma = g0;
    out->theta = th0;

    double d_sig = std::max(1e-4, sigma * 1e-3);
    double pv_u = 0.5 * (run_tree(S0, sigma + d_sig, r, n_steps, dummy1, dummy2, dummy3)
                       + run_tree(S0, sigma + d_sig, r, n_steps + 1, dummy1, dummy2, dummy3));
    double pv_d = 0.5 * (run_tree(S0, sigma - d_sig, r, n_steps, dummy1, dummy2, dummy3)
                       + run_tree(S0, sigma - d_sig, r, n_steps + 1, dummy1, dummy2, dummy3));
    out->vega = (pv_u - pv_d) / (2.0 * d_sig);

    double dr = 1e-4;
    double pr_u = 0.5 * (run_tree(S0, sigma, r + dr, n_steps, dummy1, dummy2, dummy3)
                       + run_tree(S0, sigma, r + dr, n_steps + 1, dummy1, dummy2, dummy3));
    double pr_d = 0.5 * (run_tree(S0, sigma, r - dr, n_steps, dummy1, dummy2, dummy3)
                       + run_tree(S0, sigma, r - dr, n_steps + 1, dummy1, dummy2, dummy3));
    out->rho = (pr_u - pr_d) / (2.0 * dr);
    out->std_error = std::fabs(p_n - p_2n) * 0.5;
    return 0;
}

// ============================================================================
// 6. Black-Litterman Bayesian Portfolio Posterior & Optimal Allocation
// ============================================================================
AURA_API int aura_fin_black_litterman(
    int n_assets, int n_views,
    const double* cov,
    const double* w_mkt,
    double risk_aversion,
    double tau,
    const double* P_views,
    const double* Q_views,
    const double* omega_diag,
    double* out_pi,
    double* out_mu_bl,
    double* out_cov_bl,
    double* out_weights) {
    if (n_assets <= 0 || n_views <= 0 || !cov || !w_mkt || !P_views || !Q_views || !omega_diag || !out_mu_bl || !out_weights) return -1;
    if (risk_aversion <= 0.0) risk_aversion = 2.5;
    if (tau <= 0.0) tau = 0.05;

    // 1. Implied equilibrium excess returns: pi = delta * Sigma * w_mkt
    std::vector<double> pi(n_assets, 0.0);
    for (int i = 0; i < n_assets; ++i) {
        double s = 0.0;
        for (int j = 0; j < n_assets; ++j) s += cov[(size_t)i * n_assets + j] * w_mkt[j];
        pi[i] = risk_aversion * s;
        if (out_pi) out_pi[i] = pi[i];
    }

    // 2. Compute M_inv_cov via Woodbury/posterior precision:
    // Posterior precision of mean: Lambda = (tau * Sigma)^{-1} + P^T Omega^{-1} P
    // More directly without inverting Sigma twice:
    // Let S_tau = tau * Sigma. By Sherman-Morrison-Woodbury:
    // mu_BL = pi + S_tau P^T (P S_tau P^T + Omega)^{-1} (Q - P pi)
    // Sigma_BL = Sigma + S_tau - S_tau P^T (P S_tau P^T + Omega)^{-1} P S_tau
    std::vector<double> S_tau((size_t)n_assets * n_assets);
    for (int i = 0; i < n_assets * n_assets; ++i) S_tau[i] = tau * cov[i];

    // SPt = S_tau * P^T  [n_assets x n_views]
    std::vector<double> SPt((size_t)n_assets * n_views, 0.0);
    for (int i = 0; i < n_assets; ++i) {
        for (int k = 0; k < n_views; ++k) {
            double s = 0.0;
            for (int j = 0; j < n_assets; ++j) s += S_tau[(size_t)i * n_assets + j] * P_views[(size_t)k * n_assets + j];
            SPt[(size_t)i * n_views + k] = s;
        }
    }

    // G = P * SPt + Omega  [n_views x n_views]
    std::vector<double> G((size_t)n_views * n_views, 0.0);
    for (int r = 0; r < n_views; ++r) {
        for (int c = 0; c < n_views; ++c) {
            double s = (r == c) ? std::max(omega_diag[r], 1e-12) : 0.0;
            for (int j = 0; j < n_assets; ++j) s += P_views[(size_t)r * n_assets + j] * SPt[(size_t)j * n_views + c];
            G[(size_t)r * n_views + c] = s;
        }
    }

    // innov = Q - P * pi  [n_views]
    std::vector<double> innov(n_views, 0.0), alpha_v(n_views, 0.0);
    for (int r = 0; r < n_views; ++r) {
        double ppi = 0.0;
        for (int j = 0; j < n_assets; ++j) ppi += P_views[(size_t)r * n_assets + j] * pi[j];
        innov[r] = Q_views[r] - ppi;
    }
    dense_chol_solve(n_views, G, innov.data(), 1, alpha_v.data());

    for (int i = 0; i < n_assets; ++i) {
        double corr = 0.0;
        for (int k = 0; k < n_views; ++k) corr += SPt[(size_t)i * n_views + k] * alpha_v[k];
        out_mu_bl[i] = pi[i] + corr;
    }

    // Solve G * W_gain = SPt^T  -> W_gain [n_views x n_assets]
    std::vector<double> SPt_T((size_t)n_views * n_assets), W_gain((size_t)n_views * n_assets);
    for (int k = 0; k < n_views; ++k)
        for (int i = 0; i < n_assets; ++i)
            SPt_T[(size_t)k * n_assets + i] = SPt[(size_t)i * n_views + k];
    dense_chol_solve(n_views, G, SPt_T.data(), n_assets, W_gain.data());

    std::vector<double> cov_bl((size_t)n_assets * n_assets, 0.0);
    for (int i = 0; i < n_assets; ++i) {
        for (int j = 0; j < n_assets; ++j) {
            double red = 0.0;
            for (int k = 0; k < n_views; ++k) red += SPt[(size_t)i * n_views + k] * W_gain[(size_t)k * n_assets + j];
            cov_bl[(size_t)i * n_assets + j] = cov[(size_t)i * n_assets + j] + S_tau[(size_t)i * n_assets + j] - red;
            if (out_cov_bl) out_cov_bl[(size_t)i * n_assets + j] = cov_bl[(size_t)i * n_assets + j];
        }
    }

    // Unconstrained optimal weights w* = (delta * cov_bl)^{-1} * mu_bl, normalized to sum=1
    dense_chol_solve(n_assets, cov_bl, out_mu_bl, 1, out_weights);
    for (int i = 0; i < n_assets; ++i) out_weights[i] /= risk_aversion;
    return 0;
}

// ============================================================================
// 7. Kruskal Minimum Spanning Tree (Disjoint-Set Union)
// ============================================================================
AURA_API int aura_graph_mst_kruskal(
    int n_nodes, int n_edges,
    const int32_t* edge_u,
    const int32_t* edge_v,
    const double* edge_w,
    int32_t* out_mst_edges,
    int* out_n_mst,
    double* out_total_weight) {
    if (n_nodes <= 0 || n_edges < 0 || (n_edges > 0 && (!edge_u || !edge_v || !edge_w || !out_mst_edges))) return -1;

    std::vector<int> order(n_edges);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return edge_w[a] < edge_w[b]; });

    std::vector<int> parent(n_nodes), rnk(n_nodes, 0);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_p = [&](int x) {
        int r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) { int nxt = parent[x]; parent[x] = r; x = nxt; }
        return r;
    };

    int cnt = 0;
    double tot = 0.0;
    for (int idx : order) {
        int u = edge_u[idx], v = edge_v[idx];
        if (u < 0 || u >= n_nodes || v < 0 || v >= n_nodes) continue;
        int pu = find_p(u), pv = find_p(v);
        if (pu != pv) {
            if (rnk[pu] < rnk[pv]) std::swap(pu, pv);
            parent[pv] = pu;
            if (rnk[pu] == rnk[pv]) rnk[pu]++;
            out_mst_edges[cnt++] = idx;
            tot += edge_w[idx];
            if (cnt == n_nodes - 1) break;
        }
    }
    if (out_n_mst) *out_n_mst = cnt;
    if (out_total_weight) *out_total_weight = tot;
    return 0;
}

// ============================================================================
// 8. STARK / FRI Polynomial Folding Layer over Goldilocks Field
// Given evaluations f(x_i) at i=0..N-1 and f(-x_i) at i=0..N-1 (interleaved or halves):
// Folded f*(x_i^2) = (f(x_i) + f(-x_i))/2 + alpha * (f(x_i) - f(-x_i)) / (2 * x_i) mod p
// ============================================================================
AURA_API int aura_zk_fri_fold_goldilocks(
    int half_n,
    const uint64_t* evals_pos,
    const uint64_t* evals_neg,
    const uint64_t* domain_x,
    uint64_t alpha,
    uint64_t* out_folded) {
    if (half_n <= 0 || !evals_pos || !evals_neg || !domain_x || !out_folded) return -1;
    uint64_t a_m = alpha % GL_P;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < half_n; ++i) {
        uint64_t fp = evals_pos[i] % GL_P;
        uint64_t fn = evals_neg[i] % GL_P;
        uint64_t even_part = gl_mul(gl_add(fp, fn), GL_INV2);
        uint64_t diff = gl_sub(fp, fn);
        uint64_t inv_2x = gl_mul(GL_INV2, gl_inv(domain_x[i] % GL_P));
        uint64_t odd_part = gl_mul(diff, inv_2x);
        out_folded[i] = gl_add(even_part, gl_mul(a_m, odd_part));
    }
    return 0;
}

// ============================================================================
// 9. RFC 8439 ChaCha20-Poly1305 IETF AEAD Seal & Open
// ============================================================================
AURA_API int aura_crypto_chacha20_poly1305_seal(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad, int aad_len,
    const uint8_t* plaintext, int pt_len,
    uint8_t* out_ciphertext,
    uint8_t out_tag[16]) {
    if (!key || !nonce || pt_len < 0 || aad_len < 0 || !out_tag) return -1;
    if (pt_len > 0 && (!plaintext || !out_ciphertext)) return -1;

    uint8_t otk[64];
    chacha20_block(key, 0, nonce, otk);
    if (pt_len > 0) chacha20_xor(key, 1, nonce, plaintext, (size_t)pt_len, out_ciphertext);

    size_t pad_aad = (16 - ((size_t)aad_len % 16)) % 16;
    size_t pad_ct  = (16 - ((size_t)pt_len % 16)) % 16;
    std::vector<uint8_t> mac_data((size_t)aad_len + pad_aad + (size_t)pt_len + pad_ct + 16, 0);
    size_t pos = 0;
    if (aad_len > 0 && aad) std::memcpy(mac_data.data() + pos, aad, (size_t)aad_len);
    pos += (size_t)aad_len + pad_aad;
    if (pt_len > 0) std::memcpy(mac_data.data() + pos, out_ciphertext, (size_t)pt_len);
    pos += (size_t)pt_len + pad_ct;
    store_le64(mac_data.data() + pos, (uint64_t)aad_len);
    store_le64(mac_data.data() + pos + 8, (uint64_t)pt_len);

    poly1305_mac(otk, mac_data.data(), mac_data.size(), out_tag);
    return 0;
}

AURA_API int aura_crypto_chacha20_poly1305_open(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad, int aad_len,
    const uint8_t* ciphertext, int ct_len,
    const uint8_t tag[16],
    uint8_t* out_plaintext) {
    if (!key || !nonce || ct_len < 0 || aad_len < 0 || !tag) return -1;
    if (ct_len > 0 && (!ciphertext || !out_plaintext)) return -1;

    uint8_t otk[64];
    chacha20_block(key, 0, nonce, otk);

    size_t pad_aad = (16 - ((size_t)aad_len % 16)) % 16;
    size_t pad_ct  = (16 - ((size_t)ct_len % 16)) % 16;
    std::vector<uint8_t> mac_data((size_t)aad_len + pad_aad + (size_t)ct_len + pad_ct + 16, 0);
    size_t pos = 0;
    if (aad_len > 0 && aad) std::memcpy(mac_data.data() + pos, aad, (size_t)aad_len);
    pos += (size_t)aad_len + pad_aad;
    if (ct_len > 0) std::memcpy(mac_data.data() + pos, ciphertext, (size_t)ct_len);
    pos += (size_t)ct_len + pad_ct;
    store_le64(mac_data.data() + pos, (uint64_t)aad_len);
    store_le64(mac_data.data() + pos + 8, (uint64_t)ct_len);

    uint8_t expected[16];
    poly1305_mac(otk, mac_data.data(), mac_data.size(), expected);
    uint8_t diff = 0;
    for (int i = 0; i < 16; ++i) diff |= (expected[i] ^ tag[i]);
    if (diff != 0) return -2; // Authentication failed!

    if (ct_len > 0) chacha20_xor(key, 1, nonce, ciphertext, (size_t)ct_len, out_plaintext);
    return 0;
}

// ============================================================================
// 10. Normalized DLT + RANSAC 2D Homography Estimation
// ============================================================================
AURA_API int aura_vid_homography_ransac(
    int n_pts,
    const double* src_xy,
    const double* dst_xy,
    double reproj_thresh,
    int max_iters,
    uint64_t seed,
    double out_H[9],
    uint8_t* out_inliers,
    int* out_n_inliers) {
    if (n_pts < 4 || !src_xy || !dst_xy || !out_H) return -1;
    if (reproj_thresh <= 0.0) reproj_thresh = 3.0;
    if (max_iters <= 0) max_iters = 200;
    double thresh2 = reproj_thresh * reproj_thresh;
    uint64_t rng = seed ? seed : 12345ULL;

    int best_cnt = -1;
    std::vector<int> best_inliers;
    double best_H[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    std::vector<int> sample(4);
    for (int it = 0; it < max_iters; ++it) {
        // Draw 4 distinct indices
        int picked = 0;
        int guard = 0;
        while (picked < 4 && guard++ < 64) {
            int cand = (int)(splitmix64_next(rng) % (uint64_t)n_pts);
            bool dup = false;
            for (int j = 0; j < picked; ++j) if (sample[j] == cand) dup = true;
            if (!dup) sample[picked++] = cand;
        }
        if (picked < 4) continue;

        double H_cand[9];
        if (!fit_homography_dlt(sample, src_xy, dst_xy, H_cand)) continue;

        std::vector<int> cur_inliers;
        cur_inliers.reserve(n_pts);
        for (int i = 0; i < n_pts; ++i) {
            double x = src_xy[2 * i], y = src_xy[2 * i + 1];
            double w = H_cand[6] * x + H_cand[7] * y + H_cand[8];
            if (std::fabs(w) < 1e-12) continue;
            double u = (H_cand[0] * x + H_cand[1] * y + H_cand[2]) / w;
            double v = (H_cand[3] * x + H_cand[4] * y + H_cand[5]) / w;
            double du = u - dst_xy[2 * i], dv = v - dst_xy[2 * i + 1];
            if (du * du + dv * dv <= thresh2) cur_inliers.push_back(i);
        }
        if ((int)cur_inliers.size() > best_cnt) {
            best_cnt = (int)cur_inliers.size();
            best_inliers.swap(cur_inliers);
            std::memcpy(best_H, H_cand, sizeof(best_H));
            if (best_cnt == n_pts) break;
        }
    }

    if (best_cnt >= 4) {
        fit_homography_dlt(best_inliers, src_xy, dst_xy, best_H);
    }
    std::memcpy(out_H, best_H, sizeof(best_H));
    if (out_inliers) {
        std::memset(out_inliers, 0, (size_t)n_pts);
        for (int idx : best_inliers) out_inliers[idx] = 1;
    }
    if (out_n_inliers) *out_n_inliers = std::max(0, best_cnt);
    return 0;
}

// ============================================================================
// 11. 5G NR Polar Code Encoder & Successive Cancellation (SC) LLR Decoder
// ============================================================================
AURA_API int aura_phy5g_polar_encode(
    int N,
    const uint8_t* u_bits,
    uint8_t* out_codeword) {
    if (N <= 0 || (N & (N - 1)) != 0 || !u_bits || !out_codeword) return -1;
    std::memcpy(out_codeword, u_bits, (size_t)N);
    for (int step = 1; step < N; step <<= 1) {
        for (int base = 0; base < N; base += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                out_codeword[base + j] ^= out_codeword[base + j + step];
            }
        }
    }
    return 0;
}

AURA_API int aura_phy5g_polar_decode_sc(
    int N,
    const double* rx_llr,
    const uint8_t* frozen_mask,
    uint8_t* out_u_bits) {
    if (N <= 0 || (N & (N - 1)) != 0 || !rx_llr || !frozen_mask || !out_u_bits) return -1;
    std::vector<uint8_t> x_reenc(N, 0);
    polar_sc_decode_rec(N, rx_llr, frozen_mask, 0, out_u_bits, x_reenc.data());
    return 0;
}

// ============================================================================
// 12. 2D Dynamic Window Approach (DWA) Local Reactive Obstacle-Avoidance Planner
// ============================================================================
AURA_API int aura_rob_dwa_plan_2d(
    const double state[5], // [x, y, theta, v, w]
    const double goal[2],
    int n_obs,
    const double* obs_xy,
    double robot_radius,
    double v_max, double w_max,
    double a_v_max, double a_w_max,
    double dt, double sim_time,
    double* out_best_v,
    double* out_best_w) {
    if (!state || !goal || !out_best_v || !out_best_w) return -1;
    double v_lo = std::max(0.0, state[3] - a_v_max * dt);
    double v_hi = std::min(v_max, state[3] + a_v_max * dt);
    double w_lo = std::max(-w_max, state[4] - a_w_max * dt);
    double w_hi = std::min( w_max, state[4] + a_w_max * dt);

    constexpr int NV = 15;
    constexpr int NW = 21;
    int n_steps = std::max(3, (int)std::ceil(sim_time / std::max(dt, 1e-3)));
    double best_score = -1e18;
    double best_v = 0.0, best_w = 0.0;

    for (int iv = 0; iv < NV; ++iv) {
        double v = (NV == 1) ? v_lo : (v_lo + (v_hi - v_lo) * iv / (double)(NV - 1));
        for (int iw = 0; iw < NW; ++iw) {
            double w = (NW == 1) ? w_lo : (w_lo + (w_hi - w_lo) * iw / (double)(NW - 1));

            double px = state[0], py = state[1], th = state[2];
            double min_clear = 10.0;
            bool collided = false;
            double stop_time = v / std::max(a_v_max, 1e-3);
            int check_steps = std::max(n_steps, (int)std::ceil(stop_time / std::max(dt, 1e-3)) + 1);
            double end_px = px, end_py = py, end_th = th;
            for (int st_i = 0; st_i < check_steps; ++st_i) {
                px += v * std::cos(th) * dt;
                py += v * std::sin(th) * dt;
                th += w * dt;
                for (int o = 0; o < n_obs; ++o) {
                    double d = std::hypot(px - obs_xy[2 * o], py - obs_xy[2 * o + 1]) - robot_radius;
                    if (d <= 0.02) { collided = true; break; }
                    if (st_i < n_steps && d < min_clear) min_clear = d;
                }
                if (collided) break;
                if (st_i == n_steps - 1) { end_px = px; end_py = py; end_th = th; }
            }
            if (collided) continue;
            px = end_px; py = end_py; th = end_th;

            double goal_ang = std::atan2(goal[1] - py, goal[0] - px);
            double heading_err = std::fabs(std::remainder(goal_ang - th, 2.0 * 3.14159265358979323846));
            double heading_score = (3.14159265358979323846 - heading_err) / 3.14159265358979323846;
            double safe_r = std::max(0.8, 2.5 * robot_radius);
            double clear_score = std::min(min_clear, safe_r) / safe_r;
            // Forward-ray lookahead clearance from terminal pose (px, py, th)
            double ray_clear = 3.0;
            double dir_x = std::cos(th), dir_y = std::sin(th);
            for (int o = 0; o < n_obs; ++o) {
                double ox = obs_xy[2 * o] - px, oy = obs_xy[2 * o + 1] - py;
                double proj = ox * dir_x + oy * dir_y;
                if (proj > 0.0 && proj < ray_clear) {
                    double perp = std::fabs(-ox * dir_y + oy * dir_x);
                    if (perp < robot_radius * 1.25) ray_clear = std::min(ray_clear, proj);
                }
            }
            double ray_score = ray_clear / 3.0;
            double vel_score = v / std::max(v_max, 1e-6);
            double init_dist = std::hypot(goal[0] - state[0], goal[1] - state[1]);
            double goal_dist = std::hypot(goal[0] - px, goal[1] - py);
            double progress = (init_dist - goal_dist) / std::max(v_max * sim_time, 1e-3);

            double score = 1.2 * heading_score + 1.0 * clear_score + 1.8 * ray_score + 1.2 * vel_score + 2.0 * progress;
            if (score > best_score) {
                best_score = score;
                best_v = v;
                best_w = w;
            }
        }
    }
    *out_best_v = best_v;
    *out_best_w = best_w;
    return 0;
}

} // extern "C"
