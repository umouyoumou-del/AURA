#include "aura.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stack>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// ============================================================================
// Goldilocks Field Arithmetic (p = 2^64 - 2^32 + 1) for Poseidon ZK Hash
// ============================================================================
static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;

inline uint64_t gl_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a + b;
    if (s >= GL_P) s -= GL_P;
    return (uint64_t)s;
}

inline uint64_t gl_mul(uint64_t a, uint64_t b) {
    unsigned __int128 p = (unsigned __int128)a * b;
    return (uint64_t)(p % GL_P);
}

inline uint64_t gl_pow7(uint64_t x) {
    uint64_t x2 = gl_mul(x, x);
    uint64_t x3 = gl_mul(x2, x);
    uint64_t x4 = gl_mul(x2, x2);
    return gl_mul(x3, x4);
}

// Deterministic SplitMix64 round constants for Goldilocks Poseidon (t=12)
inline uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (z ^ (z >> 31)) % GL_P;
}

// Circulant MDS matrix for width t=12 (Plonky2-style small-integer MDS)
static constexpr uint64_t POSEIDON_MDS_ROW[12] = {
    7, 1, 3, 8, 8, 3, 4, 9, 10, 6, 15, 1
};

inline void poseidon_mds_mul(uint64_t st[12]) {
    uint64_t out[12];
    for (int i = 0; i < 12; ++i) {
        unsigned __int128 acc = 0;
        for (int j = 0; j < 12; ++j) {
            acc += (unsigned __int128)POSEIDON_MDS_ROW[(j - i + 12) % 12] * st[j];
        }
        out[i] = (uint64_t)(acc % GL_P);
    }
    std::memcpy(st, out, sizeof(out));
}

// ============================================================================
// Cholesky helper for UKF
// ============================================================================
bool cholesky_4x4(const double A[16], double L[16]) {
    std::memset(L, 0, 16 * sizeof(double));
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * 4 + j];
            for (int k = 0; k < j; ++k) s -= L[i * 4 + k] * L[j * 4 + k];
            if (i == j) {
                if (s <= 1e-15) s = 1e-12;
                L[i * 4 + j] = std::sqrt(s);
            } else {
                L[i * 4 + j] = s / L[j * 4 + j];
            }
        }
    }
    return true;
}

} // anonymous namespace

extern "C" {

// ============================================================================
// 1. FlashAttention-2 Online-Softmax Tiled Attention (with GQA + Causal Mask)
// Q: [B, H, Sq, D], K/V: [B, H_kv, Skv, D], O: [B, H, Sq, D]
// ============================================================================
AURA_API int aura_llm_flash_attn_f32(
    int B, int H, int H_kv, int Sq, int Skv, int D,
    const float* Q, const float* K, const float* V,
    int is_causal,
    float scale,
    int tile_size,
    float* O) {
    if (B <= 0 || H <= 0 || H_kv <= 0 || (H % H_kv) != 0 || Sq <= 0 || Skv <= 0 || D <= 0) return -1;
    if (!Q || !K || !V || !O) return -1;
    if (scale <= 0.0f) scale = 1.0f / std::sqrt((float)D);
    int Br = (tile_size >= 8 && tile_size <= 128) ? tile_size : 32;
    int Bc = Br;
    int gqa_ratio = H / H_kv;
    int n_q_tiles = (Sq + Br - 1) / Br;
    int total_tasks = B * H * n_q_tiles;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int task = 0; task < total_tasks; ++task) {
        int qt = task % n_q_tiles;
        int bh = task / n_q_tiles;
        int h = bh % H;
        int b = bh / H;
        int h_kv = h / gqa_ratio;

        int q_start = qt * Br;
        int q_end = std::min(Sq, q_start + Br);
        int q_len = q_end - q_start;

        const float* Q_base = Q + ((size_t)(b * H + h) * Sq) * D;
        const float* K_base = K + ((size_t)(b * H_kv + h_kv) * Skv) * D;
        const float* V_base = V + ((size_t)(b * H_kv + h_kv) * Skv) * D;
        float* O_base = O + ((size_t)(b * H + h) * Sq) * D;

        std::vector<float> m_i(q_len, -std::numeric_limits<float>::infinity());
        std::vector<float> l_i(q_len, 0.0f);
        std::vector<float> acc((size_t)q_len * D, 0.0f);
        std::vector<float> S_tile((size_t)q_len * Bc, 0.0f);

        int kv_limit = is_causal ? std::min(Skv, q_end) : Skv;

        for (int kv_start = 0; kv_start < kv_limit; kv_start += Bc) {
            int kv_end = std::min(kv_limit, kv_start + Bc);
            int kv_len = kv_end - kv_start;

            // Compute S_tile = Q_tile * K_tile^T * scale
            for (int r = 0; r < q_len; ++r) {
                int qi = q_start + r;
                const float* qr = Q_base + (size_t)qi * D;
                float row_max = m_i[r];
                for (int c = 0; c < kv_len; ++c) {
                    int ki = kv_start + c;
                    if (is_causal && ki > qi) {
                        S_tile[(size_t)r * Bc + c] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const float* kc = K_base + (size_t)ki * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qr[d] * kc[d];
                    float sc = dot * scale;
                    S_tile[(size_t)r * Bc + c] = sc;
                    if (sc > row_max) row_max = sc;
                }

                // Online softmax rescaling
                float old_m = m_i[r];
                float alpha = (old_m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(old_m - row_max);
                float* acc_r = acc.data() + (size_t)r * D;
                if (alpha != 1.0f) {
                    for (int d = 0; d < D; ++d) acc_r[d] *= alpha;
                }
                float l_new = l_i[r] * alpha;
                for (int c = 0; c < kv_len; ++c) {
                    float s_val = S_tile[(size_t)r * Bc + c];
                    if (s_val == -std::numeric_limits<float>::infinity()) continue;
                    float p = std::exp(s_val - row_max);
                    l_new += p;
                    const float* vc = V_base + (size_t)(kv_start + c) * D;
                    for (int d = 0; d < D; ++d) acc_r[d] += p * vc[d];
                }
                m_i[r] = row_max;
                l_i[r] = l_new;
            }
        }

        for (int r = 0; r < q_len; ++r) {
            float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            float* out_r = O_base + (size_t)(q_start + r) * D;
            const float* acc_r = acc.data() + (size_t)r * D;
            for (int d = 0; d < D; ++d) out_r[d] = acc_r[d] * inv_l;
        }
    }
    return 0;
}

// ============================================================================
// 2. Rotary Position Embedding (RoPE) — In-Place [B, S, H, D]
// ============================================================================
AURA_API int aura_llm_rope_apply_f32(
    int B, int S, int H, int D,
    int pos_offset,
    float theta_base,
    float pos_scale,
    float* X) {
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0 || (D & 1) != 0 || !X) return -1;
    if (theta_base <= 0.0f) theta_base = 10000.0f;
    if (pos_scale <= 0.0f) pos_scale = 1.0f;
    int half = D / 2;
    std::vector<double> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0 / std::pow((double)theta_base, (2.0 * i) / (double)D);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int bs = 0; bs < B * S; ++bs) {
        int s = bs % S;
        double pos = ((double)(s + pos_offset)) / (double)pos_scale;
        float* base = X + (size_t)bs * H * D;
        for (int i = 0; i < half; ++i) {
            double ang = pos * inv_freq[i];
            float c = (float)std::cos(ang);
            float sn = (float)std::sin(ang);
            for (int h = 0; h < H; ++h) {
                float* xh = base + (size_t)h * D;
                float x0 = xh[i];
                float x1 = xh[i + half];
                xh[i]        = x0 * c - x1 * sn;
                xh[i + half] = x0 * sn + x1 * c;
            }
        }
    }
    return 0;
}

// ============================================================================
// 3. Exact Mean-Centered PCA via Native SVD
// ============================================================================
AURA_API int aura_sci_pca_svd_f64(
    int n_samples, int n_features, int n_components,
    const double* X,
    double* out_mean,
    double* out_components,
    double* out_explained_var_ratio,
    double* out_projected) {
    if (n_samples <= 1 || n_features <= 0 || n_components <= 0 || !X || !out_components) return -1;
    int k_max = std::min(n_samples, n_features);
    int k = std::min(n_components, k_max);

    std::vector<double> mean(n_features, 0.0);
    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < n_features; ++j) mean[j] += X[(size_t)i * n_features + j];
    }
    for (int j = 0; j < n_features; ++j) mean[j] /= (double)n_samples;
    if (out_mean) std::memcpy(out_mean, mean.data(), (size_t)n_features * sizeof(double));

    std::vector<double> Xc((size_t)n_samples * n_features);
    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < n_features; ++j) {
            Xc[(size_t)i * n_features + j] = X[(size_t)i * n_features + j] - mean[j];
        }
    }

    std::vector<double> U((size_t)n_samples * k_max, 0.0);
    std::vector<double> S(k_max, 0.0);
    std::vector<double> Vt((size_t)k_max * n_features, 0.0);
    int rc = aura_dsvd(Xc.data(), U.data(), S.data(), Vt.data(), n_samples, n_features);
    if (rc != 0) return rc;

    double total_var = 0.0;
    for (int i = 0; i < k_max; ++i) total_var += S[i] * S[i];
    if (total_var <= 1e-30) total_var = 1.0;

    for (int c = 0; c < k; ++c) {
        std::memcpy(out_components + (size_t)c * n_features, Vt.data() + (size_t)c * n_features,
                    (size_t)n_features * sizeof(double));
        if (out_explained_var_ratio) {
            out_explained_var_ratio[c] = (S[c] * S[c]) / total_var;
        }
    }

    if (out_projected) {
        for (int i = 0; i < n_samples; ++i) {
            for (int c = 0; c < k; ++c) {
                out_projected[(size_t)i * k + c] = U[(size_t)i * k_max + c] * S[c];
            }
        }
    }
    return 0;
}

// ============================================================================
// 4. Hagan (2002) SABR Stochastic Volatility Implied Vol Batch
// ============================================================================
AURA_API int aura_fin_sabr_vol_batch(
    int n,
    const double* F,
    const double* K,
    const double* T,
    double alpha, double beta, double rho, double nu,
    double atm_eps,
    double* out_vol) {
    if (n <= 0 || !F || !K || !T || !out_vol || alpha <= 0.0) return -1;
    if (atm_eps <= 0.0) atm_eps = 1e-7;
    double omb = 1.0 - beta;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        double f = F[i], k = K[i], t = T[i];
        if (f <= 0.0 || k <= 0.0 || t <= 0.0) {
            out_vol[i] = 0.0;
            continue;
        }
        double fk = f * k;
        double fk_pow = std::pow(fk, 0.5 * omb);
        double corr = 1.0 + (
            (omb * omb / 24.0) * (alpha * alpha) / (fk_pow * fk_pow)
            + 0.25 * rho * beta * nu * alpha / fk_pow
            + ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu
        ) * t;

        if (std::fabs(f - k) <= atm_eps * std::max(1.0, f)) {
            out_vol[i] = (alpha / std::pow(f, omb)) * corr;
            continue;
        }

        double log_fk = std::log(f / k);
        double log2 = log_fk * log_fk;
        double z = (nu / alpha) * fk_pow * log_fk;
        double xz = 1.0;
        if (std::fabs(z) > 1e-8) {
            double sq = std::sqrt(1.0 - 2.0 * rho * z + z * z);
            double x = std::log((sq + z - rho) / (1.0 - rho));
            xz = z / x;
        }
        double denom = fk_pow * (1.0 + (omb * omb / 24.0) * log2 + (omb * omb * omb * omb / 1920.0) * log2 * log2);
        out_vol[i] = (alpha / denom) * xz * corr;
    }
    return 0;
}

// ============================================================================
// 5. Fixed-Income Bond YTM, Modified Duration & Convexity Batch Solver
// ============================================================================
AURA_API int aura_fin_bond_ytm_batch(
    int n,
    const double* face,
    const double* coupon_rate,
    const int32_t* freq,
    const int32_t* n_periods,
    const double* mkt_price,
    double* out_ytm,
    double* out_mod_dur,
    double* out_convexity) {
    if (n <= 0 || !face || !coupon_rate || !freq || !n_periods || !mkt_price || !out_ytm) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        double F = face[i];
        int m = std::max(1, (int)freq[i]);
        int N = std::max(1, (int)n_periods[i]);
        double c = F * coupon_rate[i] / (double)m;
        double mp = mkt_price[i];

        // Initial yield guess
        double y = std::max(0.001, (coupon_rate[i] + (F - mp) / ((double)N / (double)m * F)) / ((F + mp) * 0.5 / F));
        if (!std::isfinite(y) || y <= -0.5) y = 0.05;

        double dp = 0.0, d2p = 0.0;
        for (int it = 0; it < 50; ++it) {
            double r = y / (double)m;
            double p = 0.0;
            dp = 0.0;
            d2p = 0.0;
            double df = 1.0 / (1.0 + r);
            double df_k = df;
            for (int k = 1; k <= N; ++k) {
                double cf = (k == N) ? (c + F) : c;
                double t = (double)k / (double)m;
                p += cf * df_k;
                dp += -t * cf * df_k * df;
                d2p += t * (t + 1.0 / (double)m) * cf * df_k * df * df;
                df_k *= df;
            }
            double diff = p - mp;
            if (std::fabs(diff) < 1e-11) break;
            if (std::fabs(dp) > 1e-14) {
                double yn = y - diff / dp;
                if (yn <= -0.9 * (double)m) yn = 0.5 * (y - 0.5);
                if (std::fabs(yn - y) < 1e-12) { y = yn; break; }
                y = yn;
            }
        }
        out_ytm[i] = y;
        if (out_mod_dur) out_mod_dur[i] = -dp / std::max(mp, 1e-12);
        if (out_convexity) out_convexity[i] = d2p / std::max(mp, 1e-12);
    }
    return 0;
}

// ============================================================================
// 6. Brandes Exact Betweenness Centrality (CSR Graph, OpenMP Parallel)
// ============================================================================
AURA_API int aura_graph_betweenness_brandes(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    int normalized,
    int directed,
    double* out_bc) {
    if (n_nodes <= 0 || !indptr || !indices || !out_bc) return -1;
    std::memset(out_bc, 0, (size_t)n_nodes * sizeof(double));

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<double> local_bc(n_nodes, 0.0);
        std::vector<std::vector<int>> pred(n_nodes);
        std::vector<int> dist(n_nodes);
        std::vector<double> sigma(n_nodes);
        std::vector<double> delta(n_nodes);
        std::vector<int> order;
        order.reserve(n_nodes);
        std::queue<int> q;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int s = 0; s < n_nodes; ++s) {
            for (int i = 0; i < n_nodes; ++i) pred[i].clear();
            std::fill(dist.begin(), dist.end(), -1);
            std::fill(sigma.begin(), sigma.end(), 0.0);
            order.clear();

            dist[s] = 0;
            sigma[s] = 1.0;
            q.push(s);

            while (!q.empty()) {
                int v = q.front();
                q.pop();
                order.push_back(v);
                int dv = dist[v];
                for (int e = indptr[v]; e < indptr[v + 1]; ++e) {
                    int w = indices[e];
                    if (dist[w] < 0) {
                        dist[w] = dv + 1;
                        q.push(w);
                    }
                    if (dist[w] == dv + 1) {
                        sigma[w] += sigma[v];
                        pred[w].push_back(v);
                    }
                }
            }

            std::fill(delta.begin(), delta.end(), 0.0);
            for (int idx = (int)order.size() - 1; idx >= 0; --idx) {
                int w = order[idx];
                double coeff = (1.0 + delta[w]) / std::max(sigma[w], 1e-30);
                for (int v : pred[w]) {
                    delta[v] += sigma[v] * coeff;
                }
                if (w != s) local_bc[w] += delta[w];
            }
        }

#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (int i = 0; i < n_nodes; ++i) out_bc[i] += local_bc[i];
        }
    }

    double scale = directed ? 1.0 : 0.5;
    if (normalized && n_nodes > 2) {
        double denom = (double)(n_nodes - 1) * (double)(n_nodes - 2);
        scale = 1.0 / denom;
        if (!directed) scale *= 2.0; // standard NetworkX undirected normalization: 2 / ((n-1)(n-2)) * (0.5 * sum) = 1 / ((n-1)(n-2))
        scale = 1.0 / denom;
    }
    for (int i = 0; i < n_nodes; ++i) out_bc[i] *= scale;
    return 0;
}

// ============================================================================
// 7. Goldilocks Poseidon ZK Permutation & 2-to-1 Sponge Hash (t=12, x^7)
// ============================================================================
AURA_API int aura_zk_poseidon_hash_goldilocks(
    int n_pairs,
    const uint64_t* left_in,
    const uint64_t* right_in,
    int partial_rounds,
    uint64_t* out_hashes) {
    if (n_pairs <= 0 || !left_in || !right_in || !out_hashes) return -1;
    int R_F = 8;
    int R_P = (partial_rounds >= 10 && partial_rounds <= 64) ? partial_rounds : 22;
    int total_rounds = R_F + R_P;

    std::vector<uint64_t> rc((size_t)total_rounds * 12);
    uint64_t seed = 0x504F534549444F4EULL; // "POSEIDON"
    for (size_t i = 0; i < rc.size(); ++i) rc[i] = splitmix64(seed);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int idx = 0; idx < n_pairs; ++idx) {
        uint64_t st[12];
        for (int i = 0; i < 4; ++i) st[i]     = left_in[(size_t)idx * 4 + i] % GL_P;
        for (int i = 0; i < 4; ++i) st[i + 4] = right_in[(size_t)idx * 4 + i] % GL_P;
        for (int i = 8; i < 12; ++i) st[i]    = 0ULL;

        int r_half = R_F / 2;
        int r_idx = 0;
        for (int r = 0; r < r_half; ++r, ++r_idx) {
            for (int i = 0; i < 12; ++i) st[i] = gl_pow7(gl_add(st[i], rc[(size_t)r_idx * 12 + i]));
            poseidon_mds_mul(st);
        }
        for (int r = 0; r < R_P; ++r, ++r_idx) {
            for (int i = 0; i < 12; ++i) st[i] = gl_add(st[i], rc[(size_t)r_idx * 12 + i]);
            st[0] = gl_pow7(st[0]);
            poseidon_mds_mul(st);
        }
        for (int r = 0; r < r_half; ++r, ++r_idx) {
            for (int i = 0; i < 12; ++i) st[i] = gl_pow7(gl_add(st[i], rc[(size_t)r_idx * 12 + i]));
            poseidon_mds_mul(st);
        }

        for (int i = 0; i < 4; ++i) out_hashes[(size_t)idx * 4 + i] = st[i];
    }
    return 0;
}

// ============================================================================
// 8. RFC 2104 HMAC-SHA256 Batch (using aura_crypto_sha256_batch)
// ============================================================================
AURA_API int aura_crypto_hmac_sha256_batch(
    int n_msgs,
    const uint8_t* key, int key_len,
    const uint8_t* const* msgs,
    const int32_t* msg_lens,
    uint8_t* out_macs) {
    if (n_msgs <= 0 || !key || key_len < 0 || !msgs || !msg_lens || !out_macs) return -1;

    uint8_t k_block[64];
    std::memset(k_block, 0, 64);
    if (key_len > 64) {
        const uint8_t* kptr[1] = {key};
        int32_t klen[1] = {(int32_t)key_len};
        aura_crypto_sha256_batch(1, kptr, klen, k_block);
    } else if (key_len > 0) {
        std::memcpy(k_block, key, (size_t)key_len);
    }

    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = (uint8_t)(k_block[i] ^ 0x36U);
        opad[i] = (uint8_t)(k_block[i] ^ 0x5CU);
    }

    // Prepare inner buffers: ipad || msg
    std::vector<std::vector<uint8_t>> inner_bufs(n_msgs);
    std::vector<const uint8_t*> inner_ptrs(n_msgs);
    std::vector<int32_t> inner_lens(n_msgs);
    for (int i = 0; i < n_msgs; ++i) {
        int ml = std::max(0, (int)msg_lens[i]);
        inner_bufs[i].resize(64 + (size_t)ml);
        std::memcpy(inner_bufs[i].data(), ipad, 64);
        if (ml > 0) std::memcpy(inner_bufs[i].data() + 64, msgs[i], (size_t)ml);
        inner_ptrs[i] = inner_bufs[i].data();
        inner_lens[i] = 64 + ml;
    }

    std::vector<uint8_t> inner_digests((size_t)n_msgs * 32);
    aura_crypto_sha256_batch(n_msgs, inner_ptrs.data(), inner_lens.data(), inner_digests.data());

    // Prepare outer buffers: opad || inner_digest
    std::vector<uint8_t> outer_all((size_t)n_msgs * 96);
    std::vector<const uint8_t*> outer_ptrs(n_msgs);
    std::vector<int32_t> outer_lens(n_msgs, 96);
    for (int i = 0; i < n_msgs; ++i) {
        uint8_t* dst = outer_all.data() + (size_t)i * 96;
        std::memcpy(dst, opad, 64);
        std::memcpy(dst + 64, inner_digests.data() + (size_t)i * 32, 32);
        outer_ptrs[i] = dst;
    }

    return aura_crypto_sha256_batch(n_msgs, outer_ptrs.data(), outer_lens.data(), out_macs);
}

// ============================================================================
// 9. 5-Stage Canny Edge Detector (Gaussian -> Sobel -> NMS -> Hysteresis)
// ============================================================================
AURA_API int aura_vid_canny_edges_2d(
    int w, int h,
    const float* img_gray,
    float low_thresh,
    float high_thresh,
    uint8_t* out_edges) {
    if (w < 3 || h < 3 || !img_gray || !out_edges) return -1;
    std::memset(out_edges, 0, (size_t)w * h);

    // Stage 1: 3x3 Gaussian blur [1 2 1; 2 4 2; 1 2 1] / 16
    std::vector<float> blur((size_t)w * h, 0.0f);
    for (int y = 0; y < h; ++y) {
        int y0 = std::max(0, y - 1), y2 = std::min(h - 1, y + 1);
        for (int x = 0; x < w; ++x) {
            int x0 = std::max(0, x - 1), x2 = std::min(w - 1, x + 1);
            float v = img_gray[(size_t)y0 * w + x0] + 2.0f * img_gray[(size_t)y0 * w + x] + img_gray[(size_t)y0 * w + x2]
                    + 2.0f * img_gray[(size_t)y * w + x0] + 4.0f * img_gray[(size_t)y * w + x] + 2.0f * img_gray[(size_t)y * w + x2]
                    + img_gray[(size_t)y2 * w + x0] + 2.0f * img_gray[(size_t)y2 * w + x] + img_gray[(size_t)y2 * w + x2];
            blur[(size_t)y * w + x] = v * 0.0625f;
        }
    }

    // Stage 2: Sobel gradients
    std::vector<float> mag((size_t)w * h, 0.0f);
    std::vector<uint8_t> dir((size_t)w * h, 0);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            float gx = -blur[(size_t)(y - 1) * w + (x - 1)] + blur[(size_t)(y - 1) * w + (x + 1)]
                       - 2.0f * blur[(size_t)y * w + (x - 1)] + 2.0f * blur[(size_t)y * w + (x + 1)]
                       - blur[(size_t)(y + 1) * w + (x - 1)] + blur[(size_t)(y + 1) * w + (x + 1)];
            float gy = -blur[(size_t)(y - 1) * w + (x - 1)] - 2.0f * blur[(size_t)(y - 1) * w + x] - blur[(size_t)(y - 1) * w + (x + 1)]
                       + blur[(size_t)(y + 1) * w + (x - 1)] + 2.0f * blur[(size_t)(y + 1) * w + x] + blur[(size_t)(y + 1) * w + (x + 1)];
            mag[(size_t)y * w + x] = std::hypot(gx, gy);
            float ang = std::atan2(gy, gx) * (180.0f / 3.14159265f);
            if (ang < 0.0f) ang += 180.0f;
            if (ang < 22.5f || ang >= 157.5f) dir[(size_t)y * w + x] = 0;      // 0 deg
            else if (ang < 67.5f)             dir[(size_t)y * w + x] = 1;      // 45 deg
            else if (ang < 112.5f)            dir[(size_t)y * w + x] = 2;      // 90 deg
            else                              dir[(size_t)y * w + x] = 3;      // 135 deg
        }
    }

    // Stage 3 & 4: Non-Maximum Suppression + Double Threshold
    std::vector<uint8_t> cls((size_t)w * h, 0); // 0=none, 1=weak, 2=strong
    std::queue<int> q;
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            float m = mag[(size_t)y * w + x];
            if (m < low_thresh) continue;
            float m1 = 0.0f, m2 = 0.0f;
            uint8_t d = dir[(size_t)y * w + x];
            if (d == 0) {
                m1 = mag[(size_t)y * w + (x - 1)]; m2 = mag[(size_t)y * w + (x + 1)];
            } else if (d == 1) {
                m1 = mag[(size_t)(y - 1) * w + (x - 1)]; m2 = mag[(size_t)(y + 1) * w + (x + 1)];
            } else if (d == 2) {
                m1 = mag[(size_t)(y - 1) * w + x]; m2 = mag[(size_t)(y + 1) * w + x];
            } else {
                m1 = mag[(size_t)(y - 1) * w + (x + 1)]; m2 = mag[(size_t)(y + 1) * w + (x - 1)];
            }
            if (m >= m1 && m >= m2) {
                if (m >= high_thresh) {
                    cls[(size_t)y * w + x] = 2;
                    out_edges[(size_t)y * w + x] = 255;
                    q.push(y * w + x);
                } else {
                    cls[(size_t)y * w + x] = 1;
                }
            }
        }
    }

    // Stage 5: Hysteresis BFS
    while (!q.empty()) {
        int idx = q.front();
        q.pop();
        int cy = idx / w, cx = idx % w;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = cx + dx, ny = cy + dy;
                if (nx >= 1 && nx < w - 1 && ny >= 1 && ny < h - 1) {
                    int nidx = ny * w + nx;
                    if (cls[nidx] == 1) {
                        cls[nidx] = 2;
                        out_edges[nidx] = 255;
                        q.push(nidx);
                    }
                }
            }
        }
    }
    return 0;
}

// ============================================================================
// 10. DOCA / QoS RFC 2698 Two-Rate Three-Color Marker (trTCM) Packet Policer
// ============================================================================
AURA_API int aura_net_token_bucket_police(
    int n_pkts,
    const double* timestamps_sec,
    const int32_t* pkt_bytes,
    double cir_bps, double cbs_bytes,
    double pir_bps, double pbs_bytes,
    uint8_t* out_colors) {
    if (n_pkts <= 0 || !timestamps_sec || !pkt_bytes || !out_colors) return -1;
    double cir_Bps = cir_bps / 8.0;
    double pir_Bps = pir_bps / 8.0;
    double tc = cbs_bytes;
    double tp = pbs_bytes;
    double prev_t = timestamps_sec[0];

    for (int i = 0; i < n_pkts; ++i) {
        double dt = std::max(0.0, timestamps_sec[i] - prev_t);
        prev_t = timestamps_sec[i];
        tc = std::min(cbs_bytes, tc + cir_Bps * dt);
        tp = std::min(pbs_bytes, tp + pir_Bps * dt);

        double b = (double)pkt_bytes[i];
        if (tp < b) {
            out_colors[i] = 2; // Red (exceeds PIR/PBS)
        } else if (tc < b) {
            tp -= b;
            out_colors[i] = 1; // Yellow (exceeds CIR/CBS, within PIR/PBS)
        } else {
            tp -= b;
            tc -= b;
            out_colors[i] = 0; // Green (conforming)
        }
    }
    return 0;
}

// ============================================================================
// 11. 2D Unscented Kalman Filter (UKF) — Nonlinear IMU + GPS Sensor Fusion
// State: [x, y, theta, v]
// ============================================================================
AURA_API int aura_rob_ukf_fuse_2d(
    int n_steps,
    double dt,
    const double init_state[4],
    const double* imu_accel,
    const double* imu_yawrate,
    const double* gps_xy,
    const uint8_t* gps_valid,
    double q_accel, double q_yawrate, double r_gps,
    double kappa,
    double* out_states) {
    if (n_steps <= 0 || !init_state || !imu_accel || !imu_yawrate || !out_states) return -1;
    constexpr int N = 4;
    constexpr int NSIG = 2 * N + 1;
    double alpha = 0.3;
    double beta = 2.0;
    double lam = alpha * alpha * (N + kappa) - N;
    double scale = std::sqrt(std::max(1e-6, N + lam));

    double wm[NSIG], wc[NSIG];
    wm[0] = lam / (N + lam);
    wc[0] = wm[0] + (1.0 - alpha * alpha + beta);
    for (int i = 1; i < NSIG; ++i) {
        wm[i] = 0.5 / (N + lam);
        wc[i] = wm[i];
    }

    double x[N];
    for (int i = 0; i < N; ++i) x[i] = init_state[i];
    double P[16] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 0.1, 0.0,
        0.0, 0.0, 0.0, 0.5
    };
    double Q[16] = {
        0.25 * q_accel * dt * dt * dt * dt + 1e-6, 0.0, 0.0, 0.0,
        0.0, 0.25 * q_accel * dt * dt * dt * dt + 1e-6, 0.0, 0.0,
        0.0, 0.0, q_yawrate * dt * dt + 1e-6, 0.0,
        0.0, 0.0, 0.0, q_accel * dt * dt + 1e-6
    };

    for (int k = 0; k < n_steps; ++k) {
        double a = imu_accel[k];
        double w = imu_yawrate[k];

        // Generate 2N+1 sigma points
        double L[16];
        cholesky_4x4(P, L);
        double sig[NSIG][N];
        for (int i = 0; i < N; ++i) sig[0][i] = x[i];
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < N; ++i) {
                sig[1 + j][i]     = x[i] + scale * L[i * N + j];
                sig[1 + N + j][i] = x[i] - scale * L[i * N + j];
            }
        }

        // Propagate sigma points through nonlinear unicycle kinematics
        double ysig[NSIG][N];
        for (int s = 0; s < NSIG; ++s) {
            double px = sig[s][0], py = sig[s][1], th = sig[s][2], v = sig[s][3];
            double th_mid = th + 0.5 * w * dt;
            double v_mid = v + 0.5 * a * dt;
            ysig[s][0] = px + v_mid * std::cos(th_mid) * dt;
            ysig[s][1] = py + v_mid * std::sin(th_mid) * dt;
            ysig[s][2] = th + w * dt;
            ysig[s][3] = v + a * dt;
        }

        // Predicted mean
        double xp[N] = {0.0, 0.0, 0.0, 0.0};
        for (int s = 0; s < NSIG; ++s) {
            for (int i = 0; i < N; ++i) xp[i] += wm[s] * ysig[s][i];
        }

        // Predicted covariance
        double Pp[16];
        std::memcpy(Pp, Q, sizeof(Pp));
        for (int s = 0; s < NSIG; ++s) {
            double d[N];
            for (int i = 0; i < N; ++i) d[i] = ysig[s][i] - xp[i];
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) Pp[i * N + j] += wc[s] * d[i] * d[j];
            }
        }

        // GPS Measurement Update (if valid)
        if (gps_xy && gps_valid && gps_valid[k]) {
            double S00 = Pp[0] + r_gps, S01 = Pp[1];
            double S10 = Pp[4],         S11 = Pp[5] + r_gps;
            double det = S00 * S11 - S01 * S10;
            if (std::fabs(det) > 1e-12) {
                double invS[4] = { S11 / det, -S01 / det, -S10 / det, S00 / det };
                // Cross-covariance Pxz = Pp[:, 0:2]
                double K[8];
                for (int i = 0; i < N; ++i) {
                    K[i * 2 + 0] = Pp[i * N + 0] * invS[0] + Pp[i * N + 1] * invS[2];
                    K[i * 2 + 1] = Pp[i * N + 0] * invS[1] + Pp[i * N + 1] * invS[3];
                }
                double innov0 = gps_xy[2 * k + 0] - xp[0];
                double innov1 = gps_xy[2 * k + 1] - xp[1];
                for (int i = 0; i < N; ++i) {
                    xp[i] += K[i * 2 + 0] * innov0 + K[i * 2 + 1] * innov1;
                }
                // P = Pp - K * S * K^T
                for (int i = 0; i < N; ++i) {
                    for (int j = 0; j < N; ++j) {
                        double ks0 = K[i * 2 + 0] * S00 + K[i * 2 + 1] * S10;
                        double ks1 = K[i * 2 + 0] * S01 + K[i * 2 + 1] * S11;
                        Pp[i * N + j] -= (ks0 * K[j * 2 + 0] + ks1 * K[j * 2 + 1]);
                    }
                }
                // Symmetrize
                for (int i = 0; i < N; ++i) {
                    for (int j = i + 1; j < N; ++j) {
                        double avg = 0.5 * (Pp[i * N + j] + Pp[j * N + i]);
                        Pp[i * N + j] = avg;
                        Pp[j * N + i] = avg;
                    }
                }
            }
        }

        std::memcpy(x, xp, sizeof(x));
        std::memcpy(P, Pp, sizeof(P));
        for (int i = 0; i < N; ++i) out_states[(size_t)k * N + i] = x[i];
    }
    return 0;
}

} // extern "C"
