/*
 * AURA v1.5 Pro Cross-Cutting Capabilities:
 *   1. Optimization : aura_opt_lbfgs (Limited-Memory BFGS + Armijo backtracking)
 *   2. DSP/Spectral : aura_sig_stft_f64 (Hann-windowed STFT) & aura_sig_fir_filter_f64
 *   3. Robotics Pro : aura_rob_voxel_downsample_3d & aura_rob_rrt_star_2d (RRT*)
 *   4. Integrity    : aura_crypto_sha256_batch & aura_crypto_merkle_root_sha256
 *
 * Zero external dependencies, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr double kPi = 3.1415926535897932384626433832795;

static inline int get_nthreads() {
    aura_info_t info;
    aura_info(&info);
    return info.active_threads > 0 ? info.active_threads : 1;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double dot_vec(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

/* ============================================================================
 * FIPS 180-4 SHA-256 Implementation (Zero External Dependencies)
 * ============================================================================ */

static constexpr uint32_t kSha256K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(uint32_t st[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4*i]) << 24) |
               (static_cast<uint32_t>(block[4*i+1]) << 16) |
               (static_cast<uint32_t>(block[4*i+2]) << 8) |
               block[4*i+3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        const uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void sha256_one(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    size_t i = 0;
    for (; i + 64 <= len; i += 64) sha256_transform(st, data + i);
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - i;
    if (rem > 0) std::memcpy(tail, data + i, rem);
    tail[rem] = 0x80;
    const size_t pad_blocks = (rem + 9 <= 64) ? 1 : 2;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_off = pad_blocks * 64 - 8;
    for (int k = 0; k < 8; ++k) tail[len_off + k] = static_cast<uint8_t>((bit_len >> (56 - 8 * k)) & 0xFF);
    for (size_t b = 0; b < pad_blocks; ++b) sha256_transform(st, tail + b * 64);
    for (int k = 0; k < 8; ++k) {
        out[4*k+0] = static_cast<uint8_t>((st[k] >> 24) & 0xFF);
        out[4*k+1] = static_cast<uint8_t>((st[k] >> 16) & 0xFF);
        out[4*k+2] = static_cast<uint8_t>((st[k] >> 8) & 0xFF);
        out[4*k+3] = static_cast<uint8_t>(st[k] & 0xFF);
    }
}

/* Line-segment collision check on 2D occupancy grid */
static bool segment_free(
    const uint8_t* occ, int w, int h,
    double x0, double y0, double x1, double y1) {
    const double dx = x1 - x0, dy = y1 - y0;
    const double dist = std::hypot(dx, dy);
    const int steps = std::max(2, static_cast<int>(std::ceil(dist * 2.0)));
    for (int s = 0; s <= steps; ++s) {
        const double t = static_cast<double>(s) / steps;
        const int ix = static_cast<int>(std::floor(x0 + t * dx));
        const int iy = static_cast<int>(std::floor(y0 + t * dy));
        if (ix < 0 || ix >= w || iy < 0 || iy >= h || occ[iy * w + ix]) return false;
    }
    return true;
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. LIMITED-MEMORY BFGS (L-BFGS) QUASI-NEWTON OPTIMIZER
 * ============================================================================ */

AURA_API int aura_opt_lbfgs(
    int n,
    double* x,
    aura_opt_fg_fn fg_fn,
    void* user_data,
    int m_history,
    int max_iter,
    double grad_tol,
    double* out_fval,
    int* out_iters) {
    if (n <= 0 || !x || !fg_fn || max_iter <= 0) return -1;
    const int m = std::max(1, std::min(32, m_history));

    std::vector<double> g(n), g_new(n), x_new(n), q(n), d(n);
    std::vector<std::vector<double>> s_hist, y_hist;
    std::vector<double> rho_hist;

    double f = fg_fn(n, x, g.data(), user_data);
    int iter = 0;

    for (; iter < max_iter; ++iter) {
        const double gnorm = std::sqrt(dot_vec(g.data(), g.data(), n));
        if (gnorm <= grad_tol) break;

        // L-BFGS two-loop recursion
        q = g;
        const int k_hist = static_cast<int>(s_hist.size());
        std::vector<double> alpha(k_hist, 0.0);
        for (int i = k_hist - 1; i >= 0; --i) {
            alpha[i] = rho_hist[i] * dot_vec(s_hist[i].data(), q.data(), n);
            for (int j = 0; j < n; ++j) q[j] -= alpha[i] * y_hist[i][j];
        }
        double gamma = 1.0;
        if (k_hist > 0) {
            const double sy = dot_vec(s_hist.back().data(), y_hist.back().data(), n);
            const double yy = dot_vec(y_hist.back().data(), y_hist.back().data(), n);
            if (yy > 1e-24 && sy > 0.0) gamma = sy / yy;
        }
        for (int j = 0; j < n; ++j) d[j] = gamma * q[j];
        for (int i = 0; i < k_hist; ++i) {
            const double beta = rho_hist[i] * dot_vec(y_hist[i].data(), d.data(), n);
            for (int j = 0; j < n; ++j) d[j] += s_hist[i][j] * (alpha[i] - beta);
        }
        for (int j = 0; j < n; ++j) d[j] = -d[j];

        // Ensure descent direction
        double dg = dot_vec(d.data(), g.data(), n);
        if (dg >= 0.0) {
            for (int j = 0; j < n; ++j) d[j] = -g[j];
            dg = -gnorm * gnorm;
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
        }

        // Armijo backtracking line search
        double step = 1.0;
        double f_new = f;
        bool accepted = false;
        for (int ls = 0; ls < 25; ++ls) {
            for (int j = 0; j < n; ++j) x_new[j] = x[j] + step * d[j];
            f_new = fg_fn(n, x_new.data(), g_new.data(), user_data);
            if (std::isfinite(f_new) && f_new <= f + 1e-4 * step * dg) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;

        std::vector<double> s_vec(n), y_vec(n);
        for (int j = 0; j < n; ++j) {
            s_vec[j] = x_new[j] - x[j];
            y_vec[j] = g_new[j] - g[j];
            x[j] = x_new[j];
            g[j] = g_new[j];
        }
        f = f_new;

        const double sy = dot_vec(s_vec.data(), y_vec.data(), n);
        if (sy > 1e-18) {
            if (static_cast<int>(s_hist.size()) == m) {
                s_hist.erase(s_hist.begin());
                y_hist.erase(y_hist.begin());
                rho_hist.erase(rho_hist.begin());
            }
            s_hist.push_back(std::move(s_vec));
            y_hist.push_back(std::move(y_vec));
            rho_hist.push_back(1.0 / sy);
        }
    }

    if (out_fval) *out_fval = f;
    if (out_iters) *out_iters = iter;
    return 0;
}

/* ============================================================================
 * 2. DSP / SPECTRAL: HANN-WINDOWED STFT & PARALLEL FIR FILTER
 * ============================================================================ */

AURA_API int aura_sig_stft_f64(
    const double* signal,
    int n_samples,
    int n_fft,
    int hop_len,
    double* out_re,
    double* out_im,
    int* out_n_frames) {
    if (!signal || n_samples <= 0 || n_fft <= 1 || hop_len <= 0 || !out_re || !out_im) return -1;
    const int n_frames = (n_samples >= n_fft) ? (1 + (n_samples - n_fft) / hop_len) : 0;
    if (out_n_frames) *out_n_frames = n_frames;
    if (n_frames <= 0) return 0;

    const int n_bins = n_fft / 2 + 1;
    std::vector<double> win(n_fft);
    for (int i = 0; i < n_fft; ++i) {
        win[i] = 0.5 * (1.0 - std::cos(2.0 * kPi * i / n_fft));
    }

    const int nthr = get_nthreads();
    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> in_re(n_fft), in_im(n_fft, 0.0), fk_re(n_fft), fk_im(n_fft);
        #pragma omp for schedule(static)
        for (int f = 0; f < n_frames; ++f) {
            const double* seg = signal + static_cast<size_t>(f) * hop_len;
            for (int i = 0; i < n_fft; ++i) in_re[i] = seg[i] * win[i];
            std::fill(in_im.begin(), in_im.end(), 0.0);
            aura_fft_1d_f64(in_re.data(), in_im.data(), fk_re.data(), fk_im.data(), n_fft, 0);
            const size_t off = static_cast<size_t>(f) * n_bins;
            std::memcpy(out_re + off, fk_re.data(), sizeof(double) * n_bins);
            std::memcpy(out_im + off, fk_im.data(), sizeof(double) * n_bins);
        }
    }
    return 0;
}

AURA_API int aura_sig_fir_filter_f64(
    const double* signal, int n_samples,
    const double* taps, int n_taps,
    double* out) {
    if (!signal || !taps || !out || n_samples <= 0 || n_taps <= 0) return -1;
    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n_samples; ++i) {
        double acc = 0.0;
        const int kmax = std::min(i + 1, n_taps);
        for (int k = 0; k < kmax; ++k) acc += taps[k] * signal[i - k];
        out[i] = acc;
    }
    return 0;
}

/* ============================================================================
 * 3. ROBOTICS PRO: 3D VOXEL GRID DOWNSAMPLER & CONTINUOUS 2D RRT* PLANNER
 * ============================================================================ */

AURA_API int aura_rob_voxel_downsample_3d(
    int n_pts,
    const double* pts,
    double voxel_size,
    int max_out,
    double* out_pts,
    int* out_n) {
    if (n_pts <= 0 || !pts || voxel_size <= 0.0 || !out_pts || !out_n) return -1;
    const double inv_v = 1.0 / voxel_size;

    struct VoxelAcc { double sx = 0, sy = 0, sz = 0; int cnt = 0; };
    struct KeyHash {
        size_t operator()(uint64_t k) const { return static_cast<size_t>(splitmix64(k)); }
    };
    auto pack_key = [](int64_t ix, int64_t iy, int64_t iz) -> uint64_t {
        // 21-bit signed offset per axis (covers +/- 1M voxels per axis)
        constexpr int64_t BIAS = 1LL << 20;
        constexpr uint64_t MASK = (1ULL << 21) - 1ULL;
        return ((static_cast<uint64_t>(ix + BIAS) & MASK) << 42) |
               ((static_cast<uint64_t>(iy + BIAS) & MASK) << 21) |
               (static_cast<uint64_t>(iz + BIAS) & MASK);
    };

    std::unordered_map<uint64_t, VoxelAcc, KeyHash> grid;
    grid.reserve(static_cast<size_t>(n_pts) / 2 + 16);
    for (int i = 0; i < n_pts; ++i) {
        const double x = pts[3*i], y = pts[3*i+1], z = pts[3*i+2];
        const uint64_t key = pack_key(
            static_cast<int64_t>(std::floor(x * inv_v)),
            static_cast<int64_t>(std::floor(y * inv_v)),
            static_cast<int64_t>(std::floor(z * inv_v)));
        auto& acc = grid[key];
        acc.sx += x; acc.sy += y; acc.sz += z; ++acc.cnt;
    }

    int written = 0;
    for (const auto& kv : grid) {
        if (max_out > 0 && written >= max_out) break;
        const double inv = 1.0 / kv.second.cnt;
        out_pts[3*written + 0] = kv.second.sx * inv;
        out_pts[3*written + 1] = kv.second.sy * inv;
        out_pts[3*written + 2] = kv.second.sz * inv;
        ++written;
    }
    *out_n = written;
    return 0;
}

AURA_API int aura_rob_rrt_star_2d(
    int w, int h,
    const uint8_t* occ_grid,
    double sx, double sy,
    double gx, double gy,
    double step_size,
    double rewire_radius,
    int max_iters,
    uint64_t seed,
    int max_path_len,
    double* out_path_xy,
    int* out_path_len,
    double* out_cost) {
    if (w <= 0 || h <= 0 || !occ_grid || !out_path_len || step_size <= 0.0) return -1;

    struct Node { double x, y, cost; int parent; };
    std::vector<Node> tree;
    tree.reserve(max_iters + 2);
    tree.push_back({sx, sy, 0.0, -1});

    uint64_t rng = seed ? seed : 20261203ULL;
    auto rand01 = [&]() {
        rng = splitmix64(rng);
        return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
    };

    int best_goal_idx = -1;
    double best_goal_cost = std::numeric_limits<double>::infinity();

    for (int it = 0; it < max_iters; ++it) {
        // 10% goal bias
        double rx, ry;
        if (rand01() < 0.10) {
            rx = gx; ry = gy;
        } else {
            rx = rand01() * (w - 1);
            ry = rand01() * (h - 1);
        }

        // Nearest node
        int near_i = 0;
        double best_d2 = 1e30;
        for (int i = 0; i < static_cast<int>(tree.size()); ++i) {
            const double d2 = (tree[i].x - rx)*(tree[i].x - rx) + (tree[i].y - ry)*(tree[i].y - ry);
            if (d2 < best_d2) { best_d2 = d2; near_i = i; }
        }
        const double dist = std::sqrt(best_d2);
        double nx = rx, ny = ry;
        if (dist > step_size) {
            nx = tree[near_i].x + (rx - tree[near_i].x) * (step_size / dist);
            ny = tree[near_i].y + (ry - tree[near_i].y) * (step_size / dist);
        }
        if (!segment_free(occ_grid, w, h, tree[near_i].x, tree[near_i].y, nx, ny)) continue;

        // RRT* best parent selection within rewire_radius
        const double r2 = rewire_radius * rewire_radius;
        std::vector<int> near_ids;
        int best_parent = near_i;
        double min_cost = tree[near_i].cost + std::hypot(nx - tree[near_i].x, ny - tree[near_i].y);

        for (int i = 0; i < static_cast<int>(tree.size()); ++i) {
            const double d2 = (tree[i].x - nx)*(tree[i].x - nx) + (tree[i].y - ny)*(tree[i].y - ny);
            if (d2 <= r2) {
                near_ids.push_back(i);
                const double c = tree[i].cost + std::sqrt(d2);
                if (c < min_cost && segment_free(occ_grid, w, h, tree[i].x, tree[i].y, nx, ny)) {
                    min_cost = c;
                    best_parent = i;
                }
            }
        }

        const int new_id = static_cast<int>(tree.size());
        tree.push_back({nx, ny, min_cost, best_parent});

        // RRT* rewiring
        for (int nb : near_ids) {
            const double d = std::hypot(tree[nb].x - nx, tree[nb].y - ny);
            if (min_cost + d < tree[nb].cost && segment_free(occ_grid, w, h, nx, ny, tree[nb].x, tree[nb].y)) {
                tree[nb].parent = new_id;
                tree[nb].cost = min_cost + d;
            }
        }

        // Check connection to goal
        const double dg = std::hypot(gx - nx, gy - ny);
        if (dg <= step_size * 1.5 && segment_free(occ_grid, w, h, nx, ny, gx, gy)) {
            if (min_cost + dg < best_goal_cost) {
                best_goal_cost = min_cost + dg;
                best_goal_idx = new_id;
            }
        }
    }

    if (best_goal_idx < 0) {
        *out_path_len = 0;
        if (out_cost) *out_cost = -1.0;
        return 1;
    }

    std::vector<std::pair<double, double>> pts;
    pts.push_back({gx, gy});
    for (int cur = best_goal_idx; cur != -1; cur = tree[cur].parent) {
        pts.push_back({tree[cur].x, tree[cur].y});
    }
    std::reverse(pts.begin(), pts.end());
    const int plen = static_cast<int>(pts.size());
    *out_path_len = plen;
    if (out_cost) *out_cost = best_goal_cost;
    if (out_path_xy && max_path_len > 0) {
        const int cn = std::min(plen, max_path_len);
        for (int i = 0; i < cn; ++i) {
            out_path_xy[2*i+0] = pts[i].first;
            out_path_xy[2*i+1] = pts[i].second;
        }
    }
    return 0;
}

/* ============================================================================
 * 4. CRYPTOGRAPHIC INTEGRITY: BATCH SHA-256 & MERKLE TREE ROOT
 * ============================================================================ */

AURA_API int aura_crypto_sha256_batch(
    int n_msgs,
    const uint8_t* const* msgs,
    const int32_t* msg_lens,
    uint8_t* out_digests) {
    if (n_msgs <= 0 || !msgs || !msg_lens || !out_digests) return -1;
    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n_msgs; ++i) {
        sha256_one(msgs[i], static_cast<size_t>(msg_lens[i]), out_digests + static_cast<size_t>(i) * 32);
    }
    return 0;
}

AURA_API int aura_crypto_merkle_root_sha256(
    int n_leaves,
    const uint8_t* leaf_hashes,
    uint8_t out_root[32]) {
    if (n_leaves <= 0 || !leaf_hashes || !out_root) return -1;
    std::vector<uint8_t> cur(leaf_hashes, leaf_hashes + static_cast<size_t>(n_leaves) * 32);
    int count = n_leaves;
    const int nthr = get_nthreads();

    while (count > 1) {
        const int next_cnt = (count + 1) / 2;
        std::vector<uint8_t> nxt(static_cast<size_t>(next_cnt) * 32);
        #pragma omp parallel for num_threads(nthr) schedule(static) if (next_cnt >= 64)
        for (int i = 0; i < next_cnt; ++i) {
            uint8_t pair[64];
            const int l = 2 * i;
            const int r = (l + 1 < count) ? (l + 1) : l; // Bitcoin/standard duplicate-last-leaf rule
            std::memcpy(pair, cur.data() + static_cast<size_t>(l) * 32, 32);
            std::memcpy(pair + 32, cur.data() + static_cast<size_t>(r) * 32, 32);
            sha256_one(pair, 64, nxt.data() + static_cast<size_t>(i) * 32);
        }
        cur.swap(nxt);
        count = next_cnt;
    }
    std::memcpy(out_root, cur.data(), 32);
    return 0;
}

}  // extern "C"
