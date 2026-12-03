/*
 * AURA v1.0 RAPIDS-Style Data Analytics, FAISS/CAGRA Vector Search & cuGraph Engine
 *
 * 1. Parallel Scan, Sort & Hash GroupBy Aggregation (cuDF / CUB style):
 *    - aura_df_prefix_sum_f64       : Two-pass OpenMP parallel inclusive/exclusive scan
 *    - aura_df_radix_sort_i64       : 8-bit LSD Radix Sort with optional payload
 *    - aura_df_hash_groupby_agg     : Per-thread open-addressing hash GroupBy (COUNT/SUM/MIN/MAX)
 *
 * 2. Vector Search (FAISS IVF-Flat & NVIDIA CAGRA-style Graph ANN):
 *    - aura_vec_flat_topk_f32       : Exact SIMD/OpenMP Flat Top-K (L2 / Inner Product)
 *    - aura_vec_ivf_flat_search_f32 : FAISS IVF-Flat (k-means++ + inverted lists + multi-probe)
 *    - aura_vec_cagra_search_f32    : CAGRA-style fixed-degree k-NN graph + beam search (itopk)
 *
 * 3. Graph Analytics (cuGraph style, CSR):
 *    - aura_graph_pagerank          : Parallel PageRank with dangling-mass redistribution
 *    - aura_graph_bfs               : Frontier-based Breadth-First Search
 *    - aura_graph_sssp_dijkstra     : Weighted Single-Source Shortest Path (Dijkstra)
 *    - aura_graph_community_lpa     : Modularity-guided Weighted Label Propagation + Q score
 *
 * Zero external dependencies, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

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

static inline float vec_dist_f32(const float* a, const float* b, int dim, int metric) {
    // metric: 0 = squared L2 (smaller is closer), 1 = negative inner product (smaller is closer)
    float acc = 0.0f;
    if (metric == 0) {
        for (int d = 0; d < dim; ++d) {
            const float diff = a[d] - b[d];
            acc += diff * diff;
        }
        return acc;
    } else {
        for (int d = 0; d < dim; ++d) {
            acc += a[d] * b[d];
        }
        return -acc;
    }
}

struct AggSlot {
    int64_t count = 0;
    double sum = 0.0;
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
};

/* Compact open-addressing hash table for int64 -> AggSlot */
struct FastGroupMap {
    std::vector<int64_t> keys;
    std::vector<uint8_t> used;
    std::vector<AggSlot> vals;
    size_t mask = 0;
    size_t size = 0;

    explicit FastGroupMap(size_t init_cap = 1024) {
        size_t cap = 64;
        while (cap < init_cap) cap <<= 1;
        keys.assign(cap, 0);
        used.assign(cap, 0);
        vals.resize(cap);
        mask = cap - 1;
    }

    void rehash() {
        const size_t ncap = (mask + 1) * 2;
        std::vector<int64_t> nk(ncap, 0);
        std::vector<uint8_t> nu(ncap, 0);
        std::vector<AggSlot> nv(ncap);
        const size_t nmask = ncap - 1;
        for (size_t i = 0; i <= mask; ++i) {
            if (!used[i]) continue;
            size_t h = static_cast<size_t>(splitmix64(static_cast<uint64_t>(keys[i]))) & nmask;
            while (nu[h]) h = (h + 1) & nmask;
            nu[h] = 1;
            nk[h] = keys[i];
            nv[h] = vals[i];
        }
        keys.swap(nk);
        used.swap(nu);
        vals.swap(nv);
        mask = nmask;
    }

    inline void add(int64_t k, double v) {
        if ((size + 1) * 10 >= (mask + 1) * 7) rehash();
        size_t h = static_cast<size_t>(splitmix64(static_cast<uint64_t>(k))) & mask;
        while (used[h] && keys[h] != k) h = (h + 1) & mask;
        if (!used[h]) {
            used[h] = 1;
            keys[h] = k;
            vals[h] = {1, v, v, v};
            ++size;
        } else {
            AggSlot& s = vals[h];
            ++s.count;
            s.sum += v;
            if (v < s.vmin) s.vmin = v;
            if (v > s.vmax) s.vmax = v;
        }
    }

    inline void merge_slot(int64_t k, const AggSlot& o) {
        if ((size + 1) * 10 >= (mask + 1) * 7) rehash();
        size_t h = static_cast<size_t>(splitmix64(static_cast<uint64_t>(k))) & mask;
        while (used[h] && keys[h] != k) h = (h + 1) & mask;
        if (!used[h]) {
            used[h] = 1;
            keys[h] = k;
            vals[h] = o;
            ++size;
        } else {
            AggSlot& s = vals[h];
            s.count += o.count;
            s.sum += o.sum;
            if (o.vmin < s.vmin) s.vmin = o.vmin;
            if (o.vmax > s.vmax) s.vmax = o.vmax;
        }
    }
};

}  // namespace

extern "C" {

/* ============================================================================
 * 1. PARALLEL SCAN, RADIX SORT & HASH GROUPBY AGGREGATION (cuDF / CUB style)
 * ============================================================================ */

AURA_API int aura_df_prefix_sum_f64(
    int n,
    const double* in,
    double* out,
    int inclusive) {
    if (n <= 0 || !in || !out) return -1;
    const int nthr = get_nthreads();
    if (n < 4096 || nthr == 1) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            if (inclusive) {
                acc += in[i];
                out[i] = acc;
            } else {
                out[i] = acc;
                acc += in[i];
            }
        }
        return 0;
    }

    // Two-pass block-parallel prefix scan
    const int nblocks = nthr * 4;
    const int bsize = (n + nblocks - 1) / nblocks;
    std::vector<double> block_sums(nblocks, 0.0);

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int b = 0; b < nblocks; ++b) {
        const int s = b * bsize;
        const int e = std::min(n, s + bsize);
        double acc = 0.0;
        for (int i = s; i < e; ++i) {
            if (inclusive) {
                acc += in[i];
                out[i] = acc;
            } else {
                out[i] = acc;
                acc += in[i];
            }
        }
        block_sums[b] = acc;
    }

    double offset = 0.0;
    for (int b = 0; b < nblocks; ++b) {
        const double bs = block_sums[b];
        block_sums[b] = offset;
        offset += bs;
    }

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int b = 1; b < nblocks; ++b) {
        const int s = b * bsize;
        const int e = std::min(n, s + bsize);
        const double off = block_sums[b];
        for (int i = s; i < e; ++i) out[i] += off;
    }
    return 0;
}

AURA_API int aura_df_radix_sort_i64(
    int n,
    int64_t* keys,
    int32_t* payload) {
    if (n <= 1 || !keys) return (n < 0 || !keys) ? -1 : 0;

    // Flip sign bit so unsigned radix order equals signed int64 order
    constexpr uint64_t SIGN = 1ULL << 63;
    std::vector<uint64_t> src_k(n), dst_k(n);
    std::vector<int32_t> src_p, dst_p;
    if (payload) {
        src_p.assign(payload, payload + n);
        dst_p.resize(n);
    }
    for (int i = 0; i < n; ++i) src_k[i] = static_cast<uint64_t>(keys[i]) ^ SIGN;

    for (int pass = 0; pass < 8; ++pass) {
        const int shift = pass * 8;
        int cnt[256] = {0};
        for (int i = 0; i < n; ++i) ++cnt[(src_k[i] >> shift) & 0xFF];
        // Skip pass if all keys share the same byte
        bool single = false;
        for (int b = 0; b < 256; ++b) {
            if (cnt[b] == n) { single = true; break; }
        }
        if (single) continue;

        int pos[256];
        int acc = 0;
        for (int b = 0; b < 256; ++b) { pos[b] = acc; acc += cnt[b]; }
        if (payload) {
            for (int i = 0; i < n; ++i) {
                const int d = pos[(src_k[i] >> shift) & 0xFF]++;
                dst_k[d] = src_k[i];
                dst_p[d] = src_p[i];
            }
            src_p.swap(dst_p);
        } else {
            for (int i = 0; i < n; ++i) {
                const int d = pos[(src_k[i] >> shift) & 0xFF]++;
                dst_k[d] = src_k[i];
            }
        }
        src_k.swap(dst_k);
    }

    for (int i = 0; i < n; ++i) keys[i] = static_cast<int64_t>(src_k[i] ^ SIGN);
    if (payload) std::memcpy(payload, src_p.data(), sizeof(int32_t) * n);
    return 0;
}

AURA_API int aura_df_hash_groupby_agg(
    int n,
    const int64_t* keys,
    const double* vals,
    int max_groups,
    int* out_n_groups,
    int64_t* out_keys,
    int64_t* out_counts,
    double* out_sums,
    double* out_mins,
    double* out_maxs) {
    if (n <= 0 || !keys || !vals || !out_n_groups) return -1;
    const int nthr = get_nthreads();
    std::vector<FastGroupMap> locals;
    locals.reserve(nthr);
    for (int t = 0; t < nthr; ++t) locals.emplace_back(1024);

    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        FastGroupMap& mp = locals[tid];
        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            mp.add(keys[i], vals[i]);
        }
    }

    FastGroupMap& merged = locals[0];
    for (int t = 1; t < nthr; ++t) {
        const FastGroupMap& lo = locals[t];
        for (size_t i = 0; i <= lo.mask; ++i) {
            if (lo.used[i]) merged.merge_slot(lo.keys[i], lo.vals[i]);
        }
    }

    std::vector<std::pair<int64_t, AggSlot>> items;
    items.reserve(merged.size);
    for (size_t i = 0; i <= merged.mask; ++i) {
        if (merged.used[i]) items.emplace_back(merged.keys[i], merged.vals[i]);
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    const int ng = static_cast<int>(items.size());
    *out_n_groups = ng;
    const int copy_n = (max_groups > 0) ? std::min(ng, max_groups) : ng;
    for (int i = 0; i < copy_n; ++i) {
        if (out_keys)   out_keys[i]   = items[i].first;
        if (out_counts) out_counts[i] = items[i].second.count;
        if (out_sums)   out_sums[i]   = items[i].second.sum;
        if (out_mins)   out_mins[i]   = items[i].second.vmin;
        if (out_maxs)   out_maxs[i]   = items[i].second.vmax;
    }
    return 0;
}

/* ============================================================================
 * 2. VECTOR SEARCH: EXACT FLAT, FAISS IVF-FLAT & CAGRA GRAPH ANN
 * ============================================================================ */

AURA_API int aura_vec_flat_topk_f32(
    int n_db, int n_queries, int dim, int k, int metric,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists) {
    if (n_db <= 0 || n_queries <= 0 || dim <= 0 || k <= 0 || !db || !queries || !out_ids || !out_dists)
        return -1;
    const int kk = std::min(k, n_db);
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int q = 0; q < n_queries; ++q) {
        const float* qv = queries + static_cast<size_t>(q) * dim;
        std::vector<std::pair<float, int32_t>> cand(n_db);
        for (int i = 0; i < n_db; ++i) {
            cand[i] = {vec_dist_f32(qv, db + static_cast<size_t>(i) * dim, dim, metric), i};
        }
        std::partial_sort(cand.begin(), cand.begin() + kk, cand.end());
        for (int j = 0; j < kk; ++j) {
            out_dists[static_cast<size_t>(q) * k + j] = cand[j].first;
            out_ids[static_cast<size_t>(q) * k + j]   = cand[j].second;
        }
    }
    return 0;
}

AURA_API int aura_vec_ivf_flat_search_f32(
    int n_db, int n_queries, int dim, int k, int metric,
    int n_list, int n_probe, int kmeans_iters,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists) {
    if (n_db <= 0 || n_queries <= 0 || dim <= 0 || k <= 0 || !db || !queries || !out_ids || !out_dists)
        return -1;
    n_list = std::max(1, std::min(n_list, n_db));
    n_probe = std::max(1, std::min(n_probe, n_list));
    kmeans_iters = std::max(1, kmeans_iters);
    const int kk = std::min(k, n_db);
    const int nthr = get_nthreads();

    // 1. Deterministic k-means++ initialization on db
    std::vector<float> centroids(static_cast<size_t>(n_list) * dim, 0.0f);
    std::vector<float> min_d2(n_db, std::numeric_limits<float>::infinity());
    uint64_t rng_st = 20261203ULL;
    int first = static_cast<int>(splitmix64(rng_st++) % n_db);
    std::memcpy(centroids.data(), db + static_cast<size_t>(first) * dim, sizeof(float) * dim);

    for (int c = 1; c < n_list; ++c) {
        const float* prev_c = centroids.data() + static_cast<size_t>(c - 1) * dim;
        double sum_d = 0.0;
        for (int i = 0; i < n_db; ++i) {
            float d = vec_dist_f32(db + static_cast<size_t>(i) * dim, prev_c, dim, 0);
            if (d < min_d2[i]) min_d2[i] = d;
            sum_d += min_d2[i];
        }
        double target = (static_cast<double>(splitmix64(rng_st++) >> 11) / 9007199254740992.0) * sum_d;
        int pick = n_db - 1;
        double acc = 0.0;
        for (int i = 0; i < n_db; ++i) {
            acc += min_d2[i];
            if (acc >= target) { pick = i; break; }
        }
        std::memcpy(centroids.data() + static_cast<size_t>(c) * dim,
                    db + static_cast<size_t>(pick) * dim, sizeof(float) * dim);
    }

    // 2. Lloyd's k-means iterations (OpenMP parallel assignment)
    std::vector<int32_t> assign(n_db, 0);
    for (int it = 0; it < kmeans_iters; ++it) {
        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int i = 0; i < n_db; ++i) {
            const float* xv = db + static_cast<size_t>(i) * dim;
            float best_d = std::numeric_limits<float>::infinity();
            int best_c = 0;
            for (int c = 0; c < n_list; ++c) {
                float d = vec_dist_f32(xv, centroids.data() + static_cast<size_t>(c) * dim, dim, 0);
                if (d < best_d) { best_d = d; best_c = c; }
            }
            assign[i] = best_c;
        }
        std::vector<double> csum(static_cast<size_t>(n_list) * dim, 0.0);
        std::vector<int> ccnt(n_list, 0);
        for (int i = 0; i < n_db; ++i) {
            const int c = assign[i];
            ++ccnt[c];
            const float* xv = db + static_cast<size_t>(i) * dim;
            double* cs = csum.data() + static_cast<size_t>(c) * dim;
            for (int d = 0; d < dim; ++d) cs[d] += xv[d];
        }
        for (int c = 0; c < n_list; ++c) {
            if (ccnt[c] > 0) {
                const double inv = 1.0 / ccnt[c];
                float* dst = centroids.data() + static_cast<size_t>(c) * dim;
                const double* cs = csum.data() + static_cast<size_t>(c) * dim;
                for (int d = 0; d < dim; ++d) dst[d] = static_cast<float>(cs[d] * inv);
            }
        }
    }

    // 3. Build inverted lists
    std::vector<std::vector<int32_t>> invlists(n_list);
    for (int i = 0; i < n_db; ++i) invlists[assign[i]].push_back(i);

    // 4. Multi-probe IVF-Flat query search
    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int q = 0; q < n_queries; ++q) {
        const float* qv = queries + static_cast<size_t>(q) * dim;
        std::vector<std::pair<float, int>> c_dists(n_list);
        for (int c = 0; c < n_list; ++c) {
            c_dists[c] = {vec_dist_f32(qv, centroids.data() + static_cast<size_t>(c) * dim, dim, 0), c};
        }
        std::partial_sort(c_dists.begin(), c_dists.begin() + n_probe, c_dists.end());

        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(static_cast<size_t>(n_db / n_list + 16) * n_probe);
        for (int p = 0; p < n_probe; ++p) {
            const auto& lst = invlists[c_dists[p].second];
            for (int32_t id : lst) {
                cand.emplace_back(vec_dist_f32(qv, db + static_cast<size_t>(id) * dim, dim, metric), id);
            }
        }
        const int take = std::min<int>(kk, static_cast<int>(cand.size()));
        std::partial_sort(cand.begin(), cand.begin() + take, cand.end());
        for (int j = 0; j < kk; ++j) {
            if (j < take) {
                out_dists[static_cast<size_t>(q) * k + j] = cand[j].first;
                out_ids[static_cast<size_t>(q) * k + j]   = cand[j].second;
            } else {
                out_dists[static_cast<size_t>(q) * k + j] = std::numeric_limits<float>::infinity();
                out_ids[static_cast<size_t>(q) * k + j]   = -1;
            }
        }
    }
    return 0;
}

AURA_API int aura_vec_cagra_search_f32(
    int n_db, int n_queries, int dim, int k, int metric,
    int graph_degree, int itopk_size, int max_iters,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists) {
    if (n_db <= 0 || n_queries <= 0 || dim <= 0 || k <= 0 || !db || !queries || !out_ids || !out_dists)
        return -1;
    const int deg = std::max(4, std::min(graph_degree, n_db - 1));
    const int itopk = std::max(k, std::min(itopk_size, n_db));
    const int kk = std::min(k, n_db);
    const int nthr = get_nthreads();

    // 1. Build CAGRA-style fixed-degree k-NN graph:
    //    Fast coarse k-means partitioning -> intra-bucket exact k-NN + small-world bridges
    //    -> 2 NN-Descent local-join refinements -> CAGRA reverse-edge merge
    std::vector<int32_t> graph(static_cast<size_t>(n_db) * deg, -1);
    std::vector<std::vector<std::pair<float, int32_t>>> adj(n_db);

    const int n_part = std::max(1, std::min(64, n_db / std::max(32, deg * 2)));
    std::vector<float> p_cent(static_cast<size_t>(n_part) * dim, 0.0f);
    uint64_t p_rng = 987654321ULL;
    for (int c = 0; c < n_part; ++c) {
        int pick = static_cast<int>(splitmix64(p_rng++) % n_db);
        std::memcpy(p_cent.data() + static_cast<size_t>(c) * dim, db + static_cast<size_t>(pick) * dim, sizeof(float) * dim);
    }
    std::vector<int32_t> p_assign(n_db, 0);
    for (int it = 0; it < 3; ++it) {
        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int i = 0; i < n_db; ++i) {
            const float* xv = db + static_cast<size_t>(i) * dim;
            float bd = std::numeric_limits<float>::infinity();
            int bc = 0;
            for (int c = 0; c < n_part; ++c) {
                float d = vec_dist_f32(xv, p_cent.data() + static_cast<size_t>(c) * dim, dim, 0);
                if (d < bd) { bd = d; bc = c; }
            }
            p_assign[i] = bc;
        }
        std::vector<double> cs(static_cast<size_t>(n_part) * dim, 0.0);
        std::vector<int> cc(n_part, 0);
        for (int i = 0; i < n_db; ++i) {
            int c = p_assign[i]; ++cc[c];
            const float* xv = db + static_cast<size_t>(i) * dim;
            for (int d = 0; d < dim; ++d) cs[static_cast<size_t>(c) * dim + d] += xv[d];
        }
        for (int c = 0; c < n_part; ++c) {
            if (cc[c] > 0) {
                double inv = 1.0 / cc[c];
                for (int d = 0; d < dim; ++d) p_cent[static_cast<size_t>(c) * dim + d] = static_cast<float>(cs[static_cast<size_t>(c) * dim + d] * inv);
            }
        }
    }
    std::vector<std::vector<int32_t>> buckets(n_part);
    for (int i = 0; i < n_db; ++i) buckets[p_assign[i]].push_back(i);

    // Initialize each node from its partition + random long-range bridges
    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 16)
    for (int i = 0; i < n_db; ++i) {
        uint64_t st = splitmix64(static_cast<uint64_t>(i) * 1315423911ULL + 7ULL);
        const auto& bkt = buckets[p_assign[i]];
        const float* iv = db + static_cast<size_t>(i) * dim;
        std::vector<std::pair<float, int32_t>> scored;
        const int bcap = std::min<int>(static_cast<int>(bkt.size()), deg * 4);
        scored.reserve(bcap + 8);
        const int step = std::max(1, static_cast<int>(bkt.size()) / std::max(1, bcap));
        for (int idx = 0; idx < static_cast<int>(bkt.size()); idx += step) {
            int32_t nb = bkt[idx];
            if (nb == i) continue;
            scored.emplace_back(vec_dist_f32(iv, db + static_cast<size_t>(nb) * dim, dim, metric), nb);
        }
        for (int r = 0; r < 6; ++r) {
            int32_t nb = static_cast<int32_t>(splitmix64(st++) % n_db);
            if (nb != i) scored.emplace_back(vec_dist_f32(iv, db + static_cast<size_t>(nb) * dim, dim, metric), nb);
        }
        const int keep = std::min<int>(deg, static_cast<int>(scored.size()));
        std::partial_sort(scored.begin(), scored.begin() + keep, scored.end());
        scored.resize(keep);
        adj[i] = std::move(scored);
    }

    // 2 NN-Descent local-join refinements
    for (int iter = 0; iter < 2; ++iter) {
        std::vector<std::vector<int32_t>> rev(n_db);
        for (int i = 0; i < n_db; ++i) {
            for (const auto& p : adj[i]) rev[p.second].push_back(i);
        }
        std::vector<std::vector<std::pair<float, int32_t>>> next_adj(n_db);
        #pragma omp parallel for num_threads(nthr) schedule(dynamic, 16)
        for (int i = 0; i < n_db; ++i) {
            std::vector<int32_t> cands;
            cands.reserve(deg * 6);
            for (const auto& p : adj[i]) {
                cands.push_back(p.second);
                const int cap2 = std::min<int>(deg / 2, static_cast<int>(adj[p.second].size()));
                for (int j = 0; j < cap2; ++j) cands.push_back(adj[p.second][j].second);
            }
            const int rcap = std::min<int>(deg / 2, static_cast<int>(rev[i].size()));
            for (int r = 0; r < rcap; ++r) cands.push_back(rev[i][r]);
            std::sort(cands.begin(), cands.end());
            cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

            std::vector<std::pair<float, int32_t>> scored;
            scored.reserve(cands.size());
            const float* iv = db + static_cast<size_t>(i) * dim;
            for (int32_t nb : cands) {
                if (nb == i) continue;
                scored.emplace_back(vec_dist_f32(iv, db + static_cast<size_t>(nb) * dim, dim, metric), nb);
            }
            const int keep = std::min<int>(deg, static_cast<int>(scored.size()));
            std::partial_sort(scored.begin(), scored.begin() + keep, scored.end());
            scored.resize(keep);
            next_adj[i] = std::move(scored);
        }
        adj.swap(next_adj);
    }

    // CAGRA reverse-edge merge (keep top 3/4 forward + 1/4 reverse for navigability)
    std::vector<std::vector<int32_t>> rev_final(n_db);
    for (int i = 0; i < n_db; ++i) {
        for (const auto& p : adj[i]) rev_final[p.second].push_back(i);
    }
    const int fwd_keep = (deg * 3) / 4;
    for (int i = 0; i < n_db; ++i) {
        int out_c = 0;
        for (int j = 0; j < std::min<int>(fwd_keep, static_cast<int>(adj[i].size())); ++j) {
            graph[static_cast<size_t>(i) * deg + out_c++] = adj[i][j].second;
        }
        for (int32_t rv : rev_final[i]) {
            if (out_c >= deg) break;
            bool dup = false;
            for (int k0 = 0; k0 < out_c; ++k0) {
                if (graph[static_cast<size_t>(i) * deg + k0] == rv) { dup = true; break; }
            }
            if (!dup) graph[static_cast<size_t>(i) * deg + out_c++] = rv;
        }
        for (int j = fwd_keep; j < static_cast<int>(adj[i].size()) && out_c < deg; ++j) {
            int32_t nb = adj[i][j].second;
            bool dup = false;
            for (int k0 = 0; k0 < out_c; ++k0) {
                if (graph[static_cast<size_t>(i) * deg + k0] == nb) { dup = true; break; }
            }
            if (!dup) graph[static_cast<size_t>(i) * deg + out_c++] = nb;
        }
    }

    // 2. CAGRA-style fixed-width beam search (itopk_size) across queries
    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int q = 0; q < n_queries; ++q) {
        const float* qv = queries + static_cast<size_t>(q) * dim;
        std::vector<uint8_t> visited(n_db, 0);
        // (dist, id, expanded)
        struct Cand {
            float d;
            int32_t id;
            bool expanded;
        };
        std::vector<Cand> beam;
        beam.reserve(itopk + deg * 2);

        // Multi-seed entry points: 1 representative per coarse partition + random probes
        for (int c = 0; c < n_part; ++c) {
            if (!buckets[c].empty()) {
                int32_t id = buckets[c][0];
                if (!visited[id]) {
                    visited[id] = 1;
                    beam.push_back({vec_dist_f32(qv, db + static_cast<size_t>(id) * dim, dim, metric), id, false});
                }
            }
        }
        uint64_t st = splitmix64(static_cast<uint64_t>(q) * 2654435761ULL + 97ULL);
        for (int s = 0; s < 8; ++s) {
            int32_t id = static_cast<int32_t>(splitmix64(st++) % n_db);
            if (!visited[id]) {
                visited[id] = 1;
                beam.push_back({vec_dist_f32(qv, db + static_cast<size_t>(id) * dim, dim, metric), id, false});
            }
        }
        std::sort(beam.begin(), beam.end(), [](const Cand& a, const Cand& b) { return a.d < b.d; });
        if (static_cast<int>(beam.size()) > itopk) beam.resize(itopk);

        for (int it = 0; it < max_iters; ++it) {
            // Find closest unexpanded candidate
            int pick = -1;
            for (int i = 0; i < static_cast<int>(beam.size()); ++i) {
                if (!beam[i].expanded) { pick = i; break; }
            }
            if (pick < 0) break;
            beam[pick].expanded = true;
            const int32_t u = beam[pick].id;
            const int32_t* nbs = graph.data() + static_cast<size_t>(u) * deg;
            for (int j = 0; j < deg; ++j) {
                const int32_t v = nbs[j];
                if (v < 0 || visited[v]) continue;
                visited[v] = 1;
                const float d = vec_dist_f32(qv, db + static_cast<size_t>(v) * dim, dim, metric);
                beam.push_back({d, v, false});
            }
            std::sort(beam.begin(), beam.end(), [](const Cand& a, const Cand& b) { return a.d < b.d; });
            if (static_cast<int>(beam.size()) > itopk) beam.resize(itopk);
        }

        for (int j = 0; j < kk; ++j) {
            if (j < static_cast<int>(beam.size())) {
                out_dists[static_cast<size_t>(q) * k + j] = beam[j].d;
                out_ids[static_cast<size_t>(q) * k + j]   = beam[j].id;
            } else {
                out_dists[static_cast<size_t>(q) * k + j] = std::numeric_limits<float>::infinity();
                out_ids[static_cast<size_t>(q) * k + j]   = -1;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 3. CUGRAPH-STYLE CSR GRAPH ANALYTICS (PageRank, BFS, SSSP, Community)
 * ============================================================================ */

AURA_API int aura_graph_pagerank(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    double damping,
    double tol,
    int max_iter,
    double* out_rank,
    int* out_iters) {
    if (n_nodes <= 0 || !indptr || !indices || !out_rank) return -1;
    const int nthr = get_nthreads();
    std::vector<int32_t> out_deg(n_nodes, 0);
    for (int u = 0; u < n_nodes; ++u) out_deg[u] = indptr[u + 1] - indptr[u];

    // Build incoming CSR (CSC) for contention-free parallel pull PageRank
    std::vector<int32_t> in_cnt(n_nodes, 0);
    const int nnz = indptr[n_nodes];
    for (int e = 0; e < nnz; ++e) ++in_cnt[indices[e]];
    std::vector<int32_t> in_ptr(n_nodes + 1, 0);
    for (int i = 0; i < n_nodes; ++i) in_ptr[i + 1] = in_ptr[i] + in_cnt[i];
    std::vector<int32_t> in_src(nnz, 0);
    std::vector<int32_t> cur = in_ptr;
    for (int u = 0; u < n_nodes; ++u) {
        for (int e = indptr[u]; e < indptr[u + 1]; ++e) {
            in_src[cur[indices[e]]++] = u;
        }
    }

    std::vector<double> r_cur(n_nodes, 1.0 / n_nodes), r_nxt(n_nodes, 0.0);
    const double base = (1.0 - damping) / n_nodes;
    int iter = 0;

    for (; iter < max_iter; ++iter) {
        double dangling = 0.0;
        for (int u = 0; u < n_nodes; ++u) {
            if (out_deg[u] == 0) dangling += r_cur[u];
        }
        const double dang_share = damping * dangling / n_nodes;
        double l1 = 0.0;

        #pragma omp parallel for num_threads(nthr) reduction(+:l1) schedule(static)
        for (int v = 0; v < n_nodes; ++v) {
            double acc = 0.0;
            for (int e = in_ptr[v]; e < in_ptr[v + 1]; ++e) {
                const int u = in_src[e];
                acc += r_cur[u] / out_deg[u];
            }
            const double val = base + dang_share + damping * acc;
            r_nxt[v] = val;
            l1 += std::fabs(val - r_cur[v]);
        }
        r_cur.swap(r_nxt);
        if (l1 <= tol) {
            ++iter;
            break;
        }
    }

    std::memcpy(out_rank, r_cur.data(), sizeof(double) * n_nodes);
    if (out_iters) *out_iters = iter;
    return 0;
}

AURA_API int aura_graph_bfs(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    int src,
    int32_t* out_dist,
    int32_t* out_parent) {
    if (n_nodes <= 0 || !indptr || !indices || !out_dist || src < 0 || src >= n_nodes) return -1;
    std::fill(out_dist, out_dist + n_nodes, -1);
    if (out_parent) std::fill(out_parent, out_parent + n_nodes, -1);

    std::vector<int32_t> q;
    q.reserve(n_nodes);
    out_dist[src] = 0;
    q.push_back(src);
    size_t head = 0;
    while (head < q.size()) {
        const int32_t u = q[head++];
        const int32_t du = out_dist[u] + 1;
        for (int e = indptr[u]; e < indptr[u + 1]; ++e) {
            const int32_t v = indices[e];
            if (out_dist[v] < 0) {
                out_dist[v] = du;
                if (out_parent) out_parent[v] = u;
                q.push_back(v);
            }
        }
    }
    return 0;
}

AURA_API int aura_graph_sssp_dijkstra(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    const double* weights,
    int src,
    double* out_dist,
    int32_t* out_parent) {
    if (n_nodes <= 0 || !indptr || !indices || !weights || !out_dist || src < 0 || src >= n_nodes)
        return -1;
    const double INF = std::numeric_limits<double>::infinity();
    std::fill(out_dist, out_dist + n_nodes, INF);
    if (out_parent) std::fill(out_parent, out_parent + n_nodes, -1);

    using Pair = std::pair<double, int32_t>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pq;
    out_dist[src] = 0.0;
    pq.push({0.0, src});

    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > out_dist[u]) continue;
        for (int e = indptr[u]; e < indptr[u + 1]; ++e) {
            const int32_t v = indices[e];
            const double w = weights[e];
            if (w < 0.0) continue;
            const double nd = d + w;
            if (nd < out_dist[v]) {
                out_dist[v] = nd;
                if (out_parent) out_parent[v] = u;
                pq.push({nd, v});
            }
        }
    }
    return 0;
}

AURA_API int aura_graph_community_lpa(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    const double* weights,
    int max_iter,
    int32_t* out_labels,
    double* out_modularity) {
    if (n_nodes <= 0 || !indptr || !indices || !out_labels) return -1;

    // Multi-level Weighted Louvain (Phase 1 local moving + Phase 2 super-node coarsening)
    std::vector<double> deg(n_nodes, 0.0);
    double two_m = 0.0;
    for (int u = 0; u < n_nodes; ++u) {
        double du = 0.0;
        for (int e = indptr[u]; e < indptr[u + 1]; ++e) du += weights ? weights[e] : 1.0;
        deg[u] = du;
        two_m += du;
    }
    if (two_m <= 0.0) {
        for (int i = 0; i < n_nodes; ++i) out_labels[i] = i;
        if (out_modularity) *out_modularity = 0.0;
        return 0;
    }

    const double inv_2m = 1.0 / two_m;
    std::vector<int32_t> cur_indptr(indptr, indptr + n_nodes + 1);
    std::vector<int32_t> cur_indices(indices, indices + indptr[n_nodes]);
    std::vector<double> cur_weights(indptr[n_nodes], 1.0);
    if (weights) cur_weights.assign(weights, weights + indptr[n_nodes]);

    std::vector<int32_t> node_to_comm(n_nodes);
    for (int i = 0; i < n_nodes; ++i) node_to_comm[i] = i;

    int cur_n = n_nodes;
    for (int level = 0; level < 8; ++level) {
        std::vector<double> c_deg(cur_n, 0.0);
        for (int u = 0; u < cur_n; ++u) {
            for (int e = cur_indptr[u]; e < cur_indptr[u + 1]; ++e) c_deg[u] += cur_weights[e];
        }
        std::vector<int32_t> comm(cur_n);
        std::vector<double> sigma_tot(cur_n, 0.0);
        for (int i = 0; i < cur_n; ++i) { comm[i] = i; sigma_tot[i] = c_deg[i]; }

        bool any_level_move = false;
        std::unordered_map<int32_t, double> c_weights;
        for (int it = 0; it < max_iter; ++it) {
            bool moved = false;
            for (int u = 0; u < cur_n; ++u) {
                const int32_t old_c = comm[u];
                const double ku = c_deg[u];
                if (ku <= 0.0) continue;
                c_weights.clear();
                for (int e = cur_indptr[u]; e < cur_indptr[u + 1]; ++e) {
                    const int32_t v = cur_indices[e];
                    if (v == u) continue;
                    c_weights[comm[v]] += cur_weights[e];
                }
                sigma_tot[old_c] -= ku;
                int32_t best_c = old_c;
                double best_gain = 0.0;
                const double k_in_old = c_weights.count(old_c) ? c_weights[old_c] : 0.0;
                const double base_score = k_in_old - ku * sigma_tot[old_c] * inv_2m;
                for (const auto& kv : c_weights) {
                    const double score = kv.second - ku * sigma_tot[kv.first] * inv_2m;
                    const double gain = score - base_score;
                    if (gain > best_gain + 1e-12) {
                        best_gain = gain;
                        best_c = kv.first;
                    }
                }
                comm[u] = best_c;
                sigma_tot[best_c] += ku;
                if (best_c != old_c) { moved = true; any_level_move = true; }
            }
            if (!moved) break;
        }
        if (!any_level_move) break;

        // Relabel contiguous super-nodes 0..K-1
        std::unordered_map<int32_t, int32_t> remap;
        int32_t n_super = 0;
        for (int i = 0; i < cur_n; ++i) {
            auto it = remap.find(comm[i]);
            if (it == remap.end()) {
                remap[comm[i]] = n_super;
                comm[i] = n_super++;
            } else {
                comm[i] = it->second;
            }
        }
        for (int i = 0; i < n_nodes; ++i) node_to_comm[i] = comm[node_to_comm[i]];
        if (n_super >= cur_n) break;

        // Phase 2: Coarsen graph into n_super super-nodes
        std::vector<std::unordered_map<int32_t, double>> sadj(n_super);
        for (int u = 0; u < cur_n; ++u) {
            const int32_t cu = comm[u];
            for (int e = cur_indptr[u]; e < cur_indptr[u + 1]; ++e) {
                sadj[cu][comm[cur_indices[e]]] += cur_weights[e];
            }
        }
        cur_indptr.assign(n_super + 1, 0);
        cur_indices.clear();
        cur_weights.clear();
        for (int u = 0; u < n_super; ++u) {
            for (const auto& kv : sadj[u]) {
                cur_indices.push_back(kv.first);
                cur_weights.push_back(kv.second);
            }
            cur_indptr[u + 1] = static_cast<int32_t>(cur_indices.size());
        }
        cur_n = n_super;
    }

    int32_t next_id = 0;
    {
        std::unordered_map<int32_t, int32_t> remap;
        for (int i = 0; i < n_nodes; ++i) {
            auto it = remap.find(node_to_comm[i]);
            if (it == remap.end()) {
                remap[node_to_comm[i]] = next_id;
                out_labels[i] = next_id++;
            } else {
                out_labels[i] = it->second;
            }
        }
    }

    if (out_modularity) {
        double q_acc = 0.0;
        for (int u = 0; u < n_nodes; ++u) {
            const int32_t cu = out_labels[u];
            for (int e = indptr[u]; e < indptr[u + 1]; ++e) {
                const int32_t v = indices[e];
                if (out_labels[v] == cu) {
                    q_acc += (weights ? weights[e] : 1.0);
                }
            }
        }
        std::vector<double> c_deg(next_id, 0.0);
        for (int u = 0; u < n_nodes; ++u) c_deg[out_labels[u]] += deg[u];
        double exp_term = 0.0;
        for (double cd : c_deg) exp_term += (cd * inv_2m) * (cd * inv_2m);
        *out_modularity = q_acc * inv_2m - exp_term;
    }
    return 0;
}

}  // extern "C"
