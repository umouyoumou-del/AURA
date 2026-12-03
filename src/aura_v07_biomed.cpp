/*
 * AURA v0.7 Bioinformatics (Parabricks-style) & Medical Imaging (CT/MRI) Kernels
 *
 * 1. Genomics / Sequencing Alignment:
 *    - aura_bio_sw_affine_batch : Smith-Waterman Gotoh affine-gap local aligner + CIGAR
 *    - aura_bio_fm_align_batch  : BWA-MEM-style FM-Index (SA/BWT/Occ) seed-and-extend + MAPQ
 *    - aura_bio_pairhmm_batch   : GATK HaplotypeCaller Pair-HMM forward log10-likelihood
 *
 * 2. CT Reconstruction:
 *    - aura_ct_radon_2d         : 2D parallel-beam Radon forward projector
 *    - aura_ct_fbp_2d           : Filtered Backprojection (Ram-Lak / Shepp-Logan / Hann) via FFT
 *    - aura_ct_sart_2d          : Iterative SART + Non-Negativity + Isotropic TV
 *
 * 3. MRI Reconstruction:
 *    - aura_mri_cs_fista_2d     : Compressed Sensing MRI (FISTA + Chambolle 2D TV) via 2D FFT
 *    - aura_mri_sense_cg_2d     : Multi-coil Parallel MRI CG-SENSE via 2D FFT
 *
 * Zero external dependencies, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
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

static inline int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

/* ============================================================================
 * 1. BIOINFORMATICS HELPERS (Gotoh SW, FM-Index, Pair-HMM)
 * ============================================================================ */

static inline uint8_t base_to_code(char c) {
    switch (c) {
        case 'A': case 'a': return 1;
        case 'C': case 'c': return 2;
        case 'G': case 'g': return 3;
        case 'T': case 't': return 4;
        default: return 0; // N / sentinel
    }
}

struct SWResult {
    int score;
    int ref_begin;
    int ref_end;
    int qry_begin;
    int qry_end;
    std::string cigar;
};

/* Gotoh Affine-Gap Smith-Waterman Local Alignment with CIGAR traceback.
 * Gap of length k costs: gap_open + (k - 1) * gap_extend (positive penalties). */
static SWResult sw_affine_one(
    const char* qry, int qlen,
    const char* ref, int rlen,
    int match_sc, int mismatch_pen,
    int gap_open, int gap_ext) {
    SWResult res{0, 0, 0, 0, 0, ""};
    if (qlen <= 0 || rlen <= 0) return res;

    const int NEG_INF = -1000000000;
    const int cols = rlen + 1;
    // State matrices: H (match/best), E (deletion in query / gap in query => left), F (insertion in query => up)
    // Backtrack codes per cell:
    //   bits 0..1: H source (0=stop, 1=diag, 2=E(del), 3=F(ins))
    //   bit 2: E came from E_extend (1) vs H_open (0)
    //   bit 3: F came from F_extend (1) vs H_open (0)
    std::vector<uint8_t> bt(static_cast<size_t>(qlen + 1) * cols, 0);
    std::vector<int> H_prev(cols, 0), H_curr(cols, 0);
    std::vector<int> F_prev(cols, NEG_INF), F_curr(cols, NEG_INF);

    int best_score = 0, best_i = 0, best_j = 0;

    for (int i = 1; i <= qlen; ++i) {
        H_curr[0] = 0;
        F_curr[0] = NEG_INF;
        int E = NEG_INF;
        const char qc = qry[i - 1];
        uint8_t* bt_row = bt.data() + static_cast<size_t>(i) * cols;

        for (int j = 1; j <= rlen; ++j) {
            const char rc = ref[j - 1];
            const int sub = (qc == rc && qc != 'N' && qc != 'n') ? match_sc : -mismatch_pen;
            const int diag = H_prev[j - 1] + sub;

            // E(i, j): gap in query (Deletion D relative to ref, horizontal move from j-1)
            const int e_open = H_curr[j - 1] - gap_open;
            const int e_ext  = E - gap_ext;
            uint8_t code = 0;
            if (e_ext >= e_open) {
                E = e_ext;
                code |= 4;
            } else {
                E = e_open;
            }

            // F(i, j): gap in ref (Insertion I in query, vertical move from i-1)
            const int f_open = H_prev[j] - gap_open;
            const int f_ext  = F_prev[j] - gap_ext;
            int F;
            if (f_ext >= f_open) {
                F = f_ext;
                code |= 8;
            } else {
                F = f_open;
            }
            F_curr[j] = F;

            int h = 0;
            uint8_t h_src = 0;
            if (diag > h) { h = diag; h_src = 1; }
            if (E > h)    { h = E;    h_src = 2; }
            if (F > h)    { h = F;    h_src = 3; }
            H_curr[j] = h;
            bt_row[j] = code | h_src;

            if (h > best_score) {
                best_score = h;
                best_i = i;
                best_j = j;
            }
        }
        H_prev.swap(H_curr);
        F_prev.swap(F_curr);
    }

    res.score = best_score;
    res.qry_end = best_i;
    res.ref_end = best_j;
    if (best_score <= 0) return res;

    // Traceback
    std::string ops;
    ops.reserve(qlen + 16);
    int i = best_i, j = best_j;
    int state = 0; // 0 = H, 1 = E(D), 2 = F(I)
    while (i > 0 && j > 0) {
        const uint8_t code = bt[static_cast<size_t>(i) * cols + j];
        if (state == 0) {
            const uint8_t src = code & 3;
            if (src == 0) break;
            if (src == 1) {
                ops.push_back('M');
                --i; --j;
            } else if (src == 2) {
                state = 1;
            } else {
                state = 2;
            }
        } else if (state == 1) {
            ops.push_back('D');
            --j;
            if (!(code & 4)) state = 0;
        } else {
            ops.push_back('I');
            --i;
            if (!(code & 8)) state = 0;
        }
    }
    res.qry_begin = i;
    res.ref_begin = j;
    std::reverse(ops.begin(), ops.end());

    // Run-length encode into CIGAR (with soft-clipping S if local ends don't span full query)
    std::string cigar;
    if (res.qry_begin > 0) {
        cigar += std::to_string(res.qry_begin) + "S";
    }
    for (size_t k = 0; k < ops.size();) {
        size_t m = k + 1;
        while (m < ops.size() && ops[m] == ops[k]) ++m;
        cigar += std::to_string(m - k);
        cigar.push_back(ops[k]);
        k = m;
    }
    if (res.qry_end < qlen) {
        cigar += std::to_string(qlen - res.qry_end) + "S";
    }
    res.cigar = std::move(cigar);
    return res;
}

/* Prefix-doubling Suffix Array + FM-Index (BWT, C-table, Occ checkpoints) */
struct FMIndex {
    int n = 0; // length including sentinel '$'
    std::vector<int32_t> sa;
    std::vector<uint8_t> bwt;
    int32_t C[6] = {0};
    int occ_step = 32;
    std::vector<int32_t> occ; // [num_chk * 5]

    void build(const char* ref, int rlen) {
        n = rlen + 1;
        std::vector<uint8_t> text(n, 0);
        for (int i = 0; i < rlen; ++i) text[i] = base_to_code(ref[i]);
        text[rlen] = 0; // sentinel smallest

        // Prefix-doubling O(n log n) suffix array construction
        sa.resize(n);
        std::vector<int> rnk(n), tmp(n);
        std::vector<int> cnt(std::max(256, n) + 1, 0);
        std::vector<int> sa2(n);
        int classes = 6;
        // Initial counting sort (k = 0)
        for (int i = 0; i < n; ++i) ++cnt[text[i]];
        for (int i = 1; i <= classes; ++i) cnt[i] += cnt[i - 1];
        for (int i = n - 1; i >= 0; --i) sa[--cnt[text[i]]] = i;
        rnk[sa[0]] = 0;
        int c0 = 0;
        for (int i = 1; i < n; ++i) {
            if (text[sa[i]] != text[sa[i - 1]]) ++c0;
            rnk[sa[i]] = c0;
        }
        classes = c0 + 1;
        for (int k = 1; k < n; k <<= 1) {
            // Sort by second key (i + k)
            int p = 0;
            for (int i = n - k; i < n; ++i) sa2[p++] = i;
            for (int i = 0; i < n; ++i) {
                if (sa[i] >= k) sa2[p++] = sa[i] - k;
            }
            // Counting sort by first key rnk[sa2[i]]
            std::fill(cnt.begin(), cnt.begin() + classes + 1, 0);
            for (int i = 0; i < n; ++i) ++cnt[rnk[sa2[i]]];
            for (int i = 1; i <= classes; ++i) cnt[i] += cnt[i - 1];
            for (int i = n - 1; i >= 0; --i) {
                int idx = sa2[i];
                sa[--cnt[rnk[idx]]] = idx;
            }
            tmp[sa[0]] = 0;
            int cls = 0;
            for (int i = 1; i < n; ++i) {
                int a = sa[i - 1], b = sa[i];
                int ra2 = (a + k < n) ? rnk[a + k] : -1;
                int rb2 = (b + k < n) ? rnk[b + k] : -1;
                if (rnk[a] != rnk[b] || ra2 != rb2) ++cls;
                tmp[b] = cls;
            }
            rnk.swap(tmp);
            classes = cls + 1;
            if (classes == n) break;
        }

        // BWT + C-table + Occ checkpoints
        bwt.resize(n);
        int32_t counts[5] = {0, 0, 0, 0, 0};
        const int n_chk = (n + occ_step) / occ_step + 1;
        occ.assign(static_cast<size_t>(n_chk) * 5, 0);
        for (int i = 0; i < n; ++i) {
            if (i % occ_step == 0) {
                int blk = i / occ_step;
                for (int c = 0; c < 5; ++c) occ[static_cast<size_t>(blk) * 5 + c] = counts[c];
            }
            const int prev = (sa[i] == 0) ? (n - 1) : (sa[i] - 1);
            const uint8_t ch = text[prev];
            bwt[i] = ch;
            ++counts[ch];
        }
        int last_blk = n / occ_step;
        for (int c = 0; c < 5; ++c) occ[static_cast<size_t>(last_blk) * 5 + c] = counts[c];

        C[0] = 0;
        for (int c = 0; c < 5; ++c) C[c + 1] = C[c] + counts[c];
    }

    inline int32_t get_occ(uint8_t ch, int pos) const {
        if (pos <= 0) return 0;
        if (pos > n) pos = n;
        const int blk = pos / occ_step;
        int32_t res = occ[static_cast<size_t>(blk) * 5 + ch];
        const int start = blk * occ_step;
        for (int i = start; i < pos; ++i) {
            if (bwt[i] == ch) ++res;
        }
        return res;
    }

    // Backward search for pattern pat[0..plen-1]; returns [l, r) in SA
    std::pair<int, int> search(const char* pat, int plen) const {
        int l = 0, r = n;
        for (int i = plen - 1; i >= 0; --i) {
            uint8_t ch = base_to_code(pat[i]);
            if (ch == 0) return {0, 0};
            l = C[ch] + get_occ(ch, l);
            r = C[ch] + get_occ(ch, r);
            if (l >= r) return {0, 0};
        }
        return {l, r};
    }
};

/* ============================================================================
 * 2. MEDICAL IMAGING HELPERS: 2D TV Proximal (Chambolle) & FFT2 Shift
 * ============================================================================ */

/* Isotropic 2D TV proximal operator: argmin_u 0.5*||u - f||^2 + lam * TV(u)
 * Works on real 2D images [ny, nx] via Chambolle (2004) dual projection. */
static void tv_prox_2d_real(const double* f, double* u, int ny, int nx, double lam, int iters) {
    const size_t N = static_cast<size_t>(ny) * nx;
    if (lam <= 0.0 || iters <= 0) {
        std::memcpy(u, f, sizeof(double) * N);
        return;
    }
    std::vector<double> px(N, 0.0), py(N, 0.0);
    const double tau = 0.24;
    const double inv_lam = 1.0 / lam;

    for (int it = 0; it < iters; ++it) {
        // u = f - lam * div(p)  (backward divergence)
        for (int y = 0; y < ny; ++y) {
            const size_t row = static_cast<size_t>(y) * nx;
            for (int x = 0; x < nx; ++x) {
                const size_t k = row + x;
                const double dxp = (x == 0) ? px[k] : ((x == nx - 1) ? -px[k - 1] : (px[k] - px[k - 1]));
                const double dyp = (y == 0) ? py[k] : ((y == ny - 1) ? -py[k - nx] : (py[k] - py[k - nx]));
                u[k] = f[k] + lam * (dxp + dyp);
            }
        }
        // Dual ascent on grad(u)
        for (int y = 0; y < ny; ++y) {
            const size_t row = static_cast<size_t>(y) * nx;
            for (int x = 0; x < nx; ++x) {
                const size_t k = row + x;
                const double gx = (x + 1 < nx) ? (u[k + 1] - u[k]) : 0.0;
                const double gy = (y + 1 < ny) ? (u[k + nx] - u[k]) : 0.0;
                const double nx_p = px[k] + tau * inv_lam * gx;
                const double ny_p = py[k] + tau * inv_lam * gy;
                const double denom = std::max(1.0, std::sqrt(nx_p * nx_p + ny_p * ny_p));
                px[k] = nx_p / denom;
                py[k] = ny_p / denom;
            }
        }
    }
    // Final primal recovery
    for (int y = 0; y < ny; ++y) {
        const size_t row = static_cast<size_t>(y) * nx;
        for (int x = 0; x < nx; ++x) {
            const size_t k = row + x;
            const double dxp = (x == 0) ? px[k] : ((x == nx - 1) ? -px[k - 1] : (px[k] - px[k - 1]));
            const double dyp = (y == 0) ? py[k] : ((y == ny - 1) ? -py[k - nx] : (py[k] - py[k - nx]));
            u[k] = f[k] + lam * (dxp + dyp);
        }
    }
}

/* Complex isotropic 2D TV proximal operator (jointly penalizing real & imag gradients) */
static void tv_prox_2d_complex(
    const double* f_re, const double* f_im,
    double* u_re, double* u_im,
    int ny, int nx, double lam, int iters) {
    tv_prox_2d_real(f_re, u_re, ny, nx, lam, iters);
    tv_prox_2d_real(f_im, u_im, ny, nx, lam, iters);
}

/* Unitary (1/sqrt(ny*nx)) 2D FFT wrapper around aura_fft_2d_f64 */
static void fft2_unitary(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int ny, int nx, int inverse) {
    const size_t N = static_cast<size_t>(ny) * nx;
    aura_fft_2d_f64(in_re, in_im, out_re, out_im, ny, nx, inverse);
    // aura_fft_2d_f64(inv=0) has scale 1; aura_fft_2d_f64(inv=1) has scale 1/N
    const double sc = inverse ? std::sqrt(static_cast<double>(N))
                              : (1.0 / std::sqrt(static_cast<double>(N)));
    for (size_t k = 0; k < N; ++k) {
        out_re[k] *= sc;
        out_im[k] *= sc;
    }
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. BIOINFORMATICS EXPORTS (Parabricks-style)
 * ============================================================================ */

AURA_API int aura_bio_sw_affine_batch(
    int n_pairs,
    const char* const* queries,
    const int32_t* q_lens,
    const char* const* refs,
    const int32_t* r_lens,
    int match_score,
    int mismatch_penalty,
    int gap_open,
    int gap_extend,
    int32_t* out_scores,
    int32_t* out_ref_begins,
    int32_t* out_ref_ends,
    char* out_cigars,
    int cigar_stride) {
    if (n_pairs <= 0 || !queries || !q_lens || !refs || !r_lens || !out_scores) return -1;
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int i = 0; i < n_pairs; ++i) {
        SWResult r = sw_affine_one(
            queries[i], q_lens[i], refs[i], r_lens[i],
            match_score, mismatch_penalty, gap_open, gap_extend);
        out_scores[i] = r.score;
        if (out_ref_begins) out_ref_begins[i] = r.ref_begin;
        if (out_ref_ends) out_ref_ends[i] = r.ref_end;
        if (out_cigars && cigar_stride > 0) {
            char* dst = out_cigars + static_cast<size_t>(i) * cigar_stride;
            std::snprintf(dst, static_cast<size_t>(cigar_stride), "%s", r.cigar.c_str());
        }
    }
    return 0;
}

AURA_API int aura_bio_fm_align_batch(
    const char* reference,
    int ref_len,
    int n_reads,
    const char* const* reads,
    const int32_t* read_lens,
    int seed_len,
    int seed_step,
    int match_score,
    int mismatch_penalty,
    int gap_open,
    int gap_extend,
    int32_t* out_pos,
    int32_t* out_scores,
    int32_t* out_mapq,
    char* out_cigars,
    int cigar_stride) {
    if (!reference || ref_len <= 0 || n_reads <= 0 || !reads || !read_lens || !out_pos || !out_scores)
        return -1;
    if (seed_len < 6) seed_len = 15;
    if (seed_step < 1) seed_step = 5;

    FMIndex fmi;
    fmi.build(reference, ref_len);

    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 8)
    for (int r = 0; r < n_reads; ++r) {
        const char* q = reads[r];
        const int qlen = read_lens[r];
        std::vector<int> cand_diags;
        cand_diags.reserve(64);

        // Extract exact k-mer seeds via FM-Index backward search
        for (int off = 0; off + seed_len <= qlen; off += seed_step) {
            auto [lo, hi] = fmi.search(q + off, seed_len);
            const int hits = hi - lo;
            if (hits <= 0 || hits > 32) continue; // skip repetitive seeds
            for (int k = lo; k < hi; ++k) {
                int diag = fmi.sa[k] - off;
                cand_diags.push_back(diag);
            }
        }

        if (cand_diags.empty()) {
            out_pos[r] = -1;
            out_scores[r] = 0;
            if (out_mapq) out_mapq[r] = 0;
            if (out_cigars && cigar_stride > 0) out_cigars[static_cast<size_t>(r) * cigar_stride] = '\0';
            continue;
        }

        // Cluster candidate diagonals (within +/- 16 bp) and rank by vote count
        std::sort(cand_diags.begin(), cand_diags.end());
        std::vector<std::pair<int, int>> clusters; // (votes, center_diag)
        for (size_t i = 0; i < cand_diags.size();) {
            size_t j = i + 1;
            while (j < cand_diags.size() && cand_diags[j] - cand_diags[i] <= 16) ++j;
            clusters.push_back({static_cast<int>(j - i), cand_diags[(i + j) / 2]});
            i = j;
        }
        std::sort(clusters.begin(), clusters.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        // Run Smith-Waterman extension on top 4 candidate clusters
        const int max_eval = std::min<int>(4, static_cast<int>(clusters.size()));
        const int pad = 20;
        SWResult best{0, -1, -1, 0, 0, ""};
        int best_global_pos = -1;
        int second_score = 0;

        for (int c = 0; c < max_eval; ++c) {
            const int d = clusters[c].second;
            const int w_start = std::max(0, d - pad);
            const int w_end = std::min(ref_len, d + qlen + pad);
            if (w_end <= w_start) continue;
            SWResult sw = sw_affine_one(
                q, qlen, reference + w_start, w_end - w_start,
                match_score, mismatch_penalty, gap_open, gap_extend);
            const int gpos = w_start + sw.ref_begin;
            if (sw.score > best.score) {
                if (best_global_pos >= 0 && std::abs(gpos - best_global_pos) > 32) {
                    second_score = best.score;
                }
                best = std::move(sw);
                best_global_pos = gpos;
            } else if (std::abs(gpos - best_global_pos) > 32 && sw.score > second_score) {
                second_score = sw.score;
            }
        }

        out_pos[r] = best_global_pos;
        out_scores[r] = best.score;
        if (out_mapq) {
            int mq = 0;
            if (best.score > 0) {
                if (second_score == 0) {
                    mq = 60;
                } else {
                    const double diff = static_cast<double>(best.score - second_score);
                    mq = static_cast<int>(std::min(60.0, std::max(0.0, 6.02 * diff / std::max(1, match_score))));
                }
            }
            out_mapq[r] = mq;
        }
        if (out_cigars && cigar_stride > 0) {
            char* dst = out_cigars + static_cast<size_t>(r) * cigar_stride;
            std::snprintf(dst, static_cast<size_t>(cigar_stride), "%s", best.cigar.c_str());
        }
    }
    return 0;
}

AURA_API int aura_bio_pairhmm_batch(
    int n_reads,
    const char* const* reads,
    const int32_t* read_lens,
    const uint8_t* const* base_quals,
    const uint8_t* const* ins_quals,
    const uint8_t* const* del_quals,
    const uint8_t* const* gcp_quals,
    int n_haps,
    const char* const* haps,
    const int32_t* hap_lens,
    double* out_log10_lik) {
    if (n_reads <= 0 || n_haps <= 0 || !reads || !read_lens || !base_quals || !haps || !hap_lens || !out_log10_lik)
        return -1;

    // Precompute Phred -> probability table (Q in 0..127)
    double phred2prob[128];
    for (int q = 0; q < 128; ++q) {
        phred2prob[q] = std::pow(10.0, -static_cast<double>(q) / 10.0);
    }

    const int total = n_reads * n_haps;
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int idx = 0; idx < total; ++idx) {
        const int r = idx / n_haps;
        const int h = idx % n_haps;
        const char* rseq = reads[r];
        const int rlen = read_lens[r];
        const uint8_t* bq = base_quals[r];
        const uint8_t* iq = ins_quals ? ins_quals[r] : nullptr;
        const uint8_t* dq = del_quals ? del_quals[r] : nullptr;
        const uint8_t* gq = gcp_quals ? gcp_quals[r] : nullptr;

        const char* hseq = haps[h];
        const int hlen = hap_lens[h];
        const int cols = hlen + 1;

        // Standard GATK Pair-HMM initialization:
        // M[0][j] = 0, I[0][j] = 0, D[0][j] = init_const / hlen (uniform start along haplotype)
        const double init_scale = 1e100; // prevents underflow on long reads
        std::vector<double> M_prev(cols, 0.0), I_prev(cols, 0.0), D_prev(cols, init_scale / std::max(1, hlen));
        std::vector<double> M_curr(cols, 0.0), I_curr(cols, 0.0), D_curr(cols, 0.0);

        for (int i = 1; i <= rlen; ++i) {
            const char rc = rseq[i - 1];
            const int q_b = std::min<int>(127, std::max<int>(2, bq[i - 1]));
            const int q_i = iq ? std::min<int>(127, std::max<int>(2, iq[i - 1])) : 45;
            const int q_d = dq ? std::min<int>(127, std::max<int>(2, dq[i - 1])) : 45;
            const int q_g = gq ? std::min<int>(127, std::max<int>(2, gq[i - 1])) : 10;

            const double eps = phred2prob[q_b];
            const double p_match = 1.0 - eps;
            const double p_mismatch = eps / 3.0;

            const double t_MI = phred2prob[q_i];
            const double t_MD = phred2prob[q_d];
            const double t_MM = std::max(1e-12, 1.0 - t_MI - t_MD);
            const double t_II = phred2prob[q_g];
            const double t_IM = 1.0 - t_II;
            const double t_DD = t_II;
            const double t_DM = 1.0 - t_DD;

            M_curr[0] = 0.0;
            I_curr[0] = 0.0;
            D_curr[0] = 0.0;

            for (int j = 1; j <= hlen; ++j) {
                const char hc = hseq[j - 1];
                const double prior = (rc == hc || rc == 'N' || hc == 'N') ? p_match : p_mismatch;
                M_curr[j] = prior * (t_MM * M_prev[j - 1] + t_IM * I_prev[j - 1] + t_DM * D_prev[j - 1]);
                I_curr[j] = t_MI * M_prev[j] + t_II * I_prev[j];
                D_curr[j] = t_MD * M_curr[j - 1] + t_DD * D_curr[j - 1];
            }
            M_prev.swap(M_curr);
            I_prev.swap(I_curr);
            D_prev.swap(D_curr);
        }

        double sum = 0.0;
        for (int j = 1; j <= hlen; ++j) {
            sum += M_prev[j] + I_prev[j];
        }
        out_log10_lik[idx] = (sum > 0.0) ? (std::log10(sum) - std::log10(init_scale)) : -1e9;
    }
    return 0;
}

/* ============================================================================
 * 2. CT RECONSTRUCTION EXPORTS (Radon, FBP, SART+TV)
 * ============================================================================ */

AURA_API int aura_ct_radon_2d(
    const double* img,
    int n,
    int n_angles,
    const double* angles_rad,
    int n_det,
    double* out_sino) {
    if (!img || !angles_rad || !out_sino || n <= 1 || n_angles <= 0 || n_det <= 0) return -1;
    const double half_n = 0.5 * (n - 1);
    const double half_d = 0.5 * (n_det - 1);
    const double ds = 0.5; // ray integration step in pixels
    const int n_steps = static_cast<int>(std::ceil(std::sqrt(2.0) * n / ds));
    const double half_t = 0.5 * (n_steps - 1) * ds;
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int ia = 0; ia < n_angles; ++ia) {
        const double th = angles_rad[ia];
        const double ct = std::cos(th);
        const double st = std::sin(th);
        double* row_out = out_sino + static_cast<size_t>(ia) * n_det;

        for (int id = 0; id < n_det; ++id) {
            const double s = (id - half_d); // detector coordinate in pixels
            double acc = 0.0;
            for (int k = 0; k < n_steps; ++k) {
                const double t = k * ds - half_t;
                const double x = s * ct - t * st + half_n;
                const double y = s * st + t * ct + half_n;
                const int x0 = static_cast<int>(std::floor(x));
                const int y0 = static_cast<int>(std::floor(y));
                if (x0 >= 0 && x0 < n - 1 && y0 >= 0 && y0 < n - 1) {
                    const double fx = x - x0, fy = y - y0;
                    const size_t base = static_cast<size_t>(y0) * n + x0;
                    const double v = (1.0 - fy) * ((1.0 - fx) * img[base] + fx * img[base + 1]) +
                                     fy * ((1.0 - fx) * img[base + n] + fx * img[base + n + 1]);
                    acc += v * ds;
                }
            }
            row_out[id] = acc;
        }
    }
    return 0;
}

AURA_API int aura_ct_fbp_2d(
    const double* sino,
    int n_angles,
    const double* angles_rad,
    int n_det,
    int n,
    int filter_type,
    double* out_img) {
    if (!sino || !angles_rad || !out_img || n <= 1 || n_angles <= 0 || n_det <= 0) return -1;

    // 1. Frequency-domain Ramp / Shepp-Logan / Hann filtering via aura_fft_1d_f64
    const int n_fft = next_pow2(2 * n_det);
    std::vector<double> filt(n_fft, 0.0);
    for (int k = 0; k < n_fft; ++k) {
        const int f_idx = (k <= n_fft / 2) ? k : (n_fft - k);
        const double freq = static_cast<double>(f_idx) / (0.5 * n_fft); // normalized [0, 1]
        double w = freq; // Ram-Lak (Ramp)
        if (filter_type == 1 && freq > 0.0) {
            // Shepp-Logan: |w| * sinc(w / 2)
            const double arg = 0.5 * kPi * freq;
            w *= std::sin(arg) / arg;
        } else if (filter_type == 2) {
            // Hann window
            w *= 0.5 * (1.0 + std::cos(kPi * freq));
        }
        filt[k] = w;
    }

    std::vector<double> sino_filt(static_cast<size_t>(n_angles) * n_det, 0.0);
    const int nthr = get_nthreads();

    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> in_re(n_fft, 0.0), in_im(n_fft, 0.0);
        std::vector<double> fk_re(n_fft, 0.0), fk_im(n_fft, 0.0);
        std::vector<double> out_re(n_fft, 0.0), out_im(n_fft, 0.0);

        #pragma omp for schedule(static)
        for (int ia = 0; ia < n_angles; ++ia) {
            std::fill(in_re.begin(), in_re.end(), 0.0);
            std::fill(in_im.begin(), in_im.end(), 0.0);
            std::memcpy(in_re.data(), sino + static_cast<size_t>(ia) * n_det, sizeof(double) * n_det);
            aura_fft_1d_f64(in_re.data(), in_im.data(), fk_re.data(), fk_im.data(), n_fft, 0);
            for (int k = 0; k < n_fft; ++k) {
                fk_re[k] *= filt[k];
                fk_im[k] *= filt[k];
            }
            aura_fft_1d_f64(fk_re.data(), fk_im.data(), out_re.data(), out_im.data(), n_fft, 1);
            std::memcpy(sino_filt.data() + static_cast<size_t>(ia) * n_det, out_re.data(), sizeof(double) * n_det);
        }
    }

    // 2. Linear-interpolated Backprojection
    const double half_n = 0.5 * (n - 1);
    const double half_d = 0.5 * (n_det - 1);
    const double scale = kPi / (2.0 * n_angles);

    std::vector<double> cos_t(n_angles), sin_t(n_angles);
    for (int ia = 0; ia < n_angles; ++ia) {
        cos_t[ia] = std::cos(angles_rad[ia]);
        sin_t[ia] = std::sin(angles_rad[ia]);
    }

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int y = 0; y < n; ++y) {
        const double yc = y - half_n;
        double* row_img = out_img + static_cast<size_t>(y) * n;
        for (int x = 0; x < n; ++x) {
            const double xc = x - half_n;
            double acc = 0.0;
            for (int ia = 0; ia < n_angles; ++ia) {
                const double s = xc * cos_t[ia] + yc * sin_t[ia] + half_d;
                const int s0 = static_cast<int>(std::floor(s));
                if (s0 >= 0 && s0 < n_det - 1) {
                    const double frac = s - s0;
                    const double* sr = sino_filt.data() + static_cast<size_t>(ia) * n_det;
                    acc += (1.0 - frac) * sr[s0] + frac * sr[s0 + 1];
                }
            }
            row_img[x] = acc * scale;
        }
    }
    return 0;
}

AURA_API int aura_ct_sart_2d(
    const double* sino,
    int n_angles,
    const double* angles_rad,
    int n_det,
    int n,
    int n_iters,
    double relax,
    double tv_lambda,
    int non_negative,
    double* out_img) {
    if (!sino || !angles_rad || !out_img || n <= 1 || n_angles <= 0 || n_det <= 0 || n_iters <= 0)
        return -1;
    const size_t N = static_cast<size_t>(n) * n;
    const double half_n = 0.5 * (n - 1);
    const double half_d = 0.5 * (n_det - 1);
    const double ds = 0.5;
    const int n_steps = static_cast<int>(std::ceil(std::sqrt(2.0) * n / ds));
    const double half_t = 0.5 * (n_steps - 1) * ds;

    std::vector<double> img(out_img, out_img + N);
    std::vector<double> tmp(N, 0.0);

    // Precompute angle cos/sin
    std::vector<double> cos_t(n_angles), sin_t(n_angles);
    for (int ia = 0; ia < n_angles; ++ia) {
        cos_t[ia] = std::cos(angles_rad[ia]);
        sin_t[ia] = std::sin(angles_rad[ia]);
    }

    // SART: loop over iterations & projection angles (angle-by-angle ordered update)
    for (int it = 0; it < n_iters; ++it) {
        for (int ia = 0; ia < n_angles; ++ia) {
            const double ct = cos_t[ia], st = sin_t[ia];
            const double* sino_row = sino + static_cast<size_t>(ia) * n_det;

            // 1. Forward project angle ia and compute weighted residual
            std::vector<double> res(n_det, 0.0);
            for (int id = 0; id < n_det; ++id) {
                const double s = id - half_d;
                double proj = 0.0, ray_len = 0.0;
                for (int k = 0; k < n_steps; ++k) {
                    const double t = k * ds - half_t;
                    const double x = s * ct - t * st + half_n;
                    const double y = s * st + t * ct + half_n;
                    const int x0 = static_cast<int>(std::floor(x));
                    const int y0 = static_cast<int>(std::floor(y));
                    if (x0 >= 0 && x0 < n - 1 && y0 >= 0 && y0 < n - 1) {
                        const double fx = x - x0, fy = y - y0;
                        const size_t base = static_cast<size_t>(y0) * n + x0;
                        proj += ((1.0 - fy) * ((1.0 - fx) * img[base] + fx * img[base + 1]) +
                                 fy * ((1.0 - fx) * img[base + n] + fx * img[base + n + 1])) * ds;
                        ray_len += ds;
                    }
                }
                if (ray_len > 1e-6) {
                    res[id] = (sino_row[id] - proj) / ray_len;
                }
            }

            // 2. Backproject normalized residual onto image
            const int nthr = get_nthreads();
            #pragma omp parallel for num_threads(nthr) schedule(static)
            for (int y = 0; y < n; ++y) {
                const double yc = y - half_n;
                for (int x = 0; x < n; ++x) {
                    const double xc = x - half_n;
                    const double s = xc * ct + yc * st + half_d;
                    const int s0 = static_cast<int>(std::floor(s));
                    if (s0 >= 0 && s0 < n_det - 1) {
                        const double frac = s - s0;
                        const double upd = (1.0 - frac) * res[s0] + frac * res[s0 + 1];
                        img[static_cast<size_t>(y) * n + x] += relax * upd;
                    }
                }
            }
        }
        if (non_negative) {
            for (size_t k = 0; k < N; ++k) {
                if (img[k] < 0.0) img[k] = 0.0;
            }
        }
        if (tv_lambda > 0.0) {
            tv_prox_2d_real(img.data(), tmp.data(), n, n, tv_lambda, 15);
            img.swap(tmp);
            if (non_negative) {
                for (size_t k = 0; k < N; ++k) {
                    if (img[k] < 0.0) img[k] = 0.0;
                }
            }
        }
    }

    std::memcpy(out_img, img.data(), sizeof(double) * N);
    return 0;
}

/* ============================================================================
 * 3. MRI RECONSTRUCTION EXPORTS (Compressed Sensing FISTA+TV & CG-SENSE)
 * ============================================================================ */

AURA_API int aura_mri_cs_fista_2d(
    int ny, int nx,
    const double* kspace_re,
    const double* kspace_im,
    const uint8_t* mask,
    double tv_lambda,
    int n_iters,
    int tv_iters,
    double* out_re,
    double* out_im) {
    if (ny <= 1 || nx <= 1 || !kspace_re || !kspace_im || !mask || !out_re || !out_im || n_iters <= 0)
        return -1;
    const size_t N = static_cast<size_t>(ny) * nx;

    // Mask observed k-space y (unitary FFT convention: F^H F = I)
    std::vector<double> y_re(N, 0.0), y_im(N, 0.0);
    for (size_t k = 0; k < N; ++k) {
        if (mask[k]) {
            y_re[k] = kspace_re[k];
            y_im[k] = kspace_im[k];
        }
    }

    // Zero-filled initial guess x = F^H y
    std::vector<double> x_re(N, 0.0), x_im(N, 0.0);
    fft2_unitary(y_re.data(), y_im.data(), x_re.data(), x_im.data(), ny, nx, 1);

    std::vector<double> z_re = x_re, z_im = x_im;
    std::vector<double> x_next_re(N, 0.0), x_next_im(N, 0.0);
    std::vector<double> Fz_re(N, 0.0), Fz_im(N, 0.0);
    std::vector<double> grad_re(N, 0.0), grad_im(N, 0.0);
    std::vector<double> tmp_re(N, 0.0), tmp_im(N, 0.0);

    // Since ||M F||_2 = 1 (unitary FFT), Lipschitz constant L = 1 => step size alpha = 1.0
    double t = 1.0;
    const int ntv = (tv_iters > 0) ? tv_iters : 15;

    for (int it = 0; it < n_iters; ++it) {
        // 1. Forward: Fz = F(z), residual r = M*(Fz - y)
        fft2_unitary(z_re.data(), z_im.data(), Fz_re.data(), Fz_im.data(), ny, nx, 0);
        for (size_t k = 0; k < N; ++k) {
            if (mask[k]) {
                Fz_re[k] -= y_re[k];
                Fz_im[k] -= y_im[k];
            } else {
                Fz_re[k] = 0.0;
                Fz_im[k] = 0.0;
            }
        }
        // 2. Gradient: g = F^H(r)
        fft2_unitary(Fz_re.data(), Fz_im.data(), grad_re.data(), grad_im.data(), ny, nx, 1);

        // 3. Gradient step: tmp = z - g
        for (size_t k = 0; k < N; ++k) {
            tmp_re[k] = z_re[k] - grad_re[k];
            tmp_im[k] = z_im[k] - grad_im[k];
        }

        // 4. Proximal TV step
        tv_prox_2d_complex(tmp_re.data(), tmp_im.data(),
                           x_next_re.data(), x_next_im.data(),
                           ny, nx, tv_lambda, ntv);

        // 5. FISTA Nesterov momentum update
        const double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
        const double beta = (t - 1.0) / t_next;
        for (size_t k = 0; k < N; ++k) {
            z_re[k] = x_next_re[k] + beta * (x_next_re[k] - x_re[k]);
            z_im[k] = x_next_im[k] + beta * (x_next_im[k] - x_im[k]);
        }
        x_re.swap(x_next_re);
        x_im.swap(x_next_im);
        t = t_next;
    }

    std::memcpy(out_re, x_re.data(), sizeof(double) * N);
    std::memcpy(out_im, x_im.data(), sizeof(double) * N);
    return 0;
}

AURA_API int aura_mri_sense_cg_2d(
    int n_coils,
    int ny, int nx,
    const double* kspace_re,
    const double* kspace_im,
    const double* sens_re,
    const double* sens_im,
    const uint8_t* mask,
    double reg_lambda,
    int max_iter,
    double tol,
    double* out_re,
    double* out_im,
    int* out_iters) {
    if (n_coils <= 0 || ny <= 1 || nx <= 1 || !kspace_re || !kspace_im ||
        !sens_re || !sens_im || !mask || !out_re || !out_im)
        return -1;
    const size_t N = static_cast<size_t>(ny) * nx;

    // Normal operator: A(x) = sum_c S_c^H F^H M F (S_c x) + reg_lambda * x
    // RHS: b = sum_c S_c^H F^H (M y_c)
    std::vector<double> b_re(N, 0.0), b_im(N, 0.0);
    std::vector<double> buf_re(N), buf_im(N), tmp_re(N), tmp_im(N);

    for (int c = 0; c < n_coils; ++c) {
        const size_t off = static_cast<size_t>(c) * N;
        for (size_t k = 0; k < N; ++k) {
            buf_re[k] = mask[k] ? kspace_re[off + k] : 0.0;
            buf_im[k] = mask[k] ? kspace_im[off + k] : 0.0;
        }
        fft2_unitary(buf_re.data(), buf_im.data(), tmp_re.data(), tmp_im.data(), ny, nx, 1);
        for (size_t k = 0; k < N; ++k) {
            const double sr = sens_re[off + k], si = sens_im[off + k];
            // conj(S) * tmp
            b_re[k] += sr * tmp_re[k] + si * tmp_im[k];
            b_im[k] += sr * tmp_im[k] - si * tmp_re[k];
        }
    }

    auto apply_A = [&](const std::vector<double>& xr, const std::vector<double>& xi,
                       std::vector<double>& yr, std::vector<double>& yi) {
        std::fill(yr.begin(), yr.end(), 0.0);
        std::fill(yi.begin(), yi.end(), 0.0);
        for (int c = 0; c < n_coils; ++c) {
            const size_t off = static_cast<size_t>(c) * N;
            for (size_t k = 0; k < N; ++k) {
                const double sr = sens_re[off + k], si = sens_im[off + k];
                buf_re[k] = sr * xr[k] - si * xi[k];
                buf_im[k] = sr * xi[k] + si * xr[k];
            }
            fft2_unitary(buf_re.data(), buf_im.data(), tmp_re.data(), tmp_im.data(), ny, nx, 0);
            for (size_t k = 0; k < N; ++k) {
                if (!mask[k]) { tmp_re[k] = 0.0; tmp_im[k] = 0.0; }
            }
            fft2_unitary(tmp_re.data(), tmp_im.data(), buf_re.data(), buf_im.data(), ny, nx, 1);
            for (size_t k = 0; k < N; ++k) {
                const double sr = sens_re[off + k], si = sens_im[off + k];
                yr[k] += sr * buf_re[k] + si * buf_im[k];
                yi[k] += sr * buf_im[k] - si * buf_re[k];
            }
        }
        if (reg_lambda > 0.0) {
            for (size_t k = 0; k < N; ++k) {
                yr[k] += reg_lambda * xr[k];
                yi[k] += reg_lambda * xi[k];
            }
        }
    };

    // Complex Conjugate Gradient (Hermitian positive-definite normal equations)
    std::vector<double> x_re(N, 0.0), x_im(N, 0.0);
    std::vector<double> r_re = b_re, r_im = b_im;
    std::vector<double> p_re = r_re, p_im = r_im;
    std::vector<double> Ap_re(N, 0.0), Ap_im(N, 0.0);

    auto norm2 = [&](const std::vector<double>& ar, const std::vector<double>& ai) {
        double s = 0.0;
        for (size_t k = 0; k < N; ++k) s += ar[k] * ar[k] + ai[k] * ai[k];
        return s;
    };

    const double b_n2 = norm2(b_re, b_im);
    double r_n2 = b_n2;
    int iter = 0;
    if (b_n2 > 1e-30) {
        for (; iter < max_iter; ++iter) {
            if (std::sqrt(r_n2 / b_n2) <= tol) break;
            apply_A(p_re, p_im, Ap_re, Ap_im);
            double pAp = 0.0;
            for (size_t k = 0; k < N; ++k) pAp += p_re[k] * Ap_re[k] + p_im[k] * Ap_im[k];
            if (pAp <= 1e-30) break;
            const double alpha = r_n2 / pAp;
            for (size_t k = 0; k < N; ++k) {
                x_re[k] += alpha * p_re[k];
                x_im[k] += alpha * p_im[k];
                r_re[k] -= alpha * Ap_re[k];
                r_im[k] -= alpha * Ap_im[k];
            }
            const double r_n2_new = norm2(r_re, r_im);
            const double beta = r_n2_new / r_n2;
            for (size_t k = 0; k < N; ++k) {
                p_re[k] = r_re[k] + beta * p_re[k];
                p_im[k] = r_im[k] + beta * p_im[k];
            }
            r_n2 = r_n2_new;
        }
    }

    std::memcpy(out_re, x_re.data(), sizeof(double) * N);
    std::memcpy(out_im, x_im.data(), sizeof(double) * N);
    if (out_iters) *out_iters = iter;
    return 0;
}

}  // extern "C"
