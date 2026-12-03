/*
 * AURA v1.3 DOCA-Style Packet Processing, 5G NR PHY & Software Routing Engine
 *
 * 1. DOCA-Style Packet Processing:
 *    - aura_net_parse_ipv4_batch  : Parallel Eth/IPv4/TCP/UDP 5-tuple parse, RFC 1071 checksum,
 *                                   RSS Toeplitz hash, and CRC32C
 *    - aura_net_dpi_ac_batch      : Aho-Corasick multi-pattern Deep Packet Inspection (DPI)
 *
 * 2. 5G NR PHY (Aerial / cuPHY-style):
 *    - aura_phy5g_ofdm_mod        : QPSK/16-QAM/64-QAM Gray mapping + IFFT + Cyclic Prefix
 *    - aura_phy5g_ofdm_demod      : Cyclic Prefix removal + FFT + Gray hard demapping
 *    - aura_phy5g_mimo_mmse_eq    : Per-subcarrier N_r x N_t complex MIMO MMSE equalizer
 *    - aura_phy5g_ldpc_minsum     : Sparse CSR LDPC normalized Min-Sum decoder
 *
 * 3. Software Routing:
 *    - aura_route_lpm_ipv4_batch  : 16-8-8 Multibit Trie IPv4 Longest Prefix Match (LPM)
 *
 * Zero external dependencies, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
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

static inline uint16_t rd_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

static inline uint32_t rd_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           static_cast<uint32_t>(p[3]);
}

/* Standard DPDK/Microsoft RSS 40-byte Toeplitz default key */
static constexpr uint8_t kRssKey[40] = {
    0x6d, 0x5a, 0x56, 0xda, 0x25, 0x5b, 0x0e, 0xc2,
    0x41, 0x67, 0x25, 0x3d, 0x43, 0xa3, 0x8f, 0xb0,
    0xd0, 0xca, 0x2b, 0xcb, 0xae, 0x7b, 0x30, 0xb4,
    0x77, 0xcb, 0x2d, 0xa3, 0x80, 0x30, 0xf2, 0x0c,
    0x6a, 0x42, 0xb7, 0x3b, 0xbe, 0xac, 0x01, 0xfa
};

static uint32_t toeplitz_hash_12b(const uint8_t data[12]) {
    uint32_t res = 0;
    uint32_t key_word = (static_cast<uint32_t>(kRssKey[0]) << 24) |
                        (static_cast<uint32_t>(kRssKey[1]) << 16) |
                        (static_cast<uint32_t>(kRssKey[2]) << 8)  |
                        kRssKey[3];
    for (int i = 0; i < 12; ++i) {
        const uint8_t byte = data[i];
        const uint8_t next_k = kRssKey[i + 4];
        for (int b = 7; b >= 0; --b) {
            if ((byte >> b) & 1U) res ^= key_word;
            key_word = (key_word << 1) | ((next_k >> b) & 1U);
        }
    }
    return res;
}

/* Castagnoli CRC32C (polynomial 0x82F63B78) */
static uint32_t crc32c_table[256];
static bool crc32c_init_done = false;
static void ensure_crc32c() {
    if (crc32c_init_done) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1U) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
        }
        crc32c_table[i] = c;
    }
    crc32c_init_done = true;
}

static inline uint32_t compute_crc32c(const uint8_t* p, int len) {
    uint32_t c = 0xFFFFFFFFU;
    for (int i = 0; i < len; ++i) {
        c = crc32c_table[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

static inline bool verify_ipv4_checksum(const uint8_t* hdr, int ihl_bytes) {
    uint32_t sum = 0;
    for (int i = 0; i < ihl_bytes; i += 2) {
        sum += rd_be16(hdr + i);
    }
    while (sum >> 16) sum = (sum & 0xFFFFU) + (sum >> 16);
    return (static_cast<uint16_t>(~sum) == 0);
}

/* 5G NR Gray-coded QAM constellation helpers (unit average symbol power) */
static inline void qam_mod_bits(const uint8_t* bits, int mod_order, double& re, double& im) {
    if (mod_order == 2) {
        // QPSK: 1/sqrt(2) * ((1-2b0) + j*(1-2b1))
        constexpr double s = 0.70710678118654752440;
        re = (bits[0] ? -s : s);
        im = (bits[1] ? -s : s);
    } else if (mod_order == 4) {
        // 16-QAM: 3GPP TS 38.211 Gray mapping, norm 1/sqrt(10)
        constexpr double s = 0.31622776601683793320;
        re = (1 - 2 * bits[0]) * (2 - (1 - 2 * bits[2])) * s;
        im = (1 - 2 * bits[1]) * (2 - (1 - 2 * bits[3])) * s;
    } else {
        // 64-QAM: 3GPP TS 38.211 Gray mapping, norm 1/sqrt(42)
        constexpr double s = 0.15430334996209191398;
        re = (1 - 2 * bits[0]) * (4 - (1 - 2 * bits[2]) * (2 - (1 - 2 * bits[4]))) * s;
        im = (1 - 2 * bits[1]) * (4 - (1 - 2 * bits[3]) * (2 - (1 - 2 * bits[5]))) * s;
    }
}

static inline void qam_demod_bits(double re, double im, int mod_order, uint8_t* bits) {
    if (mod_order == 2) {
        bits[0] = (re < 0.0) ? 1 : 0;
        bits[1] = (im < 0.0) ? 1 : 0;
    } else if (mod_order == 4) {
        constexpr double inv_s = 3.1622776601683793320; // sqrt(10)
        const double x = re * inv_s, y = im * inv_s;
        bits[0] = (x < 0.0) ? 1 : 0;
        bits[1] = (y < 0.0) ? 1 : 0;
        bits[2] = (std::fabs(x) > 2.0) ? 1 : 0;
        bits[3] = (std::fabs(y) > 2.0) ? 1 : 0;
    } else {
        constexpr double inv_s = 6.4807406984078602309; // sqrt(42)
        const double x = re * inv_s, y = im * inv_s;
        bits[0] = (x < 0.0) ? 1 : 0;
        bits[1] = (y < 0.0) ? 1 : 0;
        const double ax = std::fabs(x), ay = std::fabs(y);
        bits[2] = (ax > 4.0) ? 1 : 0;
        bits[3] = (ay > 4.0) ? 1 : 0;
        bits[4] = (std::fabs(ax - 4.0) < 2.0) ? 0 : 1;
        bits[5] = (std::fabs(ay - 4.0) < 2.0) ? 0 : 1;
    }
}

struct Cplx {
    double r, i;
    inline Cplx() : r(0), i(0) {}
    inline Cplx(double a, double b) : r(a), i(b) {}
    inline Cplx operator+(const Cplx& o) const { return {r + o.r, i + o.i}; }
    inline Cplx operator-(const Cplx& o) const { return {r - o.r, i - o.i}; }
    inline Cplx operator*(const Cplx& o) const { return {r * o.r - i * o.i, r * o.i + i * o.r}; }
    inline Cplx conj() const { return {r, -i}; }
    inline double norm2() const { return r * r + i * i; }
    inline Cplx operator/(const Cplx& o) const {
        double d = o.norm2();
        return {(r * o.r + i * o.i) / d, (i * o.r - r * o.i) / d};
    }
};

/* Small complex linear solver A * x = b (Gauss-Jordan with partial pivoting, n <= 16) */
static void solve_complex_small(std::vector<Cplx>& A, std::vector<Cplx>& b, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = A[col * n + col].norm2();
        for (int r = col + 1; r < n; ++r) {
            double v = A[r * n + col].norm2();
            if (v > best) { best = v; piv = r; }
        }
        if (piv != col) {
            for (int c = col; c < n; ++c) std::swap(A[col * n + c], A[piv * n + c]);
            std::swap(b[col], b[piv]);
        }
        const Cplx diag = A[col * n + col];
        if (diag.norm2() < 1e-30) continue;
        for (int c = col; c < n; ++c) A[col * n + c] = A[col * n + c] / diag;
        b[col] = b[col] / diag;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            const Cplx fac = A[r * n + col];
            if (fac.norm2() == 0.0) continue;
            for (int c = col; c < n; ++c) {
                A[r * n + c] = A[r * n + c] - fac * A[col * n + c];
            }
            b[r] = b[r] - fac * b[col];
        }
    }
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. DOCA-STYLE PACKET PROCESSING EXPORTS
 * ============================================================================ */

AURA_API int aura_net_parse_ipv4_batch(
    int n_pkts,
    const uint8_t* const* pkts,
    const int32_t* pkt_lens,
    aura_net_pkt_meta_t* out_meta) {
    if (n_pkts <= 0 || !pkts || !pkt_lens || !out_meta) return -1;
    ensure_crc32c();
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n_pkts; ++i) {
        aura_net_pkt_meta_t m;
        std::memset(&m, 0, sizeof(m));
        const uint8_t* p = pkts[i];
        const int len = pkt_lens[i];
        if (!p || len < 34) {
            out_meta[i] = m;
            continue;
        }
        m.crc32c = compute_crc32c(p, len);
        const uint16_t eth_type = rd_be16(p + 12);
        int off = 14;
        if (eth_type == 0x8100U && len >= 38) off = 18; // 802.1Q VLAN
        else if (eth_type != 0x0800U) {
            out_meta[i] = m;
            continue;
        }
        const uint8_t* ip = p + off;
        const uint8_t ver = ip[0] >> 4;
        const int ihl = (ip[0] & 0x0FU) * 4;
        if (ver != 4 || ihl < 20 || off + ihl > len) {
            out_meta[i] = m;
            continue;
        }
        m.valid = 1;
        m.checksum_ok = verify_ipv4_checksum(ip, ihl) ? 1 : 0;
        m.proto = ip[9];
        m.src_ip = rd_be32(ip + 12);
        m.dst_ip = rd_be32(ip + 16);
        m.l4_offset = static_cast<uint16_t>(off + ihl);

        uint8_t rss_in[12];
        std::memcpy(rss_in + 0, ip + 12, 4);
        std::memcpy(rss_in + 4, ip + 16, 4);
        std::memset(rss_in + 8, 0, 4);
        if ((m.proto == 6 || m.proto == 17) && off + ihl + 4 <= len) {
            const uint8_t* l4 = p + off + ihl;
            m.src_port = rd_be16(l4 + 0);
            m.dst_port = rd_be16(l4 + 2);
            std::memcpy(rss_in + 8, l4, 4);
        }
        m.rss_hash = toeplitz_hash_12b(rss_in);
        out_meta[i] = m;
    }
    return 0;
}

AURA_API int aura_net_dpi_ac_batch(
    int n_patterns,
    const uint8_t* const* patterns,
    const int32_t* pat_lens,
    int n_pkts,
    const uint8_t* const* payloads,
    const int32_t* pay_lens,
    int32_t* out_first_rule,
    int32_t* out_match_count) {
    if (n_patterns <= 0 || !patterns || !pat_lens || n_pkts <= 0 || !payloads || !pay_lens)
        return -1;

    // 1. Build Aho-Corasick automaton (256-way dense goto table for O(1)/byte scan)
    struct ACNode {
        std::array<int32_t, 256> next;
        int32_t fail = 0;
        int32_t out_rule = -1;
        int32_t out_cnt = 0;
        ACNode() { next.fill(-1); }
    };
    std::vector<ACNode> trie(1);
    for (int r = 0; r < n_patterns; ++r) {
        int cur = 0;
        for (int j = 0; j < pat_lens[r]; ++j) {
            const uint8_t c = patterns[r][j];
            if (trie[cur].next[c] < 0) {
                trie[cur].next[c] = static_cast<int32_t>(trie.size());
                trie.emplace_back();
            }
            cur = trie[cur].next[c];
        }
        if (trie[cur].out_rule < 0) trie[cur].out_rule = r;
        ++trie[cur].out_cnt;
    }

    // BFS to compute failure links and complete DFA transition table
    std::queue<int32_t> q;
    for (int c = 0; c < 256; ++c) {
        if (trie[0].next[c] >= 0) {
            trie[trie[0].next[c]].fail = 0;
            q.push(trie[0].next[c]);
        } else {
            trie[0].next[c] = 0;
        }
    }
    while (!q.empty()) {
        const int32_t u = q.front();
        q.pop();
        const int32_t f = trie[u].fail;
        if (trie[u].out_rule < 0 && trie[f].out_rule >= 0) trie[u].out_rule = trie[f].out_rule;
        trie[u].out_cnt += trie[f].out_cnt;
        for (int c = 0; c < 256; ++c) {
            const int32_t v = trie[u].next[c];
            if (v >= 0) {
                trie[v].fail = trie[f].next[c];
                q.push(v);
            } else {
                trie[u].next[c] = trie[f].next[c];
            }
        }
    }

    // 2. OpenMP-parallel O(len) per-packet DFA scan
    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n_pkts; ++i) {
        int32_t state = 0;
        int32_t first_rule = -1;
        int32_t total_matches = 0;
        const uint8_t* buf = payloads[i];
        const int len = pay_lens[i];
        for (int j = 0; j < len; ++j) {
            state = trie[state].next[buf[j]];
            if (trie[state].out_cnt > 0) {
                if (first_rule < 0) first_rule = trie[state].out_rule;
                total_matches += trie[state].out_cnt;
            }
        }
        if (out_first_rule) out_first_rule[i] = first_rule;
        if (out_match_count) out_match_count[i] = total_matches;
    }
    return 0;
}

/* ============================================================================
 * 2. 5G NR PHY EXPORTS (OFDM, MIMO MMSE, LDPC Min-Sum)
 * ============================================================================ */

AURA_API int aura_phy5g_ofdm_mod(
    int n_sym, int n_fft, int cp_len, int mod_order,
    const uint8_t* bits,
    double* out_tx_re,
    double* out_tx_im) {
    if (n_sym <= 0 || n_fft <= 1 || cp_len < 0 || cp_len >= n_fft ||
        (mod_order != 2 && mod_order != 4 && mod_order != 6) ||
        !bits || !out_tx_re || !out_tx_im)
        return -1;
    const int sym_stride = n_fft + cp_len;
    const double scale = std::sqrt(static_cast<double>(n_fft)); // unitary IFFT
    const int nthr = get_nthreads();

    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> f_re(n_fft), f_im(n_fft), t_re(n_fft), t_im(n_fft);
        #pragma omp for schedule(static)
        for (int s = 0; s < n_sym; ++s) {
            const uint8_t* b_sym = bits + static_cast<size_t>(s) * n_fft * mod_order;
            for (int k = 0; k < n_fft; ++k) {
                qam_mod_bits(b_sym + k * mod_order, mod_order, f_re[k], f_im[k]);
            }
            aura_fft_1d_f64(f_re.data(), f_im.data(), t_re.data(), t_im.data(), n_fft, 1);
            double* dst_re = out_tx_re + static_cast<size_t>(s) * sym_stride;
            double* dst_im = out_tx_im + static_cast<size_t>(s) * sym_stride;
            // Insert cyclic prefix (last cp_len samples)
            for (int i = 0; i < cp_len; ++i) {
                dst_re[i] = t_re[n_fft - cp_len + i] * scale;
                dst_im[i] = t_im[n_fft - cp_len + i] * scale;
            }
            for (int i = 0; i < n_fft; ++i) {
                dst_re[cp_len + i] = t_re[i] * scale;
                dst_im[cp_len + i] = t_im[i] * scale;
            }
        }
    }
    return 0;
}

AURA_API int aura_phy5g_ofdm_demod(
    int n_sym, int n_fft, int cp_len, int mod_order,
    const double* rx_re,
    const double* rx_im,
    double* out_eq_re,
    double* out_eq_im,
    uint8_t* out_bits) {
    if (n_sym <= 0 || n_fft <= 1 || cp_len < 0 || cp_len >= n_fft ||
        (mod_order != 2 && mod_order != 4 && mod_order != 6) || !rx_re || !rx_im)
        return -1;
    const int sym_stride = n_fft + cp_len;
    const double inv_scale = 1.0 / std::sqrt(static_cast<double>(n_fft));
    const int nthr = get_nthreads();

    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> f_re(n_fft), f_im(n_fft);
        #pragma omp for schedule(static)
        for (int s = 0; s < n_sym; ++s) {
            const double* src_re = rx_re + static_cast<size_t>(s) * sym_stride + cp_len;
            const double* src_im = rx_im + static_cast<size_t>(s) * sym_stride + cp_len;
            aura_fft_1d_f64(src_re, src_im, f_re.data(), f_im.data(), n_fft, 0);
            for (int k = 0; k < n_fft; ++k) {
                const double re = f_re[k] * inv_scale;
                const double im = f_im[k] * inv_scale;
                if (out_eq_re) out_eq_re[static_cast<size_t>(s) * n_fft + k] = re;
                if (out_eq_im) out_eq_im[static_cast<size_t>(s) * n_fft + k] = im;
                if (out_bits) {
                    qam_demod_bits(re, im, mod_order, out_bits + (static_cast<size_t>(s) * n_fft + k) * mod_order);
                }
            }
        }
    }
    return 0;
}

AURA_API int aura_phy5g_mimo_mmse_eq(
    int n_sc, int n_rx, int n_tx,
    const double* H_re, const double* H_im,
    const double* y_re, const double* y_im,
    double noise_var,
    double* out_x_re, double* out_x_im) {
    if (n_sc <= 0 || n_rx <= 0 || n_tx <= 0 || n_tx > 16 || !H_re || !H_im || !y_re || !y_im || !out_x_re || !out_x_im)
        return -1;
    const int nthr = get_nthreads();

    #pragma omp parallel num_threads(nthr)
    {
        std::vector<Cplx> G(static_cast<size_t>(n_tx) * n_tx);
        std::vector<Cplx> rhs(n_tx);

        #pragma omp for schedule(static)
        for (int sc = 0; sc < n_sc; ++sc) {
            const size_t hoff = static_cast<size_t>(sc) * n_rx * n_tx;
            const size_t yoff = static_cast<size_t>(sc) * n_rx;
            const size_t xoff = static_cast<size_t>(sc) * n_tx;

            // G = H^H * H + noise_var * I,  rhs = H^H * y
            for (int i = 0; i < n_tx; ++i) {
                Cplx bi(0, 0);
                for (int r = 0; r < n_rx; ++r) {
                    const size_t hi = hoff + static_cast<size_t>(r) * n_tx + i;
                    Cplx hij(H_re[hi], H_im[hi]);
                    Cplx yr(y_re[yoff + r], y_im[yoff + r]);
                    bi = bi + hij.conj() * yr;
                }
                rhs[i] = bi;
                for (int j = 0; j < n_tx; ++j) {
                    Cplx acc(0, 0);
                    for (int r = 0; r < n_rx; ++r) {
                        const size_t h1 = hoff + static_cast<size_t>(r) * n_tx + i;
                        const size_t h2 = hoff + static_cast<size_t>(r) * n_tx + j;
                        acc = acc + Cplx(H_re[h1], H_im[h1]).conj() * Cplx(H_re[h2], H_im[h2]);
                    }
                    if (i == j) acc.r += noise_var;
                    G[i * n_tx + j] = acc;
                }
            }
            solve_complex_small(G, rhs, n_tx);
            for (int i = 0; i < n_tx; ++i) {
                out_x_re[xoff + i] = rhs[i].r;
                out_x_im[xoff + i] = rhs[i].i;
            }
        }
    }
    return 0;
}

AURA_API int aura_phy5g_ldpc_minsum(
    int n_checks, int n_vars,
    const int32_t* h_indptr,
    const int32_t* h_indices,
    const double* llr_in,
    double alpha,
    int max_iter,
    uint8_t* out_bits,
    int* out_iters,
    int* out_syndrome_ok) {
    if (n_checks <= 0 || n_vars <= 0 || !h_indptr || !h_indices || !llr_in || !out_bits) return -1;
    const int nnz = h_indptr[n_checks];
    std::vector<double> L(llr_in, llr_in + n_vars);
    std::vector<double> R(nnz, 0.0); // check-to-variable messages

    int iter = 0;
    int syn_ok = 0;
    for (; iter < max_iter; ++iter) {
        // Check current hard-decision syndrome
        for (int v = 0; v < n_vars; ++v) out_bits[v] = (L[v] < 0.0) ? 1 : 0;
        syn_ok = 1;
        for (int c = 0; c < n_checks; ++c) {
            uint8_t parity = 0;
            for (int e = h_indptr[c]; e < h_indptr[c + 1]; ++e) parity ^= out_bits[h_indices[e]];
            if (parity != 0) { syn_ok = 0; break; }
        }
        if (syn_ok) break;

        // Layered Normalized Min-Sum update
        for (int c = 0; c < n_checks; ++c) {
            const int s = h_indptr[c], e_end = h_indptr[c + 1];
            const int deg = e_end - s;
            if (deg <= 1) continue;

            double min1 = 1e30, min2 = 1e30;
            int min1_pos = -1;
            int total_sign = 1;
            std::vector<double> q_msg(deg);
            for (int idx = 0; idx < deg; ++idx) {
                const int e = s + idx;
                const int v = h_indices[e];
                const double q = L[v] - R[e];
                q_msg[idx] = q;
                if (q < 0.0) total_sign = -total_sign;
                const double aq = std::fabs(q);
                if (aq < min1) {
                    min2 = min1;
                    min1 = aq;
                    min1_pos = idx;
                } else if (aq < min2) {
                    min2 = aq;
                }
            }
            for (int idx = 0; idx < deg; ++idx) {
                const int e = s + idx;
                const int v = h_indices[e];
                const int sgn = (q_msg[idx] < 0.0) ? -total_sign : total_sign;
                const double mag = alpha * ((idx == min1_pos) ? min2 : min1);
                const double r_new = sgn * mag;
                L[v] = q_msg[idx] + r_new;
                R[e] = r_new;
            }
        }
    }

    // Final hard decision & syndrome check
    for (int v = 0; v < n_vars; ++v) out_bits[v] = (L[v] < 0.0) ? 1 : 0;
    syn_ok = 1;
    for (int c = 0; c < n_checks; ++c) {
        uint8_t parity = 0;
        for (int e = h_indptr[c]; e < h_indptr[c + 1]; ++e) parity ^= out_bits[h_indices[e]];
        if (parity != 0) { syn_ok = 0; break; }
    }
    if (out_iters) *out_iters = iter;
    if (out_syndrome_ok) *out_syndrome_ok = syn_ok;
    return 0;
}

/* ============================================================================
 * 3. SOFTWARE ROUTING: 16-8-8 MULTIBIT TRIE IPv4 LPM
 * ============================================================================ */

AURA_API int aura_route_lpm_ipv4_batch(
    int n_routes,
    const uint32_t* route_prefixes,
    const uint8_t* route_lens,
    const int32_t* route_nexthops,
    int n_lookups,
    const uint32_t* lookup_ips,
    int32_t* out_nexthops) {
    if (n_routes < 0 || n_lookups <= 0 || !lookup_ips || !out_nexthops) return -1;

    // 16-8-8 Multibit Trie:
    // L1: 65536 entries (bits 31..16) -> stores (nexthop, plen) + optional L2 table index
    // L2: blocks of 256 entries (bits 15..8) -> optional L3 table index
    // L3: blocks of 256 entries (bits 7..0)
    struct Entry {
        int32_t nh = -1;
        uint8_t plen = 0;
        int32_t child = -1; // index into next-level block array
    };
    std::vector<Entry> l1(65536);
    std::vector<std::array<Entry, 256>> l2;
    std::vector<std::array<Entry, 256>> l3;

    // Sort routes by ascending prefix length so longer prefixes cleanly override shorter ones
    std::vector<int> order(n_routes);
    for (int i = 0; i < n_routes; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
              [&](int a, int b) { return route_lens[a] < route_lens[b]; });

    int32_t default_nh = -1;

    auto ensure_l2 = [&](Entry& e1) -> int32_t {
        if (e1.child < 0) {
            e1.child = static_cast<int32_t>(l2.size());
            l2.emplace_back();
            for (auto& ce : l2.back()) { ce.nh = e1.nh; ce.plen = e1.plen; }
        }
        return e1.child;
    };
    auto ensure_l3 = [&](Entry& e2) -> int32_t {
        if (e2.child < 0) {
            e2.child = static_cast<int32_t>(l3.size());
            l3.emplace_back();
            for (auto& ce : l3.back()) { ce.nh = e2.nh; ce.plen = e2.plen; }
        }
        return e2.child;
    };

    for (int idx : order) {
        const uint8_t plen = route_lens[idx];
        const int32_t nh = route_nexthops[idx];
        if (plen == 0) {
            default_nh = nh;
            for (auto& e : l1) {
                if (e.plen == 0) e.nh = nh;
            }
            continue;
        }
        const uint32_t mask = (plen == 32) ? 0xFFFFFFFFU : (~0U << (32 - plen));
        const uint32_t pfx = route_prefixes[idx] & mask;

        if (plen <= 16) {
            const uint32_t start = pfx >> 16;
            const uint32_t span = 1U << (16 - plen);
            for (uint32_t i = start; i < start + span; ++i) {
                if (plen >= l1[i].plen) {
                    l1[i].nh = nh;
                    l1[i].plen = plen;
                }
            }
        } else if (plen <= 24) {
            const uint32_t i1 = pfx >> 16;
            const int32_t b2 = ensure_l2(l1[i1]);
            const uint32_t start = (pfx >> 8) & 0xFFU;
            const uint32_t span = 1U << (24 - plen);
            for (uint32_t i = start; i < start + span; ++i) {
                if (plen >= l2[b2][i].plen) {
                    l2[b2][i].nh = nh;
                    l2[b2][i].plen = plen;
                }
            }
        } else {
            const uint32_t i1 = pfx >> 16;
            const int32_t b2 = ensure_l2(l1[i1]);
            const uint32_t i2 = (pfx >> 8) & 0xFFU;
            const int32_t b3 = ensure_l3(l2[b2][i2]);
            const uint32_t start = pfx & 0xFFU;
            const uint32_t span = 1U << (32 - plen);
            for (uint32_t i = start; i < start + span; ++i) {
                if (plen >= l3[b3][i].plen) {
                    l3[b3][i].nh = nh;
                    l3[b3][i].plen = plen;
                }
            }
        }
    }

    // Parallel batch lookup (1-3 memory reads per IP)
    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n_lookups; ++i) {
        const uint32_t ip = lookup_ips[i];
        const Entry& e1 = l1[ip >> 16];
        if (e1.child < 0) {
            out_nexthops[i] = (e1.nh >= 0) ? e1.nh : default_nh;
            continue;
        }
        const Entry& e2 = l2[e1.child][(ip >> 8) & 0xFFU];
        if (e2.child < 0) {
            out_nexthops[i] = (e2.nh >= 0) ? e2.nh : default_nh;
            continue;
        }
        const Entry& e3 = l3[e2.child][ip & 0xFFU];
        out_nexthops[i] = (e3.nh >= 0) ? e3.nh : default_nh;
    }
    return 0;
}

}  // extern "C"
