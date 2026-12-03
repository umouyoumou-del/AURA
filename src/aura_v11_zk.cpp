/*
 * AURA v1.1 Zero-Knowledge Proof (zkSNARK / STARK) Acceleration Kernels
 *
 * 1. Goldilocks 64-bit Prime Field (p = 2^64 - 2^32 + 1) NTT / INTT & Poly Mul:
 *    - aura_zk_ntt_u64          : OpenMP-parallel Radix-2 Cooley-Tukey NTT / INTT
 *    - aura_zk_poly_mul_ntt_u64 : O(N log N) polynomial multiplication over F_p
 *
 * 2. BN254 (alt_bn128) G1 Elliptic Curve Multi-Scalar Multiplication (MSM):
 *    - Exact 256-bit Montgomery field arithmetic (4 x uint64_t limbs, CIOS mul)
 *    - Jacobian projective point doubling (a=0 fast formula) & mixed affine addition
 *    - aura_zk_msm_bn254        : OpenMP-parallel Pippenger Windowed Bucket MSM
 *
 * Zero external dependencies, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

/* ============================================================================
 * 1. GOLDILOCKS 64-BIT PRIME FIELD (p = 2^64 - 2^32 + 1)
 * ============================================================================ */

static constexpr uint64_t kGoldP = 0xFFFFFFFF00000001ULL;
// Primitive 2^32-th root of unity in Goldilocks field: 7^((p-1)/2^32) mod p
static constexpr uint64_t kGoldOmega32 = 1753635133440165772ULL;

static inline uint64_t gl_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = static_cast<unsigned __int128>(a) + b;
    if (s >= kGoldP) s -= kGoldP;
    return static_cast<uint64_t>(s);
}

static inline uint64_t gl_sub(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (kGoldP - (b - a));
}

static inline uint64_t gl_mul(uint64_t a, uint64_t b) {
    unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
    return static_cast<uint64_t>(p % kGoldP);
}

static uint64_t gl_pow(uint64_t base, uint64_t exp) {
    uint64_t res = 1;
    base %= kGoldP;
    while (exp > 0) {
        if (exp & 1ULL) res = gl_mul(res, base);
        base = gl_mul(base, base);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t gl_inv(uint64_t a) {
    return gl_pow(a, kGoldP - 2);
}

/* ============================================================================
 * 2. BN254 (alt_bn128) BASE FIELD F_q (256-bit Montgomery Arithmetic)
 *    q = 21888242871839275222246405745257275088696311157297823662689037894645226208583
 *      = 0x30644e72e131a029 b85045b68181585d 97816a916871ca8d 3c208c16d87cfd47
 * ============================================================================ */

struct Fp256 {
    uint64_t d[4]; // little-endian limbs
};

static constexpr Fp256 kBN254_Q = {{
    0x3c208c16d87cfd47ULL,
    0x97816a916871ca8dULL,
    0xb85045b68181585dULL,
    0x30644e72e131a029ULL
}};

// -q^{-1} mod 2^64 = 0x87d20782e4866389
static constexpr uint64_t kBN254_INV = 0x87d20782e4866389ULL;

// R mod q = 2^256 mod q
static constexpr Fp256 kBN254_R = {{
    0xd35d438dc58f0d9dULL,
    0x0a78eb28f5c70b3dULL,
    0x666ea36f7879462cULL,
    0x0e0a77c19a07df2fULL
}};

// R^2 mod q = 2^512 mod q
static constexpr Fp256 kBN254_R2 = {{
    0xf32cfc5b538afa89ULL,
    0xb5e71911d44501fbULL,
    0x47ab1eff0a417ff6ULL,
    0x06d89f71cab8351fULL
}};

static inline bool fp_is_zero(const Fp256& a) {
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3]) == 0;
}

static inline bool fp_gte_q(const Fp256& a) {
    for (int i = 3; i >= 0; --i) {
        if (a.d[i] > kBN254_Q.d[i]) return true;
        if (a.d[i] < kBN254_Q.d[i]) return false;
    }
    return true;
}

static inline Fp256 fp_sub_q(const Fp256& a) {
    Fp256 r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 sub = static_cast<unsigned __int128>(kBN254_Q.d[i]) + borrow;
        if (a.d[i] >= sub) {
            r.d[i] = static_cast<uint64_t>(a.d[i] - sub);
            borrow = 0;
        } else {
            r.d[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + a.d[i] - sub);
            borrow = 1;
        }
    }
    return r;
}

static inline Fp256 fp_add(const Fp256& a, const Fp256& b) {
    Fp256 r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = static_cast<unsigned __int128>(a.d[i]) + b.d[i] + carry;
        r.d[i] = static_cast<uint64_t>(s);
        carry = s >> 64;
    }
    if (carry || fp_gte_q(r)) r = fp_sub_q(r);
    return r;
}

static inline Fp256 fp_sub(const Fp256& a, const Fp256& b) {
    Fp256 r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 sub = static_cast<unsigned __int128>(b.d[i]) + borrow;
        if (a.d[i] >= sub) {
            r.d[i] = static_cast<uint64_t>(a.d[i] - sub);
            borrow = 0;
        } else {
            r.d[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + a.d[i] - sub);
            borrow = 1;
        }
    }
    if (borrow) {
        unsigned __int128 carry = 0;
        for (int i = 0; i < 4; ++i) {
            unsigned __int128 s = static_cast<unsigned __int128>(r.d[i]) + kBN254_Q.d[i] + carry;
            r.d[i] = static_cast<uint64_t>(s);
            carry = s >> 64;
        }
    }
    return r;
}

/* CIOS Montgomery Multiplication: returns a * b * R^{-1} mod q */
static inline Fp256 fp_mul(const Fp256& a, const Fp256& b) {
    uint64_t t[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 carry = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned __int128 p = static_cast<unsigned __int128>(a.d[j]) * b.d[i] + t[j] + carry;
            t[j] = static_cast<uint64_t>(p);
            carry = p >> 64;
        }
        unsigned __int128 s = static_cast<unsigned __int128>(t[4]) + carry;
        t[4] = static_cast<uint64_t>(s);
        uint64_t hi = static_cast<uint64_t>(s >> 64);

        const uint64_t m = t[0] * kBN254_INV;
        carry = (static_cast<unsigned __int128>(m) * kBN254_Q.d[0] + t[0]) >> 64;
        for (int j = 1; j < 4; ++j) {
            unsigned __int128 p = static_cast<unsigned __int128>(m) * kBN254_Q.d[j] + t[j] + carry;
            t[j - 1] = static_cast<uint64_t>(p);
            carry = p >> 64;
        }
        s = static_cast<unsigned __int128>(t[4]) + carry;
        t[3] = static_cast<uint64_t>(s);
        t[4] = hi + static_cast<uint64_t>(s >> 64);
    }
    Fp256 r = {{t[0], t[1], t[2], t[3]}};
    if (t[4] || fp_gte_q(r)) r = fp_sub_q(r);
    return r;
}

static inline Fp256 fp_sqr(const Fp256& a) { return fp_mul(a, a); }
static inline Fp256 fp_to_mont(const Fp256& a) { return fp_mul(a, kBN254_R2); }
static inline Fp256 fp_from_mont(const Fp256& a) {
    static constexpr Fp256 one = {{1, 0, 0, 0}};
    return fp_mul(a, one);
}

static Fp256 fp_inv(const Fp256& a) {
    // Fermat: a^(q-2) mod q in Montgomery form
    Fp256 exp = kBN254_Q;
    exp.d[0] -= 2; // q.d[0] = ...d47 >= 2
    Fp256 res = kBN254_R; // 1 in Montgomery form
    Fp256 base = a;
    for (int limb = 0; limb < 4; ++limb) {
        uint64_t w = exp.d[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if (w & 1ULL) res = fp_mul(res, base);
            base = fp_sqr(base);
            w >>= 1;
        }
    }
    return res;
}

/* BN254 G1 Jacobian Projective Point (X, Y, Z) representing (X/Z^2, Y/Z^3) */
struct G1Jac {
    Fp256 X, Y, Z;
    bool inf;
};

static inline G1Jac g1_zero() {
    G1Jac p;
    std::memset(&p, 0, sizeof(p));
    p.inf = true;
    return p;
}

/* Fast BN254 G1 doubling (a = 0: dbl-2009-l formula) */
static inline G1Jac g1_double(const G1Jac& P) {
    if (P.inf || fp_is_zero(P.Y)) return g1_zero();
    const Fp256 A = fp_sqr(P.X);
    const Fp256 B = fp_sqr(P.Y);
    const Fp256 C = fp_sqr(B);
    const Fp256 XpB = fp_add(P.X, B);
    const Fp256 D0 = fp_sub(fp_sub(fp_sqr(XpB), A), C);
    const Fp256 D = fp_add(D0, D0); // 2*((X+B)^2 - A - C)
    const Fp256 E = fp_add(fp_add(A, A), A); // 3*A
    const Fp256 F = fp_sqr(E);
    const Fp256 X3 = fp_sub(F, fp_add(D, D));
    const Fp256 C2 = fp_add(C, C);
    const Fp256 C4 = fp_add(C2, C2);
    const Fp256 C8 = fp_add(C4, C4);
    const Fp256 Y3 = fp_sub(fp_mul(E, fp_sub(D, X3)), C8);
    const Fp256 YZ = fp_mul(P.Y, P.Z);
    const Fp256 Z3 = fp_add(YZ, YZ);
    return {X3, Y3, Z3, false};
}

/* Jacobian + Jacobian addition (complete handling of inf & equal points) */
static inline G1Jac g1_add(const G1Jac& P, const G1Jac& Q) {
    if (P.inf) return Q;
    if (Q.inf) return P;
    const Fp256 Z1Z1 = fp_sqr(P.Z);
    const Fp256 Z2Z2 = fp_sqr(Q.Z);
    const Fp256 U1 = fp_mul(P.X, Z2Z2);
    const Fp256 U2 = fp_mul(Q.X, Z1Z1);
    const Fp256 S1 = fp_mul(P.Y, fp_mul(Q.Z, Z2Z2));
    const Fp256 S2 = fp_mul(Q.Y, fp_mul(P.Z, Z1Z1));
    const Fp256 H = fp_sub(U2, U1);
    const Fp256 R = fp_sub(S2, S1);
    if (fp_is_zero(H)) {
        if (fp_is_zero(R)) return g1_double(P);
        return g1_zero();
    }
    const Fp256 HH = fp_sqr(H);
    const Fp256 HHH = fp_mul(H, HH);
    const Fp256 V = fp_mul(U1, HH);
    const Fp256 X3 = fp_sub(fp_sub(fp_sqr(R), HHH), fp_add(V, V));
    const Fp256 Y3 = fp_sub(fp_mul(R, fp_sub(V, X3)), fp_mul(S1, HHH));
    const Fp256 Z3 = fp_mul(fp_mul(P.Z, Q.Z), H);
    return {X3, Y3, Z3, false};
}

/* Mixed Jacobian + Affine addition (Q has Z = 1 in Montgomery form) */
static inline G1Jac g1_add_mixed(const G1Jac& P, const Fp256& qx, const Fp256& qy) {
    if (P.inf) return {qx, qy, kBN254_R, false};
    const Fp256 Z1Z1 = fp_sqr(P.Z);
    const Fp256 U2 = fp_mul(qx, Z1Z1);
    const Fp256 S2 = fp_mul(qy, fp_mul(P.Z, Z1Z1));
    const Fp256 H = fp_sub(U2, P.X);
    const Fp256 R = fp_sub(S2, P.Y);
    if (fp_is_zero(H)) {
        if (fp_is_zero(R)) return g1_double(P);
        return g1_zero();
    }
    const Fp256 HH = fp_sqr(H);
    const Fp256 HHH = fp_mul(H, HH);
    const Fp256 V = fp_mul(P.X, HH);
    const Fp256 X3 = fp_sub(fp_sub(fp_sqr(R), HHH), fp_add(V, V));
    const Fp256 Y3 = fp_sub(fp_mul(R, fp_sub(V, X3)), fp_mul(P.Y, HHH));
    const Fp256 Z3 = fp_mul(P.Z, H);
    return {X3, Y3, Z3, false};
}

static inline uint32_t get_scalar_window(const uint64_t s[4], int bit_offset, int width) {
    const int limb = bit_offset >> 6;
    const int shift = bit_offset & 63;
    const uint64_t mask = (1ULL << width) - 1ULL;
    uint64_t val = (limb < 4) ? (s[limb] >> shift) : 0ULL;
    if (shift + width > 64 && limb + 1 < 4) {
        val |= s[limb + 1] << (64 - shift);
    }
    return static_cast<uint32_t>(val & mask);
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. GOLDILOCKS NTT / INTT & FAST POLYNOMIAL MULTIPLICATION
 * ============================================================================ */

AURA_API int aura_zk_ntt_u64(uint64_t* a, int n, int inverse) {
    if (!a || n <= 0 || (n & (n - 1)) != 0) return -1;
    if (n == 1) return 0;

    int log_n = 0;
    while ((1 << log_n) < n) ++log_n;
    if (log_n > 32) return -1;

    // Bit-reversal permutation
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    // Primitive n-th root of unity in Goldilocks field
    uint64_t root_n = gl_pow(kGoldOmega32, 1ULL << (32 - log_n));
    if (inverse) root_n = gl_inv(root_n);

    const int nthr = get_nthreads();
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const uint64_t wlen = gl_pow(root_n, static_cast<uint64_t>(n / len));
        // Precompute twiddle factors for this stage
        std::vector<uint64_t> tw(half);
        uint64_t w = 1;
        for (int j = 0; j < half; ++j) {
            tw[j] = w;
            w = gl_mul(w, wlen);
        }

        const int n_blocks = n / len;
        #pragma omp parallel for num_threads(nthr) schedule(static) if (n >= 4096)
        for (int b = 0; b < n_blocks; ++b) {
            uint64_t* blk = a + static_cast<size_t>(b) * len;
            for (int j = 0; j < half; ++j) {
                const uint64_t u = blk[j];
                const uint64_t v = gl_mul(blk[j + half], tw[j]);
                blk[j] = gl_add(u, v);
                blk[j + half] = gl_sub(u, v);
            }
        }
    }

    if (inverse) {
        const uint64_t inv_n = gl_inv(static_cast<uint64_t>(n));
        #pragma omp parallel for num_threads(nthr) schedule(static) if (n >= 4096)
        for (int i = 0; i < n; ++i) {
            a[i] = gl_mul(a[i], inv_n);
        }
    }
    return 0;
}

AURA_API int aura_zk_poly_mul_ntt_u64(
    const uint64_t* a, int na,
    const uint64_t* b, int nb,
    uint64_t* out) {
    if (!a || !b || !out || na <= 0 || nb <= 0) return -1;
    const int need = na + nb - 1;
    int n = 1;
    while (n < need) n <<= 1;
    std::vector<uint64_t> fa(n, 0), fb(n, 0);
    for (int i = 0; i < na; ++i) fa[i] = a[i] % kGoldP;
    for (int i = 0; i < nb; ++i) fb[i] = b[i] % kGoldP;
    aura_zk_ntt_u64(fa.data(), n, 0);
    aura_zk_ntt_u64(fb.data(), n, 0);
    for (int i = 0; i < n; ++i) fa[i] = gl_mul(fa[i], fb[i]);
    aura_zk_ntt_u64(fa.data(), n, 1);
    std::memcpy(out, fa.data(), sizeof(uint64_t) * need);
    return 0;
}

/* ============================================================================
 * 2. BN254 G1 PIPPENGER MULTI-SCALAR MULTIPLICATION (MSM)
 * ============================================================================ */

AURA_API int aura_zk_msm_bn254(
    int n,
    const uint64_t* pts_x,
    const uint64_t* pts_y,
    const uint64_t* scalars,
    int window_bits,
    uint64_t out_x[4],
    uint64_t out_y[4],
    int* out_is_inf) {
    if (n <= 0 || !pts_x || !pts_y || !scalars || !out_x || !out_y) return -1;
    int c = window_bits;
    if (c <= 0) {
        c = std::max(4, std::min(12, static_cast<int>(std::log2(static_cast<double>(n))) - 1));
    }
    c = std::max(2, std::min(14, c));

    // Convert affine points to Montgomery form once
    std::vector<Fp256> mx(n), my(n);
    std::vector<uint8_t> is_inf_pt(n, 0);
    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n; ++i) {
        Fp256 x = {{pts_x[4*i+0], pts_x[4*i+1], pts_x[4*i+2], pts_x[4*i+3]}};
        Fp256 y = {{pts_y[4*i+0], pts_y[4*i+1], pts_y[4*i+2], pts_y[4*i+3]}};
        if (fp_is_zero(x) && fp_is_zero(y)) {
            is_inf_pt[i] = 1;
        } else {
            mx[i] = fp_to_mont(x);
            my[i] = fp_to_mont(y);
        }
    }

    const int n_windows = (256 + c - 1) / c;
    const int n_buckets = (1 << c) - 1;
    std::vector<G1Jac> win_sums(n_windows, g1_zero());

    // OpenMP-parallel Pippenger bucket accumulation + running-sum reduction per window
    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 1)
    for (int w = 0; w < n_windows; ++w) {
        std::vector<G1Jac> buckets(n_buckets, g1_zero());
        const int bit_off = w * c;
        for (int i = 0; i < n; ++i) {
            if (is_inf_pt[i]) continue;
            const uint32_t bval = get_scalar_window(scalars + 4 * i, bit_off, c);
            if (bval == 0) continue;
            buckets[bval - 1] = g1_add_mixed(buckets[bval - 1], mx[i], my[i]);
        }
        G1Jac running = g1_zero();
        G1Jac acc = g1_zero();
        for (int b = n_buckets - 1; b >= 0; --b) {
            if (!buckets[b].inf) running = g1_add(running, buckets[b]);
            if (!running.inf) acc = g1_add(acc, running);
        }
        win_sums[w] = acc;
    }

    // Horner's combination from MSB window to LSB window
    G1Jac total = g1_zero();
    for (int w = n_windows - 1; w >= 0; --w) {
        if (!total.inf) {
            for (int d = 0; d < c; ++d) total = g1_double(total);
        }
        if (!win_sums[w].inf) total = g1_add(total, win_sums[w]);
    }

    if (total.inf || fp_is_zero(total.Z)) {
        std::memset(out_x, 0, sizeof(uint64_t) * 4);
        std::memset(out_y, 0, sizeof(uint64_t) * 4);
        if (out_is_inf) *out_is_inf = 1;
        return 0;
    }

    // Convert Jacobian -> Affine: x = X / Z^2, y = Y / Z^3
    const Fp256 z_inv = fp_inv(total.Z);
    const Fp256 z_inv2 = fp_sqr(z_inv);
    const Fp256 z_inv3 = fp_mul(z_inv2, z_inv);
    const Fp256 ax = fp_from_mont(fp_mul(total.X, z_inv2));
    const Fp256 ay = fp_from_mont(fp_mul(total.Y, z_inv3));
    for (int k = 0; k < 4; ++k) {
        out_x[k] = ax.d[k];
        out_y[k] = ay.d[k];
    }
    if (out_is_inf) *out_is_inf = 0;
    return 0;
}

}  // extern "C"
