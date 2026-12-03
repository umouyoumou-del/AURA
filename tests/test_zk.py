#!/usr/bin/env python3
"""
AURA v1.1 Zero-Knowledge Proof (zkSNARK / STARK) Verification & Benchmark Suite

Validates:
  1. Goldilocks 64-bit Field (p = 2^64 - 2^32 + 1) NTT / INTT round-trip (N = 65,536)
     + O(N log N) NTT polynomial multiplication bit-exact vs O(N^2) schoolbook mod p
  2. BN254 (alt_bn128) G1 256-bit Montgomery Pippenger MSM bit-exact vs independent
     Python arbitrary-precision elliptic curve arithmetic (y^2 = x^3 + 3 mod q)
     + N = 4,096 Pippenger MSM throughput benchmark
  3. init.ae v1.1.0 zkSNARK control plane (Pippenger window bits & NTT domain padding)
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura

aura = Aura()
print("AURA info:", aura.info())
print("=" * 76)

GOLD_P = 0xFFFFFFFF00000001
BN254_Q = 21888242871839275222246405745257275088696311157297823662689037894645226208583
BN254_R = 21888242871839275222246405745257275088548364400416034343698204186575808495617


# Independent pure-Python arbitrary-precision BN254 G1 arithmetic for bit-exact verification
def bn254_add(P, Q):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % BN254_Q == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, BN254_Q - 2, BN254_Q)) % BN254_Q
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % BN254_Q, BN254_Q - 2, BN254_Q)) % BN254_Q
    x3 = (lam * lam - x1 - x2) % BN254_Q
    y3 = (lam * (x1 - x3) - y1) % BN254_Q
    return (x3, y3)


def bn254_mul(k, P):
    R = None
    Q = P
    while k > 0:
        if k & 1:
            R = bn254_add(R, Q)
        Q = bn254_add(Q, Q)
        k >>= 1
    return R


def int_to_limbs(v):
    return [(v >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for i in range(4)]


def limbs_to_int(limbs):
    v = 0
    for i in range(4):
        v |= int(limbs[i]) << (64 * i)
    return v


def test_goldilocks_ntt():
    print("\n[1] Goldilocks 64-bit Field NTT / INTT & Polynomial Multiplication")
    rng = np.random.default_rng(2026)

    # 1a. Bit-exact NTT polynomial multiplication vs O(N^2) schoolbook mod p
    na, nb = 257, 193
    a = [int(rng.integers(0, GOLD_P - 1, dtype=np.uint64)) for _ in range(na)]
    b = [int(rng.integers(0, GOLD_P - 1, dtype=np.uint64)) for _ in range(nb)]
    ref = [0] * (na + nb - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            ref[i + j] = (ref[i + j] + ai * bj) % GOLD_P

    got = aura.zk_poly_mul(np.array(a, dtype=np.uint64), np.array(b, dtype=np.uint64))
    assert list(map(int, got)) == ref
    print(f"  Poly Mul (deg {na-1} x deg {nb-1} mod p): 100% BIT-EXACT match vs schoolbook")

    # 1b. Round-trip & throughput benchmark on N = 65,536 (2^16) and N = 262,144 (2^18)
    for log_n in (16, 18):
        n = 1 << log_n
        arr = rng.integers(0, GOLD_P - 1, size=n, dtype=np.uint64)
        orig = arr.copy()
        t0 = time.perf_counter()
        aura.zk_ntt(arr, inverse=False)
        dt_fwd = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        aura.zk_ntt(arr, inverse=True)
        dt_inv = (time.perf_counter() - t1) * 1e3
        assert np.array_equal(arr, orig)
        print(f"  Goldilocks NTT 2^{log_n} ({n:,} elems): fwd={dt_fwd:.2f} ms, inv={dt_inv:.2f} ms, bit-exact round-trip")


def test_bn254_msm():
    print("\n[2] BN254 (alt_bn128) G1 256-bit Montgomery Pippenger MSM")
    G = (1, 2)
    assert (G[1] ** 2 - (G[0] ** 3 + 3)) % BN254_Q == 0

    # Generate 128 valid distinct BN254 G1 points: P_i = (i+1)*G
    n_test = 128
    pts = []
    cur = G
    for _ in range(n_test):
        pts.append(cur)
        cur = bn254_add(cur, G)

    # Random 256-bit scalars (mod BN254 scalar field r)
    rng = np.random.default_rng(777)
    scalars_int = [
        int.from_bytes(rng.bytes(32), "little") % BN254_R
        for _ in range(n_test)
    ]

    # Exact reference MSM via algebraic identity: sum s_i * (i+1) * G = (sum s_i*(i+1) mod r) * G
    total_s = sum(s * (i + 1) for i, s in enumerate(scalars_int)) % BN254_R
    ref_pt = bn254_mul(total_s, G)

    px = np.array([int_to_limbs(p[0]) for p in pts], dtype=np.uint64)
    py = np.array([int_to_limbs(p[1]) for p in pts], dtype=np.uint64)
    sc = np.array([int_to_limbs(s) for s in scalars_int], dtype=np.uint64)

    win = aura.ctrl_zk_msm_window_bits(n_test) if aura.ctrl_available() else 6
    ox, oy, is_inf = aura.zk_msm_bn254(px, py, sc, window_bits=win)
    got_pt = None if is_inf else (limbs_to_int(ox), limbs_to_int(oy))
    assert got_pt == ref_pt, f"MSM mismatch:\n  got={got_pt}\n  ref={ref_pt}"
    assert (got_pt[1] ** 2 - (got_pt[0] ** 3 + 3)) % BN254_Q == 0
    print(f"  BN254 G1 Pippenger MSM (N={n_test}, c={win} via init.ae): 100% BIT-EXACT 256-bit match on curve!")

    # Throughput benchmark: N = 4,096 points (2^12)
    n_bench = 4096
    idx_rep = np.arange(n_bench) % n_test
    px_b = np.ascontiguousarray(px[idx_rep])
    py_b = np.ascontiguousarray(py[idx_rep])
    sc_b = np.ascontiguousarray(rng.integers(0, 1 << 63, size=(n_bench, 4), dtype=np.uint64))
    win_b = aura.ctrl_zk_msm_window_bits(n_bench) if aura.ctrl_available() else 10

    t0 = time.perf_counter()
    bx, by, binf = aura.zk_msm_bn254(px_b, py_b, sc_b, window_bits=win_b)
    dt_msm = (time.perf_counter() - t0) * 1e3
    bpt = (limbs_to_int(bx), limbs_to_int(by))
    assert not binf and (bpt[1] ** 2 - (bpt[0] ** 3 + 3)) % BN254_Q == 0
    print(f"  BN254 G1 Pippenger MSM Benchmark (N={n_bench:,}, c={win_b}): {dt_msm:.1f} ms "
          f"({n_bench / (dt_msm / 1e3):,.0f} pts/s, result verified on curve)")


def test_init_ae_v11_ctrl():
    print("\n[3] init.ae v1.1.0 zkSNARK Control Plane")
    assert aura.ctrl_available()
    assert aura.ctrl_version().endswith("-init.ae")
    assert aura.ctrl_zk_msm_window_bits(4096) == 10
    assert aura.ctrl_zk_ntt_pad_size(257, 193) == 512
    print(f"  init.ae version={aura.ctrl_version()}, msm_window(4096)={aura.ctrl_zk_msm_window_bits(4096)}, "
          f"ntt_pad(257, 193)={aura.ctrl_zk_ntt_pad_size(257, 193)}")


if __name__ == "__main__":
    test_goldilocks_ntt()
    test_bn254_msm()
    test_init_ae_v11_ctrl()
    print("\n" + "=" * 76)
    print("ALL AURA v1.1 ZKSNARK (GOLDILOCKS NTT & BN254 PIPPENGER MSM) BENCHMARKS PASSED!")
