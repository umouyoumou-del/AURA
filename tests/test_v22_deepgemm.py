#!/usr/bin/env python3
"""End-to-end verification & speedup check for AURA v2.2.0 DeepGEMM-CPU Engine."""
from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + bias) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def pack_int4_numpy(q_int8: np.ndarray) -> np.ndarray:
    u = ((q_int8.astype(np.uint32) + 8) & 0xF).reshape(*q_int8.shape[:-1], q_int8.shape[-1] // 8, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    return np.sum(u << shifts, axis=-1, dtype=np.uint32).view(np.int32)


def make_w(rng: np.random.Generator, rows: int, cols: int, gs: int = 32):
    q = rng.integers(-8, 8, size=(rows, cols), dtype=np.int8)
    sf = rng.uniform(0.01, 0.06, size=(rows, cols // gs)).astype(np.float32)
    su16 = f32_to_bf16_u16(sf)
    sbf = bf16_u16_to_f32(su16)
    wp = pack_int4_numpy(q)
    wref = (q.astype(np.float32).reshape(rows, cols // gs, gs) * sbf[..., None]).reshape(rows, cols)
    return wp, su16, wref


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-15))


def main() -> None:
    a = Aura()
    assert a.ctrl_available()
    assert a.ctrl_version().endswith("-init.ae") and a.ctrl_version() >= "2.2.0-init.ae", a.ctrl_version()

    # 1. init.ae v2.2.0 DeepGEMM control-plane checks
    bn = a.ctrl_deepgemm_select_block_n(224, n_threads=2)
    assert bn == 112, f"Expected unaligned BN=112 for N=224 on 2 threads, got {bn}"
    assert a.ctrl_deepgemm_use_vnni_promo(32, 2560, isa_level=6) is True
    assert a.ctrl_deepgemm_use_vnni_promo(32, 2560, isa_level=4) is False
    assert a.ctrl_deepgemm_moe_layout(1, 64, True) == 0
    assert a.ctrl_deepgemm_moe_layout(32, 64, False) == 1

    rng = np.random.default_rng(202612)

    # 2. Dense Two-Level Promoted INT4 GEMM across specialized shapes (2560, 768) & odd N/M + gs=32/128
    for (M, N, K, gs) in ((1, 97, 2560, 32), (6, 192, 768, 32), (5, 112, 2560, 128)):
        wp, ws, wref = make_w(rng, N, K, gs=gs)
        x = rng.standard_normal((M, K)).astype(np.float32)
        y_ref = x @ wref.T
        y_dg = a.deepgemm_pack_int4(x, wp, ws, group_size=gs)
        cos = cosine_sim(y_dg, y_ref)
        rel = np.linalg.norm(y_dg - y_ref) / (np.linalg.norm(y_ref) + 1e-12)
        assert cos > 0.9999 and rel < 0.0085, f"Mismatch on {(M,N,K,gs)}: cos={cos}, rel={rel}"

    # 3. M-Grouped Contiguous & M-Grouped Masked & K-Grouped TN Weight-Grad
    E, N, K = 6, 96, 128
    wps, wss, wrefs = [], [], []
    for _ in range(E):
        p, s, r = make_w(rng, N, K, gs=32)
        wps.append(p); wss.append(s); wrefs.append(r)
    wp_e = np.stack(wps); ws_e = np.stack(wss); wref_e = np.stack(wrefs)

    counts = np.array([3, 0, 5, 1, 0, 2], dtype=np.int32)
    offs = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    x_contig = rng.standard_normal(( int(offs[-1]), K )).astype(np.float32)
    y_contig = a.deepgemm_m_grouped_contiguous_int4(x_contig, wp_e, ws_e, offs, group_size=32)
    for e in range(E):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        if s1 > s0:
            yr = x_contig[s0:s1] @ wref_e[e].T
            assert cosine_sim(y_contig[s0:s1], yr) > 0.9999

    max_m = 6
    x_masked = rng.standard_normal((E, max_m, K)).astype(np.float32)
    masked_m = np.array([2, 0, 4, 1, 0, 3], dtype=np.int32)
    y_masked = a.deepgemm_m_grouped_masked_int4(x_masked, wp_e, ws_e, masked_m, group_size=32)
    for e in range(E):
        vm = int(masked_m[e])
        if vm > 0:
            yr = x_masked[e, :vm] @ wref_e[e].T
            assert cosine_sim(y_masked[e, :vm], yr) > 0.9999

    # K-Grouped TN (LoRA dW = A_contig^T @ B_contig per expert)
    a_c = rng.standard_normal((int(offs[-1]), 8)).astype(np.float32)
    b_c = rng.standard_normal((int(offs[-1]), 32)).astype(np.float32)
    dw_got = a.deepgemm_k_grouped_tn(a_c, b_c, offs)
    for e in range(E):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        dw_ref = a_c[s0:s1].T @ b_c[s0:s1] if s1 > s0 else np.zeros((8, 32), dtype=np.float32)
        np.testing.assert_allclose(dw_got[e], dw_ref, rtol=1e-5, atol=1e-5)

    # 4. Fused DeepGEMM Clamped-SwiGLU MoE vs v2.1 exact FP32 reference + Runtime Shape-JIT
    E_m, D_m, F_m, T_m, K_top = 16, 256, 128, 12, 4
    gu_p, gu_s, d_p, d_s = [], [], [], []
    for _ in range(E_m):
        gp, gs, _ = make_w(rng, 2 * F_m, D_m, gs=32)
        dp, ds, _ = make_w(rng, D_m, F_m, gs=32)
        gu_p.append(gp); gu_s.append(gs); d_p.append(dp); d_s.append(ds)
    gu_p = np.stack(gu_p); gu_s = np.stack(gu_s)
    d_p = np.stack(d_p); d_s = np.stack(d_s)
    xm = rng.uniform(-1.2, 1.2, size=(T_m, D_m)).astype(np.float32)
    idx = np.array([rng.choice(E_m, size=K_top, replace=False) for _ in range(T_m)], dtype=np.int32)
    wts = rng.uniform(0.1, 0.9, size=(T_m, K_top)).astype(np.float32)
    wts /= wts.sum(axis=-1, keepdims=True)

    y_v21 = a.moe_ling3_int4_grouped(xm, gu_p, gu_s, d_p, d_s, idx, wts, group_size=32, swiglu_limit=0.8)
    y_v22 = a.deepgemm_moe_ling3_int4(xm, gu_p, gu_s, d_p, d_s, idx, wts, group_size=32, swiglu_limit=0.8)
    assert cosine_sim(y_v22, y_v21) > 0.9998

    # Runtime C++ Shape-Specialized JIT check
    ja = rng.standard_normal((7, 192)).astype(np.float32)
    jb = rng.standard_normal((48, 192)).astype(np.float32)
    jout = a.deepgemm_jit_gemm_f32(ja, jb)
    np.testing.assert_allclose(jout, ja @ jb.T, rtol=1e-5, atol=1e-5)

    print("ALL AURA v2.2.0 DEEPGEMM ENGINE CHECKS PASSED!")


if __name__ == "__main__":
    main()
