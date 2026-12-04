#!/usr/bin/env python3
"""End-to-end verification for AURA v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & Streaming LoRA."""
from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def pack_int4_numpy(q_int8: np.ndarray) -> np.ndarray:
    assert q_int8.shape[-1] % 8 == 0
    u = ((q_int8.astype(np.uint32) + 8) & 0xF).reshape(*q_int8.shape[:-1], q_int8.shape[-1] // 8, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4)
    words = np.sum(u << shifts, axis=-1, dtype=np.uint32)
    return words.view(np.int32)


def make_quant_weight(rng: np.random.Generator, rows: int, cols: int, group_size: int = 32):
    q = rng.integers(-8, 8, size=(rows, cols), dtype=np.int8)
    scales_f = rng.uniform(0.01, 0.08, size=(rows, cols // group_size)).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(scales_f)
    scales_bf16_f = bf16_u16_to_f32(scales_u16)
    packed = pack_int4_numpy(q)
    w_ref = (q.astype(np.float32).reshape(rows, cols // group_size, group_size) * scales_bf16_f[..., None]).reshape(rows, cols)
    return packed, scales_u16, w_ref


def ref_grouped_moe(x, w_gu, w_d, idx, wts, limit=None):
    T, D = x.shape
    inter = w_gu.shape[1] // 2
    out = np.zeros((T, D), dtype=np.float32)
    for t in range(T):
        for s in range(idx.shape[1]):
            e = int(idx[t, s])
            wt = float(wts[t, s])
            gu = x[t] @ w_gu[e].T
            g, u = gu[:inter], gu[inter:]
            a = g / (1.0 + np.exp(-g))
            if limit is not None and limit > 0:
                a = np.minimum(a, limit)
                u = np.clip(u, -limit, limit)
            act = a * u
            out[t] += wt * (act @ w_d[e].T)
    return out


def main() -> None:
    a = Aura()
    assert a.ctrl_available(), "libaura_ctrl.so must be loaded"
    assert a.ctrl_version().endswith("-init.ae") and a.ctrl_version() >= "2.1.0-init.ae", f"Expected 2.1.0-init.ae, got {a.ctrl_version()}"

    # 1. init.ae v2.1.0 control-plane checks
    assert a.ctrl_ling3_prefer_host_moe(1, 1433, 16.0, 8) is True
    assert a.ctrl_ling3_prefer_host_moe(4096, 1433, 32.0, 2) is False
    chunk_tok = a.ctrl_lora_stream_chunk_tokens(8192, 4096, 2048)
    assert 128 <= chunk_tok <= 4096 and (chunk_tok % 64 == 0)

    rng = np.random.default_rng(2026)

    # 2. Dequant & Forward/Transposed GEMM across group_size=32 and 128 + multi-ISA parity
    for gs in (32, 128):
        wp, ws, w_ref = make_quant_weight(rng, 48, 256, group_size=gs)
        w_deq = a.dequant_pack_int4_bf16(wp, ws, group_size=gs)
        np.testing.assert_allclose(w_deq, w_ref, rtol=1e-6, atol=1e-6)

        for M in (1, 7):
            x = rng.standard_normal((M, 256)).astype(np.float32)
            y_ref = x @ w_ref.T
            y_got = a.gemm_pack_int4_bf16(x, wp, ws, group_size=gs, trans_w=False)
            np.testing.assert_allclose(y_got, y_ref, rtol=1e-5, atol=1e-5)

            dy = rng.standard_normal((M, 48)).astype(np.float32)
            dx_ref = dy @ w_ref
            dx_got = a.gemm_pack_int4_bf16(dy, wp, ws, group_size=gs, trans_w=True)
            np.testing.assert_allclose(dx_got, dx_ref, rtol=1e-5, atol=1e-5)

    # Check ISA fallback consistency (Scalar=1, AVX2=4 if supported, native)
    orig_isa = a.info()["isa"]
    try:
        wp, ws, w_ref = make_quant_weight(rng, 32, 128, group_size=32)
        x = rng.standard_normal((5, 128)).astype(np.float32)
        for isa_id in (0, 4, orig_isa):
            a.select_isa(isa_id)
            y_isa = a.gemm_pack_int4_bf16(x, wp, ws, group_size=32, trans_w=False)
            np.testing.assert_allclose(y_isa, x @ w_ref.T, rtol=1e-5, atol=1e-5)
    finally:
        a.select_isa(orig_isa)

    # 3. Grouped MoE Forward + Clamped SwiGLU + Exact Backward (dx & dwts finite-difference check)
    E, D, F, T, K = 12, 64, 96, 9, 3
    gu_q_list, gu_s_list, gu_ref_list = [], [], []
    d_q_list, d_s_list, d_ref_list = [], [], []
    for _ in range(E):
        gq, gs, gref = make_quant_weight(rng, 2 * F, D, group_size=32)
        dq, ds, dref = make_quant_weight(rng, D, F, group_size=32)
        gu_q_list.append(gq); gu_s_list.append(gs); gu_ref_list.append(gref)
        d_q_list.append(dq); d_s_list.append(ds); d_ref_list.append(dref)
    gu_q = np.stack(gu_q_list)
    gu_s = np.stack(gu_s_list)
    w_gu = np.stack(gu_ref_list)
    d_q = np.stack(d_q_list)
    d_s = np.stack(d_s_list)
    w_d = np.stack(d_ref_list)

    x = rng.uniform(-1.5, 1.5, size=(T, D)).astype(np.float32)
    idx = np.array([rng.choice(E, size=K, replace=False) for _ in range(T)], dtype=np.int32)
    wts = rng.uniform(0.1, 0.9, size=(T, K)).astype(np.float32)
    wts /= wts.sum(axis=-1, keepdims=True)

    for lim in (None, 0.35):
        y_ref = ref_grouped_moe(x, w_gu, w_d, idx, wts, limit=lim)
        y_got = a.moe_ling3_int4_grouped(x, gu_q, gu_s, d_q, d_s, idx, wts, group_size=32, swiglu_limit=lim)
        np.testing.assert_allclose(y_got, y_ref, rtol=1e-5, atol=1e-5)

    # Finite-difference gradient verification on clamped SwiGLU (avoid exact clamp kink points)
    lim_bwd = 1.25
    d_out = rng.standard_normal((T, D)).astype(np.float32)
    dx_got, dwts_got = a.moe_ling3_int4_bwd_dx(
        x, d_out, gu_q, gu_s, d_q, d_s, idx, wts, group_size=32, swiglu_limit=lim_bwd, need_dwts=True
    )
    eps = 1e-3
    # Spot-check 16 coordinates of dx and all coordinates of dwts
    for r in range(3):
        for c in range(5):
            xp = x.copy(); xp[r, c] += eps
            xm = x.copy(); xm[r, c] -= eps
            lp = float(np.sum(ref_grouped_moe(xp, w_gu, w_d, idx, wts, limit=lim_bwd) * d_out))
            lm = float(np.sum(ref_grouped_moe(xm, w_gu, w_d, idx, wts, limit=lim_bwd) * d_out))
            fd = (lp - lm) / (2.0 * eps)
            assert abs(dx_got[r, c] - fd) < 2e-3 * max(1.0, abs(fd)), f"dx mismatch at ({r},{c}): {dx_got[r,c]} vs {fd}"

    for r in range(T):
        for s in range(K):
            wp_w = wts.copy(); wp_w[r, s] += eps
            wm_w = wts.copy(); wm_w[r, s] -= eps
            lp = float(np.sum(ref_grouped_moe(x, w_gu, w_d, idx, wp_w, limit=lim_bwd) * d_out))
            lm = float(np.sum(ref_grouped_moe(x, w_gu, w_d, idx, wm_w, limit=lim_bwd) * d_out))
            fd_w = (lp - lm) / (2.0 * eps)
            assert abs(dwts_got[r, s] - fd_w) < 1e-3 * max(1.0, abs(fd_w)), f"dwts mismatch: {dwts_got[r,s]} vs {fd_w}"

    # 4. Fused AVX-512 Host AdamW multi-step verification (count > 16384 to exercise OpenMP + AVX-512)
    n_el = 40960
    p = rng.standard_normal(n_el).astype(np.float32)
    m = np.zeros(n_el, dtype=np.float32)
    v = np.zeros(n_el, dtype=np.float32)
    p_ref, m_ref, v_ref = p.copy(), m.copy(), v.copy()
    lr, b1, b2, eps_opt, wd, gscale = 3e-3, 0.9, 0.999, 1e-8, 0.02, 0.5
    for step in range(1, 5):
        g = rng.standard_normal(n_el).astype(np.float32)
        a.opt_adamw_step(p, g, m, v, lr=lr, beta1=b1, beta2=b2, eps=eps_opt, weight_decay=wd, step=step, grad_scale=gscale)
        gs = g * gscale
        m_ref = b1 * m_ref + (1.0 - b1) * gs
        v_ref = b2 * v_ref + (1.0 - b2) * (gs * gs)
        c1 = 1.0 - (b1 ** step)
        c2 = 1.0 - (b2 ** step)
        p_ref = p_ref * (1.0 - lr * wd) - lr * (m_ref / c1) / (np.sqrt(v_ref / c2) + eps_opt)
    np.testing.assert_allclose(p, p_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(m, m_ref, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(v, v_ref, rtol=1e-5, atol=1e-6)

    print("ALL AURA v2.1.0 LING-3.0 / MIMICAT V1 INT4 MOE & STREAMING LORA CHECKS PASSED!")


if __name__ == "__main__":
    main()
