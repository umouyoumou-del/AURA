"""Quantitative verification for AURA v1.6.0 Ultra + init.ae 1.6.0 orchestration."""
import math
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from aura import Aura

BN254_P = 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47
BN254_R = 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001


def u256_to_limbs(x: int) -> list[int]:
    x %= BN254_R
    return [(x >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for i in range(4)]


def limbs_to_u256(arr) -> int:
    return sum(int(arr[i]) << (64 * i) for i in range(4))


def bn254_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % BN254_P == 0:
            return None
        lam = (3 * x1 * x1) * pow(2 * y1, BN254_P - 2, BN254_P) % BN254_P
    else:
        lam = (y2 - y1) * pow(x2 - x1, BN254_P - 2, BN254_P) % BN254_P
    x3 = (lam * lam - x1 - x2) % BN254_P
    y3 = (lam * (x1 - x3) - y1) % BN254_P
    return (x3, y3)


def bn254_mul(pt, k: int):
    k %= BN254_R
    res = None
    cur = pt
    while k > 0:
        if k & 1:
            res = bn254_add(res, cur)
        cur = bn254_add(cur, cur)
        k >>= 1
    return res


def main():
    a = Aura()
    assert a.ctrl_version().endswith("-init.ae"), f"Unexpected ctrl_version: {a.ctrl_version()}"
    a.ctrl_reset_stats()

    # 1. ADMM QP (Box + Simplex)
    P = np.diag([2.0, 4.0, 6.0, 8.0])
    q = np.array([-1.0, -2.0, -3.0, -4.0])
    x_qp, obj_qp, it_qp = a.opt_qp_admm(P, q, lb=np.zeros(4), ub=np.full(4, 0.5), use_sum_eq=True, eq_sum=1.0)
    assert abs(np.sum(x_qp) - 1.0) < 1e-7 and np.all(x_qp >= -1e-7) and np.all(x_qp <= 0.5 + 1e-7)
    # Analytical KKT: min sum_i (i+1) x_i^2 - (i+1) x_i s.t. sum x_i = 1 -> 2(i+1) x_i - (i+1) = lam
    # Unconstrained x_i = 0.5 + lam/(2(i+1)) => sum x_i = 2 + lam/2*(1 + 1/2 + 1/3 + 1/4) = 1 => lam = -2/(25/12) = -24/25
    # x_i = 0.5 - 12/(25*(i+1)) = [0.02, 0.26, 0.34, 0.38] (all strictly inside [0, 0.5]!)
    x_exact = np.array([0.02, 0.26, 0.34, 0.38])
    qp_err = float(np.max(np.abs(x_qp - x_exact)))
    assert qp_err < 1e-6, f"QP err too large: {qp_err}"
    print(f"[1] ADMM Simplex+Box QP: max_err={qp_err:.2e}, iters={it_qp} (init.ae rho)")

    # 2. Natural Cubic Spline (sin on [0, pi] satisfies natural BC y''(0)=y''(pi)=0)
    xs = np.linspace(0.0, math.pi, 33)
    ys = np.sin(xs)
    xq = np.linspace(0.05, math.pi - 0.05, 1000)
    yq, dyq = a.sci_interp_cubic_spline(xs, ys, xq, return_deriv=True)
    sp_err = float(np.max(np.abs(yq - np.sin(xq))))
    dsp_err = float(np.max(np.abs(dyq - np.cos(xq))))
    assert sp_err < 1e-5 and dsp_err < 1e-4, f"Spline err: y={sp_err}, dy={dsp_err}" 
    print(f"[2] Cubic Spline (1000 evals): y_err={sp_err:.2e}, dy_err={dsp_err:.2e}")

    # 3. Black-Scholes Implied Volatility Batch (10,000 options)
    rng = np.random.default_rng(16)
    N_opt = 10000
    S = np.full(N_opt, 100.0)
    K = rng.uniform(75.0, 125.0, N_opt)
    r = np.full(N_opt, 0.04)
    q_div = np.full(N_opt, 0.01)
    T = rng.uniform(0.15, 2.0, N_opt)
    true_sig = rng.uniform(0.10, 0.65, N_opt)
    is_call = rng.integers(0, 2, N_opt, dtype=np.int32)
    prices = np.array([a.fin_bs_exact(S[i], K[i], r[i], q_div[i], true_sig[i], T[i], bool(is_call[i]))["price"] for i in range(N_opt)])
    t0 = time.perf_counter()
    iv = a.fin_implied_vol_batch(S, K, r, q_div, T, prices, is_call)
    dt_iv = (time.perf_counter() - t0) * 1000.0
    iv_err = float(np.max(np.abs(iv - true_sig)))
    assert iv_err < 1e-8, f"IV max err={iv_err}"
    print(f"[3] Implied Vol (10k options): max_err={iv_err:.2e} in {dt_iv:.2f} ms ({N_opt/(dt_iv/1000)/1e6:.2f}M opts/s)")

    # 4. Markowitz Efficient Frontier
    mu = np.array([0.05, 0.08, 0.11, 0.14, 0.18, 0.04])
    A_c = rng.normal(0, 0.06, (6, 6))
    cov = A_c @ A_c.T + np.diag([0.01, 0.02, 0.03, 0.05, 0.08, 0.005])
    gammas = np.array([1.0, 3.0, 8.0, 20.0, 60.0])
    w_f, ret_f, vol_f, shp_f = a.fin_markowitz_frontier(mu, cov, gammas, w_min=0.0, w_max=0.45, rf=0.02)
    assert np.allclose(w_f.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(w_f >= -1e-6) and np.all(w_f <= 0.45 + 1e-6)
    assert vol_f[0] >= vol_f[-1] - 1e-6 and ret_f[0] >= ret_f[-1] - 1e-6
    print(f"[4] Markowitz Frontier (6 assets, 5 pts): ret=[{ret_f[-1]:.3f}..{ret_f[0]:.3f}], max Sharpe={shp_f.max():.3f}")

    # 5. Product Quantization (PQ-M x K) + ADC (4096x64, 16x compression -> M=16 subspaces, 4D each)
    n_db, dim = 4096, 64
    db = rng.standard_normal((n_db, dim)).astype(np.float32)
    qs = db[:32] + rng.standard_normal((32, dim)).astype(np.float32) * 0.05
    t0 = time.perf_counter()
    pq_ids, _ = a.vec_pq_build_search(db, qs, k=10, ks=64, target_compression=16.0)
    dt_pq = (time.perf_counter() - t0) * 1000.0
    r1_in_10 = np.mean([i in pq_ids[i] for i in range(len(qs))])
    assert r1_in_10 >= 0.90, f"PQ R@10 (true NN in top-10) too low: {r1_in_10}"
    print(f"[5] Vector PQ-ADC (4096x64, 16x compression): Recall1@10={r1_in_10*100:.1f}% in {dt_pq:.2f} ms")

    # 6. zkSNARK KZG Commitment & Opening Proof on BN254 G1 (algebraic check)
    deg = 15
    tau = 0x123456789ABCDEF123456789ABCDEF % BN254_R
    G = (1, 2)
    srs_x = np.zeros((deg + 1, 4), dtype=np.uint64)
    srs_y = np.zeros((deg + 1, 4), dtype=np.uint64)
    pw = 1
    for i in range(deg + 1):
        pt = bn254_mul(G, pw)
        srs_x[i] = u256_to_limbs(pt[0])
        srs_y[i] = u256_to_limbs(pt[1])
        pw = (pw * tau) % BN254_R
    coeffs_int = [int(rng.integers(1, 10**9)) for _ in range(deg + 1)]
    coeffs = np.array([u256_to_limbs(c) for c in coeffs_int], dtype=np.uint64)
    z_int = 7777777
    z_limbs = np.array(u256_to_limbs(z_int), dtype=np.uint64)

    cx, cy, cinf = a.zk_kzg_commit_bn254(srs_x, srs_y, coeffs)
    ev, px, py, pinf = a.zk_kzg_open_bn254(srs_x, srs_y, coeffs, z_limbs)
    assert not cinf and not pinf
    # Verify f(z) mod r
    ev_py = 0
    for c in reversed(coeffs_int):
        ev_py = (ev_py * z_int + c) % BN254_R
    assert limbs_to_u256(ev) == ev_py, "KZG evaluation mismatch!"
    # Algebraic pairing-equivalent check: C == f(z)*G + (tau - z)*pi
    C_pt = (limbs_to_u256(cx), limbs_to_u256(cy))
    pi_pt = (limbs_to_u256(px), limbs_to_u256(py))
    rhs = bn254_add(bn254_mul(G, ev_py), bn254_mul(pi_pt, (tau - z_int) % BN254_R))
    assert C_pt == rhs, "KZG algebraic opening verification FAILED!"
    print(f"[6] zkSNARK BN254 KZG Commit+Open (deg={deg}): 100% bit-exact algebraic verification!")

    # 7. BLAKE3 Batch Hash (Official Test Vectors)
    v_empty = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    v_abc = "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    # Multi-chunk (2048 bytes of 0..250 repeating pattern, official BLAKE3 test vector for len=2048)
    b2048 = bytes([i % 251 for i in range(2048)])
    v_2048 = "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"
    digs = a.crypto_blake3_batch([b"", b"abc", b2048])
    h0, h1, h2 = [bytes(d).hex() for d in digs]
    assert h0 == v_empty, f"BLAKE3('') mismatch: {h0}"
    assert h1 == v_abc, f"BLAKE3('abc') mismatch: {h1}"
    assert h2 == v_2048, f"BLAKE3(2048B) mismatch: {h2}"
    # Throughput benchmark
    msgs = [f"aura-ultra-block-{i}".encode() * 4 for i in range(4096)]
    t0 = time.perf_counter()
    a.crypto_blake3_batch(msgs)
    dt_b3 = (time.perf_counter() - t0) * 1000.0
    print(f"[7] BLAKE3 Batch (4096 msgs + 2048B multi-chunk): 100% bit-exact in {dt_b3:.2f} ms")

    # 8. Pyramidal Lucas-Kanade Optical Flow
    H, W = 64, 64
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    def synth(x, y):
        return (np.sin(x * 0.25) * np.cos(y * 0.22) + 0.5 * np.sin((x + y) * 0.18)).astype(np.float32)
    dx_true, dy_true = 3.0, -2.0
    i0 = synth(xx, yy)
    i1 = synth(xx - dx_true, yy - dy_true)
    u, v = a.vid_optical_flow_lk(i0, i1, win_r=4, n_iters=8, max_disp=6.0)
    u_err = float(np.mean(np.abs(u[12:-12, 12:-12] - dx_true)))
    v_err = float(np.mean(np.abs(v[12:-12, 12:-12] - dy_true)))
    assert u_err < 0.15 and v_err < 0.15, f"LK flow error too large: u={u_err}, v={v_err}"
    print(f"[8] Pyramidal LK Optical Flow (dx=3, dy=-2): MAE=({u_err:.3f}, {v_err:.3f}) px")

    # 9. 5G NR DMRS Pilot-Aided LS/MMSE Channel Estimation
    n_sym, n_sc = 14, 128
    pilot_step = a.ctrl_phy5g_pilot_spacing(300.0, 30.0)
    sc_idx = np.arange(n_sc)
    h_true = (0.8 * np.exp(-1j * 2 * np.pi * sc_idx * 0.015) + 0.4 * np.exp(-1j * 2 * np.pi * sc_idx * 0.04))[None, :]
    h_true = np.repeat(h_true, n_sym, axis=0)
    tx_syms = (rng.choice([-1.0, 1.0], (n_sym, n_sc)) + 1j * rng.choice([-1.0, 1.0], (n_sym, n_sc))) / math.sqrt(2.0)
    noise_var = 0.02
    noise = (rng.standard_normal((n_sym, n_sc)) + 1j * rng.standard_normal((n_sym, n_sc))) * math.sqrt(noise_var / 2.0)
    rx = h_true * tx_syms + noise
    p_idx = list(range(0, n_sc, pilot_step))
    if p_idx[-1] != n_sc - 1:
        p_idx.append(n_sc - 1)
    pilot_tx = tx_syms[:, p_idx]
    h_est, eq = a.phy5g_channel_est_ls_mmse(rx, pilot_tx, noise_var=noise_var)
    nmse_db = 10.0 * math.log10(np.mean(np.abs(h_est - h_true) ** 2) / np.mean(np.abs(h_true) ** 2))
    ber = np.mean((np.sign(eq.real) != np.sign(tx_syms.real)) | (np.sign(eq.imag) != np.sign(tx_syms.imag)))
    assert nmse_db < -16.0 and ber < 0.01, f"5G channel est failed: NMSE={nmse_db:.2f} dB, BER={ber}"
    print(f"[9] 5G NR DMRS Channel Est + 1-tap MMSE (step={pilot_step}): NMSE={nmse_db:.2f} dB, BER={ber:.4f}")

    # 10. Linearized Receding-Horizon 2D MPC Trajectory Tracking
    dt = 0.1
    T_sim = 50
    ref_xyth = np.zeros((T_sim + 25, 3))
    ref_vw = np.zeros((T_sim + 25, 2))
    v_ref, w_ref = 2.0, 0.15
    for k in range(len(ref_xyth)):
        ref_vw[k] = [v_ref, w_ref]
        if k > 0:
            th = ref_xyth[k - 1, 2]
            ref_xyth[k, 0] = ref_xyth[k - 1, 0] + v_ref * math.cos(th) * dt
            ref_xyth[k, 1] = ref_xyth[k - 1, 1] + v_ref * math.sin(th) * dt
            ref_xyth[k, 2] = th + w_ref * dt
    state = np.array([0.0, 0.8, 0.3], dtype=np.float64)
    init_err = float(np.hypot(state[0] - ref_xyth[0, 0], state[1] - ref_xyth[0, 1]))
    for k in range(T_sim):
        v_seq, w_seq = a.rob_mpc_2d_track(state, ref_xyth[k:k+20], ref_vw[k:k+20], dt=dt, v_min=0.0, v_max=3.5, w_min=-1.5, w_max=1.5)
        vc, wc = float(v_seq[0]), float(w_seq[0])
        assert 0.0 - 1e-6 <= vc <= 3.5 + 1e-6 and -1.5 - 1e-6 <= wc <= 1.5 + 1e-6
        state[0] += vc * math.cos(state[2]) * dt
        state[1] += vc * math.sin(state[2]) * dt
        state[2] += wc * dt
    final_err = float(np.hypot(state[0] - ref_xyth[T_sim, 0], state[1] - ref_xyth[T_sim, 1]))
    assert final_err < 0.05, f"MPC did not converge: final_err={final_err}"
    print(f"[10] 2D Receding-Horizon MPC: tracking error {init_err:.2f} m -> {final_err:.4f} m (bounds respected)")

    # Verify all 6 new init.ae 1.6.0 control-plane functions were invoked automatically!
    st = a.ctrl_stats()
    for fn in ["qp_admm_rho", "fin_iv_init_guess", "vec_pq_subspaces", "zk_msm_window_bits",
               "vid_of_pyramid_levels", "phy5g_pilot_spacing", "rob_mpc_horizon"]:
        assert st.get(fn, 0) >= 1, f"Missing automatic init.ae call: {fn}"
    print(f"ALL AURA v1.6.0 ULTRA VERIFICATION CHECKS PASSED! (init.ae calls: {st})")


if __name__ == "__main__":
    main()
