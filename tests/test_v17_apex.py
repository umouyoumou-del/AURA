"""Quantitative verification for AURA v1.7.0 Apex + init.ae 1.7.0 orchestration."""
import math
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from aura import Aura


def main():
    a = Aura()
    assert a.ctrl_version().endswith("-init.ae"), f"Unexpected ctrl_version: {a.ctrl_version()}"
    a.ctrl_reset_stats()
    rng = np.random.default_rng(17)

    # 1. FlashAttention-2 (GQA H=8, H_kv=2, Causal Mask) vs exact FP64 NumPy reference
    B, H, H_kv, S, D = 2, 8, 2, 96, 64
    Q = rng.standard_normal((B, H, S, D)).astype(np.float32) * 0.5
    K = rng.standard_normal((B, H_kv, S, D)).astype(np.float32) * 0.5
    V = rng.standard_normal((B, H_kv, S, D)).astype(np.float32) * 0.5
    t0 = time.perf_counter()
    O = a.llm_flash_attn(Q, K, V, is_causal=True)
    dt_fa = (time.perf_counter() - t0) * 1000.0
    # Reference
    K_rep = np.repeat(K, H // H_kv, axis=1).astype(np.float64)
    V_rep = np.repeat(V, H // H_kv, axis=1).astype(np.float64)
    scores = np.einsum("bhsd,bhtd->bhst", Q.astype(np.float64), K_rep) / math.sqrt(D)
    mask = np.triu(np.ones((S, S), dtype=bool), k=1)
    scores[:, :, mask] = -1e30
    scores -= np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    O_ref = np.einsum("bhst,bhtd->bhsd", probs, V_rep)
    fa_err = float(np.max(np.abs(O - O_ref)))
    assert fa_err < 1e-5, f"FlashAttention-2 err={fa_err}"
    print(f"[1] FlashAttention-2 GQA Causal (2x8x96x64): max_err={fa_err:.2e} in {dt_fa:.2f} ms")

    # 2. RoPE (norm preservation + relative position dot-product invariance)
    X = rng.standard_normal((1, 16, 4, 64)).astype(np.float32)
    Xr = a.llm_rope_apply(X, pos_offset=0, theta_base=500000.0)
    norm_err = float(np.max(np.abs(np.linalg.norm(Xr, axis=-1) - np.linalg.norm(X, axis=-1))))
    # Relative invariance: <RoPE(u, 3), RoPE(v, 7)> == <RoPE(u, 10), RoPE(v, 14)>
    u = rng.standard_normal((1, 1, 1, 64)).astype(np.float32)
    v = rng.standard_normal((1, 1, 1, 64)).astype(np.float32)
    d1 = float(np.sum(a.llm_rope_apply(u, 3) * a.llm_rope_apply(v, 7)))
    d2 = float(np.sum(a.llm_rope_apply(u, 10) * a.llm_rope_apply(v, 14)))
    assert norm_err < 1e-5 and abs(d1 - d2) < 1e-4
    print(f"[2] RoPE (Llama-3 theta=500k): norm_err={norm_err:.2e}, rel_pos_err={abs(d1-d2):.2e}")

    # 3. PCA via native SVD
    Z_true = rng.standard_normal((120, 3)) * np.array([10.0, 4.0, 1.5])
    W_proj = rng.standard_normal((3, 12))
    X_pca = Z_true @ W_proj + rng.standard_normal((120, 12)) * 0.01
    mean, comps, evr, proj = a.sci_pca_svd(X_pca, n_components=3)
    orth_err = float(np.max(np.abs(comps @ comps.T - np.eye(3))))
    assert evr.sum() > 0.999 and orth_err < 1e-12
    print(f"[3] PCA-SVD (120x12 -> 3): top-3 EVR={evr.sum()*100:.3f}%, orth_err={orth_err:.2e}")

    # 4. SABR Volatility Smile (ATM continuity + negative rho skew)
    F = np.full(11, 0.04)
    K_s = np.linspace(0.02, 0.06, 11)
    T_s = np.full(11, 2.0)
    vols = a.fin_sabr_vol_batch(F, K_s, T_s, alpha=0.04, beta=0.5, rho=-0.4, nu=0.5)
    assert np.all(vols > 0.0) and vols[0] > vols[5] > vols[-1]  # negative skew
    # Check smooth continuity across ATM
    v_atm = a.fin_sabr_vol_batch([0.04, 0.04], [0.04, 0.04 + 1e-6], [2.0, 2.0], 0.04, 0.5, -0.4, 0.5)
    assert abs(v_atm[0] - v_atm[1]) < 1e-5
    print(f"[4] Hagan SABR Smile: K=2% vol={vols[0]:.4f}, ATM={vols[5]:.4f}, K=6% vol={vols[-1]:.4f}")

    # 5. Bond YTM, Modified Duration & Convexity (5,000 bonds)
    Nb = 5000
    face = np.full(Nb, 100.0)
    c_rate = rng.uniform(0.02, 0.08, Nb)
    freq = np.full(Nb, 2, dtype=np.int32)
    nper = rng.integers(4, 40, Nb, dtype=np.int32)
    true_y = rng.uniform(0.01, 0.10, Nb)
    # Exact bond price
    prices = np.zeros(Nb)
    for i in range(Nb):
        r = true_y[i] / freq[i]
        c = face[i] * c_rate[i] / freq[i]
        ks = np.arange(1, nper[i] + 1)
        prices[i] = np.sum(c / ((1.0 + r) ** ks)) + face[i] / ((1.0 + r) ** nper[i])
    t0 = time.perf_counter()
    ytm, mdur, conv = a.fin_bond_ytm_batch(face, c_rate, freq, nper, prices)
    dt_b = (time.perf_counter() - t0) * 1000.0
    ytm_err = float(np.max(np.abs(ytm - true_y)))
    assert ytm_err < 1e-10 and np.all(mdur > 0) and np.all(conv > 0)
    print(f"[5] Bond YTM/Dur/Conv (5k bonds): max_ytm_err={ytm_err:.2e} in {dt_b:.2f} ms")

    # 6. Brandes Exact Betweenness Centrality (Star graph K_{1,5})
    # Node 0 connected to 1..5 -> normalized BC(0) = 1.0, BC(1..5) = 0.0
    ip = np.array([0, 5, 6, 7, 8, 9, 10], dtype=np.int32)
    ix = np.array([1, 2, 3, 4, 5, 0, 0, 0, 0, 0], dtype=np.int32)
    bc = a.graph_betweenness_brandes(6, ip, ix, normalized=True, directed=False)
    assert abs(bc[0] - 1.0) < 1e-12 and np.max(np.abs(bc[1:])) < 1e-12
    print(f"[6] Brandes Betweenness (Star K_1,5): center={bc[0]:.6f}, leaves={bc[1]:.6f}")

    # 7. Goldilocks Poseidon ZK Hash (avalanche + throughput)
    N_pos = 4096
    L_in = rng.integers(0, 1 << 60, size=(N_pos, 4), dtype=np.uint64)
    R_in = rng.integers(0, 1 << 60, size=(N_pos, 4), dtype=np.uint64)
    t0 = time.perf_counter()
    H1 = a.zk_poseidon_hash_goldilocks(L_in, R_in)
    dt_p = (time.perf_counter() - t0) * 1000.0
    L_flip = L_in.copy()
    L_flip[0, 0] ^= np.uint64(1)
    H2 = a.zk_poseidon_hash_goldilocks(L_flip[:1], R_in[:1])
    diff_bits = sum(bin(int(H1[0, j] ^ H2[0, j])).count("1") for j in range(4))
    assert 90 <= diff_bits <= 166, f"Poor Poseidon avalanche: {diff_bits}/256 bits"
    print(f"[7] Goldilocks Poseidon 2-to-1 (4096 pairs): {dt_p:.2f} ms ({N_pos/(dt_p/1000):,.0f} hashes/s), avalanche={diff_bits}/256 bits")

    # 8. RFC 4231 HMAC-SHA256 Official Test Vectors
    # TC1: key = 0x0b * 20, data = "Hi There"
    m1 = bytes(a.crypto_hmac_sha256_batch(b"\x0b" * 20, [b"Hi There"])[0]).hex()
    assert m1 == "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
    # TC2: key = "Jefe", data = "what do ya want for nothing?"
    m2 = bytes(a.crypto_hmac_sha256_batch(b"Jefe", [b"what do ya want for nothing?"])[0]).hex()
    assert m2 == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    # TC6: long key (>64B: 0xaa * 131), data = "Test Using Larger Than Block-Size Key - Hash Key First"
    m6 = bytes(a.crypto_hmac_sha256_batch(b"\xaa" * 131, [b"Test Using Larger Than Block-Size Key - Hash Key First"])[0]).hex()
    assert m6 == "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
    print("[8] RFC 4231 HMAC-SHA256 (TC1, TC2, TC6 >64B key): 100% bit-exact!")

    # 9. 5-Stage Canny Edge Detector
    sq = np.zeros((64, 64), dtype=np.float32)
    sq[16:48, 16:48] = 1.0
    edges = a.vid_canny_edges(sq)
    n_edges = int(np.sum(edges > 0))
    interior_edges = int(np.sum(edges[20:44, 20:44] > 0))
    assert 100 <= n_edges <= 400 and interior_edges == 0
    print(f"[9] Canny Edge Detector (64x64 square): perimeter_px={n_edges}, interior_false={interior_edges}")

    # 10. RFC 2698 QoS trTCM Token Bucket Policer
    # CIR=8000 bps (1000 B/s), CBS=2000 B; PIR=16000 bps (2000 B/s), PBS=4000 B
    # 5 back-to-back 1000B packets at t=0 -> pkt0,1 Green; pkt2,3 Yellow; pkt4 Red!
    ts = np.zeros(5, dtype=np.float64)
    pb = np.full(5, 1000, dtype=np.int32)
    cols = a.net_token_bucket_police(ts, pb, 8000.0, 2000.0, 16000.0, 4000.0)
    assert list(cols) == [0, 0, 1, 1, 2], f"Unexpected trTCM colors: {list(cols)}"
    print(f"[10] RFC 2698 QoS trTCM Policer: colors={list(cols)} (Green/Yellow/Red exact)")

    # 11. 2D Unscented Kalman Filter (UKF) on Curved Trajectory
    dt = 0.1
    T_ukf = 150
    true_st = np.zeros((T_ukf, 4))
    st = np.array([0.0, 0.0, 0.0, 3.0])
    accel = np.full(T_ukf, 0.05)
    yawr = np.full(T_ukf, 0.20)
    for k in range(T_ukf):
        th_m = st[2] + 0.5 * yawr[k] * dt
        v_m = st[3] + 0.5 * accel[k] * dt
        st = np.array([st[0] + v_m * math.cos(th_m) * dt, st[1] + v_m * math.sin(th_m) * dt, st[2] + yawr[k] * dt, st[3] + accel[k] * dt])
        true_st[k] = st
    gps_noisy = true_st[:, :2] + rng.normal(0.0, 2.0, (T_ukf, 2))
    gps_val = np.ones(T_ukf, dtype=np.uint8)
    est = a.rob_ukf_fuse_2d(dt, [0.0, 0.0, 0.0, 3.0], accel + rng.normal(0, 0.1, T_ukf), yawr + rng.normal(0, 0.02, T_ukf), gps_noisy, gps_val, q_accel=0.1, q_yawrate=0.01, r_gps=4.0)
    gps_rmse = float(np.sqrt(np.mean(np.sum((gps_noisy - true_st[:, :2]) ** 2, axis=1))))
    ukf_rmse = float(np.sqrt(np.mean(np.sum((est[:, :2] - true_st[:, :2]) ** 2, axis=1))))
    assert ukf_rmse < gps_rmse * 0.45, f"UKF did not beat GPS sufficiently: {ukf_rmse} vs {gps_rmse}"
    print(f"[11] 2D Unscented Kalman Filter: RMSE={ukf_rmse:.2f} m vs noisy GPS={gps_rmse:.2f} m")

    # Verify all 6 new init.ae 1.7.0 control-plane functions were invoked automatically!
    st_ctrl = a.ctrl_stats()
    for fn in ["llm_flash_tile_size", "fin_sabr_atm_eps", "zk_poseidon_rounds",
               "vid_canny_thresholds", "net_qos_color", "rob_ukf_kappa"]:
        assert st_ctrl.get(fn, 0) >= 1, f"Missing automatic init.ae call: {fn}"
    print(f"ALL AURA v1.7.0 APEX VERIFICATION CHECKS PASSED! (init.ae calls: {st_ctrl})")


if __name__ == "__main__":
    main()
