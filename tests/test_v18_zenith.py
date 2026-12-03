"""Quantitative verification for AURA v1.8.0 Zenith + init.ae 1.8.0 orchestration."""
import math
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from aura import Aura

GL_P = 0xFFFFFFFF00000001


def main():
    a = Aura()
    assert a.ctrl_version().endswith("-init.ae"), f"Unexpected ctrl_version: {a.ctrl_version()}"
    a.ctrl_reset_stats()
    rng = np.random.default_rng(18)

    # 1. Top-K MoE Softmax Router + SwiGLU Expert Dispatch & Combine
    T, D, I, E, K = 64, 32, 48, 8, 2
    x = rng.standard_normal((T, D)).astype(np.float32) * 0.5
    rw = rng.standard_normal((E, D)).astype(np.float32) * 0.5
    wg = rng.standard_normal((E, I, D)).astype(np.float32) * 0.2
    wu = rng.standard_normal((E, I, D)).astype(np.float32) * 0.2
    wd = rng.standard_normal((E, D, I)).astype(np.float32) * 0.2
    y_moe, cnts, cap = a.llm_moe_topk_dispatch(x, rw, wg, wu, wd, top_k=K)
    # Exact NumPy reference
    logits = x @ rw.T
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    y_ref = np.zeros_like(x)
    for t in range(T):
        top_idx = np.argsort(-probs[t])[:K]
        ws = probs[t, top_idx] / probs[t, top_idx].sum()
        for e, w in zip(top_idx, ws):
            g = wg[e] @ x[t]
            u = wu[e] @ x[t]
            inter = (g / (1.0 + np.exp(-g))) * u
            y_ref[t] += w * (wd[e] @ inter)
    moe_err = float(np.max(np.abs(y_moe - y_ref)))
    assert moe_err < 1e-5 and int(cnts.sum()) == T * K and cap >= 4
    print(f"[1] Top-K MoE SwiGLU Dispatch (64 tok, 8 exp, K=2): max_err={moe_err:.2e}, total_dispatches={cnts.sum()}")

    # 2. PagedAttention Non-Contiguous Block-Table KV-Cache Decode (GQA)
    B, H, H_kv, HD, blk_sz = 3, 8, 2, 64, 16
    n_phys_blks = 32
    q = rng.standard_normal((B, H, HD)).astype(np.float32) * 0.3
    k_cache = rng.standard_normal((n_phys_blks, blk_sz, H_kv, HD)).astype(np.float32) * 0.3
    v_cache = rng.standard_normal((n_phys_blks, blk_sz, H_kv, HD)).astype(np.float32) * 0.3
    block_tables = np.array([[5, 19, 2, 11], [27, 0, 14, 8], [3, 30, 7, 21]], dtype=np.int32)
    ctx_lens = np.array([37, 52, 29], dtype=np.int32)
    o_pa = a.llm_paged_attn_decode(q, k_cache, v_cache, block_tables, ctx_lens)
    o_ref = np.zeros_like(q)
    for b in range(B):
        cl = ctx_lens[b]
        ks, vs = [], []
        for pos in range(cl):
            pb = block_tables[b, pos // blk_sz]
            off = pos % blk_sz
            ks.append(k_cache[pb, off])
            vs.append(v_cache[pb, off])
        K_seq = np.repeat(np.stack(ks, axis=0), H // H_kv, axis=1)  # [cl, H, HD]
        V_seq = np.repeat(np.stack(vs, axis=0), H // H_kv, axis=1)
        for h in range(H):
            sc = (K_seq[:, h, :] @ q[b, h]) / math.sqrt(HD)
            pr = np.exp(sc - sc.max())
            pr /= pr.sum()
            o_ref[b, h] = pr @ V_seq[:, h, :]
    pa_err = float(np.max(np.abs(o_pa - o_ref)))
    assert pa_err < 1e-5
    print(f"[2] PagedAttention GQA Decode (B=3, non-contiguous blocks): max_err={pa_err:.2e}")

    # 3. K-Means++ Clustering
    true_c = np.array([[-8.0, -8.0], [0.0, 9.0], [9.0, -4.0], [-7.0, 7.0]])
    pts = np.vstack([c + rng.normal(0, 0.4, (150, 2)) for c in true_c])
    cent, lbl, iner = a.sci_kmeans_pp(pts, k=4, seed=18)
    # Match each true center to nearest found centroid
    c_err = max(min(np.linalg.norm(tc - fc) for fc in cent) for tc in true_c)
    assert c_err < 0.15
    print(f"[3] K-Means++ (600 pts, k=4): max_centroid_err={c_err:.4f}, inertia={iner:.1f}")

    # 4. Geometric V-Cycle Multigrid 2D Poisson (-Laplacian u = 2*pi^2*sin(pi x)*sin(pi y))
    N_mg = 129
    xs = np.linspace(0.0, 1.0, N_mg)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    u_exact = np.sin(math.pi * xx) * np.sin(math.pi * yy)
    rhs = 2.0 * (math.pi ** 2) * u_exact
    t0 = time.perf_counter()
    u_mg, res_norm = a.pde_multigrid_poisson2d(rhs, domain_len=1.0, tol=1e-10)
    dt_mg = (time.perf_counter() - t0) * 1000.0
    mg_err = float(np.max(np.abs(u_mg - u_exact)))
    # O(h^2) discretization accuracy on 129x129 is (pi^2 / 12) * (1/128)^2 ~ 5.0e-5, algebraic residual < 1e-9!
    assert res_norm < 1e-8 and mg_err < 1e-4, f"MG failed: res={res_norm}, err={mg_err}"
    print(f"[4] 2D V-Cycle Multigrid Poisson (129x129): res={res_norm:.2e}, u_err={mg_err:.2e} in {dt_mg:.2f} ms")

    # 5. CRR Binomial American Put Option + Greeks
    eur_put = a.fin_bs_exact(100.0, 105.0, 0.06, 0.0, 0.25, 1.0, is_call=False)
    am_put = a.fin_american_crr_greeks(100.0, 105.0, 0.06, 0.0, 0.25, 1.0, is_call=False, n_steps=500)
    # Non-dividend American Call == European Call!
    eur_call = a.fin_bs_exact(100.0, 100.0, 0.05, 0.0, 0.20, 1.0, is_call=True)
    am_call = a.fin_american_crr_greeks(100.0, 100.0, 0.05, 0.0, 0.20, 1.0, is_call=True, n_steps=500)
    call_diff = abs(am_call["price"] - eur_call["price"])
    assert am_put["price"] > eur_put["price"] + 0.40 and call_diff < 2e-3 and am_put["delta"] < 0 and am_put["gamma"] > 0
    print(f"[5] CRR American Option: AmPut={am_put['price']:.4f} > EurPut={eur_put['price']:.4f}, AmCall-EurCall={call_diff:.2e}")

    # 6. Black-Litterman Bayesian Portfolio Allocation
    cov = np.array([[0.04, 0.006, 0.002], [0.006, 0.09, 0.012], [0.002, 0.012, 0.16]])
    w_mkt = np.array([0.5, 0.3, 0.2])
    # Strong bullish view on Asset 0 outperforming Asset 2 by +8%
    P_v = np.array([[1.0, 0.0, -1.0]])
    Q_v = np.array([0.08])
    omega = np.array([0.0005])
    bl = a.fin_black_litterman(cov, w_mkt, P_v, Q_v, omega, risk_aversion=2.5, n_obs=50)
    assert (bl["mu_bl"][0] - bl["pi"][0]) > 0.005 and bl["weights"][0] > w_mkt[0]
    print(f"[6] Black-Litterman: pi[0]={bl['pi'][0]:.4f} -> mu_BL[0]={bl['mu_bl'][0]:.4f}, w_BL[0]={bl['weights'][0]:.3f} (mkt 0.500)")

    # 7. Kruskal Minimum Spanning Tree
    # 4-node graph: 0-1(1.0), 1-2(2.0), 0-2(5.0), 2-3(1.5), 1-3(4.0) -> MST edges: (0-1, 2-3, 1-2) total = 4.5
    mst_idx, mst_w = a.graph_mst_kruskal(4, [0, 1, 0, 2, 1], [1, 2, 2, 3, 3], [1.0, 2.0, 5.0, 1.5, 4.0])
    assert len(mst_idx) == 3 and abs(mst_w - 4.5) < 1e-12
    print(f"[7] Kruskal MST: selected={list(mst_idx)}, total_weight={mst_w:.2f} (exact 4.50)")

    # 8. Goldilocks STARK / FRI Polynomial Degree-Halving Fold
    # Let f(X) = c0 + c1*X + c2*X^2 + c3*X^3 => f_even(Y) = c0 + c2*Y, f_odd(Y) = c1 + c3*Y
    # Folded g(Y) = f_even(Y) + alpha * f_odd(Y) = (c0 + alpha*c1) + (c2 + alpha*c3)*Y where Y = x^2 mod p!
    coeffs = [12345, 67890, 54321, 98765]
    alpha = 7777777
    xs_dom = np.array([3 + 2 * i for i in range(512)], dtype=np.uint64)
    def poly_eval(cs, x):
        acc = 0
        for c in reversed(cs):
            acc = (acc * int(x) + c) % GL_P
        return acc
    ev_pos = np.array([poly_eval(coeffs, int(x)) for x in xs_dom], dtype=np.uint64)
    ev_neg = np.array([poly_eval(coeffs, GL_P - int(x)) for x in xs_dom], dtype=np.uint64)
    folded = a.zk_fri_fold_goldilocks(ev_pos, ev_neg, xs_dom, alpha)
    g_coeffs = [(coeffs[0] + alpha * coeffs[1]) % GL_P, (coeffs[2] + alpha * coeffs[3]) % GL_P]
    folded_ref = np.array([poly_eval(g_coeffs, (int(x) * int(x)) % GL_P) for x in xs_dom], dtype=np.uint64)
    assert np.array_equal(folded, folded_ref)
    print("[8] Goldilocks STARK/FRI Fold (1024 -> 512): 100% bit-exact polynomial degree halving!")

    # 9. RFC 8439 Section 2.8.2 ChaCha20-Poly1305 AEAD Official Test Vector
    key = bytes(range(0x80, 0xA0))
    nonce = bytes.fromhex("070000004041424344454647")
    aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
    pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it."
    exp_ct = bytes.fromhex(
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36"
        "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
        "3ff4def08e4b7a9de576d26586cec64b6116"
    )
    exp_tag = bytes.fromhex("1ae10b594f09e26a7e902ecbd0600691")
    ct, tag = a.crypto_chacha20_poly1305_seal(key, nonce, pt, aad)
    assert ct == exp_ct, f"RFC 8439 ciphertext mismatch: {ct.hex()}"
    assert tag == exp_tag, f"RFC 8439 Poly1305 tag mismatch: {tag.hex()}"
    pt_dec = a.crypto_chacha20_poly1305_open(key, nonce, ct, tag, aad)
    assert pt_dec == pt
    bad_tag = bytearray(tag); bad_tag[0] ^= 0x01
    tampered_rejected = False
    try:
        a.crypto_chacha20_poly1305_open(key, nonce, ct, bytes(bad_tag), aad)
    except ValueError:
        tampered_rejected = True
    assert tampered_rejected
    print("[9] RFC 8439 ChaCha20-Poly1305 IETF AEAD: 100% bit-exact + tamper rejection verified!")

    # 10. Normalized DLT + RANSAC 2D Homography (with 35% gross outliers)
    H_true = np.array([[1.15, -0.12, 24.0], [0.08, 0.95, -15.0], [0.0004, -0.0003, 1.0]])
    n_in, n_out = 65, 35
    src_in = rng.uniform(10.0, 300.0, (n_in, 2))
    hom = (H_true @ np.hstack([src_in, np.ones((n_in, 1))]).T).T
    dst_in = hom[:, :2] / hom[:, 2:3] + rng.normal(0.0, 0.05, (n_in, 2))
    src_out = rng.uniform(10.0, 300.0, (n_out, 2))
    dst_out = rng.uniform(10.0, 300.0, (n_out, 2))
    src_all = np.vstack([src_in, src_out])
    dst_all = np.vstack([dst_in, dst_out])
    H_est, inl_mask, n_inl = a.vid_homography_ransac(src_all, dst_all, reproj_thresh=1.5, outlier_ratio=0.35, seed=99)
    hom_est = (H_est @ np.hstack([src_in, np.ones((n_in, 1))]).T).T
    pred_in = hom_est[:, :2] / hom_est[:, 2:3]
    clean_in = hom[:, :2] / hom[:, 2:3]
    reproj_rmse = float(np.sqrt(np.mean(np.sum((pred_in - clean_in) ** 2, axis=1))))
    assert n_inl == 65 and reproj_rmse < 0.05, f"RANSAC Homography failed: n_inl={n_inl}, rmse={reproj_rmse}"
    print(f"[10] RANSAC 2D Homography (35% outliers): inliers={n_inl}/65 exact, reproj_RMSE={reproj_rmse:.4f} px")

    # 11. 5G NR Polar Encoder + SC LLR Decoder
    N_pol = 256
    fmask, K_pol = a.phy5g_polar_plan_frozen_mask(N_pol, snr_db=4.5)
    u_bits = np.zeros(N_pol, dtype=np.uint8)
    u_bits[fmask == 0] = rng.integers(0, 2, K_pol, dtype=np.uint8)
    cw = a.phy5g_polar_encode(u_bits)
    # BPSK over AWGN at Eb/N0 = 4.5 dB
    bpsk = 1.0 - 2.0 * cw.astype(np.float64)
    sigma_n = 0.45
    rx = bpsk + rng.normal(0.0, sigma_n, N_pol)
    llr = 2.0 * rx / (sigma_n * sigma_n)
    u_hat = a.phy5g_polar_decode_sc(llr, fmask)
    ber_pol = float(np.mean(u_hat[fmask == 0] != u_bits[fmask == 0]))
    assert ber_pol == 0.0
    print(f"[11] 5G Polar SC Codec (N={N_pol}, K={K_pol}): decoded BER={ber_pol:.4f}")

    # 12. 2D Dynamic Window Approach (DWA) Obstacle Avoidance to Goal
    st_dwa = np.array([0.0, 0.0, 0.0, 0.5, 0.0], dtype=np.float64)
    goal = np.array([8.0, 0.0], dtype=np.float64)
    obs = np.array([[3.5, 0.0], [3.5, 0.35], [3.5, -0.35]], dtype=np.float64)
    dt = 0.1
    reached = False
    min_obs_clearance = 1e9
    for _ in range(120):
        vc, wc = a.rob_dwa_plan_2d(st_dwa, goal, obs, robot_radius=0.35, v_max=2.2, w_max=2.0)
        st_dwa[0] += vc * math.cos(st_dwa[2]) * dt
        st_dwa[1] += vc * math.sin(st_dwa[2]) * dt
        st_dwa[2] += wc * dt
        st_dwa[3] = vc
        st_dwa[4] = wc
        d_obs = float(np.min(np.hypot(obs[:, 0] - st_dwa[0], obs[:, 1] - st_dwa[1]))) - 0.35
        min_obs_clearance = min(min_obs_clearance, d_obs)
        if math.hypot(goal[0] - st_dwa[0], goal[1] - st_dwa[1]) < 0.45:
            reached = True
            break
    assert reached and min_obs_clearance > 0.0, f"DWA failed: reached={reached}, clearance={min_obs_clearance}"
    print(f"[12] 2D DWA Local Planner: reached goal cleanly, min_clearance={min_obs_clearance:.3f} m")

    # Verify all 6 new init.ae 1.8.0 control-plane functions were invoked automatically!
    st_ctrl = a.ctrl_stats()
    for fn in ["llm_moe_capacity", "pde_mg_cycles", "fin_bl_tau",
               "vid_ransac_iters", "phy5g_polar_rate_k", "rob_dwa_sim_time"]:
        assert st_ctrl.get(fn, 0) >= 1, f"Missing automatic init.ae call: {fn}"
    print(f"ALL AURA v1.8.0 ZENITH VERIFICATION CHECKS PASSED! (init.ae calls: {st_ctrl})")


if __name__ == "__main__":
    main()
