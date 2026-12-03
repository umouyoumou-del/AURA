"""End-to-end verification that all AURA domain APIs automatically orchestrate via init.ae."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from aura import Aura


def main():
    a = Aura()
    assert a.ctrl_available(), "libaura_ctrl.so (init.ae) must be loaded"
    a.ctrl_reset_stats()

    # 1. Krylov CG
    indptr = np.array([0, 2, 5, 7], dtype=np.int32)
    indices = np.array([0, 1, 0, 1, 2, 1, 2], dtype=np.int32)
    data = np.array([4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0], dtype=np.float64)
    x, info = a.cg_csr(indptr, indices, data, np.array([1.0, 2.0, 3.0]))
    assert info["converged"] and a.ctrl_stats().get("krylov_should_stop", 0) >= 1

    # 2. v0.6 MD PME (auto grid via init.ae)
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    q = np.array([1.0, -1.0], dtype=np.float64)
    box = np.array([4.0, 4.0, 4.0], dtype=np.float64)
    a.md_pme_forces(pos, q, box, rcut=1.5, alpha=1.2)
    assert a.ctrl_stats().get("md_pme_grid", 0) >= 3

    # 3. v0.6 CFD WENO5 (auto CFL dt via init.ae)
    ny, nx = 16, 16
    rho = np.ones((ny, nx), dtype=np.float64)
    mx = np.zeros((ny, nx), dtype=np.float64)
    my = np.zeros((ny, nx), dtype=np.float64)
    ener = np.full((ny, nx), 2.5, dtype=np.float64)
    dt_used = a.cfd_euler2d_weno5_step(rho, mx, my, ener, 0.1, 0.1)
    assert dt_used > 0 and a.ctrl_stats().get("cfd_cfl_dt", 0) >= 1

    # 4. v0.7 CT auto + MRI FISTA
    img = np.zeros((32, 32), dtype=np.float64)
    img[8:24, 8:24] = 1.0
    angles = np.linspace(0.0, np.pi, 12, endpoint=False)
    sino = a.ct_radon_2d(img, angles)
    rec, mode = a.ct_reconstruct_auto(sino, angles, 32)
    assert mode == "sart_tv" and a.ctrl_stats().get("ct_plan_mode", 0) >= 1

    kspace = np.fft.fft2(img)
    mask = np.ones((32, 32), dtype=np.uint8)
    a.mri_cs_fista_2d(kspace, mask, n_iters=5, tv_iters=3)
    assert a.ctrl_stats().get("mri_fista_next_t", 0) >= 1

    # 5. v0.8 Rendering (PathTrace RR + Denoise auto passes + Volume auto step)
    verts = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=np.float32)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    mids = np.array([0], dtype=np.int32)
    mats = [{"albedo": (0.8, 0.8, 0.8), "emission": (0.0, 0.0, 0.0), "roughness": 1.0}]
    rgb, alb, nrm, dep = a.rt_pathtrace_bvh(
        16, 16, 4, 3, (0, 0, 3), (0, 0, 0), (0, 1, 0), 45.0, (0.5, 0.5, 0.5),
        verts, tris, mids, mats,
    )
    a.rt_denoise_atrous(rgb, alb, nrm, dep, spp=4)
    dens = np.ones((8, 8, 8), dtype=np.float32) * 0.5
    a.rt_volume_render(
        16, 16, dens, (-1, -1, -1), (1, 1, 1),
        (0, 0, 3), (0, 0, 0), (0, 1, 0), 45.0,
        0.5, 0.2, 0.0, (0, 1, 0), (1, 1, 1), (0.1, 0.1, 0.1), mode=0, spp=4,
    )
    assert a.ctrl_stats().get("rt_rr_prob", 0) >= 1
    assert a.ctrl_stats().get("rt_denoise_passes", 0) >= 1
    assert a.ctrl_stats().get("rt_vol_step", 0) >= 1

    # 6. v0.9 Quantitative Finance (auto MC paths, VaR breach, Kelly backtest)
    a.fin_mc_price(100.0, 100.0, 0.05, 0.0, 0.2, 1.0, target_se=0.5, compute_greeks=False)
    res_v, _ = a.fin_portfolio_var(
        [0.5, 0.5], [0.0, 0.0], [[0.0004, 0.0001], [0.0001, 0.0004]],
        n_sims=10000, var_limit=10000.0, cur_dd=0.05, max_dd_limit=0.20,
    )
    assert "breach_level" in res_v
    close = np.linspace(100.0, 120.0, 50)
    a.fin_backtest(close, np.ones(50), kelly_win_prob=0.55, kelly_wl_ratio=1.5)
    assert a.ctrl_stats().get("fin_mc_paths_needed", 0) >= 1
    assert a.ctrl_stats().get("fin_var_breach", 0) >= 1
    assert a.ctrl_stats().get("fin_kelly_fraction", 0) >= 1

    # 7. v1.0 Vector Auto-Router + IVF auto n_probe + PageRank
    rng = np.random.default_rng(7)
    db = rng.standard_normal((256, 16)).astype(np.float32)
    qs = rng.standard_normal((4, 16)).astype(np.float32)
    ids, dists, backend = a.vec_search_auto(db, qs, k=5)
    assert backend in ("flat", "ivf_flat", "cagra") and ids.shape == (4, 5)
    a.vec_ivf_flat_search(db, qs, k=5, n_list=16)
    a.graph_pagerank(3, [0, 1, 2, 3], [1, 2, 0])
    assert a.ctrl_stats().get("vec_route_index", 0) >= 1
    assert a.ctrl_stats().get("vec_plan_nprobe", 0) >= 1
    assert a.ctrl_stats().get("graph_pr_converged", 0) >= 1

    # 8. v1.1 zkSNARK (auto NTT pad check + auto MSM window_bits)
    a.zk_poly_mul(np.array([1, 2, 3], dtype=np.uint64), np.array([4, 5], dtype=np.uint64))
    gx = np.array([[1, 0, 0, 0]], dtype=np.uint64)
    gy = np.array([[2, 0, 0, 0]], dtype=np.uint64)
    sc = np.array([[3, 0, 0, 0]], dtype=np.uint64)
    a.zk_msm_bn254(gx, gy, sc)
    assert a.ctrl_stats().get("zk_ntt_pad_size", 0) >= 1
    assert a.ctrl_stats().get("zk_msm_window_bits", 0) >= 1

    # 9. v1.2 Video (auto SR sharpness, auto bilateral/NLM strength, auto stab radius)
    frame = rng.random((32, 32, 3)).astype(np.float32)
    a.vid_superres(frame, 64, 64)
    a.vid_denoise_bilateral(frame, noise_sigma=0.06)
    a.vid_denoise_nlm(frame, patch_r=1, search_r=3, noise_sigma=0.06)
    seq = np.stack([frame] * 6, axis=0)
    a.vid_stabilize_seq(seq, fps=30.0, jitter_px=3.0)
    assert a.ctrl_stats().get("vid_sr_sharpness", 0) >= 1
    assert a.ctrl_stats().get("vid_denoise_strength", 0) >= 2
    assert a.ctrl_stats().get("vid_stab_radius", 0) >= 1

    # 10. v1.3 5G AMC + DOCA RSS + ECMP Routing
    bits = rng.integers(0, 2, size=2 * 64 * 6, dtype=np.uint8)
    tx = a.phy5g_ofdm_mod(bits, 2, 64, 16, snr_db=22.0)  # 64-QAM via init.ae
    _, rx_bits = a.phy5g_ofdm_demod(tx, 2, 64, 16, snr_db=22.0)
    assert np.array_equal(bits, rx_bits)
    nhs, ecmp = a.route_ecmp_dispatch_auto([0x0A000000], [8], [1], [0x0A010203], [12345], n_paths=4)
    assert nhs[0] == 1 and 0 <= ecmp[0] < 4
    assert a.ctrl_stats().get("phy5g_mcs_select", 0) >= 2
    assert a.ctrl_stats().get("route_ecmp_select", 0) >= 1

    # 11. v1.4 Robotics (ICP check, EKF Mahalanobis gate, A* speed governor, RRT* auto step)
    pts = rng.standard_normal((30, 3))
    a.rob_icp_3d(pts, pts)
    gps_xy = np.zeros((10, 2), dtype=np.float64)
    gps_xy[5] = [500.0, 500.0]  # gross outlier gated by init.ae
    a.rob_ekf_fuse_2d(0.1, [0, 0, 0, 1], np.zeros(10), np.zeros(10), gps_xy, np.ones(10, dtype=np.uint8), chi2_gate=9.21)
    occ = np.zeros((32, 32), dtype=np.uint8)
    path, cost, spd = a.rob_plan_velocity_auto(occ, 1, 1, 20, 20, min_obs_dist=2.0, max_speed=4.0)
    assert len(path) > 0 and 0.0 < spd <= 4.0
    a.rob_rrt_star_2d(occ, 2.0, 2.0, 25.0, 25.0, max_iters=400)
    assert a.ctrl_stats().get("rob_icp_converged", 0) >= 1
    assert a.ctrl_stats().get("rob_ekf_mahalanobis_gate", 0) >= 1
    assert a.ctrl_stats().get("rob_plan_safety_speed", 0) >= 1
    assert a.ctrl_stats().get("rob_rrt_step", 0) >= 1

    # 12. v1.5 L-BFGS convergence verification
    x_opt, f_opt, _ = a.opt_lbfgs([3.0, -4.0], lambda x: (float(np.sum(x * x)), 2.0 * x))
    assert f_opt < 1e-16 and a.ctrl_stats().get("opt_lbfgs_converged", 0) >= 1

    stats = a.ctrl_stats()
    print(f"init.ae version: {a.ctrl_version()}")
    print(f"Distinct init.ae control-plane functions invoked automatically: {len(stats)}")
    print(f"Total automatic init.ae control-plane calls: {sum(stats.values())}")
    assert len(stats) >= 24, f"Expected >=24 distinct init.ae calls, got {len(stats)}"
    print("ALL init.ae UNIFIED ORCHESTRATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
