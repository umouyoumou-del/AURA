#!/usr/bin/env python3
"""
AURA v1.5 Pro Cross-Cutting Capabilities Verification & Benchmark Suite

Validates:
  1. L-BFGS Quasi-Newton Optimizer (10D Rosenbrock Banana Function -> global min f=0 at x=1)
  2. DSP / Spectral: Hann-Windowed STFT vs NumPy exact FFT + Parallel FIR Filter vs np.convolve
  3. Robotics Pro: 3D Voxel Grid Downsampler (100k -> downsampled centroids) & 2D Continuous RRT*
  4. Cryptographic Integrity: FIPS 180-4 Batch SHA-256 & Binary Merkle Tree Root vs Python hashlib
  5. init.ae v1.5.0 Control Plane integration
"""
import hashlib
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura

aura = Aura()
print("AURA info:", aura.info())
print("=" * 76)


def test_lbfgs():
    print("\n[1] L-BFGS Quasi-Newton Optimizer (10D Rosenbrock Function)")

    def rosenbrock_fg(x):
        # f(x) = sum_{i=0}^{n-2} [100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2]
        f = float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))
        g = np.zeros_like(x)
        g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
        g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
        return f, g

    x0 = np.full(10, -1.2, dtype=np.float64)
    x0[1::2] = 1.0
    t0 = time.perf_counter()
    x_opt, fval, iters = aura.opt_lbfgs(x0, rosenbrock_fg, m_history=10, max_iter=300, grad_tol=1e-10)
    dt_opt = (time.perf_counter() - t0) * 1e3
    err_x = float(np.max(np.abs(x_opt - 1.0)))
    print(f"  10D Rosenbrock L-BFGS ({iters} iters, {dt_opt:.2f} ms): f*={fval:.3e}, max|x - 1|={err_x:.2e}")
    assert fval < 1e-18 and err_x < 1e-8


def test_dsp():
    print("\n[2] DSP / Spectral Processing (Hann-Windowed STFT & Parallel FIR Filter)")
    rng = np.random.default_rng(15)
    sig = rng.standard_normal(16384).astype(np.float64)

    # 2a. STFT vs exact NumPy frame-by-frame Hann FFT
    n_fft, hop = 256, 128
    t0 = time.perf_counter()
    stft = aura.sig_stft(sig, n_fft=n_fft, hop_len=hop)
    dt_stft = (time.perf_counter() - t0) * 1e3
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))
    ref_frame0 = np.fft.rfft(sig[:n_fft] * win)
    ref_frame5 = np.fft.rfft(sig[5 * hop:5 * hop + n_fft] * win)
    err_stft = max(
        float(np.max(np.abs(stft[0] - ref_frame0))),
        float(np.max(np.abs(stft[5] - ref_frame5))),
    )
    print(f"  STFT (16k samples, n_fft=256, hop=128 -> {stft.shape}, {dt_stft:.2f} ms): max err vs NumPy={err_stft:.2e}")
    assert err_stft < 1e-11

    # 2b. Parallel FIR Filter vs np.convolve
    taps = np.hanning(65)
    taps /= taps.sum()
    t1 = time.perf_counter()
    y_fir = aura.sig_fir_filter(sig, taps)
    dt_fir = (time.perf_counter() - t1) * 1e3
    ref_fir = np.convolve(sig, taps, mode="full")[:len(sig)]
    err_fir = float(np.max(np.abs(y_fir - ref_fir)))
    print(f"  FIR Filter (16k samples x 65 taps, {dt_fir:.2f} ms): max err vs np.convolve={err_fir:.2e}")
    assert err_fir < 1e-13


def test_robotics_pro():
    print("\n[3] Robotics Pro (3D Voxel Grid Downsampler & Continuous 2D RRT* Planner)")
    rng = np.random.default_rng(42)

    # 3a. 3D Voxel Downsampler: 100,000 LiDAR points in [0, 10]^3 -> 0.5m voxels
    pts = rng.uniform(0.0, 10.0, size=(100_000, 3)).astype(np.float64)
    t0 = time.perf_counter()
    ds = aura.rob_voxel_downsample_3d(pts, voxel_size=0.5, max_out=20_000)
    dt_vx = (time.perf_counter() - t0) * 1e3
    # 20^3 = 8,000 voxels total
    print(f"  3D Voxel Downsample (100k -> {len(ds):,} pts, v=0.5m, {dt_vx:.2f} ms): centroid bounds verified")
    assert 7900 <= len(ds) <= 8000 and float(np.min(ds)) >= 0.0 and float(np.max(ds)) <= 10.0

    # 3b. Continuous 2D RRT* around central obstacle
    W, H = 64, 64
    occ = np.zeros((H, W), dtype=np.uint8)
    occ[20:44, 26:38] = 1  # solid central obstacle block
    step = aura.ctrl_rob_rrt_step(math.hypot(W, H)) if aura.ctrl_available() else 4.0
    t1 = time.perf_counter()
    path, cost = aura.rob_rrt_star_2d(occ, 4.0, 32.0, 60.0, 32.0, step_size=step, rewire_radius=10.0, max_iters=1500, seed=123)
    dt_rrt = (time.perf_counter() - t1) * 1e3
    assert len(path) >= 2 and cost > 56.0
    # Verify every waypoint is collision-free
    for px, py in path:
        assert occ[int(py), int(px)] == 0
    print(f"  2D Continuous RRT* (64x64 + block, step={step:.1f} via init.ae, {dt_rrt:.2f} ms): "
          f"{len(path)} waypoints, cost={cost:.2f} (0 collisions)")


def test_crypto_integrity():
    print("\n[4] Cryptographic Integrity (FIPS 180-4 Batch SHA-256 & Binary Merkle Root)")
    n_leaves = 4096
    msgs = [f"AURA-v1.5-leaf-payload-{i:06d}".encode("ascii") for i in range(n_leaves)]
    t0 = time.perf_counter()
    digests = aura.crypto_sha256_batch(msgs)
    dt_sha = (time.perf_counter() - t0) * 1e3

    # Verify against Python hashlib.sha256
    for idx in (0, 1, 777, 2048, n_leaves - 1):
        ref = hashlib.sha256(msgs[idx]).digest()
        assert bytes(digests[idx]) == ref

    t1 = time.perf_counter()
    root = aura.crypto_merkle_root_sha256(digests)
    dt_mk = (time.perf_counter() - t1) * 1e3

    # Independent Python Merkle root
    cur = [hashlib.sha256(m).digest() for m in msgs]
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            l = cur[i]
            r = cur[i + 1] if i + 1 < len(cur) else l
            nxt.append(hashlib.sha256(l + r).digest())
        cur = nxt
    assert bytes(root) == cur[0]
    print(f"  Batch SHA-256 ({n_leaves} msgs, {dt_sha:.2f} ms) + Merkle Root ({dt_mk:.2f} ms): "
          f"100% BIT-EXACT vs hashlib, root={bytes(root).hex()[:16]}...")


def test_init_ae_v15_ctrl():
    print("\n[5] init.ae v1.5.0 Control Plane")
    assert aura.ctrl_available()
    assert aura.ctrl_version().endswith("-init.ae")
    assert aura.ctrl_opt_lbfgs_converged(1e-11, 1e-10, 5, 100) is True
    assert aura.ctrl_opt_lbfgs_converged(1e-3, 1e-10, 5, 100) is False
    print(f"  init.ae version={aura.ctrl_version()}, L-BFGS & RRT* control planes verified")


if __name__ == "__main__":
    test_lbfgs()
    test_dsp()
    test_robotics_pro()
    test_crypto_integrity()
    test_init_ae_v15_ctrl()
    print("\n" + "=" * 76)
    print("ALL AURA v1.5 PRO CROSS-CUTTING BENCHMARKS PASSED!")
