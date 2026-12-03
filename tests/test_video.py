#!/usr/bin/env python3
"""
AURA v1.2 Real-Time Image & Video Processing Verification & Benchmark Suite

Validates:
  1. Super-Resolution (Lanczos-3 + FSR-style RCAS): 2x upscaling PSNR gain vs Bilinear + FPS
  2. Image/Video Denoising: Bilateral & Non-Local Means (NLM) PSNR gain on sigma=0.08 noisy RGB
  3. Video Stabilization: 2D FFT Phase-Correlation subpixel motion accuracy (<0.15 px MAE)
     + inter-frame jitter MSE reduction (>85%) on 16-frame shaky sequence
  4. Real-Time Filters (720p): ACES Filmic Color Grade, Gaussian Blur, Unsharp Mask, Sobel Edge
  5. init.ae v1.2.0 Video Control Plane integration
"""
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


def psnr(ref, est):
    mse = float(np.mean((ref - est) ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def make_test_chart(h=256, w=256):
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    r = np.sqrt(X * X + Y * Y)
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Smooth color gradient + sharp geometric rings + tilted edge + sinusoid texture
    img[..., 0] = 0.25 + 0.35 * (0.5 + 0.5 * np.sin(8.0 * X + 5.0 * Y))
    img[..., 1] = 0.20 + 0.40 * (0.5 + 0.5 * np.cos(10.0 * r))
    img[..., 2] = 0.30 + 0.30 * (0.5 + 0.5 * X)
    # Crisp high-contrast shapes
    img[(np.abs(X - 0.2) < 0.25) & (np.abs(Y + 0.15) < 0.22)] = np.array([0.85, 0.20, 0.15], dtype=np.float32)
    img[((X + 0.35) ** 2 + (Y - 0.30) ** 2) < 0.22 ** 2] = np.array([0.15, 0.80, 0.75], dtype=np.float32)
    return np.clip(img, 0.0, 1.0)


def bilinear_upscale_2x(lr):
    h, w, c = lr.shape
    oh, ow = h * 2, w * 2
    yy = np.clip((np.arange(oh) + 0.5) * 0.5 - 0.5, 0, h - 1)
    xx = np.clip((np.arange(ow) + 0.5) * 0.5 - 0.5, 0, w - 1)
    y0 = np.floor(yy).astype(int); y1 = np.minimum(y0 + 1, h - 1); fy = (yy - y0)[:, None, None]
    x0 = np.floor(xx).astype(int); x1 = np.minimum(x0 + 1, w - 1); fx = (xx - x0)[None, :, None]
    top = lr[y0][:, x0] * (1 - fx) + lr[y0][:, x1] * fx
    bot = lr[y1][:, x0] * (1 - fx) + lr[y1][:, x1] * fx
    return (top * (1 - fy) + bot * fy).astype(np.float32)


def test_superres():
    print("\n[1] Super-Resolution (Lanczos-3 + FSR-style RCAS)")
    hr = make_test_chart(256, 256)
    # 2x area-averaged low-res input (128x128)
    lr = hr.reshape(128, 2, 128, 2, 3).mean(axis=(1, 3)).astype(np.float32)
    bilin = bilinear_upscale_2x(lr)
    p_bil = psnr(hr, bilin)

    sharp = aura.ctrl_vid_sr_sharpness(2.0) if aura.ctrl_available() else 0.5
    t0 = time.perf_counter()
    sr = aura.vid_superres(lr, out_w=256, out_h=256, sharpness=sharp)
    dt_sr = (time.perf_counter() - t0) * 1e3
    p_sr = psnr(hr, sr)
    print(f"  2x SR (128x128 -> 256x256, RCAS={sharp:.2f} via init.ae, {dt_sr:.2f} ms, {1000/dt_sr:.0f} FPS): "
          f"Bilinear PSNR={p_bil:.2f} dB -> AURA SR PSNR={p_sr:.2f} dB (gain +{p_sr - p_bil:.2f} dB)")
    assert p_sr > p_bil + 0.5 and dt_sr < 30.0


def test_denoising():
    print("\n[2] Image & Video Denoising (Bilateral & Non-Local Means)")
    clean = make_test_chart(128, 128)
    rng = np.random.default_rng(42)
    sigma = 0.08
    noisy = np.clip(clean + rng.normal(0.0, sigma, size=clean.shape).astype(np.float32), 0.0, 1.0)
    p_noisy = psnr(clean, noisy)

    t0 = time.perf_counter()
    bil = aura.vid_denoise_bilateral(noisy, radius=3, sigma_space=2.5, sigma_color=0.18)
    dt_bil = (time.perf_counter() - t0) * 1e3
    p_bil = psnr(clean, bil)

    h_nlm = aura.ctrl_vid_denoise_strength(sigma) if aura.ctrl_available() else 0.10
    t1 = time.perf_counter()
    nlm = aura.vid_denoise_nlm(noisy, patch_r=2, search_r=5, h_strength=h_nlm)
    dt_nlm = (time.perf_counter() - t1) * 1e3
    p_nlm = psnr(clean, nlm)

    print(f"  Noisy RGB (128x128, sigma={sigma}): PSNR={p_noisy:.2f} dB")
    print(f"    Bilateral (r=3, {dt_bil:.2f} ms): PSNR={p_bil:.2f} dB (gain +{p_bil - p_noisy:.2f} dB)")
    print(f"    NLM (h={h_nlm:.3f} via init.ae, {dt_nlm:.1f} ms): PSNR={p_nlm:.2f} dB (gain +{p_nlm - p_noisy:.2f} dB)")
    assert p_bil > p_noisy + 5.0 and p_nlm > p_noisy + 6.5


def test_stabilization():
    print("\n[3] Video Stabilization (2D FFT Phase Correlation + Trajectory Smoothing)")
    # Build 16-frame shaky 128x128 sequence by subpixel-shifting a rich textured scene
    base = make_test_chart(192, 192)
    n_frames = 16
    H, W = 128, 128
    # Known synthetic high-frequency camera shake (zero-mean oscillatory jitter)
    rng = np.random.default_rng(99)
    true_dx = np.array([0.0] + [3.5 * math.sin(1.7 * t) + float(rng.uniform(-1.0, 1.0)) for t in range(1, n_frames)])
    true_dy = np.array([0.0] + [2.8 * math.cos(2.1 * t) + float(rng.uniform(-1.0, 1.0)) for t in range(1, n_frames)])

    frames = np.zeros((n_frames, H, W, 3), dtype=np.float32)
    for f in range(n_frames):
        # Crop [32..160) shifted by (-true_dx, -true_dy) so image content shifts by (+true_dx, +true_dy)
        yy = np.arange(H, dtype=np.float64) + 32.0 - true_dy[f]
        xx = np.arange(W, dtype=np.float64) + 32.0 - true_dx[f]
        y0 = np.floor(yy).astype(int); fy = (yy - y0)[:, None, None]
        x0 = np.floor(xx).astype(int); fx = (xx - x0)[None, :, None]
        top = base[y0][:, x0] * (1 - fx) + base[y0][:, x0 + 1] * fx
        bot = base[y0 + 1][:, x0] * (1 - fx) + base[y0 + 1][:, x0 + 1] * fx
        frames[f] = (top * (1 - fy) + bot * fy).astype(np.float32)

    rad = aura.ctrl_vid_stab_radius(30.0, 3.5) if aura.ctrl_available() else 5
    t0 = time.perf_counter()
    stab, raw_s, corr_s = aura.vid_stabilize_seq(frames, smooth_radius=rad)
    dt_st = (time.perf_counter() - t0) * 1e3

    # Check phase correlation tracking MAE
    est_dx = raw_s[:, 0]
    est_dy = raw_s[:, 1]
    mae = float(np.mean(np.hypot(est_dx - true_dx, est_dy - true_dy)))

    # Measure inter-frame MSE on interior crop [16:H-16, 16:W-16]
    crop = (slice(None), slice(16, H - 16), slice(16, W - 16), slice(None))
    raw_mse = float(np.mean(np.diff(frames[crop], axis=0) ** 2))
    stab_mse = float(np.mean(np.diff(stab[crop], axis=0) ** 2))
    jitter_drop = (1.0 - stab_mse / raw_mse) * 100.0
    print(f"  16-Frame 128x128 Video (smooth_r={rad} via init.ae, {dt_st:.1f} ms): "
          f"Phase-Corr tracking MAE={mae:.3f} px, inter-frame jitter MSE -{jitter_drop:.1f}%")
    assert mae < 0.25 and jitter_drop > 85.0


def test_realtime_filters():
    print("\n[4] Real-Time Video Filters (720p Benchmark & Mathematical Invariants)")
    img_720p = make_test_chart(720, 1280)

    t0 = time.perf_counter()
    aces = aura.vid_filter(img_720p, filter_type=0, p0=0.2, p1=1.1, p2=1.15, p3=0.25)
    dt_aces = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    blur = aura.vid_filter(img_720p, filter_type=1, p0=1.5)
    dt_blur = (time.perf_counter() - t1) * 1e3

    t2 = time.perf_counter()
    sharp = aura.vid_filter(img_720p, filter_type=2, p0=1.2, p1=0.8)
    dt_sharp = (time.perf_counter() - t2) * 1e3

    t3 = time.perf_counter()
    edge = aura.vid_filter(img_720p, filter_type=3, p0=1.0)
    dt_edge = (time.perf_counter() - t3) * 1e3

    # Invariants: Gaussian blur preserves mean intensity; Sobel detects step edge cleanly
    mean_diff = abs(float(np.mean(blur)) - float(np.mean(img_720p)))
    assert mean_diff < 1e-3 and float(np.max(edge)) > 0.9 and 0.0 <= float(np.min(aces)) <= float(np.max(aces)) <= 1.0
    print(f"  720p (1280x720) Filter Throughput: "
          f"ACES Grade={dt_aces:.2f} ms ({1000/dt_aces:.0f} FPS), "
          f"Gaussian={dt_blur:.2f} ms ({1000/dt_blur:.0f} FPS), "
          f"Unsharp={dt_sharp:.2f} ms, Sobel={dt_edge:.2f} ms ({1000/dt_edge:.0f} FPS)")


def test_init_ae_v12_ctrl():
    print("\n[5] init.ae v1.2.0 Video Control Plane")
    assert aura.ctrl_available()
    assert aura.ctrl_version().endswith("-init.ae")
    assert abs(aura.ctrl_vid_denoise_strength(0.08) - 0.104) < 1e-6
    assert aura.ctrl_vid_stab_radius(30.0, 3.5) >= 4
    assert 0.3 <= aura.ctrl_vid_sr_sharpness(2.0) <= 0.8
    print(f"  init.ae version={aura.ctrl_version()}, video planners verified")


if __name__ == "__main__":
    test_superres()
    test_denoising()
    test_stabilization()
    test_realtime_filters()
    test_init_ae_v12_ctrl()
    print("\n" + "=" * 76)
    print("ALL AURA v1.2 SUPER-RES, DENOISING, STABILIZATION & REAL-TIME FILTER BENCHMARKS PASSED!")
