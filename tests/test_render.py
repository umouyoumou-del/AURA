#!/usr/bin/env python3
"""
AURA v0.8 Physically-Based Rendering Verification & Benchmark Suite

Validates:
  1. White Furnace Energy Conservation Test (Lambertian albedo=1.0 in unit sky -> L == 1.0)
  2. OptiX-style SAH-BVH Cornell Box Path Tracing (red/green color bleeding + throughput)
  3. OptiX/SVGF-style Edge-Stopping A-Trous Wavelet Denoiser (4 spp -> denoised vs 256 spp ref)
  4. Heterogeneous 3D Volume Rendering:
     - Analytical Beer-Lambert transmittance check (Ray-Marching & Woodcock Delta Tracking)
     - 3D Cloud Multi-Scattering (Henyey-Greenstein forward g=0.7 vs isotropic g=0.0)
  5. init.ae v0.8.0 Control Plane integration (libaura_ctrl.so)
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


def add_quad(verts, tris, mats, p0, p1, p2, p3, mid):
    b = len(verts)
    verts.extend([p0, p1, p2, p3])
    tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]])
    mats.extend([mid, mid])


def add_box(verts, tris, mats, bmin, bmax, mid):
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    # 6 outward-facing quads
    add_quad(verts, tris, mats, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], mid)  # +z
    add_quad(verts, tris, mats, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], mid)  # -z
    add_quad(verts, tris, mats, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], mid)  # +x
    add_quad(verts, tris, mats, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], mid)  # -x
    add_quad(verts, tris, mats, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], mid)  # +y
    add_quad(verts, tris, mats, [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], mid)  # -y


def build_cornell_box():
    verts, tris, mat_ids = [], [], []
    # Materials:
    # 0: white wall, 1: red wall, 2: green wall, 3: ceiling light, 4: glossy metal box, 5: white box
    materials = [
        {"albedo": (0.75, 0.75, 0.75), "emission": (0, 0, 0), "roughness": 1.0, "metallic": 0.0, "ior": 1.5, "mat_type": 0},
        {"albedo": (0.75, 0.12, 0.12), "emission": (0, 0, 0), "roughness": 1.0, "metallic": 0.0, "ior": 1.5, "mat_type": 0},
        {"albedo": (0.12, 0.75, 0.12), "emission": (0, 0, 0), "roughness": 1.0, "metallic": 0.0, "ior": 1.5, "mat_type": 0},
        {"albedo": (0.0, 0.0, 0.0),    "emission": (12.0, 11.0, 9.5), "roughness": 1.0, "metallic": 0.0, "ior": 1.5, "mat_type": 0},
        {"albedo": (0.85, 0.80, 0.70), "emission": (0, 0, 0), "roughness": 0.15, "metallic": 1.0, "ior": 1.5, "mat_type": 1},
        {"albedo": (0.80, 0.80, 0.80), "emission": (0, 0, 0), "roughness": 1.0, "metallic": 0.0, "ior": 1.5, "mat_type": 0},
    ]
    # Room [-1, 1]^3
    add_quad(verts, tris, mat_ids, [-1, -1,  1], [ 1, -1,  1], [ 1, -1, -1], [-1, -1, -1], 0)  # floor
    add_quad(verts, tris, mat_ids, [-1,  1, -1], [ 1,  1, -1], [ 1,  1,  1], [-1,  1,  1], 0)  # ceiling
    add_quad(verts, tris, mat_ids, [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1], 0)  # back
    add_quad(verts, tris, mat_ids, [-1, -1,  1], [-1, -1, -1], [-1,  1, -1], [-1,  1,  1], 1)  # left (red)
    add_quad(verts, tris, mat_ids, [ 1, -1, -1], [ 1, -1,  1], [ 1,  1,  1], [ 1,  1, -1], 2)  # right (green)
    # Ceiling area light
    add_quad(verts, tris, mat_ids, [-0.4, 0.995, -0.4], [0.4, 0.995, -0.4], [0.4, 0.995, 0.4], [-0.4, 0.995, 0.4], 3)
    # Two interior boxes (tall metal box on left, short matte box on right)
    add_box(verts, tris, mat_ids, [-0.65, -1.0, -0.65], [-0.1, 0.25, -0.1], 4)
    add_box(verts, tris, mat_ids, [ 0.10, -1.0, -0.25], [ 0.65, -0.25, 0.35], 5)
    return (
        np.array(verts, dtype=np.float32),
        np.array(tris, dtype=np.int32),
        np.array(mat_ids, dtype=np.int32),
        materials,
    )


def test_white_furnace():
    print("\n[1] Path Tracing Energy Conservation (White Furnace Test)")
    verts, tris, mids = [], [], []
    add_box(verts, tris, mids, [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], 0)
    mats = [{"albedo": (1.0, 1.0, 1.0), "emission": (0, 0, 0), "roughness": 1.0, "metallic": 0.0, "ior": 1.5, "mat_type": 0}]
    rgb, alb, nrm, dep = aura.rt_pathtrace_bvh(
        32, 32, spp=64, max_bounces=8,
        cam_pos=(0.0, 0.0, 2.2), cam_lookat=(0.0, 0.0, 0.0), cam_up=(0.0, 1.0, 0.0),
        fov_y_deg=45.0, sky_rgb=(1.0, 1.0, 1.0),
        verts=np.array(verts, dtype=np.float32),
        tris=np.array(tris, dtype=np.int32),
        mat_ids=np.array(mids, dtype=np.int32),
        materials=mats,
    )
    mean_val = float(np.mean(rgb))
    err = abs(mean_val - 1.0)
    print(f"  White Furnace (32x32, 64 spp): mean radiance={mean_val:.4f} (exact 1.0000, err={err:.4f})")
    assert err < 0.02


def test_cornell_and_denoiser():
    print("\n[2] OptiX-style SAH-BVH Cornell Box Path Tracing + A-Trous G-Buffer Denoiser")
    verts, tris, mids, mats = build_cornell_box()
    W, H = 96, 96
    cam = dict(cam_pos=(0.0, 0.0, 3.1), cam_lookat=(0.0, 0.0, 0.0), cam_up=(0.0, 1.0, 0.0),
               fov_y_deg=42.0, sky_rgb=(0.0, 0.0, 0.0))

    # Low-SPP noisy render (4 spp)
    t0 = time.perf_counter()
    noisy, alb, nrm, dep = aura.rt_pathtrace_bvh(
        W, H, spp=4, max_bounces=6, verts=verts, tris=tris, mat_ids=mids, materials=mats, **cam
    )
    dt_4 = (time.perf_counter() - t0) * 1e3

    # High-SPP reference render (256 spp)
    t1 = time.perf_counter()
    ref, *_ = aura.rt_pathtrace_bvh(
        W, H, spp=256, max_bounces=6, verts=verts, tris=tris, mat_ids=mids, materials=mats, **cam
    )
    dt_256 = (time.perf_counter() - t1) * 1e3
    rays_per_sec = (W * H * 256 * 3.5) / (dt_256 / 1e3) / 1e6  # approx M rays/s

    # Use init.ae control plane to choose denoiser pass count
    passes = aura.ctrl_rt_denoise_passes(4) if aura.ctrl_available() else 4
    t2 = time.perf_counter()
    denoised = aura.rt_denoise_atrous(
        noisy, albedo=alb, normal=nrm, depth=dep,
        n_passes=passes, sigma_c=6.0, sigma_n=64.0, sigma_z=0.5,
    )
    dt_den = (time.perf_counter() - t2) * 1e3

    # Evaluate on tone-mapped [0, 1] LDR (excluding direct emissive light strip)
    non_emit = (np.max(ref, axis=-1) < 2.0)
    tm = lambda x: np.clip(x / (1.0 + x), 0.0, 1.0)
    ref_tm, noisy_tm, den_tm = tm(ref)[non_emit], tm(noisy)[non_emit], tm(denoised)[non_emit]
    p_noisy = psnr(ref_tm, noisy_tm)
    p_den = psnr(ref_tm, den_tm)
    mse_drop = (1.0 - float(np.mean((ref_tm - den_tm) ** 2)) / float(np.mean((ref_tm - noisy_tm) ** 2))) * 100.0

    # Check physical color bleeding on white back wall (left side reddish R>G, right side greenish G>R)
    left_back = ref[H // 4, W // 4]
    right_back = ref[H // 4, 3 * W // 4]
    print(f"  Cornell Box (96x96): 4 spp={dt_4:.1f} ms, 256 spp={dt_256:.1f} ms (~{rays_per_sec:.2f} Mrays/s)")
    print(f"  A-Trous Denoiser ({passes} passes via init.ae, {dt_den:.1f} ms): "
          f"Noisy PSNR={p_noisy:.2f} dB -> Denoised PSNR={p_den:.2f} dB "
          f"(gain +{p_den - p_noisy:.2f} dB, MSE -{mse_drop:.1f}%)")
    print(f"  Color Bleeding Check: left_wall_side RGB={np.round(left_back, 3)}, right_wall_side RGB={np.round(right_back, 3)}")
    assert p_den > p_noisy + 5.0 and mse_drop > 70.0
    assert left_back[0] > left_back[1] and right_back[1] > right_back[0]


def test_volume_rendering():
    print("\n[3] Heterogeneous 3D Volume Rendering (Beer-Lambert Ray-March & Woodcock Delta Tracking)")

    # 3a. Analytical Beer-Lambert Law check on uniform absorbing slab of thickness L=2.0, sigma_a=0.8
    # Expected transmittance along center ray: T = exp(-0.8 * 2.0) = 0.2018965
    nx = ny = nz = 24
    dens_slab = np.ones((nz, ny, nx), dtype=np.float32)
    bmin, bmax = (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)
    cam = dict(cam_pos=(0.0, 0.0, 3.0), cam_lookat=(0.0, 0.0, 0.0), cam_up=(0.0, 1.0, 0.0), fov_y_deg=20.0)
    step = aura.ctrl_rt_vol_step(2.0 / nx, 0.8) if aura.ctrl_available() else 0.02

    # Mode 0: Ray-Marching
    img_rm = aura.rt_volume_render(
        16, 16, dens_slab, bmin, bmax, sigma_s=0.0, sigma_a=0.8, hg_g=0.0,
        light_dir=(0, 1, 0), light_rgb=(0, 0, 0), bg_rgb=(1.0, 1.0, 1.0),
        mode=0, spp=1, step_size=step, **cam,
    )
    # Mode 1: Woodcock Delta Tracking (unbiased MC)
    img_mc = aura.rt_volume_render(
        16, 16, dens_slab, bmin, bmax, sigma_s=0.0, sigma_a=0.8, hg_g=0.0,
        light_dir=(0, 1, 0), light_rgb=(0, 0, 0), bg_rgb=(1.0, 1.0, 1.0),
        mode=1, spp=512, step_size=step, **cam,
    )
    exact_T = math.exp(-0.8 * 2.0)
    rm_center = float(img_rm[8, 8, 0])
    mc_center = float(np.mean(img_mc[6:10, 6:10, 0]))
    rm_err = abs(rm_center - exact_T) / exact_T
    mc_err = abs(mc_center - exact_T) / exact_T
    print(f"  Beer-Lambert Slab (exact T={exact_T:.5f}): "
          f"Ray-March={rm_center:.5f} (rel err={rm_err:.2e}), "
          f"Woodcock MC={mc_center:.5f} (rel err={mc_err:.2e})")
    assert rm_err < 0.03 and mc_err < 0.05

    # 3b. 3D Heterogeneous Cloud (Gaussian puff) with Forward Scattering (HG g=+0.7 vs g=0.0)
    g3 = 32
    lin = np.linspace(-1.0, 1.0, g3, dtype=np.float32)
    Z, Y, X = np.meshgrid(lin, lin, lin, indexing="ij")
    cloud = np.exp(-3.5 * (X * X + Y * Y + Z * Z)).astype(np.float32)
    cloud[cloud < 0.02] = 0.0

    t0 = time.perf_counter()
    c_iso = aura.rt_volume_render(
        64, 64, cloud, bmin, bmax, sigma_s=4.0, sigma_a=0.2, hg_g=0.0,
        light_dir=(0.0, 0.2, -1.0), light_rgb=(2.0, 2.0, 2.0), bg_rgb=(0.02, 0.04, 0.08),
        mode=0, spp=1, step_size=0.03,
        cam_pos=(0.0, 0.0, 2.6), cam_lookat=(0.0, 0.0, 0.0), cam_up=(0.0, 1.0, 0.0), fov_y_deg=45.0,
    )
    dt_rm = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    c_fwd = aura.rt_volume_render(
        64, 64, cloud, bmin, bmax, sigma_s=4.0, sigma_a=0.2, hg_g=0.7,
        light_dir=(0.0, 0.2, -1.0), light_rgb=(2.0, 2.0, 2.0), bg_rgb=(0.02, 0.04, 0.08),
        mode=1, spp=16, step_size=0.04,
        cam_pos=(0.0, 0.0, 2.6), cam_lookat=(0.0, 0.0, 0.0), cam_up=(0.0, 1.0, 0.0), fov_y_deg=45.0,
    )
    dt_wc = (time.perf_counter() - t1) * 1e3
    mean_iso = float(np.mean(c_iso[24:40, 24:40]))
    mean_fwd = float(np.mean(c_fwd[24:40, 24:40]))
    print(f"  3D Cloud (32^3 grid, 64x64): Ray-March (g=0)={dt_rm:.1f} ms (center L={mean_iso:.3f}), "
          f"Woodcock Multi-Scatter (g=+0.7, 16 spp)={dt_wc:.1f} ms (center L={mean_fwd:.3f})")
    assert mean_fwd > mean_iso * 1.2  # backlit silver-lining forward scattering is brighter


def test_init_ae_v08_ctrl():
    print("\n[4] init.ae v0.8.0 Rendering Control Plane")
    assert aura.ctrl_available()
    assert aura.ctrl_version().endswith("-init.ae")
    assert aura.ctrl_rt_denoise_passes(4) == 5
    assert aura.ctrl_rt_denoise_passes(64) == 3
    assert abs(aura.ctrl_rt_rr_prob(0.6, 3, 2) - 0.6) < 1e-12
    assert abs(aura.ctrl_rt_rr_prob(0.6, 1, 2) - 1.0) < 1e-12
    print(f"  init.ae version={aura.ctrl_version()}, denoise_passes(4 spp)={aura.ctrl_rt_denoise_passes(4)}, "
          f"rr_prob(0.6, bounce=3)={aura.ctrl_rt_rr_prob(0.6, 3, 2):.2f}")


if __name__ == "__main__":
    test_white_furnace()
    test_cornell_and_denoiser()
    test_volume_rendering()
    test_init_ae_v08_ctrl()
    print("\n" + "=" * 76)
    print("ALL AURA v0.8 PATH TRACING, DENOISING & VOLUME RENDERING BENCHMARKS PASSED!")
