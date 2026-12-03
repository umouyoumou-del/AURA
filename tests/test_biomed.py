#!/usr/bin/env python3
"""
AURA v0.7 Bioinformatics (Parabricks-style) & Medical Imaging (CT/MRI) Verification Suite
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
    if mse <= 1e-30:
        return 100.0
    peak = float(np.max(ref) - np.min(ref))
    return 10.0 * math.log10((peak * peak) / mse)


def make_shepp_logan(n=128):
    ellipses = [
        ( 1.0,  0.69,   0.92,    0.0,     0.0,     0.0),
        (-0.8,  0.6624, 0.874,   0.0,    -0.0184,  0.0),
        (-0.2,  0.11,   0.31,    0.22,    0.0,   -18.0),
        (-0.2,  0.16,   0.41,   -0.22,    0.0,    18.0),
        ( 0.1,  0.21,   0.25,    0.0,     0.35,    0.0),
        ( 0.1,  0.046,  0.046,   0.0,     0.1,     0.0),
        ( 0.1,  0.046,  0.046,   0.0,    -0.1,     0.0),
        ( 0.1,  0.046,  0.023,  -0.08,   -0.605,   0.0),
        ( 0.1,  0.023,  0.023,   0.0,    -0.606,   0.0),
        ( 0.1,  0.023,  0.046,   0.06,   -0.605,   0.0),
    ]
    coords = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(coords, coords)
    img = np.zeros((n, n), dtype=np.float64)
    for A, a, b, x0, y0, phi_deg in ellipses:
        phi = math.radians(phi_deg)
        c, s = math.cos(phi), math.sin(phi)
        xr = (X - x0) * c + (Y - y0) * s
        yr = -(X - x0) * s + (Y - y0) * c
        img[(xr / a) ** 2 + (yr / b) ** 2 <= 1.0] += A
    return np.clip(img, 0.0, None)


def py_sw_affine_score(q, r, m=2, x=4, go=6, ge=1):
    NEG = -10**9
    qn, rn = len(q), len(r)
    H = [[0] * (rn + 1) for _ in range(qn + 1)]
    E = [[NEG] * (rn + 1) for _ in range(qn + 1)]
    F = [[NEG] * (rn + 1) for _ in range(qn + 1)]
    best = 0
    for i in range(1, qn + 1):
        for j in range(1, rn + 1):
            sub = m if q[i - 1] == r[j - 1] else -x
            E[i][j] = max(H[i][j - 1] - go, E[i][j - 1] - ge)
            F[i][j] = max(H[i - 1][j] - go, F[i - 1][j] - ge)
            H[i][j] = max(0, H[i - 1][j - 1] + sub, E[i][j], F[i][j])
            if H[i][j] > best:
                best = H[i][j]
    return best


def py_pairhmm(read, bq, hap, iq=45, dq=45, gq=10):
    rlen, hlen = len(read), len(hap)
    scale = 1e100
    M = [[0.0] * (hlen + 1) for _ in range(rlen + 1)]
    I = [[0.0] * (hlen + 1) for _ in range(rlen + 1)]
    D = [[0.0] * (hlen + 1) for _ in range(rlen + 1)]
    for j in range(hlen + 1):
        D[0][j] = scale / hlen
    t_MI = 10.0 ** (-iq / 10.0)
    t_MD = 10.0 ** (-dq / 10.0)
    t_MM = 1.0 - t_MI - t_MD
    t_II = 10.0 ** (-gq / 10.0)
    t_IM = 1.0 - t_II
    t_DD = t_II
    t_DM = 1.0 - t_DD
    for i in range(1, rlen + 1):
        eps = 10.0 ** (-float(bq[i - 1]) / 10.0)
        pm = 1.0 - eps
        px = eps / 3.0
        for j in range(1, hlen + 1):
            pr = pm if read[i - 1] == hap[j - 1] else px
            M[i][j] = pr * (t_MM * M[i - 1][j - 1] + t_IM * I[i - 1][j - 1] + t_DM * D[i - 1][j - 1])
            I[i][j] = t_MI * M[i - 1][j] + t_II * I[i - 1][j]
            D[i][j] = t_MD * M[i][j - 1] + t_DD * D[i][j - 1]
    s = sum(M[rlen][j] + I[rlen][j] for j in range(1, hlen + 1))
    return math.log10(s) - math.log10(scale)


def test_bioinformatics():
    print("\n[1] Genomics / Sequencing Alignment (Parabricks-style)")
    rng = np.random.default_rng(2026)
    bases = np.array(list("ACGT"))

    queries = [
        "ACGTACGTACGTACGTTTGGCCAATTGGCCAA",
        "ACGTACGTACGTAAACGTACGTACGTACGT",
        "ACGTACGTACGTACGTTGGCCAATTGGCCAA",
        "ACGTACGTCCGTACGTTTGGCCAATTGGCCAA",
    ]
    refs = [
        "TTTTACGTACGTACGTACGTTTGGCCAATTGGCCAAAA",
        "GGACGTACGTACGTACGTACGTACGTACGTCC",
        "TTTTACGTACGTACGTACGTTTGGCCAATTGGCCAAAA",
        "TTTTACGTACGTACGTACGTTTGGCCAATTGGCCAAAA",
    ]
    sw_res = aura.bio_sw_affine_batch(queries, refs, match=2, mismatch=4, gap_open=6, gap_extend=1)
    for idx, (q, r) in enumerate(zip(queries, refs)):
        ref_sc = py_sw_affine_score(q, r, 2, 4, 6, 1)
        assert sw_res["scores"][idx] == ref_sc
    print(f"  Smith-Waterman Gotoh (4 pairs): 100% exact score match vs reference DP, CIGARs={sw_res['cigars']}")

    ref_len = 50000
    genome = "".join(rng.choice(bases, size=ref_len))
    n_reads = 500
    read_len = 100
    true_pos, reads = [], []
    for _ in range(n_reads):
        p = int(rng.integers(200, ref_len - 200 - read_len))
        seq = list(genome[p:p + read_len])
        for _ in range(2):
            pos_m = int(rng.integers(5, read_len - 5))
            seq[pos_m] = [b for b in "ACGT" if b != seq[pos_m]][0]
        if rng.random() < 0.5:
            pos_i = int(rng.integers(20, read_len - 20))
            if rng.random() < 0.5:
                seq.insert(pos_i, "A")
                seq = seq[:read_len]
            else:
                seq.pop(pos_i)
                seq.append(genome[p + read_len])
        reads.append("".join(seq))
        true_pos.append(p)

    t0 = time.perf_counter()
    aln = aura.bio_fm_align_batch(genome, reads, seed_len=15, seed_step=5)
    dt_fm = (time.perf_counter() - t0) * 1e3
    hits = sum(1 for tp, ep in zip(true_pos, aln["pos"]) if abs(int(ep) - tp) <= 2)
    acc = hits / n_reads * 100.0
    mean_mq = float(np.mean(aln["mapq"]))
    print(f"  FM-Index Seed-and-Extend (50 kb ref, 500x100 bp reads, {dt_fm:.1f} ms, "
          f"{n_reads / (dt_fm / 1e3):.0f} reads/s): exact locus recovery={hits}/{n_reads} ({acc:.1f}%), "
          f"mean MAPQ={mean_mq:.1f}, sample CIGAR={aln['cigars'][0]}")
    assert acc >= 99.0 and mean_mq >= 55.0

    hap_true = "ACGTACGTACGTTTGGCCAATTGGCCAACGTACGTACGTACGTACGT"
    hap_snp  = "ACGTACGTACGTTTGACCAATTGGCCAACGTACGTACGTACGTACGT"
    hap_del  = "ACGTACGTACGTTTGGCCAA" + "CCAACGTACGTACGTACGTACGT"
    r1 = "CGTACGTTTGGCCAATTGGCCAACGTACGT"
    r2 = "CGTACGTTTGACCAATTGGCCAACGTACGT"
    bq1 = np.full(len(r1), 30, dtype=np.uint8)
    bq2 = np.full(len(r2), 30, dtype=np.uint8)

    t0 = time.perf_counter()
    ll = aura.bio_pairhmm_batch([r1, r2], [bq1, bq2], [hap_true, hap_snp, hap_del])
    dt_ph = (time.perf_counter() - t0) * 1e3
    max_err = 0.0
    for ri, (rd, bq) in enumerate([(r1, bq1), (r2, bq2)]):
        for hi, hp in enumerate([hap_true, hap_snp, hap_del]):
            ref_ll = py_pairhmm(rd, bq, hp)
            max_err = max(max_err, abs(ll[ri, hi] - ref_ll))
    print(f"  GATK Pair-HMM (2 reads x 3 haps, {dt_ph:.2f} ms): "
          f"max|log10L - ref|={max_err:.2e}, "
          f"r1->true={ll[0,0]:.3f} vs snp={ll[0,1]:.3f} vs del={ll[0,2]:.3f}")
    assert max_err < 1e-11
    assert ll[0, 0] > ll[0, 1] + 2.0 and ll[0, 0] > ll[0, 2] + 5.0
    assert ll[1, 1] > ll[1, 0] + 2.0


def test_ct_reconstruction():
    print("\n[2] CT Reconstruction (Radon Forward, FBP, Sparse-View SART+TV)")
    phantom = make_shepp_logan(128)
    n_det = 185

    angles_180 = np.linspace(0.0, math.pi, 180, endpoint=False)
    t0 = time.perf_counter()
    sino_180 = aura.ct_radon_2d(phantom, angles_180, n_det=n_det)
    t1 = time.perf_counter()
    rec_fbp = aura.ct_fbp_2d(sino_180, angles_180, n=128, filter_type=0)
    t2 = time.perf_counter()
    rec_fbp_clip = np.clip(rec_fbp, 0.0, 1.0)
    p_fbp = psnr(phantom, rec_fbp_clip)
    corr_fbp = float(np.corrcoef(phantom.ravel(), rec_fbp_clip.ravel())[0, 1])
    print(f"  CT Full-View (128x128, 180 angles): Radon={(t1-t0)*1e3:.1f} ms, FBP={(t2-t1)*1e3:.1f} ms, "
          f"PSNR={p_fbp:.2f} dB, corr={corr_fbp:.4f}")
    assert p_fbp > 24.5 and corr_fbp > 0.96

    angles_36 = np.linspace(0.0, math.pi, 36, endpoint=False)
    sino_36 = aura.ct_radon_2d(phantom, angles_36, n_det=n_det)
    rec_fbp36 = np.clip(aura.ct_fbp_2d(sino_36, angles_36, n=128, filter_type=1), 0.0, 1.0)
    p_fbp36 = psnr(phantom, rec_fbp36)

    t0 = time.perf_counter()
    rec_sart = aura.ct_sart_2d(sino_36, angles_36, n=128, n_iters=20, relax=0.6, tv_lambda=0.004, non_negative=True)
    dt_sart = (time.perf_counter() - t0) * 1e3
    p_sart = psnr(phantom, np.clip(rec_sart, 0.0, 1.0))
    print(f"  CT Sparse-View (128x128, 36 angles): FBP PSNR={p_fbp36:.2f} dB vs "
          f"SART+TV (20 iters, {dt_sart:.1f} ms) PSNR={p_sart:.2f} dB (gain +{p_sart - p_fbp36:.2f} dB)")
    assert p_sart > p_fbp36 + 2.5 and p_sart > 24.5


def test_mri_reconstruction():
    print("\n[3] MRI Reconstruction (4x Compressed Sensing FISTA+TV & 4-Coil CG-SENSE)")
    phantom = make_shepp_logan(128)
    ny, nx = phantom.shape

    kfull = np.fft.fft2(phantom, norm="ortho")
    rng = np.random.default_rng(123)
    fy = np.fft.fftfreq(ny)
    fx = np.fft.fftfreq(nx)
    FX, FY = np.meshgrid(fx, fy)
    R = np.sqrt(FX ** 2 + FY ** 2)
    prob = np.clip(0.10 + 0.90 * np.exp(-(R / 0.14) ** 2), 0.0, 1.0)
    mask = (rng.random((ny, nx)) < prob).astype(np.uint8)
    mask[R < 0.06] = 1
    sample_rate = float(np.mean(mask)) * 100.0

    k_under = kfull * mask
    zf_img = np.abs(np.fft.ifft2(k_under, norm="ortho"))
    p_zf = psnr(phantom, zf_img)

    t0 = time.perf_counter()
    cs_img = aura.mri_cs_fista_2d(k_under, mask, tv_lambda=0.008, n_iters=60, tv_iters=15)
    dt_cs = (time.perf_counter() - t0) * 1e3
    p_cs = psnr(phantom, np.abs(cs_img))
    print(f"  CS-MRI FISTA+TV (128x128, {sample_rate:.1f}% k-space, 60 iters, {dt_cs:.1f} ms): "
          f"Zero-Filled PSNR={p_zf:.2f} dB -> CS-MRI PSNR={p_cs:.2f} dB (gain +{p_cs - p_zf:.2f} dB)")
    assert p_cs > p_zf + 6.0 and p_cs > 26.0

    yy, xx = np.mgrid[:ny, :nx]
    yn = (yy - ny / 2.0) / (ny / 2.0)
    xn = (xx - nx / 2.0) / (nx / 2.0)
    centers = [(-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7), (0.7, 0.7)]
    sens = np.zeros((4, ny, nx), dtype=np.complex128)
    for c, (cx, cy) in enumerate(centers):
        amp = np.exp(-0.6 * ((xn - cx) ** 2 + (yn - cy) ** 2))
        phase = np.exp(1j * (0.5 * c * xn - 0.4 * c * yn))
        sens[c] = amp * phase
    sos = np.sqrt(np.sum(np.abs(sens) ** 2, axis=0))
    sens /= sos[None, :, :]

    mask_2x = np.zeros((ny, nx), dtype=np.uint8)
    mask_2x[::2, :] = 1
    k_coils = np.zeros((4, ny, nx), dtype=np.complex128)
    for c in range(4):
        k_coils[c] = np.fft.fft2(sens[c] * phantom, norm="ortho") * mask_2x

    aliased_sos = np.sqrt(np.sum(np.abs(np.fft.ifft2(k_coils, norm="ortho")) ** 2, axis=0))
    p_alias = psnr(phantom, aliased_sos)

    t0 = time.perf_counter()
    sense_img, iters = aura.mri_sense_cg_2d(k_coils, sens, mask_2x, reg_lambda=1e-4, max_iter=50, tol=1e-6)
    dt_sense = (time.perf_counter() - t0) * 1e3
    p_sense = psnr(phantom, np.abs(sense_img))
    print(f"  4-Coil CG-SENSE (128x128, R=2x Cartesian, {iters} CG iters, {dt_sense:.1f} ms): "
          f"Aliased SOS PSNR={p_alias:.2f} dB -> CG-SENSE PSNR={p_sense:.2f} dB (gain +{p_sense - p_alias:.2f} dB)")
    assert p_sense > 35.0 and p_sense > p_alias + 15.0


if __name__ == "__main__":
    test_bioinformatics()
    test_ct_reconstruction()
    test_mri_reconstruction()
    print("\n" + "=" * 76)
    print("ALL AURA v0.7 BIOINFORMATICS & CT/MRI RECONSTRUCTION BENCHMARKS PASSED!")
