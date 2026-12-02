import math
import sys
import time
import numpy as np
from scipy import sparse

sys.path.insert(0, "python")
from aura import Aura

aura = Aura()
info = aura.info()
print(f"AURA Info: arch={info['arch']} isa={info['isa_name']} cores={info['logical_cores']} threads={info['active_threads']}")

rng = np.random.default_rng(42)

# 1. DGEMM
A = rng.standard_normal((128, 96))
B = rng.standard_normal((96, 112))
C0 = rng.standard_normal((128, 112))
C_ref = 1.7 * (A @ B) + 0.3 * C0
C_got = aura.dgemm(A, B, alpha=1.7, beta=0.3, out=C0.copy())
err_dgemm = np.max(np.abs(C_got - C_ref))
assert err_dgemm < 1e-12, f"dgemm err={err_dgemm}"

# DGEMM benchmark 512x512
Am = rng.standard_normal((512, 512))
Bm = rng.standard_normal((512, 512))
aura.dgemm(Am, Bm)
t0 = time.perf_counter()
for _ in range(3):
    aura.dgemm(Am, Bm)
dt = (time.perf_counter() - t0) / 3.0
gflops = 2.0 * (512 ** 3) / (dt * 1e9)
print(f"[PASS] DGEMM 128x96x112 max_err={err_dgemm:.2e} | 512^3={gflops:.2f} GFLOP/s ({dt*1e3:.2f} ms)")

# 2. LU Solve
M_lu = rng.standard_normal((64, 64)) + 5.0 * np.eye(64)
B_lu = rng.standard_normal((64, 4))
X_lu = aura.solve(M_lu, B_lu)
err_lu = np.max(np.abs(M_lu @ X_lu - B_lu))
assert err_lu < 1e-12, f"lu err={err_lu}"
print(f"[PASS] LU Solve 64x64 (4 RHS) max_res={err_lu:.2e}")

# 3. Cholesky
R_spd = rng.standard_normal((48, 48))
A_spd = R_spd.T @ R_spd + 2.0 * np.eye(48)
L_got = aura.cholesky(A_spd)
err_chol = np.max(np.abs(L_got @ L_got.T - A_spd))
assert err_chol < 1e-12, f"chol err={err_chol}"
print(f"[PASS] Cholesky 48x48 max_err={err_chol:.2e}")

# 4. QR & Least Squares
A_qr = rng.standard_normal((80, 32))
Q, R = aura.qr(A_qr)
err_qr = np.max(np.abs(Q @ R - A_qr))
err_orth = np.max(np.abs(Q.T @ Q - np.eye(32)))
b_ls = rng.standard_normal(80)
x_ls = aura.lstsq(A_qr, b_ls)
x_ls_ref = np.linalg.lstsq(A_qr, b_ls, rcond=None)[0]
err_ls = np.max(np.abs(x_ls - x_ls_ref))
assert err_qr < 1e-12 and err_orth < 1e-12 and err_ls < 1e-12
print(f"[PASS] QR & LstSq 80x32 recon={err_qr:.2e} orth={err_orth:.2e} lstsq={err_ls:.2e}")

# 5. Symmetric Eigendecomposition
S_mat = rng.standard_normal((40, 40))
S_sym = 0.5 * (S_mat + S_mat.T)
evals, evecs = aura.eigh(S_sym)
evals_ref, _ = np.linalg.eigh(S_sym)
err_eval = np.max(np.abs(evals - evals_ref))
err_evec = np.max(np.abs(S_sym @ evecs - evecs * evals[None, :]))
assert err_eval < 1e-12 and err_evec < 1e-12
print(f"[PASS] Symmetric Eigh 40x40 eval_err={err_eval:.2e} resid={err_evec:.2e}")

# 6. Thin SVD (tall & wide)
for shape in [(48, 24), (20, 44)]:
    A_svd = rng.standard_normal(shape)
    U, S, Vt = aura.svd(A_svd)
    S_ref = np.linalg.svd(A_svd, compute_uv=False)
    err_s = np.max(np.abs(S - S_ref))
    err_rec = np.max(np.abs((U * S[None, :]) @ Vt - A_svd))
    assert err_s < 1e-12 and err_rec < 1e-12
    print(f"[PASS] Thin SVD {shape} S_err={err_s:.2e} recon={err_rec:.2e}")

# 7. FFT 1D (power of 2 & prime Bluestein) + 2D FFT
for n in [1024, 389]:
    sig = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    f_got = aura.fft(sig, inverse=False)
    f_ref = np.fft.fft(sig)
    inv_got = aura.fft(f_got, inverse=True)
    err_f = np.max(np.abs(f_got - f_ref))
    err_i = np.max(np.abs(inv_got - sig))
    assert err_f < 1e-10 and err_i < 1e-12
    print(f"[PASS] FFT-1D n={n} fwd_err={err_f:.2e} roundtrip={err_i:.2e}")

img = rng.standard_normal((64, 45)) + 1j * rng.standard_normal((64, 45))
f2_got = aura.fft2(img)
err_f2 = np.max(np.abs(f2_got - np.fft.fft2(img)))
assert err_f2 < 1e-10
print(f"[PASS] FFT-2D 64x45 err={err_f2:.2e}")

# 8. Sparse CSR SpMV + 2D Poisson PCG + Non-symmetric GMRES
nx = 40
n_grid = nx * nx
diags_main = np.full(n_grid, 4.0)
off1 = np.full(n_grid - 1, -1.0)
off1[np.arange(1, n_grid) % nx == 0] = 0.0
offn = np.full(n_grid - nx, -1.0)
L2d = sparse.diags([offn, off1, diags_main, off1, offn], [-nx, -1, 0, 1, nx], format="csr")
b_pde = rng.standard_normal(n_grid)
y_spmv = aura.spmv_csr(L2d.indptr, L2d.indices, L2d.data, b_pde)
err_spmv = np.max(np.abs(y_spmv - L2d @ b_pde))
assert err_spmv < 1e-13

x_cg, cg_info = aura.cg_csr(L2d.indptr, L2d.indices, L2d.data, b_pde, tol=1e-12, max_iter=1000)
assert cg_info["converged"] and cg_info["rel_res"] < 1e-12
print(f"[PASS] Sparse 2D Poisson ({n_grid} DOF) SpMV_err={err_spmv:.2e} PCG iters={cg_info['iters']} res={cg_info['rel_res']:.2e}")

# Non-symmetric convection-diffusion CSR matrix for GMRES
conv = sparse.diags([np.full(n_grid - 1, 0.25)], [1], shape=(n_grid, n_grid), format="csr")
A_ns = (L2d + conv).tocsr()
x_gm, gm_info = aura.gmres_csr(A_ns.indptr, A_ns.indices, A_ns.data, b_pde, restart=30, tol=1e-11, max_iter=1000)
assert gm_info["converged"] and gm_info["rel_res"] < 1e-11
print(f"[PASS] Sparse Non-Sym GMRES(30) iters={gm_info['iters']} res={gm_info['rel_res']:.2e}")

# 9. Adaptive RK45 ODE (harmonic oscillator: y'' + y = 0 -> y(2pi) = [1, 0])
y_end, ode_info = aura.rk45(lambda t, y: [y[1], -y[0]], (0.0, 2.0 * math.pi), [1.0, 0.0], rtol=1e-11, atol=1e-13)
err_ode = np.max(np.abs(y_end - np.array([1.0, 0.0])))
assert ode_info["converged"] and err_ode < 1e-10
print(f"[PASS] RK45 Harmonic Oscillator (0..2pi) steps={ode_info['steps']} err={err_ode:.2e}")

# 10. Adaptive Gauss-Kronrod G7-K15 Quadrature: integral_0^pi sin(x) dx = 2
val, qerr = aura.quad(math.sin, 0.0, math.pi, tol=1e-13)
assert abs(val - 2.0) < 1e-13
print(f"[PASS] Gauss-Kronrod G7-K15 int_0^pi sin(x)dx err={abs(val-2.0):.2e} est_err={qerr:.2e}")

# 11. Compensated Statistics
xs = np.array([1e16, 1.0, -1e16, 2.0], dtype=np.float64)
st = aura.stats(xs)
assert abs(st["sum"] - 3.0) < 1e-12
print(f"[PASS] Neumaier/Welford Stats sum([1e16,1,-1e16,2])={st['sum']:.1f}")
print("\nALL AURA v0.4 SCIENTIFIC COMPUTING TESTS PASSED!")
