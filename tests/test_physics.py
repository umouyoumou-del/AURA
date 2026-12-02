import math
import sys
import time
import numpy as np

sys.path.insert(0, "python")
from aura import Aura

aura = Aura()
info = aura.info()
print(f"AURA v0.5 Physics Verification | arch={info['arch']} isa={info['isa_name']} threads={info['active_threads']}")

# ============================================================================
# 1. MD: 256-atom 3D FCC Lennard-Jones Fluid (Cell-List + Velocity-Verlet NVE)
# ============================================================================
nc = 4  # 4x4x4 FCC = 256 atoms
a_lat = 1.65  # reduced density ~ 0.89 (liquid Argon)
basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
pts = []
for ix in range(nc):
    for iy in range(nc):
        for iz in range(nc):
            for b in basis:
                pts.append((np.array([ix, iy, iz]) + b) * a_lat)
pos = np.ascontiguousarray(pts, dtype=np.float64)
box = np.array([nc * a_lat] * 3, dtype=np.float64)  # 6.60 (> 2.5*2, use rcut=2.1 for Cell-List)
rcut = 2.1
rng = np.random.default_rng(7)
vel = rng.normal(0.0, 0.6, size=pos.shape)
vel -= vel.mean(axis=0, keepdims=True)
vel = np.ascontiguousarray(vel, dtype=np.float64)

forces, pe0, vir0 = aura.md_lj_forces(pos, box, sigma=1.0, eps=1.0, rcut=rcut)
net_force = np.linalg.norm(forces.sum(axis=0))
assert net_force < 1e-11, f"Newton 3rd law violated: {net_force}"

e_hist = []
t0 = time.perf_counter()
n_steps = 200
for _ in range(n_steps):
    st = aura.md_verlet_step(pos, vel, forces, box, dt=0.002, sigma=1.0, eps=1.0, rcut=rcut)
    e_hist.append(st["total_e"])
dt_md = time.perf_counter() - t0
e_drift = abs(e_hist[-1] - e_hist[0]) / abs(e_hist[0])
assert e_drift < 1e-3, f"NVE energy drift too large: {e_drift}"
print(f"[PASS] MD (256-atom 3D LJ Cell-List, {n_steps} NVE steps): |sum F|={net_force:.2e}, "
      f"NVE drift={e_drift:.2e}, T={st['temp']:.3f}, {n_steps*len(pos)/dt_md/1e3:.1f}k atom-steps/s")

# ============================================================================
# 2A. CFD: 2D Incompressible Navier-Stokes Lid-Driven Cavity (Re=100)
# ============================================================================
nx, ny = 33, 33
dx = 1.0 / (nx - 1)
dy = 1.0 / (ny - 1)
u = np.zeros((ny, nx), dtype=np.float64)
v = np.zeros((ny, nx), dtype=np.float64)
p = np.zeros((ny, nx), dtype=np.float64)
t0 = time.perf_counter()
for _ in range(500):
    max_div = aura.cfd_ns2d_step(u, v, p, dx, dy, dt=0.002, nu=0.01, rho=1.0, lid_u=1.0, poisson_iters=120)
dt_ns = time.perf_counter() - t0
u_mid = u[:, nx // 2]
div_int = np.abs((u[3:-3, 4:-2] - u[3:-3, 2:-4])/(2*dx) + (v[4:-2, 3:-3] - v[2:-4, 3:-3])/(2*dy))
rms_div = float(np.sqrt(np.mean(div_int**2)))
assert rms_div < 0.05 and u_mid[-1] == 1.0 and np.min(u_mid) < -0.10, f"Cavity vortex check failed: min={np.min(u_mid)}, div={max_div}"
print(f"[PASS] CFD 2D Lid-Driven Cavity (33x33, Re=100, 500 steps): rms|div u|={rms_div:.2e}, "
      f"u_min(centerline)={np.min(u_mid):.4f}, {dt_ns*1e3:.1f} ms")

# ============================================================================
# 2B. CFD: 1D Compressible Euler Sod Shock Tube (HLLC + MUSCL-minmod)
# ============================================================================
n_sod = 400
dx_s = 1.0 / n_sod
xs = (np.arange(n_sod) + 0.5) * dx_s
gamma = 1.4
rho = np.where(xs < 0.5, 1.0, 0.125).astype(np.float64)
u_s = np.zeros(n_sod, dtype=np.float64)
p_s = np.where(xs < 0.5, 1.0, 0.1).astype(np.float64)
mom = (rho * u_s).copy()
ener = (p_s / (gamma - 1.0) + 0.5 * rho * u_s**2).copy()
t_sod = 0.0
dt_s = 0.0005
t0 = time.perf_counter()
while t_sod < 0.2 - 1e-12:
    aura.cfd_euler1d_hllc_step(rho, mom, ener, dx_s, dt_s, gamma=gamma)
    t_sod += dt_s
dt_eu = time.perf_counter() - t0
u_fin = mom / rho
p_fin = (gamma - 1.0) * (ener - 0.5 * rho * u_fin**2)
# Exact Sod analytical star-region values at t=0.2:
# Contact at x~0.685, Shock at x~0.850; x=0.60 is in left star region (rho~0.4263, u~0.9275, p~0.3031)
idx_star = int(0.60 * n_sod)
assert abs(rho[idx_star] - 0.4263) < 0.02, f"rho_star={rho[idx_star]}"
assert abs(u_fin[idx_star] - 0.9275) < 0.02, f"u_star={u_fin[idx_star]}"
assert abs(p_fin[idx_star] - 0.3031) < 0.015, f"p_star={p_fin[idx_star]}"
print(f"[PASS] CFD 1D Sod Shock Tube (HLLC+MUSCL, N=400, t=0.2): "
      f"rho*={rho[idx_star]:.4f} (ref 0.4263), u*={u_fin[idx_star]:.4f} (ref 0.9275), "
      f"p*={p_fin[idx_star]:.4f} (ref 0.3031), {dt_eu*1e3:.1f} ms")

# ============================================================================
# 3A. FEA: 2D Plane-Stress Cantilever Beam (CSR + AURA PCG)
# ============================================================================
L, H = 10.0, 1.0
nx_fe, ny_fe = 40, 4
xs_fe = np.linspace(0.0, L, nx_fe + 1)
ys_fe = np.linspace(0.0, H, ny_fe + 1)
coords2 = np.array([[x, y] for y in ys_fe for x in xs_fe], dtype=np.float64)
elems2 = []
for j in range(ny_fe):
    for i in range(nx_fe):
        n0 = j * (nx_fe + 1) + i
        n1 = n0 + 1
        n2 = n0 + (nx_fe + 1)
        n3 = n2 + 1
        elems2.append([n0, n1, n3])
        elems2.append([n0, n3, n2])
elems2 = np.array(elems2, dtype=np.int32)
E_mod, nu_mod, thick = 200e9, 0.3, 1.0
F_tip = -1e6
forces2 = np.zeros(2 * len(coords2), dtype=np.float64)
right_nodes = [j * (nx_fe + 1) + nx_fe for j in range(ny_fe + 1)]
for rn in right_nodes:
    forces2[2 * rn + 1] = F_tip / len(right_nodes)
bc_dofs2 = []
for j in range(ny_fe + 1):
    ln = j * (nx_fe + 1)
    bc_dofs2.extend([2 * ln, 2 * ln + 1])

t0 = time.perf_counter()
disp2, vm2, info2 = aura.fea_solve_2d_tri(coords2, elems2, E_mod, nu_mod, forces2, bc_dofs2, thickness=thick, max_iter=50000)
dt_fe2 = time.perf_counter() - t0
tip_y = np.mean([disp2[2 * rn + 1] for rn in right_nodes])
I_beam = thick * H**3 / 12.0
eb_ref = F_tip * L**3 / (3.0 * E_mod * I_beam)  # -0.02000 m
# CST elements are slightly stiffer in bending (~85-95% of EB at this mesh)
assert info2["converged"] and 0.75 * abs(eb_ref) < abs(tip_y) < 1.1 * abs(eb_ref), f"tip_y={tip_y}, ref={eb_ref}"
print(f"[PASS] FEA 2D Cantilever ({len(elems2)} CST elems, {2*len(coords2)} DOF): "
      f"tip_y={tip_y*1e3:.3f} mm (EB ref {eb_ref*1e3:.3f} mm), max_VM={vm2.max()/1e6:.2f} MPa, "
      f"CG iters={info2['iters']}, {dt_fe2*1e3:.1f} ms")

# ============================================================================
# 3B. FEA: 3D TET4 Uniaxial Tension Bar (Exact Machine-Precision Patch Test)
# ============================================================================
# 2x1x1 bar split into 2 unit cubes, each split into 6 tetrahedra (12 TET4)
coords3 = np.array([
    [0,0,0],[1,0,0],[2,0,0],
    [0,1,0],[1,1,0],[2,1,0],
    [0,0,1],[1,0,1],[2,0,1],
    [0,1,1],[1,1,1],[2,1,1],
], dtype=np.float64)
def idx3(ix, iy, iz): return iz * 6 + iy * 3 + ix
elems3 = []
for ix in range(2):
    v = [idx3(ix,0,0), idx3(ix+1,0,0), idx3(ix+1,1,0), idx3(ix,1,0),
         idx3(ix,0,1), idx3(ix+1,0,1), idx3(ix+1,1,1), idx3(ix,1,1)]
    # Kuhn 6-tet decomposition of cube
    elems3.extend([
        [v[0], v[1], v[2], v[6]],
        [v[0], v[2], v[3], v[6]],
        [v[0], v[3], v[7], v[6]],
        [v[0], v[7], v[4], v[6]],
        [v[0], v[4], v[5], v[6]],
        [v[0], v[5], v[1], v[6]],
    ])
elems3 = np.array(elems3, dtype=np.int32)
E3, nu3, sigma_x = 100e9, 0.3, 100e6
forces3 = np.zeros(3 * len(coords3), dtype=np.float64)
# Consistent nodal forces for uniform traction sigma_x on x=2 face (2 triangles sharing diagonal)
# Area of face = 1.0; vertices (2,0,0),(2,1,0),(2,1,1),(2,0,1)
# Split by diagonal (2,0,0)-(2,1,1): nodes (2,0,0) & (2,1,1) get 2/6, others get 1/6
forces3[3 * idx3(2,0,0)] = sigma_x * (1.0 / 3.0)
forces3[3 * idx3(2,1,1)] = sigma_x * (1.0 / 3.0)
forces3[3 * idx3(2,1,0)] = sigma_x * (1.0 / 6.0)
forces3[3 * idx3(2,0,1)] = sigma_x * (1.0 / 6.0)
# Minimal statically determinate Dirichlet BCs allowing free Poisson contraction
bc_dofs3 = [
    3*idx3(0,0,0), 3*idx3(0,1,0), 3*idx3(0,0,1), 3*idx3(0,1,1),  # ux = 0 on x=0 face
    3*idx3(0,0,0)+1, 3*idx3(0,0,1)+1,                            # uy = 0 on y=0,x=0 edge
    3*idx3(0,0,0)+2,                                             # uz = 0 at origin
]
disp3, vm3, info3 = aura.fea_solve_3d_tet4(coords3, elems3, E3, nu3, forces3, bc_dofs3)
ux_end = np.mean([disp3[3 * idx3(2, iy, iz)] for iy in (0, 1) for iz in (0, 1)])
uy_top = np.mean([disp3[3 * idx3(ix, 1, iz) + 1] for ix in (0, 1, 2) for iz in (0, 1)])
ux_ref = sigma_x * 2.0 / E3       # +0.002 m
uy_ref = -nu3 * sigma_x * 1.0 / E3  # -0.0003 m
err_ux = abs(ux_end - ux_ref)
err_uy = abs(uy_top - uy_ref)
err_vm = np.max(np.abs(vm3 - sigma_x)) / sigma_x
assert info3["converged"] and err_ux < 1e-12 and err_uy < 1e-12 and err_vm < 1e-10
print(f"[PASS] FEA 3D TET4 Patch Test (12 tets): ux_err={err_ux:.2e}, uy_poisson_err={err_uy:.2e}, "
      f"VM_rel_err={err_vm:.2e}, CG iters={info3['iters']}")

# ============================================================================
# 4. Seismic Imaging: 2D 8th-Order Acoustic RTM + 3D Wave Throughput
# ============================================================================
nx_s, nz_s = 121, 101
dx_s, dz_s = 10.0, 10.0
dt_w = 0.001  # CFL: 3500 * 0.001 / 10 = 0.35 (stable for 8th-order 2D)
nt_w = 500
reflector_z = 50  # depth = 500 m
vel_true = np.full((nz_s, nx_s), 2000.0, dtype=np.float64)
vel_true[reflector_z:, :] = 3500.0
vel_bg = np.full((nz_s, nx_s), 2000.0, dtype=np.float64)

# Sponge absorbing boundary (12-cell border)
damp = np.ones((nz_s, nx_s), dtype=np.float64)
nb = 12
for i in range(nb):
    w = math.exp(-0.015 * ((nb - i) / nb) ** 2 * 15.0)
    damp[i, :] *= w; damp[nz_s - 1 - i, :] *= w
    damp[:, i] *= w; damp[:, nx_s - 1 - i] *= w

# Ricker wavelet (f0 = 25 Hz)
f0 = 25.0
t_arr = np.arange(nt_w) * dt_w
tau = t_arr - 1.2 / f0
ricker = (1.0 - 2.0 * (math.pi * f0 * tau)**2) * np.exp(-(math.pi * f0 * tau)**2)

sx, sz = nx_s // 2, 15
rec_z = 15

def run_forward(vel_model, save_snaps=False):
    up = np.zeros((nz_s, nx_s), dtype=np.float64)
    uc = np.zeros((nz_s, nx_s), dtype=np.float64)
    un = np.zeros((nz_s, nx_s), dtype=np.float64)
    gather = np.zeros((nt_w, nx_s), dtype=np.float64)
    snaps = np.zeros((nt_w, nz_s, nx_s), dtype=np.float64) if save_snaps else None
    for it in range(nt_w):
        aura.seismic_acoustic2d_step(vel_model, up, uc, un, dx_s, dz_s, dt_w, damp=damp)
        un[sz, sx] += ricker[it]
        gather[it, :] = un[rec_z, :]
        if save_snaps:
            snaps[it] = un
        up, uc, un = uc, un, up
    return gather, snaps

t0 = time.perf_counter()
gather_true, _ = run_forward(vel_true, save_snaps=False)
gather_bg, src_snaps = run_forward(vel_bg, save_snaps=True)
gather_refl = gather_true - gather_bg  # isolate reflected wavefield

# Backward receiver propagation + RTM zero-lag cross-correlation imaging
rp = np.zeros((nz_s, nx_s), dtype=np.float64)
rc = np.zeros((nz_s, nx_s), dtype=np.float64)
rn = np.zeros((nz_s, nx_s), dtype=np.float64)
image = np.zeros((nz_s, nx_s), dtype=np.float64)
illum = np.zeros((nz_s, nx_s), dtype=np.float64)
for it in range(nt_w - 1, -1, -1):
    aura.seismic_acoustic2d_step(vel_bg, rp, rc, rn, dx_s, dz_s, dt_w, damp=damp)
    rn[rec_z, nb:nx_s-nb] += gather_refl[it, nb:nx_s-nb]
    aura.seismic_rtm_correlate(src_snaps[it], rn, image, illum)
    rp, rc, rn = rc, rn, rp
dt_rtm = time.perf_counter() - t0

# Normalize image by source illumination & inspect central trace below source
img_norm = image / (illum + 1e-12)
trace = np.abs(img_norm[25:85, sx])
peak_z = 25 + int(np.argmax(trace))
assert abs(peak_z - reflector_z) <= 2, f"RTM peak at z={peak_z*10}m, expected {reflector_z*10}m"

# 3D 8th-order acoustic propagator benchmark (64^3)
v3 = np.full((64, 64, 64), 2500.0, dtype=np.float64)
u3p = np.zeros_like(v3); u3c = np.zeros_like(v3); u3n = np.zeros_like(v3)
u3c[32, 32, 32] = 1.0
t0 = time.perf_counter()
for _ in range(10):
    aura.seismic_acoustic3d_step(v3, u3p, u3c, u3n, 10.0, 10.0, 10.0, 0.001)
    u3p, u3c, u3n = u3c, u3n, u3p
dt_3d = time.perf_counter() - t0
mpoints_s = (10 * 64**3) / dt_3d / 1e6
assert np.isfinite(u3c).all() and np.max(np.abs(u3c)) > 0.0
print(f"[PASS] Seismic 2D RTM (121x101, 500 steps): imaged reflector z={peak_z*10} m (true 500 m), "
      f"total RTM={dt_rtm*1e3:.1f} ms | 3D 8th-order (64^3)={mpoints_s:.1f} Mpts/s")
print("\nALL AURA v0.5 PHYSICS & HPC KERNEL TESTS PASSED!")
