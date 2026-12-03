#!/usr/bin/env python3
"""
End-to-end verification of AURA v0.7.0 init.ae CPU Control Plane (libaura_ctrl.so)
driving the native C99/C++ Data Plane (libaura.so) across all domains.
"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura

aura = Aura()
assert aura.ctrl_available(), "libaura_ctrl.so (compiled from init.ae) must be loaded"
ver = aura.ctrl_version()
print(f"Loaded init.ae control plane: version={ver}")
assert ver.endswith("-init.ae")

# 1. Scientific Krylov stopping
assert aura.ctrl_krylov_should_stop(1e-13, 1e-12, 10, 1000) is True
assert aura.ctrl_krylov_should_stop(1e-5, 1e-12, 10, 1000) is False
assert aura.ctrl_krylov_should_stop(1e-5, 1e-12, 1000, 1000) is True

# 2. MD PME grid planner from init.ae -> drives libaura.so aura_md_pme_forces
g = aura.ctrl_md_pme_grid(4.0, 0.125)
print(f"  [MD] init.ae ctrl_md_pme_grid(L=4.0, h=0.125) -> {g}^3 mesh")
assert g == 32

# 3. CFD adaptive CFL dt from init.ae
dt_cfl = aura.ctrl_cfd_cfl_dt(10.0 / 48.0, 10.0 / 48.0, 1.5, 1.5, 1.2, 0.45)
print(f"  [CFD] init.ae ctrl_cfd_cfl_dt -> dt={dt_cfl:.5f}")
assert 0.01 < dt_cfl < 0.05

# 4. FEA Newton-Raphson convergence check from init.ae
assert aura.ctrl_fea_nr_converged(1e-11, 100.0, 1e-10, 3, 30) is True
assert aura.ctrl_fea_nr_converged(1e-4, 100.0, 1e-10, 3, 30) is False

# 5. Seismic FWI backtracking step planner from init.ae
s0 = aura.ctrl_fwi_step_size(10.0, 120.0, 0)
s2 = aura.ctrl_fwi_step_size(10.0, 120.0, 2)
print(f"  [Seismic FWI] init.ae ctrl_fwi_step_size -> level0={s0:.2f}, level2={s2:.2f}")
assert abs(s0 - 12.0) < 1e-12 and abs(s2 - 3.0) < 1e-12

# 6. Parabricks Genomics MAPQ & QC gate from init.ae
mq_uniq = aura.ctrl_bio_mapq(190, 0, 2)
mq_amb = aura.ctrl_bio_mapq(190, 184, 2)
print(f"  [Bio] init.ae ctrl_bio_mapq -> unique={mq_uniq}, close_2nd={mq_amb}")
assert mq_uniq == 60 and mq_amb == 18
assert aura.ctrl_bio_pass_qc(190, mq_uniq) is True
assert aura.ctrl_bio_pass_qc(190, mq_amb) is False

# 7. CT full-view vs sparse-view auto planner from init.ae -> drives libaura.so FBP/SART
assert aura.ctrl_ct_plan_mode(180, 128) == 0  # full-view -> FBP
assert aura.ctrl_ct_plan_mode(36, 128) == 1   # sparse-view -> SART+TV

# End-to-end auto CT reconstruction driven by init.ae control plane
n = 64
coords = np.linspace(-1.0, 1.0, n)
X, Y = np.meshgrid(coords, coords)
phantom = ((X ** 2 + Y ** 2) < 0.6 ** 2).astype(np.float64)
angles_sparse = np.linspace(0.0, math.pi, 24, endpoint=False)
sino = aura.ct_radon_2d(phantom, angles_sparse)
rec, mode_used = aura.ct_reconstruct_auto(sino, angles_sparse, n=n)
print(f"  [CT Auto] init.ae selected mode='{mode_used}' for 24 views on {n}x{n}, mean(rec)={rec.mean():.3f}")
assert mode_used == "sart_tv"

# 8. MRI FISTA Nesterov momentum schedule from init.ae
t1 = aura.ctrl_mri_fista_next_t(1.0)
t1_ex = 0.5 * (1.0 + math.sqrt(5.0))
print(f"  [MRI FISTA] init.ae ctrl_mri_fista_next_t(1.0) -> {t1:.15f} (exact {t1_ex:.15f}, err={abs(t1-t1_ex):.2e})")
assert abs(t1 - t1_ex) < 1e-14

print("\nALL AURA v0.7.0 init.ae CONTROL-PLANE + DATA-PLANE INTEGRATION TESTS PASSED!")
