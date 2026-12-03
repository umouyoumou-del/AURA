/*
 * AURA v0.5 Physics & HPC Simulation Kernels (MD, CFD, FEA, Seismic RTM/FWI)
 *
 * All kernels are FP64, zero external dependencies, OpenMP-parallel, and
 * reuse AURA v0.4 sparse Krylov solvers (aura_cg_csr_f64) where applicable.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static inline int get_nthreads() {
    aura_info_t info;
    aura_info(&info);
    return info.active_threads > 0 ? info.active_threads : 1;
}

static inline double min_image(double d, double L) {
    if (L > 0.0) {
        d -= L * std::round(d / L);
    }
    return d;
}

static inline double wrap_coord(double x, double L) {
    if (L > 0.0) {
        x -= L * std::floor(x / L);
        if (x >= L) x -= L;
        if (x < 0.0) x += L;
    }
    return x;
}

/* ============================================================================
 * CFD 1D Euler HLLC Helper
 * ============================================================================ */
static inline double minmod(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (std::fabs(a) < std::fabs(b)) ? a : b;
}

static void hllc_flux_1d(
    double rL, double uL, double pL,
    double rR, double uR, double pR,
    double gamma,
    double& f0, double& f1, double& f2) {
    const double gm1 = gamma - 1.0;
    const double aL = std::sqrt(std::max(1e-14, gamma * pL / rL));
    const double aR = std::sqrt(std::max(1e-14, gamma * pR / rR));
    const double EL = pL / gm1 + 0.5 * rL * uL * uL;
    const double ER = pR / gm1 + 0.5 * rR * uR * uR;

    /* Einfeldt / Davis wave speed estimates */
    const double SL = std::min(uL - aL, uR - aR);
    const double SR = std::max(uL + aL, uR + aR);

    if (SL >= 0.0) {
        f0 = rL * uL;
        f1 = rL * uL * uL + pL;
        f2 = uL * (EL + pL);
        return;
    }
    if (SR <= 0.0) {
        f0 = rR * uR;
        f1 = rR * uR * uR + pR;
        f2 = uR * (ER + pR);
        return;
    }

    const double denom = rL * (SL - uL) - rR * (SR - uR);
    const double Sstar = (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) /
                         ((std::fabs(denom) > 1e-15) ? denom : 1e-15);

    if (Sstar >= 0.0) {
        const double factor = rL * (SL - uL) / (SL - Sstar);
        const double u0s = factor;
        const double u1s = factor * Sstar;
        const double u2s = factor * (EL / rL + (Sstar - uL) * (Sstar + pL / (rL * (SL - uL))));
        const double fl0 = rL * uL;
        const double fl1 = rL * uL * uL + pL;
        const double fl2 = uL * (EL + pL);
        f0 = fl0 + SL * (u0s - rL);
        f1 = fl1 + SL * (u1s - rL * uL);
        f2 = fl2 + SL * (u2s - EL);
    } else {
        const double factor = rR * (SR - uR) / (SR - Sstar);
        const double u0s = factor;
        const double u1s = factor * Sstar;
        const double u2s = factor * (ER / rR + (Sstar - uR) * (Sstar + pR / (rR * (SR - uR))));
        const double fr0 = rR * uR;
        const double fr1 = rR * uR * uR + pR;
        const double fr2 = uR * (ER + pR);
        f0 = fr0 + SR * (u0s - rR);
        f1 = fr1 + SR * (u1s - rR * uR);
        f2 = fr2 + SR * (u2s - ER);
    }
}

/* Sparse COO->CSR assembler helper for FEA */
struct CSRMatrix {
    int n = 0;
    std::vector<int32_t> indptr;
    std::vector<int32_t> indices;
    std::vector<double> data;
};

static CSRMatrix assemble_csr(int n, const std::vector<std::map<int, double>>& rows) {
    CSRMatrix M;
    M.n = n;
    M.indptr.resize(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        M.indptr[i + 1] = M.indptr[i] + (int32_t)rows[i].size();
    }
    M.indices.reserve(M.indptr[n]);
    M.data.reserve(M.indptr[n]);
    for (int i = 0; i < n; ++i) {
        for (const auto& kv : rows[i]) {
            M.indices.push_back(kv.first);
            M.data.push_back(kv.second);
        }
    }
    return M;
}

static void apply_dirichlet_sym(
    std::vector<std::map<int, double>>& Krows,
    std::vector<double>& rhs,
    const int32_t* bc_dofs,
    const double* bc_vals,
    int n_bc) {
    const int ndof = (int)Krows.size();
    std::vector<uint8_t> is_bc(ndof, 0);
    std::vector<double> bc_map(ndof, 0.0);
    for (int k = 0; k < n_bc; ++k) {
        int d = bc_dofs[k];
        if (d >= 0 && d < ndof) {
            is_bc[d] = 1;
            bc_map[d] = bc_vals ? bc_vals[k] : 0.0;
        }
    }
    /* Subtract known Dirichlet contributions from free rows */
    for (int i = 0; i < ndof; ++i) {
        if (is_bc[i]) continue;
        for (auto it = Krows[i].begin(); it != Krows[i].end(); ) {
            int j = it->first;
            if (is_bc[j]) {
                rhs[i] -= it->second * bc_map[j];
                it = Krows[i].erase(it);
            } else {
                ++it;
            }
        }
    }
    /* Replace Dirichlet rows with identity */
    for (int i = 0; i < ndof; ++i) {
        if (is_bc[i]) {
            Krows[i].clear();
            Krows[i][i] = 1.0;
            rhs[i] = bc_map[i];
        }
    }
}

} /* anonymous namespace */

extern "C" {

/* ============================================================================
 * 1. Molecular Dynamics (MD — GROMACS / AMBER Non-Bonded + Velocity-Verlet)
 * ============================================================================ */

AURA_API int aura_md_lj_coulomb_forces(
    int n,
    const double* pos,
    const double* charges,
    const double box[3],
    double sigma,
    double eps,
    double rcut,
    double coulomb_k,
    double* forces,
    double* out_pe,
    double* out_virial) {
    if (n <= 0 || !pos || !forces || rcut <= 0.0) return -1;

    const double Lx = box ? box[0] : 0.0;
    const double Ly = box ? box[1] : 0.0;
    const double Lz = box ? box[2] : 0.0;
    const double rc2 = rcut * rcut;
    const double sig2 = sigma * sigma;
    const double inv_rc = 1.0 / rcut;
    const double sr2_c = sig2 * inv_rc * inv_rc;
    const double sr6_c = sr2_c * sr2_c * sr2_c;
    const double lj_shift = 4.0 * eps * (sr6_c * sr6_c - sr6_c);

    std::memset(forces, 0, (size_t)n * 3 * sizeof(double));
    const int nthreads = get_nthreads();

    /* Use O(N) 3D Cell-List when periodic box has >= 3 cells per axis */
    const bool use_cell_list = (Lx >= 3.0 * rcut && Ly >= 3.0 * rcut && Lz >= 3.0 * rcut && n >= 64);

    double total_pe = 0.0;
    double total_vir = 0.0;

    if (use_cell_list) {
        const int nx = std::max(3, (int)std::floor(Lx / rcut));
        const int ny = std::max(3, (int)std::floor(Ly / rcut));
        const int nz = std::max(3, (int)std::floor(Lz / rcut));
        const int ncells = nx * ny * nz;
        const double inv_cx = (double)nx / Lx;
        const double inv_cy = (double)ny / Ly;
        const double inv_cz = (double)nz / Lz;

        std::vector<int> head(ncells, -1);
        std::vector<int> next(n, -1);
        std::vector<int> atom_cell(n, 0);

        for (int i = 0; i < n; ++i) {
            int cx = (int)(wrap_coord(pos[3 * i + 0], Lx) * inv_cx);
            int cy = (int)(wrap_coord(pos[3 * i + 1], Ly) * inv_cy);
            int cz = (int)(wrap_coord(pos[3 * i + 2], Lz) * inv_cz);
            if (cx >= nx) cx = nx - 1;
            if (cy >= ny) cy = ny - 1;
            if (cz >= nz) cz = nz - 1;
            int cid = (cz * ny + cy) * nx + cx;
            atom_cell[i] = cid;
            next[i] = head[cid];
            head[cid] = i;
        }

        #pragma omp parallel for schedule(static) num_threads(nthreads) reduction(+:total_pe, total_vir)
        for (int i = 0; i < n; ++i) {
            const double xi = pos[3 * i + 0];
            const double yi = pos[3 * i + 1];
            const double zi = pos[3 * i + 2];
            const double qi = charges ? charges[i] : 0.0;
            const int cid = atom_cell[i];
            const int cz = cid / (nx * ny);
            const int rem = cid % (nx * ny);
            const int cy = rem / nx;
            const int cx = rem % nx;

            double fx = 0.0, fy = 0.0, fz = 0.0;
            double pe_i = 0.0, vir_i = 0.0;

            for (int dz = -1; dz <= 1; ++dz) {
                const int nz_id = (cz + dz + nz) % nz;
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny_id = (cy + dy + ny) % ny;
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx_id = (cx + dx + nx) % nx;
                        const int ncid = (nz_id * ny + ny_id) * nx + nx_id;
                        for (int j = head[ncid]; j != -1; j = next[j]) {
                            if (j == i) continue;
                            const double rx = min_image(xi - pos[3 * j + 0], Lx);
                            const double ry = min_image(yi - pos[3 * j + 1], Ly);
                            const double rz = min_image(zi - pos[3 * j + 2], Lz);
                            const double r2 = rx * rx + ry * ry + rz * rz;
                            if (r2 >= rc2 || r2 < 1e-18) continue;

                            const double inv_r2 = 1.0 / r2;
                            const double sr2 = sig2 * inv_r2;
                            const double sr6 = sr2 * sr2 * sr2;
                            const double sr12 = sr6 * sr6;
                            double fmag_over_r = 24.0 * eps * inv_r2 * (2.0 * sr12 - sr6);
                            double pair_pe = 4.0 * eps * (sr12 - sr6) - lj_shift;

                            if (charges && coulomb_k != 0.0) {
                                const double qq = coulomb_k * qi * charges[j];
                                if (qq != 0.0) {
                                    const double inv_r = std::sqrt(inv_r2);
                                    /* Shifted-force Coulomb (smooth at rcut) */
                                    fmag_over_r += qq * (inv_r * inv_r2 - inv_rc * inv_rc * inv_r);
                                    pair_pe += qq * (inv_r - inv_rc + (std::sqrt(r2) - rcut) * inv_rc * inv_rc);
                                }
                            }

                            fx += fmag_over_r * rx;
                            fy += fmag_over_r * ry;
                            fz += fmag_over_r * rz;
                            pe_i += 0.5 * pair_pe;
                            vir_i += 0.5 * fmag_over_r * r2;
                        }
                    }
                }
            }
            forces[3 * i + 0] = fx;
            forces[3 * i + 1] = fy;
            forces[3 * i + 2] = fz;
            total_pe += pe_i;
            total_vir += vir_i;
        }
    } else {
        /* Direct O(N^2) parallel force evaluation */
        #pragma omp parallel for schedule(static) num_threads(nthreads) reduction(+:total_pe, total_vir)
        for (int i = 0; i < n; ++i) {
            const double xi = pos[3 * i + 0];
            const double yi = pos[3 * i + 1];
            const double zi = pos[3 * i + 2];
            const double qi = charges ? charges[i] : 0.0;
            double fx = 0.0, fy = 0.0, fz = 0.0;
            double pe_i = 0.0, vir_i = 0.0;

            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                const double rx = min_image(xi - pos[3 * j + 0], Lx);
                const double ry = min_image(yi - pos[3 * j + 1], Ly);
                const double rz = min_image(zi - pos[3 * j + 2], Lz);
                const double r2 = rx * rx + ry * ry + rz * rz;
                if (r2 >= rc2 || r2 < 1e-18) continue;

                const double inv_r2 = 1.0 / r2;
                const double sr2 = sig2 * inv_r2;
                const double sr6 = sr2 * sr2 * sr2;
                const double sr12 = sr6 * sr6;
                double fmag_over_r = 24.0 * eps * inv_r2 * (2.0 * sr12 - sr6);
                double pair_pe = 4.0 * eps * (sr12 - sr6) - lj_shift;

                if (charges && coulomb_k != 0.0) {
                    const double qq = coulomb_k * qi * charges[j];
                    if (qq != 0.0) {
                        const double inv_r = std::sqrt(inv_r2);
                        fmag_over_r += qq * (inv_r * inv_r2 - inv_rc * inv_rc * inv_r);
                        pair_pe += qq * (inv_r - inv_rc + (std::sqrt(r2) - rcut) * inv_rc * inv_rc);
                    }
                }

                fx += fmag_over_r * rx;
                fy += fmag_over_r * ry;
                fz += fmag_over_r * rz;
                pe_i += 0.5 * pair_pe;
                vir_i += 0.5 * fmag_over_r * r2;
            }
            forces[3 * i + 0] = fx;
            forces[3 * i + 1] = fy;
            forces[3 * i + 2] = fz;
            total_pe += pe_i;
            total_vir += vir_i;
        }
    }

    if (out_pe) *out_pe = total_pe;
    if (out_virial) *out_virial = total_vir;
    return 0;
}

AURA_API int aura_md_verlet_step(
    int n,
    double* pos,
    double* vel,
    double* forces,
    const double* masses,
    const double* charges,
    const double box[3],
    double sigma,
    double eps,
    double rcut,
    double coulomb_k,
    double dt,
    double target_temp,
    double tau_t,
    aura_md_state_t* out_state) {
    if (n <= 0 || !pos || !vel || !forces || dt <= 0.0) return -1;

    const double half_dt = 0.5 * dt;
    const double Lx = box ? box[0] : 0.0;
    const double Ly = box ? box[1] : 0.0;
    const double Lz = box ? box[2] : 0.0;

    /* Half-kick velocity & drift position */
    for (int i = 0; i < n; ++i) {
        const double inv_m = masses ? (1.0 / masses[i]) : 1.0;
        const double a = half_dt * inv_m;
        vel[3 * i + 0] += a * forces[3 * i + 0];
        vel[3 * i + 1] += a * forces[3 * i + 1];
        vel[3 * i + 2] += a * forces[3 * i + 2];
        pos[3 * i + 0] = wrap_coord(pos[3 * i + 0] + dt * vel[3 * i + 0], Lx);
        pos[3 * i + 1] = wrap_coord(pos[3 * i + 1] + dt * vel[3 * i + 1], Ly);
        pos[3 * i + 2] = wrap_coord(pos[3 * i + 2] + dt * vel[3 * i + 2], Lz);
    }

    /* Recompute forces at new positions */
    double pe = 0.0, vir = 0.0;
    int rc = aura_md_lj_coulomb_forces(
        n, pos, charges, box, sigma, eps, rcut, coulomb_k, forces, &pe, &vir);
    if (rc != 0) return rc;

    /* Second half-kick + kinetic energy */
    double ke = 0.0;
    for (int i = 0; i < n; ++i) {
        const double m = masses ? masses[i] : 1.0;
        const double a = half_dt / m;
        vel[3 * i + 0] += a * forces[3 * i + 0];
        vel[3 * i + 1] += a * forces[3 * i + 1];
        vel[3 * i + 2] += a * forces[3 * i + 2];
        const double v2 = vel[3 * i + 0] * vel[3 * i + 0] +
                          vel[3 * i + 1] * vel[3 * i + 1] +
                          vel[3 * i + 2] * vel[3 * i + 2];
        ke += 0.5 * m * v2;
    }

    const int dof = std::max(1, 3 * n - 3);
    double temp = (2.0 * ke) / (double)dof;

    /* Optional Berendsen thermostat (reduced units k_B = 1) */
    if (target_temp > 0.0 && tau_t > 0.0 && temp > 1e-12) {
        const double lam2 = 1.0 + (dt / tau_t) * (target_temp / temp - 1.0);
        const double lam = std::sqrt(std::max(0.25, std::min(4.0, lam2)));
        for (int i = 0; i < 3 * n; ++i) vel[i] *= lam;
        ke *= lam * lam;
        temp *= lam * lam;
    }

    if (out_state) {
        out_state->kinetic_energy = ke;
        out_state->potential_energy = pe;
        out_state->total_energy = ke + pe;
        out_state->temperature = temp;
        const double vol = (Lx > 0.0 && Ly > 0.0 && Lz > 0.0) ? (Lx * Ly * Lz) : 1.0;
        out_state->pressure = (2.0 * ke + vir) / (3.0 * vol);
    }
    return 0;
}

/* ============================================================================
 * 2. Computational Fluid Dynamics (CFD — 2D Incompressible NS + 1D Euler HLLC)
 * ============================================================================ */

AURA_API int aura_cfd_ns2d_step(
    int nx, int ny,
    double dx, double dy,
    double dt, double nu, double rho,
    double lid_u,
    double* u, double* v, double* p,
    int poisson_iters,
    double* out_max_div) {
    if (nx < 4 || ny < 4 || !u || !v || !p || dx <= 0.0 || dy <= 0.0 || dt <= 0.0) return -1;

    const int N = nx * ny;
    const int nthreads = get_nthreads();
    std::vector<double> us(u, u + N);
    std::vector<double> vs(v, v + N);
    std::vector<double> rhs(N, 0.0);

    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;
    const double inv_dx2 = inv_dx * inv_dx;
    const double inv_dy2 = inv_dy * inv_dy;

    /* Step 1: Tentative velocity u*, v* (first-order upwind advection + central diffusion) */
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int j = 1; j < ny - 1; ++j) {
        for (int i = 1; i < nx - 1; ++i) {
            const int c = j * nx + i;
            const double uc = u[c], vc = v[c];
            const double dudx = (uc >= 0.0) ? (uc - u[c - 1]) * inv_dx : (u[c + 1] - uc) * inv_dx;
            const double dudy = (vc >= 0.0) ? (uc - u[c - nx]) * inv_dy : (u[c + nx] - uc) * inv_dy;
            const double dvdx = (uc >= 0.0) ? (vc - v[c - 1]) * inv_dx : (v[c + 1] - vc) * inv_dx;
            const double dvdy = (vc >= 0.0) ? (vc - v[c - nx]) * inv_dy : (v[c + nx] - vc) * inv_dy;

            const double lap_u = (u[c + 1] - 2.0 * uc + u[c - 1]) * inv_dx2 +
                                 (u[c + nx] - 2.0 * uc + u[c - nx]) * inv_dy2;
            const double lap_v = (v[c + 1] - 2.0 * vc + v[c - 1]) * inv_dx2 +
                                 (v[c + nx] - 2.0 * vc + v[c - nx]) * inv_dy2;

            us[c] = uc + dt * (-(uc * dudx + vc * dudy) + nu * lap_u);
            vs[c] = vc + dt * (-(uc * dvdx + vc * dvdy) + nu * lap_v);
        }
    }

    /* Enforce lid-driven cavity BCs on tentative velocity */
    for (int i = 0; i < nx; ++i) {
        us[i] = 0.0;                    vs[i] = 0.0;
        us[(ny - 1) * nx + i] = lid_u;  vs[(ny - 1) * nx + i] = 0.0;
    }
    for (int j = 0; j < ny; ++j) {
        us[j * nx] = 0.0;               vs[j * nx] = 0.0;
        us[j * nx + nx - 1] = 0.0;      vs[j * nx + nx - 1] = 0.0;
    }

    /* Step 2: Pressure Poisson RHS = (rho / dt) * div(u*) */
    const double coeff = rho / dt;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int j = 1; j < ny - 1; ++j) {
        for (int i = 1; i < nx - 1; ++i) {
            const int c = j * nx + i;
            rhs[c] = coeff * ((us[c + 1] - us[c - 1]) * 0.5 * inv_dx +
                              (vs[c + nx] - vs[c - nx]) * 0.5 * inv_dy);
        }
    }

    /* Red-Black SOR pressure Poisson solver */
    const double denom = 2.0 * (inv_dx2 + inv_dy2);
    const double omega = 1.65;
    const int nit = (poisson_iters > 0) ? poisson_iters : 80;
    for (int it = 0; it < nit; ++it) {
        for (int color = 0; color < 2; ++color) {
            #pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int j = 1; j < ny - 1; ++j) {
                int i_start = 1 + ((j + color) & 1);
                for (int i = i_start; i < nx - 1; i += 2) {
                    const int c = j * nx + i;
                    const double p_gs = ((p[c + 1] + p[c - 1]) * inv_dx2 +
                                         (p[c + nx] + p[c - nx]) * inv_dy2 - rhs[c]) / denom;
                    p[c] = (1.0 - omega) * p[c] + omega * p_gs;
                }
            }
        }
        /* Homogeneous Neumann pressure BCs, pin p[0,0]=0 to fix gauge */
        for (int i = 0; i < nx; ++i) {
            p[i] = p[nx + i];
            p[(ny - 1) * nx + i] = p[(ny - 2) * nx + i];
        }
        for (int j = 0; j < ny; ++j) {
            p[j * nx] = p[j * nx + 1];
            p[j * nx + nx - 1] = p[j * nx + nx - 2];
        }
        p[0] = 0.0;
    }

    /* Step 3: Velocity projection u^{n+1} = u* - (dt / rho) * grad(p) */
    const double dt_rho = dt / rho;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int j = 1; j < ny - 1; ++j) {
        for (int i = 1; i < nx - 1; ++i) {
            const int c = j * nx + i;
            u[c] = us[c] - dt_rho * (p[c + 1] - p[c - 1]) * 0.5 * inv_dx;
            v[c] = vs[c] - dt_rho * (p[c + nx] - p[c - nx]) * 0.5 * inv_dy;
        }
    }

    /* Re-apply Dirichlet wall BCs */
    for (int i = 0; i < nx; ++i) {
        u[i] = 0.0;                    v[i] = 0.0;
        u[(ny - 1) * nx + i] = lid_u;  v[(ny - 1) * nx + i] = 0.0;
    }
    for (int j = 0; j < ny; ++j) {
        u[j * nx] = 0.0;               v[j * nx] = 0.0;
        u[j * nx + nx - 1] = 0.0;      v[j * nx + nx - 1] = 0.0;
    }

    if (out_max_div) {
        double max_div = 0.0;
        for (int j = 2; j < ny - 2; ++j) {
            for (int i = 2; i < nx - 2; ++i) {
                const int c = j * nx + i;
                const double div = std::fabs((u[c + 1] - u[c - 1]) * 0.5 * inv_dx +
                                             (v[c + nx] - v[c - nx]) * 0.5 * inv_dy);
                if (div > max_div) max_div = div;
            }
        }
        *out_max_div = max_div;
    }
    return 0;
}

AURA_API int aura_cfd_euler1d_hllc_step(
    int n,
    double dx,
    double dt,
    double gamma,
    double* rho,
    double* mom,
    double* ener) {
    if (n < 4 || !rho || !mom || !ener || dx <= 0.0 || dt <= 0.0) return -1;

    const double gm1 = gamma - 1.0;
    std::vector<double> prim_r(n), prim_u(n), prim_p(n);
    for (int i = 0; i < n; ++i) {
        prim_r[i] = std::max(1e-12, rho[i]);
        prim_u[i] = mom[i] / prim_r[i];
        prim_p[i] = std::max(1e-12, gm1 * (ener[i] - 0.5 * prim_r[i] * prim_u[i] * prim_u[i]));
    }

    /* MUSCL slopes with minmod limiter */
    std::vector<double> sr(n, 0.0), su(n, 0.0), sp(n, 0.0);
    for (int i = 1; i < n - 1; ++i) {
        sr[i] = minmod(prim_r[i] - prim_r[i - 1], prim_r[i + 1] - prim_r[i]);
        su[i] = minmod(prim_u[i] - prim_u[i - 1], prim_u[i + 1] - prim_u[i]);
        sp[i] = minmod(prim_p[i] - prim_p[i - 1], prim_p[i + 1] - prim_p[i]);
    }

    /* Interface HLLC fluxes F_{i+1/2} for i = 0..n-2 */
    std::vector<double> F0(n - 1), F1(n - 1), F2(n - 1);
    for (int i = 0; i < n - 1; ++i) {
        const double rL = std::max(1e-12, prim_r[i] + 0.5 * sr[i]);
        const double uL = prim_u[i] + 0.5 * su[i];
        const double pL = std::max(1e-12, prim_p[i] + 0.5 * sp[i]);
        const double rR = std::max(1e-12, prim_r[i + 1] - 0.5 * sr[i + 1]);
        const double uR = prim_u[i + 1] - 0.5 * su[i + 1];
        const double pR = std::max(1e-12, prim_p[i + 1] - 0.5 * sp[i + 1]);
        hllc_flux_1d(rL, uL, pL, rR, uR, pR, gamma, F0[i], F1[i], F2[i]);
    }

    const double lam = dt / dx;
    for (int i = 1; i < n - 1; ++i) {
        rho[i]  -= lam * (F0[i] - F0[i - 1]);
        mom[i]  -= lam * (F1[i] - F1[i - 1]);
        ener[i] -= lam * (F2[i] - F2[i - 1]);
    }
    /* Transmissive (zero-gradient) boundary conditions */
    rho[0] = rho[1];       mom[0] = mom[1];       ener[0] = ener[1];
    rho[n - 1] = rho[n - 2]; mom[n - 1] = mom[n - 2]; ener[n - 1] = ener[n - 2];
    return 0;
}

/* ============================================================================
 * 3. Finite Element Analysis (FEA — 2D CST + 3D TET4 Linear Elasticity)
 * ============================================================================ */

AURA_API int aura_fea_solve_2d_tri(
    int n_nodes,
    const double* coords,
    int n_elems,
    const int32_t* elems,
    double young_E,
    double poisson_nu,
    double thickness,
    int plane_strain,
    const double* forces,
    int n_bc,
    const int32_t* bc_dofs,
    const double* bc_vals,
    double tol,
    int max_iter,
    double* out_disp,
    double* out_von_mises,
    int* out_iters) {
    if (n_nodes <= 0 || n_elems <= 0 || !coords || !elems || !forces || !out_disp) return -1;

    const int ndof = 2 * n_nodes;
    /* 3x3 constitutive matrix D */
    double D[3][3] = {{0.0}};
    if (plane_strain) {
        const double c = young_E / ((1.0 + poisson_nu) * (1.0 - 2.0 * poisson_nu));
        D[0][0] = c * (1.0 - poisson_nu); D[0][1] = c * poisson_nu;
        D[1][0] = c * poisson_nu;         D[1][1] = c * (1.0 - poisson_nu);
        D[2][2] = c * (1.0 - 2.0 * poisson_nu) * 0.5;
    } else {
        const double c = young_E / (1.0 - poisson_nu * poisson_nu);
        D[0][0] = c;               D[0][1] = c * poisson_nu;
        D[1][0] = c * poisson_nu;  D[1][1] = c;
        D[2][2] = c * (1.0 - poisson_nu) * 0.5;
    }

    std::vector<std::map<int, double>> Krows(ndof);
    for (int e = 0; e < n_elems; ++e) {
        const int n0 = elems[3 * e + 0];
        const int n1 = elems[3 * e + 1];
        const int n2 = elems[3 * e + 2];
        const double x0 = coords[2 * n0], y0 = coords[2 * n0 + 1];
        const double x1 = coords[2 * n1], y1 = coords[2 * n1 + 1];
        const double x2 = coords[2 * n2], y2 = coords[2 * n2 + 1];

        const double det2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        const double area = 0.5 * std::fabs(det2);
        if (area < 1e-18) return -1;

        const double inv2A = 1.0 / det2;
        const double b0 = (y1 - y2) * inv2A, b1 = (y2 - y0) * inv2A, b2 = (y0 - y1) * inv2A;
        const double c0 = (x2 - x1) * inv2A, c1 = (x0 - x2) * inv2A, c2 = (x1 - x0) * inv2A;

        double B[3][6] = {
            {b0, 0.0, b1, 0.0, b2, 0.0},
            {0.0, c0, 0.0, c1, 0.0, c2},
            {c0, b0, c1, b1, c2, b2}
        };

        /* DB = D * B (3x6) */
        double DB[3][6] = {{0.0}};
        for (int r = 0; r < 3; ++r)
            for (int j = 0; j < 6; ++j)
                for (int k = 0; k < 3; ++k)
                    DB[r][j] += D[r][k] * B[k][j];

        const int dofs[6] = {2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1};
        const double scale = thickness * area;
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                double val = 0.0;
                for (int k = 0; k < 3; ++k) val += B[k][i] * DB[k][j];
                Krows[dofs[i]][dofs[j]] += scale * val;
            }
        }
    }

    std::vector<double> rhs(forces, forces + ndof);
    apply_dirichlet_sym(Krows, rhs, bc_dofs, bc_vals, n_bc);
    CSRMatrix K = assemble_csr(ndof, Krows);

    std::memset(out_disp, 0, (size_t)ndof * sizeof(double));
    double res = 0.0;
    int iters = 0;
    int rc = aura_cg_csr_f64(
        ndof, K.indptr.data(), K.indices.data(), K.data.data(),
        rhs.data(), out_disp, tol > 0.0 ? tol : 1e-12,
        max_iter > 0 ? max_iter : 10000, &iters, &res);
    if (out_iters) *out_iters = iters;

    if (out_von_mises) {
        for (int e = 0; e < n_elems; ++e) {
            const int n0 = elems[3 * e + 0];
            const int n1 = elems[3 * e + 1];
            const int n2 = elems[3 * e + 2];
            const double x0 = coords[2 * n0], y0 = coords[2 * n0 + 1];
            const double x1 = coords[2 * n1], y1 = coords[2 * n1 + 1];
            const double x2 = coords[2 * n2], y2 = coords[2 * n2 + 1];
            const double det2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            const double inv2A = 1.0 / det2;
            const double b0 = (y1 - y2) * inv2A, b1 = (y2 - y0) * inv2A, b2 = (y0 - y1) * inv2A;
            const double c0 = (x2 - x1) * inv2A, c1 = (x0 - x2) * inv2A, c2 = (x1 - x0) * inv2A;
            const double ue[6] = {
                out_disp[2 * n0], out_disp[2 * n0 + 1],
                out_disp[2 * n1], out_disp[2 * n1 + 1],
                out_disp[2 * n2], out_disp[2 * n2 + 1]
            };
            const double eps_x = b0 * ue[0] + b1 * ue[2] + b2 * ue[4];
            const double eps_y = c0 * ue[1] + c1 * ue[3] + c2 * ue[5];
            const double gam_xy = c0 * ue[0] + b0 * ue[1] + c1 * ue[2] + b1 * ue[3] + c2 * ue[4] + b2 * ue[5];
            const double sx = D[0][0] * eps_x + D[0][1] * eps_y;
            const double sy = D[1][0] * eps_x + D[1][1] * eps_y;
            const double txy = D[2][2] * gam_xy;
            out_von_mises[e] = std::sqrt(std::max(0.0, sx * sx - sx * sy + sy * sy + 3.0 * txy * txy));
        }
    }
    return rc;
}

AURA_API int aura_fea_solve_3d_tet4(
    int n_nodes,
    const double* coords,
    int n_elems,
    const int32_t* elems,
    double young_E,
    double poisson_nu,
    const double* forces,
    int n_bc,
    const int32_t* bc_dofs,
    const double* bc_vals,
    double tol,
    int max_iter,
    double* out_disp,
    double* out_von_mises,
    int* out_iters) {
    if (n_nodes <= 0 || n_elems <= 0 || !coords || !elems || !forces || !out_disp) return -1;

    const int ndof = 3 * n_nodes;
    const double lam = young_E * poisson_nu / ((1.0 + poisson_nu) * (1.0 - 2.0 * poisson_nu));
    const double mu = young_E / (2.0 * (1.0 + poisson_nu));
    double D[6][6] = {{0.0}};
    D[0][0] = D[1][1] = D[2][2] = lam + 2.0 * mu;
    D[0][1] = D[0][2] = D[1][0] = D[1][2] = D[2][0] = D[2][1] = lam;
    D[3][3] = D[4][4] = D[5][5] = mu;

    std::vector<std::map<int, double>> Krows(ndof);

    /* Helper to compute shape function gradients dN_a/dx, dy, dz for TET4 */
    auto tet_grads = [](const double X[4][3], double dN[4][3], double& vol) -> bool {
        /* Jacobian of isoparametric map from ref tet (0,0,0),(1,0,0),(0,1,0),(0,0,1) */
        double J[3][3];
        for (int a = 0; a < 3; ++a) {
            for (int c = 0; c < 3; ++c) {
                J[a][c] = X[a + 1][c] - X[0][c];
            }
        }
        const double det =
            J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
            J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
            J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
        vol = std::fabs(det) / 6.0;
        if (vol < 1e-18) return false;
        const double inv = 1.0 / det;
        double Jinv[3][3];
        Jinv[0][0] =  (J[1][1] * J[2][2] - J[1][2] * J[2][1]) * inv;
        Jinv[0][1] = -(J[0][1] * J[2][2] - J[0][2] * J[2][1]) * inv;
        Jinv[0][2] =  (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * inv;
        Jinv[1][0] = -(J[1][0] * J[2][2] - J[1][2] * J[2][0]) * inv;
        Jinv[1][1] =  (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * inv;
        Jinv[1][2] = -(J[0][0] * J[1][2] - J[0][2] * J[1][0]) * inv;
        Jinv[2][0] =  (J[1][0] * J[2][1] - J[1][1] * J[2][0]) * inv;
        Jinv[2][1] = -(J[0][0] * J[2][1] - J[0][1] * J[2][0]) * inv;
        Jinv[2][2] =  (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * inv;

        /* dN_ref = [[-1,-1,-1], [1,0,0], [0,1,0], [0,0,1]] */
        for (int c = 0; c < 3; ++c) {
            dN[1][c] = Jinv[c][0];
            dN[2][c] = Jinv[c][1];
            dN[3][c] = Jinv[c][2];
            dN[0][c] = -(dN[1][c] + dN[2][c] + dN[3][c]);
        }
        return true;
    };

    for (int e = 0; e < n_elems; ++e) {
        int nd[4];
        double X[4][3];
        for (int a = 0; a < 4; ++a) {
            nd[a] = elems[4 * e + a];
            X[a][0] = coords[3 * nd[a] + 0];
            X[a][1] = coords[3 * nd[a] + 1];
            X[a][2] = coords[3 * nd[a] + 2];
        }
        double dN[4][3] = {{0.0}}, vol = 0.0;
        if (!tet_grads(X, dN, vol)) return -1;

        double B[6][12] = {{0.0}};
        for (int a = 0; a < 4; ++a) {
            const int c = 3 * a;
            const double gx = dN[a][0], gy = dN[a][1], gz = dN[a][2];
            B[0][c + 0] = gx;
            B[1][c + 1] = gy;
            B[2][c + 2] = gz;
            B[3][c + 0] = gy; B[3][c + 1] = gx;
            B[4][c + 1] = gz; B[4][c + 2] = gy;
            B[5][c + 0] = gz; B[5][c + 2] = gx;
        }
        double DB[6][12] = {{0.0}};
        for (int r = 0; r < 6; ++r)
            for (int j = 0; j < 12; ++j)
                for (int k = 0; k < 6; ++k)
                    DB[r][j] += D[r][k] * B[k][j];

        int dofs[12];
        for (int a = 0; a < 4; ++a) {
            dofs[3 * a + 0] = 3 * nd[a] + 0;
            dofs[3 * a + 1] = 3 * nd[a] + 1;
            dofs[3 * a + 2] = 3 * nd[a] + 2;
        }
        for (int i = 0; i < 12; ++i) {
            for (int j = 0; j < 12; ++j) {
                double val = 0.0;
                for (int k = 0; k < 6; ++k) val += B[k][i] * DB[k][j];
                Krows[dofs[i]][dofs[j]] += vol * val;
            }
        }
    }

    std::vector<double> rhs(forces, forces + ndof);
    apply_dirichlet_sym(Krows, rhs, bc_dofs, bc_vals, n_bc);
    CSRMatrix K = assemble_csr(ndof, Krows);

    std::memset(out_disp, 0, (size_t)ndof * sizeof(double));
    double res = 0.0;
    int iters = 0;
    int rc = aura_cg_csr_f64(
        ndof, K.indptr.data(), K.indices.data(), K.data.data(),
        rhs.data(), out_disp, tol > 0.0 ? tol : 1e-12,
        max_iter > 0 ? max_iter : 20000, &iters, &res);
    if (out_iters) *out_iters = iters;

    if (out_von_mises) {
        for (int e = 0; e < n_elems; ++e) {
            int nd[4];
            double X[4][3], ue[12];
            for (int a = 0; a < 4; ++a) {
                nd[a] = elems[4 * e + a];
                X[a][0] = coords[3 * nd[a] + 0];
                X[a][1] = coords[3 * nd[a] + 1];
                X[a][2] = coords[3 * nd[a] + 2];
                ue[3 * a + 0] = out_disp[3 * nd[a] + 0];
                ue[3 * a + 1] = out_disp[3 * nd[a] + 1];
                ue[3 * a + 2] = out_disp[3 * nd[a] + 2];
            }
            double dN[4][3] = {{0.0}}, vol = 0.0;
            tet_grads(X, dN, vol);
            double eps_v[6] = {0.0};
            for (int a = 0; a < 4; ++a) {
                const double gx = dN[a][0], gy = dN[a][1], gz = dN[a][2];
                const double ux = ue[3 * a], uy = ue[3 * a + 1], uz = ue[3 * a + 2];
                eps_v[0] += gx * ux;
                eps_v[1] += gy * uy;
                eps_v[2] += gz * uz;
                eps_v[3] += gy * ux + gx * uy;
                eps_v[4] += gz * uy + gy * uz;
                eps_v[5] += gz * ux + gx * uz;
            }
            double s[6] = {0.0};
            for (int r = 0; r < 6; ++r)
                for (int k = 0; k < 6; ++k)
                    s[r] += D[r][k] * eps_v[k];
            const double d01 = s[0] - s[1], d12 = s[1] - s[2], d20 = s[2] - s[0];
            out_von_mises[e] = std::sqrt(
                std::max(0.0, 0.5 * (d01 * d01 + d12 * d12 + d20 * d20) +
                              3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
        }
    }
    return rc;
}

/* ============================================================================
 * 4. Seismic Imaging (2D/3D 8th-Order Acoustic Wave + RTM Imaging Condition)
 * ============================================================================ */

AURA_API int aura_seismic_acoustic2d_step(
    int nx, int nz,
    double dx, double dz,
    double dt,
    const double* vel,
    const double* damp,
    const double* u_prev,
    const double* u_curr,
    double* u_next) {
    if (nx < 10 || nz < 10 || !vel || !u_prev || !u_curr || !u_next) return -1;

    /* 8th-order central finite-difference weights for d^2/dx^2 */
    constexpr double c0 = -205.0 / 72.0;
    constexpr double c1 =    8.0 / 5.0;
    constexpr double c2 =   -1.0 / 5.0;
    constexpr double c3 =    8.0 / 315.0;
    constexpr double c4 =   -1.0 / 560.0;

    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_dz2 = 1.0 / (dz * dz);
    const double dt2 = dt * dt;
    const int nthreads = get_nthreads();

    std::memset(u_next, 0, (size_t)nx * nz * sizeof(double));

    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int z = 4; z < nz - 4; ++z) {
        const double* row_p = u_prev + (size_t)z * nx;
        const double* row_c = u_curr + (size_t)z * nx;
        const double* row_v = vel    + (size_t)z * nx;
        const double* row_d = damp ? (damp + (size_t)z * nx) : nullptr;
        double* row_n = u_next + (size_t)z * nx;

        const double* zm1 = u_curr + (size_t)(z - 1) * nx;
        const double* zp1 = u_curr + (size_t)(z + 1) * nx;
        const double* zm2 = u_curr + (size_t)(z - 2) * nx;
        const double* zp2 = u_curr + (size_t)(z + 2) * nx;
        const double* zm3 = u_curr + (size_t)(z - 3) * nx;
        const double* zp3 = u_curr + (size_t)(z + 3) * nx;
        const double* zm4 = u_curr + (size_t)(z - 4) * nx;
        const double* zp4 = u_curr + (size_t)(z + 4) * nx;

        #pragma omp simd
        for (int x = 4; x < nx - 4; ++x) {
            const double uc = row_c[x];
            const double d2x = (c0 * uc +
                                c1 * (row_c[x - 1] + row_c[x + 1]) +
                                c2 * (row_c[x - 2] + row_c[x + 2]) +
                                c3 * (row_c[x - 3] + row_c[x + 3]) +
                                c4 * (row_c[x - 4] + row_c[x + 4])) * inv_dx2;
            const double d2z = (c0 * uc +
                                c1 * (zm1[x] + zp1[x]) +
                                c2 * (zm2[x] + zp2[x]) +
                                c3 * (zm3[x] + zp3[x]) +
                                c4 * (zm4[x] + zp4[x])) * inv_dz2;
            const double v2dt2 = row_v[x] * row_v[x] * dt2;
            double un = 2.0 * uc - row_p[x] + v2dt2 * (d2x + d2z);
            if (row_d) un *= row_d[x];
            row_n[x] = un;
        }
    }
    return 0;
}

AURA_API int aura_seismic_acoustic3d_step(
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double dt,
    const double* vel,
    const double* damp,
    const double* u_prev,
    const double* u_curr,
    double* u_next) {
    if (nx < 10 || ny < 10 || nz < 10 || !vel || !u_prev || !u_curr || !u_next) return -1;

    constexpr double c0 = -205.0 / 72.0;
    constexpr double c1 =    8.0 / 5.0;
    constexpr double c2 =   -1.0 / 5.0;
    constexpr double c3 =    8.0 / 315.0;
    constexpr double c4 =   -1.0 / 560.0;

    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_dy2 = 1.0 / (dy * dy);
    const double inv_dz2 = 1.0 / (dz * dz);
    const double dt2 = dt * dt;
    const size_t stride_y = (size_t)nx;
    const size_t stride_z = (size_t)nx * (size_t)ny;
    const int nthreads = get_nthreads();

    std::memset(u_next, 0, stride_z * (size_t)nz * sizeof(double));

    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int z = 4; z < nz - 4; ++z) {
        for (int y = 4; y < ny - 4; ++y) {
            const size_t base = (size_t)z * stride_z + (size_t)y * stride_y;
            const double* rp = u_prev + base;
            const double* rc = u_curr + base;
            const double* rv = vel    + base;
            const double* rd = damp ? (damp + base) : nullptr;
            double* rn = u_next + base;

            #pragma omp simd
            for (int x = 4; x < nx - 4; ++x) {
                const double uc = rc[x];
                const double d2x = (c0 * uc +
                                    c1 * (rc[x - 1] + rc[x + 1]) +
                                    c2 * (rc[x - 2] + rc[x + 2]) +
                                    c3 * (rc[x - 3] + rc[x + 3]) +
                                    c4 * (rc[x - 4] + rc[x + 4])) * inv_dx2;
                const double d2y = (c0 * uc +
                                    c1 * (rc[x - stride_y]     + rc[x + stride_y]) +
                                    c2 * (rc[x - 2 * stride_y] + rc[x + 2 * stride_y]) +
                                    c3 * (rc[x - 3 * stride_y] + rc[x + 3 * stride_y]) +
                                    c4 * (rc[x - 4 * stride_y] + rc[x + 4 * stride_y])) * inv_dy2;
                const double d2z = (c0 * uc +
                                    c1 * (rc[x - stride_z]     + rc[x + stride_z]) +
                                    c2 * (rc[x - 2 * stride_z] + rc[x + 2 * stride_z]) +
                                    c3 * (rc[x - 3 * stride_z] + rc[x + 3 * stride_z]) +
                                    c4 * (rc[x - 4 * stride_z] + rc[x + 4 * stride_z])) * inv_dz2;
                const double v2dt2 = rv[x] * rv[x] * dt2;
                double un = 2.0 * uc - rp[x] + v2dt2 * (d2x + d2y + d2z);
                if (rd) un *= rd[x];
                rn[x] = un;
            }
        }
    }
    return 0;
}

AURA_API void aura_seismic_rtm_correlate(
    int n_points,
    const double* src_wave,
    const double* rec_wave,
    double* image,
    double* illum) {
    if (n_points <= 0 || !src_wave || !rec_wave || !image) return;
    const int nthreads = get_nthreads();
    #pragma omp parallel for schedule(static) num_threads(nthreads) if(n_points >= 8192)
    for (int i = 0; i < n_points; ++i) {
        const double s = src_wave[i];
        image[i] += s * rec_wave[i];
        if (illum) illum[i] += s * s;
    }
}

} /* extern "C" */
