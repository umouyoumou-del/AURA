/*
 * AURA v0.6 Industrial Physics & HPC Simulation Kernels
 *
 * 1. MD:      3D FFT, 3D Smooth PME (B-spline p=4), Bonded (Bond/Angle/Dihedral),
 *             SHAKE Constraints, Nose-Hoover + Berendsen NPT
 * 2. CFD:     2D Compressible Euler WENO5-JS + TVD-RK3 + HLLC,
 *             3D Incompressible Navier-Stokes + Immersed Boundary Method (IBM)
 * 3. FEA:     3D HEX8 Linear Elasticity (2x2x2 Gauss), HEX8 Modal Analysis,
 *             2D J2 Elastoplasticity (Radial Return + Newton-Raphson)
 * 4. Seismic: 2D Elastic Staggered-Grid (Virieux 4th-order) + CPML,
 *             2D Acoustic FWI Adjoint-State Misfit & Velocity Gradient
 *
 * Zero external dependencies, FP64, OpenMP-parallel, C99 ABI.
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

static constexpr double kPi = 3.1415926535897932384626433832795;

static inline int get_nthreads() {
    aura_info_t info;
    aura_info(&info);
    return info.active_threads > 0 ? info.active_threads : 1;
}

static inline double min_image(double d, double L) {
    if (L > 0.0) d -= L * std::round(d / L);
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
 * 1. MD INDUSTRIAL KERNELS: 3D FFT, 3D PME, Bonded, SHAKE, NPT
 * ============================================================================ */

/* Cubic B-spline M_4(u) and derivative dM_4/du for u in [0, 4).
 * Given fractional coordinate w in [0, 1), evaluates at u = w + k for k = 0,1,2,3. */
static inline void bspline4(double w, double M[4], double dM[4]) {
    const double omw = 1.0 - w;
    // Standard Essmann 1995 recurrence for order 4
    // M_2(w) = w, M_2(1+w) = 1-w
    // M_3(w) = 0.5*w^2, M_3(1+w) = 0.75 - (w-0.5)^2, M_3(2+w) = 0.5*(1-w)^2
    const double m3_0 = 0.5 * w * w;
    const double m3_1 = 0.75 - (w - 0.5) * (w - 0.5);
    const double m3_2 = 0.5 * omw * omw;

    // dM_4(u)/du = M_3(u) - M_3(u - 1)
    dM[0] = m3_0;
    dM[1] = m3_1 - m3_0;
    dM[2] = m3_2 - m3_1;
    dM[3] = -m3_2;

    // M_4(u) = (u/3)*M_3(u) + ((4-u)/3)*M_3(u-1)
    M[0] = (w / 3.0) * m3_0;
    M[1] = ((w + 1.0) / 3.0) * m3_1 + ((3.0 - w) / 3.0) * m3_0;
    M[2] = ((w + 2.0) / 3.0) * m3_2 + ((2.0 - w) / 3.0) * m3_1;
    M[3] = (omw / 3.0) * m3_2;
}

static void compute_bspline_moduli(int n, std::vector<double>& mod2) {
    // M_4(1) = 1/6, M_4(2) = 4/6, M_4(3) = 1/6
    const double M4_int[3] = {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
    mod2.resize(n);
    for (int m = 0; m < n; ++m) {
        double re = 0.0, im = 0.0;
        for (int k = 0; k < 3; ++k) {
            double ang = 2.0 * kPi * m * k / n;
            re += M4_int[k] * std::cos(ang);
            im += M4_int[k] * std::sin(ang);
        }
        double v = re * re + im * im;
        mod2[m] = (v > 1e-14) ? v : 1e-14;
    }
}

/* ============================================================================
 * 2. CFD INDUSTRIAL KERNELS: 2D Euler WENO5-JS + RK3 + HLLC
 * ============================================================================ */

static inline double weno5_left(double v0, double v1, double v2, double v3, double v4) {
    constexpr double eps = 1e-6;
    const double q0 = (2.0 * v0 - 7.0 * v1 + 11.0 * v2) / 6.0;
    const double q1 = (-v1 + 5.0 * v2 + 2.0 * v3) / 6.0;
    const double q2 = (2.0 * v2 + 5.0 * v3 - v4) / 6.0;

    const double d0a = v0 - 2.0 * v1 + v2;
    const double d0b = v0 - 4.0 * v1 + 3.0 * v2;
    const double b0 = (13.0 / 12.0) * d0a * d0a + 0.25 * d0b * d0b;

    const double d1a = v1 - 2.0 * v2 + v3;
    const double d1b = v1 - v3;
    const double b1 = (13.0 / 12.0) * d1a * d1a + 0.25 * d1b * d1b;

    const double d2a = v2 - 2.0 * v3 + v4;
    const double d2b = 3.0 * v2 - 4.0 * v3 + v4;
    const double b2 = (13.0 / 12.0) * d2a * d2a + 0.25 * d2b * d2b;

    const double a0 = 0.1 / ((eps + b0) * (eps + b0));
    const double a1 = 0.6 / ((eps + b1) * (eps + b1));
    const double a2 = 0.3 / ((eps + b2) * (eps + b2));
    const double inv = 1.0 / (a0 + a1 + a2);
    return (a0 * q0 + a1 * q1 + a2 * q2) * inv;
}

static inline void hllc_flux_2d(
    double rL, double unL, double utL, double pL,
    double rR, double unR, double utR, double pR,
    double gamma,
    double& f0, double& fn, double& ft, double& fE) {
    const double gm1 = gamma - 1.0;
    rL = std::max(rL, 1e-12);
    rR = std::max(rR, 1e-12);
    pL = std::max(pL, 1e-12);
    pR = std::max(pR, 1e-12);

    const double aL = std::sqrt(gamma * pL / rL);
    const double aR = std::sqrt(gamma * pR / rR);
    const double EL = pL / gm1 + 0.5 * rL * (unL * unL + utL * utL);
    const double ER = pR / gm1 + 0.5 * rR * (unR * unR + utR * utR);

    // Roe-averaged wave speeds + Davis bounds
    const double srL = std::sqrt(rL), srR = std::sqrt(rR);
    const double invS = 1.0 / (srL + srR);
    const double uRoe = (srL * unL + srR * unR) * invS;
    const double vRoe = (srL * utL + srR * utR) * invS;
    const double HL = (EL + pL) / rL;
    const double HR = (ER + pR) / rR;
    const double HRoe = (srL * HL + srR * HR) * invS;
    const double aRoe = std::sqrt(std::max(1e-12, gm1 * (HRoe - 0.5 * (uRoe * uRoe + vRoe * vRoe))));

    const double SL = std::min(unL - aL, uRoe - aRoe);
    const double SR = std::max(unR + aR, uRoe + aRoe);

    const double fL0 = rL * unL;
    const double fLn = rL * unL * unL + pL;
    const double fLt = rL * unL * utL;
    const double fLE = unL * (EL + pL);

    const double fR0 = rR * unR;
    const double fRn = rR * unR * unR + pR;
    const double fRt = rR * unR * utR;
    const double fRE = unR * (ER + pR);

    if (SL >= 0.0) {
        f0 = fL0; fn = fLn; ft = fLt; fE = fLE;
        return;
    }
    if (SR <= 0.0) {
        f0 = fR0; fn = fRn; ft = fRt; fE = fRE;
        return;
    }

    const double denom = rL * (SL - unL) - rR * (SR - unR);
    const double Sstar = (std::fabs(denom) > 1e-14)
        ? (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / denom
        : 0.5 * (unL + unR);

    if (Sstar >= 0.0) {
        const double coef = rL * (SL - unL) / (SL - Sstar);
        const double u0 = coef;
        const double un = coef * Sstar;
        const double ut = coef * utL;
        const double uE = coef * (EL / rL + (Sstar - unL) * (Sstar + pL / (rL * (SL - unL))));
        f0 = fL0 + SL * (u0 - rL);
        fn = fLn + SL * (un - rL * unL);
        ft = fLt + SL * (ut - rL * utL);
        fE = fLE + SL * (uE - EL);
    } else {
        const double coef = rR * (SR - unR) / (SR - Sstar);
        const double u0 = coef;
        const double un = coef * Sstar;
        const double ut = coef * utR;
        const double uE = coef * (ER / rR + (Sstar - unR) * (Sstar + pR / (rR * (SR - unR))));
        f0 = fR0 + SR * (u0 - rR);
        fn = fRn + SR * (un - rR * unR);
        ft = fRt + SR * (ut - rR * utR);
        fE = fRE + SR * (uE - ER);
    }
}

static void euler2d_weno5_rhs(
    int nx, int ny, double dx, double dy, double gamma, int periodic,
    const std::vector<double>& U, std::vector<double>& R) {
    const int ng = 3;
    const int npx = nx + 2 * ng;
    const int npy = ny + 2 * ng;
    const double gm1 = gamma - 1.0;

    // Primitive variables with ghost cells: rho, u, v, p
    std::vector<double> P(4 * npx * npy, 0.0);
    auto idxU = [nx](int j, int i, int c) { return (c * nx * 0) + ((j * nx + i) * 4 + c); };
    auto idxP = [npx](int j, int i, int c) { return ((j * npx + i) * 4 + c); };

    // Fill interior primitives
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int u0 = (j * nx + i) * 4;
            const double rho = std::max(U[u0 + 0], 1e-12);
            const double u = U[u0 + 1] / rho;
            const double v = U[u0 + 2] / rho;
            const double E = U[u0 + 3];
            const double p = std::max(1e-12, gm1 * (E - 0.5 * rho * (u * u + v * v)));
            const int p0 = ((j + ng) * npx + (i + ng)) * 4;
            P[p0 + 0] = rho;
            P[p0 + 1] = u;
            P[p0 + 2] = v;
            P[p0 + 3] = p;
        }
    }
    // Fill ghost cells in x
    for (int j = ng; j < ny + ng; ++j) {
        for (int g = 0; g < ng; ++g) {
            int srcL = periodic ? (nx + ng - ng + g) : ng;
            int srcR = periodic ? (ng + g) : (nx + ng - 1);
            for (int c = 0; c < 4; ++c) {
                P[idxP(j, g, c)] = P[idxP(j, srcL, c)];
                P[idxP(j, nx + ng + g, c)] = P[idxP(j, srcR, c)];
            }
        }
    }
    // Fill ghost cells in y
    for (int i = 0; i < npx; ++i) {
        for (int g = 0; g < ng; ++g) {
            int srcB = periodic ? (ny + ng - ng + g) : ng;
            int srcT = periodic ? (ng + g) : (ny + ng - 1);
            for (int c = 0; c < 4; ++c) {
                P[idxP(g, i, c)] = P[idxP(srcB, i, c)];
                P[idxP(ny + ng + g, i, c)] = P[idxP(srcT, i, c)];
            }
        }
    }

    // X-fluxes at (nx+1) interfaces for each row j
    std::vector<double> Fx(ny * (nx + 1) * 4, 0.0);
    // Y-fluxes at (ny+1) interfaces for each col i
    std::vector<double> Fy((ny + 1) * nx * 4, 0.0);

    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int j = 0; j < ny; ++j) {
        const int jp = j + ng;
        for (int i = 0; i <= nx; ++i) {
            // Interface between cell (i + ng - 1) and (i + ng)
            const int ic = i + ng - 1;
            double pL[4], pR[4];
            for (int c = 0; c < 4; ++c) {
                pL[c] = weno5_left(
                    P[idxP(jp, ic - 2, c)], P[idxP(jp, ic - 1, c)], P[idxP(jp, ic, c)],
                    P[idxP(jp, ic + 1, c)], P[idxP(jp, ic + 2, c)]);
                pR[c] = weno5_left(
                    P[idxP(jp, ic + 3, c)], P[idxP(jp, ic + 2, c)], P[idxP(jp, ic + 1, c)],
                    P[idxP(jp, ic, c)], P[idxP(jp, ic - 1, c)]);
            }
            double f0, fn, ft, fE;
            hllc_flux_2d(pL[0], pL[1], pL[2], pL[3], pR[0], pR[1], pR[2], pR[3],
                         gamma, f0, fn, ft, fE);
            const int off = (j * (nx + 1) + i) * 4;
            Fx[off + 0] = f0;
            Fx[off + 1] = fn;
            Fx[off + 2] = ft;
            Fx[off + 3] = fE;
        }
    }

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int j = 0; j <= ny; ++j) {
        const int jc = j + ng - 1;
        for (int i = 0; i < nx; ++i) {
            const int ip = i + ng;
            double pL[4], pR[4];
            for (int c = 0; c < 4; ++c) {
                pL[c] = weno5_left(
                    P[idxP(jc - 2, ip, c)], P[idxP(jc - 1, ip, c)], P[idxP(jc, ip, c)],
                    P[idxP(jc + 1, ip, c)], P[idxP(jc + 2, ip, c)]);
                pR[c] = weno5_left(
                    P[idxP(jc + 3, ip, c)], P[idxP(jc + 2, ip, c)], P[idxP(jc + 1, ip, c)],
                    P[idxP(jc, ip, c)], P[idxP(jc - 1, ip, c)]);
            }
            double f0, fn, ft, fE;
            // In y-direction, normal velocity is v (index 2), tangential is u (index 1)
            hllc_flux_2d(pL[0], pL[2], pL[1], pL[3], pR[0], pR[2], pR[1], pR[3],
                         gamma, f0, fn, ft, fE);
            const int off = (j * nx + i) * 4;
            Fy[off + 0] = f0;
            Fy[off + 1] = ft;  // x-momentum flux
            Fy[off + 2] = fn;  // y-momentum flux
            Fy[off + 3] = fE;
        }
    }

    const double inv_dx = 1.0 / dx;
    const double inv_dy = 1.0 / dy;
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int offR = (j * nx + i) * 4;
            const int fxL = (j * (nx + 1) + i) * 4;
            const int fxR = (j * (nx + 1) + i + 1) * 4;
            const int fyB = (j * nx + i) * 4;
            const int fyT = ((j + 1) * nx + i) * 4;
            for (int c = 0; c < 4; ++c) {
                R[offR + c] = -(Fx[fxR + c] - Fx[fxL + c]) * inv_dx
                              -(Fy[fyT + c] - Fy[fyB + c]) * inv_dy;
            }
        }
    }
    (void)idxU;
}

/* ============================================================================
 * 3. FEA INDUSTRIAL KERNELS: HEX8 Elasticity, HEX8 Modal, 2D J2 Plasticity
 * ============================================================================ */

static void build_hex8_Ke_and_vol(
    const double X[8][3],
    const double D[6][6],
    double Ke[24][24],
    double& out_vol) {
    std::memset(Ke, 0, sizeof(double) * 24 * 24);
    out_vol = 0.0;

    static const double gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    static const double xi_n[8]  = {-1,  1,  1, -1, -1,  1,  1, -1};
    static const double eta_n[8] = {-1, -1,  1,  1, -1, -1,  1,  1};
    static const double zet_n[8] = {-1, -1, -1, -1,  1,  1,  1,  1};

    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const double xi = gp[ix], eta = gp[iy], zet = gp[iz];
                double dN_dxi[8], dN_deta[8], dN_dzet[8];
                double J[3][3] = {{0}};
                for (int a = 0; a < 8; ++a) {
                    dN_dxi[a]  = 0.125 * xi_n[a]  * (1.0 + eta_n[a] * eta) * (1.0 + zet_n[a] * zet);
                    dN_deta[a] = 0.125 * eta_n[a] * (1.0 + xi_n[a]  * xi)  * (1.0 + zet_n[a] * zet);
                    dN_dzet[a] = 0.125 * zet_n[a] * (1.0 + xi_n[a]  * xi)  * (1.0 + eta_n[a] * eta);
                    for (int j = 0; j < 3; ++j) {
                        J[0][j] += dN_dxi[a]  * X[a][j];
                        J[1][j] += dN_deta[a] * X[a][j];
                        J[2][j] += dN_dzet[a] * X[a][j];
                    }
                }
                // Determinant & inverse of 3x3 Jacobian
                const double detJ =
                    J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                    J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                    J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
                const double absDet = std::fabs(detJ);
                if (absDet < 1e-18) continue;
                out_vol += absDet;

                const double invD = 1.0 / detJ;
                double invJ[3][3];
                invJ[0][0] =  (J[1][1] * J[2][2] - J[1][2] * J[2][1]) * invD;
                invJ[0][1] = -(J[0][1] * J[2][2] - J[0][2] * J[2][1]) * invD;
                invJ[0][2] =  (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * invD;
                invJ[1][0] = -(J[1][0] * J[2][2] - J[1][2] * J[2][0]) * invD;
                invJ[1][1] =  (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * invD;
                invJ[1][2] = -(J[0][0] * J[1][2] - J[0][2] * J[1][0]) * invD;
                invJ[2][0] =  (J[1][0] * J[2][1] - J[1][1] * J[2][0]) * invD;
                invJ[2][1] = -(J[0][0] * J[2][1] - J[0][1] * J[2][0]) * invD;
                invJ[2][2] =  (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * invD;

                double B[6][24] = {{0}};
                for (int a = 0; a < 8; ++a) {
                    const double dNx = invJ[0][0] * dN_dxi[a] + invJ[0][1] * dN_deta[a] + invJ[0][2] * dN_dzet[a];
                    const double dNy = invJ[1][0] * dN_dxi[a] + invJ[1][1] * dN_deta[a] + invJ[1][2] * dN_dzet[a];
                    const double dNz = invJ[2][0] * dN_dxi[a] + invJ[2][1] * dN_deta[a] + invJ[2][2] * dN_dzet[a];
                    const int c = 3 * a;
                    B[0][c + 0] = dNx;
                    B[1][c + 1] = dNy;
                    B[2][c + 2] = dNz;
                    B[3][c + 0] = dNy; B[3][c + 1] = dNx;
                    B[4][c + 1] = dNz; B[4][c + 2] = dNy;
                    B[5][c + 0] = dNz; B[5][c + 2] = dNx;
                }

                // DB = D * B (6x24)
                double DB[6][24] = {{0}};
                for (int r = 0; r < 6; ++r) {
                    for (int k = 0; k < 6; ++k) {
                        const double drk = D[r][k];
                        if (drk == 0.0) continue;
                        for (int c = 0; c < 24; ++c) DB[r][c] += drk * B[k][c];
                    }
                }
                // Ke += B^T * DB * absDet
                for (int r = 0; r < 24; ++r) {
                    for (int k = 0; k < 6; ++k) {
                        const double bkr = B[k][r] * absDet;
                        if (bkr == 0.0) continue;
                        for (int c = 0; c < 24; ++c) Ke[r][c] += bkr * DB[k][c];
                    }
                }
            }
        }
    }
}

static void build_iso_D3d(double E, double nu, double D[6][6]) {
    std::memset(D, 0, sizeof(double) * 36);
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    D[0][0] = D[1][1] = D[2][2] = lam + 2.0 * mu;
    D[0][1] = D[0][2] = D[1][0] = D[1][2] = D[2][0] = D[2][1] = lam;
    D[3][3] = D[4][4] = D[5][5] = mu;
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. MD INDUSTRIAL EXPORTS
 * ============================================================================ */

AURA_API int aura_fft_3d_f64(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int nx, int ny, int nz, int inverse) {
    if (!in_re || !in_im || !out_re || !out_im || nx <= 0 || ny <= 0 || nz <= 0) return -1;
    const size_t total = static_cast<size_t>(nx) * ny * nz;
    std::vector<double> t1_re(total), t1_im(total);
    std::vector<double> t2_re(total), t2_im(total);
    const int nthr = get_nthreads();

    // 1. FFT along z (innermost, contiguous of length nz)
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int ij = 0; ij < nx * ny; ++ij) {
        const size_t off = static_cast<size_t>(ij) * nz;
        aura_fft_1d_f64(in_re + off, in_im + off, t1_re.data() + off, t1_im.data() + off, nz, inverse);
    }

    // 2. FFT along y (length ny, stride nz)
    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> buf_in_re(ny), buf_in_im(ny), buf_out_re(ny), buf_out_im(ny);
        #pragma omp for schedule(static)
        for (int ix = 0; ix < nx; ++ix) {
            for (int iz = 0; iz < nz; ++iz) {
                for (int iy = 0; iy < ny; ++iy) {
                    const size_t idx = (static_cast<size_t>(ix) * ny + iy) * nz + iz;
                    buf_in_re[iy] = t1_re[idx];
                    buf_in_im[iy] = t1_im[idx];
                }
                aura_fft_1d_f64(buf_in_re.data(), buf_in_im.data(),
                                buf_out_re.data(), buf_out_im.data(), ny, inverse);
                for (int iy = 0; iy < ny; ++iy) {
                    const size_t idx = (static_cast<size_t>(ix) * ny + iy) * nz + iz;
                    t2_re[idx] = buf_out_re[iy];
                    t2_im[idx] = buf_out_im[iy];
                }
            }
        }
    }

    // 3. FFT along x (length nx, stride ny*nz)
    const size_t plane = static_cast<size_t>(ny) * nz;
    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> buf_in_re(nx), buf_in_im(nx), buf_out_re(nx), buf_out_im(nx);
        #pragma omp for schedule(static)
        for (size_t yz = 0; yz < plane; ++yz) {
            for (int ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(ix) * plane + yz;
                buf_in_re[ix] = t2_re[idx];
                buf_in_im[ix] = t2_im[idx];
            }
            aura_fft_1d_f64(buf_in_re.data(), buf_in_im.data(),
                            buf_out_re.data(), buf_out_im.data(), nx, inverse);
            for (int ix = 0; ix < nx; ++ix) {
                const size_t idx = static_cast<size_t>(ix) * plane + yz;
                out_re[idx] = buf_out_re[ix];
                out_im[idx] = buf_out_im[ix];
            }
        }
    }
    return 0;
}

AURA_API int aura_md_pme_forces(
    int n,
    const double* pos,
    const double* charges,
    const double box[3],
    double rcut,
    double alpha,
    int nx, int ny, int nz,
    double coulomb_k,
    double* forces,
    double* out_pe_real,
    double* out_pe_recip,
    double* out_pe_self) {
    if (n <= 0 || !pos || !charges || !box || !forces || nx < 4 || ny < 4 || nz < 4) return -1;
    const double Lx = box[0], Ly = box[1], Lz = box[2];
    if (Lx <= 0.0 || Ly <= 0.0 || Lz <= 0.0 || alpha <= 0.0 || rcut <= 0.0) return -1;

    std::memset(forces, 0, sizeof(double) * 3 * n);
    const double rcut2 = rcut * rcut;
    const double two_a_sqrtpi = 2.0 * alpha / std::sqrt(kPi);
    const int nthr = get_nthreads();

    // 1. Real-space direct erfc sum
    double pe_real = 0.0;
    #pragma omp parallel num_threads(nthr) reduction(+:pe_real)
    {
        std::vector<double> f_loc(3 * n, 0.0);
        #pragma omp for schedule(dynamic, 8)
        for (int i = 0; i < n; ++i) {
            const double xi = pos[3 * i + 0];
            const double yi = pos[3 * i + 1];
            const double zi = pos[3 * i + 2];
            const double qi = charges[i];
            if (qi == 0.0) continue;
            for (int j = i + 1; j < n; ++j) {
                const double qj = charges[j];
                if (qj == 0.0) continue;
                const double dx = min_image(xi - pos[3 * j + 0], Lx);
                const double dy = min_image(yi - pos[3 * j + 1], Ly);
                const double dz = min_image(zi - pos[3 * j + 2], Lz);
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rcut2 || r2 < 1e-18) continue;
                const double r = std::sqrt(r2);
                const double inv_r = 1.0 / r;
                const double ar = alpha * r;
                const double erfc_ar = std::erfc(ar);
                const double kqq = coulomb_k * qi * qj;
                pe_real += kqq * erfc_ar * inv_r;
                const double fmag = kqq * (erfc_ar * inv_r + two_a_sqrtpi * std::exp(-ar * ar)) / r2;
                const double fx = fmag * dx, fy = fmag * dy, fz = fmag * dz;
                f_loc[3 * i + 0] += fx; f_loc[3 * i + 1] += fy; f_loc[3 * i + 2] += fz;
                f_loc[3 * j + 0] -= fx; f_loc[3 * j + 1] -= fy; f_loc[3 * j + 2] -= fz;
            }
        }
        #pragma omp critical
        {
            for (int k = 0; k < 3 * n; ++k) forces[k] += f_loc[k];
        }
    }

    // 2. Self-energy & net-charge background correction
    double q2_sum = 0.0, q_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        q2_sum += charges[i] * charges[i];
        q_sum += charges[i];
    }
    const double V = Lx * Ly * Lz;
    const double pe_self = -coulomb_k * (alpha / std::sqrt(kPi)) * q2_sum
                           -coulomb_k * (kPi / (2.0 * alpha * alpha * V)) * q_sum * q_sum;

    // 3. Reciprocal-space Smooth PME (order-4 B-spline)
    const size_t ngrid = static_cast<size_t>(nx) * ny * nz;
    std::vector<double> Q_re(ngrid, 0.0), Q_im(ngrid, 0.0);

    // Charge spreading
    for (int i = 0; i < n; ++i) {
        const double qi = charges[i];
        if (qi == 0.0) continue;
        const double ux = wrap_coord(pos[3 * i + 0], Lx) * (nx / Lx);
        const double uy = wrap_coord(pos[3 * i + 1], Ly) * (ny / Ly);
        const double uz = wrap_coord(pos[3 * i + 2], Lz) * (nz / Lz);
        const int ix0 = static_cast<int>(std::floor(ux));
        const int iy0 = static_cast<int>(std::floor(uy));
        const int iz0 = static_cast<int>(std::floor(uz));
        double Mx[4], dMx[4], My[4], dMy[4], Mz[4], dMz[4];
        bspline4(ux - ix0, Mx, dMx);
        bspline4(uy - iy0, My, dMy);
        bspline4(uz - iz0, Mz, dMz);
        for (int a = 0; a < 4; ++a) {
            int gx = (ix0 - a) % nx; if (gx < 0) gx += nx;
            for (int b = 0; b < 4; ++b) {
                int gy = (iy0 - b) % ny; if (gy < 0) gy += ny;
                const double qxy = qi * Mx[a] * My[b];
                const size_t base = (static_cast<size_t>(gx) * ny + gy) * nz;
                for (int c = 0; c < 4; ++c) {
                    int gz = (iz0 - c) % nz; if (gz < 0) gz += nz;
                    Q_re[base + gz] += qxy * Mz[c];
                }
            }
        }
    }

    // Forward 3D FFT
    std::vector<double> Qhat_re(ngrid, 0.0), Qhat_im(ngrid, 0.0);
    aura_fft_3d_f64(Q_re.data(), Q_im.data(), Qhat_re.data(), Qhat_im.data(), nx, ny, nz, 0);

    // B-spline moduli
    std::vector<double> bx2, by2, bz2;
    compute_bspline_moduli(nx, bx2);
    compute_bspline_moduli(ny, by2);
    compute_bspline_moduli(nz, bz2);

    // Multiply by Green's influence function G(m) and accumulate reciprocal energy
    const double inv_pi_V = 1.0 / (kPi * V);
    const double pi2_a2 = (kPi * kPi) / (alpha * alpha);
    double pe_recip = 0.0;

    #pragma omp parallel for num_threads(nthr) reduction(+:pe_recip) schedule(static)
    for (int kx = 0; kx < nx; ++kx) {
        const int mx_i = (kx <= nx / 2) ? kx : (kx - nx);
        const double mx = mx_i / Lx;
        for (int ky = 0; ky < ny; ++ky) {
            const int my_i = (ky <= ny / 2) ? ky : (ky - ny);
            const double my = my_i / Ly;
            const size_t base = (static_cast<size_t>(kx) * ny + ky) * nz;
            for (int kz = 0; kz < nz; ++kz) {
                const size_t idx = base + kz;
                if (kx == 0 && ky == 0 && kz == 0) {
                    Qhat_re[idx] = 0.0;
                    Qhat_im[idx] = 0.0;
                    continue;
                }
                const int mz_i = (kz <= nz / 2) ? kz : (kz - nz);
                const double mz = mz_i / Lz;
                const double m2 = mx * mx + my * my + mz * mz;
                const double G = inv_pi_V * (std::exp(-pi2_a2 * m2) / m2) /
                                 (bx2[kx] * by2[ky] * bz2[kz]);
                const double re = Qhat_re[idx], im = Qhat_im[idx];
                pe_recip += 0.5 * coulomb_k * G * (re * re + im * im);
                Qhat_re[idx] = re * G;
                Qhat_im[idx] = im * G;
            }
        }
    }

    // Inverse 3D FFT to get potential grid Phi (multiply by ngrid because aura_fft_3d_f64 normalizes by 1/N)
    std::vector<double> Phi_re(ngrid, 0.0), Phi_im(ngrid, 0.0);
    aura_fft_3d_f64(Qhat_re.data(), Qhat_im.data(), Phi_re.data(), Phi_im.data(), nx, ny, nz, 1);

    const double scale_fft = static_cast<double>(ngrid);
    const double sx = nx / Lx, sy = ny / Ly, sz = nz / Lz;

    // Interpolate forces from Phi
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 0; i < n; ++i) {
        const double qi = charges[i];
        if (qi == 0.0) continue;
        const double ux = wrap_coord(pos[3 * i + 0], Lx) * sx;
        const double uy = wrap_coord(pos[3 * i + 1], Ly) * sy;
        const double uz = wrap_coord(pos[3 * i + 2], Lz) * sz;
        const int ix0 = static_cast<int>(std::floor(ux));
        const int iy0 = static_cast<int>(std::floor(uy));
        const int iz0 = static_cast<int>(std::floor(uz));
        double Mx[4], dMx[4], My[4], dMy[4], Mz[4], dMz[4];
        bspline4(ux - ix0, Mx, dMx);
        bspline4(uy - iy0, My, dMy);
        bspline4(uz - iz0, Mz, dMz);
        double fx = 0.0, fy = 0.0, fz = 0.0;
        for (int a = 0; a < 4; ++a) {
            int gx = (ix0 - a) % nx; if (gx < 0) gx += nx;
            for (int b = 0; b < 4; ++b) {
                int gy = (iy0 - b) % ny; if (gy < 0) gy += ny;
                const size_t base = (static_cast<size_t>(gx) * ny + gy) * nz;
                for (int c = 0; c < 4; ++c) {
                    int gz = (iz0 - c) % nz; if (gz < 0) gz += nz;
                    const double phi = Phi_re[base + gz] * scale_fft;
                    fx += dMx[a] * My[b] * Mz[c] * phi;
                    fy += Mx[a] * dMy[b] * Mz[c] * phi;
                    fz += Mx[a] * My[b] * dMz[c] * phi;
                }
            }
        }
        const double pref = -coulomb_k * qi;
        forces[3 * i + 0] += pref * sx * fx;
        forces[3 * i + 1] += pref * sy * fy;
        forces[3 * i + 2] += pref * sz * fz;
    }

    if (out_pe_real) *out_pe_real = pe_real;
    if (out_pe_recip) *out_pe_recip = pe_recip;
    if (out_pe_self) *out_pe_self = pe_self;
    return 0;
}

AURA_API int aura_md_bonded_forces(
    int n,
    const double* pos,
    const double box[3],
    int n_bonds, const int32_t* bond_idx, const double* bond_k, const double* bond_r0,
    int n_angles, const int32_t* angle_idx, const double* angle_k, const double* angle_t0,
    int n_dihedrals, const int32_t* dih_idx, const double* dih_k, const int32_t* dih_n, const double* dih_delta,
    double* forces,
    double* out_pe_bond,
    double* out_pe_angle,
    double* out_pe_dih) {
    if (n <= 0 || !pos || !box || !forces) return -1;
    const double Lx = box[0], Ly = box[1], Lz = box[2];
    double pe_b = 0.0, pe_a = 0.0, pe_d = 0.0;

    // Harmonic bonds: E = 0.5 * k * (r - r0)^2
    for (int b = 0; b < n_bonds; ++b) {
        const int i = bond_idx[2 * b + 0];
        const int j = bond_idx[2 * b + 1];
        const double dx = min_image(pos[3 * i + 0] - pos[3 * j + 0], Lx);
        const double dy = min_image(pos[3 * i + 1] - pos[3 * j + 1], Ly);
        const double dz = min_image(pos[3 * i + 2] - pos[3 * j + 2], Lz);
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r < 1e-14) continue;
        const double dr = r - bond_r0[b];
        pe_b += 0.5 * bond_k[b] * dr * dr;
        const double fm = -bond_k[b] * dr / r;
        forces[3 * i + 0] += fm * dx; forces[3 * i + 1] += fm * dy; forces[3 * i + 2] += fm * dz;
        forces[3 * j + 0] -= fm * dx; forces[3 * j + 1] -= fm * dy; forces[3 * j + 2] -= fm * dz;
    }

    // Harmonic angles (i-j-k, j is central): E = 0.5 * k * (theta - theta0)^2
    for (int a = 0; a < n_angles; ++a) {
        const int i = angle_idx[3 * a + 0];
        const int j = angle_idx[3 * a + 1];
        const int k = angle_idx[3 * a + 2];
        const double rji[3] = {
            min_image(pos[3 * i + 0] - pos[3 * j + 0], Lx),
            min_image(pos[3 * i + 1] - pos[3 * j + 1], Ly),
            min_image(pos[3 * i + 2] - pos[3 * j + 2], Lz)
        };
        const double rjk[3] = {
            min_image(pos[3 * k + 0] - pos[3 * j + 0], Lx),
            min_image(pos[3 * k + 1] - pos[3 * j + 1], Ly),
            min_image(pos[3 * k + 2] - pos[3 * j + 2], Lz)
        };
        const double d1 = std::sqrt(rji[0] * rji[0] + rji[1] * rji[1] + rji[2] * rji[2]);
        const double d2 = std::sqrt(rjk[0] * rjk[0] + rjk[1] * rjk[1] + rjk[2] * rjk[2]);
        if (d1 < 1e-14 || d2 < 1e-14) continue;
        const double inv1 = 1.0 / d1, inv2 = 1.0 / d2;
        const double u1[3] = {rji[0] * inv1, rji[1] * inv1, rji[2] * inv1};
        const double u2[3] = {rjk[0] * inv2, rjk[1] * inv2, rjk[2] * inv2};
        double cos_t = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
        cos_t = std::max(-1.0 + 1e-12, std::min(1.0 - 1e-12, cos_t));
        const double theta = std::acos(cos_t);
        const double sin_t = std::sqrt(std::max(1e-24, 1.0 - cos_t * cos_t));
        const double dt = theta - angle_t0[a];
        pe_a += 0.5 * angle_k[a] * dt * dt;
        const double dE_dcos = -angle_k[a] * dt / sin_t;
        for (int c = 0; c < 3; ++c) {
            const double fi = -dE_dcos * (u2[c] - cos_t * u1[c]) * inv1;
            const double fk = -dE_dcos * (u1[c] - cos_t * u2[c]) * inv2;
            forces[3 * i + c] += fi;
            forces[3 * k + c] += fk;
            forces[3 * j + c] -= (fi + fk);
        }
    }

    // Periodic proper dihedrals (i-j-k-l): E = k * (1 + cos(n*phi - delta))
    for (int d = 0; d < n_dihedrals; ++d) {
        const int i = dih_idx[4 * d + 0];
        const int j = dih_idx[4 * d + 1];
        const int k = dih_idx[4 * d + 2];
        const int l = dih_idx[4 * d + 3];
        const double b1[3] = {
            min_image(pos[3 * j + 0] - pos[3 * i + 0], Lx),
            min_image(pos[3 * j + 1] - pos[3 * i + 1], Ly),
            min_image(pos[3 * j + 2] - pos[3 * i + 2], Lz)
        };
        const double b2[3] = {
            min_image(pos[3 * k + 0] - pos[3 * j + 0], Lx),
            min_image(pos[3 * k + 1] - pos[3 * j + 1], Ly),
            min_image(pos[3 * k + 2] - pos[3 * j + 2], Lz)
        };
        const double b3[3] = {
            min_image(pos[3 * l + 0] - pos[3 * k + 0], Lx),
            min_image(pos[3 * l + 1] - pos[3 * k + 1], Ly),
            min_image(pos[3 * l + 2] - pos[3 * k + 2], Lz)
        };
        auto cross = [](const double a[3], const double b[3], double o[3]) {
            o[0] = a[1] * b[2] - a[2] * b[1];
            o[1] = a[2] * b[0] - a[0] * b[2];
            o[2] = a[0] * b[1] - a[1] * b[0];
        };
        auto dot = [](const double a[3], const double b[3]) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        };
        double m[3], nv[3];
        cross(b1, b2, m);
        cross(b2, b3, nv);
        const double m2 = dot(m, m), n2 = dot(nv, nv), b2_len = std::sqrt(dot(b2, b2));
        if (m2 < 1e-18 || n2 < 1e-18 || b2_len < 1e-14) continue;
        const double x = dot(m, nv);
        const double y = -b2_len * dot(b1, nv);
        const double phi = std::atan2(y, x);
        const double mult = static_cast<double>(dih_n[d]);
        const double arg = mult * phi - dih_delta[d];
        pe_d += dih_k[d] * (1.0 + std::cos(arg));
        // dE/dphi = -k * n * sin(n*phi - delta)
        const double dE_dphi = -dih_k[d] * mult * std::sin(arg);
        // Blondel & Karplus (1996) singularity-free analytical forces
        // F = r_i - r_j = -b1, G = r_j - r_k = -b2, H = r_l - r_k = b3
        // => F.G = b1.b2, H.G = -b3.b2, A = F x G = m, B = H x G = nv
        const double b1_b2 = dot(b1, b2) / (b2_len * b2_len);
        const double b3_b2 = dot(b3, b2) / (b2_len * b2_len);
        double fi[3], fl[3], fj[3], fk[3];
        for (int c = 0; c < 3; ++c) {
            fi[c] = -dE_dphi * (b2_len / m2) * m[c];
            fl[c] =  dE_dphi * (b2_len / n2) * nv[c];
            fj[c] = (-1.0 - b1_b2) * fi[c] + b3_b2 * fl[c];
            fk[c] = -fi[c] - fj[c] - fl[c];
            forces[3 * i + c] += fi[c];
            forces[3 * j + c] += fj[c];
            forces[3 * k + c] += fk[c];
            forces[3 * l + c] += fl[c];
        }
    }

    if (out_pe_bond) *out_pe_bond = pe_b;
    if (out_pe_angle) *out_pe_angle = pe_a;
    if (out_pe_dih) *out_pe_dih = pe_d;
    return 0;
}

AURA_API int aura_md_shake(
    int n,
    const double* pos_old,
    double* pos_new,
    double* vel,
    const double* masses,
    const double box[3],
    int n_constraints,
    const int32_t* pairs,
    const double* dists,
    double dt,
    double tol,
    int max_iter,
    int* out_iters,
    double* out_max_err) {
    if (n <= 0 || !pos_old || !pos_new || !masses || !box || n_constraints < 0) return -1;
    const double Lx = box[0], Ly = box[1], Lz = box[2];
    std::vector<double> pos_unconstrained;
    if (vel && dt > 0.0) {
        pos_unconstrained.assign(pos_new, pos_new + 3 * n);
    }

    double max_err = 0.0;
    int iter = 0;
    for (; iter < max_iter; ++iter) {
        max_err = 0.0;
        for (int c = 0; c < n_constraints; ++c) {
            const int i = pairs[2 * c + 0];
            const int j = pairs[2 * c + 1];
            const double d0 = dists[c];
            const double d02 = d0 * d0;

            const double rx = min_image(pos_new[3 * i + 0] - pos_new[3 * j + 0], Lx);
            const double ry = min_image(pos_new[3 * i + 1] - pos_new[3 * j + 1], Ly);
            const double rz = min_image(pos_new[3 * i + 2] - pos_new[3 * j + 2], Lz);
            const double r2 = rx * rx + ry * ry + rz * rz;
            const double diff = d02 - r2;
            const double rel = std::fabs(diff) / (2.0 * d02);
            if (rel > max_err) max_err = rel;
            if (rel <= tol) continue;

            const double ox = min_image(pos_old[3 * i + 0] - pos_old[3 * j + 0], Lx);
            const double oy = min_image(pos_old[3 * i + 1] - pos_old[3 * j + 1], Ly);
            const double oz = min_image(pos_old[3 * i + 2] - pos_old[3 * j + 2], Lz);
            const double dot_ro = rx * ox + ry * oy + rz * oz;
            if (std::fabs(dot_ro) < 1e-14) continue;

            const double inv_mi = 1.0 / masses[i];
            const double inv_mj = 1.0 / masses[j];
            const double g = diff / (2.0 * (inv_mi + inv_mj) * dot_ro);

            pos_new[3 * i + 0] += g * inv_mi * ox;
            pos_new[3 * i + 1] += g * inv_mi * oy;
            pos_new[3 * i + 2] += g * inv_mi * oz;
            pos_new[3 * j + 0] -= g * inv_mj * ox;
            pos_new[3 * j + 1] -= g * inv_mj * oy;
            pos_new[3 * j + 2] -= g * inv_mj * oz;
        }
        if (max_err <= tol) {
            ++iter;
            break;
        }
    }

    if (vel && dt > 0.0) {
        const double inv_dt = 1.0 / dt;
        for (int k = 0; k < 3 * n; ++k) {
            vel[k] += (pos_new[k] - pos_unconstrained[k]) * inv_dt;
        }
    }
    if (out_iters) *out_iters = iter;
    if (out_max_err) *out_max_err = max_err;
    return (max_err <= tol) ? 0 : 1;
}

AURA_API int aura_md_npt_step(
    int n,
    double* pos,
    double* vel,
    double* forces,
    const double* masses,
    const double* charges,
    double box[3],
    double sigma,
    double eps,
    double rcut,
    double coulomb_k,
    double dt,
    double target_temp,
    double nh_q,
    double* nh_xi,
    double target_press,
    double tau_p,
    double compressibility,
    aura_md_state_t* out_state) {
    if (n <= 0 || !pos || !vel || !forces || !masses || !box || !nh_xi) return -1;
    const double half_dt = 0.5 * dt;
    const double dof = std::max(1.0, 3.0 * n - 3.0);

    // 1. Nose-Hoover half-step thermostat on velocities
    auto ke_calc = [&]() {
        double ke = 0.0;
        for (int i = 0; i < n; ++i) {
            const double vx = vel[3 * i + 0], vy = vel[3 * i + 1], vz = vel[3 * i + 2];
            ke += 0.5 * masses[i] * (vx * vx + vy * vy + vz * vz);
        }
        return ke;
    };

    if (nh_q > 0.0 && target_temp > 0.0) {
        const double ke0 = ke_calc();
        const double dxi = (2.0 * ke0 - dof * target_temp) / nh_q;
        *nh_xi += 0.5 * half_dt * dxi;
        const double s = std::exp(-half_dt * (*nh_xi));
        for (int k = 0; k < 3 * n; ++k) vel[k] *= s;
        const double ke1 = ke_calc();
        *nh_xi += 0.5 * half_dt * (2.0 * ke1 - dof * target_temp) / nh_q;
    }

    // 2. Velocity-Verlet half-kick & drift
    for (int i = 0; i < n; ++i) {
        const double inv_m = 1.0 / masses[i];
        for (int c = 0; c < 3; ++c) {
            vel[3 * i + c] += half_dt * forces[3 * i + c] * inv_m;
            pos[3 * i + c] = wrap_coord(pos[3 * i + c] + dt * vel[3 * i + c], box[c]);
        }
    }

    // 3. Recompute forces & virial
    double pe = 0.0, virial = 0.0;
    aura_md_lj_coulomb_forces(n, pos, charges, box, sigma, eps, rcut, coulomb_k,
                              forces, &pe, &virial);

    // 4. Second half-kick
    for (int i = 0; i < n; ++i) {
        const double inv_m = 1.0 / masses[i];
        for (int c = 0; c < 3; ++c) {
            vel[3 * i + c] += half_dt * forces[3 * i + c] * inv_m;
        }
    }

    // 5. Second Nose-Hoover half-step
    if (nh_q > 0.0 && target_temp > 0.0) {
        const double ke0 = ke_calc();
        *nh_xi += 0.5 * half_dt * (2.0 * ke0 - dof * target_temp) / nh_q;
        const double s = std::exp(-half_dt * (*nh_xi));
        for (int k = 0; k < 3 * n; ++k) vel[k] *= s;
        const double ke1 = ke_calc();
        *nh_xi += 0.5 * half_dt * (2.0 * ke1 - dof * target_temp) / nh_q;
    }

    const double ke = ke_calc();
    const double temp = 2.0 * ke / dof;
    const double vol = box[0] * box[1] * box[2];
    const double press = (vol > 0.0) ? (2.0 * ke + virial) / (3.0 * vol) : 0.0;

    // 6. Optional Berendsen isotropic barostat
    if (tau_p > 0.0 && compressibility > 0.0 && vol > 0.0) {
        double arg = 1.0 - (dt / tau_p) * compressibility * (target_press - press);
        arg = std::max(0.85, std::min(1.15, arg));
        const double mu = std::cbrt(arg);
        box[0] *= mu; box[1] *= mu; box[2] *= mu;
        for (int k = 0; k < 3 * n; ++k) pos[k] *= mu;
    }

    if (out_state) {
        out_state->potential_energy = pe;
        out_state->kinetic_energy = ke;
        out_state->total_energy = pe + ke;
        out_state->temperature = temp;
        out_state->pressure = press;
    }
    return 0;
}

/* ============================================================================
 * 2. CFD INDUSTRIAL EXPORTS
 * ============================================================================ */

AURA_API int aura_cfd_euler2d_weno5_step(
    int nx, int ny,
    double dx, double dy,
    double dt,
    double gamma,
    int periodic,
    double* rho,
    double* mom_x,
    double* mom_y,
    double* ener) {
    if (nx < 6 || ny < 6 || !rho || !mom_x || !mom_y || !ener || dx <= 0 || dy <= 0 || dt <= 0)
        return -1;
    const size_t N = static_cast<size_t>(nx) * ny;
    std::vector<double> U0(4 * N), U1(4 * N), U2(4 * N), R(4 * N);
    for (size_t k = 0; k < N; ++k) {
        U0[4 * k + 0] = rho[k];
        U0[4 * k + 1] = mom_x[k];
        U0[4 * k + 2] = mom_y[k];
        U0[4 * k + 3] = ener[k];
    }

    // TVD-RK3 Stage 1
    euler2d_weno5_rhs(nx, ny, dx, dy, gamma, periodic, U0, R);
    for (size_t k = 0; k < 4 * N; ++k) U1[k] = U0[k] + dt * R[k];

    // TVD-RK3 Stage 2
    euler2d_weno5_rhs(nx, ny, dx, dy, gamma, periodic, U1, R);
    for (size_t k = 0; k < 4 * N; ++k) U2[k] = 0.75 * U0[k] + 0.25 * (U1[k] + dt * R[k]);

    // TVD-RK3 Stage 3
    euler2d_weno5_rhs(nx, ny, dx, dy, gamma, periodic, U2, R);
    for (size_t k = 0; k < 4 * N; ++k) {
        U0[k] = (1.0 / 3.0) * U0[k] + (2.0 / 3.0) * (U2[k] + dt * R[k]);
    }

    for (size_t k = 0; k < N; ++k) {
        rho[k]   = U0[4 * k + 0];
        mom_x[k] = U0[4 * k + 1];
        mom_y[k] = U0[4 * k + 2];
        ener[k]  = U0[4 * k + 3];
    }
    return 0;
}

AURA_API int aura_cfd_ns3d_ibm_step(
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double dt, double nu, double rho,
    double inflow_u,
    const uint8_t* solid_mask,
    double* u, double* v, double* w, double* p,
    int poisson_iters,
    double* out_rms_div) {
    if (nx < 4 || ny < 4 || nz < 4 || !u || !v || !w || !p) return -1;
    const size_t N = static_cast<size_t>(nx) * ny * nz;
    auto id = [ny, nz](int i, int j, int k) -> size_t {
        return (static_cast<size_t>(i) * ny + j) * nz + k;
    };
    const int nthr = get_nthreads();
    std::vector<double> us(u, u + N), vs(v, v + N), ws(w, w + N);
    std::vector<double> rhs(N, 0.0);

    // 1. Advection + diffusion predictor
    const double inv_dx2 = 1.0 / (dx * dx), inv_dy2 = 1.0 / (dy * dy), inv_dz2 = 1.0 / (dz * dz);
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 1; i < nx - 1; ++i) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int k = 1; k < nz - 1; ++k) {
                const size_t c = id(i, j, k);
                if (solid_mask && solid_mask[c]) {
                    us[c] = vs[c] = ws[c] = 0.0;
                    continue;
                }
                const double uc = u[c], vc = v[c], wc = w[c];
                auto adv_diff = [&](const double* f) {
                    const double fc = f[c];
                    const double dfx = (uc >= 0.0) ? (fc - f[id(i - 1, j, k)]) / dx
                                                   : (f[id(i + 1, j, k)] - fc) / dx;
                    const double dfy = (vc >= 0.0) ? (fc - f[id(i, j - 1, k)]) / dy
                                                   : (f[id(i, j + 1, k)] - fc) / dy;
                    const double dfz = (wc >= 0.0) ? (fc - f[id(i, j, k - 1)]) / dz
                                                   : (f[id(i, j, k + 1)] - fc) / dz;
                    const double lap =
                        (f[id(i + 1, j, k)] - 2.0 * fc + f[id(i - 1, j, k)]) * inv_dx2 +
                        (f[id(i, j + 1, k)] - 2.0 * fc + f[id(i, j - 1, k)]) * inv_dy2 +
                        (f[id(i, j, k + 1)] - 2.0 * fc + f[id(i, j, k - 1)]) * inv_dz2;
                    return fc + dt * (-(uc * dfx + vc * dfy + wc * dfz) + nu * lap);
                };
                us[c] = adv_diff(u);
                vs[c] = adv_diff(v);
                ws[c] = adv_diff(w);
            }
        }
    }

    // Apply boundary conditions on u*, v*, w* (lid/inflow on x=0 or channel walls)
    for (int j = 0; j < ny; ++j) {
        for (int k = 0; k < nz; ++k) {
            // x = 0: inflow_u; x = nx-1: outflow (zero-gradient)
            us[id(0, j, k)] = inflow_u; vs[id(0, j, k)] = 0.0; ws[id(0, j, k)] = 0.0;
            us[id(nx - 1, j, k)] = us[id(nx - 2, j, k)];
            vs[id(nx - 1, j, k)] = vs[id(nx - 2, j, k)];
            ws[id(nx - 1, j, k)] = ws[id(nx - 2, j, k)];
        }
    }
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            us[id(i, 0, k)] = vs[id(i, 0, k)] = ws[id(i, 0, k)] = 0.0;
            us[id(i, ny - 1, k)] = vs[id(i, ny - 1, k)] = ws[id(i, ny - 1, k)] = 0.0;
        }
        for (int j = 0; j < ny; ++j) {
            us[id(i, j, 0)] = vs[id(i, j, 0)] = ws[id(i, j, 0)] = 0.0;
            us[id(i, j, nz - 1)] = vs[id(i, j, nz - 1)] = ws[id(i, j, nz - 1)] = 0.0;
        }
    }

    // 2. Pressure Poisson RHS = (rho / dt) * div(u*)
    const double pref = rho / dt;
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 1; i < nx - 1; ++i) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int k = 1; k < nz - 1; ++k) {
                const size_t c = id(i, j, k);
                if (solid_mask && solid_mask[c]) { rhs[c] = 0.0; continue; }
                const double div =
                    (us[id(i + 1, j, k)] - us[id(i - 1, j, k)]) / (2.0 * dx) +
                    (vs[id(i, j + 1, k)] - vs[id(i, j - 1, k)]) / (2.0 * dy) +
                    (ws[id(i, j, k + 1)] - ws[id(i, j, k - 1)]) / (2.0 * dz);
                rhs[c] = pref * div;
            }
        }
    }

    // 3. Red-Black SOR pressure Poisson solver
    const double diag = 2.0 * (inv_dx2 + inv_dy2 + inv_dz2);
    const double omega = 1.5;
    for (int it = 0; it < poisson_iters; ++it) {
        for (int color = 0; color < 2; ++color) {
            #pragma omp parallel for num_threads(nthr) schedule(static)
            for (int i = 1; i < nx - 1; ++i) {
                for (int j = 1; j < ny - 1; ++j) {
                    int kstart = 1 + ((i + j + 1 + color) & 1);
                    for (int k = kstart; k < nz - 1; k += 2) {
                        const size_t c = id(i, j, k);
                        if (solid_mask && solid_mask[c]) { p[c] = 0.0; continue; }
                        double p_nb = 0.0, d_loc = 0.0;
                        auto acc = [&](size_t nb, double w_nb) {
                            if (!solid_mask || !solid_mask[nb]) {
                                p_nb += p[nb] * w_nb;
                                d_loc += w_nb;
                            }
                        };
                        acc(id(i + 1, j, k), inv_dx2); acc(id(i - 1, j, k), inv_dx2);
                        acc(id(i, j + 1, k), inv_dy2); acc(id(i, j - 1, k), inv_dy2);
                        acc(id(i, j, k + 1), inv_dz2); acc(id(i, j, k - 1), inv_dz2);
                        if (d_loc > 0.0) {
                            const double p_gs = (p_nb - rhs[c]) / d_loc;
                            p[c] = (1.0 - omega) * p[c] + omega * p_gs;
                        }
                    }
                }
            }
        }
        // Pressure BCs: Neumann on walls, p=0 at outflow x=nx-1
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                p[id(0, j, k)] = p[id(1, j, k)];
                p[id(nx - 1, j, k)] = 0.0;
            }
        }
        for (int i = 0; i < nx; ++i) {
            for (int k = 0; k < nz; ++k) {
                p[id(i, 0, k)] = p[id(i, 1, k)];
                p[id(i, ny - 1, k)] = p[id(i, ny - 2, k)];
            }
            for (int j = 0; j < ny; ++j) {
                p[id(i, j, 0)] = p[id(i, j, 1)];
                p[id(i, j, nz - 1)] = p[id(i, j, nz - 2)];
            }
        }
    }

    // 4. Velocity projection & IBM enforcement
    const double dt_rho = dt / rho;
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int i = 1; i < nx - 1; ++i) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int k = 1; k < nz - 1; ++k) {
                const size_t c = id(i, j, k);
                if (solid_mask && solid_mask[c]) {
                    u[c] = v[c] = w[c] = 0.0;
                    continue;
                }
                const double pxp = (solid_mask && solid_mask[id(i + 1, j, k)]) ? p[c] : p[id(i + 1, j, k)];
                const double pxm = (solid_mask && solid_mask[id(i - 1, j, k)]) ? p[c] : p[id(i - 1, j, k)];
                const double pyp = (solid_mask && solid_mask[id(i, j + 1, k)]) ? p[c] : p[id(i, j + 1, k)];
                const double pym = (solid_mask && solid_mask[id(i, j - 1, k)]) ? p[c] : p[id(i, j - 1, k)];
                const double pzp = (solid_mask && solid_mask[id(i, j, k + 1)]) ? p[c] : p[id(i, j, k + 1)];
                const double pzm = (solid_mask && solid_mask[id(i, j, k - 1)]) ? p[c] : p[id(i, j, k - 1)];
                u[c] = us[c] - dt_rho * (pxp - pxm) / (2.0 * dx);
                v[c] = vs[c] - dt_rho * (pyp - pym) / (2.0 * dy);
                w[c] = ws[c] - dt_rho * (pzp - pzm) / (2.0 * dz);
            }
        }
    }
    // Re-apply boundary velocities
    for (int j = 0; j < ny; ++j) {
        for (int k = 0; k < nz; ++k) {
            u[id(0, j, k)] = inflow_u; v[id(0, j, k)] = 0.0; w[id(0, j, k)] = 0.0;
            u[id(nx - 1, j, k)] = u[id(nx - 2, j, k)];
            v[id(nx - 1, j, k)] = v[id(nx - 2, j, k)];
            w[id(nx - 1, j, k)] = w[id(nx - 2, j, k)];
        }
    }
    for (int i = 0; i < nx; ++i) {
        for (int k = 0; k < nz; ++k) {
            u[id(i, 0, k)] = v[id(i, 0, k)] = w[id(i, 0, k)] = 0.0;
            u[id(i, ny - 1, k)] = v[id(i, ny - 1, k)] = w[id(i, ny - 1, k)] = 0.0;
        }
        for (int j = 0; j < ny; ++j) {
            u[id(i, j, 0)] = v[id(i, j, 0)] = w[id(i, j, 0)] = 0.0;
            u[id(i, j, nz - 1)] = v[id(i, j, nz - 1)] = w[id(i, j, nz - 1)] = 0.0;
        }
    }

    // 5. Compute RMS divergence over fluid interior
    double sum_div2 = 0.0;
    long long count = 0;
    for (int i = 1; i < nx - 1; ++i) {
        for (int j = 1; j < ny - 1; ++j) {
            for (int k = 1; k < nz - 1; ++k) {
                const size_t c = id(i, j, k);
                if (solid_mask && solid_mask[c]) continue;
                const double div =
                    (u[id(i + 1, j, k)] - u[id(i - 1, j, k)]) / (2.0 * dx) +
                    (v[id(i, j + 1, k)] - v[id(i, j - 1, k)]) / (2.0 * dy) +
                    (w[id(i, j, k + 1)] - w[id(i, j, k - 1)]) / (2.0 * dz);
                sum_div2 += div * div;
                ++count;
            }
        }
    }
    if (out_rms_div) *out_rms_div = (count > 0) ? std::sqrt(sum_div2 / count) : 0.0;
    return 0;
}

/* ============================================================================
 * 3. FEA INDUSTRIAL EXPORTS
 * ============================================================================ */

AURA_API int aura_fea_solve_3d_hex8(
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
    double D[6][6];
    build_iso_D3d(young_E, poisson_nu, D);

    std::vector<std::map<int, double>> rows(ndof);
    double Ke[24][24];
    double X[8][3];
    for (int e = 0; e < n_elems; ++e) {
        const int32_t* en = elems + 8 * e;
        int dofs[24];
        for (int a = 0; a < 8; ++a) {
            const int nid = en[a];
            X[a][0] = coords[3 * nid + 0];
            X[a][1] = coords[3 * nid + 1];
            X[a][2] = coords[3 * nid + 2];
            dofs[3 * a + 0] = 3 * nid + 0;
            dofs[3 * a + 1] = 3 * nid + 1;
            dofs[3 * a + 2] = 3 * nid + 2;
        }
        double vol = 0.0;
        build_hex8_Ke_and_vol(X, D, Ke, vol);
        for (int r = 0; r < 24; ++r) {
            auto& row = rows[dofs[r]];
            for (int c = 0; c < 24; ++c) {
                if (Ke[r][c] != 0.0) row[dofs[c]] += Ke[r][c];
            }
        }
    }

    // Apply Dirichlet BCs (symmetric elimination)
    std::vector<double> rhs(forces, forces + ndof);
    std::vector<uint8_t> is_bc(ndof, 0);
    std::vector<double> bc_v(ndof, 0.0);
    for (int i = 0; i < n_bc; ++i) {
        const int d = bc_dofs[i];
        if (d >= 0 && d < ndof) {
            is_bc[d] = 1;
            bc_v[d] = bc_vals ? bc_vals[i] : 0.0;
        }
    }
    for (int r = 0; r < ndof; ++r) {
        if (is_bc[r]) {
            rows[r].clear();
            rows[r][r] = 1.0;
            rhs[r] = bc_v[r];
        } else {
            for (auto it = rows[r].begin(); it != rows[r].end();) {
                if (is_bc[it->first]) {
                    rhs[r] -= it->second * bc_v[it->first];
                    it = rows[r].erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    // Build CSR
    std::vector<int32_t> indptr(ndof + 1, 0), indices;
    std::vector<double> data;
    for (int r = 0; r < ndof; ++r) {
        for (const auto& kv : rows[r]) {
            indices.push_back(kv.first);
            data.push_back(kv.second);
        }
        indptr[r + 1] = static_cast<int32_t>(indices.size());
    }

    std::memset(out_disp, 0, sizeof(double) * ndof);
    int iters = 0;
    double res = 0.0;
    int rc = aura_cg_csr_f64(ndof, indptr.data(), indices.data(), data.data(),
                             rhs.data(), out_disp, tol, max_iter, &iters, &res);
    if (out_iters) *out_iters = iters;

    // Element-centroid Von Mises stress
    if (out_von_mises) {
        static const double xi_n[8]  = {-1,  1,  1, -1, -1,  1,  1, -1};
        static const double eta_n[8] = {-1, -1,  1,  1, -1, -1,  1,  1};
        static const double zet_n[8] = {-1, -1, -1, -1,  1,  1,  1,  1};
        for (int e = 0; e < n_elems; ++e) {
            const int32_t* en = elems + 8 * e;
            double J[3][3] = {{0}};
            double u_e[24];
            for (int a = 0; a < 8; ++a) {
                const int nid = en[a];
                for (int j = 0; j < 3; ++j) {
                    const double coord = coords[3 * nid + j];
                    J[0][j] += 0.125 * xi_n[a]  * coord;
                    J[1][j] += 0.125 * eta_n[a] * coord;
                    J[2][j] += 0.125 * zet_n[a] * coord;
                    u_e[3 * a + j] = out_disp[3 * nid + j];
                }
            }
            const double detJ =
                J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
            if (std::fabs(detJ) < 1e-18) { out_von_mises[e] = 0.0; continue; }
            const double invD = 1.0 / detJ;
            double invJ[3][3];
            invJ[0][0] =  (J[1][1] * J[2][2] - J[1][2] * J[2][1]) * invD;
            invJ[0][1] = -(J[0][1] * J[2][2] - J[0][2] * J[2][1]) * invD;
            invJ[0][2] =  (J[0][1] * J[1][2] - J[0][2] * J[1][1]) * invD;
            invJ[1][0] = -(J[1][0] * J[2][2] - J[1][2] * J[2][0]) * invD;
            invJ[1][1] =  (J[0][0] * J[2][2] - J[0][2] * J[2][0]) * invD;
            invJ[1][2] = -(J[0][0] * J[1][2] - J[0][2] * J[1][0]) * invD;
            invJ[2][0] =  (J[1][0] * J[2][1] - J[1][1] * J[2][0]) * invD;
            invJ[2][1] = -(J[0][0] * J[2][1] - J[0][1] * J[2][0]) * invD;
            invJ[2][2] =  (J[0][0] * J[1][1] - J[0][1] * J[1][0]) * invD;

            double eps_v[6] = {0};
            for (int a = 0; a < 8; ++a) {
                const double dNx = 0.125 * (invJ[0][0] * xi_n[a] + invJ[0][1] * eta_n[a] + invJ[0][2] * zet_n[a]);
                const double dNy = 0.125 * (invJ[1][0] * xi_n[a] + invJ[1][1] * eta_n[a] + invJ[1][2] * zet_n[a]);
                const double dNz = 0.125 * (invJ[2][0] * xi_n[a] + invJ[2][1] * eta_n[a] + invJ[2][2] * zet_n[a]);
                const double ux = u_e[3 * a + 0], uy = u_e[3 * a + 1], uz = u_e[3 * a + 2];
                eps_v[0] += dNx * ux;
                eps_v[1] += dNy * uy;
                eps_v[2] += dNz * uz;
                eps_v[3] += dNy * ux + dNx * uy;
                eps_v[4] += dNz * uy + dNy * uz;
                eps_v[5] += dNz * ux + dNx * uz;
            }
            double s[6] = {0};
            for (int r = 0; r < 6; ++r)
                for (int k = 0; k < 6; ++k) s[r] += D[r][k] * eps_v[k];
            const double vm2 = 0.5 * ((s[0] - s[1]) * (s[0] - s[1]) +
                                      (s[1] - s[2]) * (s[1] - s[2]) +
                                      (s[2] - s[0]) * (s[2] - s[0])) +
                               3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]);
            out_von_mises[e] = std::sqrt(std::max(0.0, vm2));
        }
    }
    return rc;
}

AURA_API int aura_fea_modal_3d_hex8(
    int n_nodes,
    const double* coords,
    int n_elems,
    const int32_t* elems,
    double young_E,
    double poisson_nu,
    double density,
    int n_bc,
    const int32_t* bc_dofs,
    int n_modes,
    double* out_freqs_hz,
    double* out_modes) {
    if (n_nodes <= 0 || n_elems <= 0 || !coords || !elems || !out_freqs_hz || n_modes <= 0 || density <= 0.0)
        return -1;
    const int ndof = 3 * n_nodes;
    std::vector<uint8_t> is_bc(ndof, 0);
    for (int i = 0; i < n_bc; ++i) {
        if (bc_dofs[i] >= 0 && bc_dofs[i] < ndof) is_bc[bc_dofs[i]] = 1;
    }
    std::vector<int> free_map(ndof, -1);
    std::vector<int> free_dofs;
    for (int d = 0; d < ndof; ++d) {
        if (!is_bc[d]) {
            free_map[d] = static_cast<int>(free_dofs.size());
            free_dofs.push_back(d);
        }
    }
    const int nf = static_cast<int>(free_dofs.size());
    if (nf < n_modes) return -1;

    double D[6][6];
    build_iso_D3d(young_E, poisson_nu, D);

    std::vector<double> K(static_cast<size_t>(nf) * nf, 0.0);
    std::vector<double> M_diag(nf, 0.0);
    double Ke[24][24], X[8][3];

    for (int e = 0; e < n_elems; ++e) {
        const int32_t* en = elems + 8 * e;
        int dofs[24];
        for (int a = 0; a < 8; ++a) {
            const int nid = en[a];
            X[a][0] = coords[3 * nid + 0];
            X[a][1] = coords[3 * nid + 1];
            X[a][2] = coords[3 * nid + 2];
            dofs[3 * a + 0] = 3 * nid + 0;
            dofs[3 * a + 1] = 3 * nid + 1;
            dofs[3 * a + 2] = 3 * nid + 2;
        }
        double vol = 0.0;
        build_hex8_Ke_and_vol(X, D, Ke, vol);
        const double m_node = density * vol / 8.0;
        for (int r = 0; r < 24; ++r) {
            const int fr = free_map[dofs[r]];
            if (fr < 0) continue;
            M_diag[fr] += m_node;
            for (int c = 0; c < 24; ++c) {
                const int fc = free_map[dofs[c]];
                if (fc < 0) continue;
                K[static_cast<size_t>(fr) * nf + fc] += Ke[r][c];
            }
        }
    }

    // Symmetrized standard eigenvalue problem: A = M^{-1/2} K M^{-1/2}
    std::vector<double> inv_sqrt_m(nf, 0.0);
    for (int i = 0; i < nf; ++i) {
        inv_sqrt_m[i] = (M_diag[i] > 1e-30) ? (1.0 / std::sqrt(M_diag[i])) : 0.0;
    }
    for (int i = 0; i < nf; ++i) {
        for (int j = 0; j < nf; ++j) {
            K[static_cast<size_t>(i) * nf + j] *= inv_sqrt_m[i] * inv_sqrt_m[j];
        }
    }

    std::vector<double> evals(nf, 0.0);
    std::vector<double> evecs(static_cast<size_t>(nf) * nf, 0.0);
    int rc = aura_deigh_sym(K.data(), evals.data(), evecs.data(), nf);
    if (rc != 0) return rc;

    for (int m = 0; m < n_modes; ++m) {
        const double lam = std::max(0.0, evals[m]);
        out_freqs_hz[m] = std::sqrt(lam) / (2.0 * kPi);
        if (out_modes) {
            double* dst = out_modes + static_cast<size_t>(m) * ndof;
            std::memset(dst, 0, sizeof(double) * ndof);
            for (int i = 0; i < nf; ++i) {
                dst[free_dofs[i]] = evecs[static_cast<size_t>(i) * nf + m] * inv_sqrt_m[i];
            }
        }
    }
    return 0;
}

AURA_API int aura_fea_j2_plastic_2d_tri(
    int n_nodes,
    const double* coords,
    int n_elems,
    const int32_t* elems,
    double young_E,
    double poisson_nu,
    double thickness,
    double yield_stress,
    double hardening_H,
    const double* forces,
    int n_bc,
    const int32_t* bc_dofs,
    const double* bc_vals,
    int n_steps,
    double nr_tol,
    int max_nr_iter,
    double* out_disp,
    double* out_stress,
    double* out_eq_plastic_strain,
    int* out_total_nr_iters) {
    if (n_nodes <= 0 || n_elems <= 0 || !coords || !elems || !forces || !out_disp || n_steps <= 0)
        return -1;
    const int ndof = 2 * n_nodes;
    const double mu = young_E / (2.0 * (1.0 + poisson_nu));
    const double lam = young_E * poisson_nu / ((1.0 + poisson_nu) * (1.0 - 2.0 * poisson_nu));
    const double Kbulk = lam + (2.0 / 3.0) * mu;

    // Precompute CST element B matrices and areas (plane strain: eps_zz = 0, sigma_zz != 0)
    struct TriElem {
        int dofs[6];
        double area;
        double B[3][6]; // rows: eps_xx, eps_yy, gamma_xy
    };
    std::vector<TriElem> te(n_elems);
    for (int e = 0; e < n_elems; ++e) {
        const int n0 = elems[3 * e + 0], n1 = elems[3 * e + 1], n2 = elems[3 * e + 2];
        const double x0 = coords[2 * n0], y0 = coords[2 * n0 + 1];
        const double x1 = coords[2 * n1], y1 = coords[2 * n1 + 1];
        const double x2 = coords[2 * n2], y2 = coords[2 * n2 + 1];
        const double det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        const double area = 0.5 * std::fabs(det);
        te[e].area = area;
        te[e].dofs[0] = 2 * n0; te[e].dofs[1] = 2 * n0 + 1;
        te[e].dofs[2] = 2 * n1; te[e].dofs[3] = 2 * n1 + 1;
        te[e].dofs[4] = 2 * n2; te[e].dofs[5] = 2 * n2 + 1;
        std::memset(te[e].B, 0, sizeof(te[e].B));
        if (std::fabs(det) > 1e-18) {
            const double inv = 1.0 / det;
            const double b0 = (y1 - y2) * inv, c0 = (x2 - x1) * inv;
            const double b1 = (y2 - y0) * inv, c1 = (x0 - x2) * inv;
            const double b2 = (y0 - y1) * inv, c2 = (x1 - x0) * inv;
            te[e].B[0][0] = b0; te[e].B[0][2] = b1; te[e].B[0][4] = b2;
            te[e].B[1][1] = c0; te[e].B[1][3] = c1; te[e].B[1][5] = c2;
            te[e].B[2][0] = c0; te[e].B[2][1] = b0;
            te[e].B[2][2] = c1; te[e].B[2][3] = b1;
            te[e].B[2][4] = c2; te[e].B[2][5] = b2;
        }
    }

    std::vector<uint8_t> is_bc(ndof, 0);
    std::vector<double> bc_v(ndof, 0.0);
    for (int i = 0; i < n_bc; ++i) {
        const int d = bc_dofs[i];
        if (d >= 0 && d < ndof) {
            is_bc[d] = 1;
            bc_v[d] = bc_vals ? bc_vals[i] : 0.0;
        }
    }

    // Internal plastic state per element: plastic strain [ep_xx, ep_yy, ep_zz, gamma_p_xy] and eq_p
    std::vector<double> ep(4 * n_elems, 0.0);
    std::vector<double> eqp(n_elems, 0.0);
    std::vector<double> ep_trial(4 * n_elems, 0.0);
    std::vector<double> eqp_trial(n_elems, 0.0);
    std::vector<double> stress_cur(4 * n_elems, 0.0); // [sxx, syy, szz, sxy]

    std::memset(out_disp, 0, sizeof(double) * ndof);
    int total_nr = 0;

    // 4-component plane-strain J2 radial return helper
    auto eval_j2 = [&](int e, const double u_vec[6],
                       double sig[4], double Dtan[3][3],
                       double ep_out[4], double& eqp_out) {
        // Total strain: [exx, eyy, 0, gxy]
        double eps[3] = {0, 0, 0};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 6; ++c) eps[r] += te[e].B[r][c] * u_vec[c];

        // Elastic trial strain
        const double exx = eps[0] - ep[4 * e + 0];
        const double eyy = eps[1] - ep[4 * e + 1];
        const double ezz = 0.0    - ep[4 * e + 2];
        const double gxy = eps[2] - ep[4 * e + 3];
        const double tr_e = exx + eyy + ezz;

        const double sxx_t = lam * tr_e + 2.0 * mu * exx;
        const double syy_t = lam * tr_e + 2.0 * mu * eyy;
        const double szz_t = lam * tr_e + 2.0 * mu * ezz;
        const double sxy_t = mu * gxy;

        const double p_mean = (sxx_t + syy_t + szz_t) / 3.0;
        const double dxx = sxx_t - p_mean;
        const double dyy = syy_t - p_mean;
        const double dzz = szz_t - p_mean;
        const double dxy = sxy_t;
        const double q_tr = std::sqrt(1.5 * (dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * dxy * dxy));
        const double sy_cur = yield_stress + hardening_H * eqp[e];
        const double f_tr = q_tr - sy_cur;

        // Elastic tangent
        const double c11 = lam + 2.0 * mu;
        if (f_tr <= 0.0 || q_tr < 1e-16) {
            sig[0] = sxx_t; sig[1] = syy_t; sig[2] = szz_t; sig[3] = sxy_t;
            for (int k = 0; k < 4; ++k) ep_out[k] = ep[4 * e + k];
            eqp_out = eqp[e];
            Dtan[0][0] = c11; Dtan[0][1] = lam; Dtan[0][2] = 0.0;
            Dtan[1][0] = lam; Dtan[1][1] = c11; Dtan[1][2] = 0.0;
            Dtan[2][0] = 0.0; Dtan[2][1] = 0.0; Dtan[2][2] = mu;
            return;
        }

        const double dgam = f_tr / (3.0 * mu + hardening_H);
        const double fac = 1.0 - 3.0 * mu * dgam / q_tr;
        const double nxx = 1.5 * dxx / q_tr;
        const double nyy = 1.5 * dyy / q_tr;
        const double nzz = 1.5 * dzz / q_tr;
        const double nxy = 1.5 * dxy / q_tr; // engineering shear factor = 2*nxy

        sig[0] = p_mean + fac * dxx;
        sig[1] = p_mean + fac * dyy;
        sig[2] = p_mean + fac * dzz;
        sig[3] = fac * dxy;

        ep_out[0] = ep[4 * e + 0] + dgam * nxx;
        ep_out[1] = ep[4 * e + 1] + dgam * nyy;
        ep_out[2] = ep[4 * e + 2] + dgam * nzz;
        ep_out[3] = ep[4 * e + 3] + dgam * (2.0 * nxy);
        eqp_out = eqp[e] + dgam;

        // Consistent elastoplastic tangent (Simo & Taylor 1985)
        const double mu_bar = mu * fac;
        const double theta_p = (2.0 * mu) * (1.0 / (1.0 + hardening_H / (3.0 * mu)) - (1.0 - fac));
        // C_ep = K (1 x 1) + 2*mu_bar * I_dev - (2/3)*theta_p * (n x n)  in Voigt [xx, yy, xy]
        // Unit deviatoric normal in tensor form: N_ij = sqrt(3/2) * s_ij / q_tr => N:N = 1
        // Here n_ij = 1.5 * s_ij / q_tr => n_ij = sqrt(3/2) * N_ij, so 2*mu_c * N_ij N_kl = (4/3)*mu_c * n_ij n_kl
        const double Nv[3] = {
            std::sqrt(1.5) * dxx / q_tr,
            std::sqrt(1.5) * dyy / q_tr,
            std::sqrt(1.5) * dxy / q_tr
        };
        const double Idev[3][3] = {
            { 2.0 / 3.0, -1.0 / 3.0, 0.0},
            {-1.0 / 3.0,  2.0 / 3.0, 0.0},
            { 0.0,        0.0,       0.5}
        };
        const double Iv[3] = {1.0, 1.0, 0.0};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                Dtan[r][c] = Kbulk * Iv[r] * Iv[c]
                           + 2.0 * mu_bar * Idev[r][c]
                           - theta_p * Nv[r] * Nv[c];
            }
        }
    };

    for (int step = 1; step <= n_steps; ++step) {
        const double frac = static_cast<double>(step) / n_steps;
        // Apply prescribed BC fraction directly to out_disp
        for (int d = 0; d < ndof; ++d) {
            if (is_bc[d]) out_disp[d] = frac * bc_v[d];
        }

        for (int iter = 0; iter < max_nr_iter; ++iter) {
            ++total_nr;
            std::vector<std::map<int, double>> rows(ndof);
            std::vector<double> f_int(ndof, 0.0);

            for (int e = 0; e < n_elems; ++e) {
                double u_e[6];
                for (int k = 0; k < 6; ++k) u_e[k] = out_disp[te[e].dofs[k]];
                double sig[4], Dtan[3][3], ep_o[4], eqp_o;
                eval_j2(e, u_e, sig, Dtan, ep_o, eqp_o);
                for (int k = 0; k < 4; ++k) {
                    ep_trial[4 * e + k] = ep_o[k];
                    stress_cur[4 * e + k] = sig[k];
                }
                eqp_trial[e] = eqp_o;

                const double vol = te[e].area * thickness;
                const double s3[3] = {sig[0], sig[1], sig[3]};
                for (int r = 0; r < 6; ++r) {
                    double fi = 0.0;
                    for (int k = 0; k < 3; ++k) fi += te[e].B[k][r] * s3[k];
                    f_int[te[e].dofs[r]] += vol * fi;
                }

                // Ke = vol * B^T * Dtan * B
                double DB[3][6] = {{0}};
                for (int r = 0; r < 3; ++r)
                    for (int k = 0; k < 3; ++k)
                        for (int c = 0; c < 6; ++c) DB[r][c] += Dtan[r][k] * te[e].B[k][c];
                for (int r = 0; r < 6; ++r) {
                    auto& row = rows[te[e].dofs[r]];
                    for (int c = 0; c < 6; ++c) {
                        double val = 0.0;
                        for (int k = 0; k < 3; ++k) val += te[e].B[k][r] * DB[k][c];
                        row[te[e].dofs[c]] += vol * val;
                    }
                }
            }

            std::vector<double> R(ndof, 0.0);
            double norm_R = 0.0, norm_F = 0.0;
            for (int d = 0; d < ndof; ++d) {
                if (is_bc[d]) {
                    R[d] = 0.0;
                } else {
                    const double fe = frac * forces[d];
                    R[d] = fe - f_int[d];
                    norm_R += R[d] * R[d];
                    norm_F += fe * fe;
                }
            }
            norm_R = std::sqrt(norm_R);
            norm_F = std::max(1.0, std::sqrt(norm_F));
            if (norm_R / norm_F <= nr_tol) break;

            // Zero out BC rows/cols in tangent matrix
            for (int r = 0; r < ndof; ++r) {
                if (is_bc[r]) {
                    rows[r].clear();
                    rows[r][r] = 1.0;
                } else {
                    for (auto it = rows[r].begin(); it != rows[r].end();) {
                        if (is_bc[it->first]) it = rows[r].erase(it);
                        else ++it;
                    }
                }
            }

            std::vector<int32_t> indptr(ndof + 1, 0), indices;
            std::vector<double> data;
            for (int r = 0; r < ndof; ++r) {
                for (const auto& kv : rows[r]) {
                    indices.push_back(kv.first);
                    data.push_back(kv.second);
                }
                indptr[r + 1] = static_cast<int32_t>(indices.size());
            }

            std::vector<double> du(ndof, 0.0);
            int cg_it = 0;
            double cg_res = 0.0;
            aura_cg_csr_f64(ndof, indptr.data(), indices.data(), data.data(),
                            R.data(), du.data(), 1e-12, 10000, &cg_it, &cg_res);
            for (int d = 0; d < ndof; ++d) {
                if (!is_bc[d]) out_disp[d] += du[d];
            }
        }
        // Commit converged plastic state for this load step
        ep = ep_trial;
        eqp = eqp_trial;
    }

    if (out_stress) std::memcpy(out_stress, stress_cur.data(), sizeof(double) * 4 * n_elems);
    if (out_eq_plastic_strain) std::memcpy(out_eq_plastic_strain, eqp.data(), sizeof(double) * n_elems);
    if (out_total_nr_iters) *out_total_nr_iters = total_nr;
    return 0;
}

/* ============================================================================
 * 4. SEISMIC INDUSTRIAL EXPORTS: 2D Elastic Staggered-Grid CPML & 2D FWI
 * ============================================================================ */

AURA_API void aura_seismic_cpml_init(
    int n, double dh, double dt, int n_pml,
    double v_max, double f0, double R_coef,
    double* b_full, double* a_full,
    double* b_half, double* a_half) {
    const double L_pml = n_pml * dh;
    const double d0 = -3.0 * v_max * std::log(R_coef) / (2.0 * L_pml);
    const double alpha_max = kPi * f0;

    auto eval_ab = [&](double dist_norm, double& b_out, double& a_out) {
        if (dist_norm <= 0.0) {
            b_out = 0.0;
            a_out = 0.0;
            return;
        }
        if (dist_norm > 1.0) dist_norm = 1.0;
        const double d = d0 * dist_norm * dist_norm;
        const double alpha = alpha_max * (1.0 - dist_norm);
        const double b = std::exp(-(d + alpha) * dt);
        const double denom = d + alpha;
        const double a = (denom > 1e-14) ? (d / denom) * (b - 1.0) : 0.0;
        b_out = b;
        a_out = a;
    };

    for (int i = 0; i < n; ++i) {
        double dist_f = 0.0;
        if (i < n_pml) dist_f = (n_pml - i) * dh / L_pml;
        else if (i >= n - n_pml) dist_f = (i - (n - 1 - n_pml)) * dh / L_pml;
        eval_ab(dist_f, b_full[i], a_full[i]);

        // Half-grid position i + 0.5
        const double pos_h = i + 0.5;
        double dist_h = 0.0;
        if (pos_h < n_pml) dist_h = (n_pml - pos_h) * dh / L_pml;
        else if (pos_h > n - 1 - n_pml) dist_h = (pos_h - (n - 1 - n_pml)) * dh / L_pml;
        eval_ab(dist_h, b_half[i], a_half[i]);
    }
}

AURA_API int aura_seismic_elastic2d_cpml_step(
    int nx, int nz,
    double dx, double dz,
    double dt,
    const double* rho,
    const double* lam,
    const double* mu,
    const double* bx_f, const double* ax_f,
    const double* bx_h, const double* ax_h,
    const double* bz_f, const double* az_f,
    const double* bz_h, const double* az_h,
    double* vx, double* vz,
    double* txx, double* tzz, double* txz,
    double* psi) {
    // psi layout: 8 arrays of size nz*nx:
    // 0: dtxx/dx, 1: dtxz/dz, 2: dtxz/dx, 3: dtzz/dz,
    // 4: dvx/dx,  5: dvz/dz,  6: dvx/dz,  7: dvz/dx
    if (nx < 8 || nz < 8 || !rho || !lam || !mu || !vx || !vz || !txx || !tzz || !txz || !psi)
        return -1;
    const size_t N = static_cast<size_t>(nx) * nz;
    double* psi_txx_x = psi + 0 * N;
    double* psi_txz_z = psi + 1 * N;
    double* psi_txz_x = psi + 2 * N;
    double* psi_tzz_z = psi + 3 * N;
    double* psi_vx_x  = psi + 4 * N;
    double* psi_vz_z  = psi + 5 * N;
    double* psi_vx_z  = psi + 6 * N;
    double* psi_vz_x  = psi + 7 * N;

    constexpr double c1 = 9.0 / 8.0;
    constexpr double c2 = -1.0 / 24.0;
    const double idx = 1.0 / dx;
    const double idz = 1.0 / dz;
    const int nthr = get_nthreads();

    // 1. Update velocities vx(z, x+1/2) and vz(z+1/2, x)
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int iz = 2; iz < nz - 2; ++iz) {
        const size_t row = static_cast<size_t>(iz) * nx;
        for (int ix = 2; ix < nx - 2; ++ix) {
            const size_t k = row + ix;
            // dtxx/dx at (iz, ix+1/2)
            double dtxx_dx = (c1 * (txx[k + 1] - txx[k]) + c2 * (txx[k + 2] - txx[k - 1])) * idx;
            // dtxz/dz at (iz, ix+1/2) using txz(iz+1/2, ix+1/2)
            double dtxz_dz = (c1 * (txz[k] - txz[k - nx]) + c2 * (txz[k + nx] - txz[k - 2 * nx])) * idz;
            psi_txx_x[k] = bx_h[ix] * psi_txx_x[k] + ax_h[ix] * dtxx_dx;
            psi_txz_z[k] = bz_f[iz] * psi_txz_z[k] + az_f[iz] * dtxz_dz;
            dtxx_dx += psi_txx_x[k];
            dtxz_dz += psi_txz_z[k];
            const double rho_x = 0.5 * (rho[k] + rho[k + 1]);
            vx[k] += (dt / rho_x) * (dtxx_dx + dtxz_dz);

            // dtxz/dx at (iz+1/2, ix)
            double dtxz_dx = (c1 * (txz[k] - txz[k - 1]) + c2 * (txz[k + 1] - txz[k - 2])) * idx;
            // dtzz/dz at (iz+1/2, ix)
            double dtzz_dz = (c1 * (tzz[k + nx] - tzz[k]) + c2 * (tzz[k + 2 * nx] - tzz[k - nx])) * idz;
            psi_txz_x[k] = bx_f[ix] * psi_txz_x[k] + ax_f[ix] * dtxz_dx;
            psi_tzz_z[k] = bz_h[iz] * psi_tzz_z[k] + az_h[iz] * dtzz_dz;
            dtxz_dx += psi_txz_x[k];
            dtzz_dz += psi_tzz_z[k];
            const double rho_z = 0.5 * (rho[k] + rho[k + nx]);
            vz[k] += (dt / rho_z) * (dtxz_dx + dtzz_dz);
        }
    }

    // 2. Update stresses txx(z, x), tzz(z, x), txz(z+1/2, x+1/2)
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int iz = 2; iz < nz - 2; ++iz) {
        const size_t row = static_cast<size_t>(iz) * nx;
        for (int ix = 2; ix < nx - 2; ++ix) {
            const size_t k = row + ix;
            double dvx_dx = (c1 * (vx[k] - vx[k - 1]) + c2 * (vx[k + 1] - vx[k - 2])) * idx;
            double dvz_dz = (c1 * (vz[k] - vz[k - nx]) + c2 * (vz[k + nx] - vz[k - 2 * nx])) * idz;
            psi_vx_x[k] = bx_f[ix] * psi_vx_x[k] + ax_f[ix] * dvx_dx;
            psi_vz_z[k] = bz_f[iz] * psi_vz_z[k] + az_f[iz] * dvz_dz;
            dvx_dx += psi_vx_x[k];
            dvz_dz += psi_vz_z[k];
            const double l = lam[k], m = mu[k];
            txx[k] += dt * ((l + 2.0 * m) * dvx_dx + l * dvz_dz);
            tzz[k] += dt * (l * dvx_dx + (l + 2.0 * m) * dvz_dz);

            double dvx_dz = (c1 * (vx[k + nx] - vx[k]) + c2 * (vx[k + 2 * nx] - vx[k - nx])) * idz;
            double dvz_dx = (c1 * (vz[k + 1] - vz[k]) + c2 * (vz[k + 2] - vz[k - 1])) * idx;
            psi_vx_z[k] = bz_h[iz] * psi_vx_z[k] + az_h[iz] * dvx_dz;
            psi_vz_x[k] = bx_h[ix] * psi_vz_x[k] + ax_h[ix] * dvz_dx;
            dvx_dz += psi_vx_z[k];
            dvz_dx += psi_vz_x[k];
            // Harmonic average of mu at half-grid (iz+1/2, ix+1/2)
            const double m0 = mu[k], m1 = mu[k + 1], m2 = mu[k + nx], m3 = mu[k + nx + 1];
            const double mu_h = (m0 > 0 && m1 > 0 && m2 > 0 && m3 > 0)
                ? 4.0 / (1.0 / m0 + 1.0 / m1 + 1.0 / m2 + 1.0 / m3) : 0.0;
            txz[k] += dt * mu_h * (dvx_dz + dvz_dx);
        }
    }
    return 0;
}

AURA_API int aura_seismic_fwi2d_grad(
    int nx, int nz,
    double dx, double dz,
    double dt, int nt,
    const double* vel,
    const double* damp,
    int sx, int sz,
    const double* src_wavelet,
    int n_rec,
    const int32_t* rx,
    const int32_t* rz,
    const double* obs_data,
    double* out_syn_data,
    double* out_grad,
    double* out_misfit) {
    if (nx < 10 || nz < 10 || nt <= 2 || !vel || !src_wavelet || n_rec <= 0 || !rx || !rz)
        return -1;
    const size_t N = static_cast<size_t>(nx) * nz;

    // Store forward wavefield history u[t, z, x] for exact discrete adjoint correlation
    std::vector<double> u_hist(static_cast<size_t>(nt) * N, 0.0);
    std::vector<double> u_prev(N, 0.0), u_curr(N, 0.0), u_next(N, 0.0);
    std::vector<double> syn(static_cast<size_t>(n_rec) * nt, 0.0);

    const size_t s_idx = static_cast<size_t>(sz) * nx + sx;
    const double dt2 = dt * dt;

    // 1. Forward pass: u_next = step(u_prev, u_curr) + dt^2 * v^2 * src[t]
    for (int t = 0; t < nt; ++t) {
        std::memcpy(u_hist.data() + static_cast<size_t>(t) * N, u_curr.data(), sizeof(double) * N);
        for (int r = 0; r < n_rec; ++r) {
            syn[static_cast<size_t>(r) * nt + t] = u_curr[static_cast<size_t>(rz[r]) * nx + rx[r]];
        }
        aura_seismic_acoustic2d_step(nx, nz, dx, dz, dt, vel, damp,
                                     u_prev.data(), u_curr.data(), u_next.data());
        u_next[s_idx] += dt2 * vel[s_idx] * vel[s_idx] * src_wavelet[t];
        u_prev.swap(u_curr);
        u_curr.swap(u_next);
    }

    if (out_syn_data) {
        std::memcpy(out_syn_data, syn.data(), sizeof(double) * n_rec * nt);
    }

    // If obs_data is NULL, forward-only mode
    if (!obs_data || !out_grad) {
        if (out_misfit) *out_misfit = 0.0;
        return 0;
    }

    // 2. Misfit & residual
    double misfit = 0.0;
    std::vector<double> resid(static_cast<size_t>(n_rec) * nt, 0.0);
    for (size_t k = 0; k < resid.size(); ++k) {
        const double d = syn[k] - obs_data[k];
        resid[k] = d;
        misfit += 0.5 * d * d;
    }
    if (out_misfit) *out_misfit = misfit;

    // 3. Exact discrete adjoint backward pass
    // Forward scheme (undamped): u^{t+1} = 2 u^t - u^{t-1} + dt^2 * v^2 * L(u^t) + dt^2 * v^2 * s^t
    // With damping factor d_i: u^{t+1} = d_i * (2 u^t - u^{t-1} + dt^2 * v^2 * L(u^t)) + dt^2 * v^2 * s^t
    // Adjoint gradient w.r.t. v_i: sum_t q^{t+1}_i * (d u^{t+1}_i / d v_i)
    // where d u^{t+1}_i / d v_i = (2 / v_i) * (u^{t+1}_i - d_i * (2 u^t_i - u^{t-1}_i))
    // Using the exact scaled adjoint wavefield q where L is symmetric:
    std::memset(out_grad, 0, sizeof(double) * N);
    std::vector<double> q_next(N, 0.0), q_curr(N, 0.0), q_prev(N, 0.0);
    std::vector<double> v2(N);
    for (size_t k = 0; k < N; ++k) v2[k] = vel[k] * vel[k];

    constexpr double c0 = -205.0 / 72.0;
    constexpr double c1 = 8.0 / 5.0;
    constexpr double c2 = -1.0 / 5.0;
    constexpr double c3 = 8.0 / 315.0;
    constexpr double c4 = -1.0 / 560.0;
    const double idx2 = 1.0 / (dx * dx), idz2 = 1.0 / (dz * dz);
    const int nthr = get_nthreads();

    // q_curr represents lambda^{t} = dJ/du^{t}
    for (int t = nt - 1; t >= 1; --t) {
        // Inject receiver residual at time t into q_curr
        for (int r = 0; r < n_rec; ++r) {
            q_curr[static_cast<size_t>(rz[r]) * nx + rx[r]] += resid[static_cast<size_t>(r) * nt + t];
        }

        // Accumulate exact gradient from step (t-1 -> t):
        // u^t = damp * (2*u^{t-1} - u^{t-2} + dt^2 * v^2 * L(u^{t-1})) + dt^2 * v^2 * src^{t-1}
        const double* u_tm1 = u_hist.data() + static_cast<size_t>(t - 1) * N;
        const double* u_tm2 = (t >= 2) ? (u_hist.data() + static_cast<size_t>(t - 2) * N) : nullptr;
        const double* u_t   = u_hist.data() + static_cast<size_t>(t) * N;

        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (size_t k = 0; k < N; ++k) {
            const double dm = damp ? damp[k] : 1.0;
            const double u2 = u_tm2 ? u_tm2[k] : 0.0;
            const double term = u_t[k] - dm * (2.0 * u_tm1[k] - u2);
            out_grad[k] += q_curr[k] * (2.0 / vel[k]) * term;
        }

        // Compute q_prev (lambda^{t-1}) = A^T * q_curr - B^T * q_next
        // where A_{ij} = dm_i * (2 delta_{ij} + dt^2 * v_i^2 * L_{ij}), B_{ij} = dm_i * delta_{ij}
        // So (A^T q)_j = 2*dm_j*q_j + dt^2 * sum_i L_{ji} * (dm_i * v_i^2 * q_i)
        std::vector<double> wq(N, 0.0);
        for (size_t k = 0; k < N; ++k) {
            const double dm = damp ? damp[k] : 1.0;
            wq[k] = dm * v2[k] * q_curr[k];
        }
        std::fill(q_prev.begin(), q_prev.end(), 0.0);
        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int iz = 4; iz < nz - 4; ++iz) {
            const size_t row = static_cast<size_t>(iz) * nx;
            for (int ix = 4; ix < nx - 4; ++ix) {
                const size_t k = row + ix;
                const double dm = damp ? damp[k] : 1.0;
                const double lap =
                    (c0 * wq[k] +
                     c1 * (wq[k + 1] + wq[k - 1]) +
                     c2 * (wq[k + 2] + wq[k - 2]) +
                     c3 * (wq[k + 3] + wq[k - 3]) +
                     c4 * (wq[k + 4] + wq[k - 4])) * idx2 +
                    (c0 * wq[k] +
                     c1 * (wq[k + nx] + wq[k - nx]) +
                     c2 * (wq[k + 2 * nx] + wq[k - 2 * nx]) +
                     c3 * (wq[k + 3 * nx] + wq[k - 3 * nx]) +
                     c4 * (wq[k + 4 * nx] + wq[k - 4 * nx])) * idz2;
                q_prev[k] = 2.0 * dm * q_curr[k] - dm * q_next[k] + dt2 * lap;
            }
        }
        q_next.swap(q_curr);
        q_curr.swap(q_prev);
    }

    return 0;
}

}  // extern "C"
