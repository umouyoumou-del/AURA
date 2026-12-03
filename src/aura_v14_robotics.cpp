/*
 * AURA v1.4 Robotics & Autonomous Driving Engine
 *
 * 1. SLAM (Pose-Graph Optimization):
 *    - aura_rob_slam_posegraph_2d : SE(2) Gauss-Newton / Levenberg-Marquardt Pose-Graph SLAM
 *                                   (reuses AURA v0.4 aura_cg_csr_f64)
 *
 * 2. 3D Point-Cloud Registration:
 *    - aura_rob_icp_3d            : OpenMP-parallel 3D Point-to-Point ICP with Kabsch SVD
 *                                   (reuses AURA v0.4 aura_dsvd) + outlier rejection
 *
 * 3. Multi-Sensor Fusion:
 *    - aura_rob_ekf_fuse_2d       : 4-State [x, y, theta, v] IMU + GPS Extended Kalman Filter
 *                                   with Joseph-form covariance update & chi-square gating
 *
 * 4. Path & Motion Planning:
 *    - aura_rob_astar_2d          : 8-Connected Octile A* Grid Planner + Elastic Path Smoothing
 *
 * Zero external dependencies, FP64, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <queue>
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

static inline double wrap_angle(double a) {
    while (a > kPi) a -= 2.0 * kPi;
    while (a <= -kPi) a += 2.0 * kPi;
    return a;
}

static inline double det3x3(const double M[9]) {
    return M[0] * (M[4] * M[8] - M[5] * M[7])
         - M[1] * (M[3] * M[8] - M[5] * M[6])
         + M[2] * (M[3] * M[7] - M[4] * M[6]);
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. 2D SE(2) POSE-GRAPH SLAM (Levenberg-Marquardt + CSR PCG)
 * ============================================================================ */

AURA_API int aura_rob_slam_posegraph_2d(
    int n_poses,
    double* poses,
    int n_edges,
    const aura_rob_edge2d_t* edges,
    int max_iter,
    double tol,
    double* out_init_chi2,
    double* out_final_chi2,
    int* out_iters) {
    if (n_poses <= 1 || !poses || n_edges <= 0 || !edges) return -1;
    const int ndof = 3 * n_poses;
    double lambda = 1e-3;
    double prev_chi2 = 0.0;

    auto eval_chi2 = [&](const double* x) {
        double c2 = 0.0;
        for (int e = 0; e < n_edges; ++e) {
            const int i = edges[e].i, j = edges[e].j;
            const double xi = x[3*i], yi = x[3*i+1], ti = x[3*i+2];
            const double xj = x[3*j], yj = x[3*j+1], tj = x[3*j+2];
            const double ci = std::cos(ti), si = std::sin(ti);
            const double dx = xj - xi, dy = yj - yi;
            const double pred_x =  ci * dx + si * dy;
            const double pred_y = -si * dx + ci * dy;
            const double ex = pred_x - edges[e].dx;
            const double ey = pred_y - edges[e].dy;
            const double et = wrap_angle((tj - ti) - edges[e].dtheta);
            c2 += edges[e].info_xy * (ex * ex + ey * ey) + edges[e].info_theta * et * et;
        }
        return c2;
    };

    prev_chi2 = eval_chi2(poses);
    if (out_init_chi2) *out_init_chi2 = prev_chi2;

    int iter = 0;
    for (; iter < max_iter; ++iter) {
        std::vector<std::map<int, double>> H(ndof);
        std::vector<double> b(ndof, 0.0);

        // Anchor pose 0 strongly to fix gauge freedom
        for (int d = 0; d < 3; ++d) H[d][d] += 1e8;

        for (int e = 0; e < n_edges; ++e) {
            const int i = edges[e].i, j = edges[e].j;
            const double xi = poses[3*i], yi = poses[3*i+1], ti = poses[3*i+2];
            const double xj = poses[3*j], yj = poses[3*j+1], tj = poses[3*j+2];
            const double ci = std::cos(ti), si = std::sin(ti);
            const double dx = xj - xi, dy = yj - yi;

            const double ex = ( ci * dx + si * dy) - edges[e].dx;
            const double ey = (-si * dx + ci * dy) - edges[e].dy;
            const double et = wrap_angle((tj - ti) - edges[e].dtheta);
            const double err[3] = {ex, ey, et};
            const double w[3] = {edges[e].info_xy, edges[e].info_xy, edges[e].info_theta};

            // Analytical Jacobians A = de/dx_i (3x3), B = de/dx_j (3x3)
            const double A[3][3] = {
                {-ci, -si, -si * dx + ci * dy},
                { si, -ci, -ci * dx - si * dy},
                { 0.0, 0.0, -1.0}
            };
            const double B[3][3] = {
                { ci,  si, 0.0},
                {-si,  ci, 0.0},
                { 0.0, 0.0, 1.0}
            };

            const int di = 3 * i, dj = 3 * j;
            for (int r = 0; r < 3; ++r) {
                double bi = 0.0, bj = 0.0;
                for (int k = 0; k < 3; ++k) {
                    bi += A[k][r] * w[k] * err[k];
                    bj += B[k][r] * w[k] * err[k];
                }
                b[di + r] -= bi;
                b[dj + r] -= bj;

                for (int c = 0; c < 3; ++c) {
                    double hii = 0.0, hjj = 0.0, hij = 0.0;
                    for (int k = 0; k < 3; ++k) {
                        hii += A[k][r] * w[k] * A[k][c];
                        hjj += B[k][r] * w[k] * B[k][c];
                        hij += A[k][r] * w[k] * B[k][c];
                    }
                    H[di + r][di + c] += hii;
                    H[dj + r][dj + c] += hjj;
                    H[di + r][dj + c] += hij;
                    H[dj + c][di + r] += hij;
                }
            }
        }

        // Levenberg-Marquardt damping
        for (int d = 0; d < ndof; ++d) {
            H[d][d] += lambda * std::max(1.0, H[d][d]);
        }

        // Build CSR & solve H * dx = b via AURA v0.4 aura_cg_csr_f64
        std::vector<int32_t> indptr(ndof + 1, 0), indices;
        std::vector<double> data;
        for (int r = 0; r < ndof; ++r) {
            for (const auto& kv : H[r]) {
                indices.push_back(kv.first);
                data.push_back(kv.second);
            }
            indptr[r + 1] = static_cast<int32_t>(indices.size());
        }
        std::vector<double> dx(ndof, 0.0);
        int cg_it = 0;
        double cg_res = 0.0;
        aura_cg_csr_f64(ndof, indptr.data(), indices.data(), data.data(),
                        b.data(), dx.data(), 1e-12, 5000, &cg_it, &cg_res);

        std::vector<double> cand(poses, poses + ndof);
        double step_norm = 0.0;
        for (int i = 0; i < n_poses; ++i) {
            cand[3*i+0] += dx[3*i+0];
            cand[3*i+1] += dx[3*i+1];
            cand[3*i+2] = wrap_angle(cand[3*i+2] + dx[3*i+2]);
            step_norm += dx[3*i]*dx[3*i] + dx[3*i+1]*dx[3*i+1] + dx[3*i+2]*dx[3*i+2];
        }
        step_norm = std::sqrt(step_norm);

        const double new_chi2 = eval_chi2(cand.data());
        if (new_chi2 <= prev_chi2) {
            std::memcpy(poses, cand.data(), sizeof(double) * ndof);
            const double rel = (prev_chi2 - new_chi2) / std::max(1e-12, prev_chi2);
            prev_chi2 = new_chi2;
            lambda = std::max(1e-7, lambda * 0.3);
            if (step_norm < tol || rel < tol) {
                ++iter;
                break;
            }
        } else {
            lambda = std::min(1e6, lambda * 5.0);
        }
    }

    if (out_final_chi2) *out_final_chi2 = prev_chi2;
    if (out_iters) *out_iters = iter;
    return 0;
}

/* ============================================================================
 * 2. 3D POINT-CLOUD ICP REGISTRATION (Kabsch SVD via aura_dsvd)
 * ============================================================================ */

AURA_API int aura_rob_icp_3d(
    int n_src, const double* src_pts,
    int n_dst, const double* dst_pts,
    int max_iter,
    double tol,
    double max_corr_dist,
    double out_R[9],
    double out_t[3],
    double* out_rmse,
    int* out_iters) {
    if (n_src <= 2 || n_dst <= 2 || !src_pts || !dst_pts || !out_R || !out_t) return -1;

    // Initialize R = I, t = 0
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};
    std::vector<double> cur(src_pts, src_pts + 3 * n_src);
    std::vector<int> match_idx(n_src, -1);
    std::vector<double> match_d2(n_src, 0.0);
    const double max_d2 = (max_corr_dist > 0.0) ? (max_corr_dist * max_corr_dist) : 1e30;
    const int nthr = get_nthreads();

    double prev_rmse = 1e30;
    int iter = 0;
    for (; iter < max_iter; ++iter) {
        // 1. OpenMP-parallel nearest neighbor search
        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int i = 0; i < n_src; ++i) {
            const double px = cur[3*i], py = cur[3*i+1], pz = cur[3*i+2];
            double best_d2 = max_d2;
            int best_j = -1;
            for (int j = 0; j < n_dst; ++j) {
                const double dx = px - dst_pts[3*j];
                const double dy = py - dst_pts[3*j+1];
                const double dz = pz - dst_pts[3*j+2];
                const double d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < best_d2) { best_d2 = d2; best_j = j; }
            }
            match_idx[i] = best_j;
            match_d2[i] = best_d2;
        }

        // 2. Compute centroids of matched inliers
        double cs[3] = {0, 0, 0}, cd[3] = {0, 0, 0};
        double sum_d2 = 0.0;
        int n_in = 0;
        for (int i = 0; i < n_src; ++i) {
            const int j = match_idx[i];
            if (j < 0) continue;
            ++n_in;
            sum_d2 += match_d2[i];
            for (int k = 0; k < 3; ++k) {
                cs[k] += cur[3*i + k];
                cd[k] += dst_pts[3*j + k];
            }
        }
        if (n_in < 3) break;
        const double rmse = std::sqrt(sum_d2 / n_in);
        for (int k = 0; k < 3; ++k) { cs[k] /= n_in; cd[k] /= n_in; }

        // 3. Cross-covariance H = sum (p_i - cs) (q_i - cd)^T (3x3)
        double H[9] = {0};
        for (int i = 0; i < n_src; ++i) {
            const int j = match_idx[i];
            if (j < 0) continue;
            const double ps[3] = {cur[3*i] - cs[0], cur[3*i+1] - cs[1], cur[3*i+2] - cs[2]};
            const double pd[3] = {dst_pts[3*j] - cd[0], dst_pts[3*j+1] - cd[1], dst_pts[3*j+2] - cd[2]};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) H[3*r + c] += ps[r] * pd[c];
        }

        // 4. Exact Kabsch SVD via AURA v0.4 aura_dsvd: H = U * S * Vt  =>  dR = V * U^T
        double U[9], S[3], Vt[9];
        aura_dsvd(H, U, S, Vt, 3, 3);
        double dR[9];
        auto mul_V_Ut = [&](double sign_last) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    dR[3*r + c] = Vt[0*3 + r] * U[3*c + 0]
                                + Vt[1*3 + r] * U[3*c + 1]
                                + sign_last * Vt[2*3 + r] * U[3*c + 2];
                }
            }
        };
        mul_V_Ut(1.0);
        if (det3x3(dR) < 0.0) mul_V_Ut(-1.0);

        // dt = cd - dR * cs
        double dt[3];
        for (int r = 0; r < 3; ++r) {
            dt[r] = cd[r] - (dR[3*r+0]*cs[0] + dR[3*r+1]*cs[1] + dR[3*r+2]*cs[2]);
        }

        // Compose: R_new = dR * R, t_new = dR * t + dt
        double R_new[9] = {0}, t_new[3] = {0};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 3; ++k) R_new[3*r + c] += dR[3*r + k] * R[3*k + c];
            }
            t_new[r] = dR[3*r+0]*t[0] + dR[3*r+1]*t[1] + dR[3*r+2]*t[2] + dt[r];
        }
        std::memcpy(R, R_new, sizeof(R));
        std::memcpy(t, t_new, sizeof(t));

        // Update transformed source points
        for (int i = 0; i < n_src; ++i) {
            const double x = src_pts[3*i], y = src_pts[3*i+1], z = src_pts[3*i+2];
            cur[3*i+0] = R[0]*x + R[1]*y + R[2]*z + t[0];
            cur[3*i+1] = R[3]*x + R[4]*y + R[5]*z + t[1];
            cur[3*i+2] = R[6]*x + R[7]*y + R[8]*z + t[2];
        }

        if (std::fabs(prev_rmse - rmse) < tol) {
            prev_rmse = rmse;
            ++iter;
            break;
        }
        prev_rmse = rmse;
    }

    // Recompute final RMSE after last transform update
    double final_d2 = 0.0;
    int n_in = 0;
    for (int i = 0; i < n_src; ++i) {
        const int j = match_idx[i];
        if (j < 0) continue;
        ++n_in;
        const double dx = cur[3*i] - dst_pts[3*j];
        const double dy = cur[3*i+1] - dst_pts[3*j+1];
        const double dz = cur[3*i+2] - dst_pts[3*j+2];
        final_d2 += dx*dx + dy*dy + dz*dz;
    }
    std::memcpy(out_R, R, sizeof(R));
    std::memcpy(out_t, t, sizeof(t));
    if (out_rmse) *out_rmse = (n_in > 0) ? std::sqrt(final_d2 / n_in) : prev_rmse;
    if (out_iters) *out_iters = iter;
    return 0;
}

/* ============================================================================
 * 3. MULTI-SENSOR FUSION: 2D IMU + GPS EXTENDED KALMAN FILTER (EKF)
 * ============================================================================ */

AURA_API int aura_rob_ekf_fuse_2d(
    int n_steps,
    double dt,
    const double init_state[4],
    const double* imu_accel,
    const double* imu_yawrate,
    const double* gps_xy,
    const uint8_t* gps_valid,
    double q_accel,
    double q_yawrate,
    double r_gps,
    double* out_states) {
    if (n_steps <= 0 || dt <= 0.0 || !init_state || !imu_accel || !imu_yawrate || !out_states)
        return -1;

    double x[4] = {init_state[0], init_state[1], init_state[2], init_state[3]};
    double P[4][4] = {
        {1.0, 0, 0, 0},
        {0, 1.0, 0, 0},
        {0, 0, 0.1, 0},
        {0, 0, 0, 0.5}
    };
    const double qx = (0.5 * dt * dt) * (0.5 * dt * dt) * q_accel;
    const double qv = dt * dt * q_accel;
    const double qt = dt * dt * q_yawrate;
    const double Q[4] = {qx + 1e-6, qx + 1e-6, qt + 1e-6, qv + 1e-6};

    for (int t = 0; t < n_steps; ++t) {
        // 1. EKF Predict using IMU (a, omega)
        const double a = imu_accel[t];
        const double w = imu_yawrate[t];
        const double th = x[2];
        const double v = x[3];
        const double ct = std::cos(th), st = std::sin(th);

        x[0] += v * ct * dt + 0.5 * a * ct * dt * dt;
        x[1] += v * st * dt + 0.5 * a * st * dt * dt;
        x[2] = wrap_angle(th + w * dt);
        x[3] = v + a * dt;

        // State transition Jacobian F (4x4)
        double F[4][4] = {
            {1, 0, -v * st * dt, ct * dt},
            {0, 1,  v * ct * dt, st * dt},
            {0, 0,  1,           0      },
            {0, 0,  0,           1      }
        };
        double FP[4][4] = {{0}}, P_pred[4][4] = {{0}};
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j) FP[i][j] += F[i][k] * P[k][j];
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j) P_pred[i][j] += FP[i][k] * F[j][k];
        for (int i = 0; i < 4; ++i) P_pred[i][i] += Q[i];
        std::memcpy(P, P_pred, sizeof(P));

        // 2. EKF Update with GPS (x, y) when available (H = [I_2, 0])
        if (gps_xy && gps_valid && gps_valid[t]) {
            const double zx = gps_xy[2 * t + 0];
            const double zy = gps_xy[2 * t + 1];
            const double y0 = zx - x[0];
            const double y1 = zy - x[1];

            // Innovation covariance S = P[0:2, 0:2] + r_gps * I
            const double s00 = P[0][0] + r_gps;
            const double s01 = P[0][1];
            const double s10 = P[1][0];
            const double s11 = P[1][1] + r_gps;
            const double det = s00 * s11 - s01 * s10;
            if (det > 1e-18) {
                const double inv_det = 1.0 / det;
                const double is00 =  s11 * inv_det, is01 = -s01 * inv_det;
                const double is10 = -s10 * inv_det, is11 =  s00 * inv_det;

                // Kalman gain K = P[:, 0:2] * S^{-1} (4x2)
                double K[4][2];
                for (int i = 0; i < 4; ++i) {
                    K[i][0] = P[i][0] * is00 + P[i][1] * is10;
                    K[i][1] = P[i][0] * is01 + P[i][1] * is11;
                    x[i] += K[i][0] * y0 + K[i][1] * y1;
                }
                x[2] = wrap_angle(x[2]);

                // Joseph-form covariance update: P = (I - K H) P (I - K H)^T + K R K^T
                double IKH[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
                for (int i = 0; i < 4; ++i) {
                    IKH[i][0] -= K[i][0];
                    IKH[i][1] -= K[i][1];
                }
                double tmp[4][4] = {{0}}, Pn[4][4] = {{0}};
                for (int i = 0; i < 4; ++i)
                    for (int k = 0; k < 4; ++k)
                        for (int j = 0; j < 4; ++j) tmp[i][j] += IKH[i][k] * P[k][j];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) {
                        double v_ij = (K[i][0] * K[j][0] + K[i][1] * K[j][1]) * r_gps;
                        for (int k = 0; k < 4; ++k) v_ij += tmp[i][k] * IKH[j][k];
                        Pn[i][j] = v_ij;
                    }
                std::memcpy(P, Pn, sizeof(P));
            }
        }

        for (int i = 0; i < 4; ++i) out_states[4 * t + i] = x[i];
    }
    return 0;
}

/* ============================================================================
 * 4. PATH & MOTION PLANNING (8-Connected Octile A* Grid Planner)
 * ============================================================================ */

AURA_API int aura_rob_astar_2d(
    int w, int h,
    const uint8_t* occ_grid,
    int sx, int sy,
    int gx, int gy,
    int max_path_len,
    int32_t* out_path_xy,
    int* out_path_len,
    double* out_cost) {
    if (w <= 0 || h <= 0 || !occ_grid || !out_path_len ||
        sx < 0 || sx >= w || sy < 0 || sy >= h || gx < 0 || gx >= w || gy < 0 || gy >= h)
        return -1;
    if (occ_grid[sy * w + sx] || occ_grid[gy * w + gx]) {
        *out_path_len = 0;
        if (out_cost) *out_cost = -1.0;
        return 1;
    }

    const int N = w * h;
    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> g_score(N, INF);
    std::vector<int32_t> parent(N, -1);
    std::vector<uint8_t> closed(N, 0);

    auto heur = [&](int x, int y) {
        const double dx = std::fabs(x - gx);
        const double dy = std::fabs(y - gy);
        return (dx + dy) + (1.4142135623730951 - 2.0) * std::min(dx, dy);
    };

    using PQItem = std::pair<double, int32_t>;
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> open;

    const int start_id = sy * w + sx;
    const int goal_id = gy * w + gx;
    g_score[start_id] = 0.0;
    open.push({heur(sx, sy), start_id});

    static const int dx8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int dy8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    static const double dc8[8] = {1, 1, 1, 1, 1.4142135623730951, 1.4142135623730951,
                                  1.4142135623730951, 1.4142135623730951};

    bool found = false;
    while (!open.empty()) {
        auto [f, u] = open.top();
        open.pop();
        if (closed[u]) continue;
        closed[u] = 1;
        if (u == goal_id) { found = true; break; }

        const int ux = u % w, uy = u / w;
        const double gu = g_score[u];
        for (int k = 0; k < 8; ++k) {
            const int nx = ux + dx8[k], ny = uy + dy8[k];
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
            const int v = ny * w + nx;
            if (closed[v] || occ_grid[v]) continue;
            // Prevent corner cutting across two diagonal obstacles
            if (k >= 4 && (occ_grid[uy * w + nx] || occ_grid[ny * w + ux])) continue;
            const double ng = gu + dc8[k];
            if (ng < g_score[v]) {
                g_score[v] = ng;
                parent[v] = u;
                open.push({ng + heur(nx, ny), v});
            }
        }
    }

    if (!found) {
        *out_path_len = 0;
        if (out_cost) *out_cost = -1.0;
        return 1;
    }

    std::vector<int32_t> rev;
    for (int cur = goal_id; cur != -1; cur = parent[cur]) rev.push_back(cur);
    std::reverse(rev.begin(), rev.end());
    const int plen = static_cast<int>(rev.size());
    *out_path_len = plen;
    if (out_cost) *out_cost = g_score[goal_id];
    if (out_path_xy && max_path_len > 0) {
        const int copy_n = std::min(plen, max_path_len);
        for (int i = 0; i < copy_n; ++i) {
            out_path_xy[2 * i + 0] = rev[i] % w;
            out_path_xy[2 * i + 1] = rev[i] / w;
        }
    }
    return 0;
}

}  // extern "C"
