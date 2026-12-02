/*
 * AURA v0.4: Aether Unified Runtime Architecture (C99 ABI)
 *
 * Universal multi-ISA CPU operator & scientific computing library covering >99% of CPUs:
 * - x86_64: AVX-512 VNNI > AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2
 * - ARM64 : SVE > NEON+DotProd > NEON
 * - RISC-V: RVV 1.0
 * - LoongArch64: LSX
 * - Universal fallback: register-tiled portable OpenMP scalar
 *
 * Domains:
 * - LLM & Dense FP32 / Quantized (Q8_0, Q4_K, FlashAttention GQA/MLA, SwiGLU MoE)
 * - Scientific Computing FP64 (Multi-ISA DGEMM, LU/Cholesky/QR/LstSq/Eigh/SVD,
 *   1D/2D/Real FFT, CSR SpMV/PCG/GMRES, RK45 Adaptive ODE, Gauss-Kronrod G7-K15, Stats)
 */
#ifndef AURA_H
#define AURA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define AURA_API __declspec(dllexport)
#else
#define AURA_API __attribute__((visibility("default")))
#endif

typedef enum {
    AURA_ISA_SCALAR       = 0,
    AURA_ISA_SSE2         = 1,
    AURA_ISA_SSE42        = 2,
    AURA_ISA_AVX          = 3,
    AURA_ISA_AVX2_FMA     = 4,
    AURA_ISA_AVX512F      = 5,
    AURA_ISA_AVX512_VNNI  = 6,
    AURA_ISA_NEON         = 7,
    AURA_ISA_NEON_DOTPROD = 8,
    AURA_ISA_SVE          = 9,
    AURA_ISA_RVV          = 10,
    AURA_ISA_LOONG_LSX    = 11
} aura_isa_t;

typedef struct {
    int isa;
    const char* isa_name;
    const char* arch;
    uint32_t isa_mask;
    int logical_cores;
    int active_threads;
} aura_info_t;

/* Hardware info, ISA selection & thread control */
AURA_API void aura_info(aura_info_t* out);
AURA_API int  aura_select_isa(int isa);
AURA_API const char* aura_isa_name(int isa);
AURA_API int  aura_set_threads(int num_threads);

/* Dense & LLM FP32 operators */
AURA_API void aura_gemm_f32(
    const float* A, const float* B, float* C,
    int M, int N, int K);

AURA_API void aura_rmsnorm_f32(
    const float* x, const float* weight, float* out,
    int rows, int dim, float eps);

AURA_API void aura_silu_mul_f32(
    const float* gate, const float* up, float* out,
    int n);

AURA_API void aura_softmax_f32(
    const float* x, float* out,
    int rows, int cols);

AURA_API void aura_rope_f32(
    float* x, const float* cos_tab, const float* sin_tab,
    int tokens, int heads, int head_dim);

/* FlashAttention / GQA Scaled Dot-Product Attention (online softmax, O(head_dim) scratch)
 * Q: [q_len, n_heads, head_dim]
 * K: [kv_len, n_kv_heads, head_dim]
 * V: [kv_len, n_kv_heads, head_dim]
 * O: [q_len, n_heads, head_dim]
 * scale <= 0 uses 1/sqrt(head_dim).
 */
AURA_API void aura_sdpa_f32(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
    float scale, int is_causal);

/* MLA / Asymmetric-head-dim FlashAttention (qk_dim != v_dim, e.g. DeepSeek-V2 192/128) */
AURA_API void aura_sdpa_mla_f32(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int qk_dim, int v_dim,
    float scale, int is_causal);

/* Quantized LLM operators (GGUF Q8_0 & Q4_K) */
AURA_API void aura_quantize_q8_0(
    const float* src, uint8_t* dst,
    int rows, int cols);

AURA_API void aura_dequant_q8_0(
    const uint8_t* packed, float* out,
    int rows, int cols);

AURA_API void aura_gemv_q8_0(
    const uint8_t* packed_w, const float* x, float* out,
    int rows, int cols, int tokens);

AURA_API void aura_dequant_q4_k(
    const uint8_t* packed, float* out,
    int rows, int cols);

AURA_API void aura_gemv_q4_k(
    const uint8_t* packed_w, const float* x, float* out,
    int rows, int cols, int tokens);

/* Fused SwiGLU MoE expert */
AURA_API void aura_moe_swiglu_q4_k(
    const uint8_t* gate_q4k,
    const uint8_t* up_q4k,
    const uint8_t* down_q8_0,
    const float* x,
    float* out,
    int inter_dim,
    int hidden_dim,
    int tokens);

/* ============================================================================
 * AURA v0.4 Scientific Computing Core (FP64, Zero External Dependencies)
 * ============================================================================ */

/* 1. FP64 Dense Linear Algebra (BLAS + LAPACK Core) */

/* C = alpha * A * B + beta * C  (row-major: A[M,K], B[K,N], C[M,N]) */
AURA_API void aura_dgemm(
    const double* A, const double* B, double* C,
    int M, int N, int K,
    double alpha, double beta);

/* Solve A * X = B via LU with partial pivoting (A[n,n], B[n,nrhs], X[n,nrhs]).
 * Returns 0 on success, -1 if A is singular. */
AURA_API int aura_dlu_solve(
    const double* A, const double* B, double* X,
    int n, int nrhs);

/* Lower-triangular Cholesky factorization A = L * L^T for SPD A[n,n].
 * Returns 0 on success, -1 if A is not symmetric positive definite. */
AURA_API int aura_dcholesky(
    const double* A, double* L, int n);

/* Solve SPD A * X = B via Cholesky (A[n,n], B[n,nrhs], X[n,nrhs]). */
AURA_API int aura_dcholesky_solve(
    const double* A, const double* B, double* X,
    int n, int nrhs);

/* Thin Householder QR: A[m,n] = Q[m,n] * R[n,n] (m >= n). */
AURA_API int aura_dqr(
    const double* A, double* Q, double* R,
    int m, int n);

/* Linear least squares min ||A*X - B||_F via Householder QR (m >= n). */
AURA_API int aura_dlstsq(
    const double* A, const double* B, double* X,
    int m, int n, int nrhs);

/* Real symmetric eigendecomposition A = V * diag(evals) * V^T.
 * evals[n] sorted ascending; evecs[n,n] stores eigenvectors in columns (V[row, col]). */
AURA_API int aura_deigh_sym(
    const double* A, double* evals, double* evecs, int n);

/* Thin SVD: A[m,n] = U[m,k] * diag(S[k]) * Vt[k,n], k = min(m,n), S descending. */
AURA_API int aura_dsvd(
    const double* A, double* U, double* S, double* Vt,
    int m, int n);

/* 2. Spectral / FFT (Split-Complex FP64, Arbitrary Length via Radix-2 + Bluestein) */

/* 1D complex FFT (inverse=0) or IFFT (inverse=1, normalized by 1/n). */
AURA_API int aura_fft_1d_f64(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int n, int inverse);

/* 1D real-to-complex FFT; writes n/2 + 1 bins to out_re/out_im. */
AURA_API int aura_rfft_1d_f64(
    const double* in,
    double* out_re, double* out_im,
    int n);

/* 2D complex FFT/IFFT on row-major [rows, cols] arrays. */
AURA_API int aura_fft_2d_f64(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int rows, int cols, int inverse);

/* 3. Sparse Matrices (CSR) & Krylov Iterative Solvers */

/* y = A * x for CSR matrix A with n_rows rows. */
AURA_API void aura_spmv_csr_f64(
    int n_rows,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* x,
    double* y);

/* Jacobi-preconditioned Conjugate Gradient for SPD sparse A * x = b.
 * x is initial guess on entry and solution on exit.
 * Returns 0 if ||r||/||b|| <= tol, 1 if max_iter reached, -1 on invalid input. */
AURA_API int aura_cg_csr_f64(
    int n,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* b,
    double* x,
    double tol,
    int max_iter,
    int* out_iters,
    double* out_res);

/* Right-Jacobi-preconditioned restarted GMRES(restart) for general sparse A * x = b.
 * Returns 0 if converged, 1 if max_iter reached, -1 on invalid input. */
AURA_API int aura_gmres_csr_f64(
    int n,
    const int32_t* indptr,
    const int32_t* indices,
    const double* data,
    const double* b,
    double* x,
    int restart,
    double tol,
    int max_iter,
    int* out_iters,
    double* out_res);

/* 4. Numerical Integration, Adaptive ODE & Compensated Statistics */

typedef void (*aura_ode_rhs_fn)(double t, const double* y, double* dydt, void* user_data);

/* Dormand-Prince 5(4) adaptive ODE integrator from t0 to t1.
 * Returns 0 on success, 1 if max_steps reached, -1 on invalid input. */
AURA_API int aura_rk45_solve(
    aura_ode_rhs_fn rhs,
    void* user_data,
    int dim,
    double t0,
    double t1,
    const double* y0,
    double* y_out,
    double rtol,
    double atol,
    int max_steps,
    int* out_steps);

typedef double (*aura_integrand_fn)(double x, void* user_data);

/* Adaptive Gauss-Kronrod G7-K15 quadrature on [a, b].
 * Returns 0 on success, -1 on invalid input. */
AURA_API int aura_quad_gl(
    aura_integrand_fn f,
    void* user_data,
    double a,
    double b,
    double tol,
    int max_depth,
    double* out_val,
    double* out_err);

typedef struct {
    double sum;
    double mean;
    double variance;
    double std_dev;
    double min_val;
    double max_val;
    double l2_norm;
} aura_stats_t;

/* Numerically stable compensated statistics & L2 norm. */
AURA_API void aura_stats_f64(const double* x, int n, aura_stats_t* out);


/* ============================================================================
 * AURA v0.5 Physics & HPC Simulation Kernels (MD, CFD, FEA, Seismic RTM/FWI)
 * ============================================================================ */

/* 1. Molecular Dynamics (GROMACS / AMBER Non-Bonded + Velocity-Verlet) */

typedef struct {
    double kinetic_energy;
    double potential_energy;
    double total_energy;
    double temperature;
    double pressure;
} aura_md_state_t;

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
    double* out_virial);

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
    aura_md_state_t* out_state);

/* 2. Computational Fluid Dynamics (2D Incompressible NS + 1D Compressible Euler HLLC) */

AURA_API int aura_cfd_ns2d_step(
    int nx, int ny,
    double dx, double dy,
    double dt, double nu, double rho,
    double lid_u,
    double* u, double* v, double* p,
    int poisson_iters,
    double* out_max_div);

AURA_API int aura_cfd_euler1d_hllc_step(
    int n,
    double dx,
    double dt,
    double gamma,
    double* rho,
    double* mom,
    double* ener);

/* 3. Finite Element Analysis (2D CST & 3D TET4 Linear Elasticity via CSR PCG) */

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
    int* out_iters);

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
    int* out_iters);

/* 4. Seismic Imaging (2D/3D 8th-Order Acoustic Wave Propagator + RTM Correlate) */

AURA_API int aura_seismic_acoustic2d_step(
    int nx, int nz,
    double dx, double dz,
    double dt,
    const double* vel,
    const double* damp,
    const double* u_prev,
    const double* u_curr,
    double* u_next);

AURA_API int aura_seismic_acoustic3d_step(
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double dt,
    const double* vel,
    const double* damp,
    const double* u_prev,
    const double* u_curr,
    double* u_next);

AURA_API void aura_seismic_rtm_correlate(
    int n_points,
    const double* src_wave,
    const double* rec_wave,
    double* image,
    double* illum);

#ifdef __cplusplus
}
#endif

#endif /* AURA_H */
