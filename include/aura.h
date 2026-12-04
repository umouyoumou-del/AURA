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
#include <stddef.h>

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


/* ============================================================================
 * AURA v0.6 Industrial Physics & HPC Kernels (MD / CFD / FEA / Seismic)
 * ============================================================================ */

/* 1. MD Industrial: 3D FFT, 3D Smooth PME, Bonded Force Field, SHAKE, NPT */

AURA_API int aura_fft_3d_f64(
    const double* in_re, const double* in_im,
    double* out_re, double* out_im,
    int nx, int ny, int nz, int inverse);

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
    double* out_pe_self);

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
    double* out_pe_dih);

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
    double* out_max_err);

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
    aura_md_state_t* out_state);

/* 2. CFD Industrial: 2D Euler WENO5-RK3-HLLC & 3D Incompressible NS + IBM */

AURA_API int aura_cfd_euler2d_weno5_step(
    int nx, int ny,
    double dx, double dy,
    double dt,
    double gamma,
    int periodic,
    double* rho,
    double* mom_x,
    double* mom_y,
    double* ener);

AURA_API int aura_cfd_ns3d_ibm_step(
    int nx, int ny, int nz,
    double dx, double dy, double dz,
    double dt, double nu, double rho,
    double inflow_u,
    const uint8_t* solid_mask,
    double* u, double* v, double* w, double* p,
    int poisson_iters,
    double* out_rms_div);

/* 3. FEA Industrial: 3D HEX8 Elasticity, HEX8 Modal Analysis, 2D J2 Plasticity */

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
    int* out_iters);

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
    double* out_modes);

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
    int* out_total_nr_iters);

/* 4. Seismic Industrial: 2D Elastic Staggered-Grid CPML & 2D Acoustic FWI Adjoint */

AURA_API void aura_seismic_cpml_init(
    int n, double dh, double dt, int n_pml,
    double v_max, double f0, double R_coef,
    double* b_full, double* a_full,
    double* b_half, double* a_half);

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
    double* psi);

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
    double* out_misfit);


/* ============================================================================
 * AURA v0.7 Bioinformatics (Parabricks-style) & Medical Imaging (CT/MRI)
 * ============================================================================ */

/* 1. Genomics / Sequencing Alignment (Smith-Waterman Gotoh, FM-Index, Pair-HMM) */

AURA_API int aura_bio_sw_affine_batch(
    int n_pairs,
    const char* const* queries,
    const int32_t* q_lens,
    const char* const* refs,
    const int32_t* r_lens,
    int match_score,
    int mismatch_penalty,
    int gap_open,
    int gap_extend,
    int32_t* out_scores,
    int32_t* out_ref_begins,
    int32_t* out_ref_ends,
    char* out_cigars,
    int cigar_stride);

AURA_API int aura_bio_fm_align_batch(
    const char* reference,
    int ref_len,
    int n_reads,
    const char* const* reads,
    const int32_t* read_lens,
    int seed_len,
    int seed_step,
    int match_score,
    int mismatch_penalty,
    int gap_open,
    int gap_extend,
    int32_t* out_pos,
    int32_t* out_scores,
    int32_t* out_mapq,
    char* out_cigars,
    int cigar_stride);

AURA_API int aura_bio_pairhmm_batch(
    int n_reads,
    const char* const* reads,
    const int32_t* read_lens,
    const uint8_t* const* base_quals,
    const uint8_t* const* ins_quals,
    const uint8_t* const* del_quals,
    const uint8_t* const* gcp_quals,
    int n_haps,
    const char* const* haps,
    const int32_t* hap_lens,
    double* out_log10_lik);

/* 2. CT Reconstruction (Radon Forward, Filtered Backprojection, SART + TV) */

AURA_API int aura_ct_radon_2d(
    const double* img,
    int n,
    int n_angles,
    const double* angles_rad,
    int n_det,
    double* out_sino);

AURA_API int aura_ct_fbp_2d(
    const double* sino,
    int n_angles,
    const double* angles_rad,
    int n_det,
    int n,
    int filter_type,
    double* out_img);

AURA_API int aura_ct_sart_2d(
    const double* sino,
    int n_angles,
    const double* angles_rad,
    int n_det,
    int n,
    int n_iters,
    double relax,
    double tv_lambda,
    int non_negative,
    double* out_img);

/* 3. MRI Reconstruction (Compressed Sensing FISTA+TV & Multi-Coil CG-SENSE) */

AURA_API int aura_mri_cs_fista_2d(
    int ny, int nx,
    const double* kspace_re,
    const double* kspace_im,
    const uint8_t* mask,
    double tv_lambda,
    int n_iters,
    int tv_iters,
    double* out_re,
    double* out_im);

AURA_API int aura_mri_sense_cg_2d(
    int n_coils,
    int ny, int nx,
    const double* kspace_re,
    const double* kspace_im,
    const double* sens_re,
    const double* sens_im,
    const uint8_t* mask,
    double reg_lambda,
    int max_iter,
    double tol,
    double* out_re,
    double* out_im,
    int* out_iters);


/* ============================================================================
 * AURA v0.8 Rendering Kernels (OptiX-style Path Tracing, Denoising, Volume)
 * ============================================================================ */

typedef struct {
    float albedo[3];
    float emission[3];
    float roughness;
    float metallic;
    float ior;
    int32_t mat_type; /* 0 = Lambertian, 1 = Metal/GGX, 2 = Dielectric Glass */
} aura_rt_material_t;

AURA_API int aura_rt_pathtrace_bvh(
    int width, int height,
    int spp, int max_bounces,
    const float cam_pos[3],
    const float cam_lookat[3],
    const float cam_up[3],
    float fov_y_deg,
    const float sky_rgb[3],
    int n_verts, const float* verts,
    int n_tris, const int32_t* tris, const int32_t* mat_ids,
    int n_mats, const aura_rt_material_t* mats,
    float* out_rgb,
    float* out_albedo,
    float* out_normal,
    float* out_depth);

AURA_API int aura_rt_denoise_atrous(
    int width, int height,
    const float* noisy_rgb,
    const float* albedo,
    const float* normal,
    const float* depth,
    int n_passes,
    float sigma_c,
    float sigma_n,
    float sigma_z,
    float* out_rgb);

AURA_API int aura_rt_volume_render(
    int width, int height,
    int nx, int ny, int nz,
    const float* density,
    const float* emission,
    const float bmin_arr[3],
    const float bmax_arr[3],
    const float cam_pos[3],
    const float cam_lookat[3],
    const float cam_up[3],
    float fov_y_deg,
    float sigma_s,
    float sigma_a,
    float hg_g,
    const float light_dir_arr[3],
    const float light_rgb_arr[3],
    const float bg_rgb_arr[3],
    int mode,
    int spp,
    float step_size,
    float* out_rgb);


/* ============================================================================
 * AURA v0.9 Quantitative Finance & Risk Engine (MC Pricing, VaR/CVaR, Backtest)
 * ============================================================================ */

typedef struct {
    double price;
    double std_error;
    double delta;
    double gamma;
    double vega;
    double theta;
    double rho;
} aura_fin_greeks_t;

typedef struct {
    double mc_var;
    double mc_cvar;
    double parametric_var;
    double parametric_cvar;
    double portfolio_mean;
    double portfolio_vol;
} aura_fin_var_result_t;

typedef struct {
    double final_equity;
    double total_return;
    double cagr;
    double annual_vol;
    double sharpe_ratio;
    double sortino_ratio;
    double calmar_ratio;
    double max_drawdown;
    double win_rate;
    double profit_factor;
    double total_fees;
    int32_t total_trades;
} aura_fin_bt_stats_t;

AURA_API int aura_fin_bs_exact(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call,
    aura_fin_greeks_t* out);

/* payoff_type: 0=European, 1=Asian Arithmetic, 2=Up-and-Out Barrier, 3=Down-and-Out Barrier */
AURA_API int aura_fin_mc_price(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call,
    int payoff_type,
    double barrier,
    int use_heston,
    double kappa, double theta_v, double xi, double rho_h,
    int n_paths, int n_steps,
    uint64_t seed,
    int compute_greeks,
    aura_fin_greeks_t* out);

AURA_API int aura_fin_portfolio_var(
    int n_assets,
    const double* weights,
    const double* mu_daily,
    const double* cov_daily,
    double portfolio_value,
    double horizon_days,
    double confidence,
    int n_sims,
    uint64_t seed,
    aura_fin_var_result_t* out_res,
    double* out_component_var);

AURA_API int aura_fin_backtest(
    int n_bars,
    const double* close,
    const double* target_pos,
    double init_cash,
    double fee_bps,
    double slippage_bps,
    double rf_annual,
    double bars_per_year,
    double* out_equity,
    double* out_drawdown,
    aura_fin_bt_stats_t* out_stats);


/* ============================================================================
 * AURA v1.0 RAPIDS-Style Scan/GroupBy, FAISS/CAGRA Vector Search & cuGraph
 * ============================================================================ */

/* 1. Parallel Scan, Radix Sort & Hash GroupBy Aggregation */

AURA_API int aura_df_prefix_sum_f64(
    int n,
    const double* in,
    double* out,
    int inclusive);

AURA_API int aura_df_radix_sort_i64(
    int n,
    int64_t* keys,
    int32_t* payload);

AURA_API int aura_df_hash_groupby_agg(
    int n,
    const int64_t* keys,
    const double* vals,
    int max_groups,
    int* out_n_groups,
    int64_t* out_keys,
    int64_t* out_counts,
    double* out_sums,
    double* out_mins,
    double* out_maxs);

/* 2. Vector Search: Flat Top-K, FAISS IVF-Flat, CAGRA Graph ANN (metric: 0=L2, 1=IP) */

AURA_API int aura_vec_flat_topk_f32(
    int n_db, int n_queries, int dim, int k, int metric,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists);

AURA_API int aura_vec_ivf_flat_search_f32(
    int n_db, int n_queries, int dim, int k, int metric,
    int n_list, int n_probe, int kmeans_iters,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists);

AURA_API int aura_vec_cagra_search_f32(
    int n_db, int n_queries, int dim, int k, int metric,
    int graph_degree, int itopk_size, int max_iters,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists);

/* 3. cuGraph-Style CSR Graph Analytics (PageRank, BFS, SSSP, Louvain Community) */

AURA_API int aura_graph_pagerank(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    double damping,
    double tol,
    int max_iter,
    double* out_rank,
    int* out_iters);

AURA_API int aura_graph_bfs(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    int src,
    int32_t* out_dist,
    int32_t* out_parent);

AURA_API int aura_graph_sssp_dijkstra(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    const double* weights,
    int src,
    double* out_dist,
    int32_t* out_parent);

AURA_API int aura_graph_community_lpa(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    const double* weights,
    int max_iter,
    int32_t* out_labels,
    double* out_modularity);


/* ============================================================================
 * AURA v1.1 Zero-Knowledge Proof (zkSNARK / STARK) Kernels (NTT & BN254 MSM)
 * ============================================================================ */

/* Goldilocks 64-bit prime field (p = 2^64 - 2^32 + 1) in-place Radix-2 NTT/INTT */
AURA_API int aura_zk_ntt_u64(uint64_t* a, int n, int inverse);

/* O(N log N) polynomial multiplication over Goldilocks F_p via NTT */
AURA_API int aura_zk_poly_mul_ntt_u64(
    const uint64_t* a, int na,
    const uint64_t* b, int nb,
    uint64_t* out);

/* BN254 (alt_bn128) G1 Pippenger Multi-Scalar Multiplication (4 x uint64 LE limbs) */
AURA_API int aura_zk_msm_bn254(
    int n,
    const uint64_t* pts_x,
    const uint64_t* pts_y,
    const uint64_t* scalars,
    int window_bits,
    uint64_t out_x[4],
    uint64_t out_y[4],
    int* out_is_inf);


/* ============================================================================
 * AURA v1.2 Real-Time Image & Video Processing (SR, Denoise, Stabilize, Filters)
 * ============================================================================ */

AURA_API int aura_vid_superres_2d(
    const float* in_rgb,
    int in_w, int in_h,
    int out_w, int out_h,
    float sharpness,
    float* out_rgb);

AURA_API int aura_vid_denoise_bilateral(
    const float* in_rgb,
    int w, int h,
    int radius,
    float sigma_space,
    float sigma_color,
    float* out_rgb);

AURA_API int aura_vid_denoise_nlm(
    const float* in_rgb,
    int w, int h,
    int patch_r,
    int search_r,
    float h_strength,
    float* out_rgb);

AURA_API int aura_vid_stabilize_seq(
    int n_frames,
    int w, int h,
    const float* in_frames,
    int smooth_radius,
    float* out_frames,
    double* out_raw_shifts,
    double* out_corr_shifts);

/* filter_type: 0=ACES Color Grade, 1=Gaussian Blur, 2=Unsharp Mask, 3=Sobel Edge */
AURA_API int aura_vid_filter_2d(
    const float* in_rgb,
    int w, int h,
    int filter_type,
    float p0, float p1, float p2, float p3,
    float* out_rgb);


/* ============================================================================
 * AURA v1.3 DOCA-Style Packet Processing, 5G NR PHY & Software Routing
 * ============================================================================ */

typedef struct {
    uint32_t src_ip;
    uint32_t dst_ip;
    uint16_t src_port;
    uint16_t dst_port;
    uint16_t l4_offset;
    uint8_t  proto;
    uint8_t  valid;
    uint8_t  checksum_ok;
    uint8_t  _pad[3];
    uint32_t rss_hash;
    uint32_t crc32c;
} aura_net_pkt_meta_t;

AURA_API int aura_net_parse_ipv4_batch(
    int n_pkts,
    const uint8_t* const* pkts,
    const int32_t* pkt_lens,
    aura_net_pkt_meta_t* out_meta);

AURA_API int aura_net_dpi_ac_batch(
    int n_patterns,
    const uint8_t* const* patterns,
    const int32_t* pat_lens,
    int n_pkts,
    const uint8_t* const* payloads,
    const int32_t* pay_lens,
    int32_t* out_first_rule,
    int32_t* out_match_count);

AURA_API int aura_phy5g_ofdm_mod(
    int n_sym, int n_fft, int cp_len, int mod_order,
    const uint8_t* bits,
    double* out_tx_re,
    double* out_tx_im);

AURA_API int aura_phy5g_ofdm_demod(
    int n_sym, int n_fft, int cp_len, int mod_order,
    const double* rx_re,
    const double* rx_im,
    double* out_eq_re,
    double* out_eq_im,
    uint8_t* out_bits);

AURA_API int aura_phy5g_mimo_mmse_eq(
    int n_sc, int n_rx, int n_tx,
    const double* H_re, const double* H_im,
    const double* y_re, const double* y_im,
    double noise_var,
    double* out_x_re, double* out_x_im);

AURA_API int aura_phy5g_ldpc_minsum(
    int n_checks, int n_vars,
    const int32_t* h_indptr,
    const int32_t* h_indices,
    const double* llr_in,
    double alpha,
    int max_iter,
    uint8_t* out_bits,
    int* out_iters,
    int* out_syndrome_ok);

AURA_API int aura_route_lpm_ipv4_batch(
    int n_routes,
    const uint32_t* route_prefixes,
    const uint8_t* route_lens,
    const int32_t* route_nexthops,
    int n_lookups,
    const uint32_t* lookup_ips,
    int32_t* out_nexthops);


/* ============================================================================
 * AURA v1.4 Robotics & Autonomous Driving (SLAM, 3D ICP, EKF Fusion, A* Plan)
 * ============================================================================ */

typedef struct {
    int32_t i;
    int32_t j;
    double  dx;
    double  dy;
    double  dtheta;
    double  info_xy;
    double  info_theta;
} aura_rob_edge2d_t;

AURA_API int aura_rob_slam_posegraph_2d(
    int n_poses,
    double* poses,
    int n_edges,
    const aura_rob_edge2d_t* edges,
    int max_iter,
    double tol,
    double* out_init_chi2,
    double* out_final_chi2,
    int* out_iters);

AURA_API int aura_rob_icp_3d(
    int n_src, const double* src_pts,
    int n_dst, const double* dst_pts,
    int max_iter,
    double tol,
    double max_corr_dist,
    double out_R[9],
    double out_t[3],
    double* out_rmse,
    int* out_iters);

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
    double* out_states);

AURA_API int aura_rob_astar_2d(
    int w, int h,
    const uint8_t* occ_grid,
    int sx, int sy,
    int gx, int gy,
    int max_path_len,
    int32_t* out_path_xy,
    int* out_path_len,
    double* out_cost);


/* ============================================================================
 * AURA v1.5 Pro Cross-Cutting Capabilities (L-BFGS, STFT/FIR, RRT*, SHA-256)
 * ============================================================================ */

typedef double (*aura_opt_fg_fn)(int n, const double* x, double* grad, void* user_data);

AURA_API int aura_opt_lbfgs(
    int n,
    double* x,
    aura_opt_fg_fn fg_fn,
    void* user_data,
    int m_history,
    int max_iter,
    double grad_tol,
    double* out_fval,
    int* out_iters);

AURA_API int aura_sig_stft_f64(
    const double* signal,
    int n_samples,
    int n_fft,
    int hop_len,
    double* out_re,
    double* out_im,
    int* out_n_frames);

AURA_API int aura_sig_fir_filter_f64(
    const double* signal, int n_samples,
    const double* taps, int n_taps,
    double* out);

AURA_API int aura_rob_voxel_downsample_3d(
    int n_pts,
    const double* pts,
    double voxel_size,
    int max_out,
    double* out_pts,
    int* out_n);

AURA_API int aura_rob_rrt_star_2d(
    int w, int h,
    const uint8_t* occ_grid,
    double sx, double sy,
    double gx, double gy,
    double step_size,
    double rewire_radius,
    int max_iters,
    uint64_t seed,
    int max_path_len,
    double* out_path_xy,
    int* out_path_len,
    double* out_cost);

AURA_API int aura_crypto_sha256_batch(
    int n_msgs,
    const uint8_t* const* msgs,
    const int32_t* msg_lens,
    uint8_t* out_digests);

AURA_API int aura_crypto_merkle_root_sha256(
    int n_leaves,
    const uint8_t* leaf_hashes,
    uint8_t out_root[32]);


/* ---------------- v1.6.0 Ultra Cross-Domain Kernels ---------------- */
AURA_API int aura_opt_qp_admm(
    int n,
    const double* P,
    const double* q,
    const double* lb,
    const double* ub,
    int use_sum_eq,
    double eq_sum,
    double rho,
    int max_iter,
    double tol,
    double* out_x,
    double* out_obj,
    int* out_iters);

AURA_API int aura_sci_interp_cubic_spline(
    int n_knots,
    const double* x,
    const double* y,
    int n_eval,
    const double* xq,
    double* out_y,
    double* out_dy);

AURA_API int aura_fin_implied_vol_batch(
    int n,
    const double* spot,
    const double* strike,
    const double* r,
    const double* q,
    const double* T,
    const double* mkt_price,
    const int32_t* is_call,
    double init_guess,
    double tol,
    int max_iter,
    double* out_iv);

AURA_API int aura_fin_markowitz_frontier(
    int n_assets,
    const double* mu,
    const double* cov,
    int n_portfolios,
    const double* risk_aversions,
    double w_min,
    double w_max,
    double rf,
    double* out_weights,
    double* out_ret,
    double* out_vol,
    double* out_sharpe);

AURA_API int aura_vec_pq_build_search_f32(
    int n_db,
    int n_q,
    int dim,
    int k,
    int n_sub,
    int ks,
    int kmeans_iters,
    const float* db,
    const float* queries,
    int32_t* out_ids,
    float* out_dists);

AURA_API int aura_zk_kzg_commit_bn254(
    int n_coeffs,
    const uint64_t* srs_x,
    const uint64_t* srs_y,
    const uint64_t* coeffs,
    int window_bits,
    uint64_t out_x[4],
    uint64_t out_y[4],
    int* out_is_inf);

AURA_API int aura_zk_kzg_open_bn254(
    int n_coeffs,
    const uint64_t* srs_x,
    const uint64_t* srs_y,
    const uint64_t* coeffs,
    const uint64_t z_point[4],
    int window_bits,
    uint64_t out_eval[4],
    uint64_t out_proof_x[4],
    uint64_t out_proof_y[4],
    int* out_proof_is_inf);

AURA_API int aura_crypto_blake3_batch(
    int n_msgs,
    const uint8_t* const* msgs,
    const int32_t* msg_lens,
    uint8_t* out_digests);

AURA_API int aura_vid_optical_flow_lk(
    int w, int h,
    const float* img0_gray,
    const float* img1_gray,
    int n_levels,
    int win_r,
    int n_iters,
    float* out_u,
    float* out_v);

AURA_API int aura_phy5g_channel_est_ls_mmse(
    int n_sym,
    int n_sc,
    int pilot_step,
    const double* rx_re,
    const double* rx_im,
    const double* pilot_tx_re,
    const double* pilot_tx_im,
    double noise_var,
    double corr_len,
    double* out_h_re,
    double* out_h_im,
    double* out_eq_re,
    double* out_eq_im);

AURA_API int aura_rob_mpc_2d_track(
    const double cur_state[3],
    int horizon,
    const double* ref_xyth,
    const double* ref_vw,
    double dt,
    double q_pos,
    double q_theta,
    double r_v,
    double r_w,
    double v_min, double v_max,
    double w_min, double w_max,
    double* out_v,
    double* out_w);


/* ---------------- v1.7.0 Apex Cross-Domain Kernels ---------------- */
AURA_API int aura_llm_flash_attn_f32(
    int B, int H, int H_kv, int Sq, int Skv, int D,
    const float* Q, const float* K, const float* V,
    int is_causal,
    float scale,
    int tile_size,
    float* O);

AURA_API int aura_llm_rope_apply_f32(
    int B, int S, int H, int D,
    int pos_offset,
    float theta_base,
    float pos_scale,
    float* X);

AURA_API int aura_sci_pca_svd_f64(
    int n_samples, int n_features, int n_components,
    const double* X,
    double* out_mean,
    double* out_components,
    double* out_explained_var_ratio,
    double* out_projected);

AURA_API int aura_fin_sabr_vol_batch(
    int n,
    const double* F,
    const double* K,
    const double* T,
    double alpha, double beta, double rho, double nu,
    double atm_eps,
    double* out_vol);

AURA_API int aura_fin_bond_ytm_batch(
    int n,
    const double* face,
    const double* coupon_rate,
    const int32_t* freq,
    const int32_t* n_periods,
    const double* mkt_price,
    double* out_ytm,
    double* out_mod_dur,
    double* out_convexity);

AURA_API int aura_graph_betweenness_brandes(
    int n_nodes,
    const int32_t* indptr,
    const int32_t* indices,
    int normalized,
    int directed,
    double* out_bc);

AURA_API int aura_zk_poseidon_hash_goldilocks(
    int n_pairs,
    const uint64_t* left_in,
    const uint64_t* right_in,
    int partial_rounds,
    uint64_t* out_hashes);

AURA_API int aura_crypto_hmac_sha256_batch(
    int n_msgs,
    const uint8_t* key, int key_len,
    const uint8_t* const* msgs,
    const int32_t* msg_lens,
    uint8_t* out_macs);

AURA_API int aura_vid_canny_edges_2d(
    int w, int h,
    const float* img_gray,
    float low_thresh,
    float high_thresh,
    uint8_t* out_edges);

AURA_API int aura_net_token_bucket_police(
    int n_pkts,
    const double* timestamps_sec,
    const int32_t* pkt_bytes,
    double cir_bps, double cbs_bytes,
    double pir_bps, double pbs_bytes,
    uint8_t* out_colors);

AURA_API int aura_rob_ukf_fuse_2d(
    int n_steps,
    double dt,
    const double init_state[4],
    const double* imu_accel,
    const double* imu_yawrate,
    const double* gps_xy,
    const uint8_t* gps_valid,
    double q_accel, double q_yawrate, double r_gps,
    double kappa,
    double* out_states);


/* ---------------- v1.8.0 Zenith Cross-Domain Kernels ---------------- */
AURA_API int aura_llm_moe_topk_dispatch_f32(
    int n_tokens, int d_model, int d_inter, int n_experts, int top_k,
    const float* x,
    const float* router_w,
    const float* w_gate,
    const float* w_up,
    const float* w_down,
    float* out_y,
    int32_t* out_expert_counts);

AURA_API int aura_llm_paged_attn_decode_f32(
    int batch_size, int n_heads, int n_kv_heads, int head_dim,
    int block_size, int max_blocks_per_seq,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_tables,
    const int32_t* context_lens,
    float scale,
    float* out_o);

AURA_API int aura_sci_kmeans_pp_f64(
    int n_samples, int dim, int k, int max_iter, uint64_t seed,
    const double* data,
    double* out_centroids,
    int32_t* out_labels,
    double* out_inertia);

AURA_API int aura_pde_multigrid_poisson2d_f64(
    int n,
    double domain_len,
    const double* rhs,
    int n_vcycles,
    int pre_sweeps,
    int post_sweeps,
    double* out_u,
    double* out_res_norm);

AURA_API int aura_fin_american_crr_greeks(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call, int n_steps,
    aura_fin_greeks_t* out);

AURA_API int aura_fin_black_litterman(
    int n_assets, int n_views,
    const double* cov,
    const double* w_mkt,
    double risk_aversion,
    double tau,
    const double* P_views,
    const double* Q_views,
    const double* omega_diag,
    double* out_pi,
    double* out_mu_bl,
    double* out_cov_bl,
    double* out_weights);

AURA_API int aura_graph_mst_kruskal(
    int n_nodes, int n_edges,
    const int32_t* edge_u,
    const int32_t* edge_v,
    const double* edge_w,
    int32_t* out_mst_edges,
    int* out_n_mst,
    double* out_total_weight);

AURA_API int aura_zk_fri_fold_goldilocks(
    int half_n,
    const uint64_t* evals_pos,
    const uint64_t* evals_neg,
    const uint64_t* domain_x,
    uint64_t alpha,
    uint64_t* out_folded);

AURA_API int aura_crypto_chacha20_poly1305_seal(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad, int aad_len,
    const uint8_t* plaintext, int pt_len,
    uint8_t* out_ciphertext,
    uint8_t out_tag[16]);

AURA_API int aura_crypto_chacha20_poly1305_open(
    const uint8_t key[32],
    const uint8_t nonce[12],
    const uint8_t* aad, int aad_len,
    const uint8_t* ciphertext, int ct_len,
    const uint8_t tag[16],
    uint8_t* out_plaintext);

AURA_API int aura_vid_homography_ransac(
    int n_pts,
    const double* src_xy,
    const double* dst_xy,
    double reproj_thresh,
    int max_iters,
    uint64_t seed,
    double out_H[9],
    uint8_t* out_inliers,
    int* out_n_inliers);

AURA_API int aura_phy5g_polar_encode(
    int N,
    const uint8_t* u_bits,
    uint8_t* out_codeword);

AURA_API int aura_phy5g_polar_decode_sc(
    int N,
    const double* rx_llr,
    const uint8_t* frozen_mask,
    uint8_t* out_u_bits);

AURA_API int aura_rob_dwa_plan_2d(
    const double state[5],
    const double goal[2],
    int n_obs,
    const double* obs_xy,
    double robot_radius,
    double v_max, double w_max,
    double a_v_max, double a_w_max,
    double dt, double sim_time,
    double* out_best_v,
    double* out_best_w);


/* ---------------- v1.9.0 Pluggable NPU Hardware Abstraction Layer (HAL) ---------------- */
enum {
    AURA_NPU_VENDOR_NONE     = 0,
    AURA_NPU_VENDOR_ASCEND   = 1, /* Huawei Ascend CANN (.om / ACL) */
    AURA_NPU_VENDOR_QUALCOMM = 2, /* Qualcomm Hexagon QNN / SNPE (.dlc) */
    AURA_NPU_VENDOR_INTEL    = 3, /* Intel Core Ultra NPU / OpenVINO */
    AURA_NPU_VENDOR_APPLE    = 4, /* Apple Neural Engine (ANE / CoreML) */
    AURA_NPU_VENDOR_ROCKCHIP = 5, /* Rockchip RKNN */
    AURA_NPU_VENDOR_CUSTOM   = 6  /* Custom ASIC / FPGA / Simulator */
};

#define AURA_NPU_OP_MATMUL_F32     (1ULL << 0)
#define AURA_NPU_OP_MATMUL_INT8    (1ULL << 1)
#define AURA_NPU_OP_FLASH_ATTN     (1ULL << 2)
#define AURA_NPU_OP_MOE_DISPATCH   (1ULL << 3)
#define AURA_NPU_OP_COMPILED_GRAPH (1ULL << 4)

typedef struct {
    int32_t vendor_id;
    char device_name[64];
    uint64_t sram_bytes;      /* On-chip UB / VTCM / L1 scratchpad size */
    uint64_t dram_bytes;      /* Device or unified memory capacity */
    double int8_tops;         /* Peak INT8 systolic throughput */
    double fp16_tflops;       /* Peak FP16/BF16 throughput */
    double link_gbps;         /* Host-NPU DMA / NoC bandwidth */
    uint64_t supported_ops;   /* Bitmask of AURA_NPU_OP_* */
} aura_npu_caps_t;

typedef struct {
    aura_npu_caps_t caps;
    void* user_ctx;

    /* Optional device memory & stream hooks (NULL = zero-copy unified host memory) */
    void* (*alloc)(void* ctx, size_t bytes);
    void  (*free_buf)(void* ctx, void* dev_ptr);
    int   (*copy_h2d)(void* ctx, void* dst_dev, const void* src_host, size_t bytes);
    int   (*copy_d2h)(void* ctx, void* dst_host, const void* src_dev, size_t bytes);
    int   (*sync)(void* ctx);
    void  (*shutdown)(void* ctx);

    /* Operator & AOT subgraph hooks (return 0 on success; non-zero triggers CPU fallback) */
    int (*matmul_f32)(void* ctx, int M, int N, int K, const float* A, const float* B, float* C);
    int (*matmul_int8)(void* ctx, int M, int N, int K, const int8_t* A, const int8_t* B, int32_t* out_i32);
    int (*flash_attn_f32)(void* ctx, int B, int H, int H_kv, int Sq, int Skv, int D,
                          const float* Q, const float* K, const float* V, int is_causal, float scale, float* O);
    int (*moe_topk_f32)(void* ctx, int n_tokens, int d_model, int d_inter, int n_experts, int top_k,
                        const float* x, const float* router_w,
                        const float* w_gate, const float* w_up, const float* w_down,
                        float* out_y, int32_t* out_expert_counts);
    int (*run_compiled_graph)(void* ctx, const void* graph_blob, size_t blob_bytes,
                              int n_inputs, const void* const* inputs, const size_t* input_bytes,
                              int n_outputs, void* const* outputs, const size_t* output_bytes);
} aura_npu_backend_t;

AURA_API int   aura_npu_register_backend(const aura_npu_backend_t* backend);
AURA_API int   aura_npu_load_plugin(const char* shared_lib_path);
AURA_API int   aura_npu_count(void);
AURA_API int   aura_npu_get_caps(int backend_idx, aura_npu_caps_t* out_caps);
AURA_API int   aura_npu_set_active(int backend_idx);
AURA_API int   aura_npu_get_active(void);
AURA_API void  aura_npu_unregister_all(void);
AURA_API void* aura_npu_alloc(size_t bytes);
AURA_API void  aura_npu_free(void* dev_ptr);

AURA_API int aura_npu_dispatch_matmul_f32(
    int M, int N, int K,
    const float* A, const float* B, float* C,
    int prefer_npu, int* out_used_npu);

AURA_API int aura_npu_dispatch_matmul_int8(
    int M, int N, int K,
    const int8_t* A, const int8_t* B,
    float scale_a, float scale_b,
    float* out_fp32,
    int prefer_npu, int* out_used_npu);

AURA_API int aura_npu_dispatch_flash_attn_f32(
    int B, int H, int H_kv, int Sq, int Skv, int D,
    const float* Q, const float* K, const float* V,
    int is_causal, float scale, int tile_size,
    float* O, int prefer_npu, int* out_used_npu);

AURA_API int aura_npu_dispatch_moe_topk_f32(
    int n_tokens, int d_model, int d_inter, int n_experts, int top_k,
    const float* x, const float* router_w,
    const float* w_gate, const float* w_up, const float* w_down,
    float* out_y, int32_t* out_expert_counts,
    int prefer_npu, int* out_used_npu);

AURA_API int aura_npu_run_compiled_graph(
    const void* graph_blob, size_t blob_bytes,
    int n_inputs, const void* const* inputs, const size_t* input_bytes,
    int n_outputs, void* const* outputs, const size_t* output_bytes);


/* ---------------- v2.0.0 Flagship Unified Runtime ---------------- */
enum {
    AURA_DTYPE_F32  = 0,
    AURA_DTYPE_F16  = 1,
    AURA_DTYPE_BF16 = 2,
    AURA_DTYPE_I8   = 3,
    AURA_DTYPE_I32  = 4,
    AURA_DTYPE_I64  = 5
};

typedef struct aura_arena_s aura_arena_t;
typedef struct aura_safetensors_s aura_safetensors_t;
typedef struct aura_threadpool_s aura_threadpool_t;
typedef void (*aura_tp_task_fn)(int task_idx, int thread_id, void* user_data);

AURA_API aura_arena_t* aura_arena_create(size_t initial_capacity_bytes);
AURA_API void*         aura_arena_alloc(aura_arena_t* arena, size_t bytes);
AURA_API void          aura_arena_reset(aura_arena_t* arena);
AURA_API size_t        aura_arena_used_bytes(const aura_arena_t* arena);
AURA_API size_t        aura_arena_peak_bytes(const aura_arena_t* arena);
AURA_API void          aura_arena_destroy(aura_arena_t* arena);

AURA_API int           aura_native_ctrl_available(void);
AURA_API const char*   aura_native_ctrl_version(void);
AURA_API int           aura_native_ctrl_arena_mb(int max_seq_len, int d_model, int n_experts);

AURA_API int aura_llm_layer_forward_f32(
    aura_arena_t* arena,
    int seq_len, int pos_offset, int max_seq_len,
    int d_model, int n_heads, int n_kv_heads, int head_dim, int d_inter,
    int n_experts, int top_k,
    float rms_eps, float rope_theta,
    const float* x_in,
    const float* w_rms_attn,
    const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    const float* w_rms_ffn,
    const float* router_w,
    const float* w_gate, const float* w_up, const float* w_down,
    float* k_cache, float* v_cache,
    float* out_x);

AURA_API aura_safetensors_t* aura_safetensors_open(const char* filepath);
AURA_API int  aura_safetensors_num_tensors(const aura_safetensors_t* st);
AURA_API int  aura_safetensors_find(
    const aura_safetensors_t* st,
    const char* name,
    const void** out_data_ptr,
    int* out_dtype,
    int* out_ndim,
    int64_t out_shape[8],
    size_t* out_nbytes);
AURA_API int  aura_safetensors_load_f32(
    const aura_safetensors_t* st,
    const char* name,
    float* out_f32,
    size_t max_elems);
AURA_API void aura_safetensors_close(aura_safetensors_t* st);

AURA_API int aura_bpe_encode(
    const uint8_t* text, int text_len,
    int n_merges,
    const int32_t* merge_left,
    const int32_t* merge_right,
    const int32_t* merge_out,
    int max_tokens,
    int32_t* out_tokens,
    int* out_n_tokens);

AURA_API int aura_bpe_decode(
    const int32_t* tokens, int n_tokens,
    int n_merges,
    const int32_t* merge_left,
    const int32_t* merge_right,
    const int32_t* merge_out,
    int max_bytes,
    uint8_t* out_bytes,
    int* out_len);

AURA_API int aura_gpu_probe_cuda(
    int* out_device_count,
    char* out_first_name,
    int max_name_len,
    uint64_t* out_vram_bytes);

AURA_API aura_threadpool_t* aura_tp_create(int n_threads);
AURA_API int  aura_tp_parallel_for(aura_threadpool_t* pool, int n_tasks, aura_tp_task_fn fn, void* user_data);
AURA_API void aura_tp_destroy(aura_threadpool_t* pool);

AURA_API int aura_comm_ring_allreduce_f32(
    int n_ranks,
    int count,
    float* const* rank_buffers,
    int op);

AURA_API int aura_comm_moe_alltoall_f32(
    int n_ranks,
    int d_model,
    const int32_t* send_counts,
    const float* const* send_bufs,
    int32_t* out_recv_counts,
    float* const* out_recv_bufs);

/* ---------------- v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & Streaming LoRA ---------------- */
AURA_API int aura_dequant_pack_int4_bf16_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    float* out_f32,
    int rows,
    int cols,
    int group_size);

AURA_API int aura_gemm_pack_int4_bf16_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size,
    int trans_w);

AURA_API int aura_moe_ling3_int4_grouped_f32(
    const int32_t* gu_packed,
    const uint16_t* gu_scale_bf16,
    const int32_t* down_packed,
    const uint16_t* down_scale_bf16,
    const float* x,
    const int32_t* topk_idx,
    const float* topk_weights,
    float* out,
    int n_tokens,
    int hidden_size,
    int inter_size,
    int n_experts,
    int top_k,
    int group_size,
    float swiglu_limit);

AURA_API int aura_moe_ling3_int4_bwd_dx_f32(
    const int32_t* gu_packed,
    const uint16_t* gu_scale_bf16,
    const int32_t* down_packed,
    const uint16_t* down_scale_bf16,
    const float* x,
    const float* d_out,
    const int32_t* topk_idx,
    const float* topk_weights,
    float* out_dx,
    float* out_dwts,
    int n_tokens,
    int hidden_size,
    int inter_size,
    int n_experts,
    int top_k,
    int group_size,
    float swiglu_limit);

AURA_API int aura_opt_adamw_step_f32(
    float* param,
    const float* grad,
    float* exp_avg,
    float* exp_avg_sq,
    size_t count,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int step,
    float grad_scale);

/* ---------------- v2.2.0 DeepGEMM-Inspired Two-Level VNNI & Grouped MoE Engine ---------------- */
AURA_API int aura_deepgemm_pack_int4_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x,
    float* y,
    int M,
    int N,
    int K,
    int group_size);

AURA_API int aura_deepgemm_m_grouped_contiguous_int4_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x_contig,
    const int32_t* expert_offsets,
    float* y_contig,
    int n_experts,
    int N,
    int K,
    int group_size);

AURA_API int aura_deepgemm_m_grouped_masked_int4_f32(
    const int32_t* w_packed,
    const uint16_t* w_scale_bf16,
    const float* x_masked,
    const int32_t* masked_m,
    float* y_masked,
    int n_experts,
    int max_m,
    int N,
    int K,
    int group_size);

AURA_API int aura_deepgemm_k_grouped_tn_f32(
    const float* a_contig,
    const float* b_contig,
    const int32_t* expert_offsets,
    float* out_dw,
    int n_experts,
    int M_out,
    int N_out);

AURA_API int aura_deepgemm_moe_ling3_int4_f32(
    const int32_t* gu_packed,
    const uint16_t* gu_scale_bf16,
    const int32_t* down_packed,
    const uint16_t* down_scale_bf16,
    const float* x,
    const int32_t* topk_idx,
    const float* topk_weights,
    float* out,
    int n_tokens,
    int hidden_size,
    int inter_size,
    int n_experts,
    int top_k,
    int group_size,
    float swiglu_limit);

#ifdef __cplusplus
}
#endif

#endif /* AURA_H */
