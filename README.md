# AURA — Aether Unified Runtime Architecture (v1.5.0)

**AURA** is a zero-external-dependency, multi-ISA (AVX-512 / AVX2 / SSE / NEON / SVE / RVV / LSX), OpenMP-parallel C99/C++17 compute engine paired with an **Aether (`init.ae`) CPU Control Plane** (`libaura_ctrl.so`) and NumPy-friendly Python bindings (`python/aura.py`).

The entire compiled `libaura.so` covering all 12 domain suites is **~732 KB** with zero third-party runtime dependencies.

## Architecture: Data Plane + Control Plane

- **Data Plane (`libaura.so`, `include/aura.h`)**: High-throughput FP32/FP64/INT64/256-bit compute kernels exposed over a clean C99 ABI.
- **CPU Control Plane (`init.ae` → `libaura_ctrl.so`)**: Authored in Aether (`1.5.0-init.ae`) and compiled via `ctrl_bridge` into a C-ABI shared library handling speculative drafting, adaptive solver stopping, grid/window planning, risk circuit breakers, and routing decisions.

## Domain Modules (v0.3 → v1.5)

| Version | Module | Core Capabilities |
| --- | --- | --- |
| **v0.3** | **LLM & Control Plane** | Multi-ISA GEMM/GEMV (`F32`/`Q8_0`), RMSNorm, SiLU-Mul, Softmax, SDPA, N-gram drafting, Loop MoE halting, DSpark varlen, SWA replay |
| **v0.4** | **Scientific Computing** | FP64 DGEMM, LU/Cholesky/QR/LstSq/Eigh/SVD, 1D/2D/3D FFT, CSR SpMV/PCG/GMRES, RK45 ODE, Gauss-Kronrod G7-K15, Neumaier/Welford stats |
| **v0.5** | **Physics Foundations** | 3D LJ+Coulomb Cell-List MD + Velocity-Verlet, 2D NS Cavity + 1D Euler HLLC, 2D CST & 3D TET4 FEA, 2D/3D 8th-order Acoustic RTM |
| **v0.6** | **Industrial HPC** | 3D Smooth PME + Bonded (Bond/Angle/Dihedral) + SHAKE + Nose-Hoover NPT; 2D Euler WENO5-RK3-HLLC & 3D NS+IBM; 3D HEX8 Elasticity/Modal & 2D J2 Elastoplasticity; 2D Elastic Staggered-Grid CPML & 2D Acoustic FWI Adjoint |
| **v0.7** | **Genomics & CT/MRI** | Gotoh Affine-Gap Smith-Waterman, FM-Index (SA/BWT) Seed-and-Extend, GATK Pair-HMM; CT Radon/FBP/SART+TV; CS-MRI FISTA+TV & Multi-Coil CG-SENSE |
| **v0.8** | **Rendering (OptiX-style)** | SAH-BVH Monte Carlo PBR Path Tracer + G-Buffer AOVs, Edge-Stopping À-Trous Wavelet Denoiser, 3D Heterogeneous Volume Rendering (Beer-Lambert Ray-March & Woodcock Delta Tracking) |
| **v0.9** | **Quantitative Finance** | Exact BSM & Antithetic MC Pricer (European/Asian/Barrier/Heston + CRN Greeks), Correlated Cholesky Portfolio VaR/CVaR + Component VaR, Microstructure Backtester |
| **v1.0** | **RAPIDS / Vector / Graph** | Parallel Prefix Scan, LSD Radix Sort, Parallel Hash GroupBy; Exact Flat, FAISS IVF-Flat & CAGRA Graph ANN; cuGraph PageRank, BFS, SSSP Dijkstra & Multi-Level Louvain |
| **v1.1** | **zkSNARK Proving** | Goldilocks 64-bit Field ($p=2^{64}-2^{32}+1$) NTT/INTT & Poly Mul, BN254 G1 256-bit CIOS Montgomery Pippenger MSM |
| **v1.2** | **Real-Time Video** | Lanczos-3 + FSR-style RCAS Super-Resolution, Bilateral & NLM Denoising, 2D FFT Phase-Correlation Video Stabilization, ACES/Gaussian/Unsharp/Sobel Filters |
| **v1.3** | **DOCA / 5G PHY / Routing** | Batch Eth/IPv4/L4 Parser + RFC 1071 Checksum + RSS Toeplitz + CRC32C + Aho-Corasick DPI; 5G NR OFDM/QAM + 4×4 MIMO MMSE + QC-LDPC Min-Sum; 16-8-8 Multibit Trie IPv4 LPM |
| **v1.4** | **Robotics & Auton. Driving** | SE(2) Levenberg-Marquardt Pose-Graph SLAM, 3D Kabsch-SVD ICP, IMU+GPS EKF Sensor Fusion, 8-Connected Octile A* Planner |
| **v1.5** | **Cross-Cutting Pro** | L-BFGS Quasi-Newton Optimizer, Hann-Windowed STFT & Parallel FIR DSP, 3D Voxel Grid Downsampler, Continuous 2D RRT*, FIPS 180-4 Batch SHA-256 & Binary Merkle Root |

## Build & Verify

```bash
make -B          # Zero-warning build of libaura.so and bench_aura
make test-all    # Run all 13 quantitative verification suites (v0.4 -> v1.5 + init.ae)
```

### v1.6.0 Ultra (Cross-Domain Optimization, Finance, Vector PQ, KZG/BLAKE3, Vision, 5G, MPC)
- **Optimization & Splines**: `aura_opt_qp_admm` (Box/Simplex Convex QP via ADMM + cached Cholesky), `aura_sci_interp_cubic_spline` (Natural Cubic Spline + batch `y`/`dy` eval).
- **Quantitative Finance**: `aura_fin_implied_vol_batch` (safeguarded Newton-Raphson + bisection IV, ~3.4M opts/s, `< 5e-9` error), `aura_fin_markowitz_frontier` (ADMM Simplex+Box Efficient Frontier).
- **Vector Search**: `aura_vec_pq_build_search_f32` (Product Quantization `PQ-M×K` codebook training + Asymmetric Distance Computation, 16× compression).
- **zkSNARK & Cryptography**: `aura_zk_kzg_commit_bn254` & `aura_zk_kzg_open_bn254` (BN254 G1 KZG polynomial commitment & Ruffini quotient opening proof), `aura_crypto_blake3_batch` (official 7-round multi-chunk BLAKE3).
- **Real-Time Vision**: `aura_vid_optical_flow_lk` (coarse-to-fine Pyramidal Lucas-Kanade dense optical flow).
- **5G NR PHY**: `aura_phy5g_channel_est_ls_mmse` (DMRS comb pilot LS + Wiener-MMSE smoother + 1-tap MMSE equalization).
- **Robotics Control**: `aura_rob_mpc_2d_track` (linearized receding-horizon 2D trajectory-tracking MPC via ADMM QP).
- **Unified `init.ae` Control Plane (`1.6.0-init.ae`)**: 44 exported control-plane functions with automatic orchestration & runtime telemetry (`ctrl_stats()`, `ctrl_last_decision()`).

### v1.7.0 Apex (LLM FlashAttention-2/RoPE, PCA, SABR/Bonds, Brandes, Poseidon/HMAC, Canny, QoS trTCM, UKF)
- **LLM / AI Inference**: `aura_llm_flash_attn_f32` (FlashAttention-2 online-softmax tiled attention with GQA + causal mask, `1.20e-07` error), `aura_llm_rope_apply_f32` (Rotary Position Embedding with configurable `theta_base` & NTK/YaRN scale).
- **Scientific ML**: `aura_sci_pca_svd_f64` (exact mean-centered PCA via native `aura_dsvd`, `4.44e-16` orthogonality).
- **Quantitative Finance**: `aura_fin_sabr_vol_batch` (Hagan 2002 SABR stochastic volatility smile), `aura_fin_bond_ytm_batch` (5k bonds YTM/Duration/Convexity in `0.83 ms`, `5.23e-14` error).
- **Graph Analytics**: `aura_graph_betweenness_brandes` (OpenMP parallel Brandes exact betweenness centrality).
- **zkSNARK & Cryptography**: `aura_zk_poseidon_hash_goldilocks` (Goldilocks $t=12, x^7$ Poseidon 2-to-1 ZK hash, `217k hashes/s`), `aura_crypto_hmac_sha256_batch` (RFC 2104/4231 100% bit-exact HMAC-SHA256).
- **Computer Vision**: `aura_vid_canny_edges_2d` (5-stage Gaussian/Sobel/NMS/Hysteresis Canny edge detector).
- **Networking / QoS**: `aura_net_token_bucket_police` (RFC 2698 Dual-Rate Three-Color Marker trTCM policer).
- **Robotics**: `aura_rob_ukf_fuse_2d` (2D Unscented Kalman Filter nonlinear IMU+GPS fusion, `0.54 m` vs `2.75 m` noisy GPS).
- **Unified `init.ae` Control Plane (`1.7.0-init.ae`)**: **50** exported control-plane functions with automatic orchestration & runtime telemetry (`ctrl_stats()`).

### v1.8.0 Zenith (Top-K MoE SwiGLU, PagedAttention, K-Means++, Multigrid PDE, American CRR, Black-Litterman, Kruskal MST, STARK/FRI, ChaCha20-Poly1305, RANSAC Homography, 5G Polar, 2D DWA)
- **LLM & MoE Inference**: `aura_llm_moe_topk_dispatch_f32` (DeepSeek/Mixtral-style Top-K Softmax Router + SwiGLU Expert MLP Dispatch & Weighted Combine, `4.17e-07` accuracy), `aura_llm_paged_attn_decode_f32` (vLLM-style non-contiguous block-table PagedAttention KV-cache decode with GQA, `5.22e-08` accuracy).
- **Scientific ML & Fast PDE**: `aura_sci_kmeans_pp_f64` ($D^2$-seeded K-Means++ + OpenMP Lloyd refinement), `aura_pde_multigrid_poisson2d_f64` ($O(N)$ Geometric V-Cycle Multigrid 2D Poisson solver with Red-Black Gauss-Seidel, `2.76e-12` algebraic residual on `129×129` in `~5 ms`).
- **Quantitative Finance**: `aura_fin_american_crr_greeks` (Cox-Ross-Rubinstein American option pricer with odd-even averaging + exact tree Delta/Gamma/Theta/Vega/Rho), `aura_fin_black_litterman` (Woodbury Bayesian Black-Litterman posterior returns, covariance & optimal allocation).
- **Graph Analytics**: `aura_graph_mst_kruskal` (Disjoint-Set Union Minimum Spanning Tree).
- **STARK/zkSNARK & AEAD Cryptography**: `aura_zk_fri_fold_goldilocks` (100% bit-exact Goldilocks STARK/FRI polynomial degree-halving fold), `aura_crypto_chacha20_poly1305_seal` / `open` (RFC 8439 IETF ChaCha20-Poly1305 AEAD, 100% bit-exact + constant-time tag authentication).
- **3D/2D Vision Geometry**: `aura_vid_homography_ransac` (Hartley-normalized DLT + RANSAC 2D projective homography via native `aura_dsvd`, `0.0198 px` reprojection RMSE under 35% gross outliers).
- **5G NR PHY**: `aura_phy5g_polar_encode` & `aura_phy5g_polar_decode_sc` (Arikan Polar encoder + LLR Successive Cancellation decoder).
- **Robotics Local Planning**: `aura_rob_dwa_plan_2d` (Fox Dynamic Window Approach reactive planner with kinematic stopping-distance admissibility & forward-ray clearance).
- **Unified `init.ae` Control Plane (`1.8.0-init.ae`)**: **56** exported control-plane functions with automatic orchestration & runtime telemetry (`ctrl_stats()`).

### v1.9.0 Pluggable NPU Hardware Abstraction Layer (Ascend CANN / Qualcomm QNN / Intel OpenVINO / Apple ANE / RKNN)
- **Zero-Dependency C99 Vtable & `dlopen` Hot-Plugging**: `aura_npu_backend_t` + `aura_npu_load_plugin` loads vendor NPU shared libraries (`int aura_npu_plugin_init(aura_npu_backend_t*)`) at runtime with zero compile-time SDK coupling.
- **Unified Operator & AOT Graph Offload + Seamless CPU Fallback**: `aura_npu_dispatch_matmul_f32`, `aura_npu_dispatch_matmul_int8` (W8A8 systolic Cube), `aura_npu_dispatch_flash_attn_f32`, `aura_npu_dispatch_moe_topk_f32`, and `aura_npu_run_compiled_graph` (`.om` / `.dlc` / `.rknn` AOT subgraphs); automatically falls back to AURA CPU AVX-512 whenever an op or unaligned tensor shape is unsupported.
- **`init.ae` Heterogeneous Roofline Control Plane (`1.9.0-init.ae`, 59 functions)**: `ctrl_npu_should_offload` (launch-latency + DMA bandwidth Roofline gate), `ctrl_npu_sram_tile_m` (double-buffered UB/VTCM/SRAM ping-pong tiling), and `ctrl_npu_quant_bits` (W8A8 / FP16 attention-sink mixed precision).

### v2.2.0 DeepGEMM-Inspired Two-Level VNNI Promotion, Grouped MoE & Shape-JIT Engine
- **Two-Level Promotion Accumulation (`aura_deepgemm_pack_int4_f32`)**: Ported DeepGEMM's signature fine-grained two-level accumulation to multi-ISA CPUs — `1 x group_size` dynamic INT8 activation quantization + 64-MAC/cycle AVX-512 VNNI (`_mm512_dpbusd_epi32`) inner dot products over unsigned INT4 nibbles `u = q + 8`, promoted per group to outer FP32 accumulators with analytic `-8 * sum(x_q)` offset correction and zero K-loop horizontal reductions.
- **MoE Contiguous, Masked & K-Grouped Primitives**: Implements `aura_deepgemm_m_grouped_contiguous_int4_f32` (prefill/training), `aura_deepgemm_m_grouped_masked_int4_f32` (zero-sync graph decode), `aura_deepgemm_k_grouped_tn_f32` (per-expert LoRA weight backward `dW`), and once-per-token quantized `aura_deepgemm_moe_ling3_int4_f32`.
- **Unaligned Wave-Balanced Tiles, `constexpr` Shape Specialization & `init.ae 2.2.0` (69 Rules)**: Eliminates tail-core wave quantization via `64/96/112/128` block selection (`ctrl_deepgemm_select_block_n`), `constexpr` unrolled `<2560, 32>` / `<768, 32>` templates, and on-demand `g++ -march=native` `deepgemm_jit_gemm_f32`.

### v2.1.0 Ling-3.0 / MimiCat V1 INT4 MoE & Streaming LoRA Engine
- **Fused `compressed-tensors` `pack-quantized` INT4 Linear & Transposed Backward (`aura_gemm_pack_int4_bf16_f32`)**: Zero-dequantization AVX-512F / AVX2+FMA / OpenMP unpack-and-FMA directly over packed `int32 [N, K/8]` `(u - 8)` nibbles and IEEE `BF16` group scales (`group_size=32/128`), supporting both forward `Y = X @ W^T` (4-row register reuse) and contention-free transposed backward `dX = dY @ W`.
- **Clamped SwiGLU Grouped MoE Forward & Activation-Free Backward (`aura_moe_ling3_int4_grouped_f32`, `aura_moe_ling3_int4_bwd_dx_f32`)**: Single-barrier expert-parallel grouped dispatch supporting `expert_swiglu_limit` clamping (`silu(gate).clamp(max=L) * up.clamp(-L, L)`) plus exact `dx` and router-weight `dwts` gradients via `<d_out, act @ W_down^T> == <d_out @ W_down, act>` without storing expert activations or materializing 6 GiB BF16 weights.
- **Single-Pass SIMD Host AdamW (`aura_opt_adamw_step_f32`) & `init.ae 2.1.0` (66 Rules)**: Fused AVX-512/OpenMP update for pinned-host `ExpertLoRA` states alongside `ctrl_ling3_prefer_host_moe` and `ctrl_lora_stream_chunk_tokens`.

### v2.0.0 Flagship Unified Runtime (Arena Pool, Native C `init.ae`, `mmap` SafeTensors, BPE, Fused MoE-Transformer, CUDA Driver Probe, Work-Stealing Pool, Ring-AllReduce & EP All-to-All)
- **Zero-Fragmentation Runtime Foundation**: `aura_arena_t` 64-byte cacheline-aligned slab bump allocator (`O(1)` reset for zero-malloc token/frame loops) + native C-level `libaura_ctrl.so` auto-discovery (`aura_native_ctrl_version()` -> `2.0.0-init.ae`) so pure C/C++/Rust/Go callers automatically leverage `init.ae` without Python.
- **End-to-End Model Loading & Fused MoE-Transformer Execution**: Zero-copy `mmap` `.safetensors` reader (`F32` / `F16` / `BF16` auto-conversion) + byte-level merge-rank BPE tokenizer (`aura_bpe_encode` / `decode`) + fused zero-malloc `aura_llm_layer_forward_f32` (explicit AVX-512/AVX2 micro-kernels, RMSNorm, RoPE, KV-Cache Prefill & Decode, FlashAttention-2 GQA, Top-K MoE SwiGLU; Prefill vs step-by-step KV Decode `max_diff = 6.26e-07`).
- **Zero-SDK CUDA Driver Probe**: `aura_gpu_probe_cuda` dynamically probes `libcuda.so.1` via `dlopen` without `nvcc` or CUDA headers, pairing with the v1.9 NPU HAL and `ctrl_het_select_device` 3-tier CPU/NPU/GPU router.
- **Systems Concurrency & Distributed MoE Collectives**: Persistent work-stealing thread pool (`aura_tp_create`, `aura_tp_parallel_for`) + multi-rank `aura_comm_ring_allreduce_f32` (`SUM`/`AVG`/`MAX`) & `aura_comm_moe_alltoall_f32` Expert Parallel (EP) token exchange.
- **Engineering & Packaging**: Incremental parallel `.o` build (`make -j`, `make ctrl`), zero warnings across all 18 C++ modules, `pyproject.toml` (`pip install -e .`), **64** exported `init.ae` control-plane functions, and **19/19** passing verification suites (`make test-all`).
