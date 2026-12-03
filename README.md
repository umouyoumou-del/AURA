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
