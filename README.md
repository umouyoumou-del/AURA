# AURA — Aether Unified Runtime Architecture (v0.3.0)

**AURA** 是面向 **Aether** 生态与大模型推理（如 DeepInfer-ECS）的**全指令集通用极致性能 CPU 算子库**。

- **可直接作为 Aether 第三方库安装导入**：根目录提供纯 Aether 标准模块 `init.ae`，支持 `aether install` 后直接 `import AURA` / `import aura`。
- **v0.3 核心能力**：
  - **自适应混合 FP32 GEMM**：高核数小 M 场景（如 36 核 `M < 256`）走零同步 4×4 内积微核保持 **314+ GFLOPS**；AVX/AVX2/AVX-512 走可复用缓冲 BLIS 外积打包微核（`6×32` / `6×16` / `4×8`）。
  - **AVX-512 VNNI (`vpdpbusd`) 纯 INT8 点积 Q8_0 GEMV**：双块 512-bit 一次计算 + 零内层水平规约，单核/双核吞吐超过 FP32 路线。
  - **零临时缓冲寄存器内融合 Q4_K & Q8_0 GEMV + Fused MoE SwiGLU (`aura_moe_swiglu_q4_k`)**。
  - **CPU FlashAttention / GQA 算子 (`aura_sdpa_f32`)**：Online Softmax 流式计算，`O(head_dim)` 栈内存，原生支持 Causal Mask 与 GQA Head 共享，与标量参考误差 `0.000000`。
  - **SIMD 向量化 `fast_exp`** 驱动 Softmax、SiLU*Up、RMSNorm。
- **一份二进制通吃绝大多数 CPU 指令集**：
  - **x86_64**：`AVX-512 VNNI > AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2`
  - **ARM64**：`SVE > NEON`（Apple Silicon / Graviton / 鲲鹏 / 飞腾 / 骁龙）
  - **RISC-V 64**：`RVV 1.0` | **LoongArch64**：`LSX` | **通用兜底**：4×4 分块 OpenMP 标量

## 1. 在 Aether 中安装与导入

```bash
aether install https://github.com/umouyoumou-del/AURA --as aura
```

```python
import aura
import tensor

print(aura.info())
x = tensor.randn(4, 64)
w = tensor.randn(32, 64)
xn = aura.rmsnorm(x, tensor.ones(64))
y = aura.LinearQ8(w).forward(xn)
probs = aura.softmax(y, -1)
```

## 2. 编译与全指令集交叉对拍（`libaura`）

```bash
make test
AURA_FORCE_ISA=avx2_fma ./bench_aura
```

## 3. AURA v0.3 实测性能（单份 `libaura.so`）

### 36 核 x86_64 服务器（Proxmox VM，仅暴露 SSE4.2，无 AVX2）
| 指令集 | 全算子最大误差 | FP32 GEMM (`128×1024×1024`) | Q8_0 GEMV (`1×2048×2048`) | Q4_K GEMV (`1×2048×2048`) | SDPA 2K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scalar_omp` | 0.000000 | 5.15 ms (52.1 GF) | 0.226 ms (19.7 GB/s) | 0.352 ms (6.7 GB/s) | 1.068 ms |
| `sse2` | 0.000028 | 0.86 ms (311.8 GF) | 0.231 ms (19.3 GB/s) | 0.346 ms (6.8 GB/s) | 1.050 ms |
| **`sse42`** | **0.000028** | **0.85 ms (314.2 GF)** | **0.076 ms (58.8 GB/s)** | **0.125 ms (18.9 GB/s)** | **1.015 ms** |

### 2 核 AVX-512 VNNI 宿主
| 指令集 | 全算子最大误差 | FP32 GEMM (`128×1024×1024`) | Q8_0 GEMV (`1×2048×2048`) | Q4_K GEMV (`1×2048×2048`) | SDPA 2K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scalar_omp` | 0.000000 | 18.30 ms (14.7 GF) | 1.058 ms (4.2 GB/s) | 1.409 ms (1.7 GB/s) | 3.839 ms |
| `sse42` | 0.000024 | 5.88 ms (45.6 GF) | 0.335 ms (13.3 GB/s) | 0.470 ms (5.0 GB/s) | 3.800 ms |
| `avx2_fma` | 0.000022 | 3.14 ms (85.4 GF) | 0.233 ms (19.2 GB/s) | **0.335 ms (7.0 GB/s)** | **3.523 ms** |
| `avx512f` | 0.000022 | 2.82 ms (95.2 GF) | 0.233 ms (19.1 GB/s) | 0.372 ms (6.3 GB/s) | 3.768 ms |
| **`avx512_vnni`** | **0.000022** | **2.81 ms (95.6 GF)** | **0.215 ms (20.7 GB/s)** | 0.372 ms (6.3 GB/s) | 4.618 ms |

## Scientific Computing & HPC Physics Kernels (v0.4 – v0.5)

`libaura.so` (~224 KB, zero external dependencies) now includes full FP64 scientific computing and physical simulation engines:

- **v0.4 FP64 Scientific Core (`src/aura_sci.cpp`)**:
  - Multi-ISA tiled `aura_dgemm` (AVX-512F 4×16, AVX2+FMA 4×8, SSE2/NEON 4×4, OpenMP scalar)
  - Dense LAPACK: `aura_dlu_solve`, `aura_dcholesky`, `aura_dcholesky_solve`, `aura_dqr`, `aura_dlstsq`, `aura_deigh_sym`, `aura_dsvd`
  - Spectral: arbitrary-length `aura_fft_1d_f64` (Radix-2 + Bluestein), `aura_rfft_1d_f64`, OpenMP `aura_fft_2d_f64`
  - Sparse CSR & Krylov: `aura_spmv_csr_f64`, Jacobi-preconditioned `aura_cg_csr_f64`, restarted `aura_gmres_csr_f64`
  - Calculus & Stats: Dormand-Prince `aura_rk45_solve`, Gauss-Kronrod G7-K15 `aura_quad_gl`, Neumaier/Welford `aura_stats_f64`
- **v0.5 Physics & HPC Kernels (`src/aura_physics.cpp`)**:
  - **MD**: 3D Cell-List shifted Lennard-Jones + shifted-force Coulomb (`aura_md_lj_coulomb_forces`) & Velocity-Verlet + Berendsen thermostat (`aura_md_verlet_step`)
  - **CFD**: 2D incompressible Navier-Stokes projection (`aura_cfd_ns2d_step`) & 1D compressible Euler HLLC+MUSCL (`aura_cfd_euler1d_hllc_step`)
  - **FEA**: 2D CST plane-stress/strain (`aura_fea_solve_2d_tri`) & 3D TET4 elasticity (`aura_fea_solve_3d_tet4`) via CSR assembly + `aura_cg_csr_f64`
  - **Seismic Imaging**: 2D/3D 8th-order acoustic wave propagators (`aura_seismic_acoustic2d_step`, `aura_seismic_acoustic3d_step`) & RTM cross-correlation imaging (`aura_seismic_rtm_correlate`)

```bash
make
python3 tests/test_sci.py
python3 tests/test_physics.py
```
