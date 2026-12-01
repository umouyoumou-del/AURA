# AURA — Aether Unified Runtime Architecture (v0.2.0)

**AURA** 是面向 **Aether** 生态与大模型推理（如 DeepInfer-ECS）的**全指令集通用极致性能 CPU 算子库**。

- **可直接作为 Aether 第三方库安装导入**：根目录提供纯 Aether 标准模块 `init.ae`，支持 `aether install` 后直接 `import AURA` / `import aura`。
- **v0.2 核心优化**：
  - **BLIS / GotoBLAS 外积微核 + B-Panel 转置打包 FP32 GEMM**（AVX-512F `6×32` 12 ZMM 累加器 / AVX2 `6×16` / SSE `4×8`，彻底消除内积水平规约）
  - **零临时缓冲寄存器内融合 Q4_K & Q8_0 GEMV**（4-bit nibble 寄存器内直接解包 + 代数拆分 `sf*sum(q*x) - mf*sum(x)` + 4 行展开 + 软件预取）
  - **SIMD 向量化 `fast_exp`（5 阶多项式，误差 `< 2.5e-5`）** 驱动 Softmax、SiLU*Up、RMSNorm
- **一份二进制通吃绝大多数 CPU 指令集**：
  - **x86_64**：`AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2`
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

## 3. AURA v0.2 实测性能（2 核 AVX-512 宿主，单份 `libaura.so`）

| 指令集 | 全算子最大误差 | FP32 GEMM (`128×1024×1024`) | Q8_0 GEMV (`1×2048×2048`) | Q4_K GEMV (`1×2048×2048`) | Softmax (`64×4096`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scalar_omp` | 0.000000 | 17.99 ms (14.9 GF) | 0.881 ms (5.1 GB/s) | 1.367 ms (1.7 GB/s) | 0.425 ms |
| `sse2` | 0.000024 | 4.24 ms (63.3 GF) | 1.104 ms (4.0 GB/s) | 1.355 ms (1.7 GB/s) | 0.411 ms |
| `sse42` | 0.000024 | 4.56 ms (58.9 GF) | 0.278 ms (16.1 GB/s) | 0.437 ms (5.4 GB/s) | 0.262 ms |
| `avx` | 0.000024 | 2.40 ms (111.7 GF) | 0.270 ms (16.5 GB/s) | 0.441 ms (5.4 GB/s) | 0.253 ms |
| `avx2_fma` | 0.000022 | 2.00 ms (133.9 GF) | **0.168 ms (26.6 GB/s)** | **0.315 ms (7.5 GB/s)** | **0.191 ms** |
| **`avx512f`** | **0.000022** | **1.65 ms (162.6 GF)** | 0.194 ms (23.0 GB/s) | 0.364 ms (6.5 GB/s) | 0.199 ms |

> 相比初代朴素版本，2 核 FP32 GEMM 从 `25.3 GF` 提升至 **`162.6 GF`（6.43×）**，Q8_0 GEMV 从 `3.76 GB/s` 提升至 **`26.6 GB/s`（7.07×）**，Q4_K GEMV 达 **`4.34×`** 加速，Softmax 达 **`2.23×`** 加速。
