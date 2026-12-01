# AURA — Aether Unified Runtime Architecture

**AURA** 是面向 **Aether** 生态与大模型推理（如 DeepInfer-ECS）的**全指令集通用 CPU 算子库**。

- **可直接作为 Aether 第三方库安装导入**：根目录提供纯 Aether 标准模块 `init.ae`，支持 `aether install` 后直接 `import AURA` / `import aura`。
- **一份二进制通吃绝大多数 CPU 指令集**：
  - **x86_64**（Intel / AMD / 海光 / 兆芯）：`AVX-512F > AVX2+FMA > AVX > SSE4.2 > SSE2`（运行时 CPUID 自动派发，老机/虚拟机零 `Illegal instruction`）
  - **ARM64 / AArch64**（Apple Silicon M1–M4 / AWS Graviton / 鲲鹏 / 飞腾 / 骁龙）：`SVE > NEON`（4×4 寄存器分块 GEMM + 寄存器内融合 Q8_0 GEMV）
  - **RISC-V 64**：`RVV 1.0`（向量长度无关 VLA）
  - **LoongArch64（龙芯 3A5000/3A6000）**：`LSX` 128-bit SIMD
  - **兜底通用后端**：4×4 寄存器分块 OpenMP 标量核（任意支持 C++17 的 CPU 均可编译运行）
- **运行时切换与交叉验证**：支持 `AURA_FORCE_ISA=sse2|sse42|avx|avx2_fma|avx512f|neon|scalar_omp` 环境变量或 `aura_select_isa()` API，一键对拍所有支持档位。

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
# 强制指定某一档指令集运行：
AURA_FORCE_ISA=sse42 ./bench_aura
```

## 3. 全指令集实测阶梯（2 核 AVX-512 宿主，单份 `libaura.so`）

| 指令集档位 | 相对标量精度误差 | FP32 GEMM (`128×1024×1024`) | Q8_0 GEMV (`1×2048×2048`) |
| :--- | :---: | :---: | :---: |
| `scalar_omp` | 0.000000 | 23.13 ms (11.6 GFLOPS) | 0.908 ms (4.9 GB/s) |
| `sse2` | 0.000028 | 4.08 ms (65.8 GFLOPS) | 1.178 ms (3.8 GB/s) |
| `sse42` | 0.000028 | 3.98 ms (67.5 GFLOPS) | 0.328 ms (13.6 GB/s) |
| `avx` | 0.000028 | 3.21 ms (83.6 GFLOPS) | 0.314 ms (14.2 GB/s) |
| `avx2_fma` | 0.000028 | 3.46 ms (77.7 GFLOPS) | 0.260 ms (17.1 GB/s) |
| **`avx512f`** | **0.000028** | **2.72 ms (98.7 GFLOPS)** | **0.238 ms (18.7 GB/s)** |

在 36 核无 AVX2 的 x86_64 虚拟机上自动派发 `sse42`，实测 FP32 GEMM 达 **313.33 GFLOPS（0.86 ms）**，Q8_0 GEMV 达 **46.06 GB/s（0.097 ms）**。

## 4. Python / DeepInfer-ECS 调用

```python
from python.aura import Aura

aura = Aura()
print(aura.info())
# {'arch': 'x86_64', 'isa': 5, 'isa_name': 'avx512f',
#  'supported_isas': ['scalar_omp', 'sse2', 'sse42', 'avx', 'avx2_fma', 'avx512f'], ...}
```
