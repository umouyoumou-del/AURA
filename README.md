# AURA — Aether Unified Runtime Architecture

**AURA** 是面向 **Aether** 生态与大模型推理（如 DeepInfer-ECS）的统一多指令集 CPU 算子库。

- **可直接作为 Aether 第三方库安装导入**：根目录提供纯 Aether 标准模块 `init.ae`，支持 `aether install` 后直接 `import AURA` / `import aura`。
- **同 ABI 的 C99 高性能多指令集内核（`libaura`）**：一份编译产物内置 **AVX-512F / AVX2+FMA / SSE4.2 / ARM NEON / OpenMP 标量** 运行时自动派发，零 `Illegal instruction` 崩溃，采用 **4×4 寄存器分块 GEMM** 与 **零临时缓冲寄存器内融合 Q8_0 / Q4_K GEMV**，榨干多核 CPU 算力与内存带宽。

## 1. 在 Aether 中安装与导入

```bash
# 安装为 aura（推荐）
aether install https://github.com/umouyoumou-del/AURA --as aura

# 或按默认仓库名安装为 AURA
aether install https://github.com/umouyoumou-del/AURA
```

在你的 `.ae` 代码中直接导入：

```python
import aura
import tensor

print(aura.info())

x = tensor.randn(4, 64)
w = tensor.randn(32, 64)

# 统一 CPU 算子
xn = aura.rmsnorm(x, tensor.ones(64))
q_lin = aura.LinearQ8(w)
y = q_lin.forward(xn)
probs = aura.softmax(y, -1)

# 量化 SwiGLU MoE 专家
expert = aura.MoEExpertQ8(tensor.randn(128, 64), tensor.randn(128, 64), tensor.randn(64, 128))
out = expert.forward(xn)
```

## 2. 编译与压测 C99/SIMD 原生库（`libaura`）

```bash
make test
```

## 3. 实测性能（优化前后对比）

| 环境 | 自动派发 ISA | 算子 | 优化前（朴素派发） | **AURA 优化后** | 提速 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| 2 核 x86_64 | `avx512f` | FP32 GEMM (`128×1024×1024`) | 10.62 ms (25.28 GFLOPS) | **2.43 ms (110.38 GFLOPS)** | **4.37×** |
| 2 核 x86_64 | `avx512f` | Q8_0 GEMV (`1×2048×2048`) | 1.19 ms (3.76 GB/s) | **0.241 ms (18.53 GB/s)** | **4.93×** |
| 36 核 x86_64 VM | `sse42` | FP32 GEMM (`128×1024×1024`) | 1.36 ms (197.42 GFLOPS) | **0.86 ms (313.33 GFLOPS)** | **1.59×** |
| 36 核 x86_64 VM | `sse42` | Q8_0 GEMV (`1×2048×2048`) | 0.170 ms (26.50 GB/s) | **0.097 ms (46.06 GB/s)** | **1.74×** |

## 4. Python / DeepInfer-ECS 调用

```python
from python.aura import Aura

aura = Aura()
print(aura.info())  # {'isa': 3, 'isa_name': 'avx512f', 'logical_cores': ..., 'active_threads': ...}
```

## 目录结构

- `init.ae`：Aether 第三方库根入口（支持 `aether install` + `import AURA` / `import aura`）
- `examples/demo.ae`：Aether 导入与使用示例
- `include/aura.h`：统一 C99 ABI 头文件
- `src/aura.cpp`：多指令集运行时派发 + 4×4 寄存器分块 GEMM + 融合 Q8_0/Q4_K/MoE 内核
- `tests/bench_aura.cpp`：精度对拍与吞吐基准
- `python/aura.py`：零依赖 Python `ctypes` 绑定
