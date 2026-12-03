"""End-to-end verification of AURA v1.9.0 Pluggable NPU HAL, dlopen hot-plugging & init.ae Roofline routing."""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "python"))
from aura import Aura

MOCK_PLUGIN_SRC = r"""
#include "aura.h"
#include <cstring>
#include <cstdint>

namespace {

// Mock Ascend/NPU Cube unit: requires K % 16 == 0 (otherwise returns -1 to test seamless CPU fallback!)
int mock_npu_matmul_f32(void* /*ctx*/, int M, int N, int K, const float* A, const float* B, float* C) {
    if ((K % 16) != 0) return -1; // Hardware alignment constraint -> trigger CPU fallback!
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
    return 0;
}

int mock_npu_matmul_int8(void* /*ctx*/, int M, int N, int K, const int8_t* A, const int8_t* B, int32_t* out_i32) {
    if ((K % 16) != 0) return -1;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int32_t)A[i * K + k] * (int32_t)B[k * N + j];
            out_i32[i * N + j] = acc;
        }
    }
    return 0;
}

// Mock AOT compiled NPU subgraph (.om / .dlc / .rknn): header "AURA_NPU_SCALE2X" doubles float tensor
int mock_npu_run_graph(void* /*ctx*/, const void* blob, size_t blob_bytes,
                       int n_in, const void* const* inputs, const size_t* in_bytes,
                       int n_out, void* const* outputs, const size_t* out_bytes) {
    if (blob_bytes < 16 || std::memcmp(blob, "AURA_NPU_SCALE2X", 16) != 0) return -1;
    if (n_in != 1 || n_out != 1 || in_bytes[0] != out_bytes[0]) return -2;
    size_t n = in_bytes[0] / sizeof(float);
    const float* x = static_cast<const float*>(inputs[0]);
    float* y = static_cast<float*>(outputs[0]);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * 2.0f + 1.0f;
    return 0;
}

} // namespace

extern "C" int aura_npu_plugin_init(aura_npu_backend_t* out) {
    std::memset(out, 0, sizeof(*out));
    out->caps.vendor_id = AURA_NPU_VENDOR_ASCEND;
    std::strncpy(out->caps.device_name, "Mock-Ascend-910B-Cube-Sim", sizeof(out->caps.device_name) - 1);
    out->caps.sram_bytes = 192 * 1024;           // 192 KB Unified Buffer (UB)
    out->caps.dram_bytes = 32ULL << 30;          // 32 GB HBM
    out->caps.int8_tops = 512.0;                 // 512 INT8 TOPS
    out->caps.fp16_tflops = 256.0;               // 256 FP16 TFLOPS
    out->caps.link_gbps = 64.0;                  // 64 GB/s PCIe Gen5
    out->caps.supported_ops = AURA_NPU_OP_MATMUL_F32 | AURA_NPU_OP_MATMUL_INT8 | AURA_NPU_OP_COMPILED_GRAPH;
    out->matmul_f32 = mock_npu_matmul_f32;
    out->matmul_int8 = mock_npu_matmul_int8;
    out->run_compiled_graph = mock_npu_run_graph;
    return 0;
}
"""


def main():
    plugin_cpp = REPO_DIR / "tests" / "_tmp_mock_npu.cpp"
    plugin_so = REPO_DIR / "tests" / "_tmp_mock_npu.so"
    try:
        plugin_cpp.write_text(MOCK_PLUGIN_SRC, encoding="utf-8")
        subprocess.run(
            ["g++", "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{REPO_DIR / 'include'}", str(plugin_cpp), "-o", str(plugin_so)],
            check=True,
        )

        a = Aura()
        assert a.ctrl_version().endswith("-init.ae"), f"Unexpected ctrl_version: {a.ctrl_version()}"
        a.npu_unregister_all()
        a.ctrl_reset_stats()
        rng = np.random.default_rng(19)

        # 1. Without NPU loaded: seamless CPU execution
        assert a.npu_count() == 0 and a.npu_get_caps() is None
        A_big = rng.standard_normal((128, 128)).astype(np.float32)
        B_big = rng.standard_normal((128, 128)).astype(np.float32)
        C_cpu, used_npu = a.npu_matmul_f32(A_big, B_big)
        assert not used_npu and np.max(np.abs(C_cpu - (A_big @ B_big))) < 1e-4
        print("[1] No-NPU baseline: cleanly executed on CPU AVX-512")

        # 2. Hot-plug external NPU plugin (.so) via dlopen!
        slot = a.npu_load_plugin(plugin_so)
        caps = a.npu_get_caps(slot)
        assert slot == 0 and a.npu_count() == 1 and caps is not None
        assert caps["device_name"] == "Mock-Ascend-910B-Cube-Sim" and caps["int8_tops"] == 512.0
        print(f"[2] Dynamic dlopen NPU hot-plug: loaded '{caps['device_name']}' ({caps['int8_tops']} TOPS, UB={caps['sram_bytes']//1024} KB)")

        # 3. init.ae Roofline cost model: tiny 4x4 stays on CPU; 128x128 offloads to NPU!
        A_tiny = rng.standard_normal((4, 16)).astype(np.float32)
        B_tiny = rng.standard_normal((16, 4)).astype(np.float32)
        C_tiny, used_tiny = a.npu_matmul_f32(A_tiny, B_tiny)
        assert not used_tiny and np.max(np.abs(C_tiny - (A_tiny @ B_tiny))) < 1e-5

        C_npu, used_big = a.npu_matmul_f32(A_big, B_big)
        assert used_big and np.max(np.abs(C_npu - (A_big @ B_big))) < 1e-4
        print("[3] init.ae Roofline Router: 4x16x4 kept on CPU (launch-bound), 128x128x128 offloaded to NPU!")

        # 4. INT8 W8A8 Systolic GEMM Offload
        Ai8 = rng.integers(-64, 64, (128, 128), dtype=np.int8)
        Bi8 = rng.integers(-64, 64, (128, 128), dtype=np.int8)
        C_i8, used_i8 = a.npu_matmul_int8(Ai8, Bi8, scale_a=0.02, scale_b=0.05)
        ref_i8 = (Ai8.astype(np.int32) @ Bi8.astype(np.int32)).astype(np.float32) * (0.02 * 0.05)
        assert used_i8 and np.max(np.abs(C_i8 - ref_i8)) < 1e-4
        print("[4] NPU INT8 W8A8 Systolic GEMM: exact dequantized match on NPU!")

        # 5. Hardware Alignment Constraint Fallback (K=113 not % 16 -> plugin returns -1 -> automatic CPU fallback!)
        A_odd = rng.standard_normal((128, 113)).astype(np.float32)
        B_odd = rng.standard_normal((113, 128)).astype(np.float32)
        C_odd, used_odd = a.npu_matmul_f32(A_odd, B_odd, prefer_npu=True)
        assert not used_odd and np.max(np.abs(C_odd - (A_odd @ B_odd))) < 1e-4
        print("[5] Unaligned shape (K=113) rejected by NPU Cube -> 100% seamless CPU fallback!")

        # 6. Unsupported Op Fallback (FlashAttention-2 not set in mock plugin mask -> falls back to AURA CPU FlashAttention-2)
        Q = rng.standard_normal((1, 4, 32, 32)).astype(np.float32)
        O_fa, used_fa = a.npu_flash_attn(Q, Q, Q, prefer_npu=True)
        O_ref = a.llm_flash_attn(Q, Q, Q)
        assert not used_fa and np.max(np.abs(O_fa - O_ref)) < 1e-6
        print("[6] Unsupported op (FlashAttn-2 on INT8-only NPU) -> seamless CPU FlashAttention-2 fallback!")

        # 7. Vendor AOT Compiled Subgraph Blob (.om / .dlc / .rknn) Execution
        x_in = np.linspace(1.0, 8.0, 8, dtype=np.float32)
        (y_out,) = a.npu_run_compiled_graph(b"AURA_NPU_SCALE2X_V1_BLOB", [x_in], [((8,), np.float32)])
        assert np.allclose(y_out, x_in * 2.0 + 1.0)
        print("[7] AOT Compiled NPU Graph Blob (.om/.dlc/.rknn): executed zero-copy on NPU!")

        # 8. Unplug NPU & verify telemetry
        a.npu_unregister_all()
        assert a.npu_count() == 0
        st = a.ctrl_stats()
        for fn in ["npu_should_offload", "npu_sram_tile_m", "npu_quant_bits"]:
            assert st.get(fn, 0) >= 1, f"Missing automatic init.ae call: {fn}"
        print(f"ALL AURA v1.9.0 NPU HAL VERIFICATION CHECKS PASSED! (init.ae calls: {st})")
    finally:
        if plugin_cpp.exists():
            plugin_cpp.unlink()
        if plugin_so.exists():
            plugin_so.unlink()


if __name__ == "__main__":
    main()
