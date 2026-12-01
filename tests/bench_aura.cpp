#include "aura.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int main() {
    aura_info_t info{};
    aura_info(&info);
    std::printf("AURA (Aether Unified Runtime Architecture): isa=%s logical_cores=%d active_threads=%d\n",
                info.isa_name, info.logical_cores, info.active_threads);

    /* 1. Accuracy check: Q8_0 quantize + fused GEMV vs register-tiled FP32 GEMM */
    const int M = 7, N = 259, K = 512;
    std::vector<float> A(M * K), B(N * K), C_ref(M * N), C_q8(M * N);
    for (int i = 0; i < M * K; ++i) A[i] = std::sin((float)i * 0.13f);
    for (int i = 0; i < N * K; ++i) B[i] = std::cos((float)i * 0.07f);

    aura_gemm_f32(A.data(), B.data(), C_ref.data(), M, N, K);
    std::vector<uint8_t> B_q8((size_t)N * (K / 32) * 34);
    aura_quantize_q8_0(B.data(), B_q8.data(), N, K);
    aura_gemv_q8_0(B_q8.data(), A.data(), C_q8.data(), N, K, M);

    float max_err = 0.0f;
    for (int i = 0; i < M * N; ++i) max_err = std::fmax(max_err, std::fabs(C_ref[i] - C_q8[i]));
    std::printf("Parity Q8_0 vs FP32 GEMM (non-multiple 7x259x512): max_abs_err=%.5f (%s)\n",
                max_err, max_err < 0.25f ? "PASS" : "FAIL");
    if (max_err >= 0.25f) return 1;

    /* 2. RMSNorm + Softmax sanity */
    std::vector<float> w(K, 1.0f), rn(M * K), sm(M * N);
    aura_rmsnorm_f32(A.data(), w.data(), rn.data(), M, K, 1e-6f);
    aura_softmax_f32(C_ref.data(), sm.data(), M, N);
    float sm_sum = 0.0f;
    for (int j = 0; j < N; ++j) sm_sum += sm[j];
    std::printf("Softmax row0 sum=%.6f (%s)\n", sm_sum, std::fabs(sm_sum - 1.0f) < 1e-5f ? "PASS" : "FAIL");
    if (std::fabs(sm_sum - 1.0f) >= 1e-5f) return 1;

    /* 3. Throughput bench: FP32 GEMM 128x1024x1024 & Q8_0 GEMV 1x2048x2048 */
    const int BM = 128, BN = 1024, BK = 1024;
    std::vector<float> BA(BM * BK, 0.5f), BB(BN * BK, 0.25f), BC(BM * BN);
    aura_gemm_f32(BA.data(), BB.data(), BC.data(), BM, BN, BK);
    double t0 = now_s();
    for (int it = 0; it < 10; ++it) aura_gemm_f32(BA.data(), BB.data(), BC.data(), BM, BN, BK);
    double dt = (now_s() - t0) / 10.0;
    double gflops = (2.0 * BM * BN * BK) / (dt * 1e9);
    std::printf("AURA GEMM_F32 (%dx%dx%d): %.2f ms (%.2f GFLOPS)\n", BM, BN, BK, dt * 1000.0, gflops);

    const int QN = 2048, QK = 2048;
    std::vector<float> qx(QK, 0.5f), qw(QN * QK, 0.25f), qy(QN);
    std::vector<uint8_t> qw_q8((size_t)QN * (QK / 32) * 34);
    aura_quantize_q8_0(qw.data(), qw_q8.data(), QN, QK);
    aura_gemv_q8_0(qw_q8.data(), qx.data(), qy.data(), QN, QK, 1);
    t0 = now_s();
    for (int it = 0; it < 20; ++it) aura_gemv_q8_0(qw_q8.data(), qx.data(), qy.data(), QN, QK, 1);
    double qdt = (now_s() - t0) / 20.0;
    double qgbps = (double)qw_q8.size() / (qdt * 1e9);
    std::printf("AURA GEMV_Q8_0 (1x%dx%d): %.3f ms (%.2f GB/s)\n", QN, QK, qdt * 1000.0, qgbps);
    return 0;
}
