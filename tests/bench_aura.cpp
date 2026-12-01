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
    std::printf("AURA: arch=%s default_isa=%s logical_cores=%d active_threads=%d mask=0x%x\n",
                info.arch, info.isa_name, info.logical_cores, info.active_threads, info.isa_mask);

    /* Cross-ISA numerical equivalence + throughput sweep across ALL ISAs supported by this CPU */
    const int M = 7, N = 259, K = 512;
    std::vector<float> A(M * K), B(N * K), C_scalar(M * N), C_cur(M * N), C_q8(M * N);
    for (int i = 0; i < M * K; ++i) A[i] = std::sin((float)i * 0.13f);
    for (int i = 0; i < N * K; ++i) B[i] = std::cos((float)i * 0.07f);
    std::vector<uint8_t> B_q8((size_t)N * (K / 32) * 34);
    aura_quantize_q8_0(B.data(), B_q8.data(), N, K);

    aura_select_isa(AURA_ISA_SCALAR);
    aura_gemm_f32(A.data(), B.data(), C_scalar.data(), M, N, K);

    const int BM = 128, BN = 1024, BK = 1024;
    std::vector<float> BA(BM * BK, 0.5f), BB(BN * BK, 0.25f), BC(BM * BN);
    const int QN = 2048, QK = 2048;
    std::vector<float> qx(QK, 0.5f), qw(QN * QK, 0.25f), qy(QN);
    std::vector<uint8_t> qw_q8((size_t)QN * (QK / 32) * 34);
    aura_quantize_q8_0(qw.data(), qw_q8.data(), QN, QK);

    std::printf("\n%-12s | %-11s | %-11s | %-18s | %-18s\n",
                "ISA", "GEMM_diff", "Q8_diff", "GEMM 128x1024x1024", "Q8_0 1x2048x2048");
    std::printf("-------------+-------------+-------------+--------------------+-------------------\n");

    for (int isa = 0; isa <= AURA_ISA_LOONG_LSX; ++isa) {
        if ((info.isa_mask & (1u << isa)) == 0) continue;
        if (aura_select_isa(isa) != 0) return 1;

        aura_gemm_f32(A.data(), B.data(), C_cur.data(), M, N, K);
        aura_gemv_q8_0(B_q8.data(), A.data(), C_q8.data(), N, K, M);

        float g_err = 0.0f, q_err = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            g_err = std::fmax(g_err, std::fabs(C_cur[i] - C_scalar[i]));
            q_err = std::fmax(q_err, std::fabs(C_q8[i] - C_scalar[i]));
        }
        if (g_err > 1e-3f || q_err > 0.25f) {
            std::printf("FAIL on ISA %s: g_err=%f q_err=%f\n", aura_isa_name(isa), g_err, q_err);
            return 1;
        }

        aura_gemm_f32(BA.data(), BB.data(), BC.data(), BM, BN, BK);
        double t0 = now_s();
        for (int it = 0; it < 5; ++it) aura_gemm_f32(BA.data(), BB.data(), BC.data(), BM, BN, BK);
        double dt = (now_s() - t0) / 5.0;
        double gflops = (2.0 * BM * BN * BK) / (dt * 1e9);

        aura_gemv_q8_0(qw_q8.data(), qx.data(), qy.data(), QN, QK, 1);
        t0 = now_s();
        for (int it = 0; it < 10; ++it) aura_gemv_q8_0(qw_q8.data(), qx.data(), qy.data(), QN, QK, 1);
        double qdt = (now_s() - t0) / 10.0;
        double gbps = (double)qw_q8.size() / (qdt * 1e9);

        std::printf("%-12s | %9.6f   | %9.5f   | %5.2f ms (%6.1f GF) | %5.3f ms (%5.1f GB/s)\n",
                    aura_isa_name(isa), g_err, q_err, dt * 1000.0, gflops, qdt * 1000.0, gbps);
    }
    return 0;
}
