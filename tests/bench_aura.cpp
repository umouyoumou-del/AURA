#include "aura.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int main() {
    aura_info_t info{};
    aura_info(&info);
    std::printf("AURA v0.2: arch=%s default_isa=%s logical_cores=%d active_threads=%d mask=0x%x\n",
                info.arch, info.isa_name, info.logical_cores, info.active_threads, info.isa_mask);

    /* Reference buffers (non-multiples to stress edge tails) */
    const int M = 13, N = 259, K = 512;
    std::vector<float> A(M * K), B(N * K), C_ref(M * N), C_cur(M * N), C_q8(M * N);
    for (int i = 0; i < M * K; ++i) A[i] = std::sin((float)i * 0.13f);
    for (int i = 0; i < N * K; ++i) B[i] = std::cos((float)i * 0.07f);
    std::vector<uint8_t> B_q8((size_t)N * (K / 32) * 34);
    aura_quantize_q8_0(B.data(), B_q8.data(), N, K);

    /* Q4_K synthetic packed weight (64 rows x 512 cols) */
    const int Q4R = 64, Q4K = 512;
    std::vector<uint8_t> W_q4((size_t)Q4R * (Q4K / 256) * 144);
    for (size_t i = 0; i < W_q4.size(); ++i) W_q4[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    /* Set valid small fp16 d/dmin (0x2c00 = 0.0625) per block */
    for (int r = 0; r < Q4R; ++r) {
        for (int b = 0; b < Q4K / 256; ++b) {
            uint8_t* blk = W_q4.data() + ((size_t)r * (Q4K / 256) + b) * 144;
            uint16_t sc = 0x2c00;
            std::memcpy(blk, &sc, 2);
            std::memcpy(blk + 2, &sc, 2);
        }
    }
    std::vector<float> q4_x(Q4K, 0.25f), q4_ref(Q4R), q4_cur(Q4R);
    std::vector<float> sm_in(64 * 4096), sm_ref(64 * 4096), sm_cur(64 * 4096);
    for (size_t i = 0; i < sm_in.size(); ++i) sm_in[i] = std::sin((float)i * 0.01f) * 3.0f;

    aura_select_isa(AURA_ISA_SCALAR);
    aura_gemm_f32(A.data(), B.data(), C_ref.data(), M, N, K);
    aura_gemv_q4_k(W_q4.data(), q4_x.data(), q4_ref.data(), Q4R, Q4K, 1);
    aura_softmax_f32(sm_in.data(), sm_ref.data(), 64, 4096);

    /* Large benchmark buffers */
    const int BM = 128, BN = 1024, BK = 1024;
    std::vector<float> BA(BM * BK, 0.5f), BB(BN * BK, 0.25f), BC(BM * BN);
    const int QN = 2048, QK = 2048;
    std::vector<float> qx(QK, 0.5f), qw(QN * QK, 0.25f), qy(QN);
    std::vector<uint8_t> qw_q8((size_t)QN * (QK / 32) * 34);
    aura_quantize_q8_0(qw.data(), qw_q8.data(), QN, QK);
    std::vector<uint8_t> qw_q4((size_t)QN * (QK / 256) * 144, 0x35);
    for (int r = 0; r < QN; ++r) {
        for (int b = 0; b < QK / 256; ++b) {
            uint8_t* blk = qw_q4.data() + ((size_t)r * (QK / 256) + b) * 144;
            uint16_t sc = 0x2c00;
            std::memcpy(blk, &sc, 2);
            std::memcpy(blk + 2, &sc, 2);
        }
    }

    std::printf("\n%-10s | %-9s | %-18s | %-18s | %-18s | %-10s\n",
                "ISA", "MaxDiff", "GEMM 128x1024x1024", "Q8_0 1x2048x2048", "Q4_K 1x2048x2048", "Softmax64x4K");
    std::printf("-----------+-----------+--------------------+--------------------+--------------------+-----------\n");

    for (int isa = 0; isa <= AURA_ISA_LOONG_LSX; ++isa) {
        if ((info.isa_mask & (1u << isa)) == 0) continue;
        if (aura_select_isa(isa) != 0) return 1;

        aura_gemm_f32(A.data(), B.data(), C_cur.data(), M, N, K);
        aura_gemv_q4_k(W_q4.data(), q4_x.data(), q4_cur.data(), Q4R, Q4K, 1);
        aura_softmax_f32(sm_in.data(), sm_cur.data(), 64, 4096);

        float max_d = 0.0f;
        for (int i = 0; i < M * N; ++i) max_d = std::fmax(max_d, std::fabs(C_cur[i] - C_ref[i]));
        for (int i = 0; i < Q4R; ++i) max_d = std::fmax(max_d, std::fabs(q4_cur[i] - q4_ref[i]));
        for (size_t i = 0; i < sm_ref.size(); ++i) max_d = std::fmax(max_d, std::fabs(sm_cur[i] - sm_ref[i]));
        if (max_d > 1e-2f) {
            std::printf("FAIL on ISA %s: max_d=%f\n", aura_isa_name(isa), max_d);
            return 1;
        }

        aura_gemm_f32(BA.data(), BB.data(), BC.data(), BM, BN, BK);
        double t0 = now_s();
        for (int it = 0; it < 5; ++it) aura_gemm_f32(BA.data(), BB.data(), BC.data(), BM, BN, BK);
        double dt = (now_s() - t0) / 5.0;
        double gf = (2.0 * BM * BN * BK) / (dt * 1e9);

        aura_gemv_q8_0(qw_q8.data(), qx.data(), qy.data(), QN, QK, 1);
        t0 = now_s();
        for (int it = 0; it < 10; ++it) aura_gemv_q8_0(qw_q8.data(), qx.data(), qy.data(), QN, QK, 1);
        double q8dt = (now_s() - t0) / 10.0;
        double q8gb = (double)qw_q8.size() / (q8dt * 1e9);

        aura_gemv_q4_k(qw_q4.data(), qx.data(), qy.data(), QN, QK, 1);
        t0 = now_s();
        for (int it = 0; it < 10; ++it) aura_gemv_q4_k(qw_q4.data(), qx.data(), qy.data(), QN, QK, 1);
        double q4dt = (now_s() - t0) / 10.0;
        double q4gb = (double)qw_q4.size() / (q4dt * 1e9);

        aura_softmax_f32(sm_in.data(), sm_cur.data(), 64, 4096);
        t0 = now_s();
        for (int it = 0; it < 10; ++it) aura_softmax_f32(sm_in.data(), sm_cur.data(), 64, 4096);
        double smdt = (now_s() - t0) / 10.0;

        std::printf("%-10s | %9.6f | %5.2f ms (%6.1f GF) | %5.3f ms (%4.1f GB/s) | %5.3f ms (%4.1f GB/s) | %6.3f ms\n",
                    aura_isa_name(isa), max_d, dt * 1000.0, gf, q8dt * 1000.0, q8gb, q4dt * 1000.0, q4gb, smdt * 1000.0);
    }
    return 0;
}
