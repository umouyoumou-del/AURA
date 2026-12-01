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

static void sdpa_ref(
    const float* Q, const float* K, const float* V, float* O,
    int q_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
    float scale, int is_causal) {
    const int group = n_heads / n_kv_heads;
    std::vector<float> scores(kv_len);
    for (int q = 0; q < q_len; ++q) {
        int max_k = is_causal ? std::min(kv_len, q + 1 + (kv_len - q_len)) : kv_len;
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / group;
            const float* qp = Q + ((size_t)q * n_heads + h) * head_dim;
            float mx = -1e30f;
            for (int k = 0; k < max_k; ++k) {
                const float* kp = K + ((size_t)k * n_kv_heads + kvh) * head_dim;
                float s = 0.0f;
                for (int d = 0; d < head_dim; ++d) s += qp[d] * kp[d];
                s *= scale;
                scores[k] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int k = 0; k < max_k; ++k) { scores[k] = std::exp(scores[k] - mx); sum += scores[k]; }
            float* op = O + ((size_t)q * n_heads + h) * head_dim;
            std::memset(op, 0, (size_t)head_dim * sizeof(float));
            float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
            for (int k = 0; k < max_k; ++k) {
                float w = scores[k] * inv;
                const float* vp = V + ((size_t)k * n_kv_heads + kvh) * head_dim;
                for (int d = 0; d < head_dim; ++d) op[d] += w * vp[d];
            }
        }
    }
}

int main() {
    aura_info_t info{};
    aura_info(&info);
    std::printf("AURA v0.3: arch=%s default_isa=%s logical_cores=%d active_threads=%d mask=0x%x\n",
                info.arch, info.isa_name, info.logical_cores, info.active_threads, info.isa_mask);

    /* 1. FlashAttention / GQA parity check */
    const int QL = 16, KVL = 128, NH = 8, NKVH = 2, HD = 64;
    std::vector<float> Q(QL * NH * HD), K(KVL * NKVH * HD), V(KVL * NKVH * HD);
    std::vector<float> O_ref(QL * NH * HD), O_aura(QL * NH * HD);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin((float)i * 0.07f) * 0.5f;
    for (size_t i = 0; i < K.size(); ++i) K[i] = std::cos((float)i * 0.05f) * 0.5f;
    for (size_t i = 0; i < V.size(); ++i) V[i] = std::sin((float)i * 0.11f) * 0.5f;
    float sc = 1.0f / std::sqrt((float)HD);
    sdpa_ref(Q.data(), K.data(), V.data(), O_ref.data(), QL, KVL, NH, NKVH, HD, sc, 1);
    aura_sdpa_f32(Q.data(), K.data(), V.data(), O_aura.data(), QL, KVL, NH, NKVH, HD, sc, 1);
    float sdpa_err = 0.0f;
    for (size_t i = 0; i < O_ref.size(); ++i) sdpa_err = std::fmax(sdpa_err, std::fabs(O_ref[i] - O_aura[i]));
    std::printf("SDPA GQA FlashAttention (q=%d, kv=%d, H=%d/%d, D=%d, causal): max_err=%.6f (%s)\n",
                QL, KVL, NH, NKVH, HD, sdpa_err, sdpa_err < 1e-4f ? "PASS" : "FAIL");
    if (sdpa_err >= 1e-4f) return 1;

    /* 2. Cross-ISA parity & throughput sweep */
    const int M = 13, N = 259, BK_S = 512;
    std::vector<float> A(M * BK_S), B(N * BK_S), C_ref(M * N), C_cur(M * N);
    for (int i = 0; i < M * BK_S; ++i) A[i] = std::sin((float)i * 0.13f);
    for (int i = 0; i < N * BK_S; ++i) B[i] = std::cos((float)i * 0.07f);

    const int Q4R = 64, Q4K = 512;
    std::vector<uint8_t> W_q4((size_t)Q4R * (Q4K / 256) * 144);
    for (size_t i = 0; i < W_q4.size(); ++i) W_q4[i] = (uint8_t)((i * 37 + 13) & 0xFF);
    for (int r = 0; r < Q4R; ++r) {
        for (int b = 0; b < Q4K / 256; ++b) {
            uint8_t* blk = W_q4.data() + ((size_t)r * (Q4K / 256) + b) * 144;
            uint16_t s16 = 0x2c00;
            std::memcpy(blk, &s16, 2);
            std::memcpy(blk + 2, &s16, 2);
        }
    }
    std::vector<float> q4_x(Q4K, 0.25f), q4_ref(Q4R), q4_cur(Q4R);
    std::vector<float> sm_in(64 * 4096), sm_ref(64 * 4096), sm_cur(64 * 4096);
    for (size_t i = 0; i < sm_in.size(); ++i) sm_in[i] = std::sin((float)i * 0.01f) * 3.0f;

    aura_select_isa(AURA_ISA_SCALAR);
    aura_gemm_f32(A.data(), B.data(), C_ref.data(), M, N, BK_S);
    aura_gemv_q4_k(W_q4.data(), q4_x.data(), q4_ref.data(), Q4R, Q4K, 1);
    aura_softmax_f32(sm_in.data(), sm_ref.data(), 64, 4096);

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
            uint16_t s16 = 0x2c00;
            std::memcpy(blk, &s16, 2);
            std::memcpy(blk + 2, &s16, 2);
        }
    }

    /* SDPA benchmark (decode-like q=1, kv=2048, 32 heads, 8 kv_heads, head_dim=64) */
    const int DQL = 1, DKVL = 2048, DNH = 32, DNKVH = 8, DHD = 64;
    std::vector<float> DQ(DQL * DNH * DHD, 0.1f), DK(DKVL * DNKVH * DHD, 0.1f), DV(DKVL * DNKVH * DHD, 0.1f), DO(DQL * DNH * DHD);

    std::printf("\n%-12s | %-8s | %-18s | %-18s | %-18s | %-9s\n",
                "ISA", "MaxDiff", "GEMM 128x1024x1024", "Q8_0 1x2048x2048", "Q4_K 1x2048x2048", "SDPA 2K");
    std::printf("-------------+----------+--------------------+--------------------+--------------------+----------\n");

    for (int isa = 0; isa <= AURA_ISA_LOONG_LSX; ++isa) {
        if ((info.isa_mask & (1u << isa)) == 0) continue;
        if (aura_select_isa(isa) != 0) return 1;

        aura_gemm_f32(A.data(), B.data(), C_cur.data(), M, N, BK_S);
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

        aura_sdpa_f32(DQ.data(), DK.data(), DV.data(), DO.data(), DQL, DKVL, DNH, DNKVH, DHD, sc, 0);
        t0 = now_s();
        for (int it = 0; it < 10; ++it) aura_sdpa_f32(DQ.data(), DK.data(), DV.data(), DO.data(), DQL, DKVL, DNH, DNKVH, DHD, sc, 0);
        double sddt = (now_s() - t0) / 10.0;

        std::printf("%-12s | %8.6f | %5.2f ms (%6.1f GF) | %5.3f ms (%4.1f GB/s) | %5.3f ms (%4.1f GB/s) | %5.3f ms\n",
                    aura_isa_name(isa), max_d, dt * 1000.0, gf, q8dt * 1000.0, q8gb, q4dt * 1000.0, q4gb, sddt * 1000.0);
    }
    return 0;
}
