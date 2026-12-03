#include "aura.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct RegisteredBackend {
    aura_npu_backend_t backend;
    void* dl_handle;
};

std::mutex g_npu_mu;
std::vector<RegisteredBackend> g_backends;
int g_active_npu = -1; // -1 = CPU only, >=0 = index into g_backends

void cpu_matmul_int8_dequant(
    int M, int N, int K,
    const int8_t* A, const int8_t* B,
    float scale_a, float scale_b,
    float* out_fp32) {
    const float sc = scale_a * scale_b;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        const int8_t* ar = A + (size_t)i * K;
        float* cr = out_fp32 + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += (int32_t)ar[k] * (int32_t)B[(size_t)k * N + j];
            }
            cr[j] = (float)acc * sc;
        }
    }
}

void cpu_matmul_f32_ref(int M, int N, int K, const float* A, const float* B, float* C) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        const float* ar = A + (size_t)i * K;
        float* cr = C + (size_t)i * N;
        std::memset(cr, 0, (size_t)N * sizeof(float));
        for (int k = 0; k < K; ++k) {
            float a_ik = ar[k];
            const float* br = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) {
                cr[j] += a_ik * br[j];
            }
        }
    }
}

} // anonymous namespace

extern "C" {

AURA_API int aura_npu_register_backend(const aura_npu_backend_t* backend) {
    if (!backend) return -1;
    std::lock_guard<std::mutex> lk(g_npu_mu);
    RegisteredBackend rb;
    rb.backend = *backend;
    rb.dl_handle = nullptr;
    int idx = (int)g_backends.size();
    g_backends.push_back(rb);
    if (g_active_npu < 0) g_active_npu = idx;
    return idx;
}

AURA_API int aura_npu_load_plugin(const char* shared_lib_path) {
    if (!shared_lib_path) return -1;
    void* handle = dlopen(shared_lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) return -2;

    using InitFn = int (*)(aura_npu_backend_t*);
    void* sym = dlsym(handle, "aura_npu_plugin_init");
    if (!sym) {
        dlclose(handle);
        return -3;
    }
    InitFn init_fn = reinterpret_cast<InitFn>(sym);
    aura_npu_backend_t be;
    std::memset(&be, 0, sizeof(be));
    int rc = init_fn(&be);
    if (rc != 0) {
        dlclose(handle);
        return -4;
    }

    std::lock_guard<std::mutex> lk(g_npu_mu);
    RegisteredBackend rb;
    rb.backend = be;
    rb.dl_handle = handle;
    int idx = (int)g_backends.size();
    g_backends.push_back(rb);
    g_active_npu = idx;
    return idx;
}

AURA_API int aura_npu_count(void) {
    std::lock_guard<std::mutex> lk(g_npu_mu);
    return (int)g_backends.size();
}

AURA_API int aura_npu_get_caps(int backend_idx, aura_npu_caps_t* out_caps) {
    if (!out_caps) return -1;
    std::lock_guard<std::mutex> lk(g_npu_mu);
    if (backend_idx < 0 || backend_idx >= (int)g_backends.size()) return -2;
    *out_caps = g_backends[backend_idx].backend.caps;
    return 0;
}

AURA_API int aura_npu_set_active(int backend_idx) {
    std::lock_guard<std::mutex> lk(g_npu_mu);
    if (backend_idx < -1 || backend_idx >= (int)g_backends.size()) return -1;
    g_active_npu = backend_idx;
    return 0;
}

AURA_API int aura_npu_get_active(void) {
    std::lock_guard<std::mutex> lk(g_npu_mu);
    return g_active_npu;
}

AURA_API void aura_npu_unregister_all(void) {
    std::lock_guard<std::mutex> lk(g_npu_mu);
    for (auto& rb : g_backends) {
        if (rb.backend.shutdown) {
            rb.backend.shutdown(rb.backend.user_ctx);
        }
        if (rb.dl_handle) {
            dlclose(rb.dl_handle);
            rb.dl_handle = nullptr;
        }
    }
    g_backends.clear();
    g_active_npu = -1;
}

// ============================================================================
// Device Buffer Management Wrappers (Zero-Copy Fallback if NULL)
// ============================================================================
AURA_API void* aura_npu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    aura_npu_backend_t be;
    bool has_be = false;
    {
        std::lock_guard<std::mutex> lk(g_npu_mu);
        if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
            be = g_backends[g_active_npu].backend;
            has_be = true;
        }
    }
    if (has_be && be.alloc) return be.alloc(be.user_ctx, bytes);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0) return nullptr;
    return ptr;
}

AURA_API void aura_npu_free(void* dev_ptr) {
    if (!dev_ptr) return;
    aura_npu_backend_t be;
    bool has_be = false;
    {
        std::lock_guard<std::mutex> lk(g_npu_mu);
        if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
            be = g_backends[g_active_npu].backend;
            has_be = true;
        }
    }
    if (has_be && be.free_buf) {
        be.free_buf(be.user_ctx, dev_ptr);
        return;
    }
    std::free(dev_ptr);
}

// ============================================================================
// Unified NPU-First Dispatchers with Transparent CPU Fallback
// ============================================================================
AURA_API int aura_npu_dispatch_matmul_f32(
    int M, int N, int K,
    const float* A, const float* B, float* C,
    int prefer_npu,
    int* out_used_npu) {
    if (M <= 0 || N <= 0 || K <= 0 || !A || !B || !C) return -1;
    if (out_used_npu) *out_used_npu = 0;

    if (prefer_npu) {
        aura_npu_backend_t be;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(g_npu_mu);
            if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
                be = g_backends[g_active_npu].backend;
                ok = (be.matmul_f32 != nullptr) && ((be.caps.supported_ops & AURA_NPU_OP_MATMUL_F32) != 0);
            }
        }
        if (ok) {
            int rc = be.matmul_f32(be.user_ctx, M, N, K, A, B, C);
            if (rc == 0) {
                if (out_used_npu) *out_used_npu = 1;
                return 0;
            }
        }
    }
    // Seamless CPU fallback (uses AURA multi-ISA GEMM if available, or parallel tiled loop)
    cpu_matmul_f32_ref(M, N, K, A, B, C);
    return 0;
}

AURA_API int aura_npu_dispatch_matmul_int8(
    int M, int N, int K,
    const int8_t* A, const int8_t* B,
    float scale_a, float scale_b,
    float* out_fp32,
    int prefer_npu,
    int* out_used_npu) {
    if (M <= 0 || N <= 0 || K <= 0 || !A || !B || !out_fp32) return -1;
    if (out_used_npu) *out_used_npu = 0;

    if (prefer_npu) {
        aura_npu_backend_t be;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(g_npu_mu);
            if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
                be = g_backends[g_active_npu].backend;
                ok = (be.matmul_int8 != nullptr) && ((be.caps.supported_ops & AURA_NPU_OP_MATMUL_INT8) != 0);
            }
        }
        if (ok) {
            std::vector<int32_t> i32_out((size_t)M * N, 0);
            int rc = be.matmul_int8(be.user_ctx, M, N, K, A, B, i32_out.data());
            if (rc == 0) {
                float sc = scale_a * scale_b;
                for (size_t i = 0; i < (size_t)M * N; ++i) out_fp32[i] = (float)i32_out[i] * sc;
                if (out_used_npu) *out_used_npu = 1;
                return 0;
            }
        }
    }
    cpu_matmul_int8_dequant(M, N, K, A, B, scale_a, scale_b, out_fp32);
    return 0;
}

AURA_API int aura_npu_dispatch_flash_attn_f32(
    int B, int H, int H_kv, int Sq, int Skv, int D,
    const float* Q, const float* K, const float* V,
    int is_causal, float scale, int tile_size,
    float* O,
    int prefer_npu,
    int* out_used_npu) {
    if (out_used_npu) *out_used_npu = 0;
    if (prefer_npu) {
        aura_npu_backend_t be;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(g_npu_mu);
            if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
                be = g_backends[g_active_npu].backend;
                ok = (be.flash_attn_f32 != nullptr) && ((be.caps.supported_ops & AURA_NPU_OP_FLASH_ATTN) != 0);
            }
        }
        if (ok) {
            float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt((float)D));
            int rc = be.flash_attn_f32(be.user_ctx, B, H, H_kv, Sq, Skv, D, Q, K, V, is_causal, sc, O);
            if (rc == 0) {
                if (out_used_npu) *out_used_npu = 1;
                return 0;
            }
        }
    }
    return aura_llm_flash_attn_f32(B, H, H_kv, Sq, Skv, D, Q, K, V, is_causal, scale, tile_size, O);
}

AURA_API int aura_npu_dispatch_moe_topk_f32(
    int n_tokens, int d_model, int d_inter, int n_experts, int top_k,
    const float* x, const float* router_w,
    const float* w_gate, const float* w_up, const float* w_down,
    float* out_y, int32_t* out_expert_counts,
    int prefer_npu,
    int* out_used_npu) {
    if (out_used_npu) *out_used_npu = 0;
    if (prefer_npu) {
        aura_npu_backend_t be;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(g_npu_mu);
            if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
                be = g_backends[g_active_npu].backend;
                ok = (be.moe_topk_f32 != nullptr) && ((be.caps.supported_ops & AURA_NPU_OP_MOE_DISPATCH) != 0);
            }
        }
        if (ok) {
            int rc = be.moe_topk_f32(be.user_ctx, n_tokens, d_model, d_inter, n_experts, top_k,
                                     x, router_w, w_gate, w_up, w_down, out_y, out_expert_counts);
            if (rc == 0) {
                if (out_used_npu) *out_used_npu = 1;
                return 0;
            }
        }
    }
    return aura_llm_moe_topk_dispatch_f32(n_tokens, d_model, d_inter, n_experts, top_k,
                                          x, router_w, w_gate, w_up, w_down, out_y, out_expert_counts);
}

AURA_API int aura_npu_run_compiled_graph(
    const void* graph_blob, size_t blob_bytes,
    int n_inputs, const void* const* inputs, const size_t* input_bytes,
    int n_outputs, void* const* outputs, const size_t* output_bytes) {
    if (!graph_blob || blob_bytes == 0) return -1;
    aura_npu_backend_t be;
    bool ok = false;
    {
        std::lock_guard<std::mutex> lk(g_npu_mu);
        if (g_active_npu >= 0 && g_active_npu < (int)g_backends.size()) {
            be = g_backends[g_active_npu].backend;
            ok = (be.run_compiled_graph != nullptr) && ((be.caps.supported_ops & AURA_NPU_OP_COMPILED_GRAPH) != 0);
        }
    }
    if (!ok) return -2;
    return be.run_compiled_graph(be.user_ctx, graph_blob, blob_bytes,
                                 n_inputs, inputs, input_bytes,
                                 n_outputs, outputs, output_bytes);
}

} // extern "C"
