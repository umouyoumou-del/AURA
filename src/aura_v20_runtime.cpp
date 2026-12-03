#include "aura.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

// ============================================================================
// 1. 64-Byte Aligned Bump Arena Memory Pool (Zero Runtime Fragmentation)
// ============================================================================
struct aura_arena_s {
    struct Slab {
        uint8_t* ptr;
        size_t cap;
    };
    std::vector<Slab> slabs;
    size_t default_cap;
    size_t cur_slab;
    size_t cur_off;
    size_t used_total;
    size_t peak_total;
};

// ============================================================================
// 2. Zero-Copy mmap SafeTensors Reader Struct
// ============================================================================
struct SafeTensorEntry {
    std::string name;
    int dtype; // AURA_DTYPE_*
    int ndim;
    int64_t shape[8];
    size_t data_begin;
    size_t data_end;
};

struct aura_safetensors_s {
    int fd;
    size_t file_size;
    const uint8_t* map_base;
    const uint8_t* data_base;
    size_t data_region_size;
    std::vector<SafeTensorEntry> entries;
};

// ============================================================================
// 3. Persistent Work-Stealing Thread Pool Struct
// ============================================================================
struct aura_threadpool_s {
    struct Queue {
        std::atomic<int> next_idx{0};
        int end_idx{0};
    };
    int n_threads;
    std::vector<std::thread> workers;
    std::vector<Queue> queues;
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    bool stop{false};
    uint64_t epoch{0};
    std::atomic<int> active_workers{0};
    aura_tp_task_fn cur_fn{nullptr};
    void* cur_ud{nullptr};

    explicit aura_threadpool_s(int nth) : n_threads(std::max(1, nth)), queues((size_t)std::max(1, nth)) {
        for (int tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    void run_range(int tid) {
        // 1. Drain own deque
        while (true) {
            int i = queues[tid].next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= queues[tid].end_idx) break;
            cur_fn(i, tid, cur_ud);
        }
        // 2. Work-steal from sibling queues!
        for (int off = 1; off < n_threads; ++off) {
            int victim = (tid + off) % n_threads;
            while (true) {
                int i = queues[victim].next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= queues[victim].end_idx) break;
                cur_fn(i, tid, cur_ud);
            }
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return stop || epoch > seen_epoch; });
                if (stop) return;
                seen_epoch = epoch;
            }
            run_range(tid);
            if (active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu);
                cv_done.notify_one();
            }
        }
    }
};

namespace {

// ============================================================================
// Explicit AVX-512 / AVX2 Micro-Kernels (Clean Reductions, Zero GCC Warnings)
// ============================================================================
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f,fma")))
float dot_f32_avx512_clean(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    __m256 lo256 = _mm512_castps512_ps256(acc);
    __m256 hi256 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc), 1));
    __m256 sum256 = _mm256_add_ps(lo256, hi256);
    __m128 lo128 = _mm256_castps256_ps128(sum256);
    __m128 hi128 = _mm256_extractf128_ps(sum256, 1);
    __m128 s128 = _mm_add_ps(lo128, hi128);
    s128 = _mm_hadd_ps(s128, s128);
    s128 = _mm_hadd_ps(s128, s128);
    float total = _mm_cvtss_f32(s128);
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

__attribute__((target("avx2,fma")))
float dot_f32_avx2_clean(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float total = _mm_cvtss_f32(s);
    for (; i < n; ++i) total += a[i] * b[i];
    return total;
}

int detect_simd_level() {
    static int lv = -1;
    if (lv < 0) {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) lv = 2;
        else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) lv = 1;
        else lv = 0;
    }
    return lv;
}
#endif

inline float fast_dot_f32(const float* a, const float* b, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    int lv = detect_simd_level();
    if (lv == 2 && n >= 16) return dot_f32_avx512_clean(a, b, n);
    if (lv >= 1 && n >= 8)  return dot_f32_avx2_clean(a, b, n);
#endif
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void fast_rmsnorm_f32(const float* x, const float* w, int d, float eps, float* out) {
    float sq = fast_dot_f32(x, x, d);
    float inv = 1.0f / std::sqrt(sq / (float)d + eps);
    for (int i = 0; i < d; ++i) out[i] = x[i] * inv * w[i];
}

// ============================================================================
// Native C-Level init.ae Bridge (Auto-Discovers libaura_ctrl.so)
// ============================================================================
struct NativeCtrlBridge {
    void* handle{nullptr};
    const char* (*version_fn)(void){nullptr};
    int (*flash_tile_fn)(int, int){nullptr};
    int (*arena_mb_fn)(int, int, int){nullptr};
};

NativeCtrlBridge& get_native_ctrl() {
    static NativeCtrlBridge br;
    static std::once_flag once;
    std::call_once(once, []() {
        std::vector<std::string> candidates;
        if (const char* env_p = std::getenv("AURA_CTRL_PATH")) {
            candidates.emplace_back(env_p);
        }
        Dl_info info;
        if (dladdr(reinterpret_cast<void*>(&aura_arena_create), &info) && info.dli_fname) {
            std::string p(info.dli_fname);
            size_t sl = p.find_last_of('/');
            if (sl != std::string::npos) {
                candidates.push_back(p.substr(0, sl + 1) + "libaura_ctrl.so");
            }
        }
        candidates.emplace_back("./libaura_ctrl.so");
        for (const auto& c : candidates) {
            void* h = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h) {
                br.handle = h;
                br.version_fn = reinterpret_cast<const char* (*)(void)>(dlsym(h, "aura_ctrl_version"));
                br.flash_tile_fn = reinterpret_cast<int (*)(int, int)>(dlsym(h, "aura_ctrl_llm_flash_tile_size"));
                br.arena_mb_fn = reinterpret_cast<int (*)(int, int, int)>(dlsym(h, "aura_ctrl_rt_arena_mb"));
                break;
            }
        }
    });
    return br;
}

// ============================================================================
// IEEE-754 FP16 / BF16 -> FP32 Helpers & Minimal SafeTensors JSON Parser
// ============================================================================
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    uint32_t exp  = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFU;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct JsonCursor {
    const char* s;
    size_t len;
    size_t p{0};

    void skip_ws() {
        while (p < len && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) p++;
    }
    bool consume(char c) {
        skip_ws();
        if (p < len && s[p] == c) { p++; return true; }
        return false;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= len || s[p] != '"') return false;
        p++;
        out.clear();
        while (p < len) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\' && p < len) c = s[p++];
            out.push_back(c);
        }
        return false;
    }
    bool parse_int64(int64_t& out) {
        skip_ws();
        if (p >= len) return false;
        char* endp = nullptr;
        out = std::strtoll(s + p, &endp, 10);
        if (endp == s + p) return false;
        p = (size_t)(endp - s);
        return true;
    }
    bool skip_value() {
        skip_ws();
        if (p >= len) return false;
        if (s[p] == '"') { std::string tmp; return parse_string(tmp); }
        if (s[p] == '{') {
            p++;
            if (consume('}')) return true;
            while (p < len) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        if (s[p] == '[') {
            p++;
            if (consume(']')) return true;
            while (p < len) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
            return false;
        }
        while (p < len && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' && s[p] != '\n' && s[p] != '\r') p++;
        return true;
    }
};

int dtype_from_str(const std::string& dt) {
    if (dt == "F32")  return AURA_DTYPE_F32;
    if (dt == "F16")  return AURA_DTYPE_F16;
    if (dt == "BF16") return AURA_DTYPE_BF16;
    if (dt == "I8")   return AURA_DTYPE_I8;
    if (dt == "I32")  return AURA_DTYPE_I32;
    if (dt == "I64")  return AURA_DTYPE_I64;
    return -1;
}

bool parse_safetensors_header(const char* json, size_t len, std::vector<SafeTensorEntry>& entries) {
    JsonCursor cur{json, len, 0};
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    while (cur.p < cur.len) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        if (key == "__metadata__") {
            if (!cur.skip_value()) return false;
        } else {
            if (!cur.consume('{')) return false;
            SafeTensorEntry e;
            e.name = key;
            e.dtype = AURA_DTYPE_F32;
            e.ndim = 0;
            std::memset(e.shape, 0, sizeof(e.shape));
            e.data_begin = 0;
            e.data_end = 0;
            if (!cur.consume('}')) {
                while (cur.p < cur.len) {
                    std::string fk;
                    if (!cur.parse_string(fk) || !cur.consume(':')) return false;
                    if (fk == "dtype") {
                        std::string dv;
                        if (!cur.parse_string(dv)) return false;
                        e.dtype = dtype_from_str(dv);
                    } else if (fk == "shape") {
                        if (!cur.consume('[')) return false;
                        if (!cur.consume(']')) {
                            while (cur.p < cur.len) {
                                int64_t dim = 0;
                                if (!cur.parse_int64(dim)) return false;
                                if (e.ndim < 8) e.shape[e.ndim++] = dim;
                                if (cur.consume(']')) break;
                                if (!cur.consume(',')) return false;
                            }
                        }
                    } else if (fk == "data_offsets") {
                        int64_t b0 = 0, b1 = 0;
                        if (!cur.consume('[') || !cur.parse_int64(b0) || !cur.consume(',') || !cur.parse_int64(b1) || !cur.consume(']')) return false;
                        e.data_begin = (size_t)b0;
                        e.data_end = (size_t)b1;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    if (cur.consume('}')) break;
                    if (!cur.consume(',')) return false;
                }
            }
            entries.push_back(e);
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
    return false;
}

} // anonymous namespace

extern "C" {

// ============================================================================
// Pillar 1A: 64-Byte Aligned Arena Allocator C99 API
// ============================================================================
AURA_API aura_arena_t* aura_arena_create(size_t initial_capacity_bytes) {
    if (initial_capacity_bytes < 4096) initial_capacity_bytes = 64 * 1024;
    size_t cap = (initial_capacity_bytes + 63ULL) & ~63ULL;
    void* mem = nullptr;
    if (posix_memalign(&mem, 64, cap) != 0) return nullptr;
    auto* a = new aura_arena_s();
    a->slabs.push_back({static_cast<uint8_t*>(mem), cap});
    a->default_cap = cap;
    a->cur_slab = 0;
    a->cur_off = 0;
    a->used_total = 0;
    a->peak_total = 0;
    return a;
}

AURA_API void* aura_arena_alloc(aura_arena_t* arena, size_t bytes) {
    if (!arena || bytes == 0) return nullptr;
    size_t aligned = (bytes + 63ULL) & ~63ULL;
    while (arena->cur_slab < arena->slabs.size()) {
        auto& sl = arena->slabs[arena->cur_slab];
        if (arena->cur_off + aligned <= sl.cap) {
            void* out = sl.ptr + arena->cur_off;
            arena->cur_off += aligned;
            arena->used_total += aligned;
            if (arena->used_total > arena->peak_total) arena->peak_total = arena->used_total;
            return out;
        }
        arena->cur_slab++;
        arena->cur_off = 0;
    }
    size_t new_cap = std::max(arena->default_cap, aligned);
    void* mem = nullptr;
    if (posix_memalign(&mem, 64, new_cap) != 0) return nullptr;
    arena->slabs.push_back({static_cast<uint8_t*>(mem), new_cap});
    arena->cur_slab = arena->slabs.size() - 1;
    arena->cur_off = aligned;
    arena->used_total += aligned;
    if (arena->used_total > arena->peak_total) arena->peak_total = arena->used_total;
    return mem;
}

AURA_API void aura_arena_reset(aura_arena_t* arena) {
    if (!arena) return;
    arena->cur_slab = 0;
    arena->cur_off = 0;
    arena->used_total = 0;
}

AURA_API size_t aura_arena_used_bytes(const aura_arena_t* arena) {
    return arena ? arena->used_total : 0;
}

AURA_API size_t aura_arena_peak_bytes(const aura_arena_t* arena) {
    return arena ? arena->peak_total : 0;
}

AURA_API void aura_arena_destroy(aura_arena_t* arena) {
    if (!arena) return;
    for (auto& sl : arena->slabs) std::free(sl.ptr);
    delete arena;
}

// ============================================================================
// Pillar 1B: Native C-Level init.ae Control-Plane Bridge API
// ============================================================================
AURA_API int aura_native_ctrl_available(void) {
    auto& br = get_native_ctrl();
    return (br.handle != nullptr && br.version_fn != nullptr) ? 1 : 0;
}

AURA_API const char* aura_native_ctrl_version(void) {
    auto& br = get_native_ctrl();
    if (br.version_fn) return br.version_fn();
    return "unavailable";
}

AURA_API int aura_native_ctrl_arena_mb(int max_seq_len, int d_model, int n_experts) {
    auto& br = get_native_ctrl();
    if (br.arena_mb_fn) return br.arena_mb_fn(max_seq_len, d_model, n_experts);
    return 16;
}

// ============================================================================
// Pillar 1C: Fused Zero-Malloc Transformer / MoE Decoder Layer (AVX-512 + KV-Cache)
// ============================================================================
AURA_API int aura_llm_layer_forward_f32(
    aura_arena_t* arena,
    int seq_len, int pos_offset, int max_seq_len,
    int d_model, int n_heads, int n_kv_heads, int head_dim, int d_inter,
    int n_experts, int top_k,
    float rms_eps, float rope_theta,
    const float* x_in,
    const float* w_rms_attn,
    const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    const float* w_rms_ffn,
    const float* router_w,
    const float* w_gate, const float* w_up, const float* w_down,
    float* k_cache, float* v_cache,
    float* out_x) {
    if (!arena || seq_len <= 0 || pos_offset < 0 || pos_offset + seq_len > max_seq_len) return -1;
    if (d_model <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 || head_dim <= 0) return -1;
    if (!x_in || !w_rms_attn || !w_q || !w_k || !w_v || !w_o || !w_rms_ffn || !w_gate || !w_up || !w_down || !k_cache || !v_cache || !out_x) return -1;

    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int total_kv = pos_offset + seq_len;

    // Allocate all intermediate activations from Arena (0 malloc/free!)
    float* xn     = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * d_model * sizeof(float)));
    float* q_buf  = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * q_dim * sizeof(float)));
    float* k_new  = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * kv_dim * sizeof(float)));
    float* v_new  = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * kv_dim * sizeof(float)));
    float* q_head = static_cast<float*>(aura_arena_alloc(arena, (size_t)n_heads * seq_len * head_dim * sizeof(float)));
    float* o_head = static_cast<float*>(aura_arena_alloc(arena, (size_t)n_heads * seq_len * head_dim * sizeof(float)));
    float* h1     = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * d_model * sizeof(float)));
    float* h1n    = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * d_model * sizeof(float)));
    float* ffn_o  = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * d_model * sizeof(float)));
    if (!xn || !q_buf || !k_new || !v_new || !q_head || !o_head || !h1 || !h1n || !ffn_o) return -2;

    // 1. Pre-Attention RMSNorm + QKV Linear Projections (AVX-512 fast_dot_f32)
    for (int t = 0; t < seq_len; ++t) {
        fast_rmsnorm_f32(x_in + (size_t)t * d_model, w_rms_attn, d_model, rms_eps, xn + (size_t)t * d_model);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < seq_len * q_dim; ++r) {
        int t = r / q_dim, o = r % q_dim;
        q_buf[r] = fast_dot_f32(xn + (size_t)t * d_model, w_q + (size_t)o * d_model, d_model);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < seq_len * kv_dim; ++r) {
        int t = r / kv_dim, o = r % kv_dim;
        const float* xnt = xn + (size_t)t * d_model;
        k_new[r] = fast_dot_f32(xnt, w_k + (size_t)o * d_model, d_model);
        v_new[r] = fast_dot_f32(xnt, w_v + (size_t)o * d_model, d_model);
    }

    // 2. Apply RoPE to Q [1, seq_len, n_heads, head_dim] and K_new [1, seq_len, n_kv_heads, head_dim]
    aura_llm_rope_apply_f32(1, seq_len, n_heads, head_dim, pos_offset, rope_theta, 1.0f, q_buf);
    aura_llm_rope_apply_f32(1, seq_len, n_kv_heads, head_dim, pos_offset, rope_theta, 1.0f, k_new);

    // 3. Transpose Q -> [1, n_heads, seq_len, head_dim] and append K_new/V_new into [1, n_kv_heads, max_seq_len, head_dim]
    for (int t = 0; t < seq_len; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            std::memcpy(q_head + ((size_t)h * seq_len + t) * head_dim,
                        q_buf + ((size_t)t * n_heads + h) * head_dim,
                        (size_t)head_dim * sizeof(float));
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            std::memcpy(k_cache + ((size_t)h * max_seq_len + (pos_offset + t)) * head_dim,
                        k_new + ((size_t)t * n_kv_heads + h) * head_dim,
                        (size_t)head_dim * sizeof(float));
            std::memcpy(v_cache + ((size_t)h * max_seq_len + (pos_offset + t)) * head_dim,
                        v_new + ((size_t)t * n_kv_heads + h) * head_dim,
                        (size_t)head_dim * sizeof(float));
        }
    }

    // Pack contiguous [1, n_kv_heads, total_kv, head_dim] view from Arena if total_kv < max_seq_len
    float* k_view = k_cache;
    float* v_view = v_cache;
    if (total_kv < max_seq_len) {
        k_view = static_cast<float*>(aura_arena_alloc(arena, (size_t)n_kv_heads * total_kv * head_dim * sizeof(float)));
        v_view = static_cast<float*>(aura_arena_alloc(arena, (size_t)n_kv_heads * total_kv * head_dim * sizeof(float)));
        for (int h = 0; h < n_kv_heads; ++h) {
            std::memcpy(k_view + (size_t)h * total_kv * head_dim,
                        k_cache + (size_t)h * max_seq_len * head_dim,
                        (size_t)total_kv * head_dim * sizeof(float));
            std::memcpy(v_view + (size_t)h * total_kv * head_dim,
                        v_cache + (size_t)h * max_seq_len * head_dim,
                        (size_t)total_kv * head_dim * sizeof(float));
        }
    }

    // 4. Native C-level init.ae tile-size selection + Causal GQA Attention
    auto& br = get_native_ctrl();
    int tile_sz = br.flash_tile_fn ? br.flash_tile_fn(total_kv, head_dim) : 32;

    if (pos_offset == 0) {
        aura_llm_flash_attn_f32(1, n_heads, n_kv_heads, seq_len, total_kv, head_dim,
                                q_head, k_view, v_view, 1, 0.0f, tile_sz, o_head);
    } else {
        // Offset causal mask: query token t attends to kv positions [0 .. pos_offset + t]
        int gqa = n_heads / n_kv_heads;
        float sc = 1.0f / std::sqrt((float)head_dim);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int h = 0; h < n_heads; ++h) {
            int hk = h / gqa;
            for (int t = 0; t < seq_len; ++t) {
                int kv_lim = pos_offset + t + 1;
                const float* qr = q_head + ((size_t)h * seq_len + t) * head_dim;
                float* orow = o_head + ((size_t)h * seq_len + t) * head_dim;
                float m_i = -std::numeric_limits<float>::infinity();
                float l_i = 0.0f;
                std::vector<float> acc(head_dim, 0.0f);
                for (int kp = 0; kp < kv_lim; ++kp) {
                    const float* kr = k_view + ((size_t)hk * total_kv + kp) * head_dim;
                    const float* vr = v_view + ((size_t)hk * total_kv + kp) * head_dim;
                    float s = fast_dot_f32(qr, kr, head_dim) * sc;
                    float m_new = std::max(m_i, s);
                    float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
                    float p = std::exp(s - m_new);
                    l_i = l_i * alpha + p;
                    for (int d = 0; d < head_dim; ++d) acc[d] = acc[d] * alpha + p * vr[d];
                    m_i = m_new;
                }
                float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                for (int d = 0; d < head_dim; ++d) orow[d] = acc[d] * inv_l;
            }
        }
    }

    // Transpose o_head [n_heads, seq_len, head_dim] -> q_buf [seq_len, q_dim], then Output Proj + Residual 1
    for (int t = 0; t < seq_len; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            std::memcpy(q_buf + ((size_t)t * n_heads + h) * head_dim,
                        o_head + ((size_t)h * seq_len + t) * head_dim,
                        (size_t)head_dim * sizeof(float));
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < seq_len * d_model; ++r) {
        int t = r / d_model, d = r % d_model;
        h1[r] = x_in[r] + fast_dot_f32(q_buf + (size_t)t * q_dim, w_o + (size_t)d * q_dim, q_dim);
    }

    // 5. Post-Attention RMSNorm + SwiGLU / Top-K MoE FFN + Residual 2
    for (int t = 0; t < seq_len; ++t) {
        fast_rmsnorm_f32(h1 + (size_t)t * d_model, w_rms_ffn, d_model, rms_eps, h1n + (size_t)t * d_model);
    }

    if (n_experts > 1 && router_w != nullptr) {
        aura_llm_moe_topk_dispatch_f32(seq_len, d_model, d_inter, n_experts, top_k,
                                       h1n, router_w, w_gate, w_up, w_down, ffn_o, nullptr);
    } else {
        float* inter = static_cast<float*>(aura_arena_alloc(arena, (size_t)seq_len * d_inter * sizeof(float)));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int r = 0; r < seq_len * d_inter; ++r) {
            int t = r / d_inter, i = r % d_inter;
            const float* xt = h1n + (size_t)t * d_model;
            float g = fast_dot_f32(xt, w_gate + (size_t)i * d_model, d_model);
            float u = fast_dot_f32(xt, w_up   + (size_t)i * d_model, d_model);
            inter[r] = (g / (1.0f + std::exp(-g))) * u;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int r = 0; r < seq_len * d_model; ++r) {
            int t = r / d_model, d = r % d_model;
            ffn_o[r] = fast_dot_f32(inter + (size_t)t * d_inter, w_down + (size_t)d * d_inter, d_inter);
        }
    }

    for (int i = 0; i < seq_len * d_model; ++i) out_x[i] = h1[i] + ffn_o[i];
    return 0;
}

// ============================================================================
// Pillar 2A: Zero-Copy mmap SafeTensors Reader & Writer
// ============================================================================
AURA_API aura_safetensors_t* aura_safetensors_open(const char* filepath) {
    if (!filepath) return nullptr;
    int fd = ::open(filepath, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        return nullptr;
    }
    size_t fsz = (size_t)st.st_size;
    void* map = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        return nullptr;
    }
    const auto* base = static_cast<const uint8_t*>(map);
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= ((uint64_t)base[i]) << (8 * i);
    if (8ULL + hdr_len > fsz) {
        ::munmap(map, fsz);
        ::close(fd);
        return nullptr;
    }

    auto* obj = new aura_safetensors_s();
    obj->fd = fd;
    obj->file_size = fsz;
    obj->map_base = base;
    obj->data_base = base + 8 + hdr_len;
    obj->data_region_size = fsz - 8 - (size_t)hdr_len;

    if (!parse_safetensors_header(reinterpret_cast<const char*>(base + 8), (size_t)hdr_len, obj->entries)) {
        ::munmap(map, fsz);
        ::close(fd);
        delete obj;
        return nullptr;
    }
    return obj;
}

AURA_API int aura_safetensors_num_tensors(const aura_safetensors_t* st) {
    return st ? (int)st->entries.size() : 0;
}

AURA_API int aura_safetensors_find(
    const aura_safetensors_t* st,
    const char* name,
    const void** out_data_ptr,
    int* out_dtype,
    int* out_ndim,
    int64_t out_shape[8],
    size_t* out_nbytes) {
    if (!st || !name) return -1;
    for (const auto& e : st->entries) {
        if (e.name == name) {
            if (e.data_end > st->data_region_size || e.data_begin > e.data_end) return -2;
            if (out_data_ptr) *out_data_ptr = st->data_base + e.data_begin;
            if (out_dtype) *out_dtype = e.dtype;
            if (out_ndim) *out_ndim = e.ndim;
            if (out_shape) std::memcpy(out_shape, e.shape, 8 * sizeof(int64_t));
            if (out_nbytes) *out_nbytes = e.data_end - e.data_begin;
            return 0;
        }
    }
    return -3;
}

AURA_API int aura_safetensors_load_f32(
    const aura_safetensors_t* st,
    const char* name,
    float* out_f32,
    size_t max_elems) {
    const void* ptr = nullptr;
    int dtype = -1, ndim = 0;
    int64_t shape[8] = {0};
    size_t nbytes = 0;
    int rc = aura_safetensors_find(st, name, &ptr, &dtype, &ndim, shape, &nbytes);
    if (rc != 0) return rc;
    size_t elems = 1;
    for (int i = 0; i < ndim; ++i) elems *= (size_t)shape[i];
    if (elems > max_elems || !out_f32) return -4;

    if (dtype == AURA_DTYPE_F32) {
        std::memcpy(out_f32, ptr, elems * sizeof(float));
    } else if (dtype == AURA_DTYPE_F16) {
        const auto* src = static_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < elems; ++i) out_f32[i] = fp16_to_fp32(src[i]);
    } else if (dtype == AURA_DTYPE_BF16) {
        const auto* src = static_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < elems; ++i) out_f32[i] = bf16_to_fp32(src[i]);
    } else {
        return -5;
    }
    return 0;
}

AURA_API void aura_safetensors_close(aura_safetensors_t* st) {
    if (!st) return;
    if (st->map_base) ::munmap(const_cast<uint8_t*>(st->map_base), st->file_size);
    if (st->fd >= 0) ::close(st->fd);
    delete st;
}

// ============================================================================
// Pillar 2B: Byte-Level Merge-Table BPE Tokenizer
// ============================================================================
AURA_API int aura_bpe_encode(
    const uint8_t* text, int text_len,
    int n_merges,
    const int32_t* merge_left,
    const int32_t* merge_right,
    const int32_t* merge_out,
    int max_tokens,
    int32_t* out_tokens,
    int* out_n_tokens) {
    if (text_len < 0 || (text_len > 0 && !text) || !out_tokens || !out_n_tokens) return -1;
    std::vector<int32_t> ids(text_len);
    for (int i = 0; i < text_len; ++i) ids[i] = (int32_t)text[i];

    while ((int)ids.size() >= 2 && n_merges > 0 && merge_left && merge_right && merge_out) {
        int best_rank = std::numeric_limits<int>::max();
        int best_pos = -1;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            int32_t l = ids[i], r = ids[i + 1];
            for (int m = 0; m < std::min(n_merges, best_rank); ++m) {
                if (merge_left[m] == l && merge_right[m] == r) {
                    best_rank = m;
                    best_pos = (int)i;
                    break;
                }
            }
        }
        if (best_pos < 0) break;
        int32_t ml = merge_left[best_rank], mr = merge_right[best_rank], mo = merge_out[best_rank];
        std::vector<int32_t> next_ids;
        next_ids.reserve(ids.size());
        for (size_t i = 0; i < ids.size();) {
            if (i + 1 < ids.size() && ids[i] == ml && ids[i + 1] == mr) {
                next_ids.push_back(mo);
                i += 2;
            } else {
                next_ids.push_back(ids[i]);
                i += 1;
            }
        }
        ids.swap(next_ids);
    }

    int n_out = std::min((int)ids.size(), max_tokens);
    if (n_out > 0) std::memcpy(out_tokens, ids.data(), (size_t)n_out * sizeof(int32_t));
    *out_n_tokens = n_out;
    return 0;
}

AURA_API int aura_bpe_decode(
    const int32_t* tokens, int n_tokens,
    int n_merges,
    const int32_t* merge_left,
    const int32_t* merge_right,
    const int32_t* merge_out,
    int max_bytes,
    uint8_t* out_bytes,
    int* out_len) {
    if (n_tokens < 0 || (n_tokens > 0 && !tokens) || !out_bytes || !out_len) return -1;
    std::vector<int32_t> seq(tokens, tokens + n_tokens);
    // Expand merged IDs in reverse rank order down to byte tokens 0..255
    for (int m = n_merges - 1; m >= 0; --m) {
        int32_t target = merge_out[m];
        bool any = false;
        for (int32_t v : seq) if (v == target) { any = true; break; }
        if (!any) continue;
        std::vector<int32_t> expanded;
        expanded.reserve(seq.size() * 2);
        for (int32_t v : seq) {
            if (v == target) {
                expanded.push_back(merge_left[m]);
                expanded.push_back(merge_right[m]);
            } else {
                expanded.push_back(v);
            }
        }
        seq.swap(expanded);
    }
    int nb = std::min((int)seq.size(), max_bytes);
    for (int i = 0; i < nb; ++i) out_bytes[i] = (uint8_t)(seq[i] & 0xFF);
    *out_len = nb;
    return 0;
}

// ============================================================================
// Pillar 3: Zero-SDK Dynamic CUDA Driver API Probe (dlopen("libcuda.so.1"))
// ============================================================================
AURA_API int aura_gpu_probe_cuda(
    int* out_device_count,
    char* out_first_name,
    int max_name_len,
    uint64_t* out_vram_bytes) {
    if (out_device_count) *out_device_count = 0;
    if (out_first_name && max_name_len > 0) out_first_name[0] = '\0';
    if (out_vram_bytes) *out_vram_bytes = 0;

    const char* libs[] = {"libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "libcuda.dylib"};
    void* h = nullptr;
    for (const char* name : libs) {
        h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        if (h) break;
    }
    if (!h) return 0; // Cleanly report 0 CUDA devices on CPU/NPU-only hosts

    using CuInitFn = int (*)(unsigned int);
    using CuDevCountFn = int (*)(int*);
    using CuDevGetFn = int (*)(int*, int);
    using CuDevNameFn = int (*)(char*, int, int);
    using CuDevMemFn = int (*)(size_t*, int);

    auto cu_init = reinterpret_cast<CuInitFn>(dlsym(h, "cuInit"));
    auto cu_cnt  = reinterpret_cast<CuDevCountFn>(dlsym(h, "cuDeviceGetCount"));
    auto cu_get  = reinterpret_cast<CuDevGetFn>(dlsym(h, "cuDeviceGet"));
    auto cu_name = reinterpret_cast<CuDevNameFn>(dlsym(h, "cuDeviceGetName"));
    auto cu_mem  = reinterpret_cast<CuDevMemFn>(dlsym(h, "cuDeviceTotalMem_v2"));

    int cnt = 0;
    if (cu_init && cu_cnt && cu_init(0) == 0 && cu_cnt(&cnt) == 0 && cnt > 0) {
        if (out_device_count) *out_device_count = cnt;
        int dev = 0;
        if (cu_get && cu_get(&dev, 0) == 0) {
            if (cu_name && out_first_name && max_name_len > 0) cu_name(out_first_name, max_name_len, dev);
            size_t mem = 0;
            if (cu_mem && cu_mem(&mem, dev) == 0 && out_vram_bytes) *out_vram_bytes = (uint64_t)mem;
        }
    }
    dlclose(h);
    return 0;
}

// ============================================================================
// Pillar 4A: Lock-Free Work-Stealing Thread Pool C99 API
// ============================================================================
AURA_API aura_threadpool_t* aura_tp_create(int n_threads) {
    if (n_threads <= 0) {
        int hc = (int)std::thread::hardware_concurrency();
        n_threads = (hc > 0) ? hc : 2;
    }
    return new aura_threadpool_s(n_threads);
}

AURA_API int aura_tp_parallel_for(
    aura_threadpool_t* pool,
    int n_tasks,
    aura_tp_task_fn fn,
    void* user_data) {
    if (!fn || n_tasks < 0) return -1;
    if (n_tasks == 0) return 0;
    if (!pool || pool->n_threads <= 1 || n_tasks == 1) {
        for (int i = 0; i < n_tasks; ++i) fn(i, 0, user_data);
        return 0;
    }

    int nth = pool->n_threads;
    int base = n_tasks / nth;
    int rem  = n_tasks % nth;
    int cur = 0;
    for (int t = 0; t < nth; ++t) {
        int cnt = base + (t < rem ? 1 : 0);
        pool->queues[t].next_idx.store(cur, std::memory_order_relaxed);
        pool->queues[t].end_idx = cur + cnt;
        cur += cnt;
    }

    {
        std::lock_guard<std::mutex> lk(pool->mu);
        pool->cur_fn = fn;
        pool->cur_ud = user_data;
        pool->active_workers.store(nth, std::memory_order_release);
        pool->epoch++;
    }
    pool->cv_start.notify_all();

    std::unique_lock<std::mutex> lk(pool->mu);
    pool->cv_done.wait(lk, [&]() { return pool->active_workers.load(std::memory_order_acquire) == 0; });
    return 0;
}

AURA_API void aura_tp_destroy(aura_threadpool_t* pool) {
    if (!pool) return;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        pool->stop = true;
    }
    pool->cv_start.notify_all();
    for (auto& w : pool->workers) {
        if (w.joinable()) w.join();
    }
    delete pool;
}

// ============================================================================
// Pillar 4B: Ring-AllReduce & MoE Expert Parallel (EP) All-to-All Primitives
// ============================================================================
AURA_API int aura_comm_ring_allreduce_f32(
    int n_ranks,
    int count,
    float* const* rank_buffers,
    int op) {
    if (n_ranks <= 0 || count < 0 || (count > 0 && !rank_buffers)) return -1;
    if (n_ranks == 1 || count == 0) return 0;

    // Partition elements into R ring chunks for genuine (R-1) Scatter-Reduce + (R-1) AllGather
    std::vector<int> c_off(n_ranks + 1, 0);
    int base = count / n_ranks, rem = count % n_ranks;
    for (int r = 0; r < n_ranks; ++r) c_off[r + 1] = c_off[r] + base + (r < rem ? 1 : 0);

    // Phase 1: Ring Scatter-Reduce (R - 1 steps)
    std::vector<std::vector<float>> stage(n_ranks);
    for (int step = 0; step < n_ranks - 1; ++step) {
        for (int r = 0; r < n_ranks; ++r) {
            int send_chunk = (r - step + n_ranks) % n_ranks;
            int beg = c_off[send_chunk], len = c_off[send_chunk + 1] - beg;
            stage[r].assign(rank_buffers[r] + beg, rank_buffers[r] + beg + len);
        }
        for (int r = 0; r < n_ranks; ++r) {
            int prev = (r - 1 + n_ranks) % n_ranks;
            int recv_chunk = (r - step - 1 + 2 * n_ranks) % n_ranks;
            int beg = c_off[recv_chunk], len = c_off[recv_chunk + 1] - beg;
            float* dst = rank_buffers[r] + beg;
            const auto& src = stage[prev];
            if (op == 2) { // MAX
                for (int i = 0; i < len; ++i) dst[i] = std::max(dst[i], src[i]);
            } else {       // SUM / AVG
                for (int i = 0; i < len; ++i) dst[i] += src[i];
            }
        }
    }

    if (op == 1) { // AVG scaling on reduced chunks before AllGather
        float inv_r = 1.0f / (float)n_ranks;
        for (int r = 0; r < n_ranks; ++r) {
            int owned = (r + 1) % n_ranks;
            for (int i = c_off[owned]; i < c_off[owned + 1]; ++i) rank_buffers[r][i] *= inv_r;
        }
    }

    // Phase 2: Ring AllGather (R - 1 steps)
    for (int step = 0; step < n_ranks - 1; ++step) {
        for (int r = 0; r < n_ranks; ++r) {
            int send_chunk = (r + 1 - step + n_ranks) % n_ranks;
            int beg = c_off[send_chunk], len = c_off[send_chunk + 1] - beg;
            stage[r].assign(rank_buffers[r] + beg, rank_buffers[r] + beg + len);
        }
        for (int r = 0; r < n_ranks; ++r) {
            int prev = (r - 1 + n_ranks) % n_ranks;
            int recv_chunk = (r - step + n_ranks) % n_ranks;
            int beg = c_off[recv_chunk], len = c_off[recv_chunk + 1] - beg;
            if (len > 0) std::memcpy(rank_buffers[r] + beg, stage[prev].data(), (size_t)len * sizeof(float));
        }
    }
    return 0;
}

AURA_API int aura_comm_moe_alltoall_f32(
    int n_ranks,
    int d_model,
    const int32_t* send_counts,
    const float* const* send_bufs,
    int32_t* out_recv_counts,
    float* const* out_recv_bufs) {
    if (n_ranks <= 0 || d_model <= 0 || !send_counts || !send_bufs || !out_recv_counts || !out_recv_bufs) return -1;

    // Transpose count matrix: recv_counts[dst, src] = send_counts[src, dst]
    for (int src = 0; src < n_ranks; ++src) {
        for (int dst = 0; dst < n_ranks; ++dst) {
            out_recv_counts[(size_t)dst * n_ranks + src] = send_counts[(size_t)src * n_ranks + dst];
        }
    }

    std::vector<int> send_disp((size_t)n_ranks * n_ranks, 0);
    std::vector<int> recv_disp((size_t)n_ranks * n_ranks, 0);
    for (int r = 0; r < n_ranks; ++r) {
        for (int k = 1; k < n_ranks; ++k) {
            send_disp[(size_t)r * n_ranks + k] = send_disp[(size_t)r * n_ranks + (k - 1)] + send_counts[(size_t)r * n_ranks + (k - 1)];
            recv_disp[(size_t)r * n_ranks + k] = recv_disp[(size_t)r * n_ranks + (k - 1)] + out_recv_counts[(size_t)r * n_ranks + (k - 1)];
        }
    }

    for (int src = 0; src < n_ranks; ++src) {
        for (int dst = 0; dst < n_ranks; ++dst) {
            int n_tok = send_counts[(size_t)src * n_ranks + dst];
            if (n_tok <= 0) continue;
            int s_off = send_disp[(size_t)src * n_ranks + dst];
            int r_off = recv_disp[(size_t)dst * n_ranks + src];
            std::memcpy(out_recv_bufs[dst] + (size_t)r_off * d_model,
                        send_bufs[src] + (size_t)s_off * d_model,
                        (size_t)n_tok * d_model * sizeof(float));
        }
    }
    return 0;
}

} // extern "C"
