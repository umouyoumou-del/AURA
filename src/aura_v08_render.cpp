/*
 * AURA v0.8 Physically-Based Rendering Kernels (OptiX-style Path Tracing, Denoising, Volume)
 *
 * 1. aura_rt_pathtrace_bvh   : SAH-binned BVH + Monte Carlo PBR Path Tracer
 *                              (Lambertian, GGX Metal, Dielectric Glass, Russian Roulette, G-Buffer AOVs)
 * 2. aura_rt_denoise_atrous  : OptiX/SVGF-style Edge-Stopping A-Trous Wavelet Denoiser
 *                              (Albedo demod/remod, Normal/Depth/Luminance edge weights)
 * 3. aura_rt_volume_render   : 3D Heterogeneous Volume Renderer
 *                              (mode=0: Beer-Lambert Ray-Marching + Shadow Rays;
 *                               mode=1: Unbiased Woodcock Delta Tracking + Henyey-Greenstein Multi-Scattering)
 *
 * Zero external dependencies, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kInvPi = 1.0f / kPi;
static constexpr float kInf = 1e30f;

static inline int get_nthreads() {
    aura_info_t info;
    aura_info(&info);
    return info.active_threads > 0 ? info.active_threads : 1;
}

struct Vec3 {
    float x, y, z;
    inline Vec3() : x(0), y(0), z(0) {}
    inline Vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    inline Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    inline Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    inline Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    inline Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    inline Vec3 operator/(float s) const { float inv = 1.0f / s; return {x * inv, y * inv, z * inv}; }
    inline Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    inline float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

static inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline float len2(const Vec3& a) { return dot(a, a); }
static inline float length(const Vec3& a) { return std::sqrt(len2(a)); }
static inline Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return (l > 1e-12f) ? (a / l) : Vec3(0, 0, 1);
}
static inline Vec3 vmin(const Vec3& a, const Vec3& b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
static inline Vec3 vmax(const Vec3& a, const Vec3& b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

// Fast PCG32 PRNG (per-pixel deterministic seed)
struct RNG {
    uint64_t state;
    inline explicit RNG(uint64_t seed) : state(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    inline uint32_t next_u32() {
        uint64_t old = state;
        state = old * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }
    inline float next_f() {
        return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
    }
};

static inline void build_onb(const Vec3& n, Vec3& t, Vec3& b) {
    if (std::fabs(n.x) > 0.9f) t = normalize(cross(Vec3(0, 1, 0), n));
    else t = normalize(cross(Vec3(1, 0, 0), n));
    b = cross(n, t);
}

static inline Vec3 sample_cosine_hemisphere(const Vec3& n, RNG& rng) {
    const float u1 = rng.next_f();
    const float u2 = rng.next_f();
    const float r = std::sqrt(u1);
    const float phi = 2.0f * kPi * u2;
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
    Vec3 t, b;
    build_onb(n, t, b);
    return normalize(t * x + b * y + n * z);
}

static inline Vec3 reflect(const Vec3& v, const Vec3& n) {
    return v - n * (2.0f * dot(v, n));
}

/* ============================================================================
 * 1. SAH-Binned BVH (OptiX-style Acceleration Structure)
 * ============================================================================ */

struct AABB {
    Vec3 bmin, bmax;
    AABB() : bmin(kInf, kInf, kInf), bmax(-kInf, -kInf, -kInf) {}
    inline void grow(const Vec3& p) { bmin = vmin(bmin, p); bmax = vmax(bmax, p); }
    inline void grow(const AABB& o) { bmin = vmin(bmin, o.bmin); bmax = vmax(bmax, o.bmax); }
    inline float area() const {
        Vec3 e = bmax - bmin;
        if (e.x < 0 || e.y < 0 || e.z < 0) return 0.0f;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

struct Tri {
    Vec3 v0, e1, e2, n;
    Vec3 centroid;
    int mat_id;
};

struct BVHNode {
    AABB box;
    int left = -1;
    int right = -1;
    int first_tri = 0;
    int tri_count = 0;
};

struct BVH {
    std::vector<Tri> tris;
    std::vector<int> tri_idx;
    std::vector<BVHNode> nodes;

    void build(const float* verts, int n_tris, const int32_t* indices, const int32_t* mat_ids) {
        tris.resize(n_tris);
        tri_idx.resize(n_tris);
        for (int i = 0; i < n_tris; ++i) {
            const int i0 = indices[3 * i + 0];
            const int i1 = indices[3 * i + 1];
            const int i2 = indices[3 * i + 2];
            Vec3 v0(verts[3 * i0], verts[3 * i0 + 1], verts[3 * i0 + 2]);
            Vec3 v1(verts[3 * i1], verts[3 * i1 + 1], verts[3 * i1 + 2]);
            Vec3 v2(verts[3 * i2], verts[3 * i2 + 1], verts[3 * i2 + 2]);
            tris[i].v0 = v0;
            tris[i].e1 = v1 - v0;
            tris[i].e2 = v2 - v0;
            tris[i].n = normalize(cross(tris[i].e1, tris[i].e2));
            tris[i].centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
            tris[i].mat_id = mat_ids ? mat_ids[i] : 0;
            tri_idx[i] = i;
        }
        nodes.clear();
        nodes.reserve(2 * n_tris);
        build_recursive(0, n_tris);
    }

    int build_recursive(int start, int count) {
        const int nid = static_cast<int>(nodes.size());
        nodes.emplace_back();

        AABB bounds, cbounds;
        for (int i = start; i < start + count; ++i) {
            const Tri& t = tris[tri_idx[i]];
            bounds.grow(t.v0);
            bounds.grow(t.v0 + t.e1);
            bounds.grow(t.v0 + t.e2);
            cbounds.grow(t.centroid);
        }
        nodes[nid].box = bounds;

        if (count <= 4) {
            nodes[nid].first_tri = start;
            nodes[nid].tri_count = count;
            return nid;
        }

        // Binned SAH split (8 bins across 3 axes)
        constexpr int BINS = 8;
        int best_axis = -1;
        float best_pos = 0.0f;
        float best_cost = bounds.area() * static_cast<float>(count);

        for (int axis = 0; axis < 3; ++axis) {
            const float cmin = cbounds.bmin[axis];
            const float cmax = cbounds.bmax[axis];
            if (cmax - cmin < 1e-6f) continue;

            AABB bin_box[BINS];
            int bin_cnt[BINS] = {0};
            const float scale = BINS / (cmax - cmin);
            for (int i = start; i < start + count; ++i) {
                const Tri& t = tris[tri_idx[i]];
                int b = std::min(BINS - 1, std::max(0, static_cast<int>((t.centroid[axis] - cmin) * scale)));
                ++bin_cnt[b];
                bin_box[b].grow(t.v0);
                bin_box[b].grow(t.v0 + t.e1);
                bin_box[b].grow(t.v0 + t.e2);
            }

            float left_area[BINS - 1], right_area[BINS - 1];
            int left_cnt[BINS - 1], right_cnt[BINS - 1];
            AABB lb, rb;
            int lc = 0, rc = 0;
            for (int i = 0; i < BINS - 1; ++i) {
                lc += bin_cnt[i];
                lb.grow(bin_box[i]);
                left_cnt[i] = lc;
                left_area[i] = lb.area();

                const int ri = BINS - 1 - i;
                rc += bin_cnt[ri];
                rb.grow(bin_box[ri]);
                right_cnt[BINS - 2 - i] = rc;
                right_area[BINS - 2 - i] = rb.area();
            }
            for (int i = 0; i < BINS - 1; ++i) {
                if (left_cnt[i] == 0 || right_cnt[i] == 0) continue;
                const float cost = left_cnt[i] * left_area[i] + right_cnt[i] * right_area[i];
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_pos = cmin + (i + 1) * (cmax - cmin) / BINS;
                }
            }
        }

        if (best_axis < 0) {
            nodes[nid].first_tri = start;
            nodes[nid].tri_count = count;
            return nid;
        }

        auto mid_it = std::partition(tri_idx.begin() + start, tri_idx.begin() + start + count,
                                     [&](int idx) { return tris[idx].centroid[best_axis] < best_pos; });
        int mid = static_cast<int>(mid_it - tri_idx.begin());
        if (mid == start || mid == start + count) {
            mid = start + count / 2;
        }
        int lc = build_recursive(start, mid - start);
        int rc = build_recursive(mid, start + count - mid);
        nodes[nid].left = lc;
        nodes[nid].right = rc;
        return nid;
    }

    static inline float hit_aabb(const AABB& b, const Vec3& ro, const Vec3& inv_d, float tmax) {
        const float tx1 = (b.bmin.x - ro.x) * inv_d.x;
        const float tx2 = (b.bmax.x - ro.x) * inv_d.x;
        float tmin = std::min(tx1, tx2);
        float tmx  = std::max(tx1, tx2);
        const float ty1 = (b.bmin.y - ro.y) * inv_d.y;
        const float ty2 = (b.bmax.y - ro.y) * inv_d.y;
        tmin = std::max(tmin, std::min(ty1, ty2));
        tmx  = std::min(tmx,  std::max(ty1, ty2));
        const float tz1 = (b.bmin.z - ro.z) * inv_d.z;
        const float tz2 = (b.bmax.z - ro.z) * inv_d.z;
        tmin = std::max(tmin, std::min(tz1, tz2));
        tmx  = std::min(tmx,  std::max(tz1, tz2));
        if (tmx >= std::max(0.0f, tmin) && tmin < tmax) return tmin;
        return kInf;
    }

    bool intersect(const Vec3& ro, const Vec3& rd, float& out_t, int& out_tri) const {
        if (nodes.empty()) return false;
        const Vec3 inv_d(
            std::fabs(rd.x) > 1e-12f ? 1.0f / rd.x : 1e12f,
            std::fabs(rd.y) > 1e-12f ? 1.0f / rd.y : 1e12f,
            std::fabs(rd.z) > 1e-12f ? 1.0f / rd.z : 1e12f);

        int stack[64];
        int sp = 0;
        stack[sp++] = 0;
        float best_t = kInf;
        int best_id = -1;

        while (sp > 0) {
            const BVHNode& node = nodes[stack[--sp]];
            if (node.tri_count > 0) {
                for (int i = node.first_tri; i < node.first_tri + node.tri_count; ++i) {
                    const int tid = tri_idx[i];
                    const Tri& tr = tris[tid];
                    // Moller-Trumbore
                    const Vec3 h = cross(rd, tr.e2);
                    const float a = dot(tr.e1, h);
                    if (std::fabs(a) < 1e-8f) continue;
                    const float f = 1.0f / a;
                    const Vec3 s = ro - tr.v0;
                    const float u = f * dot(s, h);
                    if (u < 0.0f || u > 1.0f) continue;
                    const Vec3 q = cross(s, tr.e1);
                    const float v = f * dot(rd, q);
                    if (v < 0.0f || u + v > 1.0f) continue;
                    const float t = f * dot(tr.e2, q);
                    if (t > 1e-4f && t < best_t) {
                        best_t = t;
                        best_id = tid;
                    }
                }
            } else {
                const float dl = hit_aabb(nodes[node.left].box, ro, inv_d, best_t);
                const float dr = hit_aabb(nodes[node.right].box, ro, inv_d, best_t);
                if (dl < dr) {
                    if (dr < best_t) stack[sp++] = node.right;
                    if (dl < best_t) stack[sp++] = node.left;
                } else {
                    if (dl < best_t) stack[sp++] = node.left;
                    if (dr < best_t) stack[sp++] = node.right;
                }
            }
        }
        out_t = best_t;
        out_tri = best_id;
        return best_id >= 0;
    }
};

/* ============================================================================
 * 2. HETEROGENEOUS 3D VOLUME HELPERS (Trilinear & Henyey-Greenstein)
 * ============================================================================ */

static inline float sample_grid_trilinear(
    const float* grid, int nx, int ny, int nz,
    const Vec3& p, const Vec3& bmin, const Vec3& bmax) {
    const float fx = (p.x - bmin.x) / (bmax.x - bmin.x) * (nx - 1);
    const float fy = (p.y - bmin.y) / (bmax.y - bmin.y) * (ny - 1);
    const float fz = (p.z - bmin.z) / (bmax.z - bmin.z) * (nz - 1);
    if (fx < 0.0f || fy < 0.0f || fz < 0.0f || fx >= nx - 1 || fy >= ny - 1 || fz >= nz - 1)
        return 0.0f;
    const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy), z0 = static_cast<int>(fz);
    const float tx = fx - x0, ty = fy - y0, tz = fz - z0;
    auto at = [&](int z, int y, int x) -> float {
        return grid[(static_cast<size_t>(z) * ny + y) * nx + x];
    };
    const float c00 = at(z0, y0, x0) * (1 - tx) + at(z0, y0, x0 + 1) * tx;
    const float c10 = at(z0, y0 + 1, x0) * (1 - tx) + at(z0, y0 + 1, x0 + 1) * tx;
    const float c01 = at(z0 + 1, y0, x0) * (1 - tx) + at(z0 + 1, y0, x0 + 1) * tx;
    const float c11 = at(z0 + 1, y0 + 1, x0) * (1 - tx) + at(z0 + 1, y0 + 1, x0 + 1) * tx;
    const float c0 = c00 * (1 - ty) + c10 * ty;
    const float c1 = c01 * (1 - ty) + c11 * ty;
    return c0 * (1 - tz) + c1 * tz;
}

static inline bool intersect_box(
    const Vec3& ro, const Vec3& rd, const Vec3& bmin, const Vec3& bmax,
    float& t0, float& t1) {
    const Vec3 inv_d(
        std::fabs(rd.x) > 1e-12f ? 1.0f / rd.x : 1e12f,
        std::fabs(rd.y) > 1e-12f ? 1.0f / rd.y : 1e12f,
        std::fabs(rd.z) > 1e-12f ? 1.0f / rd.z : 1e12f);
    float tmin = -kInf, tmax = kInf;
    for (int a = 0; a < 3; ++a) {
        const float v0 = (bmin[a] - ro[a]) * inv_d[a];
        const float v1 = (bmax[a] - ro[a]) * inv_d[a];
        tmin = std::max(tmin, std::min(v0, v1));
        tmax = std::min(tmax, std::max(v0, v1));
    }
    t0 = std::max(0.0f, tmin);
    t1 = tmax;
    return t1 > t0;
}

static inline float hg_phase(float cos_theta, float g) {
    const float g2 = g * g;
    const float denom = 1.0f + g2 - 2.0f * g * cos_theta;
    return (1.0f - g2) / (4.0f * kPi * denom * std::sqrt(std::max(1e-12f, denom)));
}

static inline Vec3 sample_hg(const Vec3& wi, float g, RNG& rng) {
    const float u1 = rng.next_f();
    const float u2 = rng.next_f();
    float cos_t;
    if (std::fabs(g) < 1e-4f) {
        cos_t = 1.0f - 2.0f * u1;
    } else {
        const float sq = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cos_t = (1.0f + g * g - sq * sq) / (2.0f * g);
        cos_t = std::max(-1.0f, std::min(1.0f, cos_t));
    }
    const float sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
    const float phi = 2.0f * kPi * u2;
    Vec3 t, b;
    build_onb(wi, t, b);
    return normalize(t * (sin_t * std::cos(phi)) + b * (sin_t * std::sin(phi)) + wi * cos_t);
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. OPTIX-STYLE BVH PATH TRACER
 * ============================================================================ */

AURA_API int aura_rt_pathtrace_bvh(
    int width, int height,
    int spp, int max_bounces,
    const float cam_pos[3],
    const float cam_lookat[3],
    const float cam_up[3],
    float fov_y_deg,
    const float sky_rgb[3],
    int n_verts, const float* verts,
    int n_tris, const int32_t* tris, const int32_t* mat_ids,
    int n_mats, const aura_rt_material_t* mats,
    float* out_rgb,
    float* out_albedo,
    float* out_normal,
    float* out_depth) {
    (void)n_verts;
    if (width <= 0 || height <= 0 || spp <= 0 || !cam_pos || !cam_lookat || !cam_up ||
        !verts || !tris || n_tris <= 0 || !mats || n_mats <= 0 || !out_rgb)
        return -1;

    BVH bvh;
    bvh.build(verts, n_tris, tris, mat_ids);

    const Vec3 eye(cam_pos[0], cam_pos[1], cam_pos[2]);
    const Vec3 target(cam_lookat[0], cam_lookat[1], cam_lookat[2]);
    const Vec3 up(cam_up[0], cam_up[1], cam_up[2]);
    const Vec3 fwd = normalize(target - eye);
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_u = cross(right, fwd);
    const float half_h = std::tan(0.5f * fov_y_deg * kPi / 180.0f);
    const float half_w = half_h * (static_cast<float>(width) / height);
    const Vec3 sky = sky_rgb ? Vec3(sky_rgb[0], sky_rgb[1], sky_rgb[2]) : Vec3(0, 0, 0);

    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
            const size_t pid = static_cast<size_t>(py) * width + px;
            RNG rng(pid * 1973ULL + 9277ULL + static_cast<uint64_t>(spp) * 26699ULL);

            Vec3 acc_rad(0, 0, 0);
            Vec3 acc_alb(0, 0, 0);
            Vec3 acc_nrm(0, 0, 0);
            float acc_dep = 0.0f;

            for (int s = 0; s < spp; ++s) {
                const float u = ((px + rng.next_f()) / width) * 2.0f - 1.0f;
                const float v = 1.0f - ((py + rng.next_f()) / height) * 2.0f;
                Vec3 ro = eye;
                Vec3 rd = normalize(fwd + right * (u * half_w) + cam_u * (v * half_h));

                Vec3 throughput(1.0f, 1.0f, 1.0f);
                Vec3 rad(0.0f, 0.0f, 0.0f);

                for (int bounce = 0; bounce < max_bounces; ++bounce) {
                    float t_hit = kInf;
                    int tid = -1;
                    if (!bvh.intersect(ro, rd, t_hit, tid)) {
                        rad += throughput * sky;
                        if (bounce == 0) {
                            acc_alb += sky;
                            acc_dep += 1e4f;
                        }
                        break;
                    }

                    const Tri& tr = bvh.tris[tid];
                    const int mid = std::max(0, std::min(n_mats - 1, tr.mat_id));
                    const aura_rt_material_t& mat = mats[mid];
                    const Vec3 hit_p = ro + rd * t_hit;
                    const bool front_face = dot(rd, tr.n) < 0.0f;
                    const Vec3 n = front_face ? tr.n : (tr.n * -1.0f);

                    const Vec3 alb(mat.albedo[0], mat.albedo[1], mat.albedo[2]);
                    const Vec3 emi(mat.emission[0], mat.emission[1], mat.emission[2]);

                    if (bounce == 0) {
                        acc_alb += alb;
                        acc_nrm += n;
                        acc_dep += t_hit;
                    }

                    rad += throughput * emi;

                    // Material BSDF sampling
                    Vec3 next_d;
                    if (mat.mat_type == 1) {
                        // Metal / GGX-like glossy reflection
                        Vec3 refl = reflect(rd, n);
                        if (mat.roughness > 1e-4f) {
                            Vec3 fuzz = sample_cosine_hemisphere(n, rng);
                            next_d = normalize(refl * (1.0f - mat.roughness) + fuzz * mat.roughness);
                            if (dot(next_d, n) <= 0.0f) next_d = refl;
                        } else {
                            next_d = refl;
                        }
                        throughput = throughput * alb;
                        ro = hit_p + n * 1e-4f;
                    } else if (mat.mat_type == 2) {
                        // Dielectric glass (Schlick Fresnel + Snell)
                        const float ior = (mat.ior > 1e-3f) ? mat.ior : 1.5f;
                        const float eta = front_face ? (1.0f / ior) : ior;
                        const float cos_i = std::min(1.0f, dot(rd * -1.0f, n));
                        const float sin2_t = eta * eta * (1.0f - cos_i * cos_i);
                        const float r0 = (1.0f - ior) / (1.0f + ior);
                        const float R0 = r0 * r0;
                        const float fresnel = R0 + (1.0f - R0) * std::pow(1.0f - cos_i, 5.0f);
                        if (sin2_t > 1.0f || rng.next_f() < fresnel) {
                            next_d = reflect(rd, n);
                            ro = hit_p + n * 1e-4f;
                        } else {
                            next_d = normalize(rd * eta + n * (eta * cos_i - std::sqrt(1.0f - sin2_t)));
                            ro = hit_p - n * 1e-4f;
                        }
                        throughput = throughput * alb;
                    } else {
                        // Lambertian diffuse (cosine-weighted: BRDF * cos / pdf = albedo)
                        next_d = sample_cosine_hemisphere(n, rng);
                        throughput = throughput * alb;
                        ro = hit_p + n * 1e-4f;
                    }
                    rd = next_d;

                    // Russian Roulette after bounce 2
                    if (bounce >= 2) {
                        const float p_surv = std::min(0.95f, std::max({throughput.x, throughput.y, throughput.z}));
                        if (p_surv < 1e-4f || rng.next_f() > p_surv) break;
                        throughput = throughput / p_surv;
                    }
                }
                acc_rad += rad;
            }

            const float inv_spp = 1.0f / static_cast<float>(spp);
            out_rgb[3 * pid + 0] = acc_rad.x * inv_spp;
            out_rgb[3 * pid + 1] = acc_rad.y * inv_spp;
            out_rgb[3 * pid + 2] = acc_rad.z * inv_spp;
            if (out_albedo) {
                out_albedo[3 * pid + 0] = acc_alb.x * inv_spp;
                out_albedo[3 * pid + 1] = acc_alb.y * inv_spp;
                out_albedo[3 * pid + 2] = acc_alb.z * inv_spp;
            }
            if (out_normal) {
                Vec3 nn = normalize(acc_nrm);
                out_normal[3 * pid + 0] = nn.x;
                out_normal[3 * pid + 1] = nn.y;
                out_normal[3 * pid + 2] = nn.z;
            }
            if (out_depth) {
                out_depth[pid] = acc_dep * inv_spp;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 2. OPTIX / SVGF-STYLE EDGE-STOPPING A-TROUS WAVELET DENOISER
 * ============================================================================ */

AURA_API int aura_rt_denoise_atrous(
    int width, int height,
    const float* noisy_rgb,
    const float* albedo,
    const float* normal,
    const float* depth,
    int n_passes,
    float sigma_c,
    float sigma_n,
    float sigma_z,
    float* out_rgb) {
    if (width <= 0 || height <= 0 || !noisy_rgb || !out_rgb || n_passes <= 0) return -1;
    const size_t N = static_cast<size_t>(width) * height;
    const float eps_alb = 1e-3f;

    // Demodulate albedo if provided (denoise irradiance, then remodulate to keep sharp textures)
    std::vector<float> cur(3 * N), nxt(3 * N);
    if (albedo) {
        for (size_t k = 0; k < 3 * N; ++k) {
            cur[k] = (albedo[k] > eps_alb) ? (noisy_rgb[k] / albedo[k]) : noisy_rgb[k];
        }
    } else {
        std::memcpy(cur.data(), noisy_rgb, sizeof(float) * 3 * N);
    }

    static const float h1d[5] = {1.0f / 16.0f, 1.0f / 4.0f, 3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f};
    const int nthr = get_nthreads();

    for (int pass = 0; pass < n_passes; ++pass) {
        const int step = 1 << pass;
        const float sc = sigma_c * std::pow(0.6f, static_cast<float>(pass));
        const float inv_2sc2 = (sc > 1e-6f) ? (1.0f / (2.0f * sc * sc)) : 0.0f;
        const float inv_sz = (sigma_z > 1e-6f) ? (1.0f / sigma_z) : 0.0f;

        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t p = static_cast<size_t>(y) * width + x;
                const float cr = cur[3 * p + 0], cg = cur[3 * p + 1], cb = cur[3 * p + 2];
                const float nr = normal ? normal[3 * p + 0] : 0.0f;
                const float ng = normal ? normal[3 * p + 1] : 0.0f;
                const float nb = normal ? normal[3 * p + 2] : 0.0f;
                const float zp = depth ? depth[p] : 0.0f;

                float sr = 0.0f, sg = 0.0f, sb = 0.0f, wsum = 0.0f;
                for (int ky = -2; ky <= 2; ++ky) {
                    const int yy = std::max(0, std::min(height - 1, y + ky * step));
                    const float wy = h1d[ky + 2];
                    for (int kx = -2; kx <= 2; ++kx) {
                        const int xx = std::max(0, std::min(width - 1, x + kx * step));
                        const size_t q = static_cast<size_t>(yy) * width + xx;
                        float w = wy * h1d[kx + 2];

                        const float qr = cur[3 * q + 0], qg = cur[3 * q + 1], qb = cur[3 * q + 2];
                        if (inv_2sc2 > 0.0f) {
                            const float dc2 = (cr - qr) * (cr - qr) + (cg - qg) * (cg - qg) + (cb - qb) * (cb - qb);
                            w *= std::exp(-dc2 * inv_2sc2);
                        }
                        if (normal && sigma_n > 0.0f) {
                            const float nd = std::max(0.0f, nr * normal[3 * q + 0] + ng * normal[3 * q + 1] + nb * normal[3 * q + 2]);
                            w *= std::pow(nd, sigma_n);
                        }
                        if (depth && inv_sz > 0.0f) {
                            const float dz = std::fabs(zp - depth[q]);
                            w *= std::exp(-dz * inv_sz);
                        }

                        sr += w * qr;
                        sg += w * qg;
                        sb += w * qb;
                        wsum += w;
                    }
                }
                const float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
                nxt[3 * p + 0] = sr * inv_w;
                nxt[3 * p + 1] = sg * inv_w;
                nxt[3 * p + 2] = sb * inv_w;
            }
        }
        cur.swap(nxt);
    }

    // Remodulate albedo
    if (albedo) {
        for (size_t k = 0; k < 3 * N; ++k) {
            out_rgb[k] = (albedo[k] > eps_alb) ? (cur[k] * albedo[k]) : cur[k];
        }
    } else {
        std::memcpy(out_rgb, cur.data(), sizeof(float) * 3 * N);
    }
    return 0;
}

/* ============================================================================
 * 3. HETEROGENEOUS 3D VOLUME RENDERER (Ray-Marching & Woodcock Delta Tracking)
 * ============================================================================ */

AURA_API int aura_rt_volume_render(
    int width, int height,
    int nx, int ny, int nz,
    const float* density,
    const float* emission,
    const float bmin_arr[3],
    const float bmax_arr[3],
    const float cam_pos[3],
    const float cam_lookat[3],
    const float cam_up[3],
    float fov_y_deg,
    float sigma_s,
    float sigma_a,
    float hg_g,
    const float light_dir_arr[3],
    const float light_rgb_arr[3],
    const float bg_rgb_arr[3],
    int mode,
    int spp,
    float step_size,
    float* out_rgb) {
    if (width <= 0 || height <= 0 || nx < 2 || ny < 2 || nz < 2 || !density || !out_rgb)
        return -1;
    const Vec3 bmin(bmin_arr[0], bmin_arr[1], bmin_arr[2]);
    const Vec3 bmax(bmax_arr[0], bmax_arr[1], bmax_arr[2]);
    const Vec3 eye(cam_pos[0], cam_pos[1], cam_pos[2]);
    const Vec3 target(cam_lookat[0], cam_lookat[1], cam_lookat[2]);
    const Vec3 up(cam_up[0], cam_up[1], cam_up[2]);
    const Vec3 fwd = normalize(target - eye);
    const Vec3 right = normalize(cross(fwd, up));
    const Vec3 cam_u = cross(right, fwd);
    const float half_h = std::tan(0.5f * fov_y_deg * kPi / 180.0f);
    const float half_w = half_h * (static_cast<float>(width) / height);

    const Vec3 ldir = normalize(Vec3(light_dir_arr[0], light_dir_arr[1], light_dir_arr[2]));
    const Vec3 lrgb(light_rgb_arr[0], light_rgb_arr[1], light_rgb_arr[2]);
    const Vec3 bg(bg_rgb_arr[0], bg_rgb_arr[1], bg_rgb_arr[2]);
    const float sigma_t = sigma_s + sigma_a;
    const float scat_alb = (sigma_t > 1e-8f) ? (sigma_s / sigma_t) : 0.0f;

    // Majorant extinction for Woodcock delta tracking
    float max_dens = 0.0f;
    const size_t nvox = static_cast<size_t>(nx) * ny * nz;
    for (size_t i = 0; i < nvox; ++i) max_dens = std::max(max_dens, density[i]);
    const float maj_t = std::max(1e-6f, sigma_t * max_dens);

    const int nthr = get_nthreads();
    const int n_spp = (mode == 0) ? 1 : std::max(1, spp);

    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
            const size_t pid = static_cast<size_t>(py) * width + px;
            RNG rng(pid * 4999ULL + 12345ULL + static_cast<uint64_t>(n_spp) * 7919ULL);
            Vec3 acc(0, 0, 0);

            for (int s = 0; s < n_spp; ++s) {
                const float jx = (mode == 0) ? 0.5f : rng.next_f();
                const float jy = (mode == 0) ? 0.5f : rng.next_f();
                const float u = ((px + jx) / width) * 2.0f - 1.0f;
                const float v = 1.0f - ((py + jy) / height) * 2.0f;
                Vec3 ro = eye;
                Vec3 rd = normalize(fwd + right * (u * half_w) + cam_u * (v * half_h));

                float t0 = 0.0f, t1 = 0.0f;
                if (!intersect_box(ro, rd, bmin, bmax, t0, t1)) {
                    acc += bg;
                    continue;
                }

                if (mode == 0) {
                    // Deterministic Beer-Lambert Ray-Marching + Single-Scattering Shadow Rays
                    float T = 1.0f;
                    Vec3 L(0, 0, 0);
                    const float ds = (step_size > 1e-5f) ? step_size : 0.02f;
                    const float phase = hg_phase(dot(rd, ldir), hg_g);

                    for (float t = t0 + 0.5f * ds; t < t1 && T > 1e-4f; t += ds) {
                        const Vec3 p = ro + rd * t;
                        const float d = sample_grid_trilinear(density, nx, ny, nz, p, bmin, bmax);
                        if (d <= 1e-6f) continue;

                        const float ext = sigma_t * d;
                        const float step_T = std::exp(-ext * ds);

                        // Optional self-emission
                        if (emission) {
                            const float em = sample_grid_trilinear(emission, nx, ny, nz, p, bmin, bmax);
                            L += Vec3(em, em, em) * (T * (1.0f - step_T));
                        }

                        // Single scattering shadow ray toward ldir
                        if (sigma_s > 0.0f) {
                            float ls0, ls1;
                            float T_light = 1.0f;
                            if (intersect_box(p, ldir, bmin, bmax, ls0, ls1)) {
                                const float lds = ds * 2.0f;
                                for (float lt = 0.5f * lds; lt < ls1 && T_light > 1e-3f; lt += lds) {
                                    const float ld = sample_grid_trilinear(density, nx, ny, nz, p + ldir * lt, bmin, bmax);
                                    T_light *= std::exp(-sigma_t * ld * lds);
                                }
                            }
                            const float scat_weight = T * (1.0f - step_T) * scat_alb * phase * 4.0f * kPi;
                            L += lrgb * (scat_weight * T_light);
                        }
                        T *= step_T;
                    }
                    acc += L + bg * T;
                } else {
                    // Mode 1: Unbiased Woodcock Delta Tracking + Henyey-Greenstein Multi-Scattering
                    Vec3 throughput(1, 1, 1);
                    Vec3 rad(0, 0, 0);
                    bool escaped = false;
                    for (int bounce = 0; bounce < 16; ++bounce) {
                        if (!intersect_box(ro, rd, bmin, bmax, t0, t1)) {
                            escaped = true;
                            break;
                        }
                        float t = t0;
                        bool scattered = false;
                        while (true) {
                            const float dt = -std::log(std::max(1e-7f, 1.0f - rng.next_f())) / maj_t;
                            t += dt;
                            if (t >= t1) {
                                escaped = true;
                                break;
                            }
                            const Vec3 p = ro + rd * t;
                            const float d = sample_grid_trilinear(density, nx, ny, nz, p, bmin, bmax);
                            const float prob_real = (sigma_t * d) / maj_t;
                            if (rng.next_f() < prob_real) {
                                // Real collision: absorption vs scattering
                                if (rng.next_f() < scat_alb) {
                                    // Direct light NEE via ratio tracking / short shadow march
                                    float ls0, ls1;
                                    float T_l = 1.0f;
                                    if (intersect_box(p, ldir, bmin, bmax, ls0, ls1)) {
                                        const float lds = (step_size > 1e-5f) ? (step_size * 2.0f) : 0.04f;
                                        for (float lt = 0.5f * lds; lt < ls1 && T_l > 1e-3f; lt += lds) {
                                            const float ld = sample_grid_trilinear(density, nx, ny, nz, p + ldir * lt, bmin, bmax);
                                            T_l *= std::exp(-sigma_t * ld * lds);
                                        }
                                    }
                                    rad += throughput * lrgb * (T_l * hg_phase(dot(rd, ldir), hg_g) * 4.0f * kPi);
                                    // Scatter direction via Henyey-Greenstein
                                    ro = p;
                                    rd = sample_hg(rd, hg_g, rng);
                                    scattered = true;
                                } else {
                                    // Absorbed
                                    throughput = Vec3(0, 0, 0);
                                }
                                break;
                            }
                        }
                        if (escaped || !scattered) break;
                    }
                    if (escaped) rad += throughput * bg;
                    acc += rad;
                }
            }

            const float inv = 1.0f / static_cast<float>(n_spp);
            out_rgb[3 * pid + 0] = acc.x * inv;
            out_rgb[3 * pid + 1] = acc.y * inv;
            out_rgb[3 * pid + 2] = acc.z * inv;
        }
    }
    return 0;
}

}  // extern "C"
