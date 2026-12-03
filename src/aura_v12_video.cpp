/*
 * AURA v1.2 Real-Time Image & Video Processing Engine
 *
 * 1. Super-Resolution:
 *    - aura_vid_superres_2d       : Separable Lanczos-3 / Edge-Adaptive + FSR-style RCAS Sharpening
 *
 * 2. Image & Video Denoising:
 *    - aura_vid_denoise_bilateral : Fast Edge-Preserving RGB Bilateral Filter
 *    - aura_vid_denoise_nlm       : Non-Local Means (NLM) Patch-Based Denoiser
 *
 * 3. Video Stabilization:
 *    - aura_vid_stabilize_seq     : 2D FFT Phase-Correlation subpixel motion estimation
 *                                   (reuses aura_fft_2d_f64) + Gaussian trajectory smoothing + warp
 *
 * 4. Real-Time Filters:
 *    - aura_vid_filter_2d         : ACES Filmic Tone-Map & Color Grading, Separable Gaussian Blur,
 *                                   Unsharp Mask Sharpen, Sobel Edge Detection
 *
 * Zero external dependencies, OpenMP-parallel, C99 ABI.
 */
#include "aura.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static constexpr float kPi = 3.14159265358979323846f;

static inline int get_nthreads() {
    aura_info_t info;
    aura_info(&info);
    return info.active_threads > 0 ? info.active_threads : 1;
}

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float lanczos3(float x) {
    x = std::fabs(x);
    if (x < 1e-6f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    const float px = kPi * x;
    const float px3 = px / 3.0f;
    return (std::sin(px) / px) * (std::sin(px3) / px3);
}

/* AMD FSR-style Robust Contrast-Adaptive Sharpening (RCAS) pass (anti-ringing) */
static void apply_rcas_rgb(const float* src, float* dst, int w, int h, float sharpness) {
    const size_t N = static_cast<size_t>(w) * h;
    if (sharpness <= 1e-4f) {
        std::memcpy(dst, src, sizeof(float) * 3 * N);
        return;
    }
    const float s = clampf(sharpness, 0.0f, 1.0f);
    const float peak = -1.0f / (8.0f - 3.0f * s); // negative lobe in [-0.2, -0.125]
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int y = 0; y < h; ++y) {
        const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
        for (int x = 0; x < w; ++x) {
            const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
            const size_t c = (static_cast<size_t>(y) * w + x) * 3;
            const size_t t = (static_cast<size_t>(ym) * w + x) * 3;
            const size_t b = (static_cast<size_t>(yp) * w + x) * 3;
            const size_t l = (static_cast<size_t>(y) * w + xm) * 3;
            const size_t r = (static_cast<size_t>(y) * w + xp) * 3;

            for (int ch = 0; ch < 3; ++ch) {
                const float vc = src[c + ch];
                const float vt = src[t + ch], vb = src[b + ch], vl = src[l + ch], vr = src[r + ch];
                const float mn = std::min({vc, vt, vb, vl, vr});
                const float mx = std::max({vc, vt, vb, vl, vr});
                // Anti-ringing adaptive weight
                const float d_min = mn;
                const float d_max = 1.0f - mx;
                const float amp = std::sqrt(clampf(std::min(d_min, d_max) / std::max(mx, 1e-5f), 0.0f, 1.0f));
                const float w_lobe = amp * peak;
                const float out = (vc + w_lobe * (vt + vb + vl + vr)) / (1.0f + 4.0f * w_lobe);
                dst[c + ch] = clampf(out, 0.0f, 1.0f);
            }
        }
    }
}

static void gaussian_blur_rgb(const float* src, float* dst, int w, int h, float sigma) {
    if (sigma <= 1e-4f) {
        std::memcpy(dst, src, sizeof(float) * 3 * w * h);
        return;
    }
    const int rad = std::max(1, std::min(16, static_cast<int>(std::ceil(3.0f * sigma))));
    std::vector<float> ker(2 * rad + 1);
    float ksum = 0.0f;
    const float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int i = -rad; i <= rad; ++i) {
        ker[i + rad] = std::exp(-(i * i) * inv2s2);
        ksum += ker[i + rad];
    }
    for (float& v : ker) v /= ksum;

    std::vector<float> tmp(static_cast<size_t>(w) * h * 3, 0.0f);
    const int nthr = get_nthreads();

    // Horizontal pass
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float r = 0, g = 0, b = 0;
            for (int k = -rad; k <= rad; ++k) {
                const int xx = std::max(0, std::min(w - 1, x + k));
                const float wk = ker[k + rad];
                const size_t idx = (static_cast<size_t>(y) * w + xx) * 3;
                r += wk * src[idx + 0];
                g += wk * src[idx + 1];
                b += wk * src[idx + 2];
            }
            const size_t out = (static_cast<size_t>(y) * w + x) * 3;
            tmp[out + 0] = r; tmp[out + 1] = g; tmp[out + 2] = b;
        }
    }
    // Vertical pass
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float r = 0, g = 0, b = 0;
            for (int k = -rad; k <= rad; ++k) {
                const int yy = std::max(0, std::min(h - 1, y + k));
                const float wk = ker[k + rad];
                const size_t idx = (static_cast<size_t>(yy) * w + x) * 3;
                r += wk * tmp[idx + 0];
                g += wk * tmp[idx + 1];
                b += wk * tmp[idx + 2];
            }
            const size_t out = (static_cast<size_t>(y) * w + x) * 3;
            dst[out + 0] = r; dst[out + 1] = g; dst[out + 2] = b;
        }
    }
}

/* Subpixel 2D Phase Correlation shift (dx, dy) from frame A to frame B using aura_fft_2d_f64 */
static void phase_corr_shift(
    const double* lumaA, const double* lumaB, int w, int h,
    double& out_dx, double& out_dy) {
    const size_t N = static_cast<size_t>(w) * h;
    std::vector<double> a_re(N), a_im(N, 0.0), b_re(N), b_im(N, 0.0);
    // Apply Hann window to suppress boundary leakage
    std::vector<double> wx(w), wy(h);
    for (int x = 0; x < w; ++x) wx[x] = 0.5 * (1.0 - std::cos(2.0 * kPi * x / std::max(1, w - 1)));
    for (int y = 0; y < h; ++y) wy[y] = 0.5 * (1.0 - std::cos(2.0 * kPi * y / std::max(1, h - 1)));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t k = static_cast<size_t>(y) * w + x;
            const double win = wx[x] * wy[y];
            a_re[k] = lumaA[k] * win;
            b_re[k] = lumaB[k] * win;
        }
    }

    std::vector<double> fa_re(N), fa_im(N), fb_re(N), fb_im(N);
    aura_fft_2d_f64(a_re.data(), a_im.data(), fa_re.data(), fa_im.data(), h, w, 0);
    aura_fft_2d_f64(b_re.data(), b_im.data(), fb_re.data(), fb_im.data(), h, w, 0);

    // Cross-power spectrum: (FB * conj(FA)) / |FB * conj(FA)|
    std::vector<double> cp_re(N), cp_im(N);
    for (size_t k = 0; k < N; ++k) {
        const double re = fb_re[k] * fa_re[k] + fb_im[k] * fa_im[k];
        const double im = fb_im[k] * fa_re[k] - fb_re[k] * fa_im[k];
        const double mag = std::sqrt(re * re + im * im) + 1e-12;
        cp_re[k] = re / mag;
        cp_im[k] = im / mag;
    }

    std::vector<double> corr_re(N), corr_im(N);
    aura_fft_2d_f64(cp_re.data(), cp_im.data(), corr_re.data(), corr_im.data(), h, w, 1);

    // Find peak
    int best_x = 0, best_y = 0;
    double best_v = -1e30;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double v = corr_re[static_cast<size_t>(y) * w + x];
            if (v > best_v) { best_v = v; best_x = x; best_y = y; }
        }
    }
    // Parabolic subpixel refinement
    auto at = [&](int y, int x) {
        y = (y % h + h) % h;
        x = (x % w + w) % w;
        return corr_re[static_cast<size_t>(y) * w + x];
    };
    const double xm = at(best_y, best_x - 1), xc = at(best_y, best_x), xp = at(best_y, best_x + 1);
    const double ym = at(best_y - 1, best_x), yc = xc, yp = at(best_y + 1, best_x);
    double sub_x = 0.0, sub_y = 0.0;
    const double dx_den = xm - 2.0 * xc + xp;
    const double dy_den = ym - 2.0 * yc + yp;
    if (std::fabs(dx_den) > 1e-12) sub_x = 0.5 * (xm - xp) / dx_den;
    if (std::fabs(dy_den) > 1e-12) sub_y = 0.5 * (ym - yp) / dy_den;
    sub_x = std::max(-0.5, std::min(0.5, sub_x));
    sub_y = std::max(-0.5, std::min(0.5, sub_y));

    double sx = best_x + sub_x;
    double sy = best_y + sub_y;
    if (sx > w * 0.5) sx -= w;
    if (sy > h * 0.5) sy -= h;
    out_dx = sx;
    out_dy = sy;
}

static inline float aces_tonemap(float x) {
    // Narkowicz (2015) ACES filmic approximation
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return clampf((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. SUPER-RESOLUTION (Lanczos-3 + FSR-style RCAS Sharpening)
 * ============================================================================ */

AURA_API int aura_vid_superres_2d(
    const float* in_rgb,
    int in_w, int in_h,
    int out_w, int out_h,
    float sharpness,
    float* out_rgb) {
    if (!in_rgb || !out_rgb || in_w < 2 || in_h < 2 || out_w < 2 || out_h < 2) return -1;

    // Separable Lanczos-3 resampling: horizontal [in_h, out_w] then vertical [out_h, out_w]
    std::vector<float> tmp(static_cast<size_t>(in_h) * out_w * 3, 0.0f);
    std::vector<float> up(static_cast<size_t>(out_h) * out_w * 3, 0.0f);
    const int nthr = get_nthreads();
    const float sx = static_cast<float>(in_w) / out_w;
    const float sy = static_cast<float>(in_h) / out_h;

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int y = 0; y < in_h; ++y) {
        for (int ox = 0; ox < out_w; ++ox) {
            const float cx = (ox + 0.5f) * sx - 0.5f;
            const int ix0 = static_cast<int>(std::floor(cx));
            float r = 0, g = 0, b = 0, wsum = 0;
            for (int k = -2; k <= 3; ++k) {
                const int ix = std::max(0, std::min(in_w - 1, ix0 + k));
                const float w = lanczos3(cx - (ix0 + k));
                const size_t idx = (static_cast<size_t>(y) * in_w + ix) * 3;
                r += w * in_rgb[idx + 0];
                g += w * in_rgb[idx + 1];
                b += w * in_rgb[idx + 2];
                wsum += w;
            }
            const float inv = (std::fabs(wsum) > 1e-8f) ? (1.0f / wsum) : 1.0f;
            const size_t dst = (static_cast<size_t>(y) * out_w + ox) * 3;
            tmp[dst + 0] = clampf(r * inv, 0.0f, 1.0f);
            tmp[dst + 1] = clampf(g * inv, 0.0f, 1.0f);
            tmp[dst + 2] = clampf(b * inv, 0.0f, 1.0f);
        }
    }

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int oy = 0; oy < out_h; ++oy) {
        const float cy = (oy + 0.5f) * sy - 0.5f;
        const int iy0 = static_cast<int>(std::floor(cy));
        for (int ox = 0; ox < out_w; ++ox) {
            float r = 0, g = 0, b = 0, wsum = 0;
            for (int k = -2; k <= 3; ++k) {
                const int iy = std::max(0, std::min(in_h - 1, iy0 + k));
                const float w = lanczos3(cy - (iy0 + k));
                const size_t idx = (static_cast<size_t>(iy) * out_w + ox) * 3;
                r += w * tmp[idx + 0];
                g += w * tmp[idx + 1];
                b += w * tmp[idx + 2];
                wsum += w;
            }
            const float inv = (std::fabs(wsum) > 1e-8f) ? (1.0f / wsum) : 1.0f;
            const size_t dst = (static_cast<size_t>(oy) * out_w + ox) * 3;
            up[dst + 0] = clampf(r * inv, 0.0f, 1.0f);
            up[dst + 1] = clampf(g * inv, 0.0f, 1.0f);
            up[dst + 2] = clampf(b * inv, 0.0f, 1.0f);
        }
    }

    apply_rcas_rgb(up.data(), out_rgb, out_w, out_h, sharpness);
    return 0;
}

/* ============================================================================
 * 2. IMAGE & VIDEO DENOISING (Bilateral & Non-Local Means)
 * ============================================================================ */

AURA_API int aura_vid_denoise_bilateral(
    const float* in_rgb,
    int w, int h,
    int radius,
    float sigma_space,
    float sigma_color,
    float* out_rgb) {
    if (!in_rgb || !out_rgb || w <= 0 || h <= 0 || radius < 1) return -1;
    const float inv2ss = 1.0f / (2.0f * sigma_space * sigma_space);
    const float inv2sc = 1.0f / (2.0f * sigma_color * sigma_color);
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t c = (static_cast<size_t>(y) * w + x) * 3;
            const float cr = in_rgb[c + 0], cg = in_rgb[c + 1], cb = in_rgb[c + 2];
            float sr = 0, sg = 0, sb = 0, wsum = 0;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int yy = std::max(0, std::min(h - 1, y + dy));
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int xx = std::max(0, std::min(w - 1, x + dx));
                    const size_t q = (static_cast<size_t>(yy) * w + xx) * 3;
                    const float qr = in_rgb[q + 0], qg = in_rgb[q + 1], qb = in_rgb[q + 2];
                    const float d2_s = static_cast<float>(dx * dx + dy * dy);
                    const float d2_c = (cr - qr) * (cr - qr) + (cg - qg) * (cg - qg) + (cb - qb) * (cb - qb);
                    const float wt = std::exp(-d2_s * inv2ss - d2_c * inv2sc);
                    sr += wt * qr; sg += wt * qg; sb += wt * qb;
                    wsum += wt;
                }
            }
            const float inv = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
            out_rgb[c + 0] = sr * inv;
            out_rgb[c + 1] = sg * inv;
            out_rgb[c + 2] = sb * inv;
        }
    }
    return 0;
}

AURA_API int aura_vid_denoise_nlm(
    const float* in_rgb,
    int w, int h,
    int patch_r,
    int search_r,
    float h_strength,
    float* out_rgb) {
    if (!in_rgb || !out_rgb || w <= 0 || h <= 0 || patch_r < 1 || search_r < 1 || h_strength <= 0.0f)
        return -1;
    const int psize = 2 * patch_r + 1;
    const float inv_h2 = 1.0f / (h_strength * h_strength * 3.0f * psize * psize);
    const int nthr = get_nthreads();

    #pragma omp parallel for num_threads(nthr) schedule(dynamic, 4)
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float sr = 0, sg = 0, sb = 0, wsum = 0;
            float max_w = 0.0f;

            for (int dy = -search_r; dy <= search_r; ++dy) {
                const int qy = y + dy;
                if (qy < 0 || qy >= h) continue;
                for (int dx = -search_r; dx <= search_r; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int qx = x + dx;
                    if (qx < 0 || qx >= w) continue;

                    float dist2 = 0.0f;
                    for (int py = -patch_r; py <= patch_r; ++py) {
                        const int y1 = std::max(0, std::min(h - 1, y + py));
                        const int y2 = std::max(0, std::min(h - 1, qy + py));
                        for (int px = -patch_r; px <= patch_r; ++px) {
                            const int x1 = std::max(0, std::min(w - 1, x + px));
                            const int x2 = std::max(0, std::min(w - 1, qx + px));
                            const size_t i1 = (static_cast<size_t>(y1) * w + x1) * 3;
                            const size_t i2 = (static_cast<size_t>(y2) * w + x2) * 3;
                            const float dr = in_rgb[i1] - in_rgb[i2];
                            const float dg = in_rgb[i1 + 1] - in_rgb[i2 + 1];
                            const float db = in_rgb[i1 + 2] - in_rgb[i2 + 2];
                            dist2 += dr * dr + dg * dg + db * db;
                        }
                    }
                    const float wt = std::exp(-dist2 * inv_h2);
                    if (wt > max_w) max_w = wt;
                    const size_t q = (static_cast<size_t>(qy) * w + qx) * 3;
                    sr += wt * in_rgb[q + 0];
                    sg += wt * in_rgb[q + 1];
                    sb += wt * in_rgb[q + 2];
                    wsum += wt;
                }
            }
            // Self weight = max_w (classic Buades NLM avoids self-bias)
            const float self_w = (max_w > 1e-6f) ? max_w : 1.0f;
            const size_t c = (static_cast<size_t>(y) * w + x) * 3;
            sr += self_w * in_rgb[c + 0];
            sg += self_w * in_rgb[c + 1];
            sb += self_w * in_rgb[c + 2];
            wsum += self_w;

            const float inv = 1.0f / wsum;
            out_rgb[c + 0] = sr * inv;
            out_rgb[c + 1] = sg * inv;
            out_rgb[c + 2] = sb * inv;
        }
    }
    return 0;
}

/* ============================================================================
 * 3. VIDEO STABILIZATION (2D FFT Phase Correlation + Trajectory Smoothing + Warp)
 * ============================================================================ */

AURA_API int aura_vid_stabilize_seq(
    int n_frames,
    int w, int h,
    const float* in_frames,
    int smooth_radius,
    float* out_frames,
    double* out_raw_shifts,
    double* out_corr_shifts) {
    if (n_frames < 2 || w < 8 || h < 8 || !in_frames || !out_frames) return -1;
    const size_t frame_sz = static_cast<size_t>(w) * h * 3;
    const size_t pix_sz = static_cast<size_t>(w) * h;

    // 1. Extract frame luminances
    std::vector<std::vector<double>> lumas(n_frames, std::vector<double>(pix_sz));
    for (int f = 0; f < n_frames; ++f) {
        const float* rgb = in_frames + static_cast<size_t>(f) * frame_sz;
        for (size_t i = 0; i < pix_sz; ++i) {
            lumas[f][i] = 0.299 * rgb[3 * i + 0] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
        }
    }

    // 2. Pairwise subpixel phase correlation -> cumulative trajectory
    std::vector<double> traj_x(n_frames, 0.0), traj_y(n_frames, 0.0);
    for (int f = 1; f < n_frames; ++f) {
        double dx = 0.0, dy = 0.0;
        phase_corr_shift(lumas[f - 1].data(), lumas[f].data(), w, h, dx, dy);
        traj_x[f] = traj_x[f - 1] + dx;
        traj_y[f] = traj_y[f - 1] + dy;
    }
    if (out_raw_shifts) {
        for (int f = 0; f < n_frames; ++f) {
            out_raw_shifts[2 * f + 0] = traj_x[f];
            out_raw_shifts[2 * f + 1] = traj_y[f];
        }
    }

    // 3. Gaussian temporal smoothing of camera trajectory
    const int rad = std::max(1, smooth_radius);
    const double sigma = std::max(1.0, rad * 0.5);
    std::vector<double> smooth_x(n_frames, 0.0), smooth_y(n_frames, 0.0);
    for (int f = 0; f < n_frames; ++f) {
        double sx = 0.0, sy = 0.0, wsum = 0.0;
        for (int k = -rad; k <= rad; ++k) {
            const int idx = std::max(0, std::min(n_frames - 1, f + k));
            const double wt = std::exp(-(k * k) / (2.0 * sigma * sigma));
            sx += wt * traj_x[idx];
            sy += wt * traj_y[idx];
            wsum += wt;
        }
        smooth_x[f] = sx / wsum;
        smooth_y[f] = sy / wsum;
    }

    // 4. Warp each frame by (corr_x, corr_y) = smooth - traj
    const int nthr = get_nthreads();
    #pragma omp parallel for num_threads(nthr) schedule(static)
    for (int f = 0; f < n_frames; ++f) {
        // If frame f shifted by +dx relative to smooth path, sample at (x + (traj - smooth))
        const double corr_x = smooth_x[f] - traj_x[f];
        const double corr_y = smooth_y[f] - traj_y[f];
        if (out_corr_shifts) {
            out_corr_shifts[2 * f + 0] = corr_x;
            out_corr_shifts[2 * f + 1] = corr_y;
        }
        const float* src = in_frames + static_cast<size_t>(f) * frame_sz;
        float* dst = out_frames + static_cast<size_t>(f) * frame_sz;
        for (int y = 0; y < h; ++y) {
            const double sy = y - corr_y;
            const int y0 = std::max(0, std::min(h - 1, static_cast<int>(std::floor(sy))));
            const int y1 = std::max(0, std::min(h - 1, y0 + 1));
            const float fy = static_cast<float>(std::max(0.0, std::min(1.0, sy - y0)));
            for (int x = 0; x < w; ++x) {
                const double sx = x - corr_x;
                const int x0 = std::max(0, std::min(w - 1, static_cast<int>(std::floor(sx))));
                const int x1 = std::max(0, std::min(w - 1, x0 + 1));
                const float fx = static_cast<float>(std::max(0.0, std::min(1.0, sx - x0)));

                const size_t i00 = (static_cast<size_t>(y0) * w + x0) * 3;
                const size_t i10 = (static_cast<size_t>(y0) * w + x1) * 3;
                const size_t i01 = (static_cast<size_t>(y1) * w + x0) * 3;
                const size_t i11 = (static_cast<size_t>(y1) * w + x1) * 3;
                const size_t o = (static_cast<size_t>(y) * w + x) * 3;
                for (int c = 0; c < 3; ++c) {
                    const float top = src[i00 + c] * (1.0f - fx) + src[i10 + c] * fx;
                    const float bot = src[i01 + c] * (1.0f - fx) + src[i11 + c] * fx;
                    dst[o + c] = top * (1.0f - fy) + bot * fy;
                }
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 4. REAL-TIME VIDEO FILTER PIPELINE
 *    filter_type:
 *      0 = ACES Filmic Color Grade (p0=exposure, p1=contrast, p2=saturation, p3=vignette)
 *      1 = Separable Gaussian Blur (p0=sigma)
 *      2 = Unsharp Mask Sharpen    (p0=sigma, p1=amount)
 *      3 = Sobel Edge Magnitude    (p0=gain)
 * ============================================================================ */

AURA_API int aura_vid_filter_2d(
    const float* in_rgb,
    int w, int h,
    int filter_type,
    float p0, float p1, float p2, float p3,
    float* out_rgb) {
    if (!in_rgb || !out_rgb || w <= 0 || h <= 0) return -1;
    const size_t N = static_cast<size_t>(w) * h;
    const int nthr = get_nthreads();

    if (filter_type == 0) {
        // ACES Filmic + Exposure + Contrast + Saturation + Vignette
        const float exp_mult = std::pow(2.0f, p0);
        const float contrast = (p1 > 0.0f) ? p1 : 1.0f;
        const float sat = (p2 >= 0.0f) ? p2 : 1.0f;
        const float vig = clampf(p3, 0.0f, 1.0f);
        const float inv_w = 2.0f / std::max(1, w - 1);
        const float inv_h = 2.0f / std::max(1, h - 1);

        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int y = 0; y < h; ++y) {
            const float ny = y * inv_h - 1.0f;
            for (int x = 0; x < w; ++x) {
                const float nx = x * inv_w - 1.0f;
                const float vfac = 1.0f - vig * 0.5f * (nx * nx + ny * ny);
                const size_t k = (static_cast<size_t>(y) * w + x) * 3;
                float r = aces_tonemap(in_rgb[k + 0] * exp_mult);
                float g = aces_tonemap(in_rgb[k + 1] * exp_mult);
                float b = aces_tonemap(in_rgb[k + 2] * exp_mult);
                // Contrast around mid-gray 0.5
                r = (r - 0.5f) * contrast + 0.5f;
                g = (g - 0.5f) * contrast + 0.5f;
                b = (b - 0.5f) * contrast + 0.5f;
                // Saturation
                const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                r = (luma + (r - luma) * sat) * vfac;
                g = (luma + (g - luma) * sat) * vfac;
                b = (luma + (b - luma) * sat) * vfac;
                out_rgb[k + 0] = clampf(r, 0.0f, 1.0f);
                out_rgb[k + 1] = clampf(g, 0.0f, 1.0f);
                out_rgb[k + 2] = clampf(b, 0.0f, 1.0f);
            }
        }
        return 0;
    }

    if (filter_type == 1) {
        gaussian_blur_rgb(in_rgb, out_rgb, w, h, p0);
        return 0;
    }

    if (filter_type == 2) {
        std::vector<float> blur(3 * N);
        gaussian_blur_rgb(in_rgb, blur.data(), w, h, p0 > 0.0f ? p0 : 1.0f);
        const float amt = p1;
        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (size_t k = 0; k < 3 * N; ++k) {
            out_rgb[k] = clampf(in_rgb[k] + amt * (in_rgb[k] - blur[k]), 0.0f, 1.0f);
        }
        return 0;
    }

    if (filter_type == 3) {
        // Sobel edge magnitude
        const float gain = (p0 > 0.0f) ? p0 : 1.0f;
        std::vector<float> luma(N);
        for (size_t i = 0; i < N; ++i) {
            luma[i] = 0.299f * in_rgb[3 * i] + 0.587f * in_rgb[3 * i + 1] + 0.114f * in_rgb[3 * i + 2];
        }
        #pragma omp parallel for num_threads(nthr) schedule(static)
        for (int y = 0; y < h; ++y) {
            const int ym = std::max(0, y - 1), yp = std::min(h - 1, y + 1);
            for (int x = 0; x < w; ++x) {
                const int xm = std::max(0, x - 1), xp = std::min(w - 1, x + 1);
                const float tl = luma[ym * w + xm], tc = luma[ym * w + x], tr = luma[ym * w + xp];
                const float ml = luma[y * w + xm],                         mr = luma[y * w + xp];
                const float bl = luma[yp * w + xm], bc = luma[yp * w + x], br = luma[yp * w + xp];
                const float gx = -tl + tr - 2.0f * ml + 2.0f * mr - bl + br;
                const float gy = -tl - 2.0f * tc - tr + bl + 2.0f * bc + br;
                const float mag = clampf(std::sqrt(gx * gx + gy * gy) * gain, 0.0f, 1.0f);
                const size_t o = (static_cast<size_t>(y) * w + x) * 3;
                out_rgb[o + 0] = mag; out_rgb[o + 1] = mag; out_rgb[o + 2] = mag;
            }
        }
        return 0;
    }

    return -1;
}

}  // extern "C"
