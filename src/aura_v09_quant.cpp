/*
 * AURA v0.9 Quantitative Finance & Risk Engine
 *
 * 1. aura_fin_bs_exact      : Closed-form Black-Scholes-Merton price + Greeks
 * 2. aura_fin_mc_price      : OpenMP Antithetic Monte Carlo pricer
 *                             (European, Asian Arithmetic, Up/Down-and-Out Barrier;
 *                              GBM & Heston Stochastic Volatility + CRN Greeks)
 * 3. aura_fin_portfolio_var : Multi-Asset Correlated Cholesky MC VaR / CVaR (ES)
 *                             + Analytical Gaussian VaR/CVaR + Euler Component VaR
 *                             (reuses AURA v0.4 aura_dcholesky)
 * 4. aura_fin_backtest      : Fast FP64 Microstructure Backtester (fees, slippage,
 *                             equity/drawdown curve, Sharpe/Sortino/Calmar/WinRate/PF)
 *
 * Zero external dependencies, FP64, OpenMP-parallel, C99 ABI.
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

static constexpr double kPi = 3.1415926535897932384626433832795;
static constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
static constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

static inline int get_nthreads() {
    aura_info_t info;
    aura_info(&info);
    return info.active_threads > 0 ? info.active_threads : 1;
}

static inline double norm_pdf(double x) {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

static inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

/* Acklam rational approximation to inverse standard normal CDF (accuracy ~1.15e-9) */
static double norm_inv_cdf(double p) {
    if (p <= 0.0) return -1e9;
    if (p >= 1.0) return 1e9;
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    const double plow = 0.02425, phigh = 1.0 - plow;
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p > phigh) {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

/* SplitMix64 + Xoshiro256** + Box-Muller for high-quality parallel FP64 Gaussians */
struct RNG64 {
    uint64_t s[4];
    bool has_spare = false;
    double spare = 0.0;

    explicit RNG64(uint64_t seed) {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 4; ++i) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
            z += 0x9e3779b97f4a7c15ULL;
        }
    }

    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    inline uint64_t next_u64() {
        const uint64_t res = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return res;
    }

    inline double next_u01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline double next_normal() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = std::max(1e-15, next_u01());
        double u2 = next_u01();
        double mag = std::sqrt(-2.0 * std::log(u1));
        double ang = 2.0 * kPi * u2;
        spare = mag * std::sin(ang);
        has_spare = true;
        return mag * std::cos(ang);
    }
};

static double mc_price_core(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call, int payoff_type, double barrier,
    int use_heston, double kappa, double theta_v, double xi, double rho_h,
    int n_paths, int n_steps, uint64_t seed,
    double* out_se) {
    const int n_pairs = std::max(1, n_paths / 2);
    const int steps = (payoff_type == 0 && !use_heston) ? 1 : std::max(1, n_steps);
    const double dt = T / steps;
    const double sqrt_dt = std::sqrt(dt);
    const double disc = std::exp(-r * T);
    const double drift = (r - q - 0.5 * sigma * sigma) * dt;
    const double vol_dt = sigma * sqrt_dt;
    const double sqrt_1mrho2 = std::sqrt(std::max(0.0, 1.0 - rho_h * rho_h));

    auto payoff_val = [&](double S_T, double S_avg, bool knocked) -> double {
        if (knocked) return 0.0;
        const double ref = (payoff_type == 1) ? S_avg : S_T;
        const double diff = is_call ? (ref - K) : (K - ref);
        return (diff > 0.0) ? diff : 0.0;
    };

    double sum_y = 0.0;
    double sum_y2 = 0.0;
    const int nthr = get_nthreads();

    #pragma omp parallel num_threads(nthr) reduction(+:sum_y, sum_y2)
    {
        #pragma omp for schedule(static)
        for (int p = 0; p < n_pairs; ++p) {
            RNG64 rng(seed + static_cast<uint64_t>(p) * 1000003ULL);
            double s_pos = S0, s_neg = S0;
            double v_pos = sigma * sigma, v_neg = sigma * sigma;
            double sum_pos = 0.0, sum_neg = 0.0;
            bool ko_pos = false, ko_neg = false;

            for (int st = 0; st < steps; ++st) {
                const double z1 = rng.next_normal();
                if (!use_heston) {
                    s_pos *= std::exp(drift + vol_dt * z1);
                    s_neg *= std::exp(drift - vol_dt * z1);
                } else {
                    const double z2 = rng.next_normal();
                    const double wv_p = rho_h * z1 + sqrt_1mrho2 * z2;
                    const double wv_n = -wv_p;
                    const double vp = std::max(0.0, v_pos);
                    const double vn = std::max(0.0, v_neg);
                    s_pos *= std::exp((r - q - 0.5 * vp) * dt + std::sqrt(vp) * sqrt_dt * z1);
                    s_neg *= std::exp((r - q - 0.5 * vn) * dt - std::sqrt(vn) * sqrt_dt * z1);
                    v_pos = vp + kappa * (theta_v - vp) * dt + xi * std::sqrt(vp) * sqrt_dt * wv_p;
                    v_neg = vn + kappa * (theta_v - vn) * dt + xi * std::sqrt(vn) * sqrt_dt * wv_n;
                }
                sum_pos += s_pos;
                sum_neg += s_neg;
                if (payoff_type == 2) { // Up-and-Out
                    if (s_pos >= barrier) ko_pos = true;
                    if (s_neg >= barrier) ko_neg = true;
                } else if (payoff_type == 3) { // Down-and-Out
                    if (s_pos <= barrier) ko_pos = true;
                    if (s_neg <= barrier) ko_neg = true;
                }
            }
            const double p1 = disc * payoff_val(s_pos, sum_pos / steps, ko_pos);
            const double p2 = disc * payoff_val(s_neg, sum_neg / steps, ko_neg);
            const double pair_avg = 0.5 * (p1 + p2);
            sum_y += pair_avg;
            sum_y2 += pair_avg * pair_avg;
        }
    }

    const double mean = sum_y / n_pairs;
    const double var = std::max(0.0, sum_y2 / n_pairs - mean * mean);
    if (out_se) *out_se = std::sqrt(var / n_pairs);
    return mean;
}

}  // namespace

extern "C" {

/* ============================================================================
 * 1. ANALYTICAL BLACK-SCHOLES-MERTON + MONTE CARLO PRICER WITH GREEKS
 * ============================================================================ */

AURA_API int aura_fin_bs_exact(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call,
    aura_fin_greeks_t* out) {
    if (!out || S0 <= 0.0 || K <= 0.0 || sigma <= 0.0 || T <= 0.0) return -1;
    const double sqrtT = std::sqrt(T);
    const double d1 = (std::log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
    const double d2 = d1 - sigma * sqrtT;
    const double df_r = std::exp(-r * T);
    const double df_q = std::exp(-q * T);
    const double pdf1 = norm_pdf(d1);

    if (is_call) {
        const double N1 = norm_cdf(d1), N2 = norm_cdf(d2);
        out->price = S0 * df_q * N1 - K * df_r * N2;
        out->delta = df_q * N1;
        out->theta = -(S0 * df_q * pdf1 * sigma) / (2.0 * sqrtT) - r * K * df_r * N2 + q * S0 * df_q * N1;
        out->rho   = K * T * df_r * N2;
    } else {
        const double Nm1 = norm_cdf(-d1), Nm2 = norm_cdf(-d2);
        out->price = K * df_r * Nm2 - S0 * df_q * Nm1;
        out->delta = -df_q * Nm1;
        out->theta = -(S0 * df_q * pdf1 * sigma) / (2.0 * sqrtT) + r * K * df_r * Nm2 - q * S0 * df_q * Nm1;
        out->rho   = -K * T * df_r * Nm2;
    }
    out->gamma = (df_q * pdf1) / (S0 * sigma * sqrtT);
    out->vega  = S0 * df_q * pdf1 * sqrtT;
    out->std_error = 0.0;
    return 0;
}

AURA_API int aura_fin_mc_price(
    double S0, double K, double r, double q, double sigma, double T,
    int is_call,
    int payoff_type,
    double barrier,
    int use_heston,
    double kappa, double theta_v, double xi, double rho_h,
    int n_paths, int n_steps,
    uint64_t seed,
    int compute_greeks,
    aura_fin_greeks_t* out) {
    if (!out || S0 <= 0.0 || K <= 0.0 || sigma <= 0.0 || T <= 0.0 || n_paths <= 0) return -1;
    std::memset(out, 0, sizeof(*out));
    double se = 0.0;
    const double p0 = mc_price_core(
        S0, K, r, q, sigma, T, is_call, payoff_type, barrier,
        use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, &se);
    out->price = p0;
    out->std_error = se;

    if (compute_greeks) {
        // Common Random Numbers (CRN) central finite differences for smooth Greeks
        const double dS = S0 * 1e-2;
        const double p_up = mc_price_core(S0 + dS, K, r, q, sigma, T, is_call, payoff_type, barrier,
                                          use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        const double p_dn = mc_price_core(S0 - dS, K, r, q, sigma, T, is_call, payoff_type, barrier,
                                          use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        out->delta = (p_up - p_dn) / (2.0 * dS);
        out->gamma = (p_up - 2.0 * p0 + p_dn) / (dS * dS);

        const double dsig = 1e-3;
        const double pv_up = mc_price_core(S0, K, r, q, sigma + dsig, T, is_call, payoff_type, barrier,
                                           use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        const double pv_dn = mc_price_core(S0, K, r, q, std::max(1e-4, sigma - dsig), T, is_call, payoff_type, barrier,
                                           use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        out->vega = (pv_up - pv_dn) / (2.0 * dsig);

        const double dr = 1e-4;
        const double pr_up = mc_price_core(S0, K, r + dr, q, sigma, T, is_call, payoff_type, barrier,
                                           use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        const double pr_dn = mc_price_core(S0, K, r - dr, q, sigma, T, is_call, payoff_type, barrier,
                                           use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        out->rho = (pr_up - pr_dn) / (2.0 * dr);

        const double dT = std::min(1e-3, 0.05 * T);
        const double pt_dn = mc_price_core(S0, K, r, q, sigma, T - dT, is_call, payoff_type, barrier,
                                           use_heston, kappa, theta_v, xi, rho_h, n_paths, n_steps, seed, nullptr);
        out->theta = (pt_dn - p0) / dT;
    }
    return 0;
}

/* ============================================================================
 * 2. MULTI-ASSET PORTFOLIO VaR / CVaR (CHOLESKY MC + COMPONENT VaR)
 * ============================================================================ */

AURA_API int aura_fin_portfolio_var(
    int n_assets,
    const double* weights,
    const double* mu_daily,
    const double* cov_daily,
    double portfolio_value,
    double horizon_days,
    double confidence,
    int n_sims,
    uint64_t seed,
    aura_fin_var_result_t* out_res,
    double* out_component_var) {
    if (n_assets <= 0 || !weights || !mu_daily || !cov_daily || !out_res ||
        portfolio_value <= 0.0 || horizon_days <= 0.0 || confidence <= 0.5 || confidence >= 1.0)
        return -1;

    // 1. Scale mean & covariance to horizon
    std::vector<double> cov_h(static_cast<size_t>(n_assets) * n_assets);
    std::vector<double> mu_h(n_assets);
    for (int i = 0; i < n_assets; ++i) {
        mu_h[i] = mu_daily[i] * horizon_days;
        for (int j = 0; j < n_assets; ++j) {
            cov_h[static_cast<size_t>(i) * n_assets + j] = cov_daily[static_cast<size_t>(i) * n_assets + j] * horizon_days;
        }
    }

    // 2. Analytical Gaussian Portfolio Mean, Vol, Parametric VaR/CVaR, and Euler Component VaR
    double port_mu = 0.0, port_var = 0.0;
    std::vector<double> cov_w(n_assets, 0.0);
    for (int i = 0; i < n_assets; ++i) {
        port_mu += weights[i] * mu_h[i];
        double cw = 0.0;
        for (int j = 0; j < n_assets; ++j) {
            cw += cov_h[static_cast<size_t>(i) * n_assets + j] * weights[j];
        }
        cov_w[i] = cw;
        port_var += weights[i] * cw;
    }
    const double port_vol = std::sqrt(std::max(0.0, port_var));
    const double z_alpha = norm_inv_cdf(confidence);
    const double param_var = portfolio_value * (-port_mu + z_alpha * port_vol);
    const double param_cvar = portfolio_value * (-port_mu + (norm_pdf(z_alpha) / (1.0 - confidence)) * port_vol);

    if (out_component_var) {
        // Euler decomposition of Parametric VaR: sum_i comp_var[i] == param_var
        for (int i = 0; i < n_assets; ++i) {
            const double marg_vol = (port_vol > 1e-18) ? (cov_w[i] / port_vol) : 0.0;
            out_component_var[i] = portfolio_value * weights[i] * (-mu_h[i] + z_alpha * marg_vol);
        }
    }

    // 3. Cholesky decomposition L * L^T = cov_h via AURA v0.4 aura_dcholesky
    std::vector<double> L(static_cast<size_t>(n_assets) * n_assets, 0.0);
    int rc = aura_dcholesky(cov_h.data(), L.data(), n_assets);
    if (rc != 0) return rc;

    // 4. Antithetic correlated Monte Carlo loss simulation
    const int n_pairs = std::max(100, n_sims / 2);
    const int total_sims = 2 * n_pairs;
    std::vector<double> losses(total_sims, 0.0);
    const int nthr = get_nthreads();

    #pragma omp parallel num_threads(nthr)
    {
        std::vector<double> z(n_assets);
        #pragma omp for schedule(static)
        for (int s = 0; s < n_pairs; ++s) {
            RNG64 rng(seed + static_cast<uint64_t>(s) * 2654435761ULL);
            for (int i = 0; i < n_assets; ++i) z[i] = rng.next_normal();
            double ret_pos = 0.0, ret_neg = 0.0;
            for (int i = 0; i < n_assets; ++i) {
                double lz = 0.0;
                const size_t row = static_cast<size_t>(i) * n_assets;
                for (int j = 0; j <= i; ++j) lz += L[row + j] * z[j];
                ret_pos += weights[i] * (mu_h[i] + lz);
                ret_neg += weights[i] * (mu_h[i] - lz);
            }
            losses[2 * s + 0] = -portfolio_value * ret_pos;
            losses[2 * s + 1] = -portfolio_value * ret_neg;
        }
    }

    // 5. Quantile (VaR) and Tail Mean (CVaR / Expected Shortfall) via O(N) nth_element
    const int k_idx = std::min(total_sims - 1, std::max(0, static_cast<int>(std::floor(confidence * total_sims))));
    std::nth_element(losses.begin(), losses.begin() + k_idx, losses.end());
    const double mc_var = losses[k_idx];
    double tail_sum = 0.0;
    int tail_cnt = 0;
    for (int i = k_idx; i < total_sims; ++i) {
        tail_sum += losses[i];
        ++tail_cnt;
    }
    const double mc_cvar = (tail_cnt > 0) ? (tail_sum / tail_cnt) : mc_var;

    out_res->mc_var = mc_var;
    out_res->mc_cvar = mc_cvar;
    out_res->parametric_var = param_var;
    out_res->parametric_cvar = param_cvar;
    out_res->portfolio_mean = portfolio_value * port_mu;
    out_res->portfolio_vol = portfolio_value * port_vol;
    return 0;
}

/* ============================================================================
 * 3. FAST FP64 MICROSTRUCTURE STRATEGY BACKTESTER
 * ============================================================================ */

AURA_API int aura_fin_backtest(
    int n_bars,
    const double* close,
    const double* target_pos,
    double init_cash,
    double fee_bps,
    double slippage_bps,
    double rf_annual,
    double bars_per_year,
    double* out_equity,
    double* out_drawdown,
    aura_fin_bt_stats_t* out_stats) {
    if (n_bars < 2 || !close || !target_pos || init_cash <= 0.0 || bars_per_year <= 0.0) return -1;

    const double cost_rate = (fee_bps + slippage_bps) * 1e-4;
    double equity = init_cash;
    double peak = init_cash;
    double cur_pos = 0.0;
    double total_fees = 0.0;
    int total_trades = 0;

    std::vector<double> bar_rets(n_bars - 1, 0.0);
    double max_dd = 0.0;
    int win_bars = 0, active_bars = 0;
    double gross_profit = 0.0, gross_loss = 0.0;

    if (out_equity) out_equity[0] = equity;
    if (out_drawdown) out_drawdown[0] = 0.0;

    for (int t = 1; t < n_bars; ++t) {
        // Rebalance at bar t-1 close to target_pos[t-1] (causal: no look-ahead bias!)
        const double desired = target_pos[t - 1];
        const double dpos = std::fabs(desired - cur_pos);
        double fee = 0.0;
        if (dpos > 1e-12) {
            fee = equity * dpos * cost_rate;
            equity -= fee;
            total_fees += fee;
            ++total_trades;
            cur_pos = desired;
        }
        const double px_prev = close[t - 1];
        const double px_curr = close[t];
        const double asset_ret = (px_prev > 0.0) ? ((px_curr - px_prev) / px_prev) : 0.0;
        const double prev_eq = equity + fee; // equity before bar's fee & return
        const double pnl = equity * cur_pos * asset_ret;
        equity += pnl;
        if (equity < 0.0) equity = 0.0;

        const double bar_r = (prev_eq > 0.0) ? ((equity - prev_eq) / prev_eq) : 0.0;
        bar_rets[t - 1] = bar_r;

        if (std::fabs(cur_pos) > 1e-12) {
            ++active_bars;
            const double net_pnl = pnl - fee;
            if (net_pnl > 0.0) {
                ++win_bars;
                gross_profit += net_pnl;
            } else if (net_pnl < 0.0) {
                gross_loss += -net_pnl;
            }
        }

        if (equity > peak) peak = equity;
        const double dd = (peak > 0.0) ? ((peak - equity) / peak) : 0.0;
        if (dd > max_dd) max_dd = dd;

        if (out_equity) out_equity[t] = equity;
        if (out_drawdown) out_drawdown[t] = dd;
    }

    if (out_stats) {
        const int nr = n_bars - 1;
        const double rf_bar = rf_annual / bars_per_year;
        double sum_r = 0.0, sum_ex = 0.0;
        for (double r : bar_rets) {
            sum_r += r;
            sum_ex += (r - rf_bar);
        }
        const double mean_r = sum_r / nr;
        const double mean_ex = sum_ex / nr;
        double var_r = 0.0, down_var = 0.0;
        for (double r : bar_rets) {
            const double d = r - mean_r;
            var_r += d * d;
            const double ex = r - rf_bar;
            if (ex < 0.0) down_var += ex * ex;
        }
        const double std_r = (nr > 1) ? std::sqrt(var_r / (nr - 1)) : 0.0;
        const double down_std = std::sqrt(down_var / nr);

        const double total_ret = (equity - init_cash) / init_cash;
        const double years = static_cast<double>(nr) / bars_per_year;
        const double cagr = (equity > 0.0 && years > 0.0) ? (std::pow(equity / init_cash, 1.0 / years) - 1.0) : -1.0;
        const double ann_vol = std_r * std::sqrt(bars_per_year);
        const double sharpe = (std_r > 1e-15) ? ((mean_ex / std_r) * std::sqrt(bars_per_year)) : 0.0;
        const double sortino = (down_std > 1e-15) ? ((mean_ex / down_std) * std::sqrt(bars_per_year)) : 0.0;
        const double calmar = (max_dd > 1e-12) ? (cagr / max_dd) : 0.0;

        out_stats->final_equity = equity;
        out_stats->total_return = total_ret;
        out_stats->cagr = cagr;
        out_stats->annual_vol = ann_vol;
        out_stats->sharpe_ratio = sharpe;
        out_stats->sortino_ratio = sortino;
        out_stats->calmar_ratio = calmar;
        out_stats->max_drawdown = max_dd;
        out_stats->win_rate = (active_bars > 0) ? (static_cast<double>(win_bars) / active_bars) : 0.0;
        out_stats->profit_factor = (gross_loss > 1e-15) ? (gross_profit / gross_loss) : (gross_profit > 0.0 ? 1e9 : 0.0);
        out_stats->total_fees = total_fees;
        out_stats->total_trades = total_trades;
    }
    return 0;
}

}  // extern "C"
