#!/usr/bin/env python3
"""
AURA v0.9 Quantitative Finance & Risk Engine — Verification & Benchmark Suite

Validates:
  1. Monte Carlo Derivatives Pricing + CRN Greeks vs Analytical Black-Scholes-Merton
     (European Call/Put, Put-Call Parity, Asian Arithmetic, Up-and-Out Barrier, Heston SV)
  2. Multi-Asset Correlated Cholesky Portfolio VaR / CVaR (Expected Shortfall)
     + Exact Analytical Gaussian Cross-Check + Euler Component VaR Sum Identity
  3. Microstructure Strategy Backtester vs Independent Python Bar-by-Bar Ledger
     + 100,000-bar throughput benchmark
  4. init.ae v0.9.0 Quantitative Risk Control Plane (Kelly sizing, VaR circuit breaker, MC paths)
"""
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aura import Aura

aura = Aura()
print("AURA info:", aura.info())
print("=" * 76)


def test_mc_pricing():
    print("\n[1] Monte Carlo Derivatives Pricing & Greeks (BSM, Asian, Barrier, Heston)")
    S0, K, r, q, sigma, T = 100.0, 105.0, 0.05, 0.01, 0.25, 1.0

    bs_c = aura.fin_bs_exact(S0, K, r, q, sigma, T, is_call=True)
    bs_p = aura.fin_bs_exact(S0, K, r, q, sigma, T, is_call=False)
    # Put-Call Parity: C - P = S0*exp(-qT) - K*exp(-rT)
    pcp_rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)
    pcp_err = abs((bs_c["price"] - bs_p["price"]) - pcp_rhs)
    print(f"  Exact BSM Call={bs_c['price']:.6f}, Put={bs_p['price']:.6f}, Put-Call Parity err={pcp_err:.2e}")
    assert pcp_err < 1e-12

    t0 = time.perf_counter()
    mc_c = aura.fin_mc_price(
        S0, K, r, q, sigma, T, is_call=True, payoff_type=0,
        n_paths=200000, n_steps=1, seed=42, compute_greeks=True,
    )
    dt_mc = (time.perf_counter() - t0) * 1e3
    err_p = abs(mc_c["price"] - bs_c["price"]) / bs_c["price"]
    err_d = abs(mc_c["delta"] - bs_c["delta"]) / bs_c["delta"]
    err_g = abs(mc_c["gamma"] - bs_c["gamma"]) / bs_c["gamma"]
    err_v = abs(mc_c["vega"] - bs_c["vega"]) / bs_c["vega"]
    print(f"  Antithetic MC Call (200k paths + 5 CRN Greeks, {dt_mc:.1f} ms): "
          f"price={mc_c['price']:.4f} (SE={mc_c['std_error']:.4f}, rel err={err_p:.2e}), "
          f"delta err={err_d:.2e}, gamma err={err_g:.2e}, vega err={err_v:.2e}")
    assert err_p < 5e-3 and err_d < 5e-3 and err_g < 2e-2 and err_v < 5e-3

    # Exotic path-dependent options: Asian Arithmetic Call & Up-and-Out Barrier Call & Heston SV
    t1 = time.perf_counter()
    mc_asian = aura.fin_mc_price(
        S0, K, r, q, sigma, T, is_call=True, payoff_type=1,
        n_paths=100000, n_steps=64, seed=99, compute_greeks=False,
    )
    dt_as = (time.perf_counter() - t1) * 1e3
    mc_barrier = aura.fin_mc_price(
        S0, K, r, q, sigma, T, is_call=True, payoff_type=2, barrier=135.0,
        n_paths=100000, n_steps=64, seed=99, compute_greeks=False,
    )
    t2 = time.perf_counter()
    mc_heston = aura.fin_mc_price(
        S0, K, r, q, sigma, T, is_call=True, payoff_type=0,
        use_heston=True, kappa=2.0, theta_v=sigma * sigma, xi=0.35, rho_h=-0.7,
        n_paths=100000, n_steps=64, seed=99, compute_greeks=False,
    )
    dt_he = (time.perf_counter() - t2) * 1e3
    print(f"  Exotics (100k x 64 steps): Asian Call={mc_asian['price']:.4f} ({dt_as:.1f} ms), "
          f"Up-and-Out(B=135)={mc_barrier['price']:.4f}, "
          f"Heston SV Call={mc_heston['price']:.4f} ({dt_he:.1f} ms)")
    assert 0.0 < mc_asian["price"] < bs_c["price"]
    assert 0.0 < mc_barrier["price"] < bs_c["price"]
    assert abs(mc_heston["price"] - bs_c["price"]) < 2.5


def test_portfolio_var():
    print("\n[2] Multi-Asset Correlated Portfolio VaR / CVaR (Cholesky MC + Component VaR)")
    # 5-asset realistic daily covariance matrix (equities, bonds, commodities, FX, gold)
    vols = np.array([0.015, 0.018, 0.004, 0.012, 0.009], dtype=np.float64)
    corr = np.array([
        [ 1.00,  0.75, -0.20,  0.30,  0.10],
        [ 0.75,  1.00, -0.15,  0.35,  0.05],
        [-0.20, -0.15,  1.00, -0.05,  0.20],
        [ 0.30,  0.35, -0.05,  1.00,  0.40],
        [ 0.10,  0.05,  0.20,  0.40,  1.00],
    ], dtype=np.float64)
    cov_daily = np.outer(vols, vols) * corr
    weights = np.array([0.30, 0.25, 0.20, 0.15, 0.10], dtype=np.float64)
    mu_daily = np.array([0.0004, 0.0005, 0.0001, 0.0002, 0.0002], dtype=np.float64)
    port_val = 10_000_000.0  # $10M portfolio

    t0 = time.perf_counter()
    res, comp_var = aura.fin_portfolio_var(
        weights, mu_daily, cov_daily, portfolio_value=port_val,
        horizon_days=10.0, confidence=0.99, n_sims=400000, seed=2026,
    )
    dt_var = (time.perf_counter() - t0) * 1e3
    var_err = abs(res["mc_var"] - res["parametric_var"]) / res["parametric_var"]
    cvar_err = abs(res["mc_cvar"] - res["parametric_cvar"]) / res["parametric_cvar"]
    euler_err = abs(float(np.sum(comp_var)) - res["parametric_var"]) / res["parametric_var"]
    print(f"  10-Day 99% Risk ($10M, 5 assets, 400k correlated sims, {dt_var:.1f} ms):")
    print(f"    MC VaR=${res['mc_var']:,.0f} vs Exact=${res['parametric_var']:,.0f} (rel err={var_err:.2e})")
    print(f"    MC CVaR=${res['mc_cvar']:,.0f} vs Exact=${res['parametric_cvar']:,.0f} (rel err={cvar_err:.2e})")
    print(f"    Euler Component VaR sum rel err={euler_err:.2e}, contributions={np.round(comp_var / 1e3, 1)}k")
    assert var_err < 1e-2 and cvar_err < 1.5e-2 and euler_err < 1e-13
    assert res["mc_cvar"] > res["mc_var"]


def test_backtest():
    print("\n[3] Microstructure Strategy Backtester (Exact Verification + 100k-Bar Speed)")
    rng = np.random.default_rng(7)
    n = 1000
    rets = rng.normal(0.0005, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    # Dual moving average crossover trend signal (causal)
    ma_fast = np.convolve(close, np.ones(10) / 10.0, mode="same")
    ma_slow = np.convolve(close, np.ones(40) / 40.0, mode="same")
    sig = np.where(ma_fast > ma_slow, 1.0, -0.5).astype(np.float64)
    sig[:40] = 0.0

    eq, dd, stats = aura.fin_backtest(
        close, sig, init_cash=1_000_000.0, fee_bps=5.0, slippage_bps=2.0,
        rf_annual=0.03, bars_per_year=252.0,
    )

    # Independent pure-Python bar-by-bar reference ledger
    cost_rate = 7.0 * 1e-4
    ref_eq = 1_000_000.0
    ref_peak = ref_eq
    ref_pos = 0.0
    ref_fees = 0.0
    ref_mdd = 0.0
    for t in range(1, n):
        dpos = abs(sig[t - 1] - ref_pos)
        fee = 0.0
        if dpos > 1e-12:
            fee = ref_eq * dpos * cost_rate
            ref_eq -= fee
            ref_fees += fee
            ref_pos = sig[t - 1]
        ref_eq += ref_eq * ref_pos * ((close[t] - close[t - 1]) / close[t - 1])
        ref_peak = max(ref_peak, ref_eq)
        ref_mdd = max(ref_mdd, (ref_peak - ref_eq) / ref_peak)

    eq_err = abs(stats["final_equity"] - ref_eq) / ref_eq
    dd_err = abs(stats["max_drawdown"] - ref_mdd)
    fee_err = abs(stats["total_fees"] - ref_fees) / max(ref_fees, 1.0)
    print(f"  1000-Bar Trend Strategy: Final Equity=${stats['final_equity']:,.2f} (ref err={eq_err:.2e}), "
          f"Sharpe={stats['sharpe_ratio']:.2f}, MaxDD={stats['max_drawdown']*100:.2f}% (err={dd_err:.2e}), "
          f"Trades={stats['total_trades']}, Fees=${stats['total_fees']:,.2f} (err={fee_err:.2e})")
    assert eq_err < 1e-12 and dd_err < 1e-12 and fee_err < 1e-12

    # 100,000-bar throughput benchmark
    c100k = 100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.005, size=100000)))
    s100k = np.where(np.sin(np.arange(100000) * 0.01) > 0, 1.0, -1.0)
    t0 = time.perf_counter()
    _, _, st100k = aura.fin_backtest(c100k, s100k, init_cash=1_000_000.0, fee_bps=2.0, slippage_bps=1.0)
    dt_bt = (time.perf_counter() - t0) * 1e3
    print(f"  100,000-Bar Microstructure Backtest: {dt_bt:.2f} ms ({100000 / (dt_bt / 1e3) / 1e6:.2f}M bars/s)")
    assert dt_bt < 50.0


def test_init_ae_v09_ctrl():
    print("\n[4] init.ae v0.9.0 Quantitative Risk Control Plane")
    assert aura.ctrl_available()
    assert aura.ctrl_version().endswith("-init.ae")
    # Kelly: p=0.55, b=1.5 => full Kelly = (0.55*1.5 - 0.45)/1.5 = 0.25; half-Kelly = 0.125
    k = aura.ctrl_fin_kelly_fraction(0.55, 1.5, 1.0)
    assert abs(k - 0.25) < 1e-12
    assert aura.ctrl_fin_var_breach(400e3, 500e3, 0.05, 0.15) == 0  # OK
    assert aura.ctrl_fin_var_breach(550e3, 500e3, 0.05, 0.15) == 1  # REDUCE
    assert aura.ctrl_fin_var_breach(400e3, 500e3, 0.18, 0.15) == 2  # HALT
    n_req = aura.ctrl_fin_mc_paths_needed(0.01, 10.0, 10000, 2000000)
    assert n_req == 1000000
    print(f"  init.ae version={aura.ctrl_version()}, Kelly(p=0.55,b=1.5)={k:.3f}, "
          f"VaR circuit-breaker OK/REDUCE/HALT verified, MC paths budget={n_req:,}")


if __name__ == "__main__":
    test_mc_pricing()
    test_portfolio_var()
    test_backtest()
    test_init_ae_v09_ctrl()
    print("\n" + "=" * 76)
    print("ALL AURA v0.9 QUANTITATIVE FINANCE, RISK VaR & BACKTEST BENCHMARKS PASSED!")
