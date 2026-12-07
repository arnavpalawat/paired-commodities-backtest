"""Compare all 5 variants honestly — no costs, with costs, and walk-forward."""
import logging
import warnings
logging.basicConfig(level=logging.WARNING)
warnings.filterwarnings("ignore")

from src.data import load_all_data, load_config
from src.spread import (
    build_spread_frame, compute_log_prices,
    rolling_ols_hedge_ratio, compute_halflife, engle_granger_full,
    rolling_cointegration,
)
from src.fair_value import compute_all_fair_values
from src.variants import ALL_VARIANTS, run_all_variants, compare_variants
from src.costs import CostModel
from src.walk_forward import run_walk_forward, summarize_walk_forward
import pandas as pd
import numpy as np

cfg = load_config()
prices, risk_free = load_all_data(cfg)

# OVX
ovx = None
try:
    from src.data import download_equity_prices
    from src import ROOT
    cache_dir = ROOT / cfg["data"]["cache_dir"]
    fmt = cfg["data"].get("cache_format", "parquet")
    ovx_df = download_equity_prices(
        ["^OVX"], cfg["data"]["start_date"],
        cfg["data"].get("end_date"), cache_dir, fmt,
    )
    ovx_col = "OVX" if "OVX" in ovx_df.columns else "^OVX"
    if ovx_col in ovx_df.columns:
        ovx = ovx_df[ovx_col]
except Exception:
    pass

spread_frame = build_spread_frame(prices, cfg)
log_prices = compute_log_prices(prices)
hedge_params = rolling_ols_hedge_ratio(log_prices, cfg["spread"]["ols_window"])
fair_values = compute_all_fair_values(prices, hedge_params, cfg["fair_value"]["lookbacks"])

# ===== COINTEGRATION REALITY CHECK =====
print("=" * 70)
print("REALITY CHECK: IS THIS STRATEGY BUILT ON SOLID GROUND?")
print("=" * 70)

coint = engle_granger_full(log_prices, 0.05)
print(f"\nFull-period cointegration: p={coint['p_value']:.4f} ({'YES' if coint['cointegrated'] else 'NO'})")

# Rolling cointegration
rolling_coint = rolling_cointegration(log_prices, window=252, alpha=0.05)
pct_coint = rolling_coint["is_cointegrated"].dropna().mean() * 100
print(f"Rolling 1-year cointegration: cointegrated {pct_coint:.0f}% of the time")

hl = compute_halflife(spread_frame["spread"].dropna())
print(f"Half-life: {hl['half_life_days']:.1f} days")
print(f"Verdict: {hl['verdict']}")

# ===== ALL VARIANTS — NO COSTS =====
print("\n" + "=" * 70)
print("ALL VARIANTS — NO TRANSACTION COSTS")
print("=" * 70)

results_nc = run_all_variants(spread_frame, prices, fair_values, risk_free, cfg, ovx)

print(f"\n{'Variant':<25} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'WinRate':>8} {'AvgP&L':>10} {'AvgDays':>8}")
print("-" * 94)
for name in ["A_wti_short_dated", "B_both_legs_options", "C_halflife_expiry",
             "D_breakeven_filter", "E_futures_baseline"]:
    if name not in results_nc:
        continue
    eq, trades, m = results_nc[name]
    print(
        f"{name:<25} {m.get('total_return', 0):>9.1%} "
        f"{m.get('sharpe_ratio', 0):>8.2f} "
        f"{m.get('max_drawdown', 0):>7.1%} "
        f"{m.get('num_trades', 0):>7} "
        f"{m.get('win_rate', 0):>7.1%} "
        f"${m.get('avg_pnl_per_trade', 0):>9,.0f} "
        f"{m.get('avg_days_in_trade', 0):>8.0f}"
    )

# ===== DEEPER LOOK AT EACH =====
print("\n" + "=" * 70)
print("DEEPER ANALYSIS")
print("=" * 70)

for name in ["A_wti_short_dated", "B_both_legs_options", "C_halflife_expiry",
             "D_breakeven_filter", "E_futures_baseline"]:
    if name not in results_nc:
        continue
    eq, trades, m = results_nc[name]
    pv = eq["portfolio_value"]

    print(f"\n--- {name} ---")

    # Yearly returns
    yearly = eq["portfolio_value"].resample("YE").agg(["first", "last"])
    yearly["ret"] = (yearly["last"] / yearly["first"]) - 1
    pos_years = (yearly["ret"] > 0).sum()
    neg_years = (yearly["ret"] < 0).sum()
    print(f"  Positive years: {pos_years}, Negative years: {neg_years}")

    # Worst year
    if len(yearly) > 0:
        worst = yearly["ret"].idxmin()
        best = yearly["ret"].idxmax()
        print(f"  Best year: {best.year} ({yearly.loc[best, 'ret']:.1%})")
        print(f"  Worst year: {worst.year} ({yearly.loc[worst, 'ret']:.1%})")

    # Ending capital
    print(f"  ${100_000:,.0f} -> ${pv.iloc[-1]:,.0f}")

    # For option variants: convergence analysis
    if hasattr(trades[0], "fair_cl_at_signal") if trades else False:
        closed = [t for t in trades if t.closed and t.cl_at_expiry is not None]
        reached = sum(
            1 for t in closed if (
                (t.direction == "bull_call" and t.cl_at_expiry >= t.fair_cl_at_signal)
                or (t.direction == "bear_put" and t.cl_at_expiry <= t.fair_cl_at_signal)
            )
        )
        n = len(closed)
        if n > 0:
            print(f"  WTI reached fair value: {reached}/{n} ({reached/n*100:.0f}%)")

            # Which leg converged?
            bull = [t for t in closed if t.direction == "bull_call"]
            bear = [t for t in closed if t.direction == "bear_put"]
            if bull:
                bull_w = sum(1 for t in bull if t.gross_pnl and t.gross_pnl > 0)
                print(f"  Bull calls: {bull_w}/{len(bull)} wins ({bull_w/len(bull)*100:.0f}%)")
            if bear:
                bear_w = sum(1 for t in bear if t.gross_pnl and t.gross_pnl > 0)
                print(f"  Bear puts:  {bear_w}/{len(bear)} wins ({bear_w/len(bear)*100:.0f}%)")

# ===== WALK-FORWARD =====
print("\n" + "=" * 70)
print("WALK-FORWARD VALIDATION (out-of-sample)")
print("=" * 70)

cost_model = CostModel.from_config(cfg)
print(f"\nTrain: {cfg['walk_forward']['train_window_days']}d, "
      f"Test: {cfg['walk_forward']['test_window_days']}d, "
      f"Step: {cfg['walk_forward']['step_days']}d\n")

print(f"{'Variant':<25} {'MeanSharpe':>11} {'StdSharpe':>10} {'%Profitable':>12} {'MeanDD':>8}")
print("-" * 70)

for VariantClass in ALL_VARIANTS:
    name = VariantClass.name
    try:
        wf_df = run_walk_forward(
            spread_frame, prices, fair_values, risk_free, cfg,
            variant_factory=VariantClass, gvz=ovx, cost_model=cost_model,
        )
        s = summarize_walk_forward(wf_df)
        print(
            f"{name:<25} "
            f"{s['mean_sharpe']:>11.2f} "
            f"{s['std_sharpe']:>10.2f} "
            f"{s['pct_profitable_windows']:>11.0%} "
            f"{s['mean_max_drawdown']:>7.1%}"
        )
    except Exception as e:
        print(f"{name:<25} FAILED: {e}")

# ===== VERDICT =====
print("\n" + "=" * 70)
print("VERDICT")
print("=" * 70)
print("""
Key findings:

1. COINTEGRATION: WTI and Brent crude oil spread dynamics.
   The relationship holds {pct:.0f}% of the time in rolling windows.
   The WTI-Brent spread is a well-known macro trade.

2. HALF-LIFE vs OPTION EXPIRY: The {hl:.0f}-day half-life indicates
   how quickly the spread typically mean-reverts.
   Short-dated options (14-45 DTE) may or may not align.
   The half-life-matched variant (C, 60-120 DTE) adjusts for this.

3. CONVERGENCE: When the spread closes, examine whether
   WTI moved to Brent or Brent moved to WTI.
   A WTI-only trade captures only one side of convergence.

4. OPTIONS vs FUTURES: Vertical spreads provide defined risk
   but theta decay works against the position while waiting
   for convergence. Compare with the futures baseline (E).
""".format(pct=pct_coint, hl=hl["half_life_days"]))
