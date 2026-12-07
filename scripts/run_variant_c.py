"""Run Variant C (half-life matched expiry) and display detailed results."""
import logging
logging.basicConfig(level=logging.WARNING)

from src.data import load_all_data, load_config
from src.spread import (
    build_spread_frame, compute_log_prices,
    rolling_ols_hedge_ratio, compute_halflife,
)
from src.fair_value import compute_all_fair_values
from src.variants import VariantC
from src.costs import CostModel
import pandas as pd
import numpy as np

cfg = load_config()
prices, risk_free = load_all_data(cfg)

# Try OVX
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

# Half-life info
hl_result = compute_halflife(spread_frame["spread"].dropna())
print("=== HALF-LIFE ANALYSIS ===")
print(f"Half-life: {hl_result['half_life_days']:.1f} days")
print(f"Mean-reverting: {hl_result['mean_reverting']}")
print(f"Verdict: {hl_result['verdict']}")
print()

# Run Variant C without costs
variant = VariantC()
eq, trades = variant.run(spread_frame, prices, fair_values, risk_free, cfg, ovx)
metrics = variant.compute_metrics(eq, trades, risk_free)

print("=== VARIANT C: HALF-LIFE MATCHED EXPIRY (60-120 DTE) ===")
print(f"Period: {eq.index[0].date()} to {eq.index[-1].date()}")
print()

# Run with costs
cost_model = CostModel.from_config(cfg)
eq_cost, trades_cost = variant.run(
    spread_frame, prices, fair_values, risk_free, cfg, ovx, cost_model
)
metrics_cost = variant.compute_metrics(eq_cost, trades_cost, risk_free)

print("--- Performance (no costs) ---")
for k, v in metrics.items():
    if isinstance(v, float):
        if "rate" in k or "return" in k or "drawdown" in k:
            print(f"  {k:25s}: {v:>10.2%}")
        elif "pnl" in k or "debit" in k or "profit" in k:
            print(f"  {k:25s}: ${v:>10,.2f}")
        else:
            print(f"  {k:25s}: {v:>10.2f}")
    else:
        print(f"  {k:25s}: {v}")

print()
print("--- Performance (with costs) ---")
for k, v in metrics_cost.items():
    if isinstance(v, float):
        if "rate" in k or "return" in k or "drawdown" in k:
            print(f"  {k:25s}: {v:>10.2%}")
        elif "pnl" in k or "debit" in k or "profit" in k:
            print(f"  {k:25s}: ${v:>10,.2f}")
        else:
            print(f"  {k:25s}: {v:>10.2f}")
    else:
        print(f"  {k:25s}: {v}")

print()
header = (
    f"{'#':>3}  {'Signal Date':>12}  {'Dir':>10}  {'CL':>7}  {'Fair':>7}"
    f"  {'K_long':>7}  {'K_short':>7}  {'DTE':>4}  {'Debit':>7}"
    f"  {'CL@Exp':>8}  {'P&L':>10}  {'Vol Src':>10}"
)
print("=== TRADE LOG ===")
print(header)
print("-" * len(header))
for i, t in enumerate(trades):
    pnl_str = f"${t.gross_pnl:,.0f}" if t.gross_pnl is not None else "open"
    print(
        f"{i+1:>3}  {str(t.signal_date.date()):>12}  {t.direction:>10}"
        f"  {t.cl_at_signal:>7.2f}  {t.fair_cl_at_signal:>7.2f}"
        f"  {t.k_long:>7.2f}  {t.k_short:>7.2f}  {t.actual_dte:>4}"
        f"  {t.net_debit:>7.4f}  {t.cl_at_expiry:>8.2f}"
        f"  {pnl_str:>10}  {t.vol_source:>10}"
    )

print()
print("=== EQUITY CURVE SUMMARY ===")
pv = eq["portfolio_value"]
print(f"Starting capital:  ${pv.iloc[0]:>12,.2f}")
print(f"Ending value:      ${pv.iloc[-1]:>12,.2f}")
print(f"Peak value:        ${pv.max():>12,.2f}")
print(f"Trough value:      ${pv.min():>12,.2f}")

# Yearly returns
yearly_pv = eq["portfolio_value"].resample("YE").agg(["first", "last"])
yearly_pv["return"] = (yearly_pv["last"] / yearly_pv["first"]) - 1
print()
print("--- Annual Returns ---")
for dt, row in yearly_pv.iterrows():
    print(f"  {dt.year}: {row['return']:>8.2%}")

# Convergence analysis
print()
print("=== CONVERGENCE ANALYSIS ===")
reached = sum(
    1 for t in trades
    if t.closed and t.cl_at_expiry is not None and (
        (t.direction == "bull_call" and t.cl_at_expiry >= t.fair_cl_at_signal)
        or (t.direction == "bear_put" and t.cl_at_expiry <= t.fair_cl_at_signal)
    )
)
n = len([t for t in trades if t.closed])
print(f"WTI reached fair value before expiry: {reached}/{n} trades ({reached/n*100:.0f}%)" if n > 0 else "No closed trades")

bull = [t for t in trades if t.direction == "bull_call" and t.closed]
bear = [t for t in trades if t.direction == "bear_put" and t.closed]
print(f"Bull call spreads: {len(bull)}, Bear put spreads: {len(bear)}")
if bull:
    bull_wins = sum(1 for t in bull if t.gross_pnl and t.gross_pnl > 0)
    print(f"  Bull call win rate: {bull_wins}/{len(bull)} ({bull_wins/len(bull)*100:.0f}%)")
if bear:
    bear_wins = sum(1 for t in bear if t.gross_pnl and t.gross_pnl > 0)
    print(f"  Bear put win rate: {bear_wins}/{len(bear)} ({bear_wins/len(bear)*100:.0f}%)")
