# Step 6: Original Strategy

## What was built

`src/strategy.py` — silver-only vertical spread strategy:
- `SpreadTrade` dataclass tracking all trade parameters and outcomes
- `run_strategy()` — main loop: signal at day t, fill at t+1, hold to expiry
  - SLV cheap (z < -threshold) → bull call spread: buy ATM, sell at fair value strike
  - SLV rich (z > threshold) → bear put spread: buy ATM, sell at fair value strike
- `compute_spread_value_at_expiry()` — intrinsic value of spread at expiry
- `compute_strategy_metrics()` — Sharpe, return, drawdown, win rates, avg P&L

## Why

This is the core strategy idea: replace the classic ETF pairs trade with an options spread that has defined risk and leveraged exposure to mean reversion.

## Key decisions

1. **Hold to expiry** — vertical spreads are held until expiration (no early exit). This simplifies P&L calculation and avoids needing to re-price mid-trade.
2. **Single position** — only one open trade at a time for simplicity.
3. **Strike rounding** — ATM strike = round(SLV, $0.50), short strike = round(fair_value, $0.50). Guard against inverted strikes.
4. **Position sizing** — number of contracts = position_size_usd / (net_debit × 100).
5. **Extensible** — `entry_filter` callback and configurable DTE overrides support variant strategies.
