# Step 4: Baseline ETF Pairs Trade

## What was built

`src/backtest_etf.py` — classic Bamberger pairs trade:
- `ETFTrade` dataclass tracking entry/exit/PnL for each trade
- `run_etf_backtest()` — main backtest loop with signal-at-t, fill-at-t+1 architecture
- Entry: |z| > 2.0. Exit: z crosses 0, time stop (60d), or z-score stop (|z| > 4)
- `compute_etf_metrics()` — Sharpe, return, drawdown, win rate, profit factor
- `size_etf_position()` — hedge-ratio-sized position (fractional shares allowed)

## Why

The ETF baseline (Variant E) is the benchmark against which all option variants are compared. It answers: does adding options improve on the classic approach?

## Key decisions

1. **Single position at a time** — simplifies capital management and avoids overlapping trades.
2. **Fill at t+1 close** — conservative; using next-day close instead of open (see ASSUMPTIONS.md #13).
3. **Pending entry pattern** — signals are recorded at day t and filled at the start of day t+1 processing, enforcing the no-lookahead rule.
4. **Three exit conditions** — z-cross (mean reversion target hit), time stop (position aged out), z-stop (spread diverged further).
