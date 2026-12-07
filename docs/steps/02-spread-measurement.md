# Step 2: Spread Measurement

## What was built

`src/spread.py` — the core spread analysis module:
- `rolling_ols_hedge_ratio()` — 252-day rolling OLS of log(SLV) on log(GLD) using statsmodels RollingOLS
- `compute_spread()` — residual: log(SLV) - β·log(GLD) - α
- `compute_zscore()` — rolling z-score of the spread
- `engle_granger_full()` — full-period cointegration test (diagnostic)
- `rolling_cointegration()` — rolling cointegration p-values (diagnostic)
- `compute_halflife()` — AR(1) half-life: HL = -ln(2)/ln(1+φ)
- `rolling_halflife()` — rolling half-life over time
- `build_spread_frame()` — master function combining all into one DataFrame

## Why

This is the go/no-go check. If the spread doesn't mean-revert fast enough relative to option expiry, the strategy has a fundamental problem. The half-life verdict compares directly to the 14-45 DTE window.

## Key decisions

1. **RollingOLS** (statsmodels) guarantees no lookahead — it uses `window` past observations only.
2. **Z-score with ddof=1** — conservative sample std.
3. **AR(1) for half-life** — standard approach: regress Δspread on lagged spread, extract coefficient.
4. **Rolling cointegration is diagnostic only** — too expensive to use in live signals.

## No-lookahead verification

Two dedicated tests confirm:
- Modifying future rows does not change past OLS parameters
- Modifying future rows does not change past z-scores
