# Step 7: Strategy Variants

## What was built

`src/variants.py` — five strategy variants with a common `BaseVariant` interface:
- **A (silver_short_dated)**: Original strategy from Step 6
- **B (both_legs_options)**: Both GLD and SLV as vertical spreads, hedge-ratio sized, opposite directions
- **C (halflife_expiry)**: Silver spreads with expiry matched to rolling half-life (60-120 DTE)
- **D (breakeven_filter)**: Original + filter requiring expected move > breakeven
- **E (etf_baseline)**: Classic Bamberger ETF pairs trade from Step 4

Plus:
- `run_all_variants()` runs all 5 and returns {name: (equity_curve, trades, metrics)}
- `compare_variants()` builds a comparison DataFrame sorted by Sharpe ratio

## Why

Each variant addresses a specific concern from the prior evaluation:
- B: hedging risk (gap can close because gold moves instead of silver)
- C: timing mismatch (half-life often exceeds short-dated option expiry)
- D: filtering bad trades (expected move too small to cover spread cost)
- E: baseline comparison

## Key decisions

1. **Common ABC** — all variants implement `run()` and `compute_metrics()`, making the report layer simple.
2. **Variant B simplification** — GLD spread uses ±2% from ATM as a rough fair-value offset, since there's no "fair GLD" concept from the silver-based repricing.
3. **Variant C uses median half-life** — clamped to [60, 120] DTE range.
4. **Variant D filter** — expected_move = σ × √T × S; must exceed breakeven distance.
