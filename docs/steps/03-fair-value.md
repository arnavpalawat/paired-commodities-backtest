# Step 3: Fair-Value Repricing

## What was built

`src/fair_value.py` — two fair-value methods, side by side:
- **Method A (regression)**: fair_SLV = exp(α + β·log(GLD)), using rolling OLS parameters from spread.py
- **Method B (ratio)**: fair_SLV = GLD / rolling_mean(GLD/SLV ratio), tested at lookbacks 126, 252, 756 days
- `compute_all_fair_values()` runs both methods across all configured lookbacks
- `summarize_fair_value_comparison()` diagnostic comparing correlation, MAE, and tracking error

## Why

The "fair price" is what drives strike selection for the option spreads. The prior evaluation flagged that fair price changes substantially with lookback window — this step quantifies that sensitivity.

## Key decisions

1. **Regression method reuses rolling OLS params** from spread.py — no duplicate computation, guaranteed consistent.
2. **Ratio method is independent** — provides a simple alternative that doesn't depend on log-linear assumptions.
3. **Multiple lookbacks** — 126 (6 months), 252 (1 year), 756 (3 years) show how stable the fair value estimate is.
