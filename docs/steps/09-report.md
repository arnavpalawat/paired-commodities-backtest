# Step 9: Report and Entry Point

## What was built

**`src/report.py`** — HTML report generator:
- Light-theme HTML with inline CSS (no dark backgrounds)
- Plotly interactive charts: equity curves, drawdowns, z-score/half-life convergence
- Metrics comparison table with plain-English column names
- Convergence analysis: how often silver reached fair value before expiry
- Walk-forward summary section
- Assumptions section from ASSUMPTIONS.md

**`src/run_all.py`** — full pipeline orchestrator:
- Loads config → downloads data → computes spread → fair values → runs all variants → costs → walk-forward → report
- Entry: `python -m src.run_all [--config X] [--no-walk-forward] [--force-refresh]`

**`src/__main__.py`** — allows `python -m src` as entry point.

## Report sections (plain-English titles)

1. "What This Means" — executive summary with best variant and half-life verdict
2. "How Tightly Gold and Silver Are Tied" — cointegration and z-score/half-life charts
3. "Strategy Comparison" — metrics table for all 5 variants
4. "How Often Silver Reached Fair Value Before Expiry" — convergence analysis
5. "Equity Curves" — interactive Plotly overlay
6. "Drawdowns" — drawdown chart for all variants
7. "Walk-Forward Validation" — per-variant mean Sharpe and % profitable windows
8. "Assumptions and Methodology" — ASSUMPTIONS.md content

## Key decisions

1. **Plotly over matplotlib** — interactive charts with hover tooltips, better for exploration.
2. **Inline template** — single-file report, no external CSS/JS dependencies beyond Plotly CDN.
3. **Light theme** — white background, clean sans-serif font, as requested.
4. **Report runs both with and without costs** — comparison uses the with-costs results.
