# Step 1: Price Data

## What was built

`src/data.py` — data download, caching, and validation module:
- `load_config()` reads `config.yaml`
- `download_equity_prices()` fetches GLD/SLV from yfinance, caches as parquet
- `download_risk_free_rate()` fetches DTB3 from FRED via pandas-datareader
- `align_to_common_index()` inner-joins prices and risk-free rate, forward-fills RF gaps
- `validate_prices()` checks for NaN gaps, stale prices, raises on >5% missing

## Why

All downstream modules need clean, aligned price data. Caching avoids repeated API calls. Validation catches data quality issues early.

## Key decisions

1. **Parquet caching** over CSV — faster read/write, preserves dtypes.
2. **pandas-datareader for FRED** — simpler than fredapi (no API key needed for basic FRED access).
3. **Forward-fill risk-free rate** — FRED has weekend/holiday gaps; ffill aligns to equity calendar.
4. **yfinance auto_adjust=True** — gives adjusted close prices directly.
