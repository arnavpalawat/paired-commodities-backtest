# Step 5: Option Pricing

## What was built

`src/options.py` — Black-Scholes pricing engine:
- `black_scholes_price()` and `black_scholes_greeks()` — standard BS formulas
- `OptionPrice` and `VerticalSpread` dataclasses with full Greeks
- `price_vertical_spread()` — bull call and bear put spreads with max profit/loss/breakeven
- `select_strike()` — rounds to $0.50 tick (SLV standard)
- `select_expiry_date()` — finds nearest Friday within DTE range
- `get_volatility()` — GVZ for gold, GVZ-scaled or realized×premium for silver

## Why

The strategy trades vertical spreads, so accurate pricing is essential. Since we don't have real option chains, we model them with BS and flag all results with `vol_source`.

## Key decisions

1. **BS over more complex models** — simple, transparent, standard. Good enough for a backtest where we're modeling prices, not trading real options.
2. **GVZ scaling for silver** — scales gold VIX by the GLD/SLV realized vol ratio. Better than raw realized vol, still flagged as modeled.
3. **$0.50 tick** — standard for SLV options.
4. **Friday expiry** — synthetic expiry calendar since we don't have real expiry dates.
5. **Vega per 1% move** — more intuitive than raw BS vega.
