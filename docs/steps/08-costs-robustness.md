# Step 8: Costs and Robustness

## What was built

**`src/costs.py`** — cost model:
- `CostModel` dataclass: bid-ask (2% of premium), commissions ($0.65/contract), ETF slippage (0.1%)
- `apply_option_costs()` — friction for vertical spread entry (bid-ask + commissions)
- `apply_etf_costs()` — friction for ETF leg (slippage + commissions)
- `CostModel.from_config()` — load from config.yaml

**`src/walk_forward.py`** — walk-forward validation:
- `generate_walk_forward_windows()` — rolling train/test windows (756d/252d/63d step)
- `run_walk_forward()` — runs a variant on each test window, collects per-window metrics
- `summarize_walk_forward()` — mean Sharpe, % profitable windows, mean drawdown

## Why

Costs eat into the already-thin edge of pairs trades. Walk-forward prevents overfitting by testing on unseen data.

## Key decisions

1. **No re-fitting in walk-forward** — spread_frame already has rolling params computed with no lookahead at each row. Slicing to test windows is sufficient.
2. **IB-like cost model** — $0.65/contract, 2% bid-ask, realistic for retail options trading.
3. **Costs applied at entry only** — vertical spreads are held to expiry, so no exit costs.
