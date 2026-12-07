# Paired Commodities Backtest

A backtest for a pairs-trading strategy using vertical option spreads on cointegrated commodity pairs. Tested on Gold/Silver (GLD/SLV) and WTI/Brent Crude Oil (CL/BZ).

**Result: This strategy does not work.** See findings below.

## Strategy

Based on the classic Morgan Stanley / Gerry Bamberger pairs trade:
1. Treat one commodity as the anchor and the other as the traded leg.
2. When the cointegration relationship deviates, estimate where the traded leg "should" be (fair value).
3. Trade a short-term options spread on the traded leg, betting it moves back toward fair value:
   - Traded leg cheap vs fair value -> bull call spread
   - Traded leg rich vs fair value -> bear put spread

Five variants were tested:
- **A**: Traded-leg-only short-dated vertical spreads (14-45 DTE)
- **B**: Both legs as option spreads, hedge-ratio sized
- **C**: Half-life-matched expiry (60-120 DTE)
- **D**: Breakeven filter (skip trades where expected move < breakeven)
- **E**: Classic futures/ETF pairs trade baseline (no options)

## Backtest Results

### Trial 1: Gold/Silver (GLD/SLV)

- **Period**: 2006-2024 (~18 years)
- **Cointegration**: Not reliably cointegrated. Rolling 1-year windows showed cointegration only ~40% of the time.
- **Half-life**: Too long for short-dated options. The spread's mean-reversion was slower than option expiry windows.
- **Outcome**: All option variants lost money. Theta decay consumed positions before the spread converged. When convergence did occur, it was often gold moving toward silver (not captured by a silver-only trade).

### Trial 2: WTI Crude Oil (CL) / Brent Crude Oil (BZ)

- **Period**: 2008-2026 (4,710 trading days)
- **Cointegration**: Full-period test shows cointegration (p=0.0000), but this is misleading — the collinearity warning indicates BZ and CL are nearly identical assets. Rolling 1-year cointegration held only 37% of the time.
- **Half-life**: 14 days (right at the edge of short-dated option range).

| Variant | Return (no costs) | Return (with costs) | Sharpe | Win Rate | Trades |
|---------|-------------------|---------------------|--------|----------|--------|
| A (WTI short-dated) | -16.5% | -45.2% | 0.25 | 40.8% | 49 |
| B (Both legs) | -16.6% | -45.2% | 0.26 | 40.8% | 49 |
| C (Halflife expiry) | +2.1% | -16.7% | 0.19 | 43.8% | 32 |
| D (Breakeven filter) | -16.5% | -45.2% | 0.25 | 40.8% | 49 |
| E (Futures baseline) | -0.3% | -0.3% | -0.22 | 37.3% | 59 |

## Why It Doesn't Work

1. **Theta decay outpaces convergence.** The spread rarely deviates far enough for options to pay off before time decay erodes the position. Even the best variant (C, with longer-dated expiries) barely breaks even before costs.

2. **Weak rolling cointegration.** Both commodity pairs show cointegration over the full period but break down in rolling windows (37-40% of the time). A strategy that depends on mean-reversion needs a consistently mean-reverting spread.

3. **Asymmetric convergence.** When the spread does close, it's often the anchor asset moving toward the traded leg — not the other way around. A single-leg options trade only captures one side.

4. **Transaction costs are fatal.** Costs add ~30 percentage points of drag. The 2% bid-ask model used here is still optimistic compared to real option markets, especially for commodity options.

5. **Concentrated winners.** The few profitable trades are large but rare. The top 5 wins account for nearly all gross profit, while losses are consistent and steady. This is noise, not edge.

6. **Model limitations.** Synthetic Black-Scholes pricing with flat volatility does not reflect real commodity option markets (vol skew, wide bid-ask, roll costs for futures, negative price events like CL in April 2020).

## Project Structure

```
src/           - Source code (data, spread, fair value, options, strategy, etc.)
tests/         - Test suite (69 tests)
scripts/       - Utility scripts (run_variant_c.py, compare_all.py)
config.yaml    - All configurable parameters
data/          - Cached price data (git-ignored)
reports/       - Generated HTML reports (git-ignored)
docs/steps/    - Build notes for each implementation step
```

## Usage

```bash
pip install -r requirements.txt
python -m src.run_all                    # Full pipeline with walk-forward
python -m src.run_all --no-walk-forward  # Skip walk-forward (faster)
python -m src.run_all --force-refresh    # Re-download data
```

## Configuration

All parameters are in `config.yaml`. See `ASSUMPTIONS.md` for decisions made during development.
