# Gold/Silver Pairs Trading Backtest with Options

A backtest for a pairs-trading strategy on GLD/SLV that uses vertical option spreads instead of plain ETF positions.

## Strategy

Based on the classic Morgan Stanley / Gerry Bamberger pairs trade:
1. Treat gold (GLD) as the anchor and silver (SLV) as the alternative asset.
2. When the gold/silver cointegration relationship deviates, estimate where silver "should" be (fair value).
3. Trade a short-term options spread on silver, betting it moves back toward fair price:
   - Silver cheap vs fair value → bull call spread
   - Silver rich vs fair value → bear put spread

## Project Structure

```
src/           - Source code (data, spread, fair value, options, strategy, etc.)
tests/         - Test suite
config.yaml    - All configurable parameters
data/          - Cached price data (git-ignored)
reports/       - Generated HTML reports (git-ignored)
docs/steps/    - Build notes for each implementation step
```

## Usage

```bash
pip install -r requirements.txt
python -m src.run_all
```

This regenerates the full report at `reports/report.html`.

## Configuration

All parameters are in `config.yaml`. See `ASSUMPTIONS.md` for decisions made during development.
