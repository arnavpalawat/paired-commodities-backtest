# Strategy Evaluation

## The Strategy

Based on the classic Morgan Stanley / Gerry Bamberger pairs trade, with one change: instead of trading both legs as stock, we use the pair to reprice one asset and trade an options spread on it.

1. Treat gold (GLD) as the anchor and silver (SLV) as the "alternative" asset. This is swappable in config.
2. When the gold/silver relationship deviates, use gold's price to work out where silver "should" be (fair value).
3. Trade a short-term options spread on silver, betting that it moves back toward that fair price:
   - Silver cheap vs fair value → bull call spread: buy near the money, sell a strike at or near the fair price.
   - Silver rich vs fair value → bear put spread, set up the same way in reverse.
   - Expiry: short term, configurable (default 14–45 days to expiry).

## Prior Evaluation Findings

These findings inform the design but are tested, not assumed:

1. **Trading only silver drops the hedge.** The gap can close because gold moves instead of silver. This is why Variant B (both legs as option spreads) is included.

2. **Fair price depends heavily on the lookback window.** For example, a 60-day average puts fair silver near $63 today, while a 70-day average puts it near $54. Step 3 compares multiple lookbacks (126, 252, 756 days) to quantify this sensitivity.

3. **Timing mismatch is the main risk.** Gaps in the ratio often take months to close, while short-dated options lose value daily (theta decay). This is why the half-life measurement in Step 2 and the half-life-matched expiry Variant C are critical.

4. **Cointegration evidence is mixed.** One long-run study says gold and silver are cointegrated; a bank study found the link in only ~20% of test windows since 1996. Step 2's rolling cointegration test measures this directly on our data.

## Strategy Variants

- **A**: Original — silver-only, short-dated vertical spreads
- **B**: Both legs as option spreads (bullish on one metal, bearish on the other)
- **C**: Expiry matched to the measured half-life (60–120 DTE)
- **D**: Original plus a filter requiring expected move > spread breakeven
- **E**: Classic ETF pairs trade baseline (no options)
