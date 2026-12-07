# Assumptions

Decisions made without user input, documented here for transparency.

## Data

1. **Brent Crude (BZ=F)**: Brent crude oil continuous futures contract from yfinance. Data starts from 2008-01-01.

2. **WTI Crude (CL=F)**: WTI crude oil continuous futures contract from yfinance. Both series aligned to the first common trading date.

3. **DTB3 from FRED**: 3-month T-bill rate used as risk-free rate. Gaps (weekends, holidays) are forward-filled and aligned to the trading calendar.

4. **Data caching**: Price data is cached as parquet files in `data/`. Re-download with `--force-refresh`.

## Spread & Cointegration

5. **Rolling OLS direction**: log(CL) is the dependent variable, log(BZ) is independent, following the convention that Brent is the "anchor" asset and WTI is the traded leg.

6. **Z-score standard deviation**: Uses `ddof=1` (sample std) to be conservative.

7. **Cointegration test**: Engle-Granger is used (not Johansen) because the direction of the relationship is known a priori (CL on BZ). The null hypothesis is "no cointegration."

## Options & Volatility

8. **Synthetic option chain**: No real bid/ask data for CL/BZ options. Options are priced synthetically using Black-Scholes with sourced volatility. All prices are theoretical mid prices. Bid-ask is modeled as a flat percentage.

9. **OVX availability**: CBOE Crude Oil Volatility Index (OVX) is used for implied volatility. For dates where OVX is unavailable, realized volatility with the `vol_premium_multiplier` is used. This is flagged in output.

10. **WTI implied volatility**: WTI IV is estimated from OVX scaled by the BZ/CL realized vol ratio, or falling back to realized vol x multiplier. All modeled-vol results are flagged as "optimistic: modeled prices."

11. **Strike selection**: ATM strike = current price rounded to nearest $0.50 (standard for crude oil options). The short strike = fair value price rounded to nearest $0.50.

12. **Option expiry**: Since we have no real expiry calendar, we model a synthetic expiry as the Friday closest to `signal_date + target_dte` calendar days.

## Trade Execution

13. **Fill timing**: Signals are generated at end-of-day close on day t. All fills execute at day t+1's close price. Since yfinance daily data may not include reliable open prices, we use next-day close as a conservative approximation.

14. **Hedge ratio sizing**: For the multi-leg variant (B), the BZ notional is sized as `hedge_ratio x CL_notional`. Fractional contracts are allowed in backtests (no lot rounding).

15. **Commission model**: Flat $0.65/contract for options (Interactive Brokers-like). Futures slippage is modeled as percentage of price, not absolute.

## Walk-Forward

16. **Walk-forward design**: The rolling OLS parameters in `spread_frame` are already computed using only past data at each row. Walk-forward testing slices the pre-computed frame to test windows without re-fitting. This is correct because the parameters at each row already respect the no-lookahead constraint.

17. **Window sizes**: Train 756 days (~3 years), test 252 days (~1 year), step 63 days (~1 quarter). The first train window begins at the start of available data.
