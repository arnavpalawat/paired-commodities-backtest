"""Intraday backtest: 5-minute bars with daily-calibrated OLS and options strategy.

Usage: python -m src.run_intraday [--force-refresh]
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src import ROOT
from src.data import load_all_data, load_config
from src.data_intraday import load_intraday_data
from src.fair_value import compute_all_fair_values
from src.options import (
    get_volatility,
    price_vertical_spread,
    select_expiry_date,
    select_strike,
)
from src.spread import (
    build_spread_frame,
    compute_log_prices,
    rolling_ols_hedge_ratio,
)
from src.strategy import SpreadTrade, compute_spread_value_at_expiry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)


def build_intraday_spread(
    intraday_prices: pd.DataFrame,
    daily_spread_frame: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """Build intraday spread using daily-calibrated alpha/beta.

    For each 5m bar, forward-fill the most recent daily alpha/beta,
    then compute: spread = log_CL - beta * log_BZ - alpha.
    Z-score is computed either against intraday rolling stats or
    normalized against daily rolling mean/std.
    """
    intraday_cfg = cfg.get("intraday", {})
    zscore_window = intraday_cfg.get("zscore_window_bars", 156)
    use_daily_norm = intraday_cfg.get("use_daily_zscore_norm", True)

    # Extract daily alpha/beta and reindex to intraday (forward-fill)
    daily_params = daily_spread_frame[["alpha", "beta"]].dropna()
    # Normalize daily index to date-only for matching
    daily_params.index = daily_params.index.normalize()

    intraday_dates = intraday_prices.index.normalize()
    # Map each intraday bar to its date's daily params (or most recent)
    alpha = daily_params["alpha"].reindex(intraday_dates).ffill().values
    beta = daily_params["beta"].reindex(intraday_dates).ffill().values

    log_bz = np.log(intraday_prices["BZ"].values)
    log_cl = np.log(intraday_prices["CL"].values)

    spread = log_cl - beta * log_bz - alpha

    # Compute z-score
    spread_s = pd.Series(spread, index=intraday_prices.index, name="spread")

    if use_daily_norm:
        # Normalize against daily spread statistics (more stable)
        daily_spread = daily_spread_frame["spread"].dropna()
        daily_mean = daily_spread.rolling(window=cfg["spread"]["zscore_window"],
                                          min_periods=20).mean()
        daily_std = daily_spread.rolling(window=cfg["spread"]["zscore_window"],
                                         min_periods=20).std(ddof=1)
        # Forward-fill to intraday
        daily_mean.index = daily_mean.index.normalize()
        daily_std.index = daily_std.index.normalize()
        mean_vals = daily_mean.reindex(intraday_dates).ffill().values
        std_vals = daily_std.reindex(intraday_dates).ffill().values
        zscore = np.where(std_vals > 0, (spread - mean_vals) / std_vals, np.nan)
    else:
        # Pure intraday rolling z-score
        rolling_mean = spread_s.rolling(window=zscore_window, min_periods=zscore_window).mean()
        rolling_std = spread_s.rolling(window=zscore_window, min_periods=zscore_window).std(ddof=1)
        zscore = ((spread_s - rolling_mean) / rolling_std).values

    frame = intraday_prices[["BZ", "CL"]].copy()
    frame["log_BZ"] = log_bz
    frame["log_CL"] = log_cl
    frame["alpha"] = alpha
    frame["beta"] = beta
    frame["spread"] = spread
    frame["zscore"] = zscore

    valid_count = frame["zscore"].notna().sum()
    log.info(f"Intraday spread: {len(frame)} bars, {valid_count} with valid z-score")

    return frame


def run_intraday_strategy(
    intraday_spread: pd.DataFrame,
    daily_prices: pd.DataFrame,
    fair_values: pd.DataFrame,
    risk_free: pd.Series,
    cfg: dict,
    ovx: Optional[pd.Series] = None,
    cost_model=None,
) -> tuple[pd.DataFrame, list[SpreadTrade]]:
    """Run the options strategy on intraday bars.

    Uses daily prices for volatility estimation and fair values.
    Signals generated on 5m z-score, options priced with daily vol.
    """
    strat_cfg = cfg["strategy"]
    threshold = strat_cfg["entry_z_threshold"]
    position_size = strat_cfg["position_size_usd"]
    fv_method = strat_cfg.get("use_fair_value_method", "regression")
    fv_lookback = strat_cfg.get("use_fair_value_lookback", 252)

    _expiry_dte = strat_cfg.get("expiry_dte", 30)
    _min_dte = strat_cfg.get("expiry_min_dte", 14)
    _max_dte = strat_cfg.get("expiry_max_dte", 45)

    fv_col = "fair_cl_regression" if fv_method == "regression" else f"fair_cl_ratio_{fv_lookback}d"
    if fv_col not in fair_values.columns:
        raise ValueError(f"Fair value column '{fv_col}' not found.")

    # Forward-fill daily fair values and risk-free to intraday index
    intraday_idx = intraday_spread.index
    intraday_dates_norm = intraday_idx.normalize()

    fv_daily = fair_values[fv_col].copy()
    fv_daily.index = fv_daily.index.normalize()
    fv_intraday = fv_daily.reindex(intraday_dates_norm).ffill().values

    rf_daily = risk_free.copy()
    rf_daily.index = rf_daily.index.normalize()
    rf_intraday = rf_daily.reindex(intraday_dates_norm).ffill().values

    n = len(intraday_idx)
    capital = cfg["backtest_etf"]["initial_capital"]

    portfolio_value = np.full(n, capital)
    bar_pnl = np.zeros(n)
    cumulative_pnl = np.zeros(n)
    in_trade = np.zeros(n, dtype=bool)
    trade_direction = np.full(n, "", dtype=object)

    trades: list[SpreadTrade] = []
    open_trades: list[SpreadTrade] = []
    pending_entry: Optional[dict] = None

    for i in range(n):
        z = intraday_spread["zscore"].iloc[i]
        cl_price = intraday_spread["CL"].iloc[i]
        bz_price = intraday_spread["BZ"].iloc[i]
        bar_time = intraday_idx[i]
        bar_date = bar_time.normalize()

        # Process pending entry (fill at next bar)
        if pending_entry is not None:
            pe = pending_entry
            # Use daily prices for volatility (more stable)
            # Find the most recent daily date <= bar_date
            daily_date = daily_prices.index[daily_prices.index <= bar_date]
            if len(daily_date) == 0:
                pending_entry = None
                continue
            daily_date = daily_date[-1]

            vol, vol_src = get_volatility(daily_prices, daily_date, "CL", cfg, ovx)
            rf = rf_intraday[i] if not np.isnan(rf_intraday[i]) else 0.02

            fair_cl = pe["fair_cl"]
            direction = pe["direction"]

            if direction == "bull_call":
                k_long = select_strike(cl_price)
                k_short = select_strike(fair_cl)
                if k_short <= k_long:
                    k_short = k_long + 0.50
            else:
                k_long = select_strike(cl_price)
                k_short = select_strike(fair_cl)
                if k_short >= k_long:
                    k_short = k_long - 0.50

            # Use date (not datetime) for expiry selection
            expiry_date, actual_dte = select_expiry_date(
                bar_date, _expiry_dte, _min_dte, _max_dte
            )

            spread_obj = price_vertical_spread(
                cl_price, k_long, k_short, actual_dte, rf, vol, direction, vol_src
            )

            if spread_obj.net_debit <= 0:
                pending_entry = None
                continue

            num_contracts = max(1, int(position_size / (spread_obj.net_debit * 100)))

            trade = SpreadTrade(
                signal_date=pe["signal_time"],
                fill_date=bar_time,
                expiry_date=expiry_date,
                actual_dte=actual_dte,
                direction=direction,
                cl_at_signal=pe["cl_price"],
                bz_at_signal=pe["bz_price"],
                fair_cl_at_signal=fair_cl,
                zscore_at_signal=pe["zscore"],
                k_long=k_long,
                k_short=k_short,
                vol_used=vol,
                vol_source=vol_src,
                risk_free_used=rf,
                net_debit=spread_obj.net_debit,
                max_profit=spread_obj.max_profit,
                max_loss=spread_obj.max_loss,
                breakeven=spread_obj.breakeven,
                num_contracts=num_contracts,
            )

            if cost_model:
                from src.costs import apply_option_costs
                cost = apply_option_costs(
                    trade.net_debit, cl_price, num_contracts, cost_model
                )
                trade.net_debit = cost / num_contracts if num_contracts > 0 else cost

            trades.append(trade)
            open_trades.append(trade)
            pending_entry = None

        # Check expiry for open trades
        newly_closed = []
        for t in open_trades:
            if bar_date >= t.expiry_date:
                t.cl_at_expiry = cl_price
                t.spread_value_at_expiry = compute_spread_value_at_expiry(
                    cl_price, t.k_long, t.k_short, t.direction
                )
                t.gross_pnl = (t.spread_value_at_expiry - t.net_debit) * t.num_contracts * 100
                t.net_pnl = t.gross_pnl
                t.closed = True
                newly_closed.append(t)

        for t in newly_closed:
            open_trades.remove(t)

        # Track PnL
        realized = sum(t.net_pnl for t in trades if t.closed and t.net_pnl is not None)
        unrealized = 0
        for t in open_trades:
            current_value = compute_spread_value_at_expiry(
                cl_price, t.k_long, t.k_short, t.direction
            )
            unrealized += (current_value - t.net_debit) * t.num_contracts * 100

        cumulative_pnl[i] = realized + unrealized
        bar_pnl[i] = cumulative_pnl[i] - (cumulative_pnl[i - 1] if i > 0 else 0)
        in_trade[i] = len(open_trades) > 0
        if open_trades:
            trade_direction[i] = open_trades[0].direction
        portfolio_value[i] = capital + cumulative_pnl[i]

        # Check entry signals
        if len(open_trades) == 0 and pending_entry is None and not np.isnan(z):
            fv = fv_intraday[i]
            if np.isnan(fv):
                continue

            if z < -threshold:
                pending_entry = {
                    "signal_time": bar_time,
                    "direction": "bull_call",
                    "cl_price": cl_price,
                    "bz_price": bz_price,
                    "fair_cl": fv,
                    "zscore": z,
                }
            elif z > threshold:
                pending_entry = {
                    "signal_time": bar_time,
                    "direction": "bear_put",
                    "cl_price": cl_price,
                    "bz_price": bz_price,
                    "fair_cl": fv,
                    "zscore": z,
                }

    # Close remaining open trades
    for t in open_trades:
        t.cl_at_expiry = intraday_spread["CL"].iloc[-1]
        t.spread_value_at_expiry = compute_spread_value_at_expiry(
            t.cl_at_expiry, t.k_long, t.k_short, t.direction
        )
        t.gross_pnl = (t.spread_value_at_expiry - t.net_debit) * t.num_contracts * 100
        t.net_pnl = t.gross_pnl
        t.closed = True

    equity_curve = pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "daily_pnl": bar_pnl,
            "cumulative_pnl": cumulative_pnl,
            "in_trade": in_trade,
            "trade_direction": trade_direction,
            "zscore": intraday_spread["zscore"].values,
        },
        index=intraday_idx,
    )
    running_max = equity_curve["portfolio_value"].cummax()
    equity_curve["drawdown"] = (equity_curve["portfolio_value"] - running_max) / running_max

    return equity_curve, trades


def compute_intraday_metrics(
    equity_curve: pd.DataFrame,
    trades: list[SpreadTrade],
    bars_per_day: int = 78,
) -> dict:
    """Compute performance metrics for intraday strategy."""
    pv = equity_curve["portfolio_value"]
    bar_returns = pv.pct_change().dropna()

    total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
    n_bars = len(pv)
    bars_per_year = bars_per_day * 252
    n_years = n_bars / bars_per_year

    if n_years > 0 and (1 + total_return) > 0:
        ann_return = (1 + total_return) ** (1 / n_years) - 1
    elif n_years > 0:
        ann_return = -((-total_return + 1) ** (1 / n_years) - 1)
    else:
        ann_return = 0

    excess = bar_returns
    sharpe = (excess.mean() / excess.std() * np.sqrt(bars_per_year)
              if excess.std() > 0 else 0.0)

    max_dd = equity_curve["drawdown"].min()

    closed = [t for t in trades if t.closed and t.net_pnl is not None]
    n_trades = len(closed)
    wins = [t for t in closed if t.net_pnl > 0]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0
    avg_pnl = np.mean([t.net_pnl for t in closed]) if n_trades > 0 else 0
    total_pnl = sum(t.net_pnl for t in closed)

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "num_trades": n_trades,
        "win_rate": win_rate,
        "avg_pnl_per_trade": avg_pnl,
        "total_pnl": total_pnl,
        "n_bars": n_bars,
        "n_trading_days": n_bars // bars_per_day,
    }


def print_trade_log(trades: list[SpreadTrade]) -> None:
    """Print a summary of each trade."""
    print(f"\n{'='*90}")
    print(f"{'TRADE LOG':^90}")
    print(f"{'='*90}")
    print(f"{'#':>3}  {'Signal Time':<20} {'Dir':<10} {'CL':>7} {'Z':>6} "
          f"{'Strikes':>12} {'Debit':>6} {'PnL':>8} {'DTE':>4}")
    print(f"{'-'*90}")

    for i, t in enumerate(trades, 1):
        strikes = f"{t.k_long:.1f}/{t.k_short:.1f}"
        pnl_str = f"${t.net_pnl:>7.0f}" if t.net_pnl is not None else "   open"
        signal = t.signal_date.strftime("%Y-%m-%d %H:%M")
        print(f"{i:>3}  {signal:<20} {t.direction:<10} {t.cl_at_signal:>7.2f} "
              f"{t.zscore_at_signal:>6.2f} {strikes:>12} {t.net_debit:>6.2f} "
              f"{pnl_str} {t.actual_dte:>4}")

    print(f"{'='*90}")


def print_metrics(metrics: dict) -> None:
    """Print strategy metrics."""
    print(f"\n{'INTRADAY BACKTEST RESULTS':^50}")
    print(f"{'='*50}")
    print(f"  Period:              ~{metrics['n_trading_days']} trading days")
    print(f"  Bars analyzed:       {metrics['n_bars']:,}")
    print(f"  Total return:        {metrics['total_return']:>8.2%}")
    print(f"  Annualized return:   {metrics['annualized_return']:>8.2%}")
    print(f"  Sharpe ratio:        {metrics['sharpe_ratio']:>8.2f}")
    print(f"  Max drawdown:        {metrics['max_drawdown']:>8.2%}")
    print(f"  Trades:              {metrics['num_trades']}")
    print(f"  Win rate:            {metrics['win_rate']:>8.2%}")
    print(f"  Avg PnL/trade:       ${metrics['avg_pnl_per_trade']:>8.2f}")
    print(f"  Total PnL:           ${metrics['total_pnl']:>8.2f}")
    print(f"{'='*50}")


def main(cfg_path=None, force_refresh=False):
    """Run the intraday backtest pipeline."""
    log.info("Loading configuration...")
    cfg = load_config(cfg_path)

    log.info("Loading daily data (for OLS calibration)...")
    daily_prices, risk_free = load_all_data(cfg, force_refresh=force_refresh)

    # OVX for vol
    ovx = None
    try:
        from src.data import download_equity_prices
        cache_dir = ROOT / cfg["data"]["cache_dir"]
        fmt = cfg["data"].get("cache_format", "parquet")
        ovx_df = download_equity_prices(
            ["^OVX"], cfg["data"]["start_date"], cfg["data"].get("end_date"),
            cache_dir, fmt, force_refresh,
        )
        ovx_col = "OVX" if "OVX" in ovx_df.columns else "^OVX"
        if ovx_col in ovx_df.columns:
            ovx = ovx_df[ovx_col]
    except Exception as e:
        log.warning(f"Could not load OVX: {e}")

    log.info("Building daily spread frame...")
    daily_spread_frame = build_spread_frame(daily_prices, cfg)

    log.info("Computing fair values...")
    log_prices = compute_log_prices(daily_prices)
    hedge_params = rolling_ols_hedge_ratio(log_prices, cfg["spread"]["ols_window"])
    fair_values = compute_all_fair_values(
        daily_prices, hedge_params, cfg["fair_value"]["lookbacks"]
    )

    log.info("Loading intraday data...")
    intraday_prices = load_intraday_data(cfg, force_refresh=force_refresh)

    log.info("Building intraday spread with daily-calibrated parameters...")
    intraday_spread = build_intraday_spread(intraday_prices, daily_spread_frame, cfg)

    log.info("Running intraday strategy...")
    equity_curve, trades = run_intraday_strategy(
        intraday_spread, daily_prices, fair_values, risk_free, cfg, ovx,
    )

    metrics = compute_intraday_metrics(equity_curve, trades)

    print_trade_log(trades)
    print_metrics(metrics)

    return equity_curve, trades, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run intraday pairs backtest")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()
    main(cfg_path=args.config, force_refresh=args.force_refresh)
