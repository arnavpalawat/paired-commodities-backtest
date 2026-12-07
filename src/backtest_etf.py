"""Baseline futures pairs trade: classic Bamberger long/short on BZ/CL."""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.data import load_config

log = logging.getLogger(__name__)


@dataclass
class ETFTrade:
    entry_date: pd.Timestamp       # signal day (day t)
    fill_date: pd.Timestamp        # day t+1
    direction: int                  # +1 = long CL / short BZ, -1 = opposite
    cl_shares: float
    bz_shares: float
    cl_entry_price: float
    bz_entry_price: float
    beta: float
    entry_zscore: float
    exit_date: Optional[pd.Timestamp] = None
    exit_reason: Optional[str] = None
    cl_exit_price: Optional[float] = None
    bz_exit_price: Optional[float] = None
    pnl: Optional[float] = None


def size_etf_position(
    cl_price: float,
    bz_price: float,
    beta: float,
    direction: int,
    capital: float,
) -> tuple[float, float]:
    """Return (cl_shares, bz_shares).

    CL notional = capital / 2. BZ notional = CL_notional * |beta|.
    Direction: +1 = long CL, short BZ. -1 = short CL, long BZ.
    """
    cl_notional = capital / 2
    cl_shares = direction * cl_notional / cl_price
    bz_notional = cl_notional * abs(beta)
    bz_shares = -direction * bz_notional / bz_price  # opposite leg
    return cl_shares, bz_shares


def run_etf_backtest(
    spread_frame: pd.DataFrame,
    prices: pd.DataFrame,
    cfg: Optional[dict] = None,
) -> tuple[pd.DataFrame, list[ETFTrade]]:
    """Classic Bamberger pairs trade.

    Entry: |z| > entry_z. Exit: z crosses exit_z, time stop, or z-score stop.
    Signal at day t close -> fill at day t+1 close.
    Single position at a time.
    """
    if cfg is None:
        cfg = load_config()

    bt_cfg = cfg["backtest_etf"]
    entry_z = bt_cfg["entry_z"]
    exit_z = bt_cfg["exit_z"]
    stop_z = bt_cfg["stop_z"]
    time_stop = bt_cfg["time_stop_days"]
    capital = bt_cfg["initial_capital"]

    dates = spread_frame.index
    n = len(dates)

    # Output arrays
    portfolio_value = np.full(n, capital)
    daily_pnl = np.zeros(n)
    cumulative_pnl = np.zeros(n)
    in_trade = np.zeros(n, dtype=bool)
    position_direction = np.zeros(n, dtype=int)

    trades: list[ETFTrade] = []
    active_trade: Optional[ETFTrade] = None
    pending_entry: Optional[dict] = None  # signal from day t, fill at t+1

    for i in range(n):
        z = spread_frame["zscore"].iloc[i]
        cl_price = prices["CL"].iloc[i]
        bz_price = prices["BZ"].iloc[i]

        # Process pending entry (fill from yesterday's signal)
        if pending_entry is not None and active_trade is None:
            pe = pending_entry
            cl_shares, bz_shares = size_etf_position(
                cl_price, bz_price, pe["beta"], pe["direction"], capital
            )
            active_trade = ETFTrade(
                entry_date=pe["signal_date"],
                fill_date=dates[i],
                direction=pe["direction"],
                cl_shares=cl_shares,
                bz_shares=bz_shares,
                cl_entry_price=cl_price,
                bz_entry_price=bz_price,
                beta=pe["beta"],
                entry_zscore=pe["zscore"],
            )
            trades.append(active_trade)
            pending_entry = None

        # Check exits for active trade
        if active_trade is not None:
            days_in = (dates[i] - active_trade.fill_date).days
            cl_pnl = active_trade.cl_shares * (cl_price - active_trade.cl_entry_price)
            bz_pnl = active_trade.bz_shares * (bz_price - active_trade.bz_entry_price)
            current_pnl = cl_pnl + bz_pnl

            exit_reason = None

            # Time stop
            if days_in >= time_stop:
                exit_reason = "time_stop"
            # Z-score stop
            elif not np.isnan(z) and abs(z) > stop_z:
                exit_reason = "z_stop"
            # Z crosses exit level
            elif not np.isnan(z):
                if active_trade.direction == 1 and z >= exit_z:
                    exit_reason = "z_cross"
                elif active_trade.direction == -1 and z <= exit_z:
                    exit_reason = "z_cross"

            if exit_reason:
                active_trade.exit_date = dates[i]
                active_trade.exit_reason = exit_reason
                active_trade.cl_exit_price = cl_price
                active_trade.bz_exit_price = bz_price
                active_trade.pnl = current_pnl
                active_trade = None

            daily_pnl[i] = current_pnl - (cumulative_pnl[i - 1] if i > 0 else 0)
            cumulative_pnl[i] = current_pnl if active_trade is not None or exit_reason else (cumulative_pnl[i - 1] if i > 0 else 0)
            if exit_reason:
                cumulative_pnl[i] = (cumulative_pnl[i - 1] if i > 0 else 0) + current_pnl - (cumulative_pnl[i - 1] if i > 0 else 0)
        else:
            cumulative_pnl[i] = cumulative_pnl[i - 1] if i > 0 else 0

        in_trade[i] = active_trade is not None
        position_direction[i] = active_trade.direction if active_trade else 0

        # Check entry signals (no active trade, no pending)
        if active_trade is None and pending_entry is None and not np.isnan(z):
            beta = spread_frame["beta"].iloc[i]
            if np.isnan(beta):
                continue
            if z < -entry_z:
                pending_entry = {
                    "signal_date": dates[i],
                    "direction": 1,  # long CL, short BZ
                    "beta": beta,
                    "zscore": z,
                }
            elif z > entry_z:
                pending_entry = {
                    "signal_date": dates[i],
                    "direction": -1,  # short CL, long BZ
                    "beta": beta,
                    "zscore": z,
                }

        portfolio_value[i] = capital + cumulative_pnl[i]

    # Close any remaining open trade
    if active_trade is not None:
        active_trade.exit_date = dates[-1]
        active_trade.exit_reason = "end_of_data"
        active_trade.cl_exit_price = prices["CL"].iloc[-1]
        active_trade.bz_exit_price = prices["BZ"].iloc[-1]
        cl_pnl = active_trade.cl_shares * (active_trade.cl_exit_price - active_trade.cl_entry_price)
        bz_pnl = active_trade.bz_shares * (active_trade.bz_exit_price - active_trade.bz_entry_price)
        active_trade.pnl = cl_pnl + bz_pnl

    # Build equity curve
    equity_curve = pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "daily_pnl": daily_pnl,
            "cumulative_pnl": cumulative_pnl,
            "in_trade": in_trade,
            "position_direction": position_direction,
            "zscore": spread_frame["zscore"].values,
        },
        index=dates,
    )

    # Drawdown
    running_max = equity_curve["portfolio_value"].cummax()
    equity_curve["drawdown"] = (equity_curve["portfolio_value"] - running_max) / running_max

    return equity_curve, trades


def compute_etf_metrics(
    equity_curve: pd.DataFrame,
    trades: list[ETFTrade],
    risk_free: Optional[pd.Series] = None,
) -> dict:
    """Compute performance metrics for the futures backtest."""
    pv = equity_curve["portfolio_value"]
    daily_returns = pv.pct_change().dropna()

    total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
    n_years = len(pv) / 252
    ann_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0

    rf_mean = risk_free.mean() if risk_free is not None else 0.0
    excess_returns = daily_returns - rf_mean / 252
    sharpe = (excess_returns.mean() / excess_returns.std() * np.sqrt(252)
              if excess_returns.std() > 0 else 0.0)

    downside = daily_returns[daily_returns < 0]
    sortino = (excess_returns.mean() / downside.std() * np.sqrt(252)
               if len(downside) > 0 and downside.std() > 0 else 0.0)

    max_dd = equity_curve["drawdown"].min()

    closed_trades = [t for t in trades if t.pnl is not None]
    n_trades = len(closed_trades)
    wins = [t for t in closed_trades if t.pnl > 0]
    win_rate = len(wins) / n_trades if n_trades > 0 else 0
    avg_pnl = np.mean([t.pnl for t in closed_trades]) if n_trades > 0 else 0
    avg_days = (
        np.mean([(t.exit_date - t.fill_date).days for t in closed_trades])
        if n_trades > 0
        else 0
    )

    gross_profit = sum(t.pnl for t in closed_trades if t.pnl > 0)
    gross_loss = abs(sum(t.pnl for t in closed_trades if t.pnl < 0))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "num_trades": n_trades,
        "win_rate": win_rate,
        "avg_pnl_per_trade": avg_pnl,
        "avg_days_in_trade": avg_days,
        "profit_factor": profit_factor,
    }
