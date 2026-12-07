"""Silver-only vertical spread strategy: the original pairs-to-options idea."""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.data import load_config
from src.options import (
    get_volatility,
    price_vertical_spread,
    select_expiry_date,
    select_strike,
)

log = logging.getLogger(__name__)


@dataclass
class SpreadTrade:
    signal_date: pd.Timestamp
    fill_date: pd.Timestamp
    expiry_date: pd.Timestamp
    actual_dte: int
    direction: str              # 'bull_call' or 'bear_put'
    slv_at_signal: float
    gld_at_signal: float
    fair_slv_at_signal: float
    zscore_at_signal: float
    k_long: float
    k_short: float
    vol_used: float
    vol_source: str
    risk_free_used: float
    net_debit: float
    max_profit: float
    max_loss: float
    breakeven: float
    num_contracts: int = 1
    slv_at_expiry: Optional[float] = None
    spread_value_at_expiry: Optional[float] = None
    gross_pnl: Optional[float] = None
    net_pnl: Optional[float] = None
    closed: bool = False


def compute_spread_value_at_expiry(
    slv_price: float,
    k_long: float,
    k_short: float,
    spread_type: str,
) -> float:
    """Intrinsic value of a vertical spread at expiry."""
    if spread_type == "bull_call":
        return max(0, min(slv_price - k_long, k_short - k_long))
    elif spread_type == "bear_put":
        return max(0, min(k_long - slv_price, k_long - k_short))
    else:
        raise ValueError(f"Unknown spread_type: {spread_type}")


def run_strategy(
    spread_frame: pd.DataFrame,
    prices: pd.DataFrame,
    fair_values: pd.DataFrame,
    risk_free: pd.Series,
    cfg: Optional[dict] = None,
    gvz: Optional[pd.Series] = None,
    cost_model=None,
    expiry_min_dte: Optional[int] = None,
    expiry_max_dte: Optional[int] = None,
    expiry_dte: Optional[int] = None,
    entry_filter=None,
) -> tuple[pd.DataFrame, list[SpreadTrade]]:
    """Main strategy loop.

    Signal at day t close → fill at day t+1 close. Hold to expiry.
    Optional entry_filter: callable(spread_trade_candidate) -> bool.
    """
    if cfg is None:
        cfg = load_config()

    strat_cfg = cfg["strategy"]
    threshold = strat_cfg["entry_z_threshold"]
    position_size = strat_cfg["position_size_usd"]
    fv_method = strat_cfg.get("use_fair_value_method", "regression")
    fv_lookback = strat_cfg.get("use_fair_value_lookback", 252)

    _expiry_dte = expiry_dte or strat_cfg.get("expiry_dte", 30)
    _min_dte = expiry_min_dte or strat_cfg.get("expiry_min_dte", 14)
    _max_dte = expiry_max_dte or strat_cfg.get("expiry_max_dte", 45)

    # Pick fair value column
    if fv_method == "regression":
        fv_col = "fair_slv_regression"
    else:
        fv_col = f"fair_slv_ratio_{fv_lookback}d"

    if fv_col not in fair_values.columns:
        raise ValueError(f"Fair value column '{fv_col}' not found. Available: {list(fair_values.columns)}")

    dates = spread_frame.index
    n = len(dates)
    capital = cfg["backtest_etf"]["initial_capital"]

    # Output
    portfolio_value = np.full(n, capital)
    daily_pnl = np.zeros(n)
    cumulative_pnl = np.zeros(n)
    in_trade = np.zeros(n, dtype=bool)
    trade_direction = np.full(n, "", dtype=object)

    trades: list[SpreadTrade] = []
    open_trades: list[SpreadTrade] = []
    pending_entry: Optional[dict] = None

    for i in range(n):
        z = spread_frame["zscore"].iloc[i]
        slv_price = prices["SLV"].iloc[i]
        gld_price = prices["GLD"].iloc[i]
        date = dates[i]

        # Process pending entry
        if pending_entry is not None:
            pe = pending_entry
            # Price the spread using fill-day data
            vol, vol_src = get_volatility(prices, date, "SLV", cfg, gvz)
            rf = risk_free.iloc[i] if i < len(risk_free) else 0.02

            fair_slv = pe["fair_slv"]
            direction = pe["direction"]

            if direction == "bull_call":
                k_long = select_strike(slv_price)
                k_short = select_strike(fair_slv)
                if k_short <= k_long:
                    k_short = k_long + 0.50
            else:  # bear_put
                k_long = select_strike(slv_price)
                k_short = select_strike(fair_slv)
                if k_short >= k_long:
                    k_short = k_long - 0.50

            expiry_date, actual_dte = select_expiry_date(
                date, _expiry_dte, _min_dte, _max_dte
            )

            spread_obj = price_vertical_spread(
                slv_price, k_long, k_short, actual_dte, rf, vol, direction, vol_src
            )

            if spread_obj.net_debit <= 0:
                pending_entry = None
                continue

            num_contracts = max(1, int(position_size / (spread_obj.net_debit * 100)))

            trade = SpreadTrade(
                signal_date=pe["signal_date"],
                fill_date=date,
                expiry_date=expiry_date,
                actual_dte=actual_dte,
                direction=direction,
                slv_at_signal=pe["slv_price"],
                gld_at_signal=pe["gld_price"],
                fair_slv_at_signal=fair_slv,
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

            # Apply entry filter if provided
            if entry_filter and not entry_filter(trade):
                pending_entry = None
                continue

            # Apply costs at entry
            if cost_model:
                from src.costs import apply_option_costs
                cost = apply_option_costs(
                    trade.net_debit, slv_price, num_contracts, cost_model
                )
                trade.net_debit = cost / num_contracts if num_contracts > 0 else cost

            trades.append(trade)
            open_trades.append(trade)
            pending_entry = None

        # Check expiry for open trades
        newly_closed = []
        for t in open_trades:
            if date >= t.expiry_date:
                # Find SLV price at expiry
                t.slv_at_expiry = slv_price
                t.spread_value_at_expiry = compute_spread_value_at_expiry(
                    slv_price, t.k_long, t.k_short, t.direction
                )
                t.gross_pnl = (t.spread_value_at_expiry - t.net_debit) * t.num_contracts * 100
                t.net_pnl = t.gross_pnl  # costs already applied to net_debit
                t.closed = True
                newly_closed.append(t)

        for t in newly_closed:
            open_trades.remove(t)

        # Track PnL
        realized = sum(t.net_pnl for t in trades if t.closed and t.net_pnl is not None)
        # Unrealized: approximate open trades at current intrinsic
        unrealized = 0
        for t in open_trades:
            current_value = compute_spread_value_at_expiry(
                slv_price, t.k_long, t.k_short, t.direction
            )
            unrealized += (current_value - t.net_debit) * t.num_contracts * 100

        cumulative_pnl[i] = realized + unrealized
        daily_pnl[i] = cumulative_pnl[i] - (cumulative_pnl[i - 1] if i > 0 else 0)
        in_trade[i] = len(open_trades) > 0
        if open_trades:
            trade_direction[i] = open_trades[0].direction
        portfolio_value[i] = capital + cumulative_pnl[i]

        # Check entry signals (only if no open trades and no pending)
        if len(open_trades) == 0 and pending_entry is None and not np.isnan(z):
            if fv_col in fair_values.columns:
                fv = fair_values[fv_col].iloc[i]
            else:
                continue

            if np.isnan(fv):
                continue

            if z < -threshold:
                pending_entry = {
                    "signal_date": date,
                    "direction": "bull_call",
                    "slv_price": slv_price,
                    "gld_price": gld_price,
                    "fair_slv": fv,
                    "zscore": z,
                }
            elif z > threshold:
                pending_entry = {
                    "signal_date": date,
                    "direction": "bear_put",
                    "slv_price": slv_price,
                    "gld_price": gld_price,
                    "fair_slv": fv,
                    "zscore": z,
                }

    # Close remaining open trades at last price
    for t in open_trades:
        t.slv_at_expiry = prices["SLV"].iloc[-1]
        t.spread_value_at_expiry = compute_spread_value_at_expiry(
            t.slv_at_expiry, t.k_long, t.k_short, t.direction
        )
        t.gross_pnl = (t.spread_value_at_expiry - t.net_debit) * t.num_contracts * 100
        t.net_pnl = t.gross_pnl
        t.closed = True

    equity_curve = pd.DataFrame(
        {
            "portfolio_value": portfolio_value,
            "daily_pnl": daily_pnl,
            "cumulative_pnl": cumulative_pnl,
            "in_trade": in_trade,
            "trade_direction": trade_direction,
            "zscore": spread_frame["zscore"].values,
        },
        index=dates,
    )
    running_max = equity_curve["portfolio_value"].cummax()
    equity_curve["drawdown"] = (equity_curve["portfolio_value"] - running_max) / running_max

    return equity_curve, trades


def compute_strategy_metrics(
    equity_curve: pd.DataFrame,
    trades: list[SpreadTrade],
    risk_free: Optional[pd.Series] = None,
) -> dict:
    """Compute performance metrics for the options strategy."""
    pv = equity_curve["portfolio_value"]
    daily_returns = pv.pct_change().dropna()

    total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
    n_years = len(pv) / 252
    if n_years > 0 and (1 + total_return) > 0:
        ann_return = (1 + total_return) ** (1 / n_years) - 1
    else:
        ann_return = 0

    rf_mean = risk_free.mean() if risk_free is not None else 0.0
    excess_returns = daily_returns - rf_mean / 252
    sharpe = (excess_returns.mean() / excess_returns.std() * np.sqrt(252)
              if excess_returns.std() > 0 else 0.0)

    max_dd = equity_curve["drawdown"].min()

    closed_trades = [t for t in trades if t.closed and t.net_pnl is not None]
    n_trades = len(closed_trades)
    wins = [t for t in closed_trades if t.net_pnl > 0]
    full_wins = [t for t in closed_trades if t.gross_pnl is not None and t.spread_value_at_expiry is not None
                 and abs(t.spread_value_at_expiry - abs(t.k_short - t.k_long)) < 0.01]

    win_rate = len(wins) / n_trades if n_trades > 0 else 0
    full_win_rate = len(full_wins) / n_trades if n_trades > 0 else 0
    avg_pnl = np.mean([t.net_pnl for t in closed_trades]) if n_trades > 0 else 0
    avg_days = (
        np.mean([t.actual_dte for t in closed_trades]) if n_trades > 0 else 0
    )

    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "num_trades": n_trades,
        "win_rate": win_rate,
        "full_win_rate": full_win_rate,
        "avg_pnl_per_trade": avg_pnl,
        "avg_days_in_trade": avg_days,
        "avg_net_debit": np.mean([t.net_debit for t in closed_trades]) if n_trades > 0 else 0,
        "avg_max_profit": np.mean([t.max_profit for t in closed_trades]) if n_trades > 0 else 0,
    }
