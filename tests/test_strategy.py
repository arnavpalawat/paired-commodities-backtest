"""Tests for src.strategy module."""

import numpy as np
import pandas as pd
import pytest

from src.strategy import (
    compute_spread_value_at_expiry,
    run_strategy,
    compute_strategy_metrics,
    SpreadTrade,
)


def _make_test_data(n=100, z_values=None, slv_values=None, fv_values=None):
    """Helper: create minimal test data with some price variation for vol."""
    dates = pd.bdate_range("2020-01-01", periods=n)
    np.random.seed(42)
    gld = 150.0 + np.cumsum(np.random.normal(0, 0.5, n))

    if slv_values is None:
        slv_values = 25.0 + np.cumsum(np.random.normal(0, 0.1, n))
    if z_values is None:
        z_values = np.zeros(n)
    if fv_values is None:
        fv_values = slv_values + 1.0  # fair value slightly above

    spread_frame = pd.DataFrame(
        {
            "GLD": gld, "SLV": slv_values,
            "log_GLD": np.log(gld), "log_SLV": np.log(slv_values),
            "alpha": np.full(n, 0.5), "beta": np.full(n, 0.5),
            "spread": np.zeros(n), "zscore": z_values,
        },
        index=dates,
    )
    prices = pd.DataFrame({"GLD": gld, "SLV": slv_values}, index=dates)
    fair_values = pd.DataFrame(
        {"GLD": gld, "SLV": slv_values, "fair_slv_regression": fv_values},
        index=dates,
    )
    risk_free = pd.Series(0.02, index=dates, name="DTB3")

    return spread_frame, prices, fair_values, risk_free


def _default_cfg():
    return {
        "data": {"tickers": {"gold": "GLD", "silver": "SLV"}},
        "strategy": {
            "expiry_dte": 30,
            "expiry_min_dte": 14,
            "expiry_max_dte": 45,
            "entry_z_threshold": 2.0,
            "position_size_usd": 10000.0,
            "use_fair_value_method": "regression",
            "use_fair_value_lookback": 252,
        },
        "options": {
            "realized_vol_window": 30,
            "vol_premium_multiplier": 1.15,
        },
        "backtest_etf": {"initial_capital": 100000.0},
    }


def test_bull_call_on_negative_zscore():
    """Negative z → bull call spread (SLV cheap)."""
    z = np.zeros(50)
    z[5] = -2.5
    sf, prices, fv, rf = _make_test_data(50, z_values=z)

    eq, trades = run_strategy(sf, prices, fv, rf, cfg=_default_cfg())
    assert len(trades) >= 1
    assert trades[0].direction == "bull_call"


def test_bear_put_on_positive_zscore():
    """Positive z → bear put spread (SLV rich)."""
    z = np.zeros(50)
    z[5] = 2.5
    sf, prices, fv, rf = _make_test_data(50, z_values=z, fv_values=np.full(50, 24.0))

    eq, trades = run_strategy(sf, prices, fv, rf, cfg=_default_cfg())
    assert len(trades) >= 1
    assert trades[0].direction == "bear_put"


def test_fill_date_is_next_business_day():
    """Signal on day t → fill on day t+1."""
    z = np.zeros(50)
    z[5] = -2.5
    sf, prices, fv, rf = _make_test_data(50, z_values=z)

    eq, trades = run_strategy(sf, prices, fv, rf, cfg=_default_cfg())
    assert len(trades) >= 1
    assert trades[0].signal_date == sf.index[5]
    assert trades[0].fill_date == sf.index[6]


def test_spread_value_at_expiry_bull_call():
    """Bull call spread value at expiry."""
    # SLV at 28, K_long=25, K_short=27 → value = min(28-25, 27-25) = 2
    assert compute_spread_value_at_expiry(28, 25, 27, "bull_call") == 2.0
    # SLV at 24 → value = 0
    assert compute_spread_value_at_expiry(24, 25, 27, "bull_call") == 0.0
    # SLV at 26 → value = 1
    assert compute_spread_value_at_expiry(26, 25, 27, "bull_call") == 1.0


def test_spread_value_at_expiry_bear_put():
    """Bear put spread value at expiry."""
    # SLV at 22, K_long=25, K_short=23 → value = min(25-22, 25-23) = 2
    assert compute_spread_value_at_expiry(22, 25, 23, "bear_put") == 2.0
    # SLV at 26 → value = 0
    assert compute_spread_value_at_expiry(26, 25, 23, "bear_put") == 0.0


def test_no_trade_when_z_within_threshold():
    """No trades when z stays within entry threshold."""
    z = np.full(50, 0.5)
    sf, prices, fv, rf = _make_test_data(50, z_values=z)

    eq, trades = run_strategy(sf, prices, fv, rf, cfg=_default_cfg())
    assert len(trades) == 0


def test_strategy_metrics_keys():
    """Metrics returns expected keys."""
    z = np.zeros(80)
    z[5] = -2.5
    sf, prices, fv, rf = _make_test_data(80, z_values=z)

    eq, trades = run_strategy(sf, prices, fv, rf, cfg=_default_cfg())
    metrics = compute_strategy_metrics(eq, trades, rf)

    for key in ["total_return", "sharpe_ratio", "max_drawdown",
                "num_trades", "win_rate", "avg_pnl_per_trade"]:
        assert key in metrics


def test_equity_curve_columns():
    """Equity curve has required columns."""
    z = np.zeros(50)
    sf, prices, fv, rf = _make_test_data(50, z_values=z)

    eq, trades = run_strategy(sf, prices, fv, rf, cfg=_default_cfg())
    for col in ["portfolio_value", "cumulative_pnl", "drawdown"]:
        assert col in eq.columns
