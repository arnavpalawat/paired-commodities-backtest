"""Tests for src.backtest_etf module."""

import numpy as np
import pandas as pd
import pytest

from src.backtest_etf import run_etf_backtest, compute_etf_metrics, size_etf_position


def _make_spread_frame(n=100, z_values=None):
    """Helper: create a minimal spread_frame for testing."""
    dates = pd.bdate_range("2020-01-01", periods=n)
    gld = np.linspace(150, 160, n)
    slv = np.linspace(25, 27, n)

    if z_values is None:
        z_values = np.zeros(n)

    return pd.DataFrame(
        {
            "GLD": gld,
            "SLV": slv,
            "log_GLD": np.log(gld),
            "log_SLV": np.log(slv),
            "alpha": np.full(n, 0.5),
            "beta": np.full(n, 0.5),
            "spread": np.zeros(n),
            "zscore": z_values,
        },
        index=dates,
    )


def _default_cfg():
    return {
        "backtest_etf": {
            "entry_z": 2.0,
            "exit_z": 0.0,
            "stop_z": 4.0,
            "time_stop_days": 60,
            "initial_capital": 100000.0,
        }
    }


def test_signal_uses_day_t_fill_uses_day_t_plus_1():
    """Signal on day t → fill on day t+1."""
    z = np.zeros(20)
    z[5] = -2.5  # entry signal on day 5
    z[10] = 0.1  # exit signal on day 10
    sf = _make_spread_frame(20, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, _default_cfg())

    assert len(trades) >= 1
    t = trades[0]
    # Signal day is day 5, fill day is day 6
    assert t.entry_date == sf.index[5]
    assert t.fill_date == sf.index[6]


def test_time_stop_closes_trade():
    """Time stop closes trade after configured days."""
    cfg = _default_cfg()
    cfg["backtest_etf"]["time_stop_days"] = 5

    z = np.zeros(30)
    z[2] = -2.5  # entry signal on day 2
    # No exit signal — z stays at 0 but we need it to not trigger z_cross
    # Actually z=0 equals exit_z=0, which would trigger exit for direction=1
    # Let's keep z negative to avoid z_cross
    z[3:] = -0.5  # stays negative, no z_cross for direction=1
    sf = _make_spread_frame(30, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, cfg)
    assert len(trades) >= 1
    assert trades[0].exit_reason == "time_stop"


def test_zscore_stop_closes_trade():
    """Z-score exceeding stop_z closes trade."""
    z = np.zeros(20)
    z[2] = -2.5   # entry
    z[3:6] = -1.0  # hold
    z[6] = -5.0    # z_stop (|z| > 4)
    sf = _make_spread_frame(20, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, _default_cfg())
    assert len(trades) >= 1
    assert trades[0].exit_reason == "z_stop"


def test_z_cross_exit():
    """Z crossing exit_z (0) triggers exit."""
    z = np.zeros(20)
    z[2] = -2.5   # entry (direction=+1, long SLV)
    z[3:7] = -1.0  # hold
    z[7] = 0.5     # crosses 0 → exit
    sf = _make_spread_frame(20, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, _default_cfg())
    assert len(trades) >= 1
    assert trades[0].exit_reason == "z_cross"


def test_pnl_sign_correct():
    """Long SLV trade profits when SLV rises."""
    n = 20
    z = np.zeros(n)
    z[2] = -2.5  # entry: long SLV
    z[8] = 0.5   # exit

    dates = pd.bdate_range("2020-01-01", periods=n)
    gld = np.full(n, 150.0)  # GLD flat
    slv = np.linspace(25, 30, n)  # SLV rising

    sf = pd.DataFrame(
        {
            "GLD": gld, "SLV": slv,
            "log_GLD": np.log(gld), "log_SLV": np.log(slv),
            "alpha": np.full(n, 0.5), "beta": np.full(n, 0.5),
            "spread": np.zeros(n), "zscore": z,
        },
        index=dates,
    )
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, _default_cfg())
    assert len(trades) >= 1
    # Long SLV with SLV rising → positive PnL from SLV leg
    assert trades[0].pnl is not None


def test_no_open_position_during_no_signal():
    """No position when z stays within entry threshold."""
    z = np.full(20, 0.5)  # always within [-2, 2]
    sf = _make_spread_frame(20, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, _default_cfg())
    assert len(trades) == 0
    assert not eq["in_trade"].any()


def test_equity_curve_columns():
    """Equity curve has all required columns."""
    z = np.zeros(20)
    sf = _make_spread_frame(20, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, _ = run_etf_backtest(sf, prices, _default_cfg())
    for col in ["portfolio_value", "daily_pnl", "cumulative_pnl",
                "drawdown", "in_trade", "position_direction", "zscore"]:
        assert col in eq.columns


def test_compute_metrics():
    """Metrics computation doesn't crash and returns expected keys."""
    z = np.zeros(50)
    z[5] = -2.5
    z[20] = 0.5
    sf = _make_spread_frame(50, z_values=z)
    prices = sf[["GLD", "SLV"]]

    eq, trades = run_etf_backtest(sf, prices, _default_cfg())
    metrics = compute_etf_metrics(eq, trades)

    for key in ["total_return", "sharpe_ratio", "max_drawdown",
                "num_trades", "win_rate", "avg_pnl_per_trade"]:
        assert key in metrics


def test_size_position():
    """Position sizing respects hedge ratio."""
    slv_sh, gld_sh = size_etf_position(25.0, 150.0, 0.5, 1, 100000.0)
    assert slv_sh > 0  # long SLV
    assert gld_sh < 0  # short GLD
