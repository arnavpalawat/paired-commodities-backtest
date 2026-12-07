"""Tests for src.options module."""

import numpy as np
import pandas as pd
import pytest

from src.options import (
    black_scholes_price,
    black_scholes_greeks,
    price_option,
    price_vertical_spread,
    select_strike,
    select_expiry_date,
    get_volatility,
)


def test_bs_atm_call_known_value():
    """S=100, K=100, T=1.0, r=0.05, sigma=0.2 → ~10.4506."""
    price = black_scholes_price(100, 100, 1.0, 0.05, 0.2, "call")
    assert abs(price - 10.4506) < 0.01


def test_bs_put_call_parity():
    """Put-call parity: call - put == S - K*exp(-rT)."""
    params = [
        (100, 100, 1.0, 0.05, 0.2),
        (50, 55, 0.5, 0.03, 0.3),
        (200, 180, 0.25, 0.04, 0.15),
        (30, 35, 2.0, 0.02, 0.4),
        (100, 90, 0.1, 0.01, 0.25),
    ]
    for S, K, T, r, sigma in params:
        call = black_scholes_price(S, K, T, r, sigma, "call")
        put = black_scholes_price(S, K, T, r, sigma, "put")
        parity = S - K * np.exp(-r * T)
        assert abs((call - put) - parity) < 1e-8, f"Parity failed for {(S, K, T, r, sigma)}"


def test_greeks_delta_range():
    """Call delta in (0, 1), put delta in (-1, 0)."""
    g_call = black_scholes_greeks(100, 100, 0.5, 0.05, 0.2, "call")
    g_put = black_scholes_greeks(100, 100, 0.5, 0.05, 0.2, "put")
    assert 0 < g_call["delta"] < 1
    assert -1 < g_put["delta"] < 0


def test_vega_symmetry():
    """Vega of call == vega of put (same params)."""
    g_call = black_scholes_greeks(100, 100, 0.5, 0.05, 0.2, "call")
    g_put = black_scholes_greeks(100, 100, 0.5, 0.05, 0.2, "put")
    assert abs(g_call["vega"] - g_put["vega"]) < 1e-10


def test_theta_negative():
    """Theta should be negative for long options (time decay)."""
    g = black_scholes_greeks(100, 100, 0.5, 0.05, 0.2, "call")
    assert g["theta"] < 0


def test_zero_dte_returns_intrinsic():
    """With T=0, price equals intrinsic value."""
    # ITM call
    assert abs(black_scholes_price(110, 100, 0, 0.05, 0.2, "call") - 10) < 1e-10
    # OTM call
    assert abs(black_scholes_price(90, 100, 0, 0.05, 0.2, "call") - 0) < 1e-10
    # ITM put
    assert abs(black_scholes_price(90, 100, 0, 0.05, 0.2, "put") - 10) < 1e-10


def test_bull_call_max_profit():
    """Max profit = (K_short - K_long) - net_debit."""
    spread = price_vertical_spread(100, 100, 110, 30, 0.05, 0.2, "bull_call")
    expected_max = (110 - 100) - spread.net_debit
    assert abs(spread.max_profit - expected_max) < 1e-10


def test_bear_put_max_loss():
    """Max loss = net_debit."""
    spread = price_vertical_spread(100, 100, 90, 30, 0.05, 0.2, "bear_put")
    assert abs(spread.max_loss - spread.net_debit) < 1e-10


def test_select_strike_rounding():
    """Strike rounding to $0.50 increments."""
    assert select_strike(19.73, 0.50) == 19.50
    assert select_strike(19.76, 0.50) == 20.00
    assert select_strike(20.0, 0.50) == 20.00
    assert select_strike(19.24, 0.50) == 19.00


def test_select_expiry_finds_friday():
    """Expiry should land on a Friday."""
    signal = pd.Timestamp("2024-01-15")  # Monday
    expiry, dte = select_expiry_date(signal, 30, 14, 45)
    assert expiry.weekday() == 4  # Friday


def test_select_expiry_in_range():
    """DTE should be within [min_dte, max_dte] when possible."""
    signal = pd.Timestamp("2024-01-15")
    expiry, dte = select_expiry_date(signal, 30, 14, 45)
    assert 14 <= dte <= 45 + 7  # allow small overflow from Friday search


def test_vol_source_flag_propagates():
    """OptionPrice carries the vol_source label."""
    opt = price_option(100, 100, 30, 0.05, 0.2, "call", vol_source="GVZ")
    assert opt.vol_source == "GVZ"


def test_get_volatility_realized_fallback():
    """When no GVZ data, falls back to realized vol."""
    dates = pd.bdate_range("2020-01-01", periods=60)
    np.random.seed(42)
    prices = pd.DataFrame(
        {
            "GLD": 150 + np.cumsum(np.random.normal(0, 1, 60)),
            "SLV": 25 + np.cumsum(np.random.normal(0, 0.5, 60)),
        },
        index=dates,
    )
    cfg = {
        "data": {"tickers": {"gold": "GLD", "silver": "SLV"}},
        "options": {"realized_vol_window": 30, "vol_premium_multiplier": 1.15},
    }
    vol, source = get_volatility(prices, dates[50], "SLV", cfg, gvz=None)
    assert source == "realized"
    assert vol > 0


def test_get_volatility_gvz_for_gold():
    """When GVZ available, gold uses GVZ directly."""
    dates = pd.bdate_range("2020-01-01", periods=60)
    np.random.seed(42)
    prices = pd.DataFrame(
        {
            "GLD": 150 + np.cumsum(np.random.normal(0, 1, 60)),
            "SLV": 25 + np.cumsum(np.random.normal(0, 0.5, 60)),
        },
        index=dates,
    )
    gvz = pd.Series(20.0, index=dates, name="GVZ")  # 20% vol
    cfg = {
        "data": {"tickers": {"gold": "GLD", "silver": "SLV"}},
        "options": {"realized_vol_window": 30, "vol_premium_multiplier": 1.15},
    }
    vol, source = get_volatility(prices, dates[50], "GLD", cfg, gvz=gvz)
    assert source == "GVZ"
    assert abs(vol - 0.20) < 1e-10
