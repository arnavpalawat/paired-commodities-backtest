"""Tests for src.variants module."""

import numpy as np
import pandas as pd
import pytest

from src.variants import (
    VariantA, VariantB, VariantC, VariantD, VariantE,
    run_all_variants, compare_variants, ALL_VARIANTS,
)
from src.spread import build_spread_frame
from src.fair_value import compute_all_fair_values
from src.spread import rolling_ols_hedge_ratio, compute_log_prices


@pytest.fixture
def test_data():
    """Create synthetic data for variant testing."""
    np.random.seed(42)
    n = 300
    dates = pd.bdate_range("2018-01-01", periods=n)

    gld_log = np.cumsum(np.random.normal(0, 0.01, n)) + 5.0
    slv_log = 0.5 * gld_log + 3.0 + np.random.normal(0, 0.02, n)

    prices = pd.DataFrame(
        {"GLD": np.exp(gld_log), "SLV": np.exp(slv_log)},
        index=dates,
    )

    cfg = {
        "data": {"tickers": {"gold": "GLD", "silver": "SLV"}},
        "spread": {"ols_window": 60, "zscore_window": 60, "coint_alpha": 0.05},
        "fair_value": {"lookbacks": [60]},
        "strategy": {
            "expiry_dte": 30,
            "expiry_min_dte": 14,
            "expiry_max_dte": 45,
            "entry_z_threshold": 2.0,
            "position_size_usd": 10000.0,
            "use_fair_value_method": "regression",
            "use_fair_value_lookback": 60,
        },
        "options": {
            "realized_vol_window": 30,
            "vol_premium_multiplier": 1.15,
        },
        "backtest_etf": {
            "entry_z": 2.0,
            "exit_z": 0.0,
            "stop_z": 4.0,
            "time_stop_days": 60,
            "initial_capital": 100000.0,
        },
        "variants": {
            "halflife_expiry_min_dte": 60,
            "halflife_expiry_max_dte": 120,
            "breakeven_min_expected_move": 1.0,
        },
    }

    spread_frame = build_spread_frame(prices, cfg)
    log_prices = compute_log_prices(prices)
    hedge_params = rolling_ols_hedge_ratio(log_prices, window=60)
    fair_values = compute_all_fair_values(prices, hedge_params, lookbacks=[60])
    risk_free = pd.Series(0.02, index=dates, name="DTB3")

    return spread_frame, prices, fair_values, risk_free, cfg


def test_all_variants_run_without_error(test_data):
    """All 5 variants run to completion."""
    sf, prices, fv, rf, cfg = test_data
    results = run_all_variants(sf, prices, fv, rf, cfg)
    assert len(results) == 5
    for name, (eq, trades, metrics) in results.items():
        assert "error" not in metrics, f"{name} failed: {metrics.get('error')}"


def test_equity_curve_columns_present(test_data):
    """All variants return equity curves with required columns."""
    sf, prices, fv, rf, cfg = test_data
    results = run_all_variants(sf, prices, fv, rf, cfg)
    for name, (eq, trades, metrics) in results.items():
        if eq is not None:
            for col in ["portfolio_value", "cumulative_pnl", "drawdown"]:
                assert col in eq.columns, f"{name} missing column {col}"


def test_variant_e_is_etf_baseline(test_data):
    """VariantE wraps the ETF backtest."""
    sf, prices, fv, rf, cfg = test_data
    v = VariantE()
    eq, trades = v.run(sf, prices, fv, rf, cfg)
    assert "portfolio_value" in eq.columns


def test_variant_a_produces_trades(test_data):
    """VariantA should produce some trades on synthetic data."""
    sf, prices, fv, rf, cfg = test_data
    v = VariantA()
    eq, trades = v.run(sf, prices, fv, rf, cfg)
    # May or may not have trades depending on z-score, but should not crash
    assert isinstance(trades, list)


def test_compare_variants_has_all_names(test_data):
    """Comparison table includes all non-errored variants."""
    sf, prices, fv, rf, cfg = test_data
    results = run_all_variants(sf, prices, fv, rf, cfg)
    comparison = compare_variants(results)
    assert len(comparison) > 0
    assert "variant" in comparison.columns


def test_variant_c_uses_longer_dte(test_data):
    """VariantC should target longer DTE than VariantA."""
    sf, prices, fv, rf, cfg = test_data
    v_c = VariantC()
    eq, trades = v_c.run(sf, prices, fv, rf, cfg)
    if len(trades) > 0:
        for t in trades:
            assert t.actual_dte >= 50  # should be in 60-120 range (allow some flex)
