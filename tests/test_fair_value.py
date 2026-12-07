"""Tests for src.fair_value module."""

import numpy as np
import pandas as pd
import pytest

from src.fair_value import (
    fair_value_regression,
    fair_value_ratio,
    compute_all_fair_values,
    summarize_fair_value_comparison,
)
from src.spread import compute_log_prices, rolling_ols_hedge_ratio


@pytest.fixture
def synthetic_prices():
    """Synthetic cointegrated prices."""
    np.random.seed(42)
    n = 500
    dates = pd.bdate_range("2018-01-01", periods=n)
    bz_log = np.cumsum(np.random.normal(0, 0.01, n)) + 4.25
    cl_log = 0.5 * bz_log + 2.0 + np.random.normal(0, 0.02, n)
    return pd.DataFrame(
        {"BZ": np.exp(bz_log), "CL": np.exp(cl_log)},
        index=dates,
    )


@pytest.fixture
def hedge_params(synthetic_prices):
    log_prices = compute_log_prices(synthetic_prices)
    return rolling_ols_hedge_ratio(log_prices, window=60)


def test_regression_fair_value_no_lookahead(synthetic_prices, hedge_params):
    """Modifying future prices doesn't change past regression fair values."""
    fv_orig = fair_value_regression(synthetic_prices, hedge_params)

    prices_mod = synthetic_prices.copy()
    prices_mod.iloc[-50:] = prices_mod.iloc[-50:] * 10

    # Hedge params would change too for future rows, but past rows stay same
    log_mod = compute_log_prices(prices_mod)
    params_mod = rolling_ols_hedge_ratio(log_mod, window=60)

    fv_mod = fair_value_regression(prices_mod, params_mod)

    check_end = len(synthetic_prices) - 50
    orig = fv_orig.iloc[:check_end].dropna()
    modified = fv_mod.iloc[:check_end].dropna()
    pd.testing.assert_series_equal(orig, modified, check_names=False)


def test_ratio_fair_value_no_lookahead(synthetic_prices):
    """Modifying future prices doesn't change past ratio fair values."""
    fv_orig = fair_value_ratio(synthetic_prices, lookback=60)

    prices_mod = synthetic_prices.copy()
    prices_mod.iloc[-50:] = prices_mod.iloc[-50:] * 10

    fv_mod = fair_value_ratio(prices_mod, lookback=60)

    check_end = len(synthetic_prices) - 50
    orig = fv_orig.iloc[:check_end].dropna()
    modified = fv_mod.iloc[:check_end].dropna()
    pd.testing.assert_series_equal(orig, modified, check_names=False)


def test_ratio_fair_value_manual():
    """Manual calculation check for ratio method."""
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {
            "BZ": [75.0, 76.5, 78.0, 77.25, 78.75],
            "CL": [70.0, 71.4, 72.8, 72.1, 73.5],
        },
        index=dates,
    )
    # With lookback=3, first 2 rows are NaN
    fv = fair_value_ratio(prices, lookback=3)
    # At row 2 (index 2): ratio = [75/70, 76.5/71.4, 78/72.8], mean ratio
    ratio_0 = 75.0 / 70.0
    ratio_1 = 76.5 / 71.4
    ratio_2 = 78.0 / 72.8
    mean_ratio = (ratio_0 + ratio_1 + ratio_2) / 3.0
    expected = 78.0 / mean_ratio
    assert not np.isnan(fv.iloc[2])
    assert abs(fv.iloc[2] - expected) < 1e-10


def test_all_fair_values_returns_expected_columns(synthetic_prices, hedge_params):
    """Check all expected columns are present."""
    fv = compute_all_fair_values(
        synthetic_prices, hedge_params, lookbacks=[60, 120]
    )
    assert "fair_cl_regression" in fv.columns
    assert "fair_cl_ratio_60d" in fv.columns
    assert "fair_cl_ratio_120d" in fv.columns
    assert "BZ" in fv.columns
    assert "CL" in fv.columns


def test_summarize_fair_value(synthetic_prices, hedge_params):
    """Summary table has expected structure."""
    fv = compute_all_fair_values(
        synthetic_prices, hedge_params, lookbacks=[60, 120]
    )
    summary = summarize_fair_value_comparison(fv)
    assert len(summary) > 0
    assert "correlation" in summary.columns
    assert "mean_abs_error" in summary.columns
    # Correlation should be high for synthetic cointegrated data
    assert all(summary["correlation"] > 0.5)
