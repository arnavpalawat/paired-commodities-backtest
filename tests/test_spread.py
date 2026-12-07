"""Tests for src.spread module."""

import numpy as np
import pandas as pd
import pytest

from src.spread import (
    compute_log_prices,
    rolling_ols_hedge_ratio,
    compute_spread,
    compute_zscore,
    engle_granger_full,
    compute_halflife,
    build_spread_frame,
)


@pytest.fixture
def synthetic_prices():
    """Create synthetic cointegrated prices for testing."""
    np.random.seed(42)
    n = 500
    dates = pd.bdate_range("2018-01-01", periods=n)

    # GLD: random walk
    gld_log = np.cumsum(np.random.normal(0, 0.01, n)) + 5.0
    # SLV: cointegrated with GLD (beta=0.5, plus noise)
    slv_log = 0.5 * gld_log + 3.0 + np.random.normal(0, 0.02, n)

    return pd.DataFrame(
        {"GLD": np.exp(gld_log), "SLV": np.exp(slv_log)},
        index=dates,
    )


def test_compute_log_prices(synthetic_prices):
    """Log prices have expected columns."""
    log_prices = compute_log_prices(synthetic_prices)
    assert "log_GLD" in log_prices.columns
    assert "log_SLV" in log_prices.columns
    assert len(log_prices) == len(synthetic_prices)


def test_rolling_ols_no_lookahead(synthetic_prices):
    """Rolling OLS at day t does not use data from day t+1 onward.

    Strategy: modify a future row and verify past betas are unchanged.
    """
    log_prices = compute_log_prices(synthetic_prices)

    # Compute with original data
    params_orig = rolling_ols_hedge_ratio(log_prices, window=60)

    # Modify the last 50 rows drastically
    log_prices_modified = log_prices.copy()
    log_prices_modified.iloc[-50:, :] = 999.0

    params_modified = rolling_ols_hedge_ratio(log_prices_modified, window=60)

    # Rows before the modification should be identical
    check_end = len(log_prices) - 50
    pd.testing.assert_frame_equal(
        params_orig.iloc[:check_end],
        params_modified.iloc[:check_end],
    )


def test_zscore_no_lookahead(synthetic_prices):
    """Z-score at row t does not depend on row t+1.

    Modify row t+1 and confirm z_t is unchanged.
    """
    log_prices = compute_log_prices(synthetic_prices)
    params = rolling_ols_hedge_ratio(log_prices, window=60)
    spread = compute_spread(log_prices, params)

    zscore_orig = compute_zscore(spread, window=60)

    # Modify last 50 entries of spread
    spread_modified = spread.copy()
    spread_modified.iloc[-50:] = 999.0

    zscore_modified = compute_zscore(spread_modified, window=60)

    check_end = len(spread) - 50
    valid_orig = zscore_orig.iloc[:check_end].dropna()
    valid_modified = zscore_modified.iloc[:check_end].dropna()

    pd.testing.assert_series_equal(valid_orig, valid_modified)


def test_halflife_formula():
    """Test half-life with known phi.

    AR(1) coefficient = 0.9 → half_life = -ln(2)/ln(0.9) ≈ 6.58 days.
    """
    np.random.seed(42)
    n = 5000
    # Generate mean-reverting series with known AR(1) coefficient
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.9 * spread[i - 1] + np.random.normal(0, 0.1)

    spread_series = pd.Series(spread, index=pd.bdate_range("2000-01-01", periods=n))
    result = compute_halflife(spread_series)

    expected_hl = -np.log(2) / np.log(0.9)  # ≈ 6.58
    assert result["mean_reverting"]
    assert abs(result["half_life_days"] - expected_hl) < 1.0


def test_halflife_verdict_mentions_expiry():
    """Verdict string references DTE or expiry."""
    np.random.seed(42)
    n = 1000
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.95 * spread[i - 1] + np.random.normal(0, 0.1)
    spread_series = pd.Series(spread, index=pd.bdate_range("2000-01-01", periods=n))

    result = compute_halflife(spread_series)
    verdict = result["verdict"].lower()
    assert "expir" in verdict or "dte" in verdict or "option" in verdict


def test_spread_is_stationary_for_cointegrated_input(synthetic_prices):
    """Cointegrated synthetic data should pass cointegration test."""
    log_prices = compute_log_prices(synthetic_prices)
    result = engle_granger_full(log_prices)
    # With our synthetic cointegrated data, p-value should be low
    assert result["p_value"] < 0.10  # lenient threshold for synthetic data


def test_build_spread_frame_columns(synthetic_prices):
    """build_spread_frame returns all expected columns."""
    cfg = {
        "spread": {"ols_window": 60, "zscore_window": 60, "coint_alpha": 0.05}
    }
    frame = build_spread_frame(synthetic_prices, cfg=cfg)
    expected_cols = [
        "GLD", "SLV", "log_GLD", "log_SLV",
        "alpha", "beta", "spread", "zscore", "half_life_days",
    ]
    for col in expected_cols:
        assert col in frame.columns, f"Missing column: {col}"


def test_build_spread_frame_no_future_leakage(synthetic_prices):
    """build_spread_frame: modifying future prices doesn't change past spread values."""
    cfg = {
        "spread": {"ols_window": 60, "zscore_window": 60, "coint_alpha": 0.05}
    }

    frame_orig = build_spread_frame(synthetic_prices, cfg=cfg)

    prices_modified = synthetic_prices.copy()
    prices_modified.iloc[-50:] = prices_modified.iloc[-50:] * 10

    frame_modified = build_spread_frame(prices_modified, cfg=cfg)

    # First 400 rows (of 500) should be identical for spread and zscore
    check_end = len(synthetic_prices) - 50
    for col in ["spread", "zscore"]:
        orig = frame_orig[col].iloc[:check_end].dropna()
        modified = frame_modified[col].iloc[:check_end].dropna()
        pd.testing.assert_series_equal(orig, modified, check_names=False)
