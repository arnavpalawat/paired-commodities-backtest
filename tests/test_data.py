"""Tests for src.data module."""

import pandas as pd
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import shutil

from src.data import (
    load_config,
    validate_prices,
    align_to_common_index,
    download_equity_prices,
    download_risk_free_rate,
)


@pytest.fixture
def sample_prices():
    """Create a simple prices DataFrame for testing."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    return pd.DataFrame(
        {
            "GLD": np.random.uniform(150, 180, 100),
            "SLV": np.random.uniform(20, 30, 100),
        },
        index=dates,
    )


@pytest.fixture
def sample_risk_free():
    """Create a simple risk-free rate Series."""
    dates = pd.bdate_range("2020-01-01", periods=110)
    return pd.Series(
        np.random.uniform(0.01, 0.05, 110),
        index=dates,
        name="DTB3",
    )


def test_load_config():
    """Config loads and has expected top-level keys."""
    cfg = load_config()
    assert "data" in cfg
    assert "spread" in cfg
    assert "options" in cfg
    assert cfg["data"]["tickers"]["gold"] == "GLD"


def test_validate_detects_nan_gap(sample_prices):
    """Inserting a NaN is detected by validate_prices."""
    sample_prices.iloc[10, 0] = np.nan
    issues = validate_prices(sample_prices)
    assert len(issues["gaps"]) >= 1
    assert issues["gaps"][0][1] == "GLD"


def test_validate_clean_data(sample_prices):
    """Clean data produces no gaps."""
    issues = validate_prices(sample_prices)
    assert len(issues["gaps"]) == 0


def test_validate_raises_on_too_many_nans(sample_prices):
    """More than 5% NaN triggers ValueError."""
    sample_prices.iloc[:10, 0] = np.nan  # 10% NaN
    with pytest.raises(ValueError, match="Too many NaN"):
        validate_prices(sample_prices)


def test_align_drops_mismatched_dates(sample_prices, sample_risk_free):
    """Inner join keeps only overlapping dates."""
    aligned_prices, aligned_rf = align_to_common_index(sample_prices, sample_risk_free)
    assert len(aligned_prices) == len(aligned_rf)
    assert aligned_prices.index.equals(aligned_rf.index)


def test_risk_free_ffill(sample_prices):
    """Gaps in risk-free data are forward-filled before alignment."""
    dates = pd.bdate_range("2020-01-01", periods=100)
    rf = pd.Series(index=dates, dtype=float, name="DTB3")
    rf.iloc[0] = 0.02
    rf.iloc[50] = 0.03
    # Rest are NaN — align should ffill
    aligned_prices, aligned_rf = align_to_common_index(sample_prices, rf)
    assert not aligned_rf.isna().any()


def test_no_future_data_in_index(sample_prices):
    """Max date should not exceed today."""
    assert sample_prices.index.max() <= pd.Timestamp.now()


def test_cache_roundtrip_parquet():
    """Write parquet cache and re-read gives identical data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        dates = pd.bdate_range("2020-01-01", periods=50)
        expected = pd.DataFrame(
            {"TEST": np.arange(50, dtype=float)},
            index=dates,
        )
        expected.index.name = "Date"

        # Mock yfinance download
        mock_df = pd.DataFrame({"Close": expected["TEST"].values}, index=dates)
        mock_df.index.name = "Date"

        with patch("src.data.yf.download") as mock_dl:
            mock_dl.return_value = mock_df
            prices = download_equity_prices(
                ["TEST"], "2020-01-01", None, cache_dir, "parquet", force_refresh=True
            )

        # Verify cache file exists
        assert (cache_dir / "TEST.parquet").exists()

        # Re-read from cache
        prices2 = download_equity_prices(
            ["TEST"], "2020-01-01", None, cache_dir, "parquet", force_refresh=False
        )
        pd.testing.assert_frame_equal(prices, prices2, check_freq=False)


def test_stale_price_detection():
    """Prices unchanged for >5 days are flagged."""
    dates = pd.bdate_range("2020-01-01", periods=20)
    prices = pd.DataFrame(
        {
            "GLD": [100.0] * 20,  # all same = stale
            "SLV": np.arange(20, dtype=float) + 20,
        },
        index=dates,
    )
    issues = validate_prices(prices)
    assert len(issues["stale_prices"]) > 0
    assert all(t == "GLD" for _, t in issues["stale_prices"])
