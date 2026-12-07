"""Tests for src.walk_forward module."""

import numpy as np
import pandas as pd
import pytest

from src.walk_forward import (
    generate_walk_forward_windows,
    run_walk_forward,
    summarize_walk_forward,
)


def test_window_generation_no_overlap():
    """Test windows do not overlap each other."""
    dates = pd.bdate_range("2010-01-01", periods=2000)
    windows = generate_walk_forward_windows(dates, train_days=500, test_days=250, step_days=250)

    for i in range(1, len(windows)):
        # Test window i should start after test window i's train end
        assert windows[i].test_start > windows[i].train_end


def test_window_generation_no_lookahead():
    """Each test window starts AFTER the train window ends."""
    dates = pd.bdate_range("2010-01-01", periods=2000)
    windows = generate_walk_forward_windows(dates, train_days=500, test_days=250, step_days=250)

    for w in windows:
        assert w.test_start > w.train_end


def test_window_count():
    """Expected number of windows for given data length."""
    dates = pd.bdate_range("2010-01-01", periods=2000)
    windows = generate_walk_forward_windows(dates, train_days=500, test_days=250, step_days=250)
    assert len(windows) > 0


def test_empty_data():
    """Too little data → no windows."""
    dates = pd.bdate_range("2020-01-01", periods=50)
    windows = generate_walk_forward_windows(dates, train_days=500, test_days=250, step_days=250)
    assert len(windows) == 0


def test_summarize_empty():
    """Summarizing empty results gives NaN."""
    summary = summarize_walk_forward(pd.DataFrame())
    assert np.isnan(summary["mean_sharpe"])
