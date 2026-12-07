"""Walk-forward testing: fit on rolling past window, test on unseen period."""

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from src.data import load_config

log = logging.getLogger(__name__)


@dataclass
class WalkForwardWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    window_number: int


def generate_walk_forward_windows(
    index: pd.DatetimeIndex,
    train_days: int = 756,
    test_days: int = 252,
    step_days: int = 63,
) -> list[WalkForwardWindow]:
    """Generate non-overlapping test windows.

    Train: [t0, t0+train_days). Test: [t0+train_days, t0+train_days+test_days).
    Next iteration starts at t0 + step_days.
    """
    windows = []
    n = len(index)
    i = 0
    win_num = 0

    while True:
        train_end_idx = i + train_days
        test_end_idx = train_end_idx + test_days

        if train_end_idx >= n or test_end_idx > n:
            break

        windows.append(
            WalkForwardWindow(
                train_start=index[i],
                train_end=index[train_end_idx - 1],
                test_start=index[train_end_idx],
                test_end=index[min(test_end_idx - 1, n - 1)],
                window_number=win_num,
            )
        )
        win_num += 1
        i += step_days

    return windows


def run_walk_forward(
    spread_frame: pd.DataFrame,
    prices: pd.DataFrame,
    fair_values: pd.DataFrame,
    risk_free: pd.Series,
    cfg: dict,
    variant_factory: Callable,
    gvz: Optional[pd.Series] = None,
    cost_model=None,
) -> pd.DataFrame:
    """Run walk-forward testing for a single variant.

    For each window, slices data to test period and runs the variant.
    spread_frame already has rolling params computed from past data at each row,
    so no re-fitting is needed.
    """
    wf_cfg = cfg.get("walk_forward", {})
    train_days = wf_cfg.get("train_window_days", 756)
    test_days = wf_cfg.get("test_window_days", 252)
    step_days = wf_cfg.get("step_days", 63)

    windows = generate_walk_forward_windows(
        spread_frame.index, train_days, test_days, step_days
    )

    if not windows:
        log.warning("No walk-forward windows generated (not enough data)")
        return pd.DataFrame()

    rows = []
    for w in windows:
        # Slice to test window
        mask = (spread_frame.index >= w.test_start) & (spread_frame.index <= w.test_end)
        sf_test = spread_frame.loc[mask]
        p_test = prices.loc[mask]
        fv_test = fair_values.loc[mask]
        rf_test = risk_free.loc[mask] if mask.any() else risk_free.iloc[:0]
        if gvz is not None and mask.any():
            gvz_mask = (gvz.index >= w.test_start) & (gvz.index <= w.test_end)
            gvz_test = gvz.loc[gvz_mask] if gvz_mask.any() else None
        else:
            gvz_test = None

        if len(sf_test) < 20:
            continue

        variant = variant_factory()
        try:
            eq, trades = variant.run(
                sf_test, p_test, fv_test, rf_test, cfg, gvz_test, cost_model
            )
            metrics = variant.compute_metrics(eq, trades, rf_test)

            row = {
                "window_number": w.window_number,
                "train_start": w.train_start,
                "train_end": w.train_end,
                "test_start": w.test_start,
                "test_end": w.test_end,
            }
            row.update(metrics)
            rows.append(row)
        except Exception as e:
            log.warning(f"Walk-forward window {w.window_number} failed: {e}")

    return pd.DataFrame(rows)


def summarize_walk_forward(wf_results: pd.DataFrame) -> dict:
    """Summary statistics across walk-forward windows."""
    if wf_results.empty:
        return {
            "mean_sharpe": np.nan,
            "std_sharpe": np.nan,
            "pct_profitable_windows": np.nan,
            "mean_max_drawdown": np.nan,
        }

    return {
        "mean_sharpe": wf_results["sharpe_ratio"].mean() if "sharpe_ratio" in wf_results else np.nan,
        "std_sharpe": wf_results["sharpe_ratio"].std() if "sharpe_ratio" in wf_results else np.nan,
        "pct_profitable_windows": (
            (wf_results["total_return"] > 0).mean()
            if "total_return" in wf_results else np.nan
        ),
        "mean_max_drawdown": wf_results["max_drawdown"].mean() if "max_drawdown" in wf_results else np.nan,
    }
