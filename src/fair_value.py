"""Fair-value repricing: regression and ratio methods across multiple lookbacks."""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.data import load_config
from src.spread import compute_log_prices, rolling_ols_hedge_ratio

log = logging.getLogger(__name__)


def fair_value_regression(
    prices: pd.DataFrame,
    hedge_params: pd.DataFrame,
) -> pd.Series:
    """Method A: fair_CL_t = exp(alpha_t + beta_t * log(BZ_t)).

    Uses rolling alpha/beta from spread.py (pre-computed, no lookahead).
    """
    log_bz = np.log(prices["BZ"])
    fair = np.exp(hedge_params["alpha"] + hedge_params["beta"] * log_bz)
    fair.name = "fair_cl_regression"
    return fair


def fair_value_ratio(
    prices: pd.DataFrame,
    lookback: int = 252,
) -> pd.Series:
    """Method B: fair_CL_t = BZ_t / rolling_mean(BZ/CL, window=lookback).

    Rolling mean computed over [t-lookback+1..t], strictly past.
    """
    ratio = prices["BZ"] / prices["CL"]
    rolling_mean_ratio = ratio.rolling(window=lookback, min_periods=lookback).mean()
    fair = prices["BZ"] / rolling_mean_ratio
    fair.name = f"fair_cl_ratio_{lookback}d"
    return fair


def compute_all_fair_values(
    prices: pd.DataFrame,
    hedge_params: pd.DataFrame,
    lookbacks: Optional[list[int]] = None,
) -> pd.DataFrame:
    """Compute all fair value estimates.

    Returns DataFrame with columns for each method/lookback, plus CL and BZ.
    """
    if lookbacks is None:
        lookbacks = [126, 252, 756]

    result = prices[["BZ", "CL"]].copy()

    # Method A: regression
    result["fair_cl_regression"] = fair_value_regression(prices, hedge_params)

    # Method B: ratio for each lookback
    for lb in lookbacks:
        result[f"fair_cl_ratio_{lb}d"] = fair_value_ratio(prices, lookback=lb)

    return result


def compute_fair_value_deviation(
    fair_values: pd.DataFrame,
) -> pd.DataFrame:
    """Compute deviation of actual CL from each fair value estimate.

    deviation_t = CL_t - fair_value_t (positive means CL is above fair value).
    """
    result = pd.DataFrame(index=fair_values.index)
    fair_cols = [c for c in fair_values.columns if c.startswith("fair_cl_")]
    for col in fair_cols:
        result[f"dev_{col}"] = fair_values["CL"] - fair_values[col]
    return result


def summarize_fair_value_comparison(
    fair_values: pd.DataFrame,
) -> pd.DataFrame:
    """Diagnostic summary comparing fair value methods.

    Uses full period (diagnostic only).
    """
    fair_cols = [c for c in fair_values.columns if c.startswith("fair_cl_")]
    rows = []
    for col in fair_cols:
        valid = fair_values[["CL", col]].dropna()
        if len(valid) == 0:
            continue
        actual = valid["CL"]
        estimated = valid[col]
        corr = actual.corr(estimated)
        mae = (actual - estimated).abs().mean()
        tracking_err = (actual - estimated).std()
        rows.append(
            {
                "method": col,
                "correlation": corr,
                "mean_abs_error": mae,
                "tracking_error": tracking_err,
                "mean_fair_value": estimated.mean(),
                "latest_fair_value": estimated.iloc[-1],
            }
        )
    return pd.DataFrame(rows)
