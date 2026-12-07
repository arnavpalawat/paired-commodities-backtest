"""Spread measurement: rolling OLS hedge ratio, z-score, cointegration, and half-life."""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS
from statsmodels.tsa.stattools import adfuller, coint

from src.data import load_config

log = logging.getLogger(__name__)


def compute_log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with columns ['log_GLD', 'log_SLV']."""
    return pd.DataFrame(
        {
            "log_GLD": np.log(prices["GLD"]),
            "log_SLV": np.log(prices["SLV"]),
        },
        index=prices.index,
    )


def rolling_ols_hedge_ratio(
    log_prices: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """Rolling OLS: log_SLV ~ alpha + beta * log_GLD using past `window` days.

    Returns DataFrame with columns ['alpha', 'beta'].
    First (window-1) rows are NaN. No lookahead.
    """
    y = log_prices["log_SLV"]
    X = sm.add_constant(log_prices["log_GLD"])

    model = RollingOLS(y, X, window=window)
    result = model.fit()

    params = result.params
    params.columns = ["alpha", "beta"]
    return params


def compute_spread(
    log_prices: pd.DataFrame,
    hedge_params: pd.DataFrame,
) -> pd.Series:
    """spread_t = log_SLV_t - beta_t * log_GLD_t - alpha_t

    Uses same row's beta and alpha (computed from past data).
    """
    spread = (
        log_prices["log_SLV"]
        - hedge_params["beta"] * log_prices["log_GLD"]
        - hedge_params["alpha"]
    )
    spread.name = "spread"
    return spread


def compute_zscore(
    spread: pd.Series,
    window: int = 252,
) -> pd.Series:
    """z_t = (spread_t - rolling_mean_t) / rolling_std_t

    Rolling mean and std over window ending at t (inclusive), ddof=1.
    """
    rolling_mean = spread.rolling(window=window, min_periods=window).mean()
    rolling_std = spread.rolling(window=window, min_periods=window).std(ddof=1)
    zscore = (spread - rolling_mean) / rolling_std
    zscore.name = "zscore"
    return zscore


def engle_granger_full(
    log_prices: pd.DataFrame,
    alpha: float = 0.05,
) -> dict:
    """Full-period Engle-Granger cointegration test (log_SLV on log_GLD).

    Diagnostic only — uses full dataset, NOT used in signal generation.
    """
    score, p_value, crit_values = coint(
        log_prices["log_SLV"], log_prices["log_GLD"]
    )
    cointegrated = p_value < alpha

    if cointegrated:
        interpretation = (
            f"Cointegrated (p={p_value:.4f} < {alpha}). "
            "The relationship is statistically significant over the full period."
        )
    else:
        interpretation = (
            f"Not cointegrated (p={p_value:.4f} >= {alpha}). "
            "The long-run relationship is not statistically significant."
        )

    return {
        "test_stat": score,
        "p_value": p_value,
        "critical_values": {
            "1%": crit_values[0],
            "5%": crit_values[1],
            "10%": crit_values[2],
        },
        "cointegrated": cointegrated,
        "interpretation": interpretation,
    }


def rolling_cointegration(
    log_prices: pd.DataFrame,
    window: int = 252,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Rolling Engle-Granger cointegration test.

    Diagnostic/informational — NOT used in live signal generation.
    """
    dates = log_prices.index
    p_values = pd.Series(np.nan, index=dates, name="coint_p_value")
    is_coint = pd.Series(np.nan, index=dates, name="is_cointegrated")

    for i in range(window, len(dates)):
        window_slice = log_prices.iloc[i - window : i]
        try:
            _, pv, _ = coint(
                window_slice["log_SLV"], window_slice["log_GLD"]
            )
            p_values.iloc[i] = pv
            is_coint.iloc[i] = float(pv < alpha)
        except Exception:
            pass

    return pd.DataFrame({"coint_p_value": p_values, "is_cointegrated": is_coint})


def compute_halflife(spread: pd.Series) -> dict:
    """Fit AR(1) on spread: delta_spread_t = phi * spread_{t-1} + epsilon.

    half_life = -ln(2) / ln(1 + phi) if (1 + phi) in (0, 1).
    Uses full spread series (diagnostic only).
    """
    spread_clean = spread.dropna()
    lag = spread_clean.shift(1)
    delta = spread_clean.diff()

    # Align
    valid = lag.notna() & delta.notna()
    lag = lag[valid]
    delta = delta[valid]

    X = sm.add_constant(lag)
    model = sm.OLS(delta, X).fit()
    phi = model.params.iloc[1]

    ar_coeff = 1 + phi  # AR(1) coefficient
    mean_reverting = 0 < ar_coeff < 1

    if mean_reverting:
        half_life = -np.log(2) / np.log(ar_coeff)
    else:
        half_life = np.inf

    # Build verdict
    if half_life == np.inf:
        verdict = (
            "The spread does NOT mean-revert (AR coefficient >= 1). "
            "Short-dated options strategies are unlikely to work."
        )
    elif half_life > 45:
        verdict = (
            f"Half-life is {half_life:.1f} days, which is LONGER than the default "
            f"option expiry range (14-45 DTE). The spread may not close fast enough "
            f"for short-dated options. Consider longer-dated expiries (Variant C)."
        )
    elif half_life > 14:
        verdict = (
            f"Half-life is {half_life:.1f} days, within the option expiry range "
            f"(14-45 DTE). Short-dated options may work, but timing is tight."
        )
    else:
        verdict = (
            f"Half-life is {half_life:.1f} days, well within option expiry range. "
            f"Short-dated options are a reasonable fit."
        )

    return {
        "phi": phi,
        "ar_coeff": ar_coeff,
        "half_life_days": half_life,
        "mean_reverting": mean_reverting,
        "verdict": verdict,
    }


def rolling_halflife(
    spread: pd.Series,
    window: int = 252,
) -> pd.Series:
    """Rolling half-life: at each point t, fits AR(1) on spread[t-window+1..t]."""
    dates = spread.index
    hl = pd.Series(np.nan, index=dates, name="half_life_days")

    for i in range(window, len(dates)):
        window_spread = spread.iloc[i - window : i].dropna()
        if len(window_spread) < window * 0.8:
            continue

        lag = window_spread.shift(1)
        delta = window_spread.diff()
        valid = lag.notna() & delta.notna()

        if valid.sum() < 20:
            continue

        X = sm.add_constant(lag[valid])
        try:
            model = sm.OLS(delta[valid], X).fit()
            phi = model.params.iloc[1]
            ar_coeff = 1 + phi
            if 0 < ar_coeff < 1:
                hl.iloc[i] = -np.log(2) / np.log(ar_coeff)
        except Exception:
            pass

    return hl


def build_spread_frame(
    prices: pd.DataFrame,
    cfg: Optional[dict] = None,
) -> pd.DataFrame:
    """Master function. Returns DataFrame with all spread-related columns.

    Columns: ['GLD', 'SLV', 'log_GLD', 'log_SLV', 'alpha', 'beta',
              'spread', 'zscore', 'half_life_days']
    All columns respect no-lookahead (rolling windows use only past data).
    """
    if cfg is None:
        cfg = load_config()

    spread_cfg = cfg["spread"]
    ols_window = spread_cfg["ols_window"]
    zscore_window = spread_cfg["zscore_window"]

    log_prices = compute_log_prices(prices)
    hedge_params = rolling_ols_hedge_ratio(log_prices, window=ols_window)
    spread = compute_spread(log_prices, hedge_params)
    zscore = compute_zscore(spread, window=zscore_window)
    hl = rolling_halflife(spread, window=ols_window)

    frame = prices[["GLD", "SLV"]].copy()
    frame = frame.join(log_prices)
    frame = frame.join(hedge_params)
    frame["spread"] = spread
    frame["zscore"] = zscore
    frame["half_life_days"] = hl

    return frame
