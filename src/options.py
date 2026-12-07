"""Black-Scholes option pricing, Greeks, vertical spreads, and volatility sourcing."""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

log = logging.getLogger(__name__)


@dataclass
class OptionPrice:
    underlying: float
    strike: float
    expiry_days: int
    vol: float
    risk_free: float
    option_type: str    # 'call' or 'put'
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float        # per calendar day
    vol_source: str     # 'OVX', 'OVX_scaled', 'realized'
    intrinsic: float
    time_value: float


@dataclass
class VerticalSpread:
    long_leg: OptionPrice
    short_leg: OptionPrice
    spread_type: str    # 'bull_call' or 'bear_put'
    net_debit: float    # cost to enter (positive = debit)
    max_profit: float
    max_loss: float
    breakeven: float


def black_scholes_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str,
) -> float:
    """Standard Black-Scholes closed-form price."""
    if T <= 0 or sigma <= 0:
        # At expiry: intrinsic value
        if option_type == "call":
            return max(S - K, 0.0)
        else:
            return max(K - S, 0.0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str,
) -> dict:
    """Return delta, gamma, vega (per 1% vol move), theta (per calendar day)."""
    if T <= 0 or sigma <= 0:
        delta = 1.0 if (option_type == "call" and S > K) else (-1.0 if (option_type == "put" and S < K) else 0.0)
        return {"delta": delta, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * pdf_d1 * np.sqrt(T) / 100  # per 1% move

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (
            -S * pdf_d1 * sigma / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (
            -S * pdf_d1 * sigma / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def price_option(
    S: float, K: float, dte: int, r: float, sigma: float,
    option_type: str, vol_source: str = "realized",
) -> OptionPrice:
    """Full OptionPrice with Greeks."""
    T = dte / 365.0
    price = black_scholes_price(S, K, T, r, sigma, option_type)
    greeks = black_scholes_greeks(S, K, T, r, sigma, option_type)

    if option_type == "call":
        intrinsic = max(S - K, 0.0)
    else:
        intrinsic = max(K - S, 0.0)

    return OptionPrice(
        underlying=S, strike=K, expiry_days=dte,
        vol=sigma, risk_free=r, option_type=option_type,
        price=price, intrinsic=intrinsic, time_value=price - intrinsic,
        vol_source=vol_source, **greeks,
    )


def price_vertical_spread(
    S: float, K_long: float, K_short: float, dte: int,
    r: float, sigma: float, spread_type: str,
    vol_source: str = "realized",
) -> VerticalSpread:
    """Price a vertical spread.

    bull_call: buy call at K_long (lower), sell call at K_short (higher)
    bear_put:  buy put at K_long (higher), sell put at K_short (lower)
    """
    if spread_type == "bull_call":
        long_leg = price_option(S, K_long, dte, r, sigma, "call", vol_source)
        short_leg = price_option(S, K_short, dte, r, sigma, "call", vol_source)
        net_debit = long_leg.price - short_leg.price
        width = K_short - K_long
        max_profit = width - net_debit
        breakeven = K_long + net_debit
    elif spread_type == "bear_put":
        long_leg = price_option(S, K_long, dte, r, sigma, "put", vol_source)
        short_leg = price_option(S, K_short, dte, r, sigma, "put", vol_source)
        net_debit = long_leg.price - short_leg.price
        width = K_long - K_short
        max_profit = width - net_debit
        breakeven = K_long - net_debit
    else:
        raise ValueError(f"Unknown spread_type: {spread_type}")

    max_loss = net_debit

    return VerticalSpread(
        long_leg=long_leg, short_leg=short_leg,
        spread_type=spread_type, net_debit=net_debit,
        max_profit=max_profit, max_loss=max_loss, breakeven=breakeven,
    )


def select_strike(S: float, tick: float = 0.50) -> float:
    """Round price to nearest tick increment."""
    return round(S / tick) * tick


def select_expiry_date(
    signal_date: pd.Timestamp,
    target_dte: int,
    min_dte: int = 14,
    max_dte: int = 45,
) -> tuple[pd.Timestamp, int]:
    """Find the Friday closest to signal_date + target_dte calendar days."""
    target = signal_date + pd.Timedelta(days=target_dte)

    # Find nearest Friday
    day_of_week = target.weekday()  # Monday=0, Friday=4
    days_to_friday = (4 - day_of_week) % 7
    if days_to_friday > 3:
        days_to_friday -= 7
    nearest_friday = target + pd.Timedelta(days=days_to_friday)

    actual_dte = (nearest_friday - signal_date).days
    if actual_dte < min_dte:
        nearest_friday += pd.Timedelta(days=7)
        actual_dte = (nearest_friday - signal_date).days
    elif actual_dte > max_dte:
        nearest_friday -= pd.Timedelta(days=7)
        actual_dte = (nearest_friday - signal_date).days

    return nearest_friday, actual_dte


def get_volatility(
    prices: pd.DataFrame,
    date: pd.Timestamp,
    asset: str,
    cfg: dict,
    ovx: Optional[pd.Series] = None,
) -> tuple[float, str]:
    """Return (sigma, source_label) for an asset on a date.

    Uses only data up to and including `date` (no lookahead).
    """
    opt_cfg = cfg["options"]
    vol_window = opt_cfg.get("realized_vol_window", 30)
    multiplier = opt_cfg.get("vol_premium_multiplier", 1.15)

    # Realized vol (always computed as fallback)
    loc = prices.index.get_loc(date)
    if loc < vol_window:
        # Not enough history — use whatever we have
        window = prices[asset].iloc[: loc + 1]
    else:
        window = prices[asset].iloc[loc - vol_window + 1 : loc + 1]

    log_returns = np.log(window / window.shift(1)).dropna()
    realized_vol = log_returns.std() * np.sqrt(252) if len(log_returns) > 1 else 0.3

    # Try OVX
    if ovx is not None and date in ovx.index:
        ovx_val = ovx.loc[date]
        if not np.isnan(ovx_val) and ovx_val > 0:
            if asset == "BZ" or asset == cfg["data"]["tickers"].get("brent", "BZ=F").replace("=F", ""):
                return ovx_val / 100.0, "OVX"
            else:
                # Scale OVX by realized vol ratio for WTI
                brent_ticker = cfg["data"]["tickers"].get("brent", "BZ=F").replace("=F", "")
                if brent_ticker in prices.columns:
                    brent_window = prices[brent_ticker].iloc[
                        max(0, loc - vol_window + 1) : loc + 1
                    ]
                    brent_log_ret = np.log(brent_window / brent_window.shift(1)).dropna()
                    brent_rv = brent_log_ret.std() * np.sqrt(252) if len(brent_log_ret) > 1 else 0.25
                    if brent_rv > 0:
                        scale = realized_vol / brent_rv
                        return (ovx_val / 100.0) * scale, "OVX_scaled"

    return realized_vol * multiplier, "realized"
