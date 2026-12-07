"""Price data download, caching, and validation for CL (WTI), BZ (Brent), and risk-free rate."""

import os
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

from src import ROOT

log = logging.getLogger(__name__)


def load_config(config_path: Optional[str] = None) -> dict:
    """Load config.yaml from repo root."""
    path = Path(config_path) if config_path else ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def get_cache_path(name: str, cfg: dict) -> Path:
    """Return Path for cached file given asset name and config."""
    cache_dir = ROOT / cfg["data"]["cache_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    fmt = cfg["data"].get("cache_format", "parquet")
    return cache_dir / f"{name}.{fmt}"


def _clean_ticker(ticker: str) -> str:
    """Strip futures suffix (=F) for clean column names."""
    return ticker.replace("=F", "")


def download_equity_prices(
    tickers: list[str],
    start: str,
    end: Optional[str],
    cache_dir: Path,
    fmt: str = "parquet",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download adjusted close prices for tickers via yfinance.

    Returns DataFrame with DatetimeIndex and one column per ticker.
    Futures tickers (e.g. CL=F) are cleaned to short names (CL).
    Caches to cache_dir/<ticker>.<fmt>.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = {}

    for ticker in tickers:
        clean_name = _clean_ticker(ticker)
        cache_path = cache_dir / f"{clean_name}.{fmt}"
        if cache_path.exists() and not force_refresh:
            log.info(f"Loading {clean_name} from cache: {cache_path}")
            if fmt == "parquet":
                s = pd.read_parquet(cache_path).squeeze()
            else:
                s = pd.read_csv(cache_path, index_col=0, parse_dates=True).squeeze()
            frames[clean_name] = s
        else:
            log.info(f"Downloading {ticker} from yfinance...")
            df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if df.empty:
                raise ValueError(f"No data returned for {ticker}")
            # yfinance may return MultiIndex columns; flatten
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            s = df["Close"].rename(clean_name)
            s.index = pd.DatetimeIndex(s.index).tz_localize(None)
            s.index.name = "Date"
            # Cache
            if fmt == "parquet":
                s.to_frame().to_parquet(cache_path)
            else:
                s.to_frame().to_csv(cache_path)
            frames[clean_name] = s

    prices = pd.DataFrame(frames)
    prices.index.name = "Date"
    return prices


def download_risk_free_rate(
    series_id: str,
    start: str,
    end: Optional[str],
    cache_dir: Path,
    fmt: str = "parquet",
    force_refresh: bool = False,
) -> pd.Series:
    """Download risk-free rate from FRED via pandas-datareader.

    Rate is annual percentage; divides by 100 for decimal.
    Forward-fills gaps. Returns a Series with DatetimeIndex.
    """
    cache_path = cache_dir / f"{series_id}.{fmt}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if cache_path.exists() and not force_refresh:
        log.info(f"Loading {series_id} from cache: {cache_path}")
        if fmt == "parquet":
            s = pd.read_parquet(cache_path).squeeze()
        else:
            s = pd.read_csv(cache_path, index_col=0, parse_dates=True).squeeze()
        return s

    log.info(f"Downloading {series_id} from FRED...")
    import pandas_datareader.data as web

    end_date = end or pd.Timestamp.now().strftime("%Y-%m-%d")
    df = web.DataReader(series_id, "fred", start, end_date)
    s = df.iloc[:, 0] / 100.0  # convert percentage to decimal
    s = s.ffill()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    s.index.name = "Date"
    s.name = series_id

    if fmt == "parquet":
        s.to_frame().to_parquet(cache_path)
    else:
        s.to_frame().to_csv(cache_path)

    return s


def align_to_common_index(
    prices: pd.DataFrame,
    risk_free: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """Inner join prices and risk_free to common business day index.

    Forward-fills risk_free for missing dates, then drops rows with any NaN.
    """
    combined = prices.join(risk_free.rename("rf"), how="left")
    combined["rf"] = combined["rf"].ffill()
    combined = combined.dropna()
    return combined.drop(columns=["rf"]), combined["rf"]


def validate_prices(prices: pd.DataFrame) -> dict:
    """Run validation checks on price data.

    Returns a dict of issues found.
    Raises ValueError if critical issues found.
    """
    issues = {
        "gaps": [],
        "misaligned_dates": [],
        "stale_prices": [],
        "summary": "",
    }

    # Check NaN gaps
    for col in prices.columns:
        nan_dates = prices.index[prices[col].isna()].tolist()
        for d in nan_dates:
            issues["gaps"].append((d, col))

    # Check stale prices (unchanged for >5 consecutive days)
    for col in prices.columns:
        diff = prices[col].diff()
        stale = diff.eq(0)
        stale_runs = stale.groupby((~stale).cumsum()).cumsum()
        stale_dates = prices.index[stale_runs > 5].tolist()
        for d in stale_dates:
            issues["stale_prices"].append((d, col))

    n_gaps = len(issues["gaps"])
    n_stale = len(issues["stale_prices"])
    issues["summary"] = f"{n_gaps} NaN gaps, {n_stale} stale-price days found."

    if n_gaps > len(prices) * 0.05:
        raise ValueError(f"Too many NaN gaps ({n_gaps}) in price data.")

    return issues


def load_all_data(
    cfg: Optional[dict] = None,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Convenience function. Returns (prices_df, risk_free_series).

    prices_df columns: ['BZ', 'CL']
    risk_free_series: DTB3 as decimal annualized rate, aligned to prices_df index.
    """
    if cfg is None:
        cfg = load_config()

    data_cfg = cfg["data"]
    cache_dir = ROOT / data_cfg["cache_dir"]
    fmt = data_cfg.get("cache_format", "parquet")
    start = data_cfg["start_date"]
    end = data_cfg.get("end_date")

    tickers = [data_cfg["tickers"]["brent"], data_cfg["tickers"]["wti"]]

    prices = download_equity_prices(
        tickers, start, end, cache_dir, fmt, force_refresh
    )

    risk_free = download_risk_free_rate(
        data_cfg["fred_series"]["risk_free"],
        start, end, cache_dir, fmt, force_refresh
    )

    validation = validate_prices(prices)
    if validation["gaps"] or validation["stale_prices"]:
        log.warning(f"Data validation: {validation['summary']}")

    prices, risk_free = align_to_common_index(prices, risk_free)
    log.info(
        f"Loaded {len(prices)} trading days from {prices.index[0].date()} "
        f"to {prices.index[-1].date()}"
    )

    return prices, risk_free
