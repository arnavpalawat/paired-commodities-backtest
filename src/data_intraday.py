"""Intraday price data download and alignment for 5-minute bars."""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from src import ROOT
from src.data import load_config

log = logging.getLogger(__name__)


def _clean_ticker(ticker: str) -> str:
    return ticker.replace("=F", "").replace("^", "")


def download_intraday_prices(
    tickers: list[str],
    interval: str = "5m",
    cache_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download intraday prices via yfinance.

    Uses period="60d" (max for 5m data). Returns DataFrame with
    DatetimeIndex (timezone-naive) and one column per cleaned ticker.
    """
    if cache_dir is None:
        cache_dir = ROOT / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames = {}
    for ticker in tickers:
        clean = _clean_ticker(ticker)
        cache_path = cache_dir / f"{clean}_{interval}.parquet"

        if cache_path.exists() and not force_refresh:
            log.info(f"Loading {clean} {interval} from cache: {cache_path}")
            s = pd.read_parquet(cache_path).squeeze()
            frames[clean] = s
            continue

        log.info(f"Downloading {ticker} {interval} from yfinance...")
        df = yf.download(ticker, period="60d", interval=interval, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No intraday data returned for {ticker}")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        s = df["Close"].rename(clean)
        # Strip timezone
        if s.index.tz is not None:
            s.index = s.index.tz_localize(None)
        s.index.name = "Datetime"

        s.to_frame().to_parquet(cache_path)
        frames[clean] = s

    prices = pd.DataFrame(frames)
    prices.index.name = "Datetime"
    return prices


def align_intraday_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Inner-join columns, drop NaN rows, filter to regular trading hours."""
    prices = prices.dropna()

    # Filter to regular US futures trading hours (approximate: 9:00-14:30 ET for NYMEX)
    # Keep broad hours since crude futures trade nearly 23h; filter out overnight low-liquidity
    hours = prices.index.hour
    prices = prices[(hours >= 9) & (hours < 15)]

    log.info(
        f"Intraday data: {len(prices)} bars from "
        f"{prices.index[0]} to {prices.index[-1]}"
    )
    return prices


def load_intraday_data(
    cfg: Optional[dict] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Convenience: load and align intraday prices for BZ and CL.

    Returns DataFrame with columns ['BZ', 'CL'] and DatetimeIndex.
    """
    if cfg is None:
        cfg = load_config()

    data_cfg = cfg["data"]
    intraday_cfg = cfg.get("intraday", {})
    interval = intraday_cfg.get("interval", "5m")
    cache_dir = ROOT / data_cfg["cache_dir"]

    tickers = [data_cfg["tickers"]["brent"], data_cfg["tickers"]["wti"]]
    prices = download_intraday_prices(tickers, interval, cache_dir, force_refresh)
    prices = align_intraday_prices(prices)

    return prices
