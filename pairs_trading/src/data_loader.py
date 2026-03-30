"""
data_loader.py
--------------
Fetches and caches OHLCV data via yfinance.
Provides a clean, adjusted-close DataFrame for the strategy pipeline.
"""

import os
import logging
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "cache")


def _cache_path(ticker: str, start: str, end: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{ticker}_{start}_{end}.parquet")


def fetch_price(ticker: str, start: str, end: str, use_cache: bool = True) -> pd.Series:
    """
    Fetch adjusted close prices for a single ticker.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.
    start : str
        Start date 'YYYY-MM-DD'.
    end : str
        End date 'YYYY-MM-DD'.
    use_cache : bool
        If True, load from local parquet cache when available.

    Returns
    -------
    pd.Series
        Daily adjusted close prices, index = DatetimeIndex.
    """
    path = _cache_path(ticker, start, end)

    if use_cache and os.path.exists(path):
        logger.info(f"Loading {ticker} from cache.")
        return pd.read_parquet(path).squeeze()

    logger.info(f"Downloading {ticker} from yfinance ({start} → {end}).")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    series = df["Close"].squeeze()
    series.name = ticker
    series.to_frame().to_parquet(path)
    return series


def fetch_universe(tickers: list, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """
    Fetch adjusted close prices for a list of tickers.

    Parameters
    ----------
    tickers : list of str
    start : str
    end : str
    use_cache : bool

    Returns
    -------
    pd.DataFrame
        Columns = tickers, index = DatetimeIndex.
        Rows with any NaN are forward-filled then dropped.
    """
    frames = {}
    for ticker in tickers:
        try:
            frames[ticker] = fetch_price(ticker, start, end, use_cache)
        except Exception as e:
            logger.warning(f"Skipping {ticker}: {e}")

    if not frames:
        raise RuntimeError("No price data could be fetched for any ticker.")

    df = pd.DataFrame(frames)
    df = df.ffill().dropna()
    logger.info(f"Universe shape after cleaning: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Default universe used by run_strategy.py
# ---------------------------------------------------------------------------
DEFAULT_UNIVERSE = [
    # Energy
    "XOM", "CVX", "COP", "EOG", "SLB",
    # Financials
    "JPM", "BAC", "GS", "MS", "C",
    # Tech
    "MSFT", "AAPL", "GOOGL", "META", "NVDA",
    # Consumer Staples
    "PG", "KO", "PEP", "CL", "MDLZ",
    # Industrials
    "BA", "HON", "CAT", "GE", "MMM",
]
