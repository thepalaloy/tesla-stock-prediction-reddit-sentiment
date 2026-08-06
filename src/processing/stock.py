"""Tesla stock retrieval, caching, and sentiment merging."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf
from dateutil.relativedelta import relativedelta

LOGGER = logging.getLogger(__name__)


def month_bounds(year_month: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(datetime.strptime(year_month, "%Y-%m"))
    end = start + relativedelta(months=1)
    return start, pd.Timestamp(end)


def fetch_tsla_month(
    year_month: str,
    cache_path: Path,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Load cached TSLA data or download one calendar month."""
    if cache_path.exists() and not force:
        stock = pd.read_csv(cache_path, parse_dates=["Date"])
        return stock

    start, end = month_bounds(year_month)
    stock = yf.download(
        "TSLA",
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=False,
        progress=False,
    )

    if stock.empty:
        raise ValueError(f"No TSLA stock data returned for {year_month}")

    if isinstance(stock.columns, pd.MultiIndex):
        stock.columns = stock.columns.get_level_values(0)

    stock = stock.reset_index()
    stock = stock.rename(columns={"Close": "Price"})

    required = ["Date", "Price", "High", "Low", "Open", "Volume"]
    missing = [column for column in required if column not in stock.columns]
    if missing:
        raise ValueError(
            f"Downloaded stock data is missing columns: {missing}"
        )

    stock = stock[required].copy()
    stock["Date"] = pd.to_datetime(stock["Date"]).dt.tz_localize(None)
    stock = stock.sort_values("Date").reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    stock.to_csv(cache_path, index=False)
    LOGGER.info("Cached TSLA data at %s", cache_path)
    return stock


def merge_stock_and_sentiment(
    stock: pd.DataFrame,
    daily_sentiment: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """Inner-join trading days with Reddit daily sentiment."""
    stock = stock.copy()
    sentiment = daily_sentiment.copy()

    stock["Date"] = pd.to_datetime(stock["Date"]).dt.normalize()
    sentiment["created_utc"] = pd.to_datetime(
        sentiment["created_utc"]
    ).dt.normalize()

    merged = stock.merge(
        sentiment,
        left_on="Date",
        right_on="created_utc",
        how="inner",
        validate="one_to_one",
    )
    merged = merged.drop(columns=["created_utc", "Volume"], errors="ignore")
    merged = merged[
        ["Date", "Price", "High", "Low", "Open", "avg_sentiment", "post_count"]
    ].sort_values("Date")

    if merged.empty:
        raise ValueError(
            "Stock and sentiment data had no matching dates. "
            "Check timestamp parsing and the requested month."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    LOGGER.info("Saved %s merged rows to %s", len(merged), output_path)
    return merged
