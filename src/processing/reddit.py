"""Memory-efficient processing of extracted monthly Reddit CSV files."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"created_utc", "title", "selftext"}
OPTIONAL_COLUMNS = {"id"}
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
HASHTAG_PATTERN = re.compile(r"#\w+")
MENTION_PATTERN = re.compile(r"@\w+")
NON_ALNUM_PATTERN = re.compile(r"[^A-Za-z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def _clean_one(text: str) -> str:
    """Apply the cleaning steps intended by the original notebook."""
    value = str(text)
    value = URL_PATTERN.sub("", value)
    value = HASHTAG_PATTERN.sub("", value)
    value = MENTION_PATTERN.sub("", value)
    value = NON_ALNUM_PATTERN.sub(" ", value)
    return WHITESPACE_PATTERN.sub(" ", value).strip()


def _parse_created_utc(series: pd.Series) -> pd.Series:
    """Parse ISO timestamps or Unix seconds into timezone-naive UTC dates."""
    numeric = pd.to_numeric(series, errors="coerce")
    parsed_numeric = pd.to_datetime(numeric, unit="s", utc=True, errors="coerce")
    parsed_text = pd.to_datetime(series, utc=True, errors="coerce")
    parsed = parsed_numeric.fillna(parsed_text)
    return parsed.dt.tz_convert(None)


def _read_chunks(csv_path: Path, chunk_size: int) -> Iterable[pd.DataFrame]:
    """Read only columns used by this project."""
    header = pd.read_csv(csv_path, nrows=0)
    available = set(header.columns)
    missing = REQUIRED_COLUMNS - available
    if missing:
        raise ValueError(
            f"{csv_path.name} is missing required columns: {sorted(missing)}"
        )

    selected = sorted((REQUIRED_COLUMNS | OPTIONAL_COLUMNS) & available)
    return pd.read_csv(
        csv_path,
        usecols=selected,
        chunksize=chunk_size,
        low_memory=False,
    )


def aggregate_monthly_sentiment(
    csv_path: Path,
    output_path: Path,
    *,
    chunk_size: int = 100_000,
    clean_text: bool = False,
) -> pd.DataFrame:
    """Calculate daily mean VADER sentiment without loading the whole CSV.

    Expected input columns:
    - created_utc
    - title
    - selftext
    - id (optional; used for de-duplication)

    The result keeps ``created_utc`` as the daily date column to remain
    compatible with the user's notebook.
    """
    analyzer = SentimentIntensityAnalyzer()
    grouped_parts: list[pd.DataFrame] = []
    seen_ids: set[str] = set()
    total_rows = 0
    valid_rows = 0

    for chunk_number, chunk in enumerate(
        _read_chunks(csv_path, chunk_size), start=1
    ):
        total_rows += len(chunk)

        if "id" in chunk.columns:
            ids = chunk["id"].astype("string")
            # Drop repeated IDs both across chunks and within this chunk.
            # Missing IDs are retained because they cannot be safely de-duplicated.
            keep = (~ids.isin(seen_ids)) & ((~ids.duplicated()) | ids.isna())
            chunk = chunk.loc[keep].copy()
            seen_ids.update(ids.loc[keep].dropna().tolist())

        chunk["created_utc"] = _parse_created_utc(chunk["created_utc"])
        chunk = chunk.dropna(subset=["created_utc"])

        title = chunk["title"].fillna("").astype(str)
        selftext = chunk["selftext"].fillna("").astype(str)
        text = (title + " " + selftext).str.strip()
        text = text[
            ~text.str.lower().isin({"", "[deleted]", "[removed]"})
        ]

        chunk = chunk.loc[text.index].copy()
        if chunk.empty:
            continue

        if clean_text:
            text = text.map(_clean_one)

        chunk["compound"] = text.map(
            lambda value: analyzer.polarity_scores(value)["compound"]
        )
        chunk["created_utc"] = chunk["created_utc"].dt.normalize()

        grouped = (
            chunk.groupby("created_utc", as_index=False)["compound"]
            .agg(sentiment_sum="sum", post_count="count")
        )
        grouped_parts.append(grouped)
        valid_rows += len(chunk)

        LOGGER.info(
            "%s: processed chunk %s (%s valid rows so far)",
            csv_path.name,
            chunk_number,
            f"{valid_rows:,}",
        )

    if not grouped_parts:
        raise ValueError(f"No valid Reddit rows were found in {csv_path}")

    daily = pd.concat(grouped_parts, ignore_index=True)
    daily = (
        daily.groupby("created_utc", as_index=False)
        .agg(
            sentiment_sum=("sentiment_sum", "sum"),
            post_count=("post_count", "sum"),
        )
        .sort_values("created_utc")
    )
    daily["avg_sentiment"] = (
        daily["sentiment_sum"] / daily["post_count"]
    )
    daily = daily[["created_utc", "avg_sentiment", "post_count"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_path, index=False)

    LOGGER.info(
        "%s: %s input rows -> %s valid rows -> %s daily rows",
        csv_path.name,
        f"{total_rows:,}",
        f"{valid_rows:,}",
        f"{len(daily):,}",
    )
    return daily
