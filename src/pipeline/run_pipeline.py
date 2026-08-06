"""Run the CSV-to-final-dataset pipeline.

This module deliberately contains no ZST extraction logic.
"""

from __future__ import annotations

import argparse
import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

from config.config import (
    CLEAN_TEXT_BEFORE_SENTIMENT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_END_MONTH,
    DEFAULT_START_MONTH,
    PATHS,
)
from src.processing.reddit import aggregate_monthly_sentiment
from src.processing.stock import fetch_tsla_month, merge_stock_and_sentiment

LOGGER = logging.getLogger(__name__)
MONTH_PATTERN = re.compile(r"reddit_(\d{4}-\d{2})\.csv$")


def month_key(value: str) -> datetime:plo
    return datetime.strptime(value, "%Y-%m")


def discover_monthly_files(
    input_dir: Path,
    start: str,
    end: str,
) -> list[tuple[str, Path]]:
    start_dt = month_key(start)
    end_dt = month_key(end)
    found: list[tuple[str, Path]] = []

    for path in input_dir.glob("reddit_*.csv"):
        match = MONTH_PATTERN.search(path.name)
        if not match:
            continue
        year_month = match.group(1)
        current = month_key(year_month)
        if start_dt <= current <= end_dt:
            found.append((year_month, path))

    return sorted(found, key=lambda item: item[0])


def combine_final_months(
    final_paths: list[Path],
    output_path: Path,
) -> pd.DataFrame:
    if not final_paths:
        raise ValueError("No monthly final datasets were produced.")

    frames = [pd.read_csv(path, parse_dates=["Date"]) for path in final_paths]
    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    LOGGER.info("Saved %s rows to %s", len(combined), output_path)
    return combined


def run(
    *,
    start: str,
    end: str,
    chunk_size: int,
    clean_text: bool,
    force: bool,
) -> Path:
    PATHS.create()
    monthly_files = discover_monthly_files(PATHS.reddit_monthly, start, end)

    if not monthly_files:
        raise FileNotFoundError(
            "No files matching data/reddit_monthly/reddit_YYYY-MM.csv "
            f"were found between {start} and {end}."
        )

    final_paths: list[Path] = []

    for year_month, reddit_path in monthly_files:
        daily_path = (
            PATHS.reddit_daily_sentiment
            / f"reddit_daily_sentiment_{year_month}.csv"
        )
        stock_path = PATHS.stock_monthly / f"tsla_{year_month}.csv"
        final_path = PATHS.final_monthly / f"final_{year_month}.csv"
        final_paths.append(final_path)

        if final_path.exists() and not force:
            LOGGER.info("Skipping completed month %s", year_month)
            continue

        if daily_path.exists() and not force:
            daily = pd.read_csv(daily_path, parse_dates=["created_utc"])
        else:
            daily = aggregate_monthly_sentiment(
                reddit_path,
                daily_path,
                chunk_size=chunk_size,
                clean_text=clean_text,
            )

        stock = fetch_tsla_month(
            year_month,
            stock_path,
            force=force,
        )
        merge_stock_and_sentiment(stock, daily, final_path)

    existing_final_paths = [path for path in final_paths if path.exists()]
    combine_final_months(existing_final_paths, PATHS.final_dataset)
    return PATHS.final_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Process extracted Reddit monthly CSVs and merge them with TSLA."
        )
    )
    parser.add_argument("--start", default=DEFAULT_START_MONTH)
    parser.add_argument("--end", default=DEFAULT_END_MONTH)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--clean-text",
        action=argparse.BooleanOptionalAction,
        default=CLEAN_TEXT_BEFORE_SENTIMENT,
        help=(
            "Clean URLs, mentions, hashtags, and punctuation before VADER. "
            "Disabled by default to match the notebook's effective behavior."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute cached monthly outputs.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    output = run(
        start=args.start,
        end=args.end,
        chunk_size=args.chunk_size,
        clean_text=args.clean_text,
        force=args.force,
    )
    print(f"Final dataset: {output}")


if __name__ == "__main__":
    main()
