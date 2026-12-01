"""Small end-to-end CSV chunking check without huge Pushshift archives."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from src.processing.reddit import aggregate_monthly_sentiment


class RedditChunkingTests(TestCase):
    def test_duplicate_ids_within_one_chunk_are_counted_once(self):
        rows = [
            {"id": "x1", "created_utc": "2024-01-02 08:00:00",
             "title": "Good", "selftext": "Strong results"},
            {"id": "x1", "created_utc": "2024-01-02 08:00:00",
             "title": "Good", "selftext": "Strong results"},
            {"id": "x2", "created_utc": "2024-01-02 08:10:00",
             "title": "Bad", "selftext": "Weak results"},
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "reddit_2024-01.csv"
            pd.DataFrame(rows).to_csv(raw, index=False)
            daily = aggregate_monthly_sentiment(
                raw, root / "daily.csv", chunk_size=50
            )
        self.assertEqual(daily["post_count"].tolist(), [2])

    def test_chunking_deduplicates_and_preserves_daily_sentiment(self):
        rows = [
            {"id": "p1", "created_utc": "2024-01-02T09:00:00Z",
             "title": "Excellent progress", "selftext": "Very good news"},
            {"id": "p2", "created_utc": "2024-01-02T11:00:00Z",
             "title": "Terrible results", "selftext": "Very bad news"},
            # Duplicate in a later chunk must not double-count sentiment.
            {"id": "p1", "created_utc": "2024-01-02T09:00:00Z",
             "title": "Excellent progress", "selftext": "Very good news"},
            {"id": "p3", "created_utc": "2024-01-03T12:00:00Z",
             "title": "Good update", "selftext": ""},
            {"id": "p4", "created_utc": "invalid timestamp",
             "title": "Ignored", "selftext": "Invalid time"},
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "reddit_2024-01.csv"
            pd.DataFrame(rows).to_csv(raw, index=False)

            small = aggregate_monthly_sentiment(
                raw, root / "small.csv", chunk_size=1
            )
            large = aggregate_monthly_sentiment(
                raw, root / "large.csv", chunk_size=100
            )

        self.assertEqual(small["post_count"].tolist(), [2, 1])
        self.assertEqual(large["post_count"].tolist(), [2, 1])
        pd.testing.assert_series_equal(
            small["created_utc"], large["created_utc"], check_names=False
        )
        np.testing.assert_allclose(
            small["avg_sentiment"], large["avg_sentiment"], atol=1e-12
        )
