"""Evaluate a one-step persistence baseline on the existing LSTM test dates.

This is an evaluation-only baseline: it does not train or replace either LSTM.
For prediction on date t, it uses the observed closing price on date t-1.
The chronological split and first 45 test rows omitted from evaluation mirror
src.modeling.data.prepare_dataset's current test-window construction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config.config import (
    FEATURES_WITH_SENTIMENT,
    PATHS,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    WINDOW_SIZE,
)
from src.modeling.data import chronological_split, load_final_dataset
from src.modeling.evaluate import regression_metrics


def persistence_predictions(
    dataset_path: Path,
    *,
    window: int = WINDOW_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return actual and previous-day prices aligned to current LSTM test targets."""
    if window < 1:
        raise ValueError("window must be positive")

    frame = load_final_dataset(dataset_path)
    selected = frame[["Date", *FEATURES_WITH_SENTIMENT]].dropna()
    _, _, test = chronological_split(selected, TRAIN_RATIO, VALIDATION_RATIO)
    prices = test["Price"].to_numpy(dtype=float)

    if len(prices) <= window:
        raise ValueError("Not enough test observations to build evaluation targets")
    return prices[window:], prices[window - 1 : -1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate previous-trading-day price on the LSTM test dates."
    )
    parser.add_argument("--dataset", type=Path, default=PATHS.final_dataset)
    args = parser.parse_args()

    actual, previous_day = persistence_predictions(args.dataset)
    print(f"Evaluated test dates: {len(actual)}")
    for metric, value in regression_metrics(actual, previous_day).items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    main()
