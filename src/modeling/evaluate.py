"""Regression metrics and result export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))

    nonzero = y_true != 0
    mape = (
        float(
            np.mean(
                np.abs(
                    (y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]
                )
            )
            * 100
        )
        if np.any(nonzero)
        else float("nan")
    )

    denominator = np.abs(y_true) + np.abs(y_pred)
    smape_mask = denominator != 0
    smape = (
        float(
            np.mean(
                2
                * np.abs(y_pred[smape_mask] - y_true[smape_mask])
                / denominator[smape_mask]
            )
            * 100
        )
        if np.any(smape_mask)
        else float("nan")
    )

    return {
        "MAE": float(mae),
        "MAPE": mape,
        "SMAPE": smape,
        "RMSE": rmse,
        "MSE": float(mse),
    }


def comparison_table(
    y_true: np.ndarray,
    with_sentiment: np.ndarray,
    without_sentiment: np.ndarray,
) -> pd.DataFrame:
    with_metrics = regression_metrics(y_true, with_sentiment)
    without_metrics = regression_metrics(y_true, without_sentiment)

    return pd.DataFrame(
        {
            "Metric": list(with_metrics),
            "With Sentiment": list(with_metrics.values()),
            "Without Sentiment": [
                without_metrics[name] for name in with_metrics
            ],
        }
    )


def save_predictions(
    dates: pd.Series,
    actual: np.ndarray,
    with_sentiment: np.ndarray,
    without_sentiment: np.ndarray,
    path: Path,
) -> None:
    output = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates).to_numpy(),
            "Actual": actual,
            "Predicted_With_Sentiment": with_sentiment,
            "Predicted_Without_Sentiment": without_sentiment,
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
