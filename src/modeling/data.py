"""Dataset loading, chronological splitting, scaling, and windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    test_dates: pd.Series


def load_final_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["Date"])
    frame = (
        frame.drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return frame


def chronological_split(
    frame: pd.DataFrame,
    train_ratio: float,
    validation_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if train_ratio <= 0 or validation_ratio <= 0:
        raise ValueError("Split ratios must be positive.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("Train + validation ratios must be less than 1.")

    size = len(frame)
    train_end = int(size * train_ratio)
    validation_end = int(size * (train_ratio + validation_ratio))
    return (
        frame.iloc[:train_end].copy(),
        frame.iloc[train_end:validation_end].copy(),
        frame.iloc[validation_end:].copy(),
    )


def make_windows(
    values: np.ndarray,
    window: int,
    target_index: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if len(values) <= window:
        raise ValueError(
            f"Dataset has {len(values)} rows but window is {window}."
        )
    windows = np.lib.stride_tricks.sliding_window_view(
        values,
        window_shape=window,
        axis=0,
    )
    # sliding_window_view returns (samples, features, window).
    X = windows[:-1].transpose(0, 2, 1).astype("float32", copy=False)
    y = values[window:, target_index].astype("float32", copy=False)
    return X, y


def prepare_dataset(
    frame: pd.DataFrame,
    features: list[str],
    *,
    window: int,
    train_ratio: float,
    validation_ratio: float,
) -> PreparedData:
    required = {"Date", *features}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Final dataset is missing columns: {sorted(missing)}")

    selected = frame[["Date", *features]].dropna().copy()
    train, validation, test = chronological_split(
        selected,
        train_ratio,
        validation_ratio,
    )

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train[features])
    validation_scaled = scaler.transform(validation[features])
    test_scaled = scaler.transform(test[features])

    X_train, y_train = make_windows(train_scaled, window)
    X_val, y_val = make_windows(validation_scaled, window)
    X_test, y_test = make_windows(test_scaled, window)

    test_dates = test["Date"].iloc[window:].reset_index(drop=True)
    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        test_dates=test_dates,
    )


def inverse_target(
    scaled_values: np.ndarray,
    scaler: StandardScaler,
    target_index: int = 0,
) -> np.ndarray:
    values = np.asarray(scaled_values, dtype=float)
    return values * scaler.scale_[target_index] + scaler.mean_[target_index]


def save_scaler(scaler: StandardScaler, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)
