"""Train and compare LSTM models with and without Reddit sentiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config.config import (
    BATCH_SIZE,
    EPOCHS,
    FEATURES_WITH_SENTIMENT,
    FEATURES_WITHOUT_SENTIMENT,
    PATHS,
    PATIENCE,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    WINDOW_SIZE,
)
from src.modeling.data import (
    inverse_target,
    load_final_dataset,
    prepare_dataset,
    save_scaler,
)
from src.modeling.evaluate import comparison_table, save_predictions
from src.modeling.model import build_lstm, set_reproducible_seed

LOGGER = logging.getLogger(__name__)


def early_stopping() -> tf.keras.callbacks.EarlyStopping:
    return tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        min_delta=0.0001,
        restore_best_weights=True,
    )


def save_loss_plot(history: tf.keras.callbacks.History, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training vs Validation Loss — With Sentiment")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_prediction_plot(
    actual: np.ndarray,
    with_sentiment: np.ndarray,
    without_sentiment: np.ndarray,
    path: Path,
) -> None:
    plt.figure(figsize=(11, 5))
    plt.plot(actual, label="Actual")
    plt.plot(with_sentiment, label="Predicted with Sentiment")
    plt.plot(without_sentiment, label="Predicted without Sentiment")
    plt.xlabel("Test Samples")
    plt.ylabel("Stock Price")
    plt.title("TSLA Stock Price Prediction by LSTM")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def train_models(
    dataset_path: Path,
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
) -> Path:
    set_reproducible_seed()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_final_dataset(dataset_path)
    with_data = prepare_dataset(
        frame,
        FEATURES_WITH_SENTIMENT,
        window=WINDOW_SIZE,
        train_ratio=TRAIN_RATIO,
        validation_ratio=VALIDATION_RATIO,
    )
    without_data = prepare_dataset(
        frame,
        FEATURES_WITHOUT_SENTIMENT,
        window=WINDOW_SIZE,
        train_ratio=TRAIN_RATIO,
        validation_ratio=VALIDATION_RATIO,
    )

    model_with = build_lstm(
        (WINDOW_SIZE, with_data.X_train.shape[2])
    )
    history_with = model_with.fit(
        with_data.X_train,
        with_data.y_train,
        validation_data=(with_data.X_val, with_data.y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[early_stopping()],
        verbose=1,
    )

    model_without = build_lstm(
        (WINDOW_SIZE, without_data.X_train.shape[2])
    )
    model_without.fit(
        without_data.X_train,
        without_data.y_train,
        validation_data=(without_data.X_val, without_data.y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[early_stopping()],
        verbose=1,
    )

    pred_with_scaled = model_with.predict(
        with_data.X_test, verbose=0
    ).reshape(-1)
    pred_without_scaled = model_without.predict(
        without_data.X_test, verbose=0
    ).reshape(-1)

    actual = inverse_target(with_data.y_test, with_data.scaler)
    pred_with = inverse_target(pred_with_scaled, with_data.scaler)
    pred_without = inverse_target(
        pred_without_scaled,
        without_data.scaler,
    )

    metrics = comparison_table(actual, pred_with, pred_without)
    metrics_path = output_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    save_predictions(
        with_data.test_dates,
        actual,
        pred_with,
        pred_without,
        output_dir / "predictions.csv",
    )
    save_scaler(
        with_data.scaler,
        output_dir / "scaler_with_sentiment.joblib",
    )
    save_scaler(
        without_data.scaler,
        output_dir / "scaler_without_sentiment.joblib",
    )
    model_with.save(output_dir / "lstm_with_sentiment.keras")
    model_without.save(output_dir / "lstm_without_sentiment.keras")

    save_loss_plot(history_with, output_dir / "training_loss.png")
    save_prediction_plot(
        actual,
        pred_with,
        pred_without,
        output_dir / "predictions.png",
    )

    print(metrics.to_string(index=False))
    return metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the two TSLA LSTM models."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PATHS.final_dataset,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PATHS.artifacts,
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    train_models(
        args.dataset,
        args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
