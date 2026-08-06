"""LSTM model retained from the original modeling notebook."""

from __future__ import annotations

import os
import random

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.initializers import GlorotUniform
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

from config.config import (
    DROPOUT_RATE,
    LEARNING_RATE,
    LSTM_UNITS_1,
    LSTM_UNITS_2,
    RANDOM_SEED,
)


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass


def build_lstm(input_shape: tuple[int, int]) -> Sequential:
    initializer = GlorotUniform(seed=RANDOM_SEED)
    model = Sequential(
        [
            tf.keras.Input(shape=input_shape),
            LSTM(
                LSTM_UNITS_1,
                return_sequences=True,
                kernel_initializer=initializer,
            ),
            LSTM(
                LSTM_UNITS_2,
                kernel_initializer=initializer,
            ),
            Dropout(DROPOUT_RATE),
            Dense(1),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="mse",
    )
    return model
