"""Fast sanity checks for chronological ML evaluation (no model training)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config.config import FEATURES_WITH_SENTIMENT
from src.modeling.baseline import persistence_predictions
from src.modeling.data import chronological_split, make_windows, prepare_dataset


class EvaluationTests(unittest.TestCase):
    def test_chronological_split_has_no_overlap(self):
        frame = pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=100)})
        train, validation, test = chronological_split(frame, 0.6, 0.2)
        self.assertEqual((len(train), len(validation), len(test)), (60, 20, 20))
        self.assertLess(train.Date.max(), validation.Date.min())
        self.assertLess(validation.Date.max(), test.Date.min())

    def test_windows_predict_next_observation_not_last_input(self):
        values = np.arange(10, dtype=float).reshape(-1, 1)
        X, y = make_windows(values, window=3)
        np.testing.assert_array_equal(X[0, :, 0], [0, 1, 2])
        self.assertEqual(float(y[0]), 3.0)
        self.assertEqual(len(y), 7)

    def test_scaler_fits_only_training_rows(self):
        frame = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=120),
            **{name: np.arange(120, dtype=float) for name in FEATURES_WITH_SENTIMENT},
        })
        data = prepare_dataset(
            frame,
            FEATURES_WITH_SENTIMENT,
            window=5,
            train_ratio=0.6,
            validation_ratio=0.2,
        )
        self.assertAlmostEqual(data.scaler.mean_[0], np.mean(np.arange(72)))
        self.assertEqual(len(data.test_dates), len(data.y_test))

    def test_persistence_baseline_has_no_future_price_access(self):
        frame = pd.DataFrame({
            "Date": pd.date_range("2024-01-01", periods=150),
            **{name: np.arange(150, dtype=float) for name in FEATURES_WITH_SENTIMENT},
        })
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic.csv"
            frame.to_csv(path, index=False)
            actual, predictions = persistence_predictions(path, window=5)

        np.testing.assert_array_equal(actual, np.arange(125, 150))
        np.testing.assert_array_equal(predictions, np.arange(124, 149))
        self.assertEqual(len(actual), len(predictions))


if __name__ == "__main__":
    unittest.main()
