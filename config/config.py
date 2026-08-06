"""Central project settings.

The pipeline starts from extracted monthly Reddit CSV files. It contains no
ZST reading or decompression code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Paths:
    project_root: Path = PROJECT_ROOT
    reddit_monthly: Path = PROJECT_ROOT / "data" / "reddit_monthly"
    reddit_daily_sentiment: Path = (
        PROJECT_ROOT / "data" / "reddit_daily_sentiment"
    )
    stock_monthly: Path = PROJECT_ROOT / "data" / "stock_monthly"
    final_monthly: Path = PROJECT_ROOT / "data" / "final_monthly"
    final_dataset: Path = PROJECT_ROOT / "data" / "final_dataset.csv"
    artifacts: Path = PROJECT_ROOT / "artifacts"

    def create(self) -> None:
        for directory in (
            self.reddit_monthly,
            self.reddit_daily_sentiment,
            self.stock_monthly,
            self.final_monthly,
            self.artifacts,
        ):
            directory.mkdir(parents=True, exist_ok=True)


PATHS = Paths()

# Data period used in the original modeling notebook.
DEFAULT_START_MONTH = "2022-01"
DEFAULT_END_MONTH = "2024-12"

# Reddit processing.
DEFAULT_CHUNK_SIZE = 100_000
CLEAN_TEXT_BEFORE_SENTIMENT = False

# Model configuration retained from modeling.ipynb.
FEATURES_WITH_SENTIMENT = ["Price", "High", "Low", "Open", "avg_sentiment"]
FEATURES_WITHOUT_SENTIMENT = ["Price", "High", "Low", "Open"]
TARGET_COLUMN = "Price"

TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.20
WINDOW_SIZE = 45

LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
DROPOUT_RATE = 0.20

EPOCHS = 60
BATCH_SIZE = 16
LEARNING_RATE = 0.0005
PATIENCE = 10
RANDOM_SEED = 42
