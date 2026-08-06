# Tesla + Reddit Sentiment — Efficient Refactor

This project predicts Tesla stock prices with two LSTM models:

1. Price features **with** Reddit daily sentiment
2. The same price features **without** sentiment

The code is refactored from the supplied notebooks. The pipeline begins
with already-extracted monthly CSV files and contains **no ZST processing**.

## What changed

- Reads large monthly Reddit CSVs in chunks.
- Does not load all Reddit posts into memory.
- Reuses one VADER analyzer per month.
- Aggregates daily sentiment incrementally.
- Caches downloaded TSLA data by month.
- Skips completed months unless `--force` is supplied.
- Correctly fits scalers on training data only.
- Inverse-transforms predictions before calculating metrics.
- Saves models, scalers, plots, predictions, and metric comparisons.
- Removes language detection because the notebook calculated it but never
  used it for translation, filtering, sentiment, or modeling.

## Expected input

Put the extracted and keyword-filtered Reddit files here:

```text
data/reddit_monthly/
├── reddit_2022-01.csv
├── reddit_2022-02.csv
└── ...
```

Every file must contain:

```text
created_utc,title,selftext
```

An `id` column is optional and is used for de-duplication.

The filename must follow:

```text
reddit_YYYY-MM.csv
```

## Setup

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the data pipeline

The default period is January 2022 through December 2024:

```bash
python -m src.pipeline.run_pipeline
```

To test one month first:

```bash
python -m src.pipeline.run_pipeline --start 2022-01 --end 2022-01
```

For lower memory usage:

```bash
python -m src.pipeline.run_pipeline --chunk-size 25000
```

To rebuild cached outputs:

```bash
python -m src.pipeline.run_pipeline --force
```

To enable the cleaning function intended in the original notebook:

```bash
python -m src.pipeline.run_pipeline --clean-text
```

Cleaning is disabled by default because the original notebook overwrote
the cleaned `text` column with raw `title + selftext` before VADER.

Pipeline outputs:

```text
data/reddit_daily_sentiment/
data/stock_monthly/
data/final_monthly/
data/final_dataset.csv
```

## Train the models

```bash
python -m src.modeling.train
```

A quick smoke test:

```bash
python -m src.modeling.train --epochs 2
```

Outputs:

```text
artifacts/
├── metrics.csv
├── predictions.csv
├── predictions.png
├── training_loss.png
├── scaler_with_sentiment.joblib
├── scaler_without_sentiment.joblib
├── lstm_with_sentiment.keras
└── lstm_without_sentiment.keras
```

## Project structure

```text
tesla-reddit-efficient/
├── config/
│   └── config.py
├── src/
│   ├── processing/
│   │   ├── reddit.py
│   │   └── stock.py
│   ├── pipeline/
│   │   └── run_pipeline.py
│   └── modeling/
│       ├── data.py
│       ├── model.py
│       ├── evaluate.py
│       └── train.py
├── notebooks/
│   └── archive/
├── data/
├── artifacts/
├── requirements.txt
└── README.md
```

## Important methodology note

The supplied processing notebook's final scaling cells referenced
undefined variables (`split_df` and `df_scaled`). This refactor saves raw
monthly merged data, combines all months, splits chronologically, then
fits each `StandardScaler` on its training partition only. This prevents
validation/test leakage and keeps scaling consistent across months.
