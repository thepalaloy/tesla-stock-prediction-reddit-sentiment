# Tesla Stock Price Prediction Using Reddit Sentiment Analysis

A machine learning research portfolio investigating whether Reddit sentiment improves Tesla (TSLA) stock price forecasting relative to an LSTM using historical prices alone.

This project transforms raw Reddit discussions into daily sentiment scores, merges them with historical Tesla stock prices, and compares the performance of two LSTM models:

- LSTM using historical stock prices only
- LSTM using historical stock prices + Reddit sentiment

The research workflow has been refactored from notebooks into modular Python. The committed merged dataset supports model training and evaluation; rebuilding it from raw Reddit submissions requires separately obtained monthly input CSVs, which are not committed.

---

## Project Overview

This project investigates whether public sentiment from Reddit can improve Tesla stock price prediction.

The workflow consists of:

1. Processing monthly Reddit datasets
2. Calculating daily sentiment using VADER
3. Aggregating sentiment scores by trading day
4. Merging sentiment with Tesla historical stock prices
5. Training and evaluating two LSTM models
6. Comparing prediction performance

---

## Project Architecture

```text
Extracted Reddit Monthly CSV
                │
                ▼
      Reddit Processing
                │
                ▼
   Daily Sentiment Aggregation
                │
                ▼
Historical Tesla Stock Prices
                │
                ▼
      Merge by Trading Date
                │
                ▼
        final_dataset.csv
                │
                ▼
        Data Preparation
                │
                ▼
      Train / Validation / Test
                │
                ▼
          LSTM Models
         /            \
Without Sentiment   With Sentiment
         \            /
          Performance Comparison
```

---

## Repository Structure

```text
.
├── config/
├── data/
│   ├── final_dataset.csv
│   ├── reddit_monthly/
│   ├── reddit_daily_sentiment/
│   ├── stock_monthly/
│   └── final_monthly/
├── src/
│   ├── processing/
│   ├── pipeline/
│   └── modeling/
├── artifacts/
├── notebooks/
└── README.md
```

---

## Dataset

### Reddit

- Source: Reddit submissions
- Period used in this study:
  - January 2022 – December 2024
- Data processed as monthly CSV files

### Tesla Stock

- Ticker: TSLA
- Historical daily market data downloaded using Yahoo Finance

---

## Machine Learning Pipeline

### Data Processing

- Monthly Reddit CSV processing
- Text preprocessing
- Daily sentiment calculation using VADER
- Daily sentiment aggregation
- Merge with Tesla stock prices

### Modeling

Two models are trained for comparison.

### Model A

Features

- Price
- High
- Low
- Open

### Model B

Features

- Price
- High
- Low
- Open
- Reddit Daily Sentiment

Both models use identical:

- LSTM architecture
- Train / Validation / Test split
- Hyperparameters

The two LSTMs use the same chronological split and hyperparameters. This isolates a feature-set comparison within this experiment, but does not establish causation or trading performance. Each feature scaler is fitted to training data only.

---

## Model Configuration

| Parameter | Value |
|-----------|------:|
| Model | LSTM |
| Window Size | 45 |
| LSTM Units | 128 → 64 |
| Dropout | 0.20 |
| Batch Size | 16 |
| Epochs | 60 |
| Learning Rate | 0.0005 |
| Optimizer | Adam |
| Early Stopping | Patience = 10 |

---

## Results

| Metric | With Sentiment | Without Sentiment |
|---------|---------------:|------------------:|
| MAE | 16.28 | 17.24 |
| RMSE | **23.37** | 25.45 |
| MSE | **546.19** | 647.94 |
| MAPE | 5.37% | 5.29% |
| SMAPE | 5.53% | 5.50% |

**Research finding:** Adding Reddit sentiment to the LSTM reduced MAE by approximately **5.6%** and RMSE by **8.2%** relative to the price-only LSTM in the recorded experiment. MSE also decreased, while MAPE and SMAPE increased slightly.

These results address the original feature-comparison question: whether sentiment adds predictive value to the specified LSTM architecture. The observed improvement is specific to this historical test split and model configuration; it does not establish consistent gains across all metrics, datasets, or forecasting methods.

### Additional validation: persistence benchmark

During subsequent portfolio preparation, a no-training persistence benchmark was calculated from the committed dataset to provide additional context beyond the original LSTM feature comparison. It predicts each test day's closing price using **the previous trading day's closing price**. On the same 106 test targets defined by the existing LSTM code (chronological 60/20/20 split, with the first 45 test rows used only as lookback), this benchmark gives approximately **MAE 9.22** and **RMSE 12.77**.

| Model | MAE (USD; lower is better) | RMSE (USD; lower is better) |
| --- | ---: | ---: |
| Previous-trading-day price (persistence) | **9.22** | **12.77** |
| LSTM + Reddit sentiment (recorded experiment) | 16.28 | 23.37 |
| LSTM using prices only (recorded experiment) | 17.24 | 25.45 |

Recalculate the benchmark with `python -m src.modeling.baseline`. The benchmark was computed directly from the committed dataset; the original LSTM results were retained without retraining. Persistence achieved lower MAE and RMSE than both recorded LSTMs on these test targets. This additional check distinguishes the observed benefit of sentiment within the LSTM comparison from the separate question of whether either model improves upon a simple forecasting benchmark. Further model development and validation would be needed before claiming practical forecasting performance.

### Research limitations

- **Forecast design:** the target is the price at the next observation after a 45-row lookback window. Verify the availability and timestamp of every Reddit sentiment input before attempting a deployable real-time forecast; joining discussions and prices on the same calendar date alone does not enforce point-in-time availability.
- **Fairness of comparison:** the retained notebook results are one reported experiment with a fixed split, not repeated-seed or walk-forward validation. Apparent advantages may not generalize to other date ranges or market conditions.
- **Scope:** this repository demonstrates January 2022–December 2024, not necessarily the same sample, units, or results as any earlier independent-study report. Do not directly compare numerical errors across different evaluations without checking the target scale and test set.
- **Reproduction:** the full upstream Reddit extraction is not shipped with this repository. The checked-in merged dataset enables modeling, evaluation and the baseline without raw Reddit input.

---

## Visualizations

### Training Loss

![Training Loss](artifacts/training_loss.png)

---

### Prediction Results

![Prediction](artifacts/predictions.png)

---

## How to Run

Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run lightweight tests and the no-training persistence baseline on the *committed* merged dataset:

```bash
python -m unittest discover -s tests -v
python -m src.modeling.baseline
```

Train both LSTMs using the committed `data/final_dataset.csv` (this can take time and may give slightly different results across environments):

```bash
python -m src.modeling.train
```

**Rebuild the merged dataset (optional):** first provide extracted monthly Reddit CSV files in `data/reddit_monthly/` named `reddit_YYYY-MM.csv` for January 2022 through December 2024, with columns `created_utc`, `title`, and `selftext` (an `id` column is optional). These raw files are not included in Git due to their size and collection constraints. The following command additionally downloads Tesla market data through Yahoo Finance; its output can change if source data are revised:

```bash
python -m src.pipeline.run_pipeline
```

The Reddit API collector in the separate private repository is **not** part of this historical-CSV preprocessing pipeline. Do not assume the raw data are automatically available from a fresh checkout.

---

## Technologies

- Python
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- VADER Sentiment
- Yahoo Finance API
- Matplotlib

---

## Future Improvements

- Transformer-based sentiment models
- Alternative deep learning architectures (GRU, Transformer)
- Hyperparameter optimization
- Additional financial indicators
- Real-time prediction pipeline

---

## License

This repository is intended for educational and research purposes.