# Tesla Stock Price Prediction Using Reddit Sentiment Analysis

An end-to-end machine learning pipeline that predicts Tesla (TSLA) stock prices by incorporating Reddit sentiment analysis into an LSTM model.

This project transforms raw Reddit discussions into daily sentiment scores, merges them with historical Tesla stock prices, and compares the performance of two LSTM models:

- LSTM using historical stock prices only
- LSTM using historical stock prices + Reddit sentiment

The entire workflow has been refactored from research notebooks into a modular and reproducible Python project.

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

This allows a fair comparison of sentiment impact.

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

The sentiment-enhanced model achieved lower MAE, RMSE, and MSE, indicating that Reddit sentiment provides useful information for Tesla stock price prediction under this experimental setup.

---

## Visualizations

### Training Loss

![Training Loss](artifacts/training_loss.png)

---

### Prediction Results

![Prediction](artifacts/predictions.png)

---

## How to Run

Install dependencies

```bash
pip install -r requirements.txt
```

Run the data pipeline

```bash
python -m src.pipeline.run_pipeline
```

Train the models

```bash
python -m src.modeling.train
```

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