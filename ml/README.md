# QQQ Keras Core — Intel Mac CPU

This is the first quantitative core for the QQQ forecasting project. It deliberately starts with a small Keras LSTM rather than a large Transformer or LLM.

## Why this setup fits your machine
- Small 2-layer LSTM: 32 and 16 units.
- 60-session input window.
- Only 13 input features.
- Batch size 32.
- CPU-only TensorFlow execution with limited thread counts.
- Early stopping to avoid unnecessary training.

For an Intel Mac, start with Python 3.11 and TensorFlow 2.15.1. This pinned version is intended as a practical Intel-macOS starting point; TensorFlow wheel availability can depend on your exact macOS version. If installation fails, share the macOS version and the full pip error before changing frameworks.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run:

```bash
python train.py --ticker QQQ --period 10y --epochs 40
```

For a faster smoke test:

```bash
python train.py --ticker QQQ --period 5y --epochs 10
```

Artifacts are written to `artifacts/`:
- `QQQ_lstm.keras`: trained Keras model
- `QQQ_scaler.joblib`: fitted feature scaler
- `QQQ_metadata.json`: latest forecast and model metadata
- `QQQ_training_curve.png`: training/validation loss curve

## What it predicts
One multi-output network predicts forward returns over 1, 5, and 20 trading sessions. Each input sequence contains the previous 60 sessions of features available at the forecast origin.

Price estimate is calculated as:

`last_adjusted_close * (1 + predicted_forward_return)`

This is a simple return-to-price translation. For multi-day horizons, it is not a simulated daily path.

## Validation safeguards
- Time-ordered train/validation/test split (70% / 15% / 15%).
- Feature scaler fitted only on the training period.
- No random train/test split.
- Test metrics reported only after training and model selection.
- Zero-return baseline MAE included for comparison.

Note: the multi-horizon labels overlap in time, so observations near split boundaries can share future price information across partitions. For rigorous model selection, the next iteration should add a purge/embargo at least as long as the maximum 20-session horizon, and use walk-forward evaluation.

## Important
This is an educational research baseline, not a buy/sell signal. A small LSTM can easily underperform a zero-return or simple statistical baseline. Evaluate across multiple market regimes and include costs before drawing conclusions.
