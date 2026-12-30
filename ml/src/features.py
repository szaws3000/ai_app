import numpy as np
import pandas as pd

def build_features(df):
    df = df.copy()

    close = df["Close"]
    volume = df["Volume"]

    # Price returns
    df["return_1"] = close.pct_change()
    df["return_5"] = close.pct_change(5)
    df["return_20"] = close.pct_change(20)

    # Moving averages
    df["sma_10_ratio"] = close / close.rolling(10).mean() - 1
    df["sma_20_ratio"] = close / close.rolling(20).mean() - 1
    df["sma_50_ratio"] = close / close.rolling(50).mean() - 1

    # Volatility
    df["volatility_10"] = df["return_1"].rolling(10).std()
    df["volatility_20"] = df["return_1"].rolling(20).std()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # Volume
    df["volume_change"] = volume.pct_change()
    df["volume_ratio"] = volume / volume.rolling(20).mean()

    features = [
        "return_1",
        "return_5",
        "return_20",
        "sma_10_ratio",
        "sma_20_ratio",
        "sma_50_ratio",
        "volatility_10",
        "volatility_20",
        "rsi_14",
        "volume_change",
        "volume_ratio"
    ]

    return df, features