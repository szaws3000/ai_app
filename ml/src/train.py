import os
os.environ["KERAS_BACKEND"] = "torch"

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import keras

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import build_features

# Configuration
LOOKBACK = 60
HORIZONS = [1, 5, 20]
EPOCHS = 50
BATCH_SIZE = 32

# Load data
df = pd.read_csv("data/QQQ.csv", index_col=0, parse_dates=True)

df, feature_names = build_features(df)
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# Build samples
X, y, dates = [], [], []

features = df[feature_names].to_numpy(dtype=np.float32)
close = df["Close"].to_numpy(dtype=np.float32)

for t in range(LOOKBACK - 1, len(df) - max(HORIZONS)):
    X.append(features[t - LOOKBACK + 1:t + 1])

    # Predict future returns, not raw prices
    y.append([
        close[t + h] / close[t] - 1
        for h in HORIZONS
    ])

    dates.append(df.index[t])

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.float32)

# Chronological split with a 20-session purge
n = len(X)
train_end = int(n * 0.70)
val_end = int(n * 0.85)
purge = max(HORIZONS)

X_train, y_train = X[:train_end - purge], y[:train_end - purge]
X_val, y_val = X[train_end:val_end - purge], y[train_end:val_end - purge]
X_test, y_test = X[val_end:], y[val_end:]

# Scale using training data only
scaler = StandardScaler()
scaler.fit(X_train.reshape(-1, len(feature_names)))

def scale_sequences(data):
    return scaler.transform(
        data.reshape(-1, len(feature_names))
    ).reshape(data.shape).astype(np.float32)

X_train = scale_sequences(X_train)
X_val = scale_sequences(X_val)
X_test = scale_sequences(X_test)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

# Keras LSTM with PyTorch backend
model = keras.Sequential([
    keras.layers.Input(shape=(LOOKBACK, len(feature_names))),
    keras.layers.LSTM(32, return_sequences=True),
    keras.layers.Dropout(0.2),
    keras.layers.LSTM(16),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(len(HORIZONS))
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="huber",
    metrics=["mae"]
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True
    )
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)

# Evaluate on unseen test data
predictions = model.predict(X_test)

print("\nTEST RESULTS")

for i, horizon in enumerate(HORIZONS):
    actual = y_test[:, i]
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    direction = np.mean(np.sign(actual) == np.sign(predicted))
    baseline_mae = mean_absolute_error(actual, np.zeros_like(actual))

    print(f"\n{horizon}-day forecast:")
    print(f"MAE: {mae:.5f}")
    print(f"RMSE: {rmse:.5f}")
    print(f"Directional accuracy: {direction:.2%}")
    print(f"Zero-return baseline MAE: {baseline_mae:.5f}")

# Save model and supporting files
Path("models").mkdir(exist_ok=True)

model.save("models/qqq_lstm.keras")
joblib.dump(scaler, "models/scaler.pkl")

with open("models/metadata.json", "w") as f:
    json.dump({
        "ticker": "QQQ",
        "lookback": LOOKBACK,
        "horizons": HORIZONS,
        "features": feature_names
    }, f, indent=2)

print("\nModel saved successfully.")