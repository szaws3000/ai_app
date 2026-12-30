import yfinance as yf
from pathlib import Path

ticker = "QQQ"

data = yf.download(
    ticker,
    period="10y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

if data.empty:
    raise RuntimeError("No market data downloaded.")

# Handle newer yfinance MultiIndex columns
if hasattr(data.columns, "nlevels") and data.columns.nlevels > 1:
    data.columns = data.columns.get_level_values(0)

data = data[["Open", "High", "Low", "Close", "Volume"]].dropna()

Path("data").mkdir(exist_ok=True)
data.to_csv("data/QQQ.csv")

print(data.tail())
print(f"\nDownloaded {len(data)} trading sessions.")