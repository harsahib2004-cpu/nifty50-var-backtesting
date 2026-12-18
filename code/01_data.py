# Download NIFTY 50 daily closes and compute log returns (run once; the CSV is already in /data)
import numpy as np
import pandas as pd
import yfinance as yf

df = yf.download("^NSEI", start="2015-01-01", end="2026-01-01")
close = df["Close"].squeeze()
log_ret = np.log(close / close.shift(1)).dropna()   # r_t = ln(P_t / P_{t-1})

out = pd.DataFrame({"close": close, "log_ret": log_ret}).dropna()
out.to_csv("../data/nifty50_returns.csv")
print(out.shape, out.index.min(), out.index.max())
