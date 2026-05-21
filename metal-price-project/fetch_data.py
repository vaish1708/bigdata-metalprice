# fetch_data.py
import yfinance as yf
import pandas as pd
import os
from datetime import datetime

os.makedirs("data", exist_ok=True)

tickers = {
    "silver": "SI=F",
    "gold": "GC=F",
    "copper": "HG=F",
    "platinum": "PL=F",
    "palladium": "PA=F"
}

start_date = "2000-01-01"
end_date = datetime.today().strftime("%Y-%m-%d")

for metal, ticker in tickers.items():
    print(f"Downloading {metal} ({ticker}) from {start_date} to {end_date} ...")
    df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
    if df.empty:
        print(f"Warning: {metal} returned empty data.")
        continue
    df.reset_index(inplace=True)
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df.to_csv(f"data/{metal}_prices.csv", index=False)
    print(f"Saved data/{metal}_prices.csv ({len(df)} rows)")

print("All downloads complete.")
