# app.py
import os
import io
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, jsonify, request, send_file
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)

# config
metals = ["silver", "gold", "copper", "platinum", "palladium"]
DATA_DIR = "processed"
MODELS_DIR = "models"
LOOKBACK = 60

# -------------------------
# Preload data at startup
# -------------------------
metal_data = {}
for metal in metals:
    file_path = os.path.join(DATA_DIR, f"{metal}_processed.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found. Run fetch & processing first.")
    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    metal_data[metal] = df
    print(f"Loaded {metal} ({len(df)} rows)")

# -------------------------
# Load models and scalers
# -------------------------
metal_models = {}
metal_scalers = {}

for metal in metals:
    model_path = os.path.join(MODELS_DIR, f"{metal}_model.h5")
    if not os.path.exists(model_path):
        print(f"Warning: model for {metal} not found at {model_path}. Prediction disabled for this metal.")
        metal_models[metal] = None
        metal_scalers[metal] = None
        continue

    model = load_model(model_path)
    metal_models[metal] = model

    # Build a MinMaxScaler fit from data
    df = metal_data[metal]
    scaler = MinMaxScaler()
    scaler.fit(df[['Close']])
    metal_scalers[metal] = scaler

    print(f"Loaded model for {metal}")

# -------------------------
# Helper: predict future price
# -------------------------
def predict_future_price(metal, target_date_str):
    model = metal_models.get(metal)
    scaler = metal_scalers.get(metal)
    if model is None or scaler is None:
        return None
    df = metal_data[metal]
    last_date = pd.to_datetime(df['Date'].iloc[-1])
    target_date = pd.to_datetime(target_date_str)
    days = (target_date - last_date).days
    if days <= 0:
        return None

    scaled = scaler.transform(df[['Close']])
    seq = scaled[-LOOKBACK:].copy()
    pred = None
    for _ in range(days):
        pred = model.predict(seq.reshape(1, LOOKBACK, 1), verbose=0)
        seq = np.append(seq[1:], pred, axis=0)
    price = scaler.inverse_transform(pred.reshape(-1,1))[0,0]
    return float(price)

# -------------------------
# Serve main page
# -------------------------
@app.route("/")
def index():
    return render_template("index.html", metals=metals)

# -------------------------
# Return the historical or predicted price for a date
# -------------------------
@app.route("/get_price", methods=["POST"])
def get_price():
    data = request.json
    metal = data.get("metal")
    date = data.get("date")
    if metal not in metals:
        return jsonify({"status":"error","price":"Invalid metal"}), 400
    df = metal_data[metal]
    row = df[df["Date"] == date]
    if not row.empty:
        price = float(row["Close"].values[0])
        return jsonify({"status":"historical","price":price})
    else:
        pred = predict_future_price(metal, date)
        if pred is not None:
            return jsonify({"status":"predicted","price":round(pred, 6)})
        else:
            return jsonify({"status":"unavailable","price":"Cannot predict (model missing or date invalid)"}), 400

# -------------------------
# Endpoint to serve a matplotlib PNG for a metal
# We'll plot last 5 years + (optionally) predicted series if model exists
# -------------------------
@app.route("/plot/<metal>.png")
def plot_metal(metal):
    if metal not in metals:
        return "Invalid metal", 404
    df = metal_data[metal].copy()
    df['Date'] = pd.to_datetime(df['Date'])
    # Plot last 5 years or full if less
    end = df['Date'].max()
    start = end - pd.DateOffset(years=5)
    plot_df = df[df['Date'] >= start].copy()
    plt.figure(figsize=(10,5))
    plt.plot(plot_df['Date'], plot_df['Close'], label='Historical', linewidth=1.5)
    # if model exists, show short predicted horizon (30 days) as dashed
    model = metal_models.get(metal)
    if model is not None:
        scaler = metal_scalers[metal]
        scaled = scaler.transform(df[['Close']])
        seq = scaled[-LOOKBACK:].copy()
        preds = []
        days_plot = 30
        for _ in range(days_plot):
            p = model.predict(seq.reshape(1, LOOKBACK, 1), verbose=0)
            preds.append(p[0,0])
            seq = np.append(seq[1:], p, axis=0)
        # turn preds into dates
        pred_dates = pd.date_range(start=end + pd.Timedelta(days=1), periods=days_plot)
        pred_prices = scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten()
        plt.plot(pred_dates, pred_prices, linestyle='--', label='30-day forecast')
    plt.title(f"{metal.capitalize()} price (last 5 yrs)")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close()
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

# -------------------------
# API to get full series (for Chart.js or debugging)
# -------------------------
@app.route("/series/<metal>")
def series(metal):
    if metal not in metals:
        return jsonify({"error":"invalid metal"}), 404
    df = metal_data[metal]
    return jsonify({"dates": df['Date'].tolist(), "prices": df['Close'].tolist()})

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
