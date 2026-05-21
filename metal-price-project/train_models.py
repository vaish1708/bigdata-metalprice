# train_models.py
import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

os.makedirs("models", exist_ok=True)
metals = ["silver", "gold", "copper", "platinum", "palladium"]
lookback = 60
EPOCHS = 10        # lower for speed; increase for quality
BATCH = 32

for metal in metals:
    print(f"\nTraining {metal}...")
    X = np.load(f"npy/{metal}_X.npy", allow_pickle=True)
    y = np.load(f"npy/{metal}_y.npy", allow_pickle=True)

    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(lookback, 1)),
        LSTM(50),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mean_squared_error")

    model.fit(X, y, epochs=EPOCHS, batch_size=BATCH, verbose=1)

    model.save(f"models/{metal}_model.h5")
    print(f"Saved models/{metal}_model.h5")
print("\nAll models trained and saved.")
