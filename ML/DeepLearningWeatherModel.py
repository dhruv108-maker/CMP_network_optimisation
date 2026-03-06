import sklearn
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
import joblib
# =========================================================
# CONFIG
# =========================================================
RANDOM_SEED = 42
N_SAMPLES = 1200
rng = np.random.default_rng(RANDOM_SEED)
# =========================================================
# SYNTHETIC DATA GENERATION (ALIGNED WITH KASHMIR CLIMATE LITERATURE)
# =========================================================

data = pd.read_csv("synthetic_weather_data.csv")

# Delay factor derived from research trends
data["delay_factor"] = (
    1
    + 0.015 * data["precip_mm"]
    + 0.01 * data["cloud_pct"]
    + np.where(data["temp_c"] < 2, 0.25, 0)
)

X = data[["precip_mm", "temp_c", "cloud_pct", "season"]]
y = data["delay_factor"]

# =========================================================
# MODEL TRAINING
# =========================================================
model = MLPRegressor(
    hidden_layer_sizes=(50, 25),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=RANDOM_SEED
)

model.fit(X, y)

joblib.dump(model, "weather_delay_model.pkl")

print("✅ Weather ML model trained and saved")
