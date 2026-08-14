import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_SEED = 42

# =========================================================
# LOAD WEATHER DATA
# =========================================================

data = pd.read_csv("weather_data.csv")

# =========================================================
# SYNTHETIC DELAY MODEL
# (Based on transportation/weather literature)
# =========================================================

data["delay_factor"] = (
      1.0
    + 0.012 * data["precip_mm"]
    + 0.006 * data["precip_hours"]
    + 0.010 * data["wind_speed_kmh"]
    + 0.004 * data["wind_gust_kmh"]
    - 0.006 * data["temp_mean_c"]
    + np.where(data["temp_mean_c"] < 0, 0.30, 0)
    + np.where(data["snowfall_cm"] > 0, 0.45, 0)
    + np.random.normal(0, 0.02, len(data))
)

# =========================================================
# FEATURES
# =========================================================

features = [
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "precip_mm",
    "rain_mm",
    "snowfall_cm",
    "precip_hours",
    "wind_speed_kmh",
    "wind_gust_kmh",
    "solar_radiation",
    "evapotranspiration",
    "month",
    "season"
]

X = data[features]
y = data["delay_factor"]

# =========================================================
# MLP MODEL
# =========================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=1e-4,
        batch_size=32,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=RANDOM_SEED
    ))
])

model.fit(X, y)

joblib.dump(model, "weather_delay_model.pkl")

print("Weather delay prediction model trained successfully.")