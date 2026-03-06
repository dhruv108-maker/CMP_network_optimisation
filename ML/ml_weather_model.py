import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

# ---------------------------------------------------------
# Synthetic dataset aligned with Kashmir climate literature
# ---------------------------------------------------------
rng = np.random.default_rng(42)

n = 1200
data = pd.DataFrame({
    "precip_mm": rng.uniform(0, 25, n),        # daily precipitation
    "temp_c": rng.uniform(-5, 25, n),           # valley temperature
    "cloud_pct": rng.uniform(20, 90, n),        # cloud cover
    "season": rng.integers(0, 4, n)             # 0=Winter,1=Spring,2=Summer,3=Autumn
})

# Delay factor derived from research trends
data["delay_factor"] = (
    1
    + 0.015 * data["precip_mm"]
    + 0.01 * data["cloud_pct"]
    + np.where(data["temp_c"] < 2, 0.25, 0)
)

X = data[["precip_mm", "temp_c", "cloud_pct", "season"]]
y = data["delay_factor"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

joblib.dump(model, "weather_delay_model.pkl")

print("✅ Weather ML model trained and saved")
