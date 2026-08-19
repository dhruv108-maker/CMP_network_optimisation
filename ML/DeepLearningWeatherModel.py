# import pandas as pd
# import numpy as np
# import joblib

# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import StandardScaler
# from sklearn.neural_network import MLPRegressor

# # =========================================================
# # CONFIGURATION
# # =========================================================

# RANDOM_SEED = 42

# # =========================================================
# # LOAD WEATHER DATA
# # =========================================================

# data = pd.read_csv("weather_data.csv")

# # =========================================================
# # SYNTHETIC DELAY MODEL
# # (Based on transportation/weather literature)
# # =========================================================

# data["delay_factor"] = (
#       1.0
#     + 0.012 * data["precip_mm"]
#     + 0.006 * data["precip_hours"]
#     + 0.010 * data["wind_speed_kmh"]
#     + 0.004 * data["wind_gust_kmh"]
#     - 0.006 * data["temp_mean_c"]
#     + np.where(data["temp_mean_c"] < 0, 0.30, 0)
#     + np.where(data["snowfall_cm"] > 0, 0.45, 0)
#     + np.random.normal(0, 0.02, len(data))
# )

# # =========================================================
# # FEATURES
# # =========================================================

# features = [
#     "temp_mean_c",
#     "temp_max_c",
#     "temp_min_c",
#     "precip_mm",
#     "rain_mm",
#     "snowfall_cm",
#     "precip_hours",
#     "wind_speed_kmh",
#     "wind_gust_kmh",
#     "solar_radiation",
#     "evapotranspiration",
#     "month",
#     "season"
# ]

# X = data[features]
# y = data["delay_factor"]

# # =========================================================
# # MLP MODEL
# # =========================================================

# model = Pipeline([
#     ("scaler", StandardScaler()),
#     ("mlp", MLPRegressor(
#         hidden_layer_sizes=(128, 64, 32),
#         activation="relu",
#         solver="adam",
#         learning_rate_init=0.001,
#         alpha=1e-4,
#         batch_size=32,
#         max_iter=1000,
#         early_stopping=True,
#         validation_fraction=0.15,
#         n_iter_no_change=25,
#         random_state=RANDOM_SEED
#     ))
# ])

# model.fit(X, y)

# joblib.dump(model, "weather_delay_model.pkl")

# print("Weather delay prediction model trained successfully.")





import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_SEED = 42

# =========================================================
# LOAD WEATHER DATA
# =========================================================

data = pd.read_csv(r"data\WeatherData\weather_data.csv")

# =========================================================
# SYNTHETIC DELAY MODEL
# =========================================================

rng = np.random.default_rng(RANDOM_SEED)

data["delay_factor"] = (
      1.0
    + 0.012 * data["precip_mm"]
    + 0.006 * data["precip_hours"]
    + 0.010 * data["wind_speed_kmh"]
    + 0.004 * data["wind_gust_kmh"]
    - 0.006 * data["temp_mean_c"]
    + np.where(data["temp_mean_c"] < 0, 0.30, 0)
    + np.where(data["snowfall_cm"] > 0, 0.45, 0)
    + rng.normal(0, 0.02, len(data))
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
# TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_SEED
)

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

# =========================================================
# TRAIN
# =========================================================

model.fit(X_train, y_train)

# =========================================================
# PREDICTIONS
# =========================================================

train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# =========================================================
# METRICS
# =========================================================

metrics = {
    "train": {
        "mae": float(mean_absolute_error(y_train, train_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "r2": float(r2_score(y_train, train_pred))
    },
    "test": {
        "mae": float(mean_absolute_error(y_test, test_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "r2": float(r2_score(y_test, test_pred))
    }
}

# =========================================================
# ML LEARNING HISTORY
# =========================================================

mlp = model.named_steps["mlp"]

learning_history = {
    "loss_curve": [
        float(v) for v in getattr(mlp, "loss_curve_", [])
    ],
    "validation_scores": [
        float(v) for v in getattr(mlp, "validation_scores_", [])
    ],
    "n_iterations": int(getattr(mlp, "n_iter_", 0)),
    "final_loss": float(getattr(mlp, "loss_", np.nan)),
    "best_validation_score": float(
        getattr(mlp, "best_validation_score_", np.nan)
    )
}

# =========================================================
# STORE METRICS INSIDE MODEL
# =========================================================

model.training_metrics = metrics
model.learning_history = learning_history

model.training_info = {
    "random_seed": RANDOM_SEED,
    "n_samples": int(len(data)),
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "features": features,
    "architecture": [128, 64, 32],
    "activation": "relu",
    "optimizer": "adam",
    "learning_rate": 0.001,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "test_size": 0.20
}

# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(model, "weather_delay_model.pkl")

# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\nWeather delay prediction model trained successfully.")

print("\nTest Metrics:")
print(f"MAE  : {metrics['test']['mae']:.6f}")
print(f"RMSE : {metrics['test']['rmse']:.6f}")
print(f"R²   : {metrics['test']['r2']:.6f}")

print("\nLearning:")
print(f"Iterations          : {learning_history['n_iterations']}")
print(f"Final Loss          : {learning_history['final_loss']:.6f}")
print(f"Best Validation R²  : {learning_history['best_validation_score']:.6f}")

print("\nSaved: weather_delay_model.pkl")