"""Train an edge-weather delay model from independently observed delays.

Required CSV columns:
  timestamp, mode, precip_mm_h, snowfall_cm_h, wind_speed_kmh,
  wind_gusts_kmh, temp_c, snow_depth_m, delay_fraction

delay_fraction must be independently measured:
  (actual_travel_time_hr - baseline_travel_time_hr) / baseline_travel_time_hr

Do not generate this target from a weather formula. The model is intentionally
not trainable from weather-only Open-Meteo records.
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = Path("data/weather_edge_delay_training.csv")
MODEL_OUT = Path("weather_delay_model.joblib")
FEATURES = [
    "precip_mm_h", "snowfall_cm_h", "wind_speed_kmh",
    "wind_gusts_kmh", "temp_c", "snow_depth_m",
]
REQUIRED = ["timestamp", "mode", "delay_fraction", *FEATURES]


def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"{DATA} not found. Collect Open-Meteo edge/time weather and join "
            "it to independently observed baseline/actual transport times. "
            "Weather-only data cannot provide delay labels."
        )
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")
    df = df.dropna(subset=REQUIRED).sort_values("timestamp")
    if len(df) < 100:
        raise ValueError("At least 100 labelled rows are required for this initial baseline.")
    if (df["delay_fraction"] < 0).any():
        raise ValueError("Negative delay_fraction values found; inspect label definition.")
    # Chronological holdout prevents future observations leaking into training.
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    if train["timestamp"].max() >= test["timestamp"].min():
        raise ValueError("Chronological split is not strictly ordered.")
    # Separate model per mode avoids mixing unlike operating conditions.
    models = {}
    for mode, group in train.groupby("mode"):
        if len(group) < 50:
            continue
        test_mode = test[test["mode"] == mode]
        if test_mode.empty:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42
        )
        model.fit(group[FEATURES], group["delay_fraction"])
        pred = model.predict(test_mode[FEATURES]).clip(0.0, None)
        print(
            f"{mode}: n_test={len(test_mode)} "
            f"MAE={mean_absolute_error(test_mode['delay_fraction'], pred):.5f} "
            f"RMSE={mean_squared_error(test_mode['delay_fraction'], pred) ** 0.5:.5f} "
            f"R2={r2_score(test_mode['delay_fraction'], pred):.5f}"
        )
        models[str(mode)] = model
    if not models:
        raise ValueError("No mode had enough training and chronological test observations.")
    joblib.dump({"models": models, "features": FEATURES}, MODEL_OUT)
    print(f"Saved mode-specific models to {MODEL_OUT}")


if __name__ == "__main__":
    main()
