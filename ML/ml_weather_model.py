"""Train mode-specific weather-delay models from observed transport outcomes.

Open-Meteo weather is explanatory input, not a source of delay labels.
Required CSV: data/weather_edge_delay_training.csv
Columns: timestamp, mode, precip_mm_h, snowfall_cm_h, wind_speed_kmh,
wind_gusts_kmh, temp_c, snow_depth_m, delay_fraction
delay_fraction = (actual_time - baseline_time) / baseline_time, independently
measured for the same edge/service and time window.
"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = Path("data/weather_edge_delay_training.csv")
MODEL_OUT = Path("weather_delay_model.joblib")
FEATURES = ["precip_mm_h", "snowfall_cm_h", "wind_speed_kmh",
            "wind_gusts_kmh", "temp_c", "snow_depth_m"]
REQUIRED = ["timestamp", "mode", "delay_fraction", *FEATURES]


def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"{DATA} is missing. Join hourly Open-Meteo edge weather to "
            "independently observed baseline and actual transport times first."
        )
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.dropna(subset=REQUIRED).sort_values("timestamp")
    if len(df) < 100:
        raise ValueError("At least 100 labelled observations are required.")
    if (df["delay_fraction"] < 0).any():
        raise ValueError("Negative delay_fraction found; verify label construction.")
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    if train.empty or test.empty or train.timestamp.max() >= test.timestamp.min():
        raise ValueError("A strictly chronological train/test split is required.")
    models = {}
    for mode, group in train.groupby("mode"):
        test_mode = test[test.mode == mode]
        if len(group) < 50 or test_mode.empty:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42
        )
        model.fit(group[FEATURES], group.delay_fraction)
        pred = model.predict(test_mode[FEATURES]).clip(0.0, None)
        print(f"{mode}: n={len(test_mode)}, "
              f"MAE={mean_absolute_error(test_mode.delay_fraction, pred):.5f}, "
              f"RMSE={mean_squared_error(test_mode.delay_fraction, pred) ** 0.5:.5f}, "
              f"R2={r2_score(test_mode.delay_fraction, pred):.5f}")
        models[str(mode)] = model
    if not models:
        raise ValueError("No mode has sufficient chronological train/test observations.")
    joblib.dump({"models": models, "features": FEATURES}, MODEL_OUT)
    print(f"Saved models: {MODEL_OUT}")


if __name__ == "__main__":
    main()
