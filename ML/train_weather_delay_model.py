"""Fit a mode-specific weather travel-time factor from observed traversals only.

Input must contain independently observed traversal times and weather already
matched to the same edge/location/date. Daily Open-Meteo rows do not provide
hourly exposure. The trainer uses a chronological holdout and reports a
weather-free control model alongside the weather model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

WEATHER_FEATURES = [
    "precip_mm_severity",
    "wind_gust_kmh_severity",
    "temp_max_c_severity",
    "cold_temperature_severity",
    "snowfall_log1p_cm",
]
REQUIRED = {
    "mode", "traversal_start_time", "baseline_time_min",
    "actual_time_min", *WEATHER_FEATURES,
}
CONTROL_FEATURES = ["hour_sin", "hour_cos", "is_weekend"]


def _design(frame: pd.DataFrame, include_weather: bool, columns=None):
    timestamp = pd.to_datetime(frame["traversal_start_time"], errors="coerce")
    hour = timestamp.dt.hour + timestamp.dt.minute / 60.0
    controls = pd.DataFrame({
        "intercept": np.ones(len(frame)),
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "is_weekend": (timestamp.dt.dayofweek >= 5).astype(float),
    }, index=frame.index)
    keep_controls = ["intercept"] + [
        c for c in ("hour_sin", "hour_cos", "is_weekend")
        if controls[c].nunique(dropna=False) > 1
    ]
    controls = controls[keep_controls]
    design = controls
    if include_weather:
        weather = frame[WEATHER_FEATURES].astype(float).copy()
        weather["snowfall_log1p_cm"] = 1.0 - np.exp(
            -weather["snowfall_log1p_cm"].clip(lower=0.0)
        )
        if columns is None:
            weather = weather.loc[:, weather.nunique(dropna=False) > 1]
        design = pd.concat([controls, weather], axis=1)
    if columns is not None:
        design = design.reindex(columns=columns, fill_value=0.0)
    return design, controls.columns.tolist()


def _fit_ols(x: np.ndarray, y: np.ndarray):
    coef, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        raise ValueError(
            "Training design matrix is rank deficient. Collect more varied "
            "observations or remove collinear predictors."
        )
    return coef, singular


def _metrics(y: np.ndarray, pred: np.ndarray, baseline_minutes: np.ndarray):
    error = pred - y
    denom = float(np.sum((y - y.mean()) ** 2))
    actual_minutes = baseline_minutes * np.exp(y)
    predicted_minutes = baseline_minutes * np.exp(pred)
    return {
        "n": int(len(y)),
        "mae_log_ratio": float(np.mean(np.abs(error))),
        "rmse_log_ratio": float(np.sqrt(np.mean(error ** 2))),
        "r2_log_ratio": float(1.0 - np.sum(error ** 2) / denom) if denom > 0 else None,
        "mae_travel_time_min": float(np.mean(np.abs(predicted_minutes - actual_minutes))),
    }


def train(input_csv: str, output_json: str, report_json: str):
    data = pd.read_csv(input_csv)
    missing = REQUIRED.difference(data.columns)
    if missing:
        raise ValueError(f"Input missing required columns: {sorted(missing)}")

    data["traversal_start_time"] = pd.to_datetime(
        data["traversal_start_time"], errors="coerce"
    )
    numeric = ["baseline_time_min", "actual_time_min", *WEATHER_FEATURES]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["mode", "traversal_start_time", *numeric]).copy()
    data = data[(data.baseline_time_min > 0) & (data.actual_time_min > 0)]
    for col in WEATHER_FEATURES[:-1]:
        if ((data[col] < 0) | (data[col] > 1)).any():
            raise ValueError(f"{col} must be normalized to [0, 1]")
    if (data["snowfall_log1p_cm"] < 0).any():
        raise ValueError("snowfall_log1p_cm must be non-negative")
    if data.empty:
        raise ValueError("No valid observed traversal rows remain after validation")

    # The response is observed log travel-time ratio, not a synthetic label.
    data["target_log_ratio"] = np.log(
        data["actual_time_min"] / data["baseline_time_min"]
    )
    data = data.sort_values("traversal_start_time")
    cutoff = data["traversal_start_time"].quantile(0.8)
    train_all = data[data.traversal_start_time < cutoff]
    test_all = data[data.traversal_start_time >= cutoff]
    if train_all.empty or test_all.empty:
        raise ValueError("Chronological 80/20 split produced an empty partition")

    models = {}
    report = {
        "target": "log(actual_time_min / baseline_time_min)",
        "split": "chronological 80% train / 20% test",
        "cutoff_exclusive": cutoff.isoformat(),
        "weather_features": WEATHER_FEATURES,
        "warning": (
            "Daily weather matching is not traversal-hour exposure. "
            "Interpret coefficients as associations unless confounding is "
            "controlled by the study design."
        ),
        "modes": {},
    }

    for mode in sorted(data["mode"].astype(str).unique()):
        tr = train_all[train_all["mode"].astype(str) == mode]
        te = test_all[test_all["mode"].astype(str) == mode]
        if len(tr) < 50 or len(te) < 20 or tr.traversal_start_time.dt.date.nunique() < 10:
            report["modes"][mode] = {
                "status": "INSUFFICIENT_DATA",
                "train_rows": int(len(tr)),
                "test_rows": int(len(te)),
            }
            continue

        xw_tr, control_names = _design(tr, True)
        x0_tr, _ = _design(tr, False)
        xw_te, _ = _design(te, True, columns=xw_tr.columns)
        x0_te, _ = _design(te, False, columns=x0_tr.columns)
        ytr = tr.target_log_ratio.to_numpy(float)
        yte = te.target_log_ratio.to_numpy(float)
        coef_weather, singular = _fit_ols(xw_tr.to_numpy(float), ytr)
        coef_control, _ = _fit_ols(x0_tr.to_numpy(float), ytr)
        pred_weather = xw_te.to_numpy(float) @ coef_weather
        pred_control = x0_te.to_numpy(float) @ coef_control

        weather_coef = {
            name: float(value)
            for name, value in zip(xw_tr.columns, coef_weather)
            if name in WEATHER_FEATURES
        }
        # The runtime factor includes weather terms only. Baseline/time controls
        # are nuisance adjustments for estimation, not part of edge weather cost.
        models[mode] = {
            "weather_coefficients": weather_coef,
            "feature_names": WEATHER_FEATURES,
            "target": "log(actual_time / baseline_time)",
            "training_rows": int(len(tr)),
            "training_start": tr.traversal_start_time.min().isoformat(),
            "training_end": tr.traversal_start_time.max().isoformat(),
        }
        report["modes"][mode] = {
            "status": "FITTED",
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
            "unique_train_dates": int(tr.traversal_start_time.dt.date.nunique()),
            "weather_model": _metrics(yte, pred_weather, te.baseline_time_min.to_numpy(float)),
            "control_only_model": _metrics(yte, pred_control, te.baseline_time_min.to_numpy(float)),
            "weather_coefficients": weather_coef,
            "design_condition_number": float(singular.max() / singular.min()),
            "weather_model_beats_control_on_test_mae": bool(
                np.mean(np.abs(pred_weather - yte))
                < np.mean(np.abs(pred_control - yte))
            ),
        }

    if not models:
        raise ValueError(
            "No mode had enough independent observations for fitting. "
            "No model artifact was written."
        )
    artifact = {
        "model_type": "mode_specific_log_travel_time_ratio_ols",
        "schema_version": 1,
        "calibration_status": "empirically_fitted_chronological_holdout_pending_review",
        "factor_definition": "exp(sum(beta_j * weather_severity_j))",
        "modes": models,
        "training_input": str(Path(input_csv).name),
        "report_file": str(Path(report_json).name),
    }
    Path(output_json).write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    Path(report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="observed_traversals_weather.csv")
    parser.add_argument("--model-out", default="weather_delay_model.json")
    parser.add_argument("--report-out", default="weather_delay_validation.json")
    args = parser.parse_args()
    report = train(args.input, args.model_out, args.report_out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
