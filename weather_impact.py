"""Empirically fitted edge/mode weather travel-time multiplier.

The model is neutral unless a separately trained JSON artifact is loaded.
The fitted weather response is exp(sum(beta_j * severity_j)); coefficients
are estimated against independent observed actual/baseline traversal times.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

DEFAULT_WEATHER_CONFIG: dict[str, dict[str, Any]] = {}
SUPPORTED_SEVERITY_FEATURES = {
    "precip_mm_severity",
    "wind_gust_kmh_severity",
    "temp_max_c_severity",
    "cold_temperature_severity",
    "snowfall_log1p_cm",
}


def load_weather_model(path: str | Path) -> dict[str, dict[str, Any]]:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    if artifact.get("model_type") != "mode_specific_log_travel_time_ratio_ols":
        raise ValueError("Unsupported weather model artifact")
    result = {}
    for mode, model in artifact.get("modes", {}).items():
        if model.get("feature_names") != sorted(model.get("feature_names", [])):
            # Preserve declared feature order; this branch intentionally does
            # not reorder the coefficient mapping.
            pass
        result[str(mode).lower()] = {
            "weather_coefficients": model["weather_coefficients"]
        }
    return result


def weather_delay_components(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, float | str]:
    active = DEFAULT_WEATHER_CONFIG if config is None else config
    mode = str(edge.get("mode", "road")).strip().lower() or "road"
    coefficients = active.get(mode, {}).get("weather_coefficients", {})
    log_factor = 0.0
    for feature, raw_beta in coefficients.items():
        if feature not in SUPPORTED_SEVERITY_FEATURES:
            raise ValueError(f"Unsupported weather feature: {feature}")
        if feature not in edge:
            raise ValueError(f"Missing edge weather feature: {feature}")
        value = float(edge[feature])
        beta = float(raw_beta)
        if not math.isfinite(value) or not math.isfinite(beta):
            raise ValueError(f"Non-finite coefficient or feature: {feature}")
        if feature == "snowfall_log1p_cm":
            if value < 0:
                raise ValueError("snowfall_log1p_cm must be non-negative")
            severity = 1.0 - math.exp(-value)
        else:
            if value < 0.0 or value > 1.0:
                raise ValueError(f"Severity must be within [0, 1]: {feature}")
            severity = value
        log_factor += beta * severity
    if not math.isfinite(log_factor) or abs(log_factor) > 20:
        raise ValueError("Weather log-factor outside safe numerical range")
    factor = math.exp(log_factor)
    return {
        "mode": mode,
        "log_weather_factor": log_factor,
        "delay_fraction": factor - 1.0,
        "delay_factor": factor,
    }


def weather_delay_factor(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Return a positive edge/mode multiplier; it may be below or above one."""
    return float(weather_delay_components(edge, config)["delay_factor"])


def weather_adjusted_travel_time(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    baseline = float(edge["travel_time_hr"])
    if not math.isfinite(baseline) or baseline < 0:
        raise ValueError("travel_time_hr must be finite and non-negative")
    return baseline * weather_delay_factor(edge, config)
