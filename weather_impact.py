"""Weather impact model for edge-level CMP routing.

Consumes the location-season percentile severity features produced by
WeatherData.py. This computes a transparent weather hazard score and, only
when explicitly configured, a scenario travel-time multiplier.

It is NOT an empirically trained transport-delay predictor. Delay sensitivity
and caps require independent observed traversal-time calibration.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Mapping

DEFAULT_WEATHER_CONFIG: dict[str, dict[str, Any]] = {}

# Severity columns produced by the weather data pipeline. All are expected
# to be normalized to [0, 1], except cold_temperature_severity which is
# also clipped to [0, 1].
SUPPORTED_SEVERITY_FEATURES = {
    "precip_mm_severity",
    "rain_mm_severity",
    "wind_speed_kmh_severity",
    "wind_gust_kmh_severity",
    "temp_max_c_severity",
    "cold_temperature_severity",
    "snowfall_log1p_cm",
}


def weather_hazard_index(
    edge: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
) -> float:
    """Return weighted weather hazard score in [0, 1].

    The score is a weather-severity index, not a delay percentage.
    Missing features are treated as unavailable only when not weighted.
    """
    if not weights:
        return 0.0

    weighted_sum = 0.0
    total_weight = 0.0

    for feature, raw_weight in weights.items():
        if feature not in SUPPORTED_SEVERITY_FEATURES:
            raise ValueError(f"Unsupported weather severity feature: {feature}")

        weight = float(raw_weight)
        if not isfinite(weight) or weight < 0:
            raise ValueError(f"Weather weight must be finite and non-negative: {feature}")
        if weight == 0:
            continue
        if feature not in edge:
            raise ValueError(f"Missing edge weather feature: {feature}")

        value = float(edge[feature])
        if not isfinite(value):
            raise ValueError(f"Non-finite weather feature: {feature}")

        # snowfall_log1p_cm is transformed but not percentile-normalized.
        # Convert it to a bounded severity using 1-exp(-x).
        if feature == "snowfall_log1p_cm":
            severity = 1.0 - __import__("math").exp(-max(0.0, value))
        else:
            if value < 0.0 or value > 1.0:
                raise ValueError(f"Severity must be within [0, 1]: {feature}")
            severity = value

        weighted_sum += weight * severity
        total_weight += weight

    if total_weight == 0:
        return 0.0

    return min(1.0, max(0.0, weighted_sum / total_weight))


def weather_delay_factor(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Return scenario travel-time factor (>=1), neutral unless configured.

    Per-mode config schema:
      {
        "road": {
          "severity_weights": {"precip_mm_severity": 0.5, ...},
          "delay_sensitivity": 0.0,
          "max_delay_fraction": 0.0
        }
      }

    delay_sensitivity and max_delay_fraction are scenario/calibration
    parameters, not learned from Open-Meteo weather observations.
    """
    active = DEFAULT_WEATHER_CONFIG if config is None else config
    mode = str(edge.get("mode", "road")).lower()
    mode_config = active.get(mode, {})

    weights = mode_config.get("severity_weights", {})
    sensitivity = float(mode_config.get("delay_sensitivity", 0.0))
    cap = float(mode_config.get("max_delay_fraction", 0.0))

    if not isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("delay_sensitivity must be finite and non-negative")
    if not isfinite(cap) or cap < 0:
        raise ValueError("max_delay_fraction must be finite and non-negative")

    if sensitivity == 0 or cap == 0 or not weights:
        return 1.0

    hazard = weather_hazard_index(edge, weights)
    return 1.0 + min(sensitivity * hazard, cap)


def weather_adjusted_travel_time(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Apply scenario weather impact to baseline travel time only."""
    baseline = float(edge["travel_time_hr"])
    if not isfinite(baseline) or baseline < 0:
        raise ValueError("travel_time_hr must be finite and non-negative")
    return baseline * weather_delay_factor(edge, config)
