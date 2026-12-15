"""Interpretable edge-level weather impact model for multimodal routing.

The model converts normalized Open-Meteo weather-severity features into a
bounded hazard index, then into a mode-specific scenario travel-time factor.

This is a parameterized scenario model, NOT an empirically calibrated delay
predictor. Sensitivity, feature weights and caps must be estimated/validated
using independent observed transport traversal times. The default is neutral.
"""
from __future__ import annotations

from math import exp, isfinite
from typing import Any, Mapping

# Intentionally neutral until independent observed transport data supports
# mode-specific weights, sensitivities and maximum delay fractions.
DEFAULT_WEATHER_CONFIG: dict[str, dict[str, Any]] = {}

SUPPORTED_SEVERITY_FEATURES = {
    "precip_mm_severity",
    "rain_mm_severity",
    "wind_speed_kmh_severity",
    "wind_gust_kmh_severity",
    "temp_max_c_severity",
    "cold_temperature_severity",
    "snowfall_log1p_cm",
}


def _validated_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    if weights is None:
        return {}
    if not isinstance(weights, Mapping):
        raise TypeError("severity_weights must be a mapping of feature names to weights")

    result: dict[str, float] = {}
    for feature, raw_weight in weights.items():
        if feature not in SUPPORTED_SEVERITY_FEATURES:
            raise ValueError(f"Unsupported weather severity feature: {feature}")
        weight = float(raw_weight)
        if not isfinite(weight) or weight < 0:
            raise ValueError(f"Weather weight must be finite and non-negative: {feature}")
        if weight > 0:
            result[feature] = weight
    return result


def weather_hazard_index(
    edge: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
) -> float:
    """Return weighted weather hazard H_e in [0, 1], not a delay percentage.

    Every positively weighted feature must be present. Normalized severity
    fields must lie in [0, 1]. The log1p snowfall feature is mapped to
    1-exp(-x) so it also contributes a bounded score.
    """
    active_weights = _validated_weights(weights)
    if not active_weights:
        return 0.0

    weighted_sum = 0.0
    total_weight = 0.0
    for feature, weight in active_weights.items():
        if feature not in edge:
            raise ValueError(f"Missing edge weather feature: {feature}")
        value = float(edge[feature])
        if not isfinite(value):
            raise ValueError(f"Non-finite weather feature: {feature}")

        if feature == "snowfall_log1p_cm":
            severity = 1.0 - exp(-max(0.0, value))
        else:
            if value < 0.0 or value > 1.0:
                raise ValueError(f"Severity must be within [0, 1]: {feature}")
            severity = value

        weighted_sum += weight * severity
        total_weight += weight

    if not isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Sum of weather severity weights must be finite and positive")
    return min(1.0, max(0.0, weighted_sum / total_weight))


def weather_delay_components(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, float | str]:
    """Return auditable hazard/factor components for one edge and mode.

    Config schema:
      {
        "road": {
          "severity_weights": {"precip_mm_severity": <weight>, ...},
          "delay_sensitivity": <non-negative parameter>,
          "max_delay_fraction": <non-negative cap>
        }
      }

    Parameters are scenario/calibration inputs. This function does not infer
    them from weather observations or scheduled GTFS travel times.
    """
    active = DEFAULT_WEATHER_CONFIG if config is None else config
    mode = str(edge.get("mode", "road")).strip().lower() or "road"
    mode_config = active.get(mode, {})

    weights = _validated_weights(mode_config.get("severity_weights", {}))
    sensitivity = float(mode_config.get("delay_sensitivity", 0.0))
    cap = float(mode_config.get("max_delay_fraction", 0.0))
    if not isfinite(sensitivity) or sensitivity < 0:
        raise ValueError("delay_sensitivity must be finite and non-negative")
    if not isfinite(cap) or cap < 0:
        raise ValueError("max_delay_fraction must be finite and non-negative")

    # A zero sensitivity or cap is a deliberate neutral setting. The hazard
    # can still be reported when weights are configured.
    hazard = weather_hazard_index(edge, weights) if weights else 0.0
    delay_fraction = min(sensitivity * hazard, cap) if weights else 0.0
    factor = 1.0 + delay_fraction

    return {
        "mode": mode,
        "hazard_index": hazard,
        "delay_fraction": delay_fraction,
        "delay_factor": factor,
    }


def weather_delay_factor(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Return edge/mode travel-time multiplier (>=1); neutral by default."""
    return float(weather_delay_components(edge, config)["delay_factor"])


def weather_adjusted_travel_time(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Apply the weather factor to baseline travel_time_hr only."""
    baseline = float(edge["travel_time_hr"])
    if not isfinite(baseline) or baseline < 0:
        raise ValueError("travel_time_hr must be finite and non-negative")
    return baseline * weather_delay_factor(edge, config)
