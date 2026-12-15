"""Transparent edge-level weather impact model for CMP routing.

No coefficients are enabled by default. A non-neutral factor requires explicit,
documented, mode-specific calibration parameters and matched edge weather data.
This module is a scenario formulation, not an empirical delay predictor.
"""
from __future__ import annotations

from math import isfinite
from typing import Mapping, Any

# Keys are mode names; values contain:
# {"terms": {feature: {"threshold": float, "scale": float, "weight": float}},
#  "max_delay_fraction": float}
# Keep empty until parameters are calibrated from independent evidence.
DEFAULT_WEATHER_CONFIG: dict[str, dict[str, Any]] = {}


def weather_delay_factor(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Return an edge-specific multiplicative travel-time factor (>= 1)."""
    active = DEFAULT_WEATHER_CONFIG if config is None else config
    mode = str(edge.get("mode", "road")).lower()
    mode_config = active.get(mode, {})
    terms = mode_config.get("terms", {})
    cap = float(mode_config.get("max_delay_fraction", 0.0))

    if not isfinite(cap) or cap < 0:
        raise ValueError("max_delay_fraction must be finite and non-negative")

    delay_fraction = 0.0
    for feature, parameters in terms.items():
        if feature not in edge:
            raise ValueError(f"Missing edge weather feature: {feature}")
        value = float(edge[feature])
        threshold = float(parameters["threshold"])
        scale = float(parameters["scale"])
        weight = float(parameters["weight"])
        if not all(isfinite(v) for v in (value, threshold, scale, weight)):
            raise ValueError(f"Non-finite weather parameter or value: {feature}")
        if scale <= 0 or weight < 0:
            raise ValueError(f"scale must be positive and weight non-negative: {feature}")
        severity = max(0.0, (value - threshold) / scale)
        delay_fraction += weight * severity

    return 1.0 + min(delay_fraction, cap)


def weather_adjusted_travel_time(
    edge: Mapping[str, Any],
    config: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Apply weather impact to baseline travel time only."""
    baseline = float(edge["travel_time_hr"])
    if not isfinite(baseline) or baseline < 0:
        raise ValueError("travel_time_hr must be finite and non-negative")
    return baseline * weather_delay_factor(edge, config)
