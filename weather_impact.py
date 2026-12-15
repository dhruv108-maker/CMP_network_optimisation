"""Transparent, edge-level weather impact model for CMP experiments.

This module deliberately does not learn delay from weather-only data. A delay
model needs independent observed delay labels. Until those are supplied, this
module supports explicitly configured scenario impacts only.

Expected edge weather columns use hourly units:
  precip_mm_h, snowfall_cm_h, wind_speed_kmh, wind_gusts_kmh,
  temp_c, snow_depth_m
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping
import math

WEATHER_COLUMNS = (
    "precip_mm_h", "snowfall_cm_h", "wind_speed_kmh",
    "wind_gusts_kmh", "temp_c", "snow_depth_m",
)


@dataclass(frozen=True)
class ImpactTerm:
    """One normalized weather-severity term and its configured delay weight.

    threshold is the onset threshold in the feature's native unit.
    scale is the additional amount corresponding to unit severity.
    weight is the fractional-delay contribution at unit severity.
    All three are scenario/calibration parameters, not learned constants.
    """
    threshold: float
    scale: float
    weight: float

    def severity(self, value: float) -> float:
        if self.scale <= 0 or self.weight < 0:
            raise ValueError("ImpactTerm requires scale > 0 and weight >= 0")
        return max(0.0, (float(value) - self.threshold) / self.scale)


@dataclass(frozen=True)
class WeatherImpactConfig:
    """Mode-specific scenario parameters.

    Example:
      terms={"road": {"precip_mm_h": ImpactTerm(...)}}
    Keep terms empty until thresholds/weights are supported by literature,
    engineering standards, or observed operational data.
    """
    terms: Mapping[str, Mapping[str, ImpactTerm]] = field(default_factory=dict)
    max_delay_fraction: Mapping[str, float] = field(default_factory=dict)

    def delay_factor(self, mode: str, weather: Mapping[str, object]) -> float:
        mode = str(mode).lower()
        terms = self.terms.get(mode, {})
        if not terms:
            return 1.0

        contributions = []
        for feature, term in terms.items():
            if feature not in WEATHER_COLUMNS:
                raise ValueError(f"Unsupported weather feature: {feature}")
            raw = weather.get(feature)
            if raw is None:
                raise ValueError(f"Missing {feature} for weather-aware {mode} edge")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"Non-finite weather value for {feature}")
            contributions.append(term.weight * term.severity(value))

        cap = float(self.max_delay_fraction.get(mode, 0.0))
        if cap < 0:
            raise ValueError("Maximum delay fraction cannot be negative")
        delay_fraction = min(sum(contributions), cap)
        return 1.0 + delay_fraction


def edge_delay_factor(edge: Mapping[str, object],
                      config: WeatherImpactConfig | None = None) -> float:
    """Return edge-specific factor; absent weather data means baseline factor 1."""
    if config is None:
        return 1.0
    weather = {name: edge.get(name) for name in WEATHER_COLUMNS}
    return config.delay_factor(str(edge["mode"]), weather)


def effective_travel_time(edge: Mapping[str, object],
                          config: WeatherImpactConfig | None = None) -> float:
    base = float(edge["travel_time_hr"])
    if base < 0 or not math.isfinite(base):
        raise ValueError("travel_time_hr must be finite and non-negative")
    return base * edge_delay_factor(edge, config)
