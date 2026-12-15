"""Transparent, edge-level weather impact model for CMP experiments.

Weather-only Open-Meteo observations do not contain transport-delay labels.
Therefore this module does not fabricate an ML target or activate arbitrary
weather penalties. Configure mode-specific ImpactTerm values only when their
thresholds and weights are justified by observed operations, literature, or
engineering standards.

Edge weather fields (hourly units):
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
    threshold: float
    scale: float
    weight: float

    def severity(self, value: float) -> float:
        if self.scale <= 0 or self.weight < 0:
            raise ValueError("scale must be positive and weight non-negative")
        return max(0.0, (float(value) - self.threshold) / self.scale)


@dataclass(frozen=True)
class WeatherImpactConfig:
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
        return 1.0 + min(sum(contributions), cap)


def edge_delay_factor(edge: Mapping[str, object],
                      config: WeatherImpactConfig | None = None) -> float:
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
