"""Spatial and temporal mapping of Open-Meteo observations to routing edges.

The mapper assigns each directed edge the weather record from its nearest
representative Open-Meteo grid point on an explicitly selected scenario date.
It does not interpolate between stations or infer transport delays.
"""
from __future__ import annotations

from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_MAX_STATION_DISTANCE_KM = 350.0
WEATHER_FEATURE_COLUMNS = (
    "precip_mm_severity",
    "rain_mm_severity",
    "wind_speed_kmh_severity",
    "wind_gust_kmh_severity",
    "temp_max_c_severity",
    "cold_temperature_severity",
    "snowfall_log1p_cm",
)


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance between two longitude/latitude coordinates."""
    lon1, lat1, lon2, lat2 = map(radians, (lon1, lat1, lon2, lat2))
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat / 2.0) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * asin(sqrt(a))


def attach_weather_to_edges(
    edges: pd.DataFrame,
    nodes: pd.DataFrame,
    weather_csv: str | Path,
    scenario_date: str,
    *,
    max_station_distance_km: float = DEFAULT_MAX_STATION_DISTANCE_KM,
    required_features: Iterable[str] = WEATHER_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Return a copy of edges enriched with nearest-station weather features.

    A route scenario date is mandatory. Weather is daily, so all edges use
    the selected daily snapshot; this is not an hourly traversal forecast.
    Edges farther than max_station_distance_km from every weather grid point
    are rejected rather than silently assigned an implausibly distant record.
    """
    if not scenario_date:
        raise ValueError("scenario_date is required for weather-edge mapping")
    if max_station_distance_km <= 0:
        raise ValueError("max_station_distance_km must be positive")

    required_edge_cols = {"u", "v"}
    required_node_cols = {"node_id", "lon", "lat"}
    if not required_edge_cols.issubset(edges.columns):
        raise ValueError(f"Edges must contain {sorted(required_edge_cols)}")
    if not required_node_cols.issubset(nodes.columns):
        raise ValueError(f"Nodes must contain {sorted(required_node_cols)}")

    weather = pd.read_csv(weather_csv)
    required_weather_cols = {
        "date", "location", "latitude", "longitude",
        *required_features,
    }
    missing = required_weather_cols.difference(weather.columns)
    if missing:
        raise ValueError(f"Weather CSV missing required columns: {sorted(missing)}")

    weather["date"] = pd.to_datetime(weather["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    selected_date = pd.Timestamp(scenario_date).strftime("%Y-%m-%d")
    weather = weather.loc[weather["date"] == selected_date].copy()
    if weather.empty:
        raise ValueError(f"No weather observations found for {selected_date}")

    if weather.duplicated(["location", "date"]).any():
        raise ValueError("Weather CSV has duplicate location/date records")

    station_rows = weather.to_dict("records")
    node_lookup = nodes.set_index("node_id")[["lon", "lat"]].to_dict("index")
    result = edges.copy()
    mapped = []

    for row in result.to_dict("records"):
        try:
            start = node_lookup[int(row["u"])]
            end = node_lookup[int(row["v"])]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Missing valid node coordinates for edge {row.get('u')}->{row.get('v')}"
            ) from exc

        midpoint_lon = (float(start["lon"]) + float(end["lon"])) / 2.0
        midpoint_lat = (float(start["lat"]) + float(end["lat"])) / 2.0

        nearest = min(
            station_rows,
            key=lambda station: haversine_km(
                midpoint_lon, midpoint_lat,
                float(station["longitude"]), float(station["latitude"]),
            ),
        )
        distance = haversine_km(
            midpoint_lon, midpoint_lat,
            float(nearest["longitude"]), float(nearest["latitude"]),
        )
        if distance > max_station_distance_km:
            raise ValueError(
                f"Edge {row.get('u')}->{row.get('v')} is {distance:.1f} km "
                f"from the nearest weather grid point, exceeding the "
                f"{max_station_distance_km:.1f} km limit. Add representative "
                "weather coverage or explicitly revise the limit."
            )

        enriched = dict(row)
        for feature in required_features:
            value = pd.to_numeric(pd.Series([nearest[feature]]), errors="coerce").iloc[0]
            if pd.isna(value):
                raise ValueError(
                    f"Missing {feature} for {nearest['location']} on {selected_date}"
                )
            enriched[feature] = float(value)
        enriched["weather_location"] = str(nearest["location"])
        enriched["weather_date"] = selected_date
        enriched["weather_station_distance_km"] = round(float(distance), 3)
        mapped.append(enriched)

    return pd.DataFrame(mapped, columns=list(result.columns) + [
        c for c in (
            *required_features,
            "weather_location",
            "weather_date",
            "weather_station_distance_km",
        ) if c not in result.columns
    ])
