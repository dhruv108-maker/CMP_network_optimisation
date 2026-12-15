import pandas as pd
import pytest

from weather_edge_mapping import attach_weather_to_edges, haversine_km


def _inputs(tmp_path):
    nodes = pd.DataFrame([
        {"node_id": 1, "lon": 74.0, "lat": 34.5},
        {"node_id": 2, "lon": 74.2, "lat": 34.6},
    ])
    edges = pd.DataFrame([{"u": 1, "v": 2, "mode": "road"}])
    weather = pd.DataFrame([{
        "date": "2025-01-01",
        "location": "Kashmir",
        "latitude": 34.5,
        "longitude": 74.0,
        "precip_mm_severity": 0.4,
        "rain_mm_severity": 0.3,
        "wind_speed_kmh_severity": 0.2,
        "wind_gust_kmh_severity": 0.1,
        "temp_max_c_severity": 0.0,
        "cold_temperature_severity": 0.7,
        "snowfall_log1p_cm": 0.0,
    }])
    path = tmp_path / "weather.csv"
    weather.to_csv(path, index=False)
    return edges, nodes, path


def test_haversine_zero_distance():
    assert haversine_km(74.0, 34.5, 74.0, 34.5) == pytest.approx(0.0)


def test_maps_edge_midpoint_to_nearest_station_and_date(tmp_path):
    edges, nodes, weather_path = _inputs(tmp_path)
    result = attach_weather_to_edges(edges, nodes, weather_path, "2025-01-01")
    assert result.loc[0, "weather_location"] == "Kashmir"
    assert result.loc[0, "weather_date"] == "2025-01-01"
    assert result.loc[0, "precip_mm_severity"] == pytest.approx(0.4)
    assert result.loc[0, "weather_station_distance_km"] >= 0


def test_requires_exact_scenario_date(tmp_path):
    edges, nodes, weather_path = _inputs(tmp_path)
    with pytest.raises(ValueError, match="No weather observations"):
        attach_weather_to_edges(edges, nodes, weather_path, "2025-01-02")


def test_rejects_edges_outside_station_coverage(tmp_path):
    edges, nodes, weather_path = _inputs(tmp_path)
    nodes.loc[:, "lon"] = [80.0, 80.2]
    with pytest.raises(ValueError, match="exceeding"):
        attach_weather_to_edges(
            edges, nodes, weather_path, "2025-01-01",
            max_station_distance_km=50,
        )
