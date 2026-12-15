import pytest

from weather_impact import (
    ImpactTerm,
    WeatherImpactConfig,
    edge_delay_factor,
    effective_travel_time,
)


def test_weather_is_neutral_without_calibrated_config():
    edge = {"mode": "road", "travel_time_hr": 2.0}
    assert edge_delay_factor(edge) == 1.0
    assert effective_travel_time(edge) == 2.0


def test_weather_impact_is_mode_specific_and_capped():
    config = WeatherImpactConfig(
        terms={
            "road": {
                "precip_mm_h": ImpactTerm(threshold=2.0, scale=10.0, weight=0.2)
            }
        },
        max_delay_fraction={"road": 0.1},
    )
    road = {
        "mode": "road", "travel_time_hr": 2.0,
        "precip_mm_h": 20.0,
    }
    rail = {
        "mode": "rail", "travel_time_hr": 2.0,
        "precip_mm_h": 20.0,
    }
    assert edge_delay_factor(road, config) == pytest.approx(1.1)
    assert effective_travel_time(road, config) == pytest.approx(2.2)
    assert edge_delay_factor(rail, config) == 1.0


def test_configured_weather_feature_must_be_present():
    config = WeatherImpactConfig(
        terms={
            "road": {
                "wind_gusts_kmh": ImpactTerm(threshold=30, scale=20, weight=0.1)
            }
        },
        max_delay_fraction={"road": 0.2},
    )
    with pytest.raises(ValueError, match="Missing wind_gusts_kmh"):
        edge_delay_factor({"mode": "road", "travel_time_hr": 1.0}, config)


def test_negative_or_non_finite_base_time_is_rejected():
    with pytest.raises(ValueError):
        effective_travel_time({"mode": "road", "travel_time_hr": -1.0})
