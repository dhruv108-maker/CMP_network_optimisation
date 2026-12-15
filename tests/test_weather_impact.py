import pytest

from weather_impact import (
    weather_delay_factor,
    weather_delay_components,
    weather_adjusted_travel_time,
    weather_hazard_index,
)


def test_default_is_neutral_without_calibration():
    edge = {"mode": "road", "travel_time_hr": 2.0}
    assert weather_delay_factor(edge) == 1.0
    assert weather_adjusted_travel_time(edge) == 2.0


def test_hazard_index_uses_normalized_weather_severity():
    edge = {"precip_mm_severity": 1.0, "wind_gust_kmh_severity": 0.5}
    weights = {"precip_mm_severity": 0.6, "wind_gust_kmh_severity": 0.4}
    assert weather_hazard_index(edge, weights) == pytest.approx(0.8)


def test_factor_is_mode_specific_and_capped():
    config = {"road": {
        "severity_weights": {"precip_mm_severity": 1.0},
        "delay_sensitivity": 0.2,
        "max_delay_fraction": 0.1,
    }}
    wet = {"mode": "road", "travel_time_hr": 2.0, "precip_mm_severity": 1.0}
    dry = {"mode": "road", "travel_time_hr": 2.0, "precip_mm_severity": 0.0}
    rail = {"mode": "rail", "travel_time_hr": 2.0, "precip_mm_severity": 1.0}
    assert weather_delay_factor(wet, config) == pytest.approx(1.1)
    assert weather_delay_factor(dry, config) == 1.0
    assert weather_delay_factor(rail, config) == 1.0
    assert weather_adjusted_travel_time(wet, config) == pytest.approx(2.2)


def test_components_are_auditable():
    config = {"road": {
        "severity_weights": {"precip_mm_severity": 1.0},
        "delay_sensitivity": 0.2,
        "max_delay_fraction": 0.15,
    }}
    result = weather_delay_components(
        {"mode": "road", "precip_mm_severity": 0.5}, config
    )
    assert result["hazard_index"] == pytest.approx(0.5)
    assert result["delay_fraction"] == pytest.approx(0.1)
    assert result["delay_factor"] == pytest.approx(1.1)


def test_snowfall_feature_is_bounded():
    score = weather_hazard_index(
        {"snowfall_log1p_cm": 100.0}, {"snowfall_log1p_cm": 1.0}
    )
    assert 0.0 <= score <= 1.0


def test_missing_weighted_feature_is_rejected():
    config = {"road": {
        "severity_weights": {"precip_mm_severity": 1.0},
        "delay_sensitivity": 0.2,
        "max_delay_fraction": 0.2,
    }}
    with pytest.raises(ValueError, match="Missing edge weather feature"):
        weather_delay_factor({"mode": "road"}, config)


def test_invalid_severity_is_rejected():
    with pytest.raises(ValueError, match="within"):
        weather_hazard_index(
            {"precip_mm_severity": 1.5}, {"precip_mm_severity": 1.0}
        )


def test_invalid_weight_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        weather_hazard_index(
            {"precip_mm_severity": 0.5}, {"precip_mm_severity": -1.0}
        )


def test_invalid_baseline_time_is_rejected():
    with pytest.raises(ValueError, match="travel_time_hr"):
        weather_adjusted_travel_time({"travel_time_hr": -1.0})


def test_zero_cap_keeps_factor_neutral():
    config = {"road": {
        "severity_weights": {"precip_mm_severity": 1.0},
        "delay_sensitivity": 0.3,
        "max_delay_fraction": 0.0,
    }}
    edge = {"mode": "road", "precip_mm_severity": 1.0}
    assert weather_delay_factor(edge, config) == 1.0
