import pytest

from weather_impact import weather_delay_factor, weather_adjusted_travel_time


def test_default_is_neutral_without_calibration():
    edge = {"mode": "road", "travel_time_hr": 2.0}
    assert weather_delay_factor(edge) == 1.0
    assert weather_adjusted_travel_time(edge) == 2.0


def test_edge_specific_mode_specific_factor_and_cap():
    config = {
        "road": {
            "terms": {
                "precip_mm_h": {"threshold": 1.0, "scale": 2.0, "weight": 0.2}
            },
            "max_delay_fraction": 0.1,
        }
    }
    wet = {"mode": "road", "travel_time_hr": 2.0, "precip_mm_h": 5.0}
    dry = {"mode": "road", "travel_time_hr": 2.0, "precip_mm_h": 0.0}
    rail = {"mode": "rail", "travel_time_hr": 2.0, "precip_mm_h": 5.0}
    assert weather_delay_factor(wet, config) == pytest.approx(1.1)
    assert weather_delay_factor(dry, config) == 1.0
    assert weather_delay_factor(rail, config) == 1.0
    assert weather_adjusted_travel_time(wet, config) == pytest.approx(2.2)


def test_missing_weather_feature_is_rejected_when_configured():
    config = {"road": {"terms": {"precip_mm_h": {
        "threshold": 1.0, "scale": 2.0, "weight": 0.2
    }}, "max_delay_fraction": 0.2}}
    with pytest.raises(ValueError, match="Missing edge weather feature"):
        weather_delay_factor({"mode": "road"}, config)


def test_invalid_scale_is_rejected():
    config = {"road": {"terms": {"precip_mm_h": {
        "threshold": 1.0, "scale": 0.0, "weight": 0.2
    }}, "max_delay_fraction": 0.2}}
    with pytest.raises(ValueError, match="scale must be positive"):
        weather_delay_factor({"mode": "road", "precip_mm_h": 2.0}, config)


def test_invalid_baseline_time_is_rejected():
    with pytest.raises(ValueError, match="travel_time_hr"):
        weather_adjusted_travel_time({"travel_time_hr": -1.0})
