import json
import numpy as np
import pandas as pd
import pytest

from weather_impact import weather_delay_factor, weather_adjusted_travel_time, load_weather_model
from ML.train_weather_delay_model import train


def test_empirical_factor_is_positive_and_can_be_below_one():
    config = {"road": {"weather_coefficients": {"precip_mm_severity": -0.2}}}
    edge = {"mode": "road", "travel_time_hr": 2.0, "precip_mm_severity": 1.0}
    assert weather_delay_factor(edge, config) == pytest.approx(np.exp(-0.2))
    assert weather_adjusted_travel_time(edge, config) == pytest.approx(2 * np.exp(-0.2))


def test_default_remains_neutral():
    assert weather_delay_factor({"mode": "road"}) == 1.0


def test_loader_reads_trained_artifact(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({
        "model_type": "mode_specific_log_travel_time_ratio_ols",
        "modes": {"road": {"feature_names": ["precip_mm_severity"],
                           "weather_coefficients": {"precip_mm_severity": 0.1}}}
    }))
    config = load_weather_model(path)
    assert weather_delay_factor(
        {"mode": "road", "precip_mm_severity": 1.0}, config
    ) == pytest.approx(np.exp(0.1))


def test_training_uses_observed_ratio_and_time_holdout(tmp_path):
    n = 240
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    precip = np.tile([0.0, 0.2, 0.5, 0.8], n // 4)
    frame = pd.DataFrame({
        "mode": "road",
        "traversal_start_time": dates.astype(str),
        "baseline_time_min": 30.0,
        "actual_time_min": 30.0 * np.exp(0.1 * precip),
        "precip_mm_severity": precip,
        "wind_gust_kmh_severity": np.zeros(n),
        "temp_max_c_severity": np.zeros(n),
        "cold_temperature_severity": np.zeros(n),
        "snowfall_log1p_cm": np.zeros(n),
    })
    source = tmp_path / "observations.csv"
    model = tmp_path / "model.json"
    report = tmp_path / "report.json"
    frame.to_csv(source, index=False)
    result = train(str(source), str(model), str(report))
    assert result["modes"]["road"]["status"] == "FITTED"
    artifact = json.loads(model.read_text())
    assert artifact["modes"]["road"]["weather_coefficients"]["precip_mm_severity"] == pytest.approx(0.1, abs=1e-6)
