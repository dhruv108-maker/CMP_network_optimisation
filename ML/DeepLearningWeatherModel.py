"""Deprecated: an MLP trained on formula-generated labels is not empirical.

Use ML/ml_weather_model.py only after independently observed transport-delay
labels have been collected and joined to Open-Meteo edge/time weather.
"""
raise RuntimeError(
    "MLP weather training is disabled: weather-only observations do not "
    "provide transport-delay labels. See ML/ml_weather_model.py."
)
