"""Deprecated: do not train an MLP on formula-generated weather-delay labels.

The previous implementation reproduced a hand-written synthetic equation.
That measures formula approximation, not real-world delay prediction.
Use ML/ml_weather_model.py when independently observed delay labels exist.
"""
raise RuntimeError(
    "DeepLearningWeatherModel.py is disabled: no independently observed "
    "transport-delay labels are currently defined. Do not train on synthetic "
    "formula-generated targets. See ML/ml_weather_model.py."
)
