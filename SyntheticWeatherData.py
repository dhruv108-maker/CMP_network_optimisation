import numpy as np
import pandas as pd

n = 1200
rng = np.random.default_rng(42)

data = pd.DataFrame({
    "precip_mm": rng.uniform(0, 25, n),
    "temp_c": rng.uniform(-5, 25, n),
    "cloud_pct": rng.uniform(20, 90, n),
    "season": rng.integers(0, 4, n)
})

data.to_csv("synthetic_weather_data.csv", index=False)