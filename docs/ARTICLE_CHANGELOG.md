# Research Article Change Log

Append a dated entry here for every project modification. Preserve prior entries.
Only update manuscript numerical claims after the corresponding experiments run.

## Entry: 2026-12-15, main branch

### Scope
Correct unsupported weather-delay modelling on `main` without inventing calibration coefficients.

### Files changed
- `weather_impact.py`: added an edge-level, mode-specific, capped threshold-severity formulation. Default configuration is neutral because no empirically defensible coefficients have yet been established.
- `Models/WeatherModelHACO.py`: removed global ML scenario factor; use the shared edge-level travel-time function consistently in graph weights, route feasibility, accumulated time and objective. Weather affects time only; cost and emissions remain baseline.
- `data/src/Models/WeatherModelHACO.py`: same correction for the 89-node HACO implementation.
- `data/src/complexgraphmodeling.py`: removed formula-trained global factor from graph generation; generated edges retain baseline time, cost and emissions.
- `ML/ml_weather_model.py` and `ML/DeepLearningWeatherModel.py`: disabled legacy trainers that learned formula-generated targets.
- `tests/test_weather_impact.py`: added unit tests for neutral default, mode/edge specificity, cap, missing weather inputs and invalid values.

### Formulation
For edge (e), mode (m), and feature (k):
`s(e,k)=max(0,(x(e,k)-threshold(m,k))/scale(m,k))`
`delta(e,m)=min(sum_k weight(m,k)*s(e,k), max_delay_fraction(m))`
`D(e,m)=1+delta(e,m)`
`T_weather(e,m)=T_base(e,m)*D(e,m)`

All thresholds, scales, weights and caps are calibration parameters. No values are enabled by default. The model is a scenario formulation until calibrated and independently validated. Edge weather fields must be spatially and temporally matched to the edge traversal.

### Article impact
- Replace the old hand-written delay equation and remove claims that the MLP/RF predicts empirical delays.
- Clarify weather is edge- and mode-specific in the formulation, but no non-neutral calibrated factor is currently claimed.
- Keep cost and CO2 unchanged by weather unless separate empirical models support those effects.
- Re-run all reported comparisons and metrics. Existing metrics are not validated by these code changes.
- State that Open-Meteo provides weather observations, not transport-delay labels.

### Validation status
- Unit tests added; execution is pending in this remote editing workflow.
- HACO end-to-end runs are pending because repository data/dependencies and GIS edge weather matching have not been executed here.
- No new performance result or statistically significant improvement is claimed.
- Current neutral default means weather-aware gains cannot be claimed until calibration and edge-level weather data are supplied.

### Next verification
Run `pytest -q tests/test_weather_impact.py`, then both HACO scripts. Validate edge coordinates, weather timestamps, feature units, and observed baseline/actual travel-time records before enabling coefficients or ML training.
