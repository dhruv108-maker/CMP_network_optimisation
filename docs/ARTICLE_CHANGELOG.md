# Research Article Change Log

This file records repository changes that may affect the research article. Update it in the same change/branch whenever project code, experiments, datasets, mathematical definitions, or reported results are modified.

The purpose is to preserve a traceable link between implementation and manuscript so the article can be revised accurately later. Do not update manuscript claims from code changes alone: only report results after the corresponding experiments have been run and validated.

## Entry: 2026-12-15

### Change identification

- Repository: `dhruv108-maker/CMP_network_optimisation`
- Branch: `fix/weather-mathematics`
- Pull request: [#1 Correct weather-delay mathematics and HACO integration](https://github.com/dhruv108-maker/CMP_network_optimisation/pull/1)
- Base branch: `main`
- Status: Draft PR; not merged
- Scope: Weather-delay mathematical formulation, training-data requirements, HACO integration, and graph generation

### Code changes

1. Added `weather_impact.py` with a transparent edge-level, mode-specific scenario formulation.
2. Weather impact is neutral by default (`D = 1)) unless explicit mode-specific parameters and edge weather features are supplied.
3. The delay factor is expressed as a capped sum of thresholded weather-severity contributions. Thresholds, scales, weights, and caps are calibration parameters, not universal physical constants.
4. Updated both HACO weather implementations so effective travel time is used consistently in route construction, feasibility checks, and the travel-time component of the objective.
5. Removed unsupported weather multipliers from monetary cost and CO2 emissions. These remain at baseline values until independently justified models are developed.
6. Updated graph generation to preserve baseline edge attributes and avoid baking in a corridor-wide weather multiplier. This also avoids applying weather twice.
7. Replaced formula-generated ML training targets with a training pipeline that requires independently observed transport-delay labels joined to weather features.
8. Disabled the previous MLP implementation that learned to reproduce a hand-written synthetic formula.
9. Added unit tests in `tests/test_weather_impact.py`.
10. Added the mathematical and data limitations in `WEATHER_MODEL.md`.

### Mathematical formulation now represented in code

For edge (e), mode (m), weather feature (k), and traversal time (t):

```text
severity(e,k,t) = max(0, (weather(e,k,t) - threshold(m,k)) / scale(m,k))

delay_fraction(e,m,t) =
    min(sum_k weight(m,k) * severity(e,k,t), max_delay(m))

delay_factor(e,m,t) = 1 + delay_fraction(e,m,t)

weather_adjusted_time(e,m,t) =
    baseline_time(e,m) * delay_factor(e,m,t)
```

The current HACO scripts use an equal-weight normalized sum of weather-adjusted travel time, baseline cost, and baseline emissions. The weather model changes travel time only.

### Manuscript sections potentially affected

| Manuscript section | Required review or update |
|---|---|
| Abstract | Revisit claims that the system uses a trained ML weather-delay predictor. Do not claim empirical prediction until independently labelled delay data and validation exist. |
| Introduction / Contributions | Describe the distinction between weather observations and observed transport-delay outcomes. |
| Weather data and preprocessing | Specify hourly Open-Meteo inputs, spatial/temporal matching, units, and data source/model metadata once the data pipeline is implemented. |
| Weather-delay mathematical model | Replace the old hand-written delay equation with the edge-level, mode-specific formulation above, while clearly identifying calibration parameters and their evidence. |
| ML methodology | Remove claims that an MLP trained on formula-generated targets predicts real transport delays. Describe the observed-label training protocol only after data collection and experiments. |
| HACO methodology | Explain that weather-adjusted time is applied once and consistently in objective evaluation, route-time accumulation, and feasibility checks. |
| Cost and emissions model | State that the current revision does not apply weather multipliers to cost or emissions. Add such effects only with independently supported models. |
| Experimental setup | Re-run all baselines and ablations using the corrected implementation before reporting new comparisons. |
| Results and discussion | Treat previous weather-aware results as requiring revalidation. Do not carry forward old metrics as results of this implementation. |
| Limitations / Reproducibility | Explicitly note that current graph coordinates are synthetic and do not yet support geographic edge-to-weather matching. |

### What this change does not establish

- It does not establish that weather delays have been empirically predicted.
- It does not provide a calibrated numerical delay factor for road, rail, or air.
- It does not implement or validate the full Open-Meteo historical data ingestion and geographic edge-matching pipeline.
- It does not establish improved route quality or statistically significant HACO performance.
- It does not validate the existing article's reported metrics under the corrected implementation.

### Validation status

- Unit tests: added, not yet executed in the remote editing workflow.
- HACO end-to-end runs: not yet executed.
- Open-Meteo edge-level data integration: pending.
- Empirical delay model training: pending independent observed-delay labels.
- Manuscript results: must be regenerated after implementation and experiments are validated.

### Follow-up work before manuscript claims are revised

1. Run `pytest -q tests/test_weather_impact.py`.
2. Run both HACO implementations against their expected datasets and dependencies.
3. Build real geographic node/edge coordinates for the study corridors.
4. Retrieve hourly Open-Meteo historical weather and match it to edge traversal windows.
5. Obtain independent baseline and actual transport-time observations, or explicitly keep the weather component as a scenario model.
6. Run weather-off, weather post-processing, and in-search weather ablations.
7. Repeat stochastic experiments across multiple seeds and report dispersion, confidence intervals, and appropriate statistical tests.
8. Update the article's equations, methodology, tables, and claims only from validated outputs.

---

## Ongoing documentation rule

For every future project modification, add a dated entry to this file in the same branch/PR. Each entry must include:

- Branch, commit or PR reference, and date.
- Files changed and a concise description of the implementation.
- Mathematical, data, algorithmic, or experimental changes.
- Which article sections may need revision and exactly what should be reviewed.
- Validation performed, results, and anything not yet tested.
- Any claims that must not be made until further evidence is available.

Keep previous entries. Append new entries rather than silently overwriting the history. If a change has no manuscript impact, record that explicitly.
