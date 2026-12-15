# Weather impact model

## Scope and data limitation

Open-Meteo historical weather observations provide weather predictors, not
observed transport delays. A model trained only on those weather observations
cannot establish how much a road, rail, or air service was delayed. The old
formula-generated target and its reported regression scores therefore must not
be presented as empirical delay-prediction performance.

The optimizer now defaults to a neutral weather factor of 1.0. This is
intentional until edge/time weather fields and defensible mode-specific
parameters or independently observed delay labels are available.

## Scenario mathematics

For edge e, transport mode m, weather feature k, and time t, define a
thresholded severity:

s(e,k,t) = max(0, (x(e,k,t) - threshold(m,k)) / scale(m,k))

where x is the observed feature, threshold is an onset threshold, and scale
must be positive. These are calibration parameters, not universal constants.

The configured fractional delay is:

delta(e,m,t) = min(sum_k weight(m,k) * s(e,k,t), max_delay(m))
D(e,m,t) = 1 + delta(e,m,t)

Weights and the cap are non-negative. Effective edge travel time:

T_weather(e,m,t) = T_baseline(e,m) * D(e,m,t)

Route travel time is the sum of effective edge times. The same effective-time
function is used for route construction state, feasibility checks, and the
time component of the objective. Weather is applied once, in the optimizer,
never baked into graph-generation edge values.

## Objective used by the current HACO scripts

J(P) = T_weather(P)/mean_T + C_baseline(P)/mean_C + E_baseline(P)/mean_E

This is an equal-weight normalized sum. Cost and emissions remain at baseline
values. They must not be multiplied by the travel-time delay factor: doing so
would assume unsupported weather-to-cost and weather-to-emissions relationships.
If separate calibrated cost/emissions models become available, add them as
independent terms.

## Open-Meteo feature preparation

Use hourly historical data and preserve timestamp, source coordinates, and
dataset/model metadata. Candidate features include precipitation, snowfall,
wind speed, wind gusts, temperature, and snow depth. Join each edge to weather
at its geographic location and traversal time. The current graph generators
use synthetic coordinates, so they cannot yet support honest geographic
edge-to-weather matching. Do not label synthetic-coordinate experiments as
spatially weather-aware.

## Empirical ML training

ML/ml_weather_model.py expects
data/weather_edge_delay_training.csv with hourly edge weather and an
independently measured delay_fraction:

delay_fraction = (actual_time - baseline_time) / baseline_time

The training script uses a chronological holdout and separate models per
transport mode. This is a starting baseline, not a substitute for
geographical holdouts, grouped service/edge splits, confidence intervals,
multiple seeds, and comparison against simple baselines. The optimizer's
scenario configuration remains neutral by default; trained-model inference
should only be enabled after validation and an explicit edge-level inference
adapter is added.

## Required next data work

1. Obtain real corridor node/edge coordinates and traversal-time estimates.
2. Download hourly Open-Meteo historical weather for those coordinates.
3. Collect independent actual and baseline transport times for the same
   edge/service/time window, controlling for non-weather causes where possible.
4. Validate mode-specific models with chronological and geographical holdouts.
5. Calibrate scenario parameters from operational data or credible published
   evidence when labelled transport outcomes are unavailable.
