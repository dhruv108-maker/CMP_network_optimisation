"""Disabled legacy trainer.

The previous implementation generated delay_factor from a hand-written
weather equation and trained a model to reproduce those synthetic labels.
That does not establish real transport-delay prediction.

Replace this script only when independent observations are available, with
one row per edge/traversal containing weather features, mode, baseline_time_hr,
and actual_time_hr. Derive delay_fraction from those measured times and use
time-separated validation. Open-Meteo weather alone is not a delay label.
"""
raise RuntimeError(
    "Training is disabled: collect independent baseline_time_hr and "
    "actual_time_hr observations joined to edge-level weather first. "
    "Do not train on formula-generated delay labels."
)
