"""Paired statistical analysis of repeated weather-on/off routing runs.

Input CSV columns: scenario_id, algorithm, seed, weather_condition (on/off),
objective. Optional metrics such as travel_time_hr, total_cost, total_co2_kg,
runtime_sec are summarized when present. Lower objective is assumed better.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {"scenario_id", "algorithm", "seed", "weather_condition", "objective"}


def paired_analysis(frame: pd.DataFrame, metric: str = "objective",
                    bootstrap_samples: int = 10000, permutation_samples: int = 10000,
                    seed: int = 2026):
    required = REQUIRED | {metric}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = frame.copy()
    data["weather_condition"] = data["weather_condition"].astype(str).str.lower()
    if not set(data["weather_condition"].unique()).issubset({"on", "off"}):
        raise ValueError("weather_condition must contain only 'on' and 'off'")
    if data.duplicated(["scenario_id", "algorithm", "seed", "weather_condition"]).any():
        raise ValueError("Duplicate scenario/algorithm/seed/condition records")
    wide = data.pivot(index=["scenario_id", "algorithm", "seed"],
                      columns="weather_condition", values=metric).dropna()
    if not {"on", "off"}.issubset(wide.columns):
        raise ValueError("No complete paired weather-on/off runs")
    # Positive improvement means the weather-aware run has lower objective.
    differences = (wide["off"] - wide["on"]).to_numpy(float)
    if len(differences) < 2:
        raise ValueError("At least two paired runs are required for inference")
    rng = np.random.default_rng(seed)
    boot = np.empty(bootstrap_samples)
    for i in range(bootstrap_samples):
        boot[i] = rng.choice(differences, size=len(differences), replace=True).mean()
    observed = float(differences.mean())
    signs = rng.choice([-1.0, 1.0], size=(permutation_samples, len(differences)))
    null_means = (signs * differences).mean(axis=1)
    p_value = float((1 + np.count_nonzero(np.abs(null_means) >= abs(observed)))
                    / (permutation_samples + 1))
    sd = float(differences.std(ddof=1))
    return {
        "metric": metric,
        "paired_runs": int(len(differences)),
        "mean_improvement_off_minus_on": observed,
        "sd_paired_difference": sd,
        "ci95_percentile": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
        "paired_permutation_p_value": p_value,
        "cohen_dz": float(observed / sd) if sd > 0 else None,
        "zero_difference_variance": bool(sd == 0),
        "interpretation": "positive favors weather_on when lower metric is better",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="routing_experiment_runs.csv")
    parser.add_argument("--output", default="routing_statistical_report.json")
    parser.add_argument("--metric", default="objective")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=10000)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    report = {"overall": paired_analysis(
        frame, args.metric, args.bootstrap, args.permutations
    ), "by_algorithm": {}}
    for algorithm, group in frame.groupby("algorithm"):
        try:
            report["by_algorithm"][str(algorithm)] = paired_analysis(
                group, args.metric, args.bootstrap, args.permutations
            )
        except ValueError as exc:
            report["by_algorithm"][str(algorithm)] = {"status": "NOT_TESTABLE", "reason": str(exc)}
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
