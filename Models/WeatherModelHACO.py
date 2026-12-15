"""Weather-aware HACO with a neutral-by-default, edge-level delay model.

Weather changes travel time only. Cost and emissions remain baseline values
until separate fuel/idling/emissions models are independently justified.
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from builds.visualise import visualize_solution
from weather_impact import WeatherImpactConfig, effective_travel_time

# No weather penalty is activated until edge weather fields and calibrated,
# mode-specific parameters are supplied. This keeps baseline runs reproducible.
WEATHER_CONFIG = WeatherImpactConfig()

EDGE_FILE = "data/cmp_89/edges_89_multiarc.csv"
SOURCE, DEST = 0, 86
MAX_ANT, MAX_ITER = 20, 54
ALPHA, BETA, RHO, Q = 1.0, 2.0, 0.3, 1.0
A_MAX = 1

edges_df = pd.read_csv(EDGE_FILE)
required = {"u", "v", "mode", "travel_time_hr", "cost", "co2_kg"}
missing = required - set(edges_df.columns)
if missing:
    raise ValueError(f"Edge file missing columns: {sorted(missing)}")
if edges_df.empty:
    raise ValueError("Edge file contains no edges.")
for col in ("travel_time_hr", "cost", "co2_kg"):
    if (pd.to_numeric(edges_df[col], errors="coerce") < 0).any():
        raise ValueError(f"{col} must contain non-negative numeric values.")

MU = {
    "time": max(float(edges_df["travel_time_hr"].mean()), 1e-12),
    "cost": max(float(edges_df["cost"].mean()), 1e-12),
    "co2": max(float(edges_df["co2_kg"].mean()), 1e-12),
}
N_NODES = pd.unique(edges_df[["u", "v"]].to_numpy().ravel()).size
AVG_EDGE_TIME = float(edges_df["travel_time_hr"].mean())
T_MAX = AVG_EDGE_TIME * max(np.log2(max(N_NODES, 2)), 1.0) * 1.20
if T_MAX <= 0:
    raise ValueError("T_MAX must be positive.")

edges_df["tau"] = 1.0
adj = defaultdict(list)
for _, arc in edges_df.iterrows():
    adj[arc["u"]].append(arc)


def normalized_cost(arc):
    # Weather affects travel time only; no unsupported cost/CO2 multiplier.
    t_eff = effective_travel_time(arc, WEATHER_CONFIG)
    return (t_eff / MU["time"]
            + float(arc["cost"]) / MU["cost"]
            + float(arc["co2_kg"]) / MU["co2"])


def heuristic(arc):
    return 1.0 / max(normalized_cost(arc), 1e-12)


def is_feasible(arc, state):
    if arc["v"] in state["visited"]:
        return False
    # Same effective-time function is used for feasibility and accumulation.
    if state["time"] + effective_travel_time(arc, WEATHER_CONFIG) > T_MAX:
        return False
    if str(arc["mode"]).lower() == "air" and state["air_count"] >= A_MAX:
        return False
    return True


def roulette_select(arcs, probs):
    total = sum(probs)
    if not np.isfinite(total) or total <= 0:
        return random.choice(arcs)
    threshold, cumulative = random.random() * total, 0.0
    for arc, probability in zip(arcs, probs):
        cumulative += probability
        if cumulative >= threshold:
            return arc
    return arcs[-1]


best_path, best_fitness = None, float("inf")
for iteration in range(MAX_ITER):
    iteration_best_path, iteration_best_fitness = None, float("inf")
    for _ in range(MAX_ANT):
        state = {"current": SOURCE, "visited": {SOURCE}, "time": 0.0,
                 "air_count": 0, "path": []}
        while state["current"] != DEST:
            feasible = [arc for arc in adj[state["current"]]
                        if is_feasible(arc, state)]
            if not feasible:
                break
            probabilities = [(float(arc["tau"]) ** ALPHA)
                             * (heuristic(arc) ** BETA) for arc in feasible]
            chosen = roulette_select(feasible, probabilities)
            state["path"].append(chosen)
            state["current"] = chosen["v"]
            state["visited"].add(chosen["v"])
            state["time"] += effective_travel_time(chosen, WEATHER_CONFIG)
            if str(chosen["mode"]).lower() == "air":
                state["air_count"] += 1
        if state["current"] == DEST:
            fitness = sum(normalized_cost(arc) for arc in state["path"])
            if fitness < iteration_best_fitness:
                iteration_best_fitness = fitness
                iteration_best_path = list(state["path"])

    edges_df["tau"] *= (1.0 - RHO)
    if iteration_best_path is not None:
        for arc in iteration_best_path:
            edges_df.at[arc.name, "tau"] += Q / max(iteration_best_fitness, 1e-12)
        if iteration_best_fitness < best_fitness:
            best_fitness, best_path = iteration_best_fitness, list(iteration_best_path)
    print(f"Iteration {iteration + 1}/{MAX_ITER}, Best Fitness: {best_fitness:.4f}")

print("\nBEST PATH FOUND:")
if best_path is None:
    print("No feasible path found.")
else:
    for arc in best_path:
        print(f"{arc['u']} -> {arc['v']} | {arc['mode']} | "
              f"effective_time={effective_travel_time(arc, WEATHER_CONFIG):.4f} h")
    print("Final Fitness:", best_fitness)
    visualize_solution(edges_df, best_path, SOURCE, DEST)
