import pandas as pd
import numpy as np
import random

# ---------------- CONFIG ----------------
EDGE_FILE = "data/cmp_55_demo/edges_55_multiarc.csv"

START_NODE = 0
END_NODE = 30

N_ANTS = 20
N_ITER = 50

ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.5
Q = 1.0

# Multi-objective weights
W_TIME = 0.6
W_COST = 0.25
W_CO2  = 0.15

# Mode penalties (CMP realism)
MODE_PENALTY = {
    "road": 1.0,
    "rail": 1.2,
    "air": 2.0
}
# ---------------------------------------

# Load graph
edges = pd.read_csv(EDGE_FILE)

# Build adjacency list (arc-level)
adj = {}
for idx, row in edges.iterrows():
    arc = {
        "to": int(row["v"]),
        "time": float(row["travel_time_hr"]),
        "cost": float(row["cost"]),
        "co2": float(row["co2_kg"]),
        "mode": row["mode"],   # KEEP STRING
        "index": idx
    }
    adj.setdefault(int(row["u"]), []).append(arc)

# Initialize pheromone (one per arc)
pheromone = np.ones(len(edges))


def choose_arc(node):
    """Probabilistic arc selection"""
    arcs = adj.get(node, [])
    if not arcs:
        return None

    probs = []
    for arc in arcs:
        tau = pheromone[arc["index"]] ** ALPHA
        eta = (1.0 / (arc["time"] * MODE_PENALTY[arc["mode"]])) ** BETA
        probs.append(tau * eta)

    probs = np.array(probs)
    probs /= probs.sum()

    return arcs[np.random.choice(len(arcs), p=probs)]


def construct_solution():
    path = []
    visited = set()
    node = START_NODE

    total_time = 0.0
    total_cost = 0.0
    total_co2  = 0.0
    air_count = 0

    while node != END_NODE:
        if node in visited:
            return None, np.inf  # loop detected
        visited.add(node)

        arc = choose_arc(node)
        if arc is None:
            return None, np.inf

        # Simple CMP feasibility rule
        if arc["mode"] == "air":
            air_count += 1
            if air_count > 1:
                return None, np.inf

        path.append((node, arc["to"], arc["index"]))

        total_time += arc["time"]
        total_cost += arc["cost"]
        total_co2  += arc["co2"]

        node = arc["to"]

    # Multi-objective fitness
    fitness = (
        W_TIME * total_time +
        W_COST * total_cost +
        W_CO2  * total_co2
    )

    return path, fitness


best_global = (None, np.inf)

# ---------------- ACO LOOP ----------------
for it in range(N_ITER):
    solutions = []

    for _ in range(N_ANTS):
        sol, fit = construct_solution()
        if sol:
            solutions.append((sol, fit))
            if fit < best_global[1]:
                best_global = (sol, fit)

    # Evaporation
    pheromone *= (1 - EVAPORATION)

    # Elite pheromone update (top 5)
    solutions.sort(key=lambda x: x[1])
    elite = solutions[:5]

    for sol, fit in elite:
        deposit = Q / fit
        for (_, _, arc_idx) in sol:
            pheromone[arc_idx] += deposit

    print(f"Iteration {it+1}, Best fitness so far: {best_global[1]:.4f}")

# ---------------- RESULT ----------------
print("\nBest path found:")
print(best_global[0])
print("Best fitness:", best_global[1])
