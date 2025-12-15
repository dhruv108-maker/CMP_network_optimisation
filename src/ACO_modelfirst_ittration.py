import pandas as pd
import numpy as np
import random

# ---------------- CONFIG ----------------
EDGE_FILE = "data/cmp_55_demo/edges_55_multiarc.csv"
START_NODE = 0
END_NODE = 53
N_ANTS = 20
N_ITER = 50
ALPHA = 1.0
BETA = 2.0
EVAPORATION = 0.5
Q = 1.0
# ---------------------------------------

# Load graph
edges = pd.read_csv(EDGE_FILE)

# Build adjacency list (arc-level)
adj = {}
for _, row in edges.iterrows():
    arc = {
        "to": int(row["v"]),
        "time": float(row["travel_time_hr"]),
        "key": int(row["key"]),
        "index": _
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
        eta = (1.0 / arc["time"]) ** BETA
        probs.append(tau * eta)

    probs = np.array(probs)
    probs /= probs.sum()

    return arcs[np.random.choice(len(arcs), p=probs)]


def construct_solution():
    path = []
    visited = set()
    node = START_NODE
    total_time = 0.0

    while node != END_NODE:
        if node in visited:
            return None, np.inf  # loop
        visited.add(node)

        arc = choose_arc(node)
        if arc is None:
            return None, np.inf

        path.append((node, arc["to"], arc["index"]))
        total_time += arc["time"]
        node = arc["to"]

    return path, total_time


best_global = (None, np.inf)

# ---------------- ACO LOOP ----------------
for it in range(N_ITER):
    solutions = []

    for _ in range(N_ANTS):
        sol, cost = construct_solution()
        if sol:
            solutions.append((sol, cost))
            if cost < best_global[1]:
                best_global = (sol, cost)

    # Evaporation
    pheromone *= (1 - EVAPORATION)

    # Deposit pheromone
    for sol, cost in solutions:
        deposit = Q / cost
        for (_, _, arc_idx) in sol:
            pheromone[arc_idx] += deposit

    print(f"Iteration {it+1}, Best time so far: {best_global[1]:.4f}")

# ---------------- RESULT ----------------
print("\nBest path found:")
print(best_global[0])
print("Total travel time:", best_global[1])
