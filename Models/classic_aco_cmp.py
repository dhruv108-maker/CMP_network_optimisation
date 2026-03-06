import numpy as np
import pandas as pd
import random
from collections import defaultdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from builds.visualise import visualize_solution


# ===============================
# CONFIG
# ===============================
EDGE_FILE = "data/cmp_89/edges_89_multiarc.csv"

SOURCE = 0
DEST   = 86

MAX_ANT  = 20
MAX_ITER = 54

ALPHA = 1.0   # pheromone importance
BETA  = 2.0   # heuristic importance
RHO   = 0.3   # evaporation rate
Q     = 1.0   # pheromone deposit

CONSTRAINTS = {
    "T_MAX": 6.0,   # fixed time limit (static)
    "A_MAX": 1      # max air edges
}


# ===============================
# LOAD DATA
# ===============================
edges_df = pd.read_csv(EDGE_FILE)
edges_df["tau"] = 1.0

adj = defaultdict(list)
for idx, arc in edges_df.iterrows():
    adj[arc["u"]].append(arc)


# ===============================
# HELPER FUNCTIONS
# ===============================
def heuristic(arc):
    # classical ACO: inverse of travel time
    return 1.0 / arc["travel_time_hr"]


def is_feasible(arc, state):
    if arc["v"] in state["visited"]:
        return False

    if state["time"] + arc["travel_time_hr"] > CONSTRAINTS["T_MAX"]:
        return False

    if arc["mode"] == "air" and state["air_count"] >= CONSTRAINTS["A_MAX"]:
        return False

    return True


def roulette_select(arcs, probs):
    total = sum(probs)
    r = random.random() * total
    upto = 0.0
    for arc, p in zip(arcs, probs):
        upto += p
        if upto >= r:
            return arc
    return arcs[-1]


# ===============================
# CLASSICAL ACO MAIN LOOP
# ===============================
best_path = None
best_time = float("inf")

for iteration in range(MAX_ITER):

    iteration_best_path = None
    iteration_best_time = float("inf")

    for ant in range(MAX_ANT):

        state = {
            "current": SOURCE,
            "visited": {SOURCE},
            "time": 0.0,
            "air_count": 0,
            "path": []
        }

        # -------- PATH CONSTRUCTION --------
        while state["current"] != DEST:

            outgoing = adj[state["current"]]
            feasible_arcs = []
            probs = []

            for arc in outgoing:
                if is_feasible(arc, state):
                    eta = heuristic(arc)
                    p = (arc["tau"] ** ALPHA) * (eta ** BETA)
                    feasible_arcs.append(arc)
                    probs.append(p)

            if not feasible_arcs:
                break  # dead end

            next_arc = roulette_select(feasible_arcs, probs)

            state["path"].append(next_arc)
            state["current"] = next_arc["v"]
            state["visited"].add(next_arc["v"])
            state["time"] += next_arc["travel_time_hr"]

            if next_arc["mode"] == "air":
                state["air_count"] += 1

        # -------- EVALUATION --------
        if state["current"] == DEST:
            if state["time"] < iteration_best_time:
                iteration_best_time = state["time"]
                iteration_best_path = list(state["path"])

    # -------- PHEROMONE UPDATE --------
    edges_df["tau"] *= (1 - RHO)

    if iteration_best_path is not None:
        for arc in iteration_best_path:
            edges_df.at[arc.name, "tau"] += Q / iteration_best_time

        if iteration_best_time < best_time:
            best_time = iteration_best_time
            best_path = list(iteration_best_path)

    print(f"Iteration {iteration+1}/{MAX_ITER}, Best Time: {best_time:.3f} hrs")


# ===============================
# OUTPUT
# ===============================
print("\nBEST PATH FOUND (CLASSICAL ACO):")

if best_path is not None:
    for arc in best_path:
        print(f"{arc['u']} -> {arc['v']} | {arc['mode']} | {arc['travel_time_hr']} hr")
    print("Total Travel Time:", best_time)
    visualize_solution(edges_df, best_path, SOURCE, DEST)
else:
    print("No feasible path found.")
