import random
import pandas as pd
from collections import defaultdict

# =========================================================
# CONFIGURATION
# =========================================================

EDGE_FILE = "data/cmp_55/edges_55_multiarc.csv"

SOURCE = 0
DEST   = 54

# ---------------------------------------------------------
# Maximum iterations
# ---------------------------------------------------------
# Set to (n - 1), where n is the number of nodes.
# This ensures sufficient learning cycles for pheromone
# stabilization without excessive computational overhead.
MAX_ITER = 54

# ---------------------------------------------------------
# Sensitivity parameter grids
# ---------------------------------------------------------
# ALPHA  : controls influence of pheromone (experience)
# BETA   : controls influence of heuristic (cost awareness)
# RHO    : pheromone evaporation (memory decay)
#
# Ranges are chosen to cover:
# - exploration-dominant regime
# - balanced regime
# - exploitation-dominant regime
#
# These ranges are consistent with classical ACO literature
# and suitable for dense multimodal CMP graphs.
ALPHAS = [0.5, 1.0, 1.5]
BETAS  = [1.0, 2.0, 3.0]
RHOS   = [0.1, 0.3, 0.5]

# Number of ants per iteration
# A moderate value ensures diversity without instability
MAX_ANT = 20

# Pheromone deposit constant
Q = 1.0

# ---------------------------------------------------------
# Problem constraints
# ---------------------------------------------------------
# T_MAX : Maximum allowable travel time (hours)
#         Chosen based on dataset statistics and realistic
#         multimodal convoy duration.
#
# A_MAX : Maximum allowed air segments
#         Models realistic policy / feasibility restrictions.
BASE_CONSTRAINTS = {
    "T_MAX": 3.5,
    "A_MAX": 20
}

OUTPUT_CSV = "haco_sensitivity_results.csv"

# =========================================================
# LOAD DATA
# =========================================================
edges_df_master = pd.read_csv(EDGE_FILE)

# Dataset means used for normalization
# This prevents dominance of any single objective
MU = {
    "time": edges_df_master["travel_time_hr"].mean(),
    "cost": edges_df_master["cost"].mean(),
    "co2":  edges_df_master["co2_kg"].mean()
}

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def normalized_cost(arc):
    """
    Multi-objective normalized cost.
    Ensures fair contribution of time, cost, and CO2
    despite different value scales.
    """
    return (
        arc["travel_time_hr"] / MU["time"] +
        arc["cost"] / MU["cost"] +
        arc["co2_kg"] / MU["co2"]
    )

def heuristic(arc):
    """
    Heuristic desirability.
    Higher beta values increase sensitivity to this term,
    encouraging cost-aware routing decisions.
    """
    return 1.0 / normalized_cost(arc)

def is_feasible(arc, state, constraints):
    """
    Feasibility check ensures:
    - No node revisits (cycle prevention)
    - Travel time does not exceed T_MAX
    - Air usage does not exceed A_MAX
    """
    if arc["v"] in state["visited"]:
        return False
    if state["time"] + arc["travel_time_hr"] > constraints["T_MAX"]:
        return False
    if arc["mode"] == "air" and state["air_count"] >= constraints["A_MAX"]:
        return False
    return True

def roulette_select(arcs, probs):
    """
    Roulette-wheel selection.
    Maintains stochastic exploration while respecting
    pheromone and heuristic influences.
    """
    r = random.random() * sum(probs)
    s = 0.0
    for arc, p in zip(arcs, probs):
        s += p
        if s >= r:
            return arc
    return arcs[-1]

# =========================================================
# HACO CORE FUNCTION
# =========================================================

def run_haco(ALPHA, BETA, RHO, MAX_ANT, constraints, seed=42):
    """
    Runs a single HACO experiment with given parameters.

    ALPHA : pheromone importance
    BETA  : heuristic importance
    RHO   : pheromone evaporation rate

    Returns:
    - best_fitness found
    - success flag (feasible path found or not)
    """
    random.seed(seed)

    # Reset pheromone levels for each experiment
    edges_df = edges_df_master.copy()
    edges_df["tau"] = 1.0

    # Build adjacency list
    adj = defaultdict(list)
    for idx, arc in edges_df.iterrows():
        adj[arc["u"]].append(arc)

    best_fitness = float("inf")
    success = False

    for _ in range(MAX_ITER):

        iteration_best_fitness = float("inf")
        iteration_best_path = None

        for _ in range(MAX_ANT):

            state = {
                "current": SOURCE,
                "visited": set([SOURCE]),
                "time": 0.0,
                "air_count": 0,
                "path": []
            }

            # ---------------- PATH CONSTRUCTION ----------------
            while state["current"] != DEST:

                feasible_arcs = []
                probs = []

                for arc in adj[state["current"]]:
                    if is_feasible(arc, state, constraints):
                        # Core ACO transition rule
                        p = (arc["tau"] ** ALPHA) * (heuristic(arc) ** BETA)
                        feasible_arcs.append(arc)
                        probs.append(p)

                if not feasible_arcs:
                    break

                arc = roulette_select(feasible_arcs, probs)

                state["path"].append(arc)
                state["current"] = arc["v"]
                state["visited"].add(arc["v"])
                state["time"] += arc["travel_time_hr"]
                if arc["mode"] == "air":
                    state["air_count"] += 1

            # ---------------- FITNESS EVALUATION ----------------
            if state["current"] == DEST:
                fitness = sum(normalized_cost(a) for a in state["path"])
                success = True
                if fitness < iteration_best_fitness:
                    iteration_best_fitness = fitness
                    iteration_best_path = state["path"]

        # ---------------- PHEROMONE UPDATE ----------------
        # Evaporation controls memory decay (RHO)
        edges_df["tau"] *= (1 - RHO)

        if iteration_best_path:
            for arc in iteration_best_path:
                edges_df.at[arc.name, "tau"] += Q / iteration_best_fitness
            best_fitness = min(best_fitness, iteration_best_fitness)

    return {
        "best_fitness": best_fitness if success else None,
        "success": success
    }

# =========================================================
# SENSITIVITY ANALYSIS LOOP
# =========================================================

results = []
exp_id = 0

for A in ALPHAS:
    for B in BETAS:
        for R in RHOS:
            exp_id += 1

            output = run_haco(
                ALPHA=A,
                BETA=B,
                RHO=R,
                MAX_ANT=MAX_ANT,
                constraints=BASE_CONSTRAINTS
            )

            results.append({
                "experiment_id": exp_id,
                "ALPHA": A,
                "BETA": B,
                "RHO": R,
                "MAX_ANT": MAX_ANT,
                "T_MAX": BASE_CONSTRAINTS["T_MAX"],
                "A_MAX": BASE_CONSTRAINTS["A_MAX"],
                "best_fitness": output["best_fitness"],
                "success": output["success"]
            })

            print(
                f"[EXP {exp_id}] "
                f"A={A}, B={B}, R={R} | "
                f"Fitness={output['best_fitness']} | "
                f"Success={output['success']}"
            )

# =========================================================
# SAVE RESULTS
# =========================================================

df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)

print("\nSensitivity analysis completed.")
print(f"Results saved to: {OUTPUT_CSV}")
