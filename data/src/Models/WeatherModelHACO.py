import joblib
import numpy as np


# ===============================
# LOAD WEATHER ML MODEL
# ===============================
weather_model = joblib.load("weather_delay_model.pkl")


# ===============================
# CURRENT WEATHER CONDITIONS
# ===============================
current_weather = {
    "precip_mm": 14,   # mm/day
    "temp_c": 3,       # °C
    "cloud_pct": 65,   # %
    "season": 0        # Winter
}

weather_input = np.array([[
    current_weather["precip_mm"],
    current_weather["temp_c"],
    current_weather["cloud_pct"],
    current_weather["season"]
]])

DELAY_FACTOR = weather_model.predict(weather_input)[0]

print(f"🌦️ Weather delay factor used: {DELAY_FACTOR:.3f}")




import random
import pandas as pd
from collections import defaultdict
from visualise import visualize_solution

# ===============================
# CONFIG
# ===============================
EDGE_FILE = "data/cmp_89/edges_89_multiarc.csv"

MAX_ANT  = 20
MAX_ITER = 54 # number of nodes minus one (n-1)

ALPHA = 1.0   # pheromone importanceAMax
BETA  = 2.0   # heuristic importance
RHO   = 0.3   # evaporation rate
Q     = 1.0   # pheromone deposit factor

SOURCE = 0
DEST   = 54

CONSTRAINTS = {
    "T_MAX": 3.5, # 3.5 hours
    "A_MAX": 1
}
# ===============================


# ===============================
# LOAD DATA
# ===============================
edges_df = pd.read_csv(EDGE_FILE)

# Dataset means (scale normalization)
MU = {
    "time": edges_df["travel_time_hr"].mean(),
    "cost": edges_df["cost"].mean(),
    "co2":  edges_df["co2_kg"].mean()
}

# Initialize pheromone
edges_df["tau"] = 1.0


# ===============================
# BUILD ADJACENCY LIST (CRITICAL)
# ===============================
adj = defaultdict(list)
for idx, arc in edges_df.iterrows():
    adj[arc["u"]].append(arc)


# ===============================
# HELPER FUNCTIONS
# ===============================
def normalized_cost(arc):
    t_eff = arc["travel_time_hr"] * DELAY_FACTOR
    c_eff = arc["cost"] * DELAY_FACTOR

    # CO2 less sensitive to weather
    e_eff = arc["co2_kg"] * (1 + 0.3 * (DELAY_FACTOR - 1))

    return (
        t_eff / MU["time"] +
        c_eff / MU["cost"] +
        e_eff / MU["co2"]
    )



def heuristic(arc):
    return 1.0 / normalized_cost(arc)


def is_feasible(arc, state):
    if arc["v"] in state["visited"]:
        return False

    if state["time"] + effective_travel_time(arc, WEATHER_CONFIG) > CONSTRAINTS["T_MAX"]:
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
# HACO MAIN LOOP
# ===============================
best_path = None
best_fitness = float("inf")

for iteration in range(MAX_ITER):

    iteration_best_path = None
    iteration_best_fitness = float("inf")

    for ant in range(MAX_ANT):

        state = {
            "current": SOURCE,
            "visited": set([SOURCE]),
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

            # update state
            state["path"].append(next_arc)
            state["current"] = next_arc["v"]
            state["visited"].add(next_arc["v"])
            state["time"] += effective_travel_time(next_arc, WEATHER_CONFIG)
            if next_arc["mode"] == "air":
                state["air_count"] += 1

        # -------- PATH FITNESS --------
        if state["current"] == DEST:
            fitness = sum(normalized_cost(arc) for arc in state["path"])

            if fitness < iteration_best_fitness:
                iteration_best_fitness = fitness
                iteration_best_path = list(state["path"])

    # -------- PHEROMONE UPDATE --------
    edges_df["tau"] *= (1 - RHO)

    if iteration_best_path is not None:
        for arc in iteration_best_path:
            edges_df.at[arc.name, "tau"] += Q / iteration_best_fitness

        if iteration_best_fitness < best_fitness:
            best_fitness = iteration_best_fitness
            best_path = list(iteration_best_path)

    print(f"Iteration {iteration+1}/{MAX_ITER}, Best Fitness: {best_fitness:.4f}")


# ===============================
# OUTPUT
# ===============================
print("\nBEST PATH FOUND:")
if best_path is not None:
    for arc in best_path:
        print(f"{arc['u']} -> {arc['v']} | {arc['mode']}")
    print("Final Fitness:", best_fitness)
else:
    print("No feasible path found.")

if best_path is not None:
    visualize_solution(edges_df, best_path, SOURCE, DEST)# Weather remains neutral until edge weather fields and calibrated\n# mode-specific impact parameters are supplied.\nWEATHER_CONFIG = WeatherImpactConfig()\n\nimport random
import pandas as pd
from collections import defaultdict
from visualise import visualize_solution

# ===============================
# CONFIG
# ===============================
EDGE_FILE = "data/cmp_89/edges_89_multiarc.csv"

MAX_ANT  = 20
MAX_ITER = 54 # number of nodes minus one (n-1)

ALPHA = 1.0   # pheromone importanceAMax
BETA  = 2.0   # heuristic importance
RHO   = 0.3   # evaporation rate
Q     = 1.0   # pheromone deposit factor

SOURCE = 0
DEST   = 54

CONSTRAINTS = {
    "T_MAX": 3.5, # 3.5 hours
    "A_MAX": 1
}
# ===============================


# ===============================
# LOAD DATA
# ===============================
edges_df = pd.read_csv(EDGE_FILE)

# Dataset means (scale normalization)
MU = {
    "time": edges_df["travel_time_hr"].mean(),
    "cost": edges_df["cost"].mean(),
    "co2":  edges_df["co2_kg"].mean()
}

# Initialize pheromone
edges_df["tau"] = 1.0


# ===============================
# BUILD ADJACENCY LIST (CRITICAL)
# ===============================
adj = defaultdict(list)
for idx, arc in edges_df.iterrows():
    adj[arc["u"]].append(arc)


# ===============================
# HELPER FUNCTIONS
# ===============================
def normalized_cost(arc):
    t_eff = arc["travel_time_hr"] * DELAY_FACTOR
    c_eff = arc["cost"] * DELAY_FACTOR

    # CO2 less sensitive to weather
    e_eff = arc["co2_kg"] * (1 + 0.3 * (DELAY_FACTOR - 1))

    return (
        t_eff / MU["time"] +
        c_eff / MU["cost"] +
        e_eff / MU["co2"]
    )



def heuristic(arc):
    return 1.0 / normalized_cost(arc)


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
# HACO MAIN LOOP
# ===============================
best_path = None
best_fitness = float("inf")

for iteration in range(MAX_ITER):

    iteration_best_path = None
    iteration_best_fitness = float("inf")

    for ant in range(MAX_ANT):

        state = {
            "current": SOURCE,
            "visited": set([SOURCE]),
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

            # update state
            state["path"].append(next_arc)
            state["current"] = next_arc["v"]
            state["visited"].add(next_arc["v"])
            state["time"] += next_arc["travel_time_hr"] * DELAY_FACTOR  # Apply weather delay
            if next_arc["mode"] == "air":
                state["air_count"] += 1

        # -------- PATH FITNESS --------
        if state["current"] == DEST:
            fitness = sum(normalized_cost(arc) for arc in state["path"])

            if fitness < iteration_best_fitness:
                iteration_best_fitness = fitness
                iteration_best_path = list(state["path"])

    # -------- PHEROMONE UPDATE --------
    edges_df["tau"] *= (1 - RHO)

    if iteration_best_path is not None:
        for arc in iteration_best_path:
            edges_df.at[arc.name, "tau"] += Q / iteration_best_fitness

        if iteration_best_fitness < best_fitness:
            best_fitness = iteration_best_fitness
            best_path = list(iteration_best_path)

    print(f"Iteration {iteration+1}/{MAX_ITER}, Best Fitness: {best_fitness:.4f}")


# ===============================
# OUTPUT
# ===============================
print("\nBEST PATH FOUND:")
if best_path is not None:
    for arc in best_path:
        print(f"{arc['u']} -> {arc['v']} | {arc['mode']}")
    print("Final Fitness:", best_fitness)
else:
    print("No feasible path found.")

if best_path is not None:
    visualize_solution(edges_df, best_path, SOURCE, DEST)
