import joblib
import numpy as np
import random
import pandas as pd
import networkx as nx
from collections import defaultdict
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from builds.visualise import visualize_solution


# ===============================
# LOAD WEATHER ML MODEL
# ===============================
weather_model = joblib.load("weather_delay_model.pkl")

import numpy as np

# ============================================================
# SELECT SCENARIO
# ============================================================
# Available:
#   KASHMIR_SUMMER
#   KASHMIR_WINTER
#   KASHMIR_HEAVY_RAIN
#   SILIGURI_MONSOON
#   SILIGURI_EXTREME_MONSOON
#   AHMEDABAD_SUMMER
# ============================================================

SCENARIO = "KASHMIR_HEAVY_RAIN"

# ============================================================
# WEATHER SCENARIOS
# ============================================================

WEATHER_DATA = {

    # --------------------------------------------------------
    # Kashmir (Pleasant Summer)
    # --------------------------------------------------------
    "KASHMIR_SUMMER": {
        "temp_mean_c": 14.0,
        "temp_max_c": 22.0,
        "temp_min_c": 8.0,
        "precip_mm": 2.0,
        "rain_mm": 2.0,
        "snowfall_cm": 0.0,
        "precip_hours": 1.0,
        "wind_speed_kmh": 11.0,
        "wind_gust_kmh": 24.0,
        "solar_radiation": 25.5,
        "evapotranspiration": 3.8,
        "month": 6,
        "season": 1
    },

    # --------------------------------------------------------
    # Kashmir (Heavy Snowfall)
    # --------------------------------------------------------
    "KASHMIR_WINTER": {
        "temp_mean_c": -6.0,
        "temp_max_c": -1.0,
        "temp_min_c": -12.0,
        "precip_mm": 16.0,
        "rain_mm": 0.0,
        "snowfall_cm": 18.0,
        "precip_hours": 10.0,
        "wind_speed_kmh": 18.0,
        "wind_gust_kmh": 42.0,
        "solar_radiation": 6.5,
        "evapotranspiration": 0.4,
        "month": 1,
        "season": 0
    },

    # --------------------------------------------------------
    # Kashmir (Heavy Rain)
    # --------------------------------------------------------
    "KASHMIR_HEAVY_RAIN": {
        "temp_mean_c": 16.5,
        "temp_max_c": 21.0,
        "temp_min_c": 12.0,
        "precip_mm": 42.0,
        "rain_mm": 42.0,
        "snowfall_cm": 0.0,
        "precip_hours": 15.0,
        "wind_speed_kmh": 20.0,
        "wind_gust_kmh": 46.0,
        "solar_radiation": 8.2,
        "evapotranspiration": 1.2,
        "month": 7,
        "season": 2
    },

    # --------------------------------------------------------
    # Siliguri (Typical Monsoon)
    # --------------------------------------------------------
    "SILIGURI_MONSOON": {
        "temp_mean_c": 28.5,
        "temp_max_c": 33.5,
        "temp_min_c": 25.4,
        "precip_mm": 36.0,
        "rain_mm": 36.0,
        "snowfall_cm": 0.0,
        "precip_hours": 14.0,
        "wind_speed_kmh": 15.0,
        "wind_gust_kmh": 31.0,
        "solar_radiation": 11.5,
        "evapotranspiration": 3.6,
        "month": 7,
        "season": 2
    },

    # --------------------------------------------------------
    # Siliguri (Extreme Monsoon / Flood Conditions)
    # --------------------------------------------------------
    "SILIGURI_EXTREME_MONSOON": {
        "temp_mean_c": 26.0,
        "temp_max_c": 29.0,
        "temp_min_c": 24.0,
        "precip_mm": 120.0,
        "rain_mm": 120.0,
        "snowfall_cm": 0.0,
        "precip_hours": 22.0,
        "wind_speed_kmh": 28.0,
        "wind_gust_kmh": 55.0,
        "solar_radiation": 4.5,
        "evapotranspiration": 1.8,
        "month": 8,
        "season": 2
    },

    # --------------------------------------------------------
    # Ahmedabad (Peak Summer)
    # --------------------------------------------------------
    "AHMEDABAD_SUMMER": {
        "temp_mean_c": 38.0,
        "temp_max_c": 44.0,
        "temp_min_c": 31.0,
        "precip_mm": 0.0,
        "rain_mm": 0.0,
        "snowfall_cm": 0.0,
        "precip_hours": 0.0,
        "wind_speed_kmh": 17.0,
        "wind_gust_kmh": 29.0,
        "solar_radiation": 31.5,
        "evapotranspiration": 8.1,
        "month": 5,
        "season": 1
    }
}

# ============================================================
# SELECTED WEATHER
# ============================================================

current_weather = WEATHER_DATA[SCENARIO]

# ============================================================
# MODEL INPUT
# (Must match training feature order exactly)
# ============================================================

weather_input = np.array([[
    current_weather["temp_mean_c"],
    current_weather["temp_max_c"],
    current_weather["temp_min_c"],
    current_weather["precip_mm"],
    current_weather["rain_mm"],
    current_weather["snowfall_cm"],
    current_weather["precip_hours"],
    current_weather["wind_speed_kmh"],
    current_weather["wind_gust_kmh"],
    current_weather["solar_radiation"],
    current_weather["evapotranspiration"],
    current_weather["month"],
    current_weather["season"]
]])

print(f"Scenario: {SCENARIO}")
print(weather_input)

DELAY_FACTOR = float(weather_model.predict(weather_input)[0])
print(f"🌦️ Weather delay factor used: {DELAY_FACTOR:.3f}")

# GPU is not needed here; this is graph search, not tensor math.


# ===============================
# CONFIG
# ===============================
EDGE_FILE = "data/GIS/Kashmir/Layouts/edges.csv"

MAX_ANT = 100
MAX_ITER = 100

ALPHA = 1.8
BETA = 2.2
RHO = 0.15
Q = 200

CONSTRAINTS = {
    "T_MAX": None,
    "A_MAX": 1
}

import pandas as pd
import pickle

nodes_df = pd.read_csv("data/GIS/Kashmir/Layouts/nodes.csv")

POS = {
    int(row.node_id): (float(row.lon), float(row.lat))
    for _, row in nodes_df.iterrows()
}

with open("data/GIS/Kashmir/Layouts/node_positions.pkl", "wb") as f:
    pickle.dump(POS, f)


print("POS type:", type(POS))
print("Positions:", len(POS))

VISUALIZE_MAX_NODES = 300  # skip plotting if graph is large


# ===============================
# LOAD DATA
# ===============================
edges_df = pd.read_csv(EDGE_FILE).reset_index(drop=True)

for col in ["u", "v"]:
    edges_df[col] = edges_df[col].astype(int)

if "mode" not in edges_df.columns:
    edges_df["mode"] = "road"

edges_df["edge_id"] = edges_df.index

MU = {
    "time": edges_df["travel_time_hr"].mean(),
    "cost": edges_df["cost"].mean(),
    "co2": edges_df["co2_kg"].mean()
}

edges = edges_df.to_dict("records")
tau = np.ones(len(edges), dtype=float)
nodes = sorted(set(edges_df["u"]).union(set(edges_df["v"])))


# ===============================
# BUILD GRAPH
# ===============================
G = nx.DiGraph()

for e in edges:
    u = int(e["u"])
    v = int(e["v"])
    w = float(e["travel_time_hr"]) * DELAY_FACTOR

    G.add_edge(
        u,
        v,
        weight=w,
        distance=float(e["distance_km"]),
        edge_id=int(e["edge_id"])
    )

UG = G.to_undirected()
largest_cc = max(nx.connected_components(UG), key=len)
G = G.subgraph(largest_cc).copy()

print("/nLargest Component")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

valid_nodes = set(G.nodes())
edges_df = edges_df[
    edges_df["u"].isin(valid_nodes) & edges_df["v"].isin(valid_nodes)
].reset_index(drop=True)

edges_df["edge_id"] = edges_df.index
edges = edges_df.to_dict("records")
tau = np.ones(len(edges), dtype=float)

G = nx.DiGraph()
for e in edges:
    G.add_edge(
        int(e["u"]),
        int(e["v"]),
        weight=float(e["travel_time_hr"]) * DELAY_FACTOR,
        distance=float(e["distance_km"]),
        edge_id=int(e["edge_id"])
    )

# ===============================
# AUTO SOURCE / DEST
# ===============================
source_candidates = [n for n in G.nodes() if G.out_degree(n) > 0]



if not source_candidates:
    raise ValueError("No valid source node with outgoing edges.")

SOURCE = random.choice(source_candidates)

# SOURCE = 144

lengths_from_source = nx.single_source_dijkstra_path_length(
    G,
    SOURCE,
    weight="weight"
)

lengths_from_source.pop(SOURCE, None)

if not lengths_from_source:
    raise ValueError("SOURCE has no reachable destination nodes.")


reachable = nx.single_source_dijkstra_path_length(
    G,
    SOURCE,
    weight="weight"
)

reachable.pop(SOURCE, None)

DEST = max(
            reachable,
            key=reachable.get
        )

# DEST = 995

print("SOURCE =", SOURCE)
print("DEST =", DEST)

# ===============================
# SHORTEST PATH + CONSTRAINTS
# ===============================
shortest_time = nx.shortest_path_length(G, SOURCE, DEST, weight="weight")
shortest_path = nx.shortest_path(G, SOURCE, DEST, weight="weight")

MAX_HOPS = len(shortest_path) * 3
print("MAX_HOPS =", MAX_HOPS)
print("Shortest path nodes =", len(shortest_path))
print("Shortest path time =", shortest_time)

CONSTRAINTS["T_MAX"] = round(float(shortest_time * 1.5), 2)
print(f"⏱️ Auto-calculated T_MAX = {CONSTRAINTS['T_MAX']} hr")

dist_to_dest = nx.single_source_dijkstra_path_length(
    G.reverse(copy=False),
    DEST,
    weight="weight"
)

print("SOURCE =", SOURCE)
print("DEST =", DEST)
print("T_MAX =", CONSTRAINTS["T_MAX"])
print("Shortest path hops =", len(shortest_path))
print("Shortest path time =", shortest_time)
print("Has path:", nx.has_path(G, SOURCE, DEST))
print("Nodes reaching DEST:", len(dist_to_dest))
print("Total nodes:", G.number_of_nodes())


# ===============================
# ADJACENCY LIST
# ===============================
adj = defaultdict(list)
for e in edges:
    adj[int(e["u"])].append(int(e["edge_id"]))


# ===============================
# HELPER FUNCTIONS
# ===============================
def normalized_cost(edge):
    t_eff = float(edge["travel_time_hr"]) * DELAY_FACTOR
    c_eff = float(edge["cost"]) * DELAY_FACTOR
    e_eff = float(edge["co2_kg"]) * (1 + 0.3 * (DELAY_FACTOR - 1))
    return (
        t_eff / MU["time"] +
        c_eff / MU["cost"] +
        e_eff / MU["co2"]
    )


def heuristic(edge):
    remaining = dist_to_dest.get(int(edge["v"]), np.inf)
    if not np.isfinite(remaining):
        return 0.0
    return 1.0 / (1.0 + remaining)


def is_feasible(edge, state):
    new_time = state["time"] + float(edge["travel_time_hr"]) * DELAY_FACTOR

    remaining = dist_to_dest.get(int(edge["v"]), np.inf)
    if new_time + remaining > CONSTRAINTS["T_MAX"]:
        return False

    if len(state["path"]) >= MAX_HOPS:
        return False

    if edge["mode"] == "air" and state["air_count"] >= CONSTRAINTS["A_MAX"]:
        return False

    return True


def roulette_select(items, probs):
    total = sum(probs)
    if total <= 0:
        return random.choice(items)

    r = random.random() * total
    upto = 0.0
    for item, p in zip(items, probs):
        upto += p
        if upto >= r:
            return item
    return items[-1]


def route_fitness(route):
    return sum(normalized_cost(edges[eid]) for eid in route)


def route_nodes(route):
    seq = [SOURCE]
    for eid in route:
        seq.append(int(edges[eid]["v"]))
    return seq


def validate_route(route):
    if not route:
        return False

    curr = SOURCE
    visited = {SOURCE}
    total_time = 0.0

    for eid in route:
        e = edges[eid]
        if int(e["u"]) != curr:
            return False
        nxt = int(e["v"])
        if nxt in visited:
            return False
        total_time += float(e["travel_time_hr"]) * DELAY_FACTOR
        if total_time > CONSTRAINTS["T_MAX"]:
            return False
        visited.add(nxt)
        curr = nxt

    return curr == DEST


def route_to_edge_dicts(route):
    return [edges[eid] for eid in route]


def maybe_visualize(
    best_path,
    title,
    metadata_metrics=None
):
    if best_path is None:
        return

    if G.number_of_nodes()/10 > VISUALIZE_MAX_NODES:
        print(f"Skipping visualization ({title}) because graph is large.")
        return

    visualize_solution(
        edges_df,
        route_to_edge_dicts(best_path),
        POS,
        SOURCE,
        DEST
       
    )

# ===============================
# ROUTE GENERATION
# ===============================
def construct_route(guided=True, max_steps=None):
    state = {
        "current": SOURCE,
        "visited": {SOURCE},
        "time": 0.0,
        "air_count": 0,
        "path": []
    }

    if max_steps is None:
        max_steps = len(G.nodes())

    steps = 0

    while state["current"] != DEST and steps < max_steps:
        outgoing = adj.get(state["current"], [])
        feasible = []

        for eid in outgoing:
            edge = edges[eid]
            if is_feasible(edge, state):
                feasible.append(eid)

        if not feasible:
            return None

        if guided:
            probs = []
            for eid in feasible:
                edge = edges[eid]
                eta = heuristic(edge)
                probs.append((tau[eid] ** ALPHA) * (eta ** BETA))
            next_eid = roulette_select(feasible, probs)
        else:
            next_eid = random.choice(feasible)

        edge = edges[next_eid]
        state["path"].append(next_eid)
        state["current"] = int(edge["v"])
        state["visited"].add(int(edge["v"]))
        state["time"] += float(edge["travel_time_hr"]) * DELAY_FACTOR
        if edge["mode"] == "air":
            state["air_count"] += 1

        steps += 1

    if state["current"] != DEST:
        return None

    return state["path"]


# ===============================
# ROUTE DIVERSITY TEST
# ===============================
unique_routes = set()
for _ in range(100):
    r = construct_route(guided=False)
    if r:
        unique_routes.add(tuple(r))
print("/nUnique feasible routes:", len(unique_routes))


# ===============================
# HACO
# ===============================
def run_haco():
    global tau

    best_path = None
    best_fitness = float("inf")

    for iteration in range(MAX_ITER):
        iteration_best_path = None
        iteration_best_fitness = float("inf")
        successful = 0

        for _ in range(MAX_ANT):
            route = construct_route(guided=True)
            if route is None:
                continue

            successful += 1
            fit = route_fitness(route)

            if fit < iteration_best_fitness:
                iteration_best_fitness = fit
                iteration_best_path = list(route)

        tau *= (1 - RHO)

        if iteration_best_path is not None and iteration_best_fitness > 0:
            deposit = Q / iteration_best_fitness
            for eid in iteration_best_path:
                tau[eid] += deposit

            if iteration_best_fitness < best_fitness:
                best_fitness = iteration_best_fitness
                best_path = list(iteration_best_path)

        print(
            f"Iteration {iteration+1}/{MAX_ITER}, "
            f"Best Fitness: {best_fitness:.4f}, "
            f"Valid routes: {successful}/{MAX_ANT}"
        )

    print("/nBEST PATH FOUND (HACO):")
    if best_path is not None:
        for eid in best_path:
            e = edges[eid]
            print(f"{e['u']} -> {e['v']} | {e['mode']}")
        print("Final Fitness:", best_fitness)
        print("HACO hops:", len(best_path))
        print("Shortest hops:", len(shortest_path) - 1)
        print("Ratio:", len(best_path) / (len(shortest_path) - 1))
        maybe_visualize(best_path,
                "HACO"
                
            )
    else:
        print("No feasible path found.")

    return best_path, best_fitness


# ===============================
# GA
# ===============================
def crossover_routes(route1, route2):
    nodes1 = route_nodes(route1)
    nodes2 = route_nodes(route2)

    common = list(set(nodes1[1:-1]).intersection(set(nodes2[1:-1])))
    if not common:
        return list(route1)

    pivot = random.choice(common)
    i = nodes1.index(pivot)
    j = nodes2.index(pivot)

    child = list(route1[:i]) + list(route2[j:])

    if validate_route(child):
        return child

    return list(route1)


def run_ga():
    import time
    start_time = time.time()

    POP_SIZE = 40
    GENERATIONS = MAX_ITER
    CROSSOVER_RATE = 0.8
    MUTATION_RATE = 0.2

    population = []
    attempts = 0
    max_attempts = POP_SIZE * 200

    while len(population) < POP_SIZE and attempts < max_attempts:
        route = construct_route(guided=True)
        if route is not None:
            population.append(route)
        attempts += 1

    if not population:
        raise ValueError("GA could not build any valid initial routes.")

    best_path = None
    best_fitness = float("inf")
    convergence_generation = 0
    fitness_history = []

    for generation in range(GENERATIONS):
        fitnesses = [route_fitness(route) for route in population]
        best_idx = int(np.argmin(fitnesses))

        if fitnesses[best_idx] < best_fitness:
            best_fitness = fitnesses[best_idx]
            best_path = list(population[best_idx])
            convergence_generation = generation

        fitness_history.append(best_fitness)

        print(
            f"Generation {generation+1}/{GENERATIONS}, "
            f"Best Fitness: {best_fitness:.4f}"
        )

        new_population = []

        while len(new_population) < POP_SIZE:
            parent1 = random.choice(population)
            parent2 = random.choice(population)

            if random.random() < CROSSOVER_RATE:
                child = crossover_routes(parent1, parent2)
            else:
                child = list(parent1)

            if random.random() < MUTATION_RATE:
                mutated = construct_route(guided=True)
                if mutated is not None:
                    child = mutated

            if validate_route(child):
                new_population.append(child)
            else:
                repaired = construct_route(guided=True)
                if repaired is not None:
                    new_population.append(repaired)

        population = new_population

    runtime = time.time() - start_time

    total_time = sum(float(edges[eid]["travel_time_hr"]) * DELAY_FACTOR for eid in best_path)
    total_cost = sum(float(edges[eid]["cost"]) for eid in best_path)
    total_co2 = sum(float(edges[eid]["co2_kg"]) for eid in best_path)
    air_edges = sum(1 for eid in best_path if edges[eid]["mode"] == "air")

    vitals = {
        "algorithm": "GA",
        "best_fitness": best_fitness,
        "travel_time_hr": total_time,
        "total_cost": total_cost,
        "total_co2_kg": total_co2,
        "path_edges": len(best_path),
        "path_nodes": len(best_path) + 1,
        "air_edges_used": air_edges,
        "runtime_sec": runtime,
        "generations": GENERATIONS,
        "population_size": POP_SIZE,
        "convergence_generation": convergence_generation,
        "weather_delay_factor": DELAY_FACTOR,
        "t_max": CONSTRAINTS["T_MAX"]
    }

    pd.DataFrame([vitals]).to_csv("ga_vitals.csv", index=False)

    print("/nBEST PATH FOUND (GA):")
    for eid in best_path:
        e = edges[eid]
        print(f"{e['u']} -> {e['v']} | {e['mode']}")
    print(f"/nFinal Fitness: {best_fitness:.4f}")
    maybe_visualize(best_path, "GA")

    return best_path, best_fitness, vitals


if __name__ == "__main__":
    
    run_haco()
    print(f"Source : {SOURCE}\nDestination: {DEST} ")
    # run_ga()



# WB

# SOURCE = 1147
# DEST = 1685
# Weather delay factor used: 1.47

# # k

# # Source : 694
# # Destination: 2227 
#Weather delay factor used: 1.425