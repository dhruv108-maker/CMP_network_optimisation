import joblib
import numpy as np

import random
import pandas as pd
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

print(f"🌦️  Weather delay factor used: {DELAY_FACTOR:.3f}")


# ===============================
# CONFIG
# ===============================
EDGE_FILE = "data/cmp_89/edges_89_multiarc.csv"

MAX_ANT  = 55
MAX_ITER = 88 # number of nodes minus one (n-1)

ALPHA = 1.9 # 1.0   # pheromone importanceAMax
BETA  = 2.5 # 2.0   # heuristic importance
RHO   = 0.3   # evaporation rate
Q     = 1.0   # pheromone deposit factor

SOURCE = 0
DEST   = 86

CONSTRAINTS = {
    "T_MAX": 0, # 5.5 hours
    "A_MAX": 1
}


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


# ===============================
# AUTO COMPUTE T_MAX (ROBUST)
# ===============================

BASE_PERCENTILE = 0.85     # stable choice
SAFETY_MARGIN = 0.15       # 15% buffer

# ===============================
# AUTO COMPUTE T_MAX (PATH-AWARE)
# ===============================
# ===============================
# AUTO COMPUTE T_MAX (BOUNDED & STABLE)
# ===============================

AVG_EDGE_TIME = edges_df["travel_time_hr"].mean()

N_NODES = edges_df[["u", "v"]].stack().nunique()
EXPECTED_HOPS = np.log2(N_NODES)   # ✅ bounded hop estimate

SAFETY_MARGIN = 0.20  # 20%

T_MAX = (
    AVG_EDGE_TIME
    * EXPECTED_HOPS
    * DELAY_FACTOR
    * (1 + SAFETY_MARGIN)
)

CONSTRAINTS["T_MAX"] = round(float(T_MAX), 2)


print(f"⏱️ Auto-calculated PATH-aware T_MAX = {CONSTRAINTS['T_MAX']} hours")

# Initialize pheromone
edges_df["tau"] = 1.0


# ===============================
# BUILD ADJACENCY LIST (CRITICAL)
# ===============================
adj = defaultdict(list)
for idx, arc in edges_df.iterrows():
    adj[arc["u"]].append(arc)





def build_result(
    algorithm,
    route,
    best_fitness,
    runtime,
    convergence_iter
):

    return {

        "algorithm": algorithm,

        "best_fitness": best_fitness,

        "travel_time_hr":
            sum(
                a["travel_time_hr"] *
                DELAY_FACTOR
                for a in route
            ),

        "total_cost":
            sum(
                a["cost"]
                for a in route
            ),

        "total_co2_kg":
            sum(
                a["co2_kg"]
                for a in route
            ),

        "path_edges":
            len(route),

        "path_nodes":
            len(route) + 1,

        "air_edges":
            sum(
                1
                for a in route
                if a["mode"] == "air"
            ),

        "runtime_sec":
            runtime,

        "convergence_iteration":
            convergence_iter,

        "weather_delay_factor":
            DELAY_FACTOR,

        "t_max":
            CONSTRAINTS["T_MAX"]
    }



def generate_route():

    state = {
        "current": SOURCE,
        "visited": {SOURCE},
        "time": 0.0,
        "air_count": 0,
        "path": []
    }

    while state["current"] != DEST:

        feasible = [
            arc
            for arc in adj[state["current"]]
            if is_feasible(arc, state)
        ]

        if not feasible:
            return None

        arc = random.choice(feasible)

        state["path"].append(arc)

        state["current"] = arc["v"]
        state["visited"].add(arc["v"])

        state["time"] += (
            arc["travel_time_hr"]
            * DELAY_FACTOR
        )

        if arc["mode"] == "air":
            state["air_count"] += 1

    return state["path"]


def fitness(route):

    return sum(
        normalized_cost(arc)
        for arc in route
    )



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

    if state["time"] + arc["travel_time_hr"] * DELAY_FACTOR > CONSTRAINTS["T_MAX"]:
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







def run_haco():

    import time

    start_time = time.time()

    # fresh pheromone for HACO
    edges_df["tau"] = 1.0

    best_path = None
    best_fitness = float("inf")

    convergence_iteration = 0

    for iteration in range(MAX_ITER):

        iteration_best_path = None
        iteration_best_fitness = float("inf")

        for ant in range(MAX_ANT):

            state = {

                "current": SOURCE,

                "visited": {SOURCE},

                "time": 0.0,

                "air_count": 0,

                "path": []

            }

            while state["current"] != DEST:

                outgoing = adj[state["current"]]

                feasible_arcs = []
                probs = []

                for arc in outgoing:

                    if is_feasible(arc, state):

                        eta = heuristic(arc)

                        prob = (

                            (arc["tau"] ** ALPHA)

                            *

                            (eta ** BETA)

                        )

                        feasible_arcs.append(arc)

                        probs.append(prob)

                if not feasible_arcs:
                    break

                next_arc = roulette_select(
                    feasible_arcs,
                    probs
                )

                state["path"].append(
                    next_arc
                )

                state["current"] = (
                    next_arc["v"]
                )

                state["visited"].add(
                    next_arc["v"]
                )

                state["time"] += (

                    next_arc["travel_time_hr"]

                    *

                    DELAY_FACTOR

                )

                if next_arc["mode"] == "air":

                    state["air_count"] += 1

            # evaluate solution
            if state["current"] == DEST:

                route_score = sum(

                    normalized_cost(arc)

                    for arc in state["path"]

                )

                if route_score < iteration_best_fitness:

                    iteration_best_fitness = (
                        route_score
                    )

                    iteration_best_path = list(
                        state["path"]
                    )

        # pheromone evaporation
        edges_df["tau"] *= (
            1 - RHO
        )

        # pheromone reinforcement
        if iteration_best_path is not None:

            for arc in iteration_best_path:

                edges_df.at[
                    arc.name,
                    "tau"
                ] += (

                    Q/iteration_best_fitness

                )

            if (

                iteration_best_fitness

                <

                best_fitness

            ):

                best_fitness = (
                    iteration_best_fitness
                )

                best_path = list(
                    iteration_best_path
                )

                convergence_iteration = (
                    iteration
                )

        print(

            f"HACO Iteration "

            f"{iteration+1}/{MAX_ITER} | "

            f"Best Fitness = "

            f"{best_fitness:.4f}"

        )

    runtime = (

        time.time()

        - start_time

    )

    return build_result(

        algorithm="HACO",

        route=best_path,

        best_fitness=best_fitness,

        runtime=runtime,

        convergence_iter=
            convergence_iteration

    )



















    
def run_ga():

    import time

    start_time = time.time()

    POP_SIZE = 50
    GENERATIONS = MAX_ITER

    CROSSOVER_RATE = 0.8
    MUTATION_RATE = 0.2

    # ==================================
    # ROUTE GENERATOR
    # ==================================
    def generate_route():

        state = {
            "current": SOURCE,
            "visited": {SOURCE},
            "time": 0.0,
            "air_count": 0,
            "path": []
        }

        while state["current"] != DEST:

            feasible = []

            for arc in adj[state["current"]]:
                if is_feasible(arc, state):
                    feasible.append(arc)

            if not feasible:
                return None

            arc = random.choice(feasible)

            state["path"].append(arc)

            state["current"] = arc["v"]
            state["visited"].add(arc["v"])

            state["time"] += (
                arc["travel_time_hr"]
                * DELAY_FACTOR
            )

            if arc["mode"] == "air":
                state["air_count"] += 1

        return state["path"]

    # ==================================
    # FITNESS
    # ==================================
    def fitness(route):

        return sum(
            normalized_cost(arc)
            for arc in route
        )

    # ==================================
    # INITIAL POPULATION
    # ==================================
    population = []

    while len(population) < POP_SIZE:

        route = generate_route()

        if route is not None:
            population.append(route)

    best_path = None
    best_fitness = float("inf")

    convergence_generation = 0

    fitness_history = []

    # ==================================
    # MAIN LOOP
    # ==================================
    for generation in range(GENERATIONS):

        fitnesses = [
            fitness(route)
            for route in population
        ]

        generation_best_idx = np.argmin(fitnesses)

        if fitnesses[generation_best_idx] < best_fitness:

            best_fitness = fitnesses[generation_best_idx]

            best_path = list(
                population[generation_best_idx]
            )

            convergence_generation = generation

        fitness_history.append(best_fitness)

        print(
            f"Generation {generation+1}/{GENERATIONS}, "
            f"Best Fitness: {best_fitness:.4f}"
        )

        # ==========================
        # NEXT GENERATION
        # ==========================
        new_population = []

        while len(new_population) < POP_SIZE:

            parent1 = random.choice(population)
            parent2 = random.choice(population)

            # crossover
            if random.random() < CROSSOVER_RATE:

                child = (
                    parent1[:len(parent1)//2]
                    +
                    parent2[len(parent2)//2:]
                )

            else:
                child = list(parent1)

            # mutation
            if random.random() < MUTATION_RATE:

                route = generate_route()

                if route is not None:
                    child = route

            new_population.append(child)

        population = new_population

    runtime = time.time() - start_time

    # ==================================
    # VITALS
    # ==================================
    total_time = sum(
        arc["travel_time_hr"] * DELAY_FACTOR
        for arc in best_path
    )

    total_cost = sum(
        arc["cost"]
        for arc in best_path
    )

    total_co2 = sum(
        arc["co2_kg"]
        for arc in best_path
    )

    air_edges = sum(
        1
        for arc in best_path
        if arc["mode"] == "air"
    )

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

        "convergence_generation":
            convergence_generation,

        "weather_delay_factor":
            DELAY_FACTOR,

        "t_max":
            CONSTRAINTS["T_MAX"]
    }

    return build_result(
        "GA",
        best_path,
        best_fitness,
        runtime,
        convergence_generation
    )

    print("\nBEST PATH FOUND (GA):")

    for arc in best_path:
        print(
            f"{arc['u']} -> {arc['v']} | "
            f"{arc['mode']}"
        )

    print(
        f"\nFinal Fitness: "
        f"{best_fitness:.4f}"
    )

    visualize_solution(
        edges_df,
        best_path,
        SOURCE,
        DEST
    )

    return best_path, best_fitness, vitals











def run_pso():

    import time

    start_time = time.time()

    NUM_PARTICLES = 50
    MAX_PSO_ITER = MAX_ITER

    W = 0.4
    C1 = 0.4
    C2 = 0.2

    # ==================================
    # ROUTE GENERATOR
    # ==================================
    def generate_route():

        state = {
            "current": SOURCE,
            "visited": {SOURCE},
            "time": 0.0,
            "air_count": 0,
            "path": []
        }

        while state["current"] != DEST:

            feasible = []

            for arc in adj[state["current"]]:
                if is_feasible(arc, state):
                    feasible.append(arc)

            if not feasible:
                return None

            arc = random.choice(feasible)

            state["path"].append(arc)

            state["current"] = arc["v"]
            state["visited"].add(arc["v"])

            state["time"] += (
                arc["travel_time_hr"]
                * DELAY_FACTOR
            )

            if arc["mode"] == "air":
                state["air_count"] += 1

        return state["path"]

    # ==================================
    # FITNESS
    # ==================================
    def fitness(route):

        return sum(
            normalized_cost(arc)
            for arc in route
        )

    # ==================================
    # INITIALIZE PARTICLES
    # ==================================
    particles = []

    while len(particles) < NUM_PARTICLES:

        route = generate_route()

        if route is not None:

            particles.append({

                "route": route,

                "pbest_route": list(route),

                "pbest_fitness":
                    fitness(route)

            })

    # ==================================
    # INITIAL GLOBAL BEST
    # ==================================
    gbest_route = None
    gbest_fitness = float("inf")

    for particle in particles:

        if particle["pbest_fitness"] < gbest_fitness:

            gbest_fitness = (
                particle["pbest_fitness"]
            )

            gbest_route = list(
                particle["pbest_route"]
            )

    convergence_iteration = 0

    fitness_history = []

    # ==================================
    # MAIN LOOP
    # ==================================
    for iteration in range(MAX_PSO_ITER):

        for particle in particles:

            r = random.random()

            # -----------------------
            # FOLLOW PERSONAL BEST
            # -----------------------
            if r < W:

                candidate = list(
                    particle["pbest_route"]
                )

            # -----------------------
            # FOLLOW GLOBAL BEST
            # -----------------------
            elif r < W + C1:

                candidate = list(
                    gbest_route
                )

            # -----------------------
            # EXPLORE
            # -----------------------
            else:

                candidate = generate_route()

                if candidate is None:
                    continue

            candidate_fitness = (
                fitness(candidate)
            )

            particle["route"] = candidate

            # update pbest
            if candidate_fitness < (
                particle["pbest_fitness"]
            ):

                particle["pbest_fitness"] = (
                    candidate_fitness
                )

                particle["pbest_route"] = (
                    list(candidate)
                )

            # update gbest
            if candidate_fitness < gbest_fitness:

                gbest_fitness = (
                    candidate_fitness
                )

                gbest_route = (
                    list(candidate)
                )

                convergence_iteration = (
                    iteration
                )

        fitness_history.append(
            gbest_fitness
        )

        print(
            f"Iteration "
            f"{iteration+1}/{MAX_PSO_ITER}, "
            f"Best Fitness: "
            f"{gbest_fitness:.4f}"
        )

    runtime = (
        time.time() - start_time
    )

    # ==================================
    # VITALS
    # ==================================
    total_time = sum(
        arc["travel_time_hr"]
        * DELAY_FACTOR
        for arc in gbest_route
    )

    total_cost = sum(
        arc["cost"]
        for arc in gbest_route
    )

    total_co2 = sum(
        arc["co2_kg"]
        for arc in gbest_route
    )

    air_edges = sum(
        1
        for arc in gbest_route
        if arc["mode"] == "air"
    )

    vitals = {

        "algorithm": "PSO",

        "best_fitness":
            gbest_fitness,

        "travel_time_hr":
            total_time,

        "total_cost":
            total_cost,

        "total_co2_kg":
            total_co2,

        "path_edges":
            len(gbest_route),

        "path_nodes":
            len(gbest_route) + 1,

        "air_edges_used":
            air_edges,

        "runtime_sec":
            runtime,

        "particles":
            NUM_PARTICLES,

        "iterations":
            MAX_PSO_ITER,

        "convergence_iteration":
            convergence_iteration,

        "weather_delay_factor":
            DELAY_FACTOR,

        "t_max":
            CONSTRAINTS["T_MAX"]
    }

    return build_result(
        "PSO",
        gbest_route,
        gbest_fitness,
        runtime,
        convergence_iteration
    )

    print(
        "\nBEST PATH FOUND (PSO):"
    )

    for arc in gbest_route:

        print(
            f"{arc['u']} -> "
            f"{arc['v']} | "
            f"{arc['mode']}"
        )

    print(
        f"\nFinal Fitness: "
        f"{gbest_fitness:.4f}"
    )

    visualize_solution(
        edges_df,
        gbest_route,
        SOURCE,
        DEST
    )

    return (
        gbest_route,
        gbest_fitness,
        vitals
    )



def route_fitness(route):

    return sum(
        normalized_cost(arc)
        for arc in route
    )

def run_gwo():

    import time

    start_time = time.time()

    NUM_WOLVES = 50

    # ==========================
    # INITIAL POPULATION
    # ==========================
    wolves = []

    while len(wolves) < NUM_WOLVES:

        route = generate_route()

        if route is not None:
            wolves.append(route)

    best_route = None
    best_fitness = float("inf")

    convergence_iteration = 0

    # ==========================
    # MAIN LOOP
    # ==========================
    for iteration in range(MAX_ITER):

        # rank wolves
        wolves.sort(
            key=route_fitness
        )

        alpha = wolves[0]
        beta  = wolves[1]
        delta = wolves[2]

        alpha_fitness = route_fitness(alpha)

        # update global best
        if alpha_fitness < best_fitness:

            best_fitness = alpha_fitness

            best_route = list(alpha)

            convergence_iteration = iteration

        # ======================
        # CREATE NEXT PACK
        # ======================
        new_wolves = [

            list(alpha),

            list(beta),

            list(delta)

        ]

        while len(new_wolves) < NUM_WOLVES:

            r = random.random()

            # follow alpha
            if r < 0.50:

                candidate = list(alpha)

            # follow beta
            elif r < 0.75:

                candidate = list(beta)

            # follow delta
            elif r < 0.90:

                candidate = list(delta)

            # exploration
            else:

                candidate = generate_route()

            if candidate is not None:

                new_wolves.append(
                    candidate
                )

        wolves = new_wolves

        print(
            f"GWO Iteration "
            f"{iteration+1}/{MAX_ITER} | "
            f"Best Fitness = "
            f"{best_fitness:.4f}"
        )

    runtime = (
        time.time()
        - start_time
    )

    print(
        f"\nGWO Complete | "
        f"Best Fitness = "
        f"{best_fitness:.4f}"
    )

    return build_result(

        algorithm="GWO",

        route=best_route,

        best_fitness=best_fitness,

        runtime=runtime,

        convergence_iter=
            convergence_iteration
    )



def run_benchmark():

    results = []

    NUM_RUNS = 50

    for run in range(NUM_RUNS):

        print(
            f"\n========== BENCHMARK RUN {run+1}/{NUM_RUNS} =========="
        )

        # reproducibility
        random.seed(run)
        np.random.seed(run)

        print("\nRunning GA...")
        ga_result = run_ga()
        ga_result["run"] = run
        results.append(ga_result)

        print("\nRunning PSO...")
        pso_result = run_pso()
        pso_result["run"] = run
        results.append(pso_result)

        print("\nRunning GWO...")
        gwo_result = run_gwo()
        gwo_result["run"] = run
        results.append(gwo_result)

        print("\nRunning HACO...")
        haco_result = run_haco()
        haco_result["run"] = run
        results.append(haco_result)

    # ======================================
    # ALL RUNS DATA
    # ======================================
    benchmark_df = pd.DataFrame(results)

    benchmark_df.to_csv(
        "benchmark_all_runs.csv",
        index=False
    )

    # ======================================
    # SUMMARY STATISTICS
    # ======================================
    summary_df = (
        benchmark_df
        .groupby("algorithm")
        .agg(
            best_fitness_mean=("best_fitness", "mean"),
            best_fitness_std=("best_fitness", "std"),
            best_fitness_min=("best_fitness", "min"),
            best_fitness_max=("best_fitness", "max"),

            travel_time_mean=("travel_time_hr", "mean"),
            total_cost_mean=("total_cost", "mean"),
            total_co2_mean=("total_co2_kg", "mean"),

            runtime_mean=("runtime_sec", "mean"),
            runtime_std=("runtime_sec", "std")
        )
        .reset_index()
    )

    # ======================================
    # SORT BY MEAN FITNESS
    # ======================================
    summary_df = summary_df.sort_values(
        by="best_fitness_mean",
        ascending=True
    )

    # ======================================
    # SAVE SUMMARY
    # ======================================
    summary_df.to_csv(
        "benchmark_summary.csv",
        index=False
    )

    # ======================================
    # DISPLAY RESULTS
    # ======================================
    print("\n========== FINAL BENCHMARK SUMMARY ==========\n")

    print(
        summary_df[
            [
                "algorithm",
                "best_fitness_mean",
                "best_fitness_std",
                "travel_time_mean",
                "total_cost_mean",
                "total_co2_mean",
                "runtime_mean"
            ]
        ]
    )

    return summary_df


if __name__ == "__main__":

    benchmark_summary = run_benchmark()

    print("\nBenchmark Complete.")