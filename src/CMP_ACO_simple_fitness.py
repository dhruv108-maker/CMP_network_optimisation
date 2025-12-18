import pandas as pd

# ---------------- CONFIG ----------------
EDGE_FILE = "data/cmp_55_demo/edges_55_multiarc.csv"  # your CSV
START_NODE = 0

# Mean Travel Time (hr):  0.16611509822462336
# Mean Cost ($):  976.4414376367715
# CO2 Emmisions 5.104344355045136

W_TIME = 0.16611509822462336
W_COST = 976.4414376367715
W_CO2  = 5.104344355045136
# ---------------------------------------

# Load data
edges = pd.read_csv(EDGE_FILE)

# Filter arcs starting from node 0
outgoing = edges[edges["u"] == START_NODE]

best_arc = None
best_fitness = float("inf")

for _, arc in outgoing.iterrows():
    fitness = (
        W_TIME * arc["travel_time_hr"] +
        W_COST * arc["cost"] +
        W_CO2  * arc["co2_kg"]
    )

    if fitness < best_fitness:
        best_fitness = fitness
        best_arc = arc

print("Best arc selected:")
print(best_arc)
print("Fitness:", best_fitness)
