import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from math import sqrt
import joblib

# =========================================================
# CONFIG
# =========================================================
N_NODES = 89
AVG_DIVERGING = 18

ROAD_TOTAL_KM = 41141.0
RAIL_TOTAL_KM = 324.0

RANDOM_SEED = 42
OUT_DIR = Path("data/cmp_89_weather")
OUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)

# =========================================================
# LOAD WEATHER ML MODEL
# =========================================================
weather_model = joblib.load("weather_delay_model.pkl")

def predict_weather_factor(weather):
    X = [[
        weather["precip_mm"],
        weather["temp_c"],
        weather["cloud_pct"],
        weather["season"]
    ]]
    return float(weather_model.predict(X)[0])

# Example scenario (can change dynamically)
current_weather = {
    "precip_mm": 14,     # mm
    "temp_c": 3,         # °C
    "cloud_pct": 65,     # %
    "season": 0          # Winter
}

WEATHER_FACTOR = predict_weather_factor(current_weather)

# =========================================================
# 1) CITY POSITIONS
# =========================================================
positions = {
    i: (float(rng.random() * 200), float(rng.random() * 200))
    for i in range(N_NODES)
}

# =========================================================
# 2) BASE GRAPH (DIVERGING ROUTES)
# =========================================================
G_base = nx.Graph()
G_base.add_nodes_from(range(N_NODES))

target_edges = int((N_NODES * AVG_DIVERGING) / 2)

while G_base.number_of_edges() < target_edges:
    u, v = rng.choice(N_NODES, size=2, replace=False)
    G_base.add_edge(u, v)

if not nx.is_connected(G_base):
    G_complete = nx.Graph()
    for i in range(N_NODES):
        for j in range(i + 1, N_NODES):
            xi, yi = positions[i]
            xj, yj = positions[j]
            d = sqrt((xi - xj)**2 + (yi - yj)**2)
            G_complete.add_edge(i, j, weight=d)

    mst = nx.minimum_spanning_tree(G_complete, weight="weight")
    G_base.add_edges_from(mst.edges())

# =========================================================
# 3) WEATHER-AWARE CMP GRAPH (ROAD + RAIL)
# =========================================================
G = nx.MultiDiGraph()
for n, (x, y) in positions.items():
    G.add_node(n, x=x, y=y)

road_km, rail_km = 0.0, 0.0

for u, v in G_base.edges():
    dist = sqrt(
        (positions[u][0] - positions[v][0])**2 +
        (positions[u][1] - positions[v][1])**2
    )

    # ---------------- ROAD ----------------
    if road_km + dist <= ROAD_TOTAL_KM:
        road_km += dist

        base_time = dist / 60
        base_cost = dist * 0.55
        base_co2 = dist * 0.20

        # ML impact
        time = base_time * WEATHER_FACTOR
        cost = base_cost * WEATHER_FACTOR
        co2 = base_co2 * (1 + 0.3 * (WEATHER_FACTOR - 1))

        for a, b in [(u, v), (v, u)]:
            G.add_edge(
                a, b,
                mode="road",
                distance_km=dist,
                travel_time_hr=time,
                cost=cost,
                co2_kg=co2
            )

    # ---------------- RAIL ----------------
    if rail_km + dist <= RAIL_TOTAL_KM:
        rail_km += dist

        time = dist / 80
        cost = dist * 0.45
        co2 = dist * 0.115

        for a, b in [(u, v), (v, u)]:
            G.add_edge(
                a, b,
                mode="rail",
                distance_km=dist,
                travel_time_hr=time,
                cost=cost,
                co2_kg=co2
            )

# =========================================================
# 4) SAVE DATA
# =========================================================
edges_df = pd.DataFrame([
    {
        "u": u, "v": v, "key": k,
        "mode": d["mode"],
        "distance_km": d["distance_km"],
        "travel_time_hr": d["travel_time_hr"],
        "cost": d["cost"],
        "co2_kg": d["co2_kg"]
    }
    for u, v, k, d in G.edges(keys=True, data=True)
])
edges_df.to_csv(OUT_DIR / "edges_weather_89.csv", index=False)

nx.write_graphml(G, OUT_DIR / "cmp_89_weather.graphml")

print("✅ Weather-aware CMP graph built")
print("Weather factor used:", round(WEATHER_FACTOR, 3))
print("Road km used:", round(road_km, 1))
print("Rail km used:", round(rail_km, 1))
