import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from math import sqrt

# ---------- CONFIG ----------
N_NODES = 55
RANDOM_SEED = 42
OUT_DIR = Path("data/cmp_55")   # change if needed
OUT_DIR.mkdir(parents=True, exist_ok=True)
# ----------------------------

rng = np.random.default_rng(RANDOM_SEED)

# 1) Create 55 nodes with random 2D positions (for visualization)
positions = {i: (float(rng.random()), float(rng.random())) for i in range(N_NODES)}

# Base undirected simple graph: random geometric graph + MST for connectivity
G_base = nx.random_geometric_graph(N_NODES, radius=0.25, pos=positions, seed=RANDOM_SEED)

if not nx.is_connected(G_base):
    # Ensure connectivity: add MST edges from complete graph
    G_complete = nx.Graph()
    for i in range(N_NODES):
        G_complete.add_node(i)
    for i in range(N_NODES):
        xi, yi = positions[i]
        for j in range(i+1, N_NODES):
            xj, yj = positions[j]
            d = sqrt((xi-xj)**2 + (yi-yj)**2)
            G_complete.add_edge(i, j, weight=d)
    mst = nx.minimum_spanning_tree(G_complete, weight="weight")
    for u, v, data in mst.edges(data=True):
        if not G_base.has_edge(u, v):
            G_base.add_edge(u, v)

# 2) Build directed MultiDiGraph with 1–3 arcs between node pairs
G = nx.MultiDiGraph()
for node, pos in positions.items():
    G.add_node(node, x=pos[0], y=pos[1])

modes = ["road", "rail", "air"]

for u, v in G_base.edges():
    x1, y1 = positions[u]
    x2, y2 = positions[v]
    euclid = sqrt((x1-x2)**2 + (y1-y2)**2)
    distance_km = euclid * 100  # simple scaling

    # choose between 1 and 3 parallel arcs
    k = rng.integers(1, 4)
    chosen_modes = rng.choice(modes, size=k, replace=False)


# | Mode | Typical CO₂ range (kg/km) | What you used |
# | ---- | ------------------------- | ------------- |
# | Road | 0.18 – 0.22               | **0.20**      |
# | Rail | 0.08 – 0.15               | 0.12          |
# | Air  | 0.5 – 0.8                 | 0.6           |


# Road operational cost range: 0.4 – 0.7 USD/km


    for mode in chosen_modes:
        mode = str(mode)  #✅ FORCE Python string
        # Simple mode-specific parameters
        if mode == "road":
            speed = 60.0          # km/h
            cost_per_km = 0.55    # arbitrary units
            co2_per_km = 0.7     # kg/km
        elif mode == "rail":
            speed = 80.0
            cost_per_km = 0.55
            co2_per_km = 0.115
        else:  # air
            speed = 600.0
            cost_per_km = 4.09
            co2_per_km = 0.65

        travel_time_hr = distance_km / speed
        cost = distance_km * cost_per_km
        co2 = distance_km * co2_per_km

        # Add arcs in both directions for CMP-style network
        for (a, b) in [(u, v), (v, u)]:
            G.add_edge(
                a, b,
                mode=mode,
                distance_km=float(distance_km),
                travel_time_hr=float(travel_time_hr),
                cost=float(cost),
                co2_kg=float(co2)
            )

# 3) Save machine representations

# 3.1 Nodes CSV
nodes_df = pd.DataFrame(
    [{"node": n, "x": d["x"], "y": d["y"]} for n, d in G.nodes(data=True)]
)
nodes_path = OUT_DIR / "nodes_55.csv"
nodes_df.to_csv(nodes_path, index=False)

# 3.2 Edge list with multi-arcs
edges_rows = []
for u, v, key, data in G.edges(keys=True, data=True):
    edges_rows.append({
        "u": u,
        "v": v,
        "key": key,
        "mode": data["mode"],
        "distance_km": data["distance_km"],
        "travel_time_hr": data["travel_time_hr"],
        "cost": data["cost"],
        "co2_kg": data["co2_kg"]
    })
edges_df = pd.DataFrame(edges_rows)
edges_path = OUT_DIR / "edges_55_multiarc.csv"
edges_df.to_csv(edges_path, index=False)

# 3.3 Binary adjacency matrix: is there at least one arc u->v?
nodes_sorted = sorted(G.nodes())
adj_mat = pd.DataFrame(0, index=nodes_sorted, columns=nodes_sorted)
for u, v in G.edges():
    adj_mat.loc[u, v] = 1
adj_path = OUT_DIR / "adjacency_55_binary.csv"
adj_mat.to_csv(adj_path)

# 3.4 Full GraphML for tools (Gephi, etc.)
graphml_path = OUT_DIR / "cmp_55_nodes_multimodal.graphml"
nx.write_graphml(G, graphml_path)

# ==========================
# 5) PLANNER-STYLE LAYERED VIEW
# ==========================

plt.figure(figsize=(10, 12))

layer_offset = {
    "road": 0.0,
    "rail": 1.2,
    "air": 2.4,
}

layer_color = {
    "road": "grey",
    "rail": "black",
    "air": "royalblue",
}

layer_style = {
    "road": "solid",
    "rail": "solid",
    "air": "dotted",
}

# Build layered node positions
layered_pos = {}
for n, d in G.nodes(data=True):
    for mode in ["road", "rail", "air"]:
        layered_pos[(n, mode)] = (d["x"], d["y"] + layer_offset[mode])

# Draw nodes per layer
for mode in ["road", "rail", "air"]:
    nodes_layer = [(n, mode) for n in G.nodes()]
    nx.draw_networkx_nodes(
        nx.Graph(),
        pos={k: layered_pos[k] for k in nodes_layer},
        nodelist=nodes_layer,
        node_size=60,
        node_color="lightgray",
        label=mode.upper()
    )

# Draw labels ONLY ON ONE LAYER (cleaner)
nx.draw_networkx_labels(
    nx.Graph(),
    pos={k: layered_pos[k] for k in layered_pos if k[1] == "road"},
    labels={k: k[0] for k in layered_pos if k[1] == "road"},
    font_size=6
)

# Draw edges layer-wise
for mode in ["road", "rail", "air"]:
    edges_mode = [
        ((u, mode), (v, mode))
        for u, v, k, d in G.edges(keys=True, data=True)
        if d["mode"] == mode
    ]

    nx.draw_networkx_edges(
        nx.Graph(),
        pos=layered_pos,
        edgelist=edges_mode,
        edge_color=layer_color[mode],
        style=layer_style[mode],
        width=1.4,
        alpha=0.8
    )

# Annotations for layers
plt.text(-0.1, layer_offset["road"], "ROAD LAYER", fontsize=10, weight="bold")
plt.text(-0.1, layer_offset["rail"], "RAIL LAYER", fontsize=10, weight="bold")
plt.text(-0.1, layer_offset["air"],  "AIR LAYER",  fontsize=10, weight="bold")

total_arcs = G.number_of_edges()

plt.title(f"Planner-Style Layered CMP Network (55 Nodes), Arcs:{total_arcs}\n"
          "Same nodes, separate layers for Road / Rail / Air",
          fontsize=12)

plt.axis("off")


planner_path = OUT_DIR / "cmp_55_nodes_planner_view.png"
plt.savefig(planner_path, dpi=200, bbox_inches="tight")
plt.close()

print("Planner-style network saved at:", planner_path)


print("✅ Done.")
print("Nodes CSV:      ", nodes_path)
print("Edges CSV:      ", edges_path)
print("Adjacency CSV:  ", adj_path)
print("GraphML:        ", graphml_path)
print("Planner Plot:   ", planner_path)

