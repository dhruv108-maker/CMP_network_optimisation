import networkx as nx
import pandas as pd
import pickle

EDGE_FILE = "data/cmp_55_demo/edges_55_multiarc.csv"
OUT_FILE  = "data/cmp_55_demo/node_positions.pkl"

edges_df = pd.read_csv(EDGE_FILE)

# Build MULTI graph
G = nx.MultiDiGraph()
for _, arc in edges_df.iterrows():
    G.add_edge(arc["u"], arc["v"], mode=arc["mode"])

# IMPORTANT: tune these to visually match your figure
pos = nx.spring_layout(
    G,
    seed=42,
    k=1.3,        # spacing
    iterations=200
)

# Save positions
with open(OUT_FILE, "wb") as f:
    pickle.dump(pos, f)

print("✅ Node positions saved to", OUT_FILE)
