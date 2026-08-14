import pandas as pd
import pickle

NODE_FILE = "data/GIS/Kashmir/Layouts/nodes.csv"
OUT_FILE = "data/GIS/Kashmir/Layouts/node_positions.pkl"

nodes_df = pd.read_csv(NODE_FILE)

pos = {
    int(row["node_id"]): (
        float(row["lon"]),
        float(row["lat"])
    )
    for _, row in nodes_df.iterrows()
}

with open(OUT_FILE, "wb") as f:
    pickle.dump(pos, f)

print("Saved:", OUT_FILE)
print("Nodes:", len(pos))

sample = next(iter(pos.items()))
print("Example:", sample)