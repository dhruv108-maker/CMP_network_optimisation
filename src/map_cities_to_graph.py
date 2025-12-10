import pandas as pd
import osmnx as ox
import networkx as nx
from pathlib import Path

DATA_DIR = Path("../data")

def main():
    G = ox.load_graphml(DATA_DIR/"gujarat_roads.graphml")
    df_cities = pd.read_csv(DATA_DIR/"gujarat_cities.csv")

    mapping = []
    for _, row in df_cities.iterrows():
        lat, lon = row["lat"], row["lon"]
        node = ox.get_nearest_node(G, (lat, lon))
        mapping.append((row["city"], lat, lon, node))

    df_map = pd.DataFrame(mapping, columns=["city","lat","lon","nearest_node"])
    df_map.to_csv(DATA_DIR/"city_node_mapping.csv", index=False)
    print("Saved:", DATA_DIR/"city_node_mapping.csv")

if __name__ == "__main__":
    main()
