import pandas as pd
import numpy as np
import networkx as nx
import osmnx as ox
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("../data")

def compute_cpu_shortest_paths():
    G = ox.load_graphml(DATA_DIR/"gujarat_roads.graphml")
    df_map = pd.read_csv(DATA_DIR/"city_node_mapping.csv")

    city_nodes = df_map["nearest_node"].tolist()
    cities = df_map["city"].tolist()
    n = len(cities)

    dist_km = np.zeros((n, n), dtype=float)

    for i, src in enumerate(tqdm(city_nodes, desc="CPU SSSP per city")):
        # lengths in meters, convert to km
        lengths = nx.single_source_dijkstra_path_length(G, src, weight="length")
        for j, tgt in enumerate(city_nodes):
            dist_km[i, j] = lengths.get(tgt, np.inf) / 1000.0

    df_dist = pd.DataFrame(dist_km, index=cities, columns=cities)
    df_dist.to_csv(DATA_DIR/"city_pairwise_distances_km.csv")
    print("Saved:", DATA_DIR/"city_pairwise_distances_km.csv")

    # Build reduced city-level graph
    Gc = nx.DiGraph()
    for i, city in enumerate(cities):
        Gc.add_node(city,
                    node_id=int(city_nodes[i]),
                    lat=float(df_map.loc[i,"lat"]),
                    lon=float(df_map.loc[i,"lon"]))

    edges = []
    for i in range(n):
        for j in range(n):
            if i == j: 
                continue
            d = dist_km[i, j]
            if np.isfinite(d):
                edges.append((cities[i], cities[j], float(d)))
                Gc.add_edge(cities[i], cities[j], distance_km=float(d))

    df_edges = pd.DataFrame(edges, columns=["source","target","distance_km"])
    df_edges.to_csv(DATA_DIR/"city_graph_edge_list.csv", index=False)
    print("Saved:", DATA_DIR/"city_graph_edge_list.csv")

    adj = pd.DataFrame(0.0, index=cities, columns=cities)
    for u, v, w in edges:
        adj.loc[u, v] = w
    adj.to_csv(DATA_DIR/"city_graph_adj_matrix_km.csv")
    print("Saved:", DATA_DIR/"city_graph_adj_matrix_km.csv")

def compute_gpu_shortest_paths():
    """
    Optional: use RAPIDS cuGraph for GPU acceleration.
    You must:
      - install RAPIDS with conda
      - have a CUDA-compatible NVIDIA GPU
    """
    import cudf
    import cugraph
    G = ox.load_graphml(DATA_DIR/"gujarat_roads.graphml")
    df_map = pd.read_csv(DATA_DIR/"city_node_mapping.csv")

    # Convert NetworkX graph edges to cuGraph DataFrame
    edges = []
    for u, v, data in G.edges(data=True):
        length_m = data.get("length", 0.0)
        edges.append((int(u), int(v), float(length_m)))
    gdf_edges = cudf.DataFrame(edges, columns=["src","dst","length"])

    # Create Graph in cuGraph
    G_gpu = cugraph.Graph(directed=True)
    G_gpu.from_cudf_edgelist(gdf_edges, source="src", destination="dst", edge_attr="length")

    city_nodes = df_map["nearest_node"].astype(int).tolist()
    cities = df_map["city"].tolist()
    n = len(cities)
    dist_km = np.zeros((n, n), dtype=float)

    # Compute SSSP from each city node on GPU
    for i, src in enumerate(tqdm(city_nodes, desc="GPU SSSP per city")):
        df_sssp = cugraph.sssp(G_gpu, source=src, weight="length")
        # map distances for other city nodes
        dist_map = df_sssp.set_index("vertex")["distance"].to_pandas().to_dict()
        for j, tgt in enumerate(city_nodes):
            d = dist_map.get(int(tgt), np.inf)
            dist_km[i, j] = d/1000.0

    df_dist = pd.DataFrame(dist_km, index=cities, columns=cities)
    df_dist.to_csv(DATA_DIR/"city_pairwise_distances_km_gpu.csv")
    print("Saved (GPU):", DATA_DIR/"city_pairwise_distances_km_gpu.csv")

if __name__ == "__main__":
    # Use CPU version by default
    compute_cpu_shortest_paths()
    # If you have RAPIDS installed and GPU available, you can comment the line above
    # and uncomment this:
    # compute_gpu_shortest_paths()
