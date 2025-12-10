import osmnx as ox
import networkx as nx
from pathlib import Path

DATA_DIR = Path("../data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

DISTRICTS = [
    "Ahmedabad district, Gujarat, India",
    "Surat district, Gujarat, India",
    "Vadodara district, Gujarat, India",
    "Rajkot district, Gujarat, India",
    "Bhavnagar district, Gujarat, India",
    "Jamnagar district, Gujarat, India",
    "Junagadh district, Gujarat, India",
    "Kutch district, Gujarat, India",
    "Anand district, Gujarat, India",
    "Bharuch district, Gujarat, India",
    "Valsad district, Gujarat, India",
    "Navsari district, Gujarat, India",
    "Mehsana district, Gujarat, India",
    "Patan district, Gujarat, India",
    "Surendranagar district, Gujarat, India"
]

def main():
    graphs = []

    for place in DISTRICTS:
        try:
            print(f"Downloading: {place}")
            G = ox.graph_from_place(
                place,
                network_type="drive",
                simplify=True
            )
            G = ox.add_edge_lengths(G)
            graphs.append(G)
        except Exception as e:
            print(f"Failed for {place}: {e}")

    print("Merging district graphs...")
    G_all = nx.compose_all(graphs)

    out = DATA_DIR / "gujarat_roads.graphml"
    nx.write_graphml(G_all, out)
    print("✅ Saved merged Gujarat road graph:", out)

if __name__ == "__main__":
    main()
