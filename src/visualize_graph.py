import osmnx as ox
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import folium

DATA_DIR = Path("../data")

def main():
    G = ox.load_graphml(DATA_DIR/"gujarat_roads.graphml")
    df_map = pd.read_csv(DATA_DIR/"city_node_mapping.csv")
    df_edges = pd.read_csv(DATA_DIR/"city_graph_edge_list.csv")

    # Static OSM graph with city points
    fig, ax = ox.plot_graph(G, show=False, close=False, node_size=0, edge_color="lightgray", bgcolor="white")
    for _, row in df_map.iterrows():
        ax.scatter(row["lon"], row["lat"], c="red", s=30)
        ax.text(row["lon"], row["lat"], row["city"], fontsize=6)
    plt.title("Gujarat Road Network with Cities")
    out_png = DATA_DIR/"gujarat_map_static.png"
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)

    # Interactive folium map
    center_lat = df_map["lat"].mean()
    center_lon = df_map["lon"].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=7, tiles="cartodbpositron")

    # Add city markers
    for _, row in df_map.iterrows():
        folium.CircleMarker([row["lat"], row["lon"]],
                            radius=4,
                            color="red",
                            fill=True,
                            popup=row["city"]).add_to(m)
    # Plot city-to-city edges (straight lines; underlying road path is in OSM graph)
    for _, row in df_edges.iterrows():
        s = df_map[df_map["city"]==row["source"]].iloc[0]
        t = df_map[df_map["city"]==row["target"]].iloc[0]
        folium.PolyLine([[s.lat, s.lon], [t.lat, t.lon]],
                        color="blue", weight=1, opacity=0.5).add_to(m)

    out_html = DATA_DIR/"gujarat_interactive_map.html"
    m.save(out_html)
    print("Saved:", out_html)

if __name__ == "__main__":
    main()
