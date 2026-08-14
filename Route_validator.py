import pandas as pd
import networkx as nx

df = pd.read_csv("edges.csv")

G = nx.Graph()

for _, r in df.iterrows():
    G.add_edge(r["u"], r["v"])

degree = dict(G.degree())

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

print("Average degree:",
      sum(degree.values()) / len(degree))

print("Max degree:",
      max(degree.values()))




df = pd.read_csv("edges.csv")

print(df["distance_km"].describe())


G = nx.Graph()

for _, r in df.iterrows():
    G.add_edge(
        int(r["u"]),
        int(r["v"]),
        weight=r["travel_time_hr"]
    )

components = list(nx.connected_components(G))

print("Components:", len(components))
print("Largest:", max(len(c) for c in components))