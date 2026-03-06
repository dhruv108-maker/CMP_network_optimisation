import networkx as nx
import matplotlib.pyplot as plt
import pickle
from matplotlib.lines import Line2D

POS_FILE = "data/cmp_89/node_positions.pkl"   # ✅ MATCH NODE COUNT

MODE_STYLE = {
    "road": {"color": "black", "style": "solid"},
    "rail": {"color": "gray",  "style": "solid"},
    "air":  {"color": "blue",  "style": "dotted"},
}

NODE_STYLE = {
    "default": "lightgray",
    "source": "green",
    "dest": "red"
}


def build_graph(edges_df):
    G = nx.MultiDiGraph()
    for _, arc in edges_df.iterrows():
        G.add_edge(int(arc["u"]), int(arc["v"]), mode=arc["mode"])
    return G


def visualize_solution(edges_df, best_path, source, dest):
    G = build_graph(edges_df)

    # 🔒 LOAD FIXED POSITIONS
    with open(POS_FILE, "rb") as f:
        pos = pickle.load(f)

    # 🔒 SAFETY NET (prevents KeyError forever)
    for n in G.nodes():
        if n not in pos:
            pos[n] = (0, 0)

    plt.figure(figsize=(16, 14))

    # ---- Draw full graph (faint) ----
    for u, v, data in G.edges(data=True):
        style = MODE_STYLE[data["mode"]]
        nx.draw_networkx_edges(
            G, pos,
            edgelist=[(u, v)],
            edge_color=style["color"],
            style=style["style"],
            alpha=0.25,
            width=1
        )

    # ---- Draw nodes ----
    nx.draw_networkx_nodes(
        G, pos,
        node_color=NODE_STYLE["default"],
        node_size=320
    )
    nx.draw_networkx_labels(G, pos, font_size=8)

    # ---- Source & destination ----
    nx.draw_networkx_nodes(G, pos, [source], node_color=NODE_STYLE["source"], node_size=650)
    nx.draw_networkx_nodes(G, pos, [dest],   node_color=NODE_STYLE["dest"],   node_size=650)

    # ---- Highlight HACO path ----
    for arc in best_path:
        style = MODE_STYLE[arc["mode"]]
        nx.draw_networkx_edges(
            G, pos,
            edgelist=[(arc["u"], arc["v"])],
            edge_color=style["color"],
            width=4
        )

    # ---- Legend ----
    legend = [
        Line2D([0],[0], color="black", lw=3, label="Road"),
        Line2D([0],[0], color="gray",  lw=3, label="Rail"),
        Line2D([0],[0], color="blue",  lw=3, linestyle="dotted", label="Air"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="green", label="Source"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="red",   label="Destination"),
    ]
    plt.legend(handles=legend, loc="upper left")

    plt.title("Weather-Aware HACO Optimal Path on Fixed CMP Network")
    plt.axis("off")
    plt.show()
