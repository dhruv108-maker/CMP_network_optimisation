import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
import contextily as ctx
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm
from pyproj import Transformer

# -------------------------------------------------------------------------
# MANDATORY ACADEMIC PUBLICATION STYLING (IEEE SPECIFICATION)
# -------------------------------------------------------------------------
# Sizing Hierarchy: Axis labels (9.5) > Legend text (8.5) > Annotations (7.5)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.4,
})

# High-contrast dark red color palette with distinct textures for grayscale safety
ROUTE_STYLE = {
    "road": {"color": "#DD3E3E", "linestyle": "-",   "label": "Optimized Road Route"},
    "rail": {"color": "#7C1515", "linestyle": "--",  "label": "Optimized Rail Link"},
    "air":  {"color": "#D37A7A", "linestyle": "-.",  "label": "Optimized Flight Corridor"},
}

# Subdued, thin contextual background infrastructure
MODE_STYLE = {
    "road": {"color": "#CBD5E1", "alpha": 0.35, "lw": 0.45},
    "rail": {"color": "#CBD5E1", "alpha": 0.35, "lw": 0.45},
    "air":  {"color": "#E2E8F0", "alpha": 0.25, "lw": 0.35},
}

NODE_STYLE = {
    "background": "#CBD5E1",
    "source": "#000000",     # Black filled circle
    "dest": "#1E3A8A",       # Dark blue filled circle
}

# WGS84 to UTM Zone 45N Transformation Matrix (Siliguri Corridor Baseline)
transformer = Transformer.from_crs("EPSG:4326", "EPSG:32645", always_xy=True)

def to_meters(lon, lat):
    """Transforms geographical coordinates to metric UTM coordinates."""
    return transformer.transform(lon, lat)

def _get_metric_coord(pos, node_id):
    p = pos.get(int(node_id), (0.0, 0.0))
    return to_meters(float(p[0]), float(p[1]))

# -------------------------------------------------------------------------
# CORE TRANSMISSION VISUALIZATION MAINFRAME
# -------------------------------------------------------------------------
def visualize_solution(
    edges_df, best_path, pos, source, dest, gdf_boundary=None,
    nodes_df=None, padding=0.10, save_path="final_route_ieee.pdf"
):
    """
    Renders an uncluttered, high-visibility spatial network plot optimized
    for single-column or double-column IEEE journal layout.
    """
    # Initialize Directed Spatial Graph
    G = nx.DiGraph()
    for _, arc in edges_df.iterrows():
        G.add_edge(int(arc["u"]), int(arc["v"]), mode=str(arc.get("mode", "road")))
    
    pos = dict(pos)
    for n in G.nodes():
        if int(n) not in pos:
            pos[int(n)] = (0.0, 0.0)

    # Balanced layout composition minimizing unused whitespace
    fig, ax = plt.subplots(figsize=(5.2, 5.2))

    # 1. Cartographic Layer: Administrative Backdrops
    if gdf_boundary is not None and not gdf_boundary.empty:
        gdf_projected = gdf_boundary.to_crs(epsg=32645)
        gdf_projected.plot(
            ax=ax,
            color="#F8FAFC",
            edgecolor="#94A3B8",
            linewidth=0.3,
            alpha=0.40,
            zorder=1
        )

    # 2. Cartographic Layer: Desaturated Basemap Tiles
    try:
        ctx.add_basemap(
            ax,
            source=ctx.providers.CartoDB.PositronNoLabels,
            crs="EPSG:32645",
            alpha=0.80,
            attribution=False,
            zorder=0
        )
    except Exception:
        pass  # Ensure offline execution capabilities

    # 3. Background Network Layer (Subdued Contextual Infrastructure Only)
    by_mode = {}
    for u, v in G.edges():
        by_mode.setdefault(G[u][v].get("mode", "road"), []).append((u, v))
        
    for mode, edgelist in by_mode.items():
        style = MODE_STYLE.get(mode, MODE_STYLE["road"])
        segs = []
        for u, v in edgelist:
            segs.append([_get_metric_coord(pos, u), _get_metric_coord(pos, v)])
        if segs:
            lc = LineCollection(segs, colors=style["color"], linewidths=style["lw"],
                                alpha=style["alpha"], zorder=2, capstyle="round")
            ax.add_collection(lc)

    bg_coords = np.array([_get_metric_coord(pos, n) for n in G.nodes()])
    ax.scatter(bg_coords[:, 0], bg_coords[:, 1], s=1.0, c=NODE_STYLE["background"], alpha=0.30, zorder=3)

    # 4. Optimized Solutions Path Layer (Dominant High-Contrast Red Lines)
    path_edges = []
    if best_path and isinstance(best_path[0], dict):
        path_edges = [(int(a["u"]), int(a["v"]), str(a.get("mode", "road"))) for a in best_path]
    elif best_path:
        seq = [int(n) for n in best_path]
        path_edges = [(seq[i], seq[i+1], "road") for i in range(len(seq)-1)]

    if path_edges:
        path_by_mode = {}
        for u, v, mode in path_edges:
            path_by_mode.setdefault(mode, []).append((u, v))
            
        for mode, edgelist in path_by_mode.items():
            cfg = ROUTE_STYLE.get(mode, ROUTE_STYLE["road"])
            segs = [[_get_metric_coord(pos, u), _get_metric_coord(pos, v)] for u, v in edgelist]
            
            # Dominant line presentation width (2.8 pt) with high-visibility white backing halo
            lc_halo = LineCollection(segs, colors="white", linewidths=4.5, alpha=0.9, zorder=4, capstyle="round")
            lc_core = LineCollection(segs, colors=cfg["color"], linewidths=2.8, linestyle=cfg["linestyle"],
                                     alpha=1.0, zorder=5, capstyle="round")
            ax.add_collection(lc_halo)
            ax.add_collection(lc_core)

        # Highlight path transit vertices safely
        active_nodes = set([n for e in path_edges for n in e[:2]])
        act_coords = np.array([_get_metric_coord(pos, n) for n in active_nodes])
        ax.scatter(act_coords[:, 0], act_coords[:, 1], s=5, c="#451A03", edgecolors="white", linewidths=0.3, zorder=6)

    # 5. Terminal Gateway Systems (Source & Sink Nodes)
    sx, sy = _get_metric_coord(pos, source)
    dx, dy = _get_metric_coord(pos, dest)
    ax.scatter([sx], [sy], s=35, c=NODE_STYLE["source"], edgecolors="white", linewidths=0.6, zorder=8)
    ax.scatter([dx], [dy], s=35, c=NODE_STYLE["dest"], edgecolors="white", linewidths=0.6, zorder=8)

    # Rounded callout annotations using thin borders (0.5 pt) and light typography
    for mx, my, label, color in [(sx, sy, "Source", NODE_STYLE["source"]), (dx, dy, "Sink", NODE_STYLE["dest"])]:
        ax.annotate(
            label, xy=(mx, my), xytext=(7, 5), textcoords="offset points",
            fontsize=7.5, fontweight="bold", color="#0F172A", zorder=20,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, linewidth=0.5, alpha=0.95),
            path_effects=[pe.withStroke(linewidth=1.0, foreground="white")]
        )

    # 6. Viewport Boundary Tightening
    if path_edges:
        all_x = list(act_coords[:, 0]) + [sx, dx]
        all_y = list(act_coords[:, 1]) + [sy, dy]
        xmin, xmax = min(all_x), max(all_x)
        ymin, ymax = min(all_y), max(all_y)
        x_span, y_span = max(xmax - xmin, 1e-5), max(ymax - ymin, 1e-5)
        ax.set_xlim(xmin - x_span * padding, xmax + x_span * padding)
        ax.set_ylim(ymin - y_span * padding, ymax + y_span * padding)
    
    ax.set_aspect("equal", adjustable="datalim")

    # 7. Axis Grid Layout & Mathematically Correct Conversion
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.7)
        spine.set_color("#0F172A")
        
    ax.tick_params(axis="both", direction="in", top=True, right=True, length=4, width=0.7)
    ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.4, zorder=0)

    # Convert metric projection space (meters) directly into pure kilometer markers
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda val, pos: f"{val/1000:.0f}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, pos: f"{val/1000:.0f}"))
    
    # Clean, crisp axis syntax labels
    ax.set_xlabel("Projected Easting (km)")
    ax.set_ylabel("Projected Northing (km)")

    # 8. Cartographic Component: 15% Size-Reduced Compass Pointer
    ax.annotate(
        "N", xy=(0.96, 0.96), xytext=(0.96, 0.90),
        xycoords="axes fraction", textcoords="axes fraction",
        ha="center", va="center", fontsize=6.5, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=0.7, mutation_scale=5),
        zorder=12
    )

    # 9. Cartographic Component: Simple Academic Scale Bar
    x_lims, y_lims = ax.get_xlim(), ax.get_ylim()
    plot_width_m = x_lims[1] - x_lims[0]
    target_km = (plot_width_m / 1000.0) * 0.12
    
    if target_km < 1: clean_km = round(target_km, 1)
    elif target_km < 10: clean_km = round(target_km)
    else: clean_km = round(target_km / 5) * 5
    clean_km = max(clean_km, 1)

    scalebar = AnchoredSizeBar(
        ax.transData, clean_km * 1000.0, f"{clean_km} km", 'lower left', 
        pad=0.4, color='#0F172A', frameon=False,
        size_vertical=(y_lims[1] - y_lims[0]) * 0.0045,
        fontproperties=fm.FontProperties(size=6.5, family='serif', weight='bold'),
        bbox_to_anchor=(0.02, 0.03), bbox_transform=ax.transAxes
    )
    ax.add_artist(scalebar)

    # 10. Compact Legend Matrix Block (Reduced Footprint & Hierarchical Sequence Alignment)
    legend_handles = [
        Line2D([0], [0], color=ROUTE_STYLE["road"]["color"], lw=2.5, linestyle=ROUTE_STYLE["road"]["linestyle"], label="Optimized Road Route"),
        Line2D([0], [0], color=ROUTE_STYLE["rail"]["color"], lw=2.5, linestyle=ROUTE_STYLE["rail"]["linestyle"], label="Optimized Rail Link"),
        Line2D([0], [0], color=ROUTE_STYLE["air"]["color"],  lw=2.5, linestyle=ROUTE_STYLE["air"]["linestyle"],  label="Optimized Flight Corridor"),
        Line2D([0], [0], color=MODE_STYLE["road"]["color"], lw=0.8, label="Background Topology Infrastructure"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NODE_STYLE["source"], markeredgecolor="white", markersize=4.5, label="Origin Terminal Gateway"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NODE_STYLE["dest"], markeredgecolor="white", markersize=4.5, label="Destination Sink Anchor"),
    ]
    
    leg = ax.legend(
        handles=legend_handles, loc="lower right", bbox_to_anchor=(0.99, 0.01),
        frameon=True, framealpha=0.98, facecolor="white", edgecolor="#CBD5E1",
        borderpad=0.35, handlelength=1.5, labelspacing=0.25
    )
    leg.get_frame().set_linewidth(0.5)
    leg.set_zorder(11)

    # Note: Embedded titles are removed to remain fully compliant with strict IEEE journal rules.
    # Describe data configurations inside the formal LaTeX document \caption{} environment.

    plt.tight_layout()
    if save_path:
        # Exporting directly to vector format (.pdf / .svg) at high DPI resolution
        plt.savefig(save_path, dpi=600, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.show()