import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as ctx
import networkx as nx
import numpy as np
from sklearn.neighbors import NearestNeighbors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm
import matplotlib.ticker as ticker

# -------------------------------------------------------------------------
# DATA ACQUISITION & CRS PROJECT MATRIX
# -------------------------------------------------------------------------
gdf = gpd.read_file("data/GIS/WB/GeoJson/export.geojson")
if gdf.empty:
    raise ValueError("Target GeoJSON resource contains null geometries.")

# Standardize to metric projected coordinate system for accurate spatial distance
gdf = gdf.to_crs(epsg=3857)

# -------------------------------------------------------------------------
# TOPOLOGICAL NETWORK MANIFESTATION (k-NN)
# -------------------------------------------------------------------------
centroids = gdf.geometry.centroid
coords = np.array([(p.x, p.y) for p in centroids])

G = nx.Graph()
for i, point in enumerate(centroids):
    G.add_node(i, pos=(point.x, point.y))

k = min(4, len(coords) - 1) if len(coords) > 1 else 0
distances = np.zeros((len(coords), k + 1))

if k > 0:
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree").fit(coords)
    distances, indices = nbrs.kneighbors(coords)

    for i in range(len(coords)):
        for j in range(1, k + 1):
            neighbor = int(indices[i][j])
            dist = float(distances[i][j])
            G.add_edge(i, neighbor, weight=dist)

# -------------------------------------------------------------------------
# DENSITY-BASED ANTI-CLUTTER CALCULATION (D3AS)
# -------------------------------------------------------------------------
if k > 0:
    k_far_dist = distances[:, -1]
    max_d, min_d = k_far_dist.max(), k_far_dist.min()
    span = (max_d - min_d) if (max_d - min_d) > 1e-5 else 1.0
    
    proximity_factor = (k_far_dist - min_d) / span
    node_sizes = 2.0 + (proximity_factor * 8.0)   
    node_alphas = 0.35 + (proximity_factor * 0.50) 
else:
    node_sizes = np.full(len(coords), 5.0)
    node_alphas = np.full(len(coords), 0.80)

# -------------------------------------------------------------------------
# MANDATORY ACADEMIC PUBLICATION STYLING (IEEE SPECIFICATION)
# -------------------------------------------------------------------------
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

fig, ax = plt.subplots(figsize=(5.2, 5.2))

# -------------------------------------------------------------------------
# CARTOGRAPHIC SUBSTRATE LAYERS
# -------------------------------------------------------------------------
gdf.plot(
    ax=ax,
    color="#F8FAFC",
    edgecolor="#CBD5E1",
    linewidth=0.3,
    alpha=0.50,
    zorder=1
)

try:
    ctx.add_basemap(
        ax,
        source=ctx.providers.CartoDB.PositronNoLabels,
        alpha=0.85,
        attribution=False,
        zorder=0
    )
except Exception:
    pass  

# -------------------------------------------------------------------------
# TOPOLOGICAL AXIS PLOT CHANNELS (EDGES & NODES)
# -------------------------------------------------------------------------
edge_segs = []
for u, v in G.edges():
    edge_segs.append([G.nodes[u]["pos"], G.nodes[v]["pos"]])

if edge_segs:
    # --- FIXED: Halos removed and core width scaled down to a crisp, thin 0.65 pt ---
    lc_core = LineCollection(
        edge_segs, 
        colors="#475569",     # Refined Slate Gray
        linewidths=0.75, 
        alpha=0.50,           # Allows beautiful density stacking transparency
        zorder=2, 
        capstyle="round"
    )
    ax.add_collection(lc_core)

node_x = [G.nodes[n]["pos"][0] for n in G.nodes()]
node_y = [G.nodes[n]["pos"][1] for n in G.nodes()]

for size, alpha, x, y in zip(node_sizes, node_alphas, node_x, node_y):
    ax.scatter(
        x, y,
        s=size,
        c="#1E3A8A",       
        edgecolors="white",
        linewidths=0.25,
        alpha=alpha,
        zorder=3
    )

# -------------------------------------------------------------------------
# SPATIAL BOUNDARY MATRIX CALIBRATION (TRUE BOX 1:1 SQUARE ASPECT)
# -------------------------------------------------------------------------
if len(coords) > 0:
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    x_span, y_span = max(xmax - xmin, 1e-5), max(ymax - ymin, 1e-5)
    
    max_span = max(x_span, y_span)
    x_center, y_center = (xmin + xmax) / 2, (ymin + ymax) / 2
    padding = 0.06
    
    ax.set_xlim(x_center - max_span * (0.5 + padding), x_center + max_span * (0.5 + padding))
    ax.set_ylim(y_center - max_span * (0.5 + padding), y_center + max_span * (0.5 + padding))

ax.set_aspect("equal", adjustable="box")

# -------------------------------------------------------------------------
# CARTOGRAPHIC DECORATIONS (NORTH ARROW & SCALE BAR)
# -------------------------------------------------------------------------
ax.annotate(
    "N", xy=(0.95, 0.95), xytext=(0.95, 0.89),
    xycoords="axes fraction", textcoords="axes fraction",
    ha="center", va="center", fontsize=6.5, fontweight="bold",
    arrowprops=dict(arrowstyle="-|>", color="#0F172A", lw=0.7, mutation_scale=5),
    zorder=12
)

x_lims = ax.get_xlim()
y_lims = ax.get_ylim()
plot_width_m = x_lims[1] - x_lims[0]

target_km = (plot_width_m / 1000.0) * 0.12
if target_km < 1: clean_km = round(target_km, 1)
elif target_km < 10: clean_km = round(target_km)
else: clean_km = round(target_km / 5) * 5
clean_km = max(clean_km, 1)

scalebar = AnchoredSizeBar(
    ax.transData,
    clean_km * 1000.0,
    f"{clean_km} km",
    "lower left",
    pad=0.4,
    color="#0F172A",
    frameon=False,
    size_vertical=(y_lims[1] - y_lims[0]) * 0.0045,
    fontproperties=fm.FontProperties(size=6.5, family="serif", weight="bold"),
    bbox_to_anchor=(0.03, 0.04),
    bbox_transform=ax.transAxes
)
ax.add_artist(scalebar)

# -------------------------------------------------------------------------
# AXIS BOUNDARY FRAMEWORK MATRICES
# -------------------------------------------------------------------------
for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_linewidth(0.7)
    spine.set_color("#0F172A")

ax.tick_params(axis="both", direction="in", top=True, right=True, length=4, width=0.7)
ax.grid(True, linestyle=":", color="#CBD5E1", alpha=0.4, zorder=0)

ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda val, pos: f"{val/1000:.0f}"))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda val, pos: f"{val/1000:.0f}"))

ax.set_xlabel("Projected Easting (km)")
ax.set_ylabel("Projected Northing (km)")

# -------------------------------------------------------------------------
# COMPACT DOCUMENT LEGEND BLOCK (25% REDUCED FOOTPRINT)
# -------------------------------------------------------------------------
legend_handles = [
    # --- FIXED: Legend line indicator matches structural thin specification ---
    Line2D([0], [0], color="#475569", lw=1.2, label="Transport Axis Edges"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor="#1E3A8A",
           markeredgecolor="white", markersize=2.8, label="Intermodal Graph Nodes"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#F8FAFC",
           markeredgecolor="#6F87AA", markersize=3.5, label="Administrative Boundary"),
]

leg = ax.legend(
    handles=legend_handles,
    loc="lower right",
    bbox_to_anchor=(0.98, 0.02),
    frameon=True,
    framealpha=0.98,
    facecolor="white",
    edgecolor="#AFBDCF",
    borderpad=0.35,
    handlelength=1.5,
    labelspacing=0.25
)
leg.get_frame().set_linewidth(0.5)
leg.set_zorder(11)

# -------------------------------------------------------------------------
# OUTPUT MANIFEST GENERATION (HIGH-RESOLUTION VECTOR PDF PREFERRED)
# -------------------------------------------------------------------------
plt.tight_layout()
plt.savefig(
    "gis_topology_network_square.pdf",
    dpi=600,
    bbox_inches="tight",
    facecolor="white",
    edgecolor="none"
)
plt.show()