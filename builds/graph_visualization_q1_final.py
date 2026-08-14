import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

# -------------------------------------------------------------------------
# Location-name fallback
# -------------------------------------------------------------------------
try:
    from builds.coordinates_names import get_location_name
except ImportError:
    def get_location_name(node_id, nodes_df=None):
        return f"Loc-{node_id}"


# -------------------------------------------------------------------------
# Publication styling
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
    "legend.fontsize": 7.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
})

# -------------------------------------------------------------------------
# Styles
# -------------------------------------------------------------------------
MODE_STYLE = {
    "road": {"color": "#C8CFD8", "alpha": 0.11, "lw": 0.32},
    "rail": {"color": "#B9C2CE", "alpha": 0.09, "lw": 0.30},
    "air":  {"color": "#DDE3EA", "alpha": 0.07, "lw": 0.24},
}

ROUTE_STYLE = {
    "road": "#B91C1C",   # deep crimson
    "rail": "#1D4ED8",   # blue
    "air":  "#6D28D9",   # violet
}

NODE_STYLE = {
    "background": "#CBD5E1",
    "source": "#0F172A",     # charcoal
    "dest": "#1D4ED8",       # blue
    "label_border": "#CBD5E1",
    "panel_border": "#94A3B8",
    "panel_bg": "#FFFFFF",
}

# -------------------------------------------------------------------------
# Utilities
# -------------------------------------------------------------------------
def build_graph(edges_df):
    G = nx.DiGraph()
    for _, arc in edges_df.iterrows():
        G.add_edge(
            int(arc["u"]),
            int(arc["v"]),
            mode=str(arc.get("mode", "road"))
        )
    return G


def _coord(pos, n):
    p = pos.get(int(n), (0.0, 0.0))
    return float(p[0]), float(p[1])


def _segments_from_edges(edgelist, pos):
    segs = []
    for u, v in edgelist:
        if int(u) not in pos or int(v) not in pos:
            continue
        x1, y1 = _coord(pos, u)
        x2, y2 = _coord(pos, v)
        segs.append([(x1, y1), (x2, y2)])
    return segs


def _draw_edge_collection(ax, edgelist, pos, color, width, alpha=1.0, zorder=1):
    segs = _segments_from_edges(edgelist, pos)
    if not segs:
        return
    lc = LineCollection(
        segs,
        colors=color,
        linewidths=width,
        alpha=alpha,
        zorder=zorder,
        capstyle="round",
        joinstyle="round"
    )
    ax.add_collection(lc)


def _safe_name(node_id, nodes_df=None):
    try:
        name = get_location_name(node_id, nodes_df)
    except TypeError:
        try:
            name = get_location_name(node_id)
        except Exception:
            name = None
    except Exception:
        name = None
    return str(name) if name not in (None, "", "None") else f"Node {node_id}"


def _label_offsets(x, y, xmin, xmax, ymin, ymax, kind="generic"):
    """Place labels inward and away from the figure edges."""
    xmid = (xmin + xmax) / 2.0
    ymid = (ymin + ymax) / 2.0

    # Horizontal push: keep text away from outer frame.
    if x >= xmid:
        dx = -18 if kind == "terminal" else -14
        ha = "right"
    else:
        dx = 12 if kind == "terminal" else 10
        ha = "left"

    # Vertical push: gently nudge away from top/bottom extremes.
    if y >= ymid:
        dy = -14
        va = "top"
    else:
        dy = 12
        va = "bottom"

    return dx, dy, ha, va


def _add_label(ax, x, y, text, color, dx=10, dy=12, ha="left", va="bottom"):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=7.1,
        fontweight="semibold",
        color="#111827",
        ha=ha,
        va=va,
        zorder=20,
        bbox=dict(
            boxstyle="round,pad=0.16",
            facecolor="white",
            edgecolor=color,
            linewidth=0.72,
            alpha=0.98
        ),
        path_effects=[pe.withStroke(linewidth=1.35, foreground="white")]
    )


def _route_edges_from_best_path(best_path):
    """
    Accepts any of:
      - list[dict] with keys u/v (and optional mode)
      - list[tuple[int, int]]
      - list[int] node sequence
    Returns list[(u, v)] and node set.
    """
    if not best_path:
        return [], set()

    first = best_path[0]

    if isinstance(first, dict):
        edges = [(int(a["u"]), int(a["v"])) for a in best_path]
        nodes = {n for e in edges for n in e}
        return edges, nodes

    if isinstance(first, (tuple, list)) and len(first) == 2:
        edges = [(int(u), int(v)) for u, v in best_path]
        nodes = {n for e in edges for n in e}
        return edges, nodes

    seq = [int(n) for n in best_path]
    edges = list(zip(seq[:-1], seq[1:]))
    nodes = set(seq)
    return edges, nodes


def _format_metric_value(key, value):
    if isinstance(value, float):
        if "delay" in key.lower():
            return f"{value:.3f}×"
        if abs(value) >= 100:
            return f"{value:.0f}"
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _format_weather_section(metadata_metrics):
    if not metadata_metrics:
        return []

    lines = []
    keymap = {
        "Delay Factor": ("Delay Factor", "×"),
        "Precipitation": ("Rain", "mm"),
        "Temperature": ("Temp", "°C"),
        "Cloud Cover": ("Cloud", "%"),
        "Season": ("Season", ""),
    }

    present = [k for k in keymap if k in metadata_metrics]
    if not present:
        for k, v in metadata_metrics.items():
            lines.append(f"{k:<12}: {_format_metric_value(k, v)}")
        return lines

    for k in present:
        label, unit = keymap[k]
        v = metadata_metrics[k]
        if k == "Delay Factor":
            lines.append(f"{label:<12}: {_format_metric_value(k, v)}")
        elif unit:
            lines.append(f"{label:<12}: {_format_metric_value(k, v)} {unit}")
        else:
            lines.append(f"{label:<12}: {_format_metric_value(k, v)}")
    return lines


# -------------------------------------------------------------------------
# Main visualization
# -------------------------------------------------------------------------
def visualize_solution(
    edges_df,
    best_path,
    pos,
    source,
    dest,
    metadata_metrics=None,
    nodes_df=None,
    show_background=True,
    zoom_to_route=True,
    padding=0.05,
    save_path=None,
    title=None,
    show_legend=False,
    show_profile_box=False,
    figsize=(4.7, 4.0),
):
    """
    Publication-style routing figure with a tighter crop and reduced clutter.

    The default layout is intentionally minimal:
    - faint background network
    - highlighted route
    - source/destination labels
    - no legend
    - no on-plot info box
    """
    G = build_graph(edges_df)
    pos = dict(pos)

    for n in G.nodes():
        if int(n) not in pos:
            pos[int(n)] = (0.0, 0.0)

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # ---------------------------------------------------------------------
    # Background network
    # ---------------------------------------------------------------------
    if show_background:
        by_mode = {}
        for u, v in G.edges():
            mode = G[u][v].get("mode", "road")
            by_mode.setdefault(mode, []).append((u, v))

        for mode, edgelist in by_mode.items():
            style = MODE_STYLE.get(mode, MODE_STYLE["road"])
            _draw_edge_collection(
                ax,
                edgelist,
                pos,
                color=style["color"],
                width=style["lw"],
                alpha=style["alpha"],
                zorder=1
            )

    bg_x, bg_y = [], []
    for n in G.nodes():
        x, y = _coord(pos, n)
        bg_x.append(x)
        bg_y.append(y)

    ax.scatter(
        bg_x, bg_y,
        s=3.2,
        c=NODE_STYLE["background"],
        alpha=0.18,
        linewidths=0,
        zorder=2
    )

    # ---------------------------------------------------------------------
    # Route layer
    # ---------------------------------------------------------------------
    path_edges, path_nodes = _route_edges_from_best_path(best_path)
    path_nodes = set(path_nodes)

    if path_edges:
        path_by_mode = {}
        for arc in best_path:
            if isinstance(arc, dict):
                u, v = int(arc["u"]), int(arc["v"])
                mode = str(arc.get("mode", "road"))
            else:
                if isinstance(arc, (tuple, list)) and len(arc) == 2:
                    u, v = int(arc[0]), int(arc[1])
                else:
                    continue
                mode = "road"
            path_by_mode.setdefault(mode, []).append((u, v))

        if not path_by_mode:
            path_by_mode = {"road": path_edges}

        for mode, edgelist in path_by_mode.items():
            route_color = ROUTE_STYLE.get(mode, ROUTE_STYLE["road"])
            _draw_edge_collection(
                ax,
                edgelist,
                pos,
                color="white",
                width=4.2,
                alpha=1.0,
                zorder=3
            )
            _draw_edge_collection(
                ax,
                edgelist,
                pos,
                color=route_color,
                width=2.15,
                alpha=1.0,
                zorder=4
            )

    path_x, path_y = [], []
    for n in path_nodes:
        x, y = _coord(pos, n)
        path_x.append(x)
        path_y.append(y)

    if path_x:
        ax.scatter(
            path_x,
            path_y,
            s=15,
            c="#334155",
            edgecolors="white",
            linewidths=0.6,
            alpha=1.0,
            zorder=5
        )

    # ---------------------------------------------------------------------
    # Source / destination terminals
    # ---------------------------------------------------------------------
    sx, sy = _coord(pos, source)
    dx, dy = _coord(pos, dest)

    ax.scatter([sx], [sy], s=116, c=NODE_STYLE["source"], edgecolors="white", linewidths=1.15, zorder=7)
    ax.scatter([sx], [sy], s=230, c="none", edgecolors=NODE_STYLE["source"], linewidths=0.75, alpha=0.30, zorder=6)

    ax.scatter([dx], [dy], s=116, c=NODE_STYLE["dest"], edgecolors="white", linewidths=1.15, zorder=7)
    ax.scatter([dx], [dy], s=230, c="none", edgecolors=NODE_STYLE["dest"], linewidths=0.75, alpha=0.30, zorder=6)

    source_name = _safe_name(source, nodes_df=nodes_df)
    dest_name = _safe_name(dest, nodes_df=nodes_df)

    # ---------------------------------------------------------------------
    # Viewport first, then place labels based on the final frame.
    # ---------------------------------------------------------------------
    if zoom_to_route and path_nodes:
        xs = np.array(path_x + [sx, dx], dtype=float)
        ys = np.array(path_y + [sy, dy], dtype=float)

        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())

        x_span = max(xmax - xmin, 1e-6)
        y_span = max(ymax - ymin, 1e-6)

        # Slightly tighter horizontal framing keeps the figure proportionate.
        ax.set_xlim(xmin - x_span * padding * 0.85, xmax + x_span * padding * 0.85)
        ax.set_ylim(ymin - y_span * padding * 1.00, ymax + y_span * padding * 1.00)
    else:
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # Labels are placed after bounds are known.
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    sdx, sdy, sha, sva = _label_offsets(sx, sy, xmin, xmax, ymin, ymax, kind="terminal")
    ddx, ddy, dha, dva = _label_offsets(dx, dy, xmin, xmax, ymin, ymax, kind="terminal")

    # Nudge labels away from each other when source and destination are close.
    terminal_dist = float(np.hypot(dx - sx, dy - sy))
    if terminal_dist < max(xmax - xmin, ymax - ymin) * 0.22:
        if sx <= dx:
            sdx, ddx = -18, 12
            sha, dha = "right", "left"
        else:
            sdx, ddx = 12, -18
            sha, dha = "left", "right"
        sdy, ddy = 12, -14
        sva, dva = "bottom", "top"

    _add_label(ax, sx, sy, source_name, NODE_STYLE["source"], dx=sdx, dy=sdy, ha=sha, va=sva)
    _add_label(ax, dx, dy, dest_name, NODE_STYLE["dest"], dx=ddx, dy=ddy, ha=dha, va=dva)

    # ---------------------------------------------------------------------
    # Optional profile box (off by default)
    # ---------------------------------------------------------------------
    if show_profile_box:
        total_hops = max(len(path_edges), 0)
        info_lines = [
            "NETWORK PROFILE",
            "────────────────",
            f"Source : {source_name}",
            f"Target : {dest_name}",
            f"Hops   : {total_hops}",
        ]

        if metadata_metrics:
            info_lines.extend([
                "",
                "WEATHER IMPACT",
                "────────────────",
                *_format_weather_section(metadata_metrics)
            ])

        info_text = "\n".join(info_lines)

        panel_props = dict(
            boxstyle="round,pad=0.45",
            facecolor=NODE_STYLE["panel_bg"],
            edgecolor=NODE_STYLE["panel_border"],
            linewidth=0.85,
            alpha=0.98
        )

        fig.text(
            0.985, 0.985,
            info_text,
            fontsize=6.8,
            fontfamily="serif",
            va="top",
            ha="right",
            bbox=panel_props,
            zorder=10
        )

    # ---------------------------------------------------------------------
    # Minimal legend (off by default)
    # ---------------------------------------------------------------------
    if show_legend:
        legend_handles = [
            Line2D([0], [0], color=ROUTE_STYLE["road"], lw=2.1, label="Optimal route"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=NODE_STYLE["source"],
                   markeredgecolor="white", markersize=6, label="Origin"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=NODE_STYLE["dest"],
                   markeredgecolor="white", markersize=6, label="Destination"),
        ]
        leg = ax.legend(
            handles=legend_handles,
            loc="lower left",
            bbox_to_anchor=(0.02, 0.02),
            frameon=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor=NODE_STYLE["panel_border"],
            borderpad=0.42,
            handlelength=1.7
        )
        leg.set_zorder(11)

    if title:
        ax.set_title(title, fontsize=9.2, pad=7, fontweight="semibold")

    plt.tight_layout()

    if save_path:
        plt.savefig(
            save_path,
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none"
        )

    plt.show()
