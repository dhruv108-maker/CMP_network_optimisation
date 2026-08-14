import json
import pickle
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
from geopy.distance import geodesic

# ==================================
# CONFIG
# ==================================

INPUT_FILE = "data/GIS/WB/Geojson/export.geojson" #siliguru

EDGE_FILE = "data/GIS/WB/Layouts/edges.csv"
NODE_FILE = "data/GIS/WB/Layouts/nodes.csv"
POS_FILE = "data/GIS/WB/Layouts/node_positions.pkl"

ROUND_DIGITS = 6

MODE_CONFIG = {
    "road": {"speed": 40, "cost": 40, "co2": 0.18},
    "rail": {"speed": 70, "cost": 25, "co2": 0.08},
    "air": {"speed": 500, "cost": 120, "co2": 0.60},
}

# ==================================
# HELPERS
# ==================================

def ensure_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def round_coord(coord, ndigits=ROUND_DIGITS):
    return (round(float(coord[0]), ndigits), round(float(coord[1]), ndigits))


def get_tag_value(row, key):
    """Read a tag from either a direct column or a nested tags field."""
    if key in row and pd.notna(row[key]):
        return row[key]

    tags = row.get("tags", None)
    if isinstance(tags, dict):
        return tags.get(key)

    if isinstance(tags, str):
        try:
            tags_obj = json.loads(tags)
            if isinstance(tags_obj, dict):
                return tags_obj.get(key)
        except Exception:
            pass

    return None


def detect_mode(row):
    """
    Prefer rail / air over road when multiple tags exist.
    """
    railway = get_tag_value(row, "railway")
    aeroway = get_tag_value(row, "aeroway")
    highway = get_tag_value(row, "highway")

    if pd.notna(railway) and railway is not None:
        return "rail"

    if pd.notna(aeroway) and aeroway is not None:
        return "air"

    if pd.notna(highway) and highway is not None:
        return "road"

    return "road"


def feature_name(row):
    name = get_tag_value(row, "name")
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return ""
    return str(name)


def feature_kind(row, mode):
    """
    Used only for nodes.csv metadata.
    """
    railway = get_tag_value(row, "railway")
    aeroway = get_tag_value(row, "aeroway")
    highway = get_tag_value(row, "highway")

    if pd.notna(railway) and railway is not None:
        return "rail_station_or_rail_node"
    if pd.notna(aeroway) and aeroway is not None:
        return "air_node"
    if pd.notna(highway) and highway is not None:
        return "road_node"
    return f"{mode}_node"


def line_length_km(coords):
    total = 0.0
    for i in range(len(coords) - 1):
        lon1, lat1 = coords[i]
        lon2, lat2 = coords[i + 1]
        total += geodesic((lat1, lon1), (lat2, lon2)).km
    return total


# ==================================
# LOAD GEOJSON
# ==================================

gdf = gpd.read_file(INPUT_FILE)
print("Features:", len(gdf))
print("Columns:", list(gdf.columns))

# ==================================
# FIRST PASS: BUILD RAW TOPOLOGY PER FEATURE
# ==================================
#
# We keep the logic simple and correct:
# - LineString / MultiLineString => network edges
# - Point / MultiPoint => saved as nodes only
# - modes detected from tags/columns
#
# Then we collapse degree-2 chains while keeping mode consistency.
#

raw_graph = nx.Graph()

point_nodes_meta = []
point_coords_seen = set()

for _, row in gdf.iterrows():
    geom = row.geometry
    if geom is None:
        continue

    mode = detect_mode(row)
    name = feature_name(row)

    # --------------------------
    # Point / MultiPoint features
    # --------------------------
    if geom.geom_type == "Point":
        coord = round_coord((geom.x, geom.y))
        point_coords_seen.add(coord)
        point_nodes_meta.append(
            {
                "coord": coord,
                "mode": mode,
                "kind": feature_kind(row, mode),
                "name": name,
            }
        )
        continue

    if geom.geom_type == "MultiPoint":
        for pt in geom.geoms:
            coord = round_coord((pt.x, pt.y))
            point_coords_seen.add(coord)
            point_nodes_meta.append(
                {
                    "coord": coord,
                    "mode": mode,
                    "kind": feature_kind(row, mode),
                    "name": name,
                }
            )
        continue

    # --------------------------
    # LineString / MultiLineString
    # --------------------------
    if geom.geom_type == "LineString":
        line_parts = [geom]
    elif geom.geom_type == "MultiLineString":
        line_parts = list(geom.geoms)
    else:
        continue

    for line in line_parts:
        coords = list(line.coords)
        if len(coords) < 2:
            continue

        for i in range(len(coords) - 1):
            p1 = round_coord(coords[i])
            p2 = round_coord(coords[i + 1])

            dist = geodesic((p1[1], p1[0]), (p2[1], p2[0])).km

            # if an edge already exists between p1 and p2, keep the shorter one
            if raw_graph.has_edge(p1, p2):
                existing = raw_graph[p1][p2]
                if dist < existing["distance_km"]:
                    raw_graph[p1][p2].update(
                        distance_km=dist,
                        mode=mode,
                        name=name,
                    )
            else:
                raw_graph.add_edge(
                    p1,
                    p2,
                    distance_km=dist,
                    mode=mode,
                    name=name,
                )

print("Raw Nodes:", raw_graph.number_of_nodes())
print("Raw Edges:", raw_graph.number_of_edges())

# ==================================
# FIND JUNCTIONS
# ==================================
# A junction is:
# - an endpoint / branch point (degree != 2)
# - a node where incident modes differ
# - any explicit point feature (station / aerodrome / named point)
# ==================================

def incident_modes(G, node):
    modes = set()
    for nbr in G.neighbors(node):
        modes.add(G[node][nbr]["mode"])
    return modes


junctions = set()
for node in raw_graph.nodes():
    deg = raw_graph.degree(node)
    modes = incident_modes(raw_graph, node)

    if deg != 2:
        junctions.add(node)
    elif len(modes) != 1:
        junctions.add(node)

# add explicit point features as nodes too
for item in point_nodes_meta:
    junctions.add(item["coord"])

print("Junctions / important nodes:", len(junctions))

# ==================================
# NODE IDS
# ==================================

node_map = {node: idx for idx, node in enumerate(sorted(junctions))}

# Merge metadata for point nodes
node_meta = {
    coord: {"mode": "", "kind": "", "name": ""}
    for coord in node_map.keys()
}

for item in point_nodes_meta:
    coord = item["coord"]
    if coord in node_meta:
        node_meta[coord]["mode"] = item["mode"]
        node_meta[coord]["kind"] = item["kind"]
        node_meta[coord]["name"] = item["name"]

# ==================================
# SAVE NODES + POSITIONS
# ==================================

nodes_data = []
pos = {}

for coord, idx in node_map.items():
    lon, lat = coord
    meta = node_meta.get(coord, {"mode": "", "kind": "", "name": ""})

    nodes_data.append(
        {
            "node_id": idx,
            "lon": lon,
            "lat": lat,
            "mode": meta["mode"],
            "kind": meta["kind"],
            "name": meta["name"],
        }
    )

    pos[idx] = (lon, lat)

nodes_df = pd.DataFrame(nodes_data).sort_values("node_id").reset_index(drop=True)

ensure_dir(NODE_FILE)
ensure_dir(POS_FILE)
ensure_dir(EDGE_FILE)

nodes_df.to_csv(NODE_FILE, index=False)

with open(POS_FILE, "wb") as f:
    pickle.dump(pos, f)

print("Saved:", NODE_FILE)
print("Saved:", POS_FILE)

# ==================================
# COLLAPSE CHAINS BY MODE
# ==================================
# Collapse only along same-mode paths between junctions.
# This keeps the network smaller without mixing road/rail/air.
# ==================================

MODE_CONFIG = {
    "road": {"speed": 40, "cost": 40, "co2": 0.18},
    "rail": {"speed": 70, "cost": 25, "co2": 0.08},
    "air": {"speed": 500, "cost": 120, "co2": 0.60},
}

visited = set()
edges = []


def get_edge_data(u, v):
    """Return edge attrs for raw graph between u and v."""
    return raw_graph[u][v]


for start in sorted(junctions):
    if start not in raw_graph:
        continue
    for nbr in raw_graph.neighbors(start):
        if (start, nbr) in visited:
            continue

        first_edge = get_edge_data(start, nbr)
        chain_mode = first_edge["mode"]
        path_dist = 0.0

        prev = start
        current = nbr

        # traverse same-mode degree-2 chain
        while True:
            edge_data = get_edge_data(prev, current)
            if edge_data["mode"] != chain_mode:
                break

            path_dist += edge_data["distance_km"]

            if current in junctions:
                break

            next_nodes = [x for x in raw_graph.neighbors(current) if x != prev]
            if not next_nodes:
                break

            # if there are multiple options and not all same-mode, stop
            next_node = next_nodes[0]
            next_edge = get_edge_data(current, next_node)
            if next_edge["mode"] != chain_mode:
                break

            prev, current = current, next_node

        visited.add((start, nbr))
        visited.add((nbr, start))

        u = node_map[start]
        v = node_map[current]

        cfg = MODE_CONFIG.get(chain_mode, MODE_CONFIG["road"])

        edge = {
            "u": u,
            "v": v,
            "key": 0,
            "mode": chain_mode,
            "distance_km": round(path_dist, 4),
            "travel_time_hr": round(path_dist / cfg["speed"], 4),
            "cost": round(path_dist * cfg["cost"], 2),
            "co2_kg": round(path_dist * cfg["co2"], 4),
        }

        edges.append(edge)

        # add reverse edge for routing
        edges.append(
            {
                **edge,
                "u": v,
                "v": u,
            }
        )

# ==================================
# SAVE EDGES
# ==================================

edges_df = pd.DataFrame(edges).drop_duplicates(
    subset=["u", "v", "mode", "distance_km"]
).reset_index(drop=True)

edges_df.to_csv(EDGE_FILE, index=False)

print()
print("Saved:", EDGE_FILE)
print("Nodes:", len(nodes_df))
print("Edges:", len(edges_df))
print("Mode distribution:")
print(edges_df["mode"].value_counts(dropna=False))
print(edges_df.head())