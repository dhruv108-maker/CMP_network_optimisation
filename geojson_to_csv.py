import geopandas as gpd
import pandas as pd
import networkx as nx
import pickle
from geopy.distance import geodesic
from collections import Counter
from pathlib import Path

# ==================================
# CONFIG
# ==================================

INPUT_FILE = "data/GIS/Leh/Geojson/export.geojson"

EDGE_FILE = "data/GIS/Leh/Layouts/edges.csv"
NODE_FILE = "data/GIS/Leh/Layouts/nodes.csv"
POS_FILE = "data/GIS/Leh/Layouts/node_positions.pkl"

# Base pricing / emissions assumptions
FUEL_PRICE_PER_LITER = 95.0          # INR per liter
CO2_KG_PER_LITER_DIESEL = 2.68       # kg CO2 per liter diesel

# Default operational assumptions by transport mode
MODE_PARAMS = {
    "road": {
        "speed_kph": 38.0,
        "base_cost_per_km": 38.0,
        "fuel_l_per_km": 0.18,
    },
    "rail": {
        "speed_kph": 55.0,
        "base_cost_per_km": 26.0,
        "fuel_l_per_km": 0.10,
    },
    "air": {
        "speed_kph": 220.0,
        "base_cost_per_km": 120.0,
        "fuel_l_per_km": 0.55,
    },
}

# Road-class overrides for mountain networks
ROAD_CLASS_PARAMS = {
    "motorway":     {"speed_kph": 60.0, "base_cost_per_km": 32.0, "fuel_l_per_km": 0.14},
    "trunk":        {"speed_kph": 52.0, "base_cost_per_km": 36.0, "fuel_l_per_km": 0.16},
    "primary":      {"speed_kph": 45.0, "base_cost_per_km": 40.0, "fuel_l_per_km": 0.18},
    "secondary":    {"speed_kph": 38.0, "base_cost_per_km": 45.0, "fuel_l_per_km": 0.21},
    "tertiary":     {"speed_kph": 32.0, "base_cost_per_km": 52.0, "fuel_l_per_km": 0.24},
    "unclassified": {"speed_kph": 26.0, "base_cost_per_km": 60.0, "fuel_l_per_km": 0.28},
    "residential":  {"speed_kph": 24.0, "base_cost_per_km": 64.0, "fuel_l_per_km": 0.30},
    "service":      {"speed_kph": 20.0, "base_cost_per_km": 72.0, "fuel_l_per_km": 0.34},
    "track":        {"speed_kph": 16.0, "base_cost_per_km": 82.0, "fuel_l_per_km": 0.40},
}

# Terrain proxy based on latitude bands for the Leh / Ladakh corridor
def terrain_factor_from_lat(lat: float) -> float:
    if lat >= 34.80:
        return 1.45
    if lat >= 34.60:
        return 1.30
    if lat >= 34.45:
        return 1.18
    return 1.00


# ==================================
# HELPERS
# ==================================

def normalize_mode(row) -> str:
    railway = row.get("railway", None)
    aeroway = row.get("aeroway", None)
    highway = row.get("highway", None)

    if pd.notna(railway) and str(railway).strip():
        return "rail"
    if pd.notna(aeroway) and str(aeroway).strip():
        return "air"
    if pd.notna(highway) and str(highway).strip():
        return "road"
    return "road"


def normalize_road_class(row) -> str:
    highway = row.get("highway", None)
    railway = row.get("railway", None)
    aeroway = row.get("aeroway", None)

    if pd.notna(highway) and str(highway).strip():
        return str(highway).strip().lower()

    if pd.notna(railway) and str(railway).strip():
        return "rail"

    if pd.notna(aeroway) and str(aeroway).strip():
        return str(aeroway).strip().lower()

    return "road"


def get_mode_params(mode: str, road_class: str):
    base = MODE_PARAMS.get(mode, MODE_PARAMS["road"]).copy()
    road_override = ROAD_CLASS_PARAMS.get(road_class, None)
    if road_override and mode == "road":
        base.update(road_override)
    return base


def iter_lines(geom):
    if geom is None:
        return
    gtype = geom.geom_type
    if gtype == "LineString":
        yield geom
    elif gtype == "MultiLineString":
        for part in geom.geoms:
            if part is not None and part.geom_type == "LineString":
                yield part


def edge_key(a, b):
    return tuple(sorted((a, b)))


# ==================================
# LOAD GEOJSON
# ==================================

import os

os.environ["OGR_GEOMETRY_ACCEPT_UNCLOSED_RING"] = "YES"

gdf = gpd.read_file(INPUT_FILE)

print("Features:", len(gdf))

if gdf.empty:
    raise ValueError(f"No features found in {INPUT_FILE}")


# ==================================
# BUILD RAW GRAPH
# ==================================

G = nx.Graph()

for _, row in gdf.iterrows():
    geom = row.geometry
    if geom is None:
        continue

    mode = normalize_mode(row)
    road_class = normalize_road_class(row)
    params = get_mode_params(mode, road_class)

    feature_name = str(row.get("name", "")).strip() if row.get("name", None) is not None else ""
    feature_place = str(row.get("place", "")).strip() if row.get("place", None) is not None else ""

    for line in iter_lines(geom):
        coords = list(line.coords)
        if len(coords) < 2:
            continue

        for i in range(len(coords) - 1):
            p1 = (round(coords[i][0], 6), round(coords[i][1], 6))
            p2 = (round(coords[i + 1][0], 6), round(coords[i + 1][1], 6))

            dist = geodesic((p1[1], p1[0]), (p2[1], p2[0])).km
            mid_lat = (p1[1] + p2[1]) / 2.0
            terrain_factor = terrain_factor_from_lat(mid_lat)

            speed_kph = float(params["speed_kph"])
            base_cost_per_km = float(params["base_cost_per_km"])
            fuel_l_per_km = float(params["fuel_l_per_km"])

            travel_time_hr = (dist / speed_kph) * terrain_factor
            fuel_liters = dist * fuel_l_per_km * terrain_factor
            fuel_cost = fuel_liters * FUEL_PRICE_PER_LITER
            operational_cost = (dist * base_cost_per_km * terrain_factor) + fuel_cost
            co2_kg = fuel_liters * CO2_KG_PER_LITER_DIESEL

            existing = G.get_edge_data(p1, p2)
            if existing is None:
                G.add_edge(
                    p1,
                    p2,
                    distance_km=dist,
                    mode=mode,
                    road_class=road_class,
                    speed_kph=speed_kph,
                    base_cost_per_km=base_cost_per_km,
                    fuel_l_per_km=fuel_l_per_km,
                    terrain_factor=terrain_factor,
                    travel_time_hr=travel_time_hr,
                    fuel_liters=fuel_liters,
                    fuel_cost=fuel_cost,
                    cost=operational_cost,
                    co2_kg=co2_kg,
                    feature_name=feature_name,
                    feature_place=feature_place,
                )
            else:
                # Keep the lower distance if duplicate geometry pairs appear
                if dist < float(existing.get("distance_km", dist)):
                    G[p1][p2].update(
                        distance_km=dist,
                        mode=mode,
                        road_class=road_class,
                        speed_kph=speed_kph,
                        base_cost_per_km=base_cost_per_km,
                        fuel_l_per_km=fuel_l_per_km,
                        terrain_factor=terrain_factor,
                        travel_time_hr=travel_time_hr,
                        fuel_liters=fuel_liters,
                        fuel_cost=fuel_cost,
                        cost=operational_cost,
                        co2_kg=co2_kg,
                        feature_name=feature_name,
                        feature_place=feature_place,
                    )

print("Raw Nodes:", G.number_of_nodes())
print("Raw Edges:", G.number_of_edges())

from collections import Counter

degree_stats = Counter(
    deg for _, deg in G.degree()
)

print("\nDegree Distribution")
for deg, count in sorted(degree_stats.items()):
    print(f"Degree {deg}: {count}")


# ==================================
# FIND IMPORTANT NODES
# ==================================

# ==================================
# GRAPH CLEANING
# ==================================

# ==================================
# KEEP LARGEST COMPONENT
# ==================================



print("Largest component:")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())


# ==================================
# FIND IMPORTANT NODES
# ==================================

important_nodes = set()

for node in G.nodes():

    degree = G.degree(node)

    # True junctions
    if degree >= 3:
        important_nodes.add(node)
        continue

    # Strategic terminals only
    if degree == 1:

        longest_edge = max(
            G[node][nbr]["distance_km"]
            for nbr in G.neighbors(node)
        )

        if longest_edge >= 3.0:
            important_nodes.add(node)

# Handle pure cycles
for comp in nx.connected_components(G):

    comp_nodes = set(comp)

    if not (important_nodes & comp_nodes):

        highest_degree = max(
            comp_nodes,
            key=lambda n: G.degree(n)
        )

        important_nodes.add(highest_degree)

important_nodes = sorted(
    important_nodes,
    key=lambda n: (n[1], n[0])
)

print("Important Nodes:", len(important_nodes))

if not important_nodes:
    raise ValueError(
        "No important nodes found after simplification."
    )


# ==================================
# NODE IDS
# ==================================

node_map = {
    node: idx
    for idx, node in enumerate(important_nodes)
}


# ==================================
# SAVE NODES
# ==================================



nodes_data = []
for coord, idx in node_map.items():
    lon, lat = coord

    degree = G.degree(coord)

    if degree >= 4:
        node_type = "major_junction"
    elif degree == 3:
        node_type = "junction"
    elif degree == 1:
        node_type = "terminal"
    else:
        node_type = "connector"

    nodes_data.append({
        "node_id": idx,
        "lon": lon,
        "lat": lat,
        "degree": int(G.degree(coord)),
        "node_type": node_type
    })

nodes_df = pd.DataFrame(nodes_data).sort_values("node_id").reset_index(drop=True)

nodes_df.to_csv(NODE_FILE, index=False)
print("Saved:", NODE_FILE)


# ==================================
# SAVE POSITIONS
# ==================================

POS = {
    idx: (coord[0], coord[1])
    for coord, idx in node_map.items()
}

with open(POS_FILE, "wb") as f:
    pickle.dump(POS, f)

print("Saved:", POS_FILE)


# ==================================
# COLLAPSE CHAINS
# ==================================

edges = []
visited = set()

for start in important_nodes:
    for nbr in G.neighbors(start):
        ekey = edge_key(start, nbr)
        if ekey in visited:
            continue

        chain_nodes = [start, nbr]
        chain_segment_attrs = []

        prev = start
        current = nbr

        while True:
            d = G[prev][current]
            chain_segment_attrs.append(d)
            visited.add(edge_key(prev, current))

            if current in important_nodes:
                break

            next_nodes = [n for n in G.neighbors(current) if n != prev]

            if not next_nodes:
                break

            # Prefer the next node that has not already been consumed in this chain
            next_node = None
            for candidate in next_nodes:
                if edge_key(current, candidate) not in visited:
                    next_node = candidate
                    break

            if next_node is None:
                next_node = next_nodes[0]

            if next_node in chain_nodes:
                # Cycle protection
                break

            prev, current = current, next_node
            chain_nodes.append(current)

        # Ensure end node is representable
        if start not in node_map or current not in node_map:
            continue

        u = node_map[start]
        v = node_map[current]

        total_distance = 0.0
        total_time = 0.0
        total_cost = 0.0
        total_co2 = 0.0
        total_fuel = 0.0
        total_fuel_cost = 0.0

        mode_counts = Counter()
        class_counts = Counter()

        weighted_terrain_sum = 0.0
        weighted_speed_sum = 0.0

        for seg in chain_segment_attrs:
            seg_dist = float(seg.get("distance_km", 0.0))
            seg_time = float(seg.get("travel_time_hr", 0.0))
            seg_cost = float(seg.get("cost", 0.0))
            seg_co2 = float(seg.get("co2_kg", 0.0))
            seg_fuel = float(seg.get("fuel_liters", 0.0))
            seg_fuel_cost = float(seg.get("fuel_cost", 0.0))
            seg_terrain = float(seg.get("terrain_factor", 1.0))
            seg_speed = float(seg.get("speed_kph", 0.0))

            total_distance += seg_dist
            total_time += seg_time
            total_cost += seg_cost
            total_co2 += seg_co2
            total_fuel += seg_fuel
            total_fuel_cost += seg_fuel_cost

            weighted_terrain_sum += seg_dist * seg_terrain
            weighted_speed_sum += seg_dist * seg_speed

            mode_counts[str(seg.get("mode", "road"))] += 1
            class_counts[str(seg.get("road_class", "road"))] += 1

        avg_terrain = weighted_terrain_sum / total_distance if total_distance > 0 else 1.0
        avg_speed = weighted_speed_sum / total_distance if total_distance > 0 else 0.0

        dominant_mode = mode_counts.most_common(1)[0][0] if mode_counts else "road"
        dominant_class = class_counts.most_common(1)[0][0] if class_counts else "road"

        edge = {
            "u": u,
            "v": v,
            "key": 0,
            "mode": dominant_mode,
            "road_class": dominant_class,
            "distance_km": round(total_distance, 4),
            "travel_time_hr": round(total_time, 4),
            "cost": round(total_cost, 2),
            "fuel_liters": round(total_fuel, 4),
            "fuel_cost": round(total_fuel_cost, 2),
            "co2_kg": round(total_co2, 4),
            "terrain_factor": round(avg_terrain, 4),
            "avg_speed_kph": round(avg_speed, 4),
        }

        edges.append(edge)
        edges.append({
            **edge,
            "u": v,
            "v": u
        })

# ==================================
# SAVE EDGES
# ==================================

edges_df = pd.DataFrame(edges)

if edges_df.empty:
    raise ValueError("No edges were generated from the GeoJSON input.")

edges_df.to_csv(EDGE_FILE, index=False)

print()
print("Degree Distribution")

from collections import Counter

degree_stats = Counter(
    [deg for _, deg in G.degree()]
)

for deg, count in sorted(degree_stats.items()):
    print(f"Degree {deg}: {count}")

print()
print("Saved:", EDGE_FILE)
print("Nodes:", len(nodes_df))
print("Edges:", len(edges_df))
print("Modes:", edges_df["mode"].value_counts().to_dict())
print("Road classes:", edges_df["road_class"].value_counts().head(10).to_dict())