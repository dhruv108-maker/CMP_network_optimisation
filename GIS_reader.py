import geopandas as gpd
import pandas as pd
from geopy.distance import geodesic
from shapely.geometry import LineString, MultiLineString

INPUT_FILE = "data/GIS/WB/Geojson/export.geojson"

# ~10m snapping tolerance
ROUND_DIGITS = 4

node_map = {}
edges = []


def normalize_coord(coord):
    return (
        round(coord[0], ROUND_DIGITS),
        round(coord[1], ROUND_DIGITS)
    )


def get_node(coord):
    coord = normalize_coord(coord)

    if coord not in node_map:
        node_map[coord] = len(node_map)

    return node_map[coord]


gdf = gpd.read_file(INPUT_FILE)
print(gdf)

# explode MultiLineStrings
gdf = gdf.explode(index_parts=False)

for _, row in gdf.iterrows():

    geom = row.geometry

    if geom is None:
        continue

    if not isinstance(geom, LineString):
        continue

    coords = list(geom.coords)

    if len(coords) < 2:
        continue

    highway = str(row.get("highway", "road"))

    if "motorway" in highway:
        speed = 80
    elif "trunk" in highway:
        speed = 70
    elif "primary" in highway:
        speed = 60
    elif "secondary" in highway:
        speed = 50
    elif "tertiary" in highway:
        speed = 40
    else:
        speed = 35

    for i in range(len(coords) - 1):

        start = coords[i]
        end = coords[i + 1]

        u = get_node(start)
        v = get_node(end)

        distance_km = geodesic(
            (start[1], start[0]),
            (end[1], end[0])
        ).km

        if distance_km <= 0:
            continue

        travel_time = distance_km / speed

        edge = {
            "u": u,
            "v": v,
            "key": 0,
            "mode": "road",
            "distance_km": distance_km,
            "travel_time_hr": travel_time,
            "cost": distance_km * 0.55,
            "co2_kg": distance_km * 0.20
        }

        edges.append(edge)

        # bidirectional road
        edges.append({
            **edge,
            "u": v,
            "v": u
        })

edges_df = pd.DataFrame(edges)

edges_df.to_csv("edges.csv", index=False)

nodes_df = pd.DataFrame([
    {
        "node_id": idx,
        "lon": coord[0],
        "lat": coord[1]
    }
    for coord, idx in node_map.items()
])

nodes_df.to_csv("nodes.csv", index=False)

print(f"Nodes: {len(nodes_df)}")
print(f"Edges: {len(edges_df)}")

print("Saved:")
print("nodes.csv")
print("edges.csv")