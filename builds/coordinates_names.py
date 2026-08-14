import pandas as pd
from geopy.geocoders import Nominatim
from functools import lru_cache

# ==========================================================
# LOAD NODE DATA
# ==========================================================

nodes_df = pd.read_csv(
    "data/GIS/WB/Layouts/nodes.csv"
)

nodes_df["node_id"] = nodes_df["node_id"].astype(int)

# ==========================================================
# GEOCODER
# ==========================================================

geolocator = Nominatim(
    user_agent="cmp_route_mapper_v2",
    timeout=10
)

# ==========================================================
# OPTIONAL KNOWN LANDMARKS
# ==========================================================

KNOWN_LOCATIONS = {
    "Kargil": (34.5601, 76.1262),
    "Drass": (34.4299, 75.7570),
    "Leh": (34.1526, 77.5771),
    "Sankoo": (34.2227, 76.1708),
    "Mulbekh": (34.3347, 76.8852),
    "Panikhar": (34.1020, 76.2640),
    # Core Siliguri Corridor
    "Siliguri": (26.7271, 88.3953),
    "New Jalpaiguri": (26.6826, 88.4467),
    "Bagdogra": (26.6997, 88.3206),
    "Sukna": (26.7866, 88.3896),

    # Northern Axis
    "Sevoke": (26.8990, 88.4704),
    "Odlabari": (26.8367, 88.6112),
    "Malbazar": (26.8645, 88.7427),

    # Eastern Axis
    "Jalpaiguri": (26.5435, 88.7205),
    "Mainaguri": (26.5627, 88.8198),
    "Dhupguri": (26.5884, 89.0076),
    "Falakata": (26.5196, 89.2043),
    "Hasimara": (26.7465, 89.3536),
    "Alipurduar": (26.4914, 89.5270),
    "New Alipurduar": (26.4836, 89.5367),

    # Bhutan Gateway
    "Jaigaon": (26.8477, 89.3756),
    "Phuentsholing": (26.8516, 89.3886),

    # Bangladesh Border Sector
    "Changrabandha": (26.6298, 88.9255),
    "Mekhliganj": (26.8577, 88.7435),
    "Hili Border Axis": (25.2844, 88.9965),

    # Western Side
    "Islampur": (26.2654, 88.1935),
    "Dalkhola": (25.8753, 87.8401),

    # Military / Logistics Nodes
    "Bagdogra Airport": (26.6812, 88.3286),
    "Hasimara Air Force Station": (26.6984, 89.3691),
    "Binnaguri Military Station": (26.7418, 89.0195),

    # Strategic Corridor Extremes
    "Western Corridor Entry": (26.2654, 88.1935),   # Islampur
    "Eastern Corridor Exit": (26.4914, 89.5270),    # Alipurduar

}
# ==========================================================
# CACHE
# ==========================================================

_location_cache = {}

# ==========================================================
# HELPER
# ==========================================================

def _extract_best_name(address):

    return (
        address.get("city")
        or address.get("town")
        or address.get("municipality")
        or address.get("village")
        or address.get("county")
        or address.get("state_district")
        or address.get("state")
        or None
    )

# ==========================================================
# MAIN FUNCTION
# ==========================================================

@lru_cache(maxsize=5000)
def get_location_name(node_id, nodes_dataframe=None):

    if nodes_dataframe is None:
        df = nodes_df
    else:
        df = nodes_dataframe

    row = df.loc[df["node_id"] == int(node_id)]

    if row.empty:
        return f"Node {node_id}"

    row = row.iloc[0]

    # ------------------------------------------------------
    # Prefer explicit dataset names
    # ------------------------------------------------------

    for col in [
        "name",
        "location_name",
        "place_name",
        "entity_name"
    ]:

        if col in row.index:

            value = row[col]

            if pd.notna(value):

                value = str(value).strip()

                if value:
                    return value

    lat = float(row["lat"])
    lon = float(row["lon"])

    cache_key = (round(lat, 5), round(lon, 5))

    if cache_key in _location_cache:
        return _location_cache[cache_key]

    # ------------------------------------------------------
    # Reverse Geocoding
    # ------------------------------------------------------

    try:


        # ------------------------------------------------------
        # CMP Priority Locations
        # ------------------------------------------------------

        from math import radians, sin, cos, sqrt, atan2

        for place_name, (plat, plon) in KNOWN_LOCATIONS.items():

            R = 6371.0

            dlat = radians(plat - lat)
            dlon = radians(plon - lon)

            a = (
                sin(dlat / 2) ** 2
                + cos(radians(lat))
                * cos(radians(plat))
                * sin(dlon / 2) ** 2
            )

            c = 2 * atan2(
                sqrt(a),
                sqrt(1 - a)
            )

            distance = R * c

            # Strong CMP snapping
            if place_name == "Kargil" and distance <= 20:
                return "Kargil"

            if place_name == "Drass" and distance <= 15:
                return "Drass"

            if place_name == "Sankoo" and distance <= 10:
                return "Sankoo"

            if place_name == "Mulbekh" and distance <= 10:
                return "Mulbekh"

        location = geolocator.reverse(
            (lat, lon),
            language="en",
            exactly_one=True
        )

        if location:

            address = location.raw.get(
                "address",
                {}
            )

            best_name = _extract_best_name(address)

            if best_name:

                _location_cache[cache_key] = best_name
                return best_name

    except Exception:
        pass

    # ------------------------------------------------------
    # Known region fallback
    # ------------------------------------------------------

    try:

        from math import radians
        from math import sin
        from math import cos
        from math import sqrt
        from math import atan2

        best_location = None
        best_distance = float("inf")

        for name, (plat, plon) in KNOWN_LOCATIONS.items():

            R = 6371.0

            dlat = radians(plat - lat)
            dlon = radians(plon - lon)

            a = (
                sin(dlat / 2) ** 2
                + cos(radians(lat))
                * cos(radians(plat))
                * sin(dlon / 2) ** 2
            )

            c = 2 * atan2(
                sqrt(a),
                sqrt(1 - a)
            )

            distance = R * c

            if distance < best_distance:
                best_distance = distance
                best_location = name

        if best_location:

            if best_distance < 10:
                result = best_location
            else:
                result = f"{best_location} Region"

            _location_cache[cache_key] = result
            return result

    except Exception:
        pass

    return f"Node {node_id}"