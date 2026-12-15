"""Audit a Delhi AVL archive and reconstruct consecutive GPS-ping traversals.

This is an ingestion stage, not a road-map matcher. Each output row is an
observed vehicle-trip movement between consecutive AVL pings. It must not be
described as a named-road-edge traversal until map matching is performed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
ALIASES = {
    "trip_id": {"trip_id", "tripid", "trip"},
    "route_id": {"route_id", "routeid", "route"},
    "timestamp": {"timestamp", "unix_timestamp", "epoch", "ts"},
    "lat": {"lat", "latitude"},
    "lon": {"lng", "lon", "longitude", "long"},
    "vehicle_id": {"vehicle_id", "vehicleid", "vehicle", "bus_id", "busid"},
    "time_text": {"time", "datetime", "date_time", "timestamp_text"},
}


def normalize_columns(columns):
    normalized = {str(c).strip().lower(): str(c) for c in columns}
    found = {}
    for target, choices in ALIASES.items():
        for name, original in normalized.items():
            if name in choices:
                found[target] = original
                break
    required = {"trip_id", "timestamp", "lat", "lon"}
    missing = required.difference(found)
    if missing:
        raise ValueError(
            f"vehicle_feed schema lacks {sorted(missing)}; actual columns={list(columns)}"
        )
    return found


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def iter_daily_databases(archive: Path):
    with zipfile.ZipFile(archive) as zf:
        members = [n for n in zf.namelist()
                   if n.lower().endswith((".db", ".sqlite", ".sqlite3"))]
        if not members:
            raise ValueError("No daily SQLite databases found inside archive")
        yield zf, members


def process_archive(archive_path: str, output_csv: str, audit_json: str,
                    max_gap_seconds: int = 600):
    archive = Path(archive_path)
    output = Path(output_csv)
    audit = {
        "archive": archive.name,
        "source": "Delhi Open Transit Data historical AVL archive, via IIIT-Delhi Zenodo",
        "timezone": "Asia/Kolkata",
        "daily_databases": [],
        "rows_written": 0,
        "limitations": [
            "Consecutive AVL pings are trajectory segments, not map-matched road edges.",
            "GPS feed staleness and day-boundary discrepancies require auditing.",
            "No actual travel time is inferred from timetable data; elapsed time is between observed pings.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "service_date", "trip_id", "route_id", "vehicle_id",
        "start_timestamp_utc", "end_timestamp_utc",
        "start_time_ist", "end_time_ist",
        "start_lat", "start_lon", "end_lat", "end_lon",
        "midpoint_lat", "midpoint_lon", "distance_km",
        "actual_time_min", "observed_speed_kmh",
        "link_key",
    ]

    with output.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        with zipfile.ZipFile(archive) as zf:
            members = sorted(
                n for n in zf.namelist()
                if n.lower().endswith((".db", ".sqlite", ".sqlite3"))
            )
            if not members:
                raise ValueError("No daily SQLite databases found inside archive")
            with tempfile.TemporaryDirectory(prefix="delhi_avl_") as tmp:
                for index, member in enumerate(members, start=1):
                    local_db = Path(tmp) / f"day_{index}.db"
                    with zf.open(member) as src, local_db.open("wb") as dst:
                        while True:
                            chunk = src.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)

                    con = sqlite3.connect(str(local_db))
                    try:
                        tables = {
                            row[0] for row in con.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            )
                        }
                        if "vehicle_feed" not in tables:
                            audit["daily_databases"].append({
                                "member": member, "status": "SKIPPED_NO_vehicle_feed"
                            })
                            continue
                        columns = [
                            row[1] for row in con.execute(
                                "PRAGMA table_info(vehicle_feed)"
                            )
                        ]
                        col = normalize_columns(columns)
                        selected = list(dict.fromkeys(col.values()))
                        sql = "SELECT " + ", ".join(
                            '"' + c.replace('"', '""') + '"' for c in selected
                        ) + " FROM vehicle_feed"
                        raw = con.execute(sql).fetchall()
                        idx = {name: selected.index(original)
                               for name, original in col.items()}
                        pings = []
                        for row in raw:
                            try:
                                trip = str(row[idx["trip_id"]])
                                ts = float(row[idx["timestamp"]])
                                lat = float(row[idx["lat"]])
                                lon = float(row[idx["lon"]])
                                route = str(row[idx["route_id"]]) if "route_id" in idx else ""
                                vehicle = str(row[idx["vehicle_id"]]) if "vehicle_id" in idx else ""
                                if not (math.isfinite(ts) and math.isfinite(lat)
                                        and math.isfinite(lon)
                                        and -90 <= lat <= 90 and -180 <= lon <= 180):
                                    continue
                                pings.append((trip, route, vehicle, ts, lat, lon))
                            except (TypeError, ValueError, IndexError):
                                continue

                        pings.sort(key=lambda x: (x[0], x[2], x[3]))
                        written = 0
                        for previous, current in zip(pings, pings[1:]):
                            trip1, route1, vehicle1, ts1, lat1, lon1 = previous
                            trip2, route2, vehicle2, ts2, lat2, lon2 = current
                            if (trip1 != trip2 or vehicle1 != vehicle2
                                    or route1 != route2):
                                continue
                            elapsed = ts2 - ts1
                            if elapsed < 15 or elapsed > max_gap_seconds:
                                continue
                            distance = haversine_km(lat1, lon1, lat2, lon2)
                            if distance < 0.03 or distance > 5.0:
                                continue
                            start_ist = datetime.fromtimestamp(
                                ts1, timezone.utc
                            ).astimezone(IST)
                            end_ist = datetime.fromtimestamp(
                                ts2, timezone.utc
                            ).astimezone(IST)
                            # 3-decimal coordinate cells define a reproducible
                            # GPS-link key, not a claim about road topology.
                            link_key = (
                                f"{lat1:.3f},{lon1:.3f}>"
                                f"{lat2:.3f},{lon2:.3f}"
                            )
                            writer.writerow({
                                "service_date": start_ist.date().isoformat(),
                                "trip_id": trip1,
                                "route_id": route1,
                                "vehicle_id": vehicle1,
                                "start_timestamp_utc": ts1,
                                "end_timestamp_utc": ts2,
                                "start_time_ist": start_ist.isoformat(),
                                "end_time_ist": end_ist.isoformat(),
                                "start_lat": lat1, "start_lon": lon1,
                                "end_lat": lat2, "end_lon": lon2,
                                "midpoint_lat": (lat1 + lat2) / 2,
                                "midpoint_lon": (lon1 + lon2) / 2,
                                "distance_km": distance,
                                "actual_time_min": elapsed / 60.0,
                                "observed_speed_kmh": distance / (elapsed / 3600.0),
                                "link_key": link_key,
                            })
                            written += 1
                        audit["rows_written"] += written
                        audit["daily_databases"].append({
                            "member": member,
                            "status": "PROCESSED",
                            "schema": columns,
                            "input_ping_rows": len(raw),
                            "valid_ping_rows": len(pings),
                            "trajectory_segments_written": written,
                        })
                    finally:
                        con.close()
                        local_db.unlink(missing_ok=True)

    Path(audit_json).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "rows_written": audit["rows_written"],
        "output_csv": str(output),
        "audit_json": str(audit_json),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True,
                        help="Path to *_19_corrected.zip from Zenodo")
    parser.add_argument("--output", default="delhi_avl_trajectory_segments.csv")
    parser.add_argument("--audit", default="delhi_avl_schema_audit.json")
    parser.add_argument("--max-gap-seconds", type=int, default=600)
    args = parser.parse_args()
    process_archive(args.archive, args.output, args.audit, args.max_gap_seconds)


if __name__ == "__main__":
    main()
