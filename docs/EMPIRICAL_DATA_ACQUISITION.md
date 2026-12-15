# Empirical AVL calibration data acquisition

## Selected source

Use the October 2019 Delhi Open Transit Data AVL archive published by IIIT-Delhi: https://zenodo.org/records/21738157

The Zenodo record describes daily SQLite databases with vehicle, route/trip, location, reported-speed and timestamp fields. The October archive is 1.8 GB. The complete July/October/November collection is 7.9 GB. Source records remain subject to Delhi Open Transit Data terms; the Zenodo deposit does not relicense them. Cite the archive DOI and Delhi Open Transit Data.

The TGSRTC alternative at https://github.com/reclaimchennai/tgsrtc was not selected for historical calibration: its published coverage file lists only 2026-11-11, insufficient for a chronological weather-model holdout.

## Download one month first

Download `oct_19_corrected.zip` from the Zenodo record. Do not download the full 7.9 GB collection yet. Verify the archive checksum against the Zenodo record before processing.

## Reconstruct observed trajectory intervals

From the repository root:

```powershell
python scripts/prepare_delhi_avl_observations.py `
  --archive "C:\path\to\oct_19_corrected.zip" `
  --output "data\external\delhi_avl_trajectory_segments.csv" `
  --audit "data\external\delhi_avl_schema_audit.json"
```

The script reads daily SQLite `vehicle_feed` tables, inventories their schemas, orders observations by trip and vehicle, and calculates elapsed time and great-circle displacement between consecutive GPS pings. It rejects implausible time gaps and displacements and writes a schema/row-count audit.

## Critical interpretation boundary

The output consists of observed GPS-to-GPS trajectory intervals. The coordinate-pair `link_key` is a reproducible spatial grouping key, not a map-matched road-edge identifier. The output is not yet suitable for claims about edge-specific road travel time. A separate map-matching step against a dated Delhi road network is required before calling these road-edge traversals.

The archive description warns that source-feed staleness and day-boundary discrepancies remain. Audit repeated timestamps, implausible speeds, long gaps, route/trip changes, and vehicle identity before modelling.

## Next required processing stages

1. Inspect `delhi_avl_schema_audit.json` and validate the selected columns.
2. Map-match each trajectory to a dated Delhi road network; split intervals that cross multiple road edges, or retain GPS-link intervals as a separate external calibration target with that limitation explicit.
3. Fetch Open-Meteo hourly archive variables for Delhi (28.6139, 77.2090) over the exact AVL observation dates, using Asia/Kolkata.
4. Match weather to each traversal midpoint and time interval. Do not use Kashmir/Siliguri/Lucknow weather for Delhi records.
5. Establish a dry-weather baseline by spatial link/edge and time-of-day, controlling for route, weekday, hour and vehicle where available.
6. Train only on observed traversals; hold out later dates. Report transfer limitations before applying coefficients to the Kashmir/Siliguri/Lucknow routing graphs.

Do not merge these external Delhi observations into the three target-city routing network as if they were local measurements. They provide external calibration evidence, not target-city validation.
