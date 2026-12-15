# # import pandas as pd
# # import requests

# # latitude = 34.5
# # longitude = 74.0

# # url = (
# #     "https://archive-api.open-meteo.com/v1/archive?"
# #     f"latitude={latitude}"
# #     f"&longitude={longitude}"
# #     "&start_date=2015-01-01"
# #     "&end_date=2025-12-31"
# #     "&daily="
# #     "temperature_2m_max,"
# #     "temperature_2m_min,"
# #     "temperature_2m_mean,"
# #     "precipitation_sum,"
# #     "rain_sum,"
# #     "snowfall_sum,"
# #     "precipitation_hours,"
# #     "wind_speed_10m_max,"
# #     "wind_gusts_10m_max,"
# #     "shortwave_radiation_sum,"
# #     "et0_fao_evapotranspiration"
# #     "&timezone=auto"
# # )

# # data = requests.get(url).json()

# # weather_df = pd.DataFrame({
# #     "date": data["daily"]["time"],
# #     "temp_mean_c": data["daily"]["temperature_2m_mean"],
# #     "temp_max_c": data["daily"]["temperature_2m_max"],
# #     "temp_min_c": data["daily"]["temperature_2m_min"],
# #     "precip_mm": data["daily"]["precipitation_sum"],
# #     "rain_mm": data["daily"]["rain_sum"],
# #     "snowfall_cm": data["daily"]["snowfall_sum"],
# #     "precip_hours": data["daily"]["precipitation_hours"],
# #     "wind_speed_kmh": data["daily"]["wind_speed_10m_max"],
# #     "wind_gust_kmh": data["daily"]["wind_gusts_10m_max"],
# #     "solar_radiation": data["daily"]["shortwave_radiation_sum"],
# #     "evapotranspiration": data["daily"]["et0_fao_evapotranspiration"]
# # })

# # weather_df["date"] = pd.to_datetime(weather_df["date"])
# # weather_df["month"] = weather_df["date"].dt.month
# # weather_df["season"] = weather_df["month"] % 12 // 3

# # weather_df.to_csv('weather_data.csv')




# import pandas as pd
# import requests

# # =========================================================
# # CONFIGURATION
# # =========================================================

# START_DATE = "2015-01-01"
# END_DATE = "2025-12-31"

# locations = {
#     "Kashmir": {
#         "latitude": 34.5,
#         "longitude": 74.0
#     },
#     "Siliguri": {
#         "latitude": 26.7,
#         "longitude": 88.4
#     }
# }

# # =========================================================
# # FETCH WEATHER DATA
# # =========================================================

# all_weather = []

# for location, coords in locations.items():

#     latitude = coords["latitude"]
#     longitude = coords["longitude"]

#     url = (
#         "https://archive-api.open-meteo.com/v1/archive?"
#         f"latitude={latitude}"
#         f"&longitude={longitude}"
#         f"&start_date={START_DATE}"
#         f"&end_date={END_DATE}"
#         "&daily="
#         "temperature_2m_max,"
#         "temperature_2m_min,"
#         "temperature_2m_mean,"
#         "precipitation_sum,"
#         "rain_sum,"
#         "snowfall_sum,"
#         "precipitation_hours,"
#         "wind_speed_10m_max,"
#         "wind_gusts_10m_max,"
#         "shortwave_radiation_sum,"
#         "et0_fao_evapotranspiration"
#         "&timezone=auto"
#     )

#     response = requests.get(url, timeout=30)
#     response.raise_for_status()

#     data = response.json()

#     weather_df = pd.DataFrame({
#         "date": data["daily"]["time"],
#         "temp_mean_c": data["daily"]["temperature_2m_mean"],
#         "temp_max_c": data["daily"]["temperature_2m_max"],
#         "temp_min_c": data["daily"]["temperature_2m_min"],
#         "precip_mm": data["daily"]["precipitation_sum"],
#         "rain_mm": data["daily"]["rain_sum"],
#         "snowfall_cm": data["daily"]["snowfall_sum"],
#         "precip_hours": data["daily"]["precipitation_hours"],
#         "wind_speed_kmh": data["daily"]["wind_speed_10m_max"],
#         "wind_gust_kmh": data["daily"]["wind_gusts_10m_max"],
#         "solar_radiation": data["daily"]["shortwave_radiation_sum"],
#         "evapotranspiration": data["daily"]["et0_fao_evapotranspiration"]
#     })

#     # Location metadata
#     weather_df["location"] = location
#     weather_df["latitude"] = latitude
#     weather_df["longitude"] = longitude

#     # Date features
#     weather_df["date"] = pd.to_datetime(weather_df["date"])
#     weather_df["month"] = weather_df["date"].dt.month

#     # 0 = Winter, 1 = Spring, 2 = Summer, 3 = Autumn
#     weather_df["season"] = (weather_df["month"] % 12) // 3

#     all_weather.append(weather_df)

# # =========================================================
# # COMBINE BOTH LOCATIONS
# # =========================================================

# weather_data = pd.concat(
#     all_weather,
#     ignore_index=True
# )

# # Sort chronologically by location
# weather_data = weather_data.sort_values(
#     ["location", "date"]
# ).reset_index(drop=True)

# # =========================================================
# # SAVE
# # =========================================================

# weather_data.to_csv(
#     "weather_data.csv",
#     index=False
# )

# # =========================================================
# # SUMMARY
# # =========================================================

# print("Weather dataset created successfully.")
# print(f"Total rows: {len(weather_data)}")

# print("\nRows per location:")
# print(weather_data["location"].value_counts())

# print("\nDate range:")
# print(weather_data["date"].min(), "to", weather_data["date"].max())

# print("\nSaved as: weather_data.csv")







"""
Weather data collection and feature engineering
Source: Open-Meteo Historical Weather API

Locations:
- Kashmir
- Siliguri
- Lucknow, Uttar Pradesh (additional Indo-Gangetic Plains point)

Important:
This script creates weather features, not observed transport-delay labels.
Do not use generated weather-severity values as actual delay targets.
"""

from pathlib import Path
import time
import requests
import numpy as np
import pandas as pd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# =========================================================
# CONFIGURATION
# =========================================================

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

# Thresholds are estimated only from this reference period.
# This avoids using later evaluation years to define thresholds.
REFERENCE_END_DATE = "2022-12-31"

OUTPUT_DIR = Path(".")

WEATHER_OUTPUT = OUTPUT_DIR / "weather_data.csv"
THRESHOLD_OUTPUT = OUTPUT_DIR / "weather_severity_thresholds.csv"
QUALITY_OUTPUT = OUTPUT_DIR / "weather_data_quality_report.csv"

API_URL = "https://archive-api.open-meteo.com/v1/archive"

LOCATIONS = {
    "Kashmir": {
        "latitude": 34.5,
        "longitude": 74.0,
        "timezone": "Asia/Kolkata",
    },
    "Siliguri": {
        "latitude": 26.7,
        "longitude": 88.4,
        "timezone": "Asia/Kolkata",
    },
    "Lucknow": {
        "latitude": 26.8467,
        "longitude": 80.9462,
        "timezone": "Asia/Kolkata",
    },
}

DAILY_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_mean",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "precipitation_hours",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "relative_humidity_2m_mean",
    "cloud_cover_mean",
    "pressure_msl_mean",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
    "weather_code",
]

# Weather variables with plausible transport relevance.
# Radiation and evapotranspiration are retained as context,
# but are not automatically treated as delay-causing variables.
SEVERITY_VARIABLES = [
    "precip_mm",
    "rain_mm",
    "wind_speed_kmh",
    "wind_gust_kmh",
    "snowfall_cm",
]

# Percentile levels for the reference distribution.
LOW_TAIL_VARIABLES = ["temp_min_c"]
HIGH_TAIL_VARIABLES = [
    "temp_max_c",
    "precip_mm",
    "rain_mm",
    "wind_speed_kmh",
    "wind_gust_kmh",
]

SEASON_NAMES = {
    0: "Winter",
    1: "Spring",
    2: "Summer",
    3: "Autumn",
}


# =========================================================
# HTTP SESSION WITH RETRIES
# =========================================================

def create_session():
    session = requests.Session()

    retry_strategy = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )

    adapter = HTTPAdapter(max_retries=retry_strategy)

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


SESSION = create_session()


# =========================================================
# FETCH DATA
# =========================================================

def fetch_location_weather(location, coordinates):

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": coordinates["timezone"],
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    response = SESSION.get(
        API_URL,
        params=params,
        timeout=(15, 120),
    )
    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(
            f"Open-Meteo error for {location}: "
            f"{payload.get('reason')}"
        )

    if "daily" not in payload:
        raise RuntimeError(
            f"Daily data missing for {location}"
        )

    daily = payload["daily"]

    if "time" not in daily:
        raise RuntimeError(
            f"Date field missing for {location}"
        )

    expected_variables = set(DAILY_VARIABLES)
    missing_variables = expected_variables - set(daily.keys())

    if missing_variables:
        raise RuntimeError(
            f"Missing API variables for {location}: "
            f"{sorted(missing_variables)}"
        )

    weather = pd.DataFrame(daily)

    weather = weather.rename(columns={
        "time": "date",
        "temperature_2m_mean": "temp_mean_c",
        "temperature_2m_max": "temp_max_c",
        "temperature_2m_min": "temp_min_c",
        "apparent_temperature_mean": "apparent_temp_mean_c",
        "precipitation_sum": "precip_mm",
        "rain_sum": "rain_mm",
        "snowfall_sum": "snowfall_cm",
        "wind_speed_10m_mean": "wind_speed_mean_kmh",
        "wind_speed_10m_max": "wind_speed_kmh",
        "wind_gusts_10m_max": "wind_gust_kmh",
        "relative_humidity_2m_mean": "humidity_mean_pct",
        "cloud_cover_mean": "cloud_cover_mean_pct",
        "pressure_msl_mean": "pressure_mean_hpa",
        "shortwave_radiation_sum": "solar_radiation_mj_m2",
        "et0_fao_evapotranspiration": "evapotranspiration_mm",
        "weather_code": "weather_code",
    })

    weather["date"] = pd.to_datetime(
        weather["date"],
        errors="raise",
    )

    weather["location"] = location
    weather["latitude"] = coordinates["latitude"]
    weather["longitude"] = coordinates["longitude"]

    # Retain API metadata for reproducibility.
    weather["api_elevation_m"] = payload.get("elevation")
    weather["api_timezone"] = payload.get("timezone")

    return weather


# =========================================================
# DATE AND WEATHER FEATURE ENGINEERING
# =========================================================

def engineer_calendar_features(df):

    df = df.copy()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["day_of_week"] = df["date"].dt.dayofweek

    # Meteorological seasons:
    # 0 = Winter, 1 = Spring, 2 = Summer, 3 = Autumn
    df["season"] = ((df["month"] % 12) // 3).astype(int)

    df["season_name"] = df["season"].map(SEASON_NAMES)

    # Cyclical encoding avoids treating December and January
    # as distant points in the annual cycle.
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )
    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    df["day_of_year_sin"] = np.sin(
        2 * np.pi * df["day_of_year"] / 365.25
    )
    df["day_of_year_cos"] = np.cos(
        2 * np.pi * df["day_of_year"] / 365.25
    )

    # Temperature range can represent large daily variation.
    df["temperature_range_c"] = (
        df["temp_max_c"] - df["temp_min_c"]
    )

    # A descriptive indicator, not a transport-delay label.
    df["rain_event"] = (
        df["rain_mm"].fillna(0) > 0
    ).astype(int)

    df["snow_event"] = (
        df["snowfall_cm"].fillna(0) > 0
    ).astype(int)

    return df


# =========================================================
# HISTORICAL LAGS AND ROLLING FEATURES
# =========================================================

def add_temporal_features(df):

    df = df.copy()
    df = df.sort_values(
        ["location", "date"]
    ).reset_index(drop=True)

    group = df.groupby("location", sort=False)

    lag_variables = [
        "precip_mm",
        "rain_mm",
        "snowfall_cm",
        "wind_speed_kmh",
        "wind_gust_kmh",
        "temp_mean_c",
    ]

    for column in lag_variables:
        for lag in [1, 3, 7]:
            df[f"{column}_lag_{lag}d"] = (
                group[column].shift(lag)
            )

    # Rolling windows use only previous days.
    # shift(1) prevents the current day's observation
    # from entering its own historical rolling feature.
    for column in [
        "precip_mm",
        "rain_mm",
        "snowfall_cm",
    ]:
        previous = group[column].shift(1)

        df[f"{column}_previous_3d_sum"] = (
            previous.groupby(df["location"])
            .rolling(3, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
        )

        df[f"{column}_previous_7d_sum"] = (
            previous.groupby(df["location"])
            .rolling(7, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
        )

    return df


# =========================================================
# LOCATION- AND SEASON-SPECIFIC THRESHOLDS
# =========================================================

def calculate_reference_thresholds(df):

    reference = df[
        df["date"] <= REFERENCE_END_DATE
    ].copy()

    if reference.empty:
        raise ValueError(
            "No observations in the threshold reference period."
        )

    rows = []

    for (location, season), group in reference.groupby(
        ["location", "season"]
    ):

        row = {
            "location": location,
            "season": season,
            "season_name": SEASON_NAMES[season],
            "reference_start": START_DATE,
            "reference_end": REFERENCE_END_DATE,
            "reference_count": len(group),
        }

        for column in HIGH_TAIL_VARIABLES:
            values = group[column].dropna()

            row[f"{column}_q90"] = values.quantile(0.90)
            row[f"{column}_q95"] = values.quantile(0.95)
            row[f"{column}_q99"] = values.quantile(0.99)

        for column in LOW_TAIL_VARIABLES:
            values = group[column].dropna()

            row[f"{column}_q01"] = values.quantile(0.01)
            row[f"{column}_q05"] = values.quantile(0.05)
            row[f"{column}_q10"] = values.quantile(0.10)

        rows.append(row)

    return pd.DataFrame(rows)


def apply_weather_severity(df, thresholds):

    df = df.merge(
        thresholds,
        on=["location", "season"],
        how="left",
        validate="many_to_one",
    )

    # Upper-tail weather severity.
    for column in HIGH_TAIL_VARIABLES:

        q95 = df[f"{column}_q95"]
        q99 = df[f"{column}_q99"]

        denominator = (q99 - q95).replace(0, np.nan)

        df[f"{column}_severity"] = (
            (df[column] - q95) / denominator
        ).clip(lower=0, upper=1)

        df[f"{column}_above_q95"] = (
            df[column] > q95
        ).astype(int)

    # Low-temperature severity.
    column = "temp_min_c"

    q01 = df[f"{column}_q01"]
    q05 = df[f"{column}_q05"]

    denominator = (q05 - q01).replace(0, np.nan)

    df["cold_temperature_severity"] = (
        (q05 - df[column]) / denominator
    ).clip(lower=0, upper=1)

    df["temp_min_c_below_q05"] = (
        df[column] < q05
    ).astype(int)

    # Keep raw snowfall as well. Snowfall percentiles can be
    # zero-inflated in locations with no regular snowfall.
    df["snowfall_log1p_cm"] = np.log1p(
        df["snowfall_cm"].clip(lower=0)
    )

    return df


# =========================================================
# DATA QUALITY REPORT
# =========================================================

def build_quality_report(df):

    expected_dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D",
    )

    report = []

    for location, group in df.groupby("location"):

        dates = pd.DatetimeIndex(
            group["date"].sort_values()
        )

        report.append({
            "location": location,
            "rows": len(group),
            "expected_rows": len(expected_dates),
            "missing_dates": len(
                expected_dates.difference(dates)
            ),
            "duplicate_dates": int(
                group["date"].duplicated().sum()
            ),
            "missing_cells": int(
                group.isna().sum().sum()
            ),
            "date_start": dates.min(),
            "date_end": dates.max(),
            "latitude": group["latitude"].iloc[0],
            "longitude": group["longitude"].iloc[0],
        })

    return pd.DataFrame(report)


# =========================================================
# MAIN
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_weather = []

    for location, coordinates in LOCATIONS.items():

        print(f"Fetching weather for {location}...")

        weather = fetch_location_weather(
            location,
            coordinates,
        )

        all_weather.append(weather)

        print(
            f"  Retrieved {len(weather)} daily observations."
        )

        time.sleep(1)

    # Combine locations.
    weather_data = pd.concat(
        all_weather,
        ignore_index=True,
    )

    weather_data = weather_data.sort_values(
        ["location", "date"]
    ).reset_index(drop=True)

    # Validate unique date-location pairs.
    if weather_data.duplicated(
        ["location", "date"]
    ).any():
        raise ValueError(
            "Duplicate location-date observations detected."
        )

    # Validate expected date coverage.
    expected_dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D",
    )

    for location in LOCATIONS:
        actual_dates = pd.DatetimeIndex(
            weather_data.loc[
                weather_data["location"] == location,
                "date",
            ]
        )

        missing_dates = expected_dates.difference(
            actual_dates
        )

        if len(missing_dates):
            raise ValueError(
                f"{location}: {len(missing_dates)} dates missing. "
                f"First missing dates: {list(missing_dates[:5])}"
            )

    # Check physically inconsistent observations.
    invalid_temperature = (
        (weather_data["temp_min_c"] > weather_data["temp_mean_c"])
        | (weather_data["temp_mean_c"] > weather_data["temp_max_c"])
    )

    if invalid_temperature.any():
        raise ValueError(
            "Temperature consistency validation failed."
        )

    if (
        weather_data["rain_mm"] > weather_data["precip_mm"] + 1e-6
    ).any():
        raise ValueError(
            "Rainfall exceeds total precipitation."
        )

    # Do not silently impute missing source observations.
    missing_counts = weather_data.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]

    if not missing_counts.empty:
        raise ValueError(
            "Missing weather values detected:\n"
            + missing_counts.to_string()
        )

    # Feature engineering.
    weather_data = engineer_calendar_features(
        weather_data
    )

    weather_data = add_temporal_features(
        weather_data
    )

    # Estimate thresholds from reference years only.
    thresholds = calculate_reference_thresholds(
        weather_data
    )

    weather_data = apply_weather_severity(
        weather_data,
        thresholds,
    )

    # Quality report.
    quality_report = build_quality_report(
        weather_data
    )

    # Save outputs.
    weather_data.to_csv(
        WEATHER_OUTPUT,
        index=False,
    )

    thresholds.to_csv(
        THRESHOLD_OUTPUT,
        index=False,
    )

    quality_report.to_csv(
        QUALITY_OUTPUT,
        index=False,
    )

    # Summary.
    print("\nDataset generated successfully.")
    print("=" * 55)

    print(f"Total rows: {len(weather_data)}")
    print(f"Total columns: {len(weather_data.columns)}")

    print("\nRows per location:")
    print(weather_data["location"].value_counts())

    print("\nDate range:")
    print(
        weather_data["date"].min(),
        "to",
        weather_data["date"].max(),
    )

    print("\nQuality report:")
    print(quality_report.to_string(index=False))

    print("\nOutput files:")
    print(WEATHER_OUTPUT.resolve())
    print(THRESHOLD_OUTPUT.resolve())
    print(QUALITY_OUTPUT.resolve())

    print("\nImportant:")
    print(
        "These outputs contain weather observations and "
        "derived features only. No actual transport-delay "
        "target has been generated."
    )


if __name__ == "__main__":
    main()
