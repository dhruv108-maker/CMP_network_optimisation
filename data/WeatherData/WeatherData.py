# import pandas as pd
# import requests

# latitude = 34.5
# longitude = 74.0

# url = (
#     "https://archive-api.open-meteo.com/v1/archive?"
#     f"latitude={latitude}"
#     f"&longitude={longitude}"
#     "&start_date=2015-01-01"
#     "&end_date=2025-12-31"
#     "&daily="
#     "temperature_2m_max,"
#     "temperature_2m_min,"
#     "temperature_2m_mean,"
#     "precipitation_sum,"
#     "rain_sum,"
#     "snowfall_sum,"
#     "precipitation_hours,"
#     "wind_speed_10m_max,"
#     "wind_gusts_10m_max,"
#     "shortwave_radiation_sum,"
#     "et0_fao_evapotranspiration"
#     "&timezone=auto"
# )

# data = requests.get(url).json()

# weather_df = pd.DataFrame({
#     "date": data["daily"]["time"],
#     "temp_mean_c": data["daily"]["temperature_2m_mean"],
#     "temp_max_c": data["daily"]["temperature_2m_max"],
#     "temp_min_c": data["daily"]["temperature_2m_min"],
#     "precip_mm": data["daily"]["precipitation_sum"],
#     "rain_mm": data["daily"]["rain_sum"],
#     "snowfall_cm": data["daily"]["snowfall_sum"],
#     "precip_hours": data["daily"]["precipitation_hours"],
#     "wind_speed_kmh": data["daily"]["wind_speed_10m_max"],
#     "wind_gust_kmh": data["daily"]["wind_gusts_10m_max"],
#     "solar_radiation": data["daily"]["shortwave_radiation_sum"],
#     "evapotranspiration": data["daily"]["et0_fao_evapotranspiration"]
# })

# weather_df["date"] = pd.to_datetime(weather_df["date"])
# weather_df["month"] = weather_df["date"].dt.month
# weather_df["season"] = weather_df["month"] % 12 // 3

# weather_df.to_csv('weather_data.csv')




import pandas as pd
import requests

# =========================================================
# CONFIGURATION
# =========================================================

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

locations = {
    "Kashmir": {
        "latitude": 34.5,
        "longitude": 74.0
    },
    "Siliguri": {
        "latitude": 26.7,
        "longitude": 88.4
    }
}

# =========================================================
# FETCH WEATHER DATA
# =========================================================

all_weather = []

for location, coords in locations.items():

    latitude = coords["latitude"]
    longitude = coords["longitude"]

    url = (
        "https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={latitude}"
        f"&longitude={longitude}"
        f"&start_date={START_DATE}"
        f"&end_date={END_DATE}"
        "&daily="
        "temperature_2m_max,"
        "temperature_2m_min,"
        "temperature_2m_mean,"
        "precipitation_sum,"
        "rain_sum,"
        "snowfall_sum,"
        "precipitation_hours,"
        "wind_speed_10m_max,"
        "wind_gusts_10m_max,"
        "shortwave_radiation_sum,"
        "et0_fao_evapotranspiration"
        "&timezone=auto"
    )

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = response.json()

    weather_df = pd.DataFrame({
        "date": data["daily"]["time"],
        "temp_mean_c": data["daily"]["temperature_2m_mean"],
        "temp_max_c": data["daily"]["temperature_2m_max"],
        "temp_min_c": data["daily"]["temperature_2m_min"],
        "precip_mm": data["daily"]["precipitation_sum"],
        "rain_mm": data["daily"]["rain_sum"],
        "snowfall_cm": data["daily"]["snowfall_sum"],
        "precip_hours": data["daily"]["precipitation_hours"],
        "wind_speed_kmh": data["daily"]["wind_speed_10m_max"],
        "wind_gust_kmh": data["daily"]["wind_gusts_10m_max"],
        "solar_radiation": data["daily"]["shortwave_radiation_sum"],
        "evapotranspiration": data["daily"]["et0_fao_evapotranspiration"]
    })

    # Location metadata
    weather_df["location"] = location
    weather_df["latitude"] = latitude
    weather_df["longitude"] = longitude

    # Date features
    weather_df["date"] = pd.to_datetime(weather_df["date"])
    weather_df["month"] = weather_df["date"].dt.month

    # 0 = Winter, 1 = Spring, 2 = Summer, 3 = Autumn
    weather_df["season"] = (weather_df["month"] % 12) // 3

    all_weather.append(weather_df)

# =========================================================
# COMBINE BOTH LOCATIONS
# =========================================================

weather_data = pd.concat(
    all_weather,
    ignore_index=True
)

# Sort chronologically by location
weather_data = weather_data.sort_values(
    ["location", "date"]
).reset_index(drop=True)

# =========================================================
# SAVE
# =========================================================

weather_data.to_csv(
    "weather_data.csv",
    index=False
)

# =========================================================
# SUMMARY
# =========================================================

print("Weather dataset created successfully.")
print(f"Total rows: {len(weather_data)}")

print("\nRows per location:")
print(weather_data["location"].value_counts())

print("\nDate range:")
print(weather_data["date"].min(), "to", weather_data["date"].max())

print("\nSaved as: weather_data.csv")