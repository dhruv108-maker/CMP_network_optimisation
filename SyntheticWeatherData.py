import pandas as pd
import requests

latitude = 34.5
longitude = 74.0

url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={latitude}"
    f"&longitude={longitude}"
    "&start_date=2015-01-01"
    "&end_date=2025-12-31"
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

data = requests.get(url).json()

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

weather_df["date"] = pd.to_datetime(weather_df["date"])
weather_df["month"] = weather_df["date"].dt.month
weather_df["season"] = weather_df["month"] % 12 // 3

weather_df.to_csv('weather_data.csv')