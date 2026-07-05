"""
Fetches historical daily weather (temperature, rainfall, humidity) across
India using the free Open-Meteo API (no key needed).

Uses the expanded district list (data/processed/seed_districts.csv) if
available (see 00_extract_district_centroids.py), otherwise falls back to
the small 20-city list in config.py.

RESUMABLE: if interrupted, re-running skips locations already saved in
weather_all.csv, so it's safe to stop and restart on a large district list.

Run: python src/pipelines/02_fetch_weather.py
Output: data/raw/weather_all.csv
"""

import os
import sys
import re
import time
import requests
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR
from src.utils.locations import load_locations

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2023-01-01"
END_DATE = "2024-12-31"

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "windspeed_10m_max",
]

COMBINED_PATH = os.path.join(RAW_DATA_DIR, "weather_all.csv")


def safe_name(name):
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(name))


def fetch_weather_for_location(loc):
    params = {
        "latitude": loc["lat"],
        "longitude": loc["lon"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARS),
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    df = pd.DataFrame(data["daily"])
    df["city"] = loc["name"]
    df["state"] = loc["state"]
    df["lat"] = loc["lat"]
    df["lon"] = loc["lon"]
    return df


def get_already_fetched():
    if os.path.exists(COMBINED_PATH):
        existing = pd.read_csv(COMBINED_PATH)
        return set(existing["city"].unique()), existing
    return set(), None


def main():
    locations = load_locations()
    already_done, existing_df = get_already_fetched()

    if already_done:
        print(f"Resuming: {len(already_done)} locations already fetched, skipping those.\n")

    new_dfs = []
    for loc in locations:
        if loc["name"] in already_done:
            continue

        print(f"Fetching weather for {loc['name']} ({loc['state']})...")
        try:
            df = fetch_weather_for_location(loc)
            new_dfs.append(df)
            print(f"  -> {len(df)} rows")
        except Exception as e:
            print(f"  -> FAILED for {loc['name']}: {e}")
        time.sleep(1)  # be polite to the free API

        # Checkpoint every 10 locations so a crash doesn't lose progress
        if len(new_dfs) % 10 == 0 and new_dfs:
            _save_progress(new_dfs, existing_df)

    _save_progress(new_dfs, existing_df)


def _save_progress(new_dfs, existing_df):
    if not new_dfs:
        return
    new_combined = pd.concat(new_dfs, ignore_index=True)
    if existing_df is not None:
        combined = pd.concat([existing_df, new_combined], ignore_index=True)
    else:
        combined = new_combined
    combined.to_csv(COMBINED_PATH, index=False)
    print(f"  [checkpoint] {combined['city'].nunique()} locations saved so far\n")


if __name__ == "__main__":
    main()