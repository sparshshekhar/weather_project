"""
Fetches real-time station-level AQI/pollutant data (PM2.5, PM10, NO2, etc.)
from CPCB via the data.gov.in API.

Requires a free API key: https://data.gov.in/user/register
Paste it into src/utils/config.py -> DATA_GOV_IN_API_KEY
(or set env var DATA_GOV_IN_API_KEY before running)

Run: python src/pipelines/03_fetch_aqi.py
Output: data/raw/aqi_snapshot_<timestamp>.csv

NOTE: This API returns a live snapshot, not historical data. Run it on a
schedule (e.g. daily via cron / Task Scheduler) to build up a real time series.
"""

import os
import sys
import time
import datetime
import requests
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, DATA_GOV_IN_API_KEY, CPCB_RESOURCE_ID

BASE_URL = f"https://api.data.gov.in/resource/{CPCB_RESOURCE_ID}"
MAX_RETRIES = 4


def fetch_aqi_snapshot(limit=5000):
    if DATA_GOV_IN_API_KEY == "PASTE_YOUR_KEY_HERE":
        print(
            "No API key set. Get a free key at https://data.gov.in/user/register\n"
            "then paste it into src/utils/config.py -> DATA_GOV_IN_API_KEY"
        )
        return None

    params = {
        "api-key": DATA_GOV_IN_API_KEY,
        "format": "json",
        "limit": limit,
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(f"  Attempt {attempt}/{MAX_RETRIES}...")
            resp = requests.get(BASE_URL, params=params, headers=headers, timeout=(10, 90))
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.exceptions.RequestException as e:
            print(f"  -> failed: {e}")
            if attempt == MAX_RETRIES:
                print("\nAll retries exhausted. The data.gov.in server is likely")
                print("just slow/overloaded right now (this is a known issue with")
                print("this API). Try again in a few minutes, or at a different")
                print("time of day.")
                return None
            wait = 5 * attempt
            print(f"  Retrying in {wait}s...")
            time.sleep(wait)

    records = data.get("records", [])
    if not records:
        print("No records returned — check API key / resource ID.")
        return None

    df = pd.DataFrame(records)
    return df


def main():
    df = fetch_aqi_snapshot()
    if df is None:
        return

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out_path = os.path.join(RAW_DATA_DIR, f"aqi_snapshot_{timestamp}.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} station readings to {out_path}")
    print("\nColumns returned:", list(df.columns))


if __name__ == "__main__":
    main()