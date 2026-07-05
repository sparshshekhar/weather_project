"""
Fetches satellite-derived Land Surface Temperature (for urban heat island)
and Aerosol Optical Depth (for pollution) across India using Google Earth
Engine — the richest and most scalable source for this project.

SETUP (one-time, ~10 minutes):
  1. Sign up for a free Google Earth Engine account:
     https://earthengine.google.com/signup/  (personal/non-commercial use is free)
  2. Install the client: pip install earthengine-api geemap
  3. Authenticate once from your terminal:
     python -c "import ee; ee.Authenticate()"
     (opens a browser login, then stores a token locally)

Run: python src/pipelines/04_fetch_satellite_gee.py
Output: data/raw/lst_aerosol_by_district.csv
"""

import os
import sys
import ee
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, SEED_LOCATIONS, GEE_PROJECT_ID

# Date range for the satellite composite (keep modest at first)
START_DATE = "2024-01-01"
END_DATE = "2024-12-31"

# Buffer radius (meters) around each point to sample — approximates a city area
BUFFER_METERS = 15000


def init_ee():
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
    except Exception:
        print("Earth Engine not authenticated yet, or project ID is wrong.")
        print(f"Current project ID in config.py: {GEE_PROJECT_ID}")
        print('If not authenticated, run: python -c "import ee; ee.Authenticate()"')
        raise


def get_lst_and_aerosol(lat, lon):
    """Returns mean Land Surface Temp (Kelvin, MODIS) and Aerosol Optical
    Depth (Sentinel-5P) for a buffered point over the date range."""
    point = ee.Geometry.Point([lon, lat]).buffer(BUFFER_METERS)

    # MODIS Land Surface Temperature (1km resolution, daily)
    lst_collection = (
        ee.ImageCollection("MODIS/061/MOD11A1")
        .filterDate(START_DATE, END_DATE)
        .select("LST_Day_1km")
    )
    lst_mean = lst_collection.mean().multiply(0.02)  # scale factor -> Kelvin

    # Sentinel-5P Aerosol Index (proxy for particulate pollution)
    aerosol_collection = (
        ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_AER_AI")
        .filterDate(START_DATE, END_DATE)
        .select("absorbing_aerosol_index")
    )
    aerosol_mean = aerosol_collection.mean()

    lst_val = lst_mean.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=point, scale=1000, maxPixels=1e9
    ).get("LST_Day_1km")

    aerosol_val = aerosol_mean.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=point, scale=1000, maxPixels=1e9
    ).get("absorbing_aerosol_index")

    return ee.Dictionary(
        {"lst_kelvin": lst_val, "aerosol_index": aerosol_val}
    ).getInfo()


def main():
    init_ee()
    rows = []
    for loc in SEED_LOCATIONS:
        print(f"Sampling satellite data for {loc['name']}...")
        try:
            result = get_lst_and_aerosol(loc["lat"], loc["lon"])
            lst_c = (
                result["lst_kelvin"] - 273.15
                if result.get("lst_kelvin") is not None
                else None
            )
            rows.append(
                {
                    "city": loc["name"],
                    "state": loc["state"],
                    "lat": loc["lat"],
                    "lon": loc["lon"],
                    "lst_celsius": lst_c,
                    "aerosol_index": result.get("aerosol_index"),
                }
            )
            print(f"  -> LST: {lst_c}, Aerosol: {result.get('aerosol_index')}")
        except Exception as e:
            print(f"  -> FAILED for {loc['name']}: {e}")

    df = pd.DataFrame(rows)
    out_path = os.path.join(RAW_DATA_DIR, "lst_aerosol_by_district.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()