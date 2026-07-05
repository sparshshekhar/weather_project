"""
Fetches MONTHLY satellite Land Surface Temperature, Aerosol Index, and
elevation for each location — using the expanded district list if
available (see 00_extract_district_centroids.py).

Elevation is included because it directly explains failures like Shimla
(a hill station) being an outlier in a model trained mostly on plains
cities — elevation lets the model learn that relationship instead of
being blindsided by it.

RESUMABLE: skips locations that already have all 12 months saved, so it's
safe to stop and restart on a large district list (this will take a
while — expect ~2-5 seconds per location-month on Earth Engine's free tier).

Run: python src/pipelines/05_fetch_lst_monthly.py
Output: data/raw/lst_aerosol_monthly.csv
"""

import os
import sys
import calendar
import ee
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, GEE_PROJECT_ID
from src.utils.locations import load_locations

YEAR = 2024
BUFFER_METERS = 15000
OUT_PATH = os.path.join(RAW_DATA_DIR, "lst_aerosol_monthly.csv")


def init_ee():
    ee.Initialize(project=GEE_PROJECT_ID)


def get_elevation(lat, lon):
    point = ee.Geometry.Point([lon, lat]).buffer(BUFFER_METERS)
    elevation = ee.Image("USGS/SRTMGL1_003").select("elevation")
    val = elevation.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=point, scale=90, maxPixels=1e9
    ).get("elevation")
    return ee.Number(val).getInfo()


def get_monthly_lst_aerosol(lat, lon, year, month):
    point = ee.Geometry.Point([lon, lat]).buffer(BUFFER_METERS)

    start = f"{year}-{month:02d}-01"
    last_day = calendar.monthrange(year, month)[1]
    end = f"{year}-{month:02d}-{last_day:02d}"

    lst_collection = (
        ee.ImageCollection("MODIS/061/MOD11A1").filterDate(start, end).select("LST_Day_1km")
    )
    lst_mean = lst_collection.mean().multiply(0.02)

    aerosol_collection = (
        ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_AER_AI")
        .filterDate(start, end)
        .select("absorbing_aerosol_index")
    )
    aerosol_mean = aerosol_collection.mean()

    lst_val = lst_mean.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=point, scale=1000, maxPixels=1e9
    ).get("LST_Day_1km")

    aerosol_val = aerosol_mean.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=point, scale=1000, maxPixels=1e9
    ).get("absorbing_aerosol_index")

    return ee.Dictionary({"lst_kelvin": lst_val, "aerosol_index": aerosol_val}).getInfo()


def get_completed_cities():
    if os.path.exists(OUT_PATH):
        existing = pd.read_csv(OUT_PATH)
        # A city only counts as "done" if it has 12 months AND elevation_m
        # is actually populated (not NaN) — earlier runs of this script,
        # before elevation was added, would otherwise be falsely skipped.
        counts = existing.groupby("city").agg(
            n_months=("month", "size"),
            elevation_present=("elevation_m", lambda s: s.notna().all()),
        )
        completed = set(
            counts[(counts["n_months"] >= 12) & (counts["elevation_present"])].index
        )
        return completed, existing
    return set(), None


def main():
    init_ee()
    locations = load_locations()
    completed, existing_df = get_completed_cities()

    if completed:
        print(f"Resuming: {len(completed)} locations already fully done, skipping.\n")

    all_rows = (
        []
        if existing_df is None
        else existing_df[existing_df["city"].isin(completed)].to_dict("records")
    )

    for loc in locations:
        if loc["name"] in completed:
            continue

        print(f"Sampling {loc['name']} ({loc['state']})...")
        try:
            elevation = get_elevation(loc["lat"], loc["lon"])
        except Exception as e:
            print(f"  -> elevation failed: {e}")
            elevation = None

        month_rows = []
        for month in range(1, 13):
            try:
                result = get_monthly_lst_aerosol(loc["lat"], loc["lon"], YEAR, month)
                lst_c = (
                    result["lst_kelvin"] - 273.15
                    if result.get("lst_kelvin") is not None
                    else None
                )
                month_rows.append(
                    {
                        "city": loc["name"],
                        "state": loc["state"],
                        "lat": loc["lat"],
                        "lon": loc["lon"],
                        "elevation_m": elevation,
                        "year": YEAR,
                        "month": month,
                        "lst_celsius": lst_c,
                        "aerosol_index": result.get("aerosol_index"),
                    }
                )
            except Exception as e:
                print(f"  -> FAILED month {month}: {e}")

        print(f"  -> {len(month_rows)}/12 months done")
        all_rows.extend(month_rows)

        # Checkpoint after every location
        pd.DataFrame(all_rows).to_csv(OUT_PATH, index=False)

    print(f"\nSaved {len(all_rows)} total rows to {OUT_PATH}")


if __name__ == "__main__":
    main()