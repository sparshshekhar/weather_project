"""
Builds the Module 1 (Urban Heat Island) modeling dataset by merging:
  - monthly aggregated weather (from weather_all.csv)
  - monthly satellite LST + aerosol (from lst_aerosol_monthly.csv)

Run: python src/features/build_heat_features.py
Output: data/processed/heat_island_features.csv
"""

import os
import sys
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


def load_and_aggregate_weather():
    path = os.path.join(RAW_DATA_DIR, "weather_all.csv")
    df = pd.read_csv(path, parse_dates=["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month

    monthly = (
        df.groupby(["city", "state", "year", "month"])
        .agg(
            temp_max_mean=("temperature_2m_max", "mean"),
            temp_min_mean=("temperature_2m_min", "mean"),
            temp_mean=("temperature_2m_mean", "mean"),
            precip_total=("precipitation_sum", "sum"),
            humidity_mean=("relative_humidity_2m_mean", "mean"),
            windspeed_max=("windspeed_10m_max", "max"),
        )
        .reset_index()
    )
    return monthly


def load_satellite():
    path = os.path.join(RAW_DATA_DIR, "lst_aerosol_monthly.csv")
    # lat/lon/elevation come from here — the satellite pipeline is the
    # canonical source of location coordinates for this merged table.
    return pd.read_csv(path)


def load_coastal_distance():
    path = os.path.join(PROCESSED_DATA_DIR, "coastal_distance.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    print("coastal_distance.csv not found — skipping this feature "
          "(run 07_fetch_distance_to_coast.py to add it).")
    return None


def load_landcover():
    path = os.path.join(PROCESSED_DATA_DIR, "landcover.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    print("landcover.csv not found — skipping this feature "
          "(run 08_fetch_landcover.py to add it).")
    return None


def build_features():
    weather = load_and_aggregate_weather()
    satellite = load_satellite()

    # NOTE: we deliberately do NOT join on lat/lon. The same city can end
    # up with very slightly different coordinates across pipelines (e.g.
    # a hardcoded city-center point vs. a district-polygon centroid),
    # which silently breaks an exact-match join on floats. city+state+
    # year+month is a safer join key; lat/lon/elevation are taken from
    # the satellite file only (see load_satellite above).
    merged = pd.merge(
        satellite,
        weather,
        on=["city", "state", "year", "month"],
        how="inner",
    )

    # Static (non-monthly) geographic features — join on city+state only
    coastal = load_coastal_distance()
    if coastal is not None:
        merged = pd.merge(merged, coastal, on=["city", "state"], how="left")

    landcover = load_landcover()
    if landcover is not None:
        merged = pd.merge(merged, landcover, on=["city", "state"], how="left")

    if merged.empty:
        print("WARNING: merge produced 0 rows. Check that 'year' in both files")
        print("matches (weather pulls 2023-2024 by default; satellite pulls 2024).")
        return merged

    # ── Feature engineering ──────────────────────────────────────────
    # Heat island proxy: how much hotter is this city's LST than its own
    # air temperature that month (captures urban surface heating beyond
    # ambient air temp — the actual "heat island effect")
    merged["heat_island_intensity"] = merged["lst_celsius"] - merged["temp_mean"]

    # Seasonal signal
    merged["is_summer"] = merged["month"].isin([3, 4, 5, 6]).astype(int)
    merged["is_monsoon"] = merged["month"].isin([7, 8, 9]).astype(int)
    merged["is_winter"] = merged["month"].isin([12, 1, 2]).astype(int)

    # Diurnal temperature range (larger range often signals drier/less
    # vegetated urban surfaces)
    merged["diurnal_range"] = merged["temp_max_mean"] - merged["temp_min_mean"]

    merged = merged.sort_values(["city", "month"]).reset_index(drop=True)

    out_path = os.path.join(PROCESSED_DATA_DIR, "heat_island_features.csv")
    merged.to_csv(out_path, index=False)
    print(f"Saved {len(merged)} rows, {merged['city'].nunique()} cities to {out_path}")
    print(f"\nColumns: {list(merged.columns)}")
    print(f"\nSample:\n{merged.head()}")

    return merged


if __name__ == "__main__":
    build_features()