"""
Computes land cover composition (% forest, % built-up/urban, % cropland,
% water) within each district's buffer, using ESA WorldCover (10m
resolution satellite land classification).

This directly targets model failures like Chikmagalur — a hill station
surrounded by dense coffee-plantation forest that moderates local
temperature in a way weather/elevation data alone can't capture.

Static feature (land cover doesn't change month to month at this scale).

Run: python src/pipelines/08_fetch_landcover.py
Output: data/processed/landcover.csv
"""

import os
import sys
import ee
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import PROCESSED_DATA_DIR, GEE_PROJECT_ID
from src.utils.locations import load_locations

BUFFER_METERS = 15000  # match the buffer used in satellite LST/aerosol pipeline

# ESA WorldCover v200 class codes -> readable group names
CLASS_GROUPS = {
    10: "forest",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "urban",
    60: "bare",
    70: "snow_ice",
    80: "water",
    90: "wetland",
    95: "mangrove",
    100: "moss_lichen",
}

OUT_PATH = os.path.join(PROCESSED_DATA_DIR, "landcover.csv")


def init_ee():
    ee.Initialize(project=GEE_PROJECT_ID)


def get_landcover_composition(lat, lon):
    point = ee.Geometry.Point([lon, lat]).buffer(BUFFER_METERS)
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")

    histogram = worldcover.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=point,
        scale=10,
        maxPixels=1e10,
    ).get("Map")

    return ee.Dictionary(histogram).getInfo()


def get_completed_cities():
    if os.path.exists(OUT_PATH):
        existing = pd.read_csv(OUT_PATH)
        return set(existing["city"].unique()), existing
    return set(), None


def main():
    init_ee()
    locations = load_locations()
    completed, existing_df = get_completed_cities()

    if completed:
        print(f"Resuming: {len(completed)} locations already done, skipping.\n")

    rows = [] if existing_df is None else existing_df.to_dict("records")

    for loc in locations:
        if loc["name"] in completed:
            continue

        print(f"Sampling land cover for {loc['name']} ({loc['state']})...")
        try:
            histogram = get_landcover_composition(loc["lat"], loc["lon"])
            total_pixels = sum(histogram.values()) if histogram else 0

            pct_by_group = {name: 0.0 for name in CLASS_GROUPS.values()}
            if total_pixels > 0:
                for class_code_str, count in histogram.items():
                    class_code = int(class_code_str)
                    group = CLASS_GROUPS.get(class_code, "other")
                    if group in pct_by_group:
                        pct_by_group[group] += 100 * count / total_pixels

            row = {"city": loc["name"], "state": loc["state"]}
            row.update({f"pct_{k}": round(v, 2) for k, v in pct_by_group.items()})
            rows.append(row)
            print(f"  -> forest={row['pct_forest']}%  urban={row['pct_urban']}%  "
                  f"cropland={row['pct_cropland']}%  water={row['pct_water']}%")
        except Exception as e:
            print(f"  -> FAILED: {e}")

        # Checkpoint after every location
        pd.DataFrame(rows).to_csv(OUT_PATH, index=False)

    print(f"\nSaved {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()