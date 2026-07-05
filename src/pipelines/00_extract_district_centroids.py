"""
Extracts centroid lat/lon for all 594 India districts from the boundary
file (downloaded by 01_fetch_districts.py), then takes a stratified sample
across states so our seed locations actually cover India's climate
diversity (hills, coast, desert, plains) instead of just 20 state capitals.

Run: python src/pipelines/00_extract_district_centroids.py
Output:
  data/processed/district_centroids.csv   (all 594 districts)
  data/processed/seed_districts.csv       (stratified sample, ~100-120 rows)
"""

import os
import sys
import geopandas as gpd
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

GEOJSON_PATH = os.path.join(RAW_DATA_DIR, "india_districts.geojson")

# How many districts to sample per state (stratified). ~4 per state x ~30
# states/UTs gives ~110-130 total, keeping API/GEE runtime manageable while
# covering real geographic diversity.
SAMPLE_PER_STATE = 4


def detect_name_columns(gdf):
    """Auto-detect which columns hold district name and state name, since
    different sources use different property naming conventions."""
    cols = [c for c in gdf.columns if c != "geometry"]
    print(f"Available columns in geojson: {cols}")

    district_candidates = [c for c in cols if "dist" in c.lower() or "name_2" in c.lower()]
    state_candidates = [c for c in cols if "state" in c.lower() or "st_nm" in c.lower() or "name_1" in c.lower()]

    district_col = district_candidates[0] if district_candidates else None
    state_col = state_candidates[0] if state_candidates else None

    if district_col is None or state_col is None:
        print("\nCould not auto-detect name columns. Please check the printed")
        print("columns above and manually set DISTRICT_COL / STATE_COL below.")

    return district_col, state_col


def main():
    if not os.path.exists(GEOJSON_PATH):
        print(f"District geojson not found at {GEOJSON_PATH}")
        print("Run 01_fetch_districts.py first.")
        return

    print("Loading district boundaries (this may take a moment, ~33MB file)...")
    gdf = gpd.read_file(GEOJSON_PATH)
    print(f"Loaded {len(gdf)} district polygons.\n")

    district_col, state_col = detect_name_columns(gdf)
    if district_col is None or state_col is None:
        return

    # Compute centroids. Using unprojected (EPSG:4326) centroids is a minor
    # approximation for irregularly shaped districts, but is fine for our
    # purposes (sampling a representative point per district).
    # Reproject to a projected CRS before computing centroids (unprojected
    # lat/lon centroids get distorted for large/irregular district shapes).
    # EPSG:7755 is India's official equal-area projection.
    gdf_projected = gdf.to_crs(epsg=7755)
    centroids_projected = gdf_projected.geometry.centroid
    centroids_geo = centroids_projected.to_crs(epsg=4326)
    gdf["lat"] = centroids_geo.y
    gdf["lon"] = centroids_geo.x

    districts = gdf[[district_col, state_col, "lat", "lon"]].copy()
    districts.columns = ["name", "state", "lat", "lon"]
    districts = districts.dropna(subset=["name", "state", "lat", "lon"])

    all_path = os.path.join(PROCESSED_DATA_DIR, "district_centroids.csv")
    districts.to_csv(all_path, index=False)
    print(f"Saved all {len(districts)} district centroids to {all_path}")

    # Stratified sample: N per state (or all districts if a state has fewer).
    # Using an explicit loop instead of groupby().apply() — the latter has
    # a pandas quirk where the group-by column can get silently dropped
    # during reset_index() in some versions.
    sampled_frames = []
    for state, group in districts.groupby("state"):
        n = min(len(group), SAMPLE_PER_STATE)
        sampled_frames.append(group.sample(n=n, random_state=42))
    sampled = pd.concat(sampled_frames, ignore_index=True)

    seed_path = os.path.join(PROCESSED_DATA_DIR, "seed_districts.csv")
    sampled.to_csv(seed_path, index=False)
    print(f"Saved stratified sample of {len(sampled)} districts to {seed_path}")

    sampled_check = pd.read_csv(seed_path)
    print(f"States/UTs covered: {sampled_check['state'].nunique()}")


if __name__ == "__main__":
    main()