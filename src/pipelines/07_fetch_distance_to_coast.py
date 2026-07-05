"""
Computes distance-to-coast (km) for each location in seed_districts.csv,
using Natural Earth's coastline vector data. This is a static, one-time
geographic feature (doesn't vary by month) — it directly targets model
failures like Thoothukudi (coastal) and Nicobar/island districts, whose
climate behaves very differently from inland cities.

Run: python src/pipelines/07_fetch_distance_to_coast.py
Output: data/processed/coastal_distance.csv
"""

import os
import sys
import urllib.request
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.utils.locations import load_locations

COASTLINE_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_10m_coastline.geojson"
)
COASTLINE_PATH = os.path.join(RAW_DATA_DIR, "coastline.geojson")


def download_coastline():
    if os.path.exists(COASTLINE_PATH):
        print("Coastline data already downloaded, skipping.")
        return
    print("Downloading coastline data (~10MB)...")
    urllib.request.urlretrieve(COASTLINE_URL, COASTLINE_PATH)
    print("Done.")


def main():
    download_coastline()

    print("Loading coastline geometry...")
    coastline = gpd.read_file(COASTLINE_PATH)
    # Reproject to India's equal-area CRS for accurate distance in meters
    coastline_proj = coastline.to_crs(epsg=7755)

    locations = load_locations()
    rows = []
    for loc in locations:
        pt = gpd.GeoSeries(
            [Point(loc["lon"], loc["lat"])], crs="EPSG:4326"
        ).to_crs(epsg=7755)
        dist_km = coastline_proj.distance(pt.iloc[0]).min() / 1000
        rows.append(
            {
                "city": loc["name"],
                "state": loc["state"],
                "distance_to_coast_km": round(dist_km, 1),
            }
        )
        print(f"  {loc['name']:>25s}  {dist_km:>8.1f} km")

    df = pd.DataFrame(rows)
    out_path = os.path.join(PROCESSED_DATA_DIR, "coastal_distance.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()