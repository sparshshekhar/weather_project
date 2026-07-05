"""
Fetches India district-level boundary GeoJSON (our spatial backbone).
Source: public 'india-district-geojson' repo (community-maintained, free).

Run: python src/pipelines/01_fetch_districts.py
Output: data/raw/india_districts.geojson
"""

import os
import sys
import json
import urllib.request

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR

# Community-maintained India district boundary GeoJSON on GitHub (~33MB)
DISTRICT_GEOJSON_URL = (
    "https://raw.githubusercontent.com/geohacker/india/master/"
    "district/india_district.geojson"
)

OUTPUT_PATH = os.path.join(RAW_DATA_DIR, "india_districts.geojson")


def fetch_districts():
    print(f"Downloading district boundaries from:\n  {DISTRICT_GEOJSON_URL}")
    try:
        with urllib.request.urlopen(DISTRICT_GEOJSON_URL, timeout=180) as response:
            data = response.read()
        with open(OUTPUT_PATH, "wb") as f:
            f.write(data)

        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            geojson = json.load(f)
        n_districts = len(geojson.get("features", []))
        print(f"Saved {n_districts} district polygons to {OUTPUT_PATH}")

    except Exception as e:
        print(f"Download failed: {e}")
        print(
            "\nFallback: manually download an India district shapefile/geojson from:\n"
            "  - https://github.com/datameet/maps\n"
            "  - https://gadm.org/download_country.html (select India, level 2)\n"
            f"and place it at {OUTPUT_PATH}"
        )


if __name__ == "__main__":
    fetch_districts()