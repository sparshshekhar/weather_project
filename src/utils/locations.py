"""Shared helper: load the location list to run pipelines over.

Prefers the stratified district sample (data/processed/seed_districts.csv)
produced by 00_extract_district_centroids.py. Falls back to the small
20-city SEED_LOCATIONS in config.py if that file doesn't exist yet, so
existing pipelines keep working before you've run the district extraction.
"""

import os
import pandas as pd

from src.utils.config import PROCESSED_DATA_DIR, SEED_LOCATIONS


def load_locations():
    seed_path = os.path.join(PROCESSED_DATA_DIR, "seed_districts.csv")
    if os.path.exists(seed_path):
        df = pd.read_csv(seed_path)
        locations = df.to_dict("records")
        print(f"Using {len(locations)} districts from seed_districts.csv")
        return locations

    print(f"seed_districts.csv not found — using {len(SEED_LOCATIONS)} seed cities from config.py")
    print("Run 00_extract_district_centroids.py first to expand coverage.")
    return SEED_LOCATIONS