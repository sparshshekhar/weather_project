"""
Diagnoses missing-data issues in heat_island_features.csv — specifically,
which cities/months have NaN values that cause them to get dropped during
model training, and which column is responsible.

Run: python src/pipelines/06_diagnose_missing_data.py
"""

import os
import sys
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

FEATURES_AND_TARGET = [
    "lat",
    "lon",
    "elevation_m",
    "humidity_mean",
    "precip_total",
    "windspeed_max",
    "aerosol_index",
    "diurnal_range",
    "is_summer",
    "is_monsoon",
    "is_winter",
    "heat_island_intensity",
]


def check_merge_losses():
    """Checks which cities exist in the raw weather/satellite files but
    disappeared entirely during the merge in build_heat_features.py —
    this catches losses that pure NaN-checking on the merged file misses."""
    weather = pd.read_csv(os.path.join(RAW_DATA_DIR, "weather_all.csv"))
    satellite = pd.read_csv(os.path.join(RAW_DATA_DIR, "lst_aerosol_monthly.csv"))
    merged_path = os.path.join(PROCESSED_DATA_DIR, "heat_island_features.csv")
    merged = pd.read_csv(merged_path)

    weather_cities = set(weather["city"].unique())
    satellite_cities = set(satellite["city"].unique())
    merged_cities = set(merged["city"].unique())

    print(f"Cities in weather_all.csv:        {len(weather_cities)}")
    print(f"Cities in lst_aerosol_monthly.csv: {len(satellite_cities)}")
    print(f"Cities in merged features file:   {len(merged_cities)}")

    only_in_weather = weather_cities - satellite_cities
    only_in_satellite = satellite_cities - weather_cities
    lost_at_merge = (weather_cities & satellite_cities) - merged_cities

    if only_in_weather:
        print(f"\nIn weather but NOT in satellite data ({len(only_in_weather)}):")
        print(f"  {sorted(only_in_weather)}")
    if only_in_satellite:
        print(f"\nIn satellite but NOT in weather data ({len(only_in_satellite)}):")
        print(f"  {sorted(only_in_satellite)}")
    if lost_at_merge:
        print(f"\nIn BOTH raw files but lost during merge ({len(lost_at_merge)}):")
        print(f"  {sorted(lost_at_merge)}")
        print("  (likely a lat/lon or year mismatch preventing the join key from matching)")
    print()


def check_forecast_static_features():
    """Checks which cities in forecast_features.csv are missing static
    geographic features (elevation, coastal distance, land cover) — these
    typically only cover the current seed_districts.csv list, while
    weather_all.csv may still contain legacy cities from earlier runs."""
    path = os.path.join(PROCESSED_DATA_DIR, "forecast_features.csv")
    if not os.path.exists(path):
        return

    df = pd.read_csv(path)
    static_cols = [
        c for c in ["elevation_m", "distance_to_coast_km", "pct_forest", "pct_urban"]
        if c in df.columns
    ]
    if not static_cols:
        return

    print("=" * 60)
    print("FORECAST FEATURES — static feature coverage check")
    print("=" * 60)
    print(f"Total cities in forecast_features.csv: {df['city'].nunique()}")

    missing_static = df[df[static_cols].isna().any(axis=1)]
    missing_cities = sorted(missing_static["city"].unique())
    print(f"Cities missing at least one static feature: {len(missing_cities)}")
    if missing_cities:
        print(f"  {missing_cities}")
    print()


def main():
    check_forecast_static_features()
    check_merge_losses()

    path = os.path.join(PROCESSED_DATA_DIR, "heat_island_features.csv")
    df = pd.read_csv(path)

    print(f"Total rows: {len(df)}, total cities: {df['city'].nunique()}\n")

    # ── Per-column NaN counts ────────────────────────────────────────
    print("NaN count per column:")
    nan_counts = df[FEATURES_AND_TARGET].isna().sum().sort_values(ascending=False)
    for col, count in nan_counts.items():
        if count > 0:
            pct = 100 * count / len(df)
            print(f"  {col:>22s}  {count:>4d} rows ({pct:.1f}%)")

    if nan_counts.sum() == 0:
        print("  (none — no missing values found)")
        return

    # ── Which cities are worst affected? ─────────────────────────────
    df["has_any_nan"] = df[FEATURES_AND_TARGET].isna().any(axis=1)
    city_nan_summary = (
        df.groupby("city")["has_any_nan"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "nan_rows", "count": "total_rows"})
    )
    city_nan_summary["fully_dropped"] = (
        city_nan_summary["nan_rows"] == city_nan_summary["total_rows"]
    )
    affected = city_nan_summary[city_nan_summary["nan_rows"] > 0].sort_values(
        "nan_rows", ascending=False
    )

    print(f"\n{len(affected)} cities have at least one NaN row:")
    print(affected.to_string())

    fully_dropped = affected[affected["fully_dropped"]]
    print(f"\n{len(fully_dropped)} cities are COMPLETELY dropped (all rows have NaN):")
    print(list(fully_dropped.index))

    # ── Show example NaN rows for the worst column ───────────────────
    worst_col = nan_counts.index[0]
    print(f"\nSample rows with NaN in '{worst_col}':")
    sample = df[df[worst_col].isna()][["city", "state", "month", worst_col]].head(10)
    print(sample.to_string())


if __name__ == "__main__":
    main()