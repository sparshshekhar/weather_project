"""
Builds features for 7-day-ahead temperature forecasting — a GLOBAL model
covering all districts at once (not one model per city).

Reuses data already collected for Module 1: no new fetching needed.
  - weather_all.csv           -> daily weather history (lag/rolling features)
  - lst_aerosol_monthly.csv   -> elevation (static per city)
  - coastal_distance.csv      -> distance to coast (static per city)
  - landcover.csv             -> % forest/urban/cropland/water (static per city)

Target: temperature_2m_max exactly 7 days ahead, per city.

Run: python src/features/build_forecast_features.py
Output: data/processed/forecast_features.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

FORECAST_HORIZON_DAYS = 7
LAG_DAYS = [1, 2, 3, 7, 14]
ROLLING_WINDOWS = [3, 7, 14]


def load_weather():
    path = os.path.join(RAW_DATA_DIR, "weather_all.csv")
    df = pd.read_csv(path, parse_dates=["time"])
    df = df.sort_values(["city", "time"]).reset_index(drop=True)
    return df


def load_static_features():
    """Merge the static (non-time-varying) geographic features built for
    Module 1 — elevation, coastal distance, land cover — so this global
    forecasting model has location context beyond just lat/lon."""
    frames = []

    sat_path = os.path.join(RAW_DATA_DIR, "lst_aerosol_monthly.csv")
    if os.path.exists(sat_path):
        sat = pd.read_csv(sat_path)
        elevation = sat.groupby(["city", "state"])["elevation_m"].first().reset_index()
        frames.append(elevation)

    coastal_path = os.path.join(PROCESSED_DATA_DIR, "coastal_distance.csv")
    if os.path.exists(coastal_path):
        frames.append(pd.read_csv(coastal_path))

    landcover_path = os.path.join(PROCESSED_DATA_DIR, "landcover.csv")
    if os.path.exists(landcover_path):
        lc = pd.read_csv(landcover_path)
        cols = ["city", "state", "pct_forest", "pct_urban", "pct_cropland", "pct_water"]
        frames.append(lc[[c for c in cols if c in lc.columns]])

    if not frames:
        return None

    static = frames[0]
    for f in frames[1:]:
        static = pd.merge(static, f, on=["city", "state"], how="outer")
    return static


def build_features_for_city(city_df):
    """Builds lag/rolling/target features for a single city's time series.
    Must be called per-city to avoid leaking one city's history into
    another's lag features."""
    df = city_df.copy().reset_index(drop=True)

    # ── Lag features (past values, safe — no leakage) ────────────────
    for lag in LAG_DAYS:
        df[f"temp_max_lag{lag}"] = df["temperature_2m_max"].shift(lag)
        df[f"precip_lag{lag}"] = df["precipitation_sum"].shift(lag)

    # ── Rolling window features (shifted by 1 so "today" isn't included
    #    in its own rolling average — this is a common leakage mistake) ─
    for window in ROLLING_WINDOWS:
        shifted_temp = df["temperature_2m_max"].shift(1)
        df[f"temp_max_roll{window}_mean"] = shifted_temp.rolling(window).mean()
        df[f"temp_max_roll{window}_std"] = shifted_temp.rolling(window).std()

        shifted_humidity = df["relative_humidity_2m_mean"].shift(1)
        df[f"humidity_roll{window}_mean"] = shifted_humidity.rolling(window).mean()

    # ── Seasonality (cyclical encoding — Dec 31 and Jan 1 are "close") ─
    day_of_year = df["time"].dt.dayofyear
    df["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365)
    df["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365)

    # ── Target: temperature 7 days AHEAD (this is what we're predicting) ─
    df["target_temp_max_7d"] = df["temperature_2m_max"].shift(-FORECAST_HORIZON_DAYS)

    return df


def main():
    weather = load_weather()
    static = load_static_features()

    print(f"Building lag/rolling features per city ({weather['city'].nunique()} cities)...")
    all_rows = []
    for city, group in weather.groupby("city"):
        featured = build_features_for_city(group)
        all_rows.append(featured)

    combined = pd.concat(all_rows, ignore_index=True)

    if static is not None:
        combined = pd.merge(combined, static, on=["city", "state"], how="left")
        print(f"Merged static features: {list(static.columns)}")

    # Drop rows where lag/rolling/target windows fall outside available data
    # (start of each city's series, and last 7 days with no future target)
    feature_cols = [c for c in combined.columns if "lag" in c or "roll" in c]
    combined = combined.dropna(subset=feature_cols + ["target_temp_max_7d"])

    out_path = os.path.join(PROCESSED_DATA_DIR, "forecast_features.csv")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved {len(combined)} rows, {combined['city'].nunique()} cities to {out_path}")
    print(f"Date range: {combined['time'].min().date()} to {combined['time'].max().date()}")
    print(f"\nColumns: {list(combined.columns)}")


if __name__ == "__main__":
    main()