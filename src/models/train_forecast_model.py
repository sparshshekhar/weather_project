"""
7-day-ahead temperature forecasting: ONE global model across all districts.

Uses a TIME-BASED split (train on earlier dates, test on later dates) —
never a random split, since that would leak future information into
training and massively overstate how good the model actually is.

Compares against two classic forecasting baselines that any real model
needs to beat:
  - Persistence:          "assume 7 days from now looks like today"
  - Smoothed persistence: "assume 7 days from now looks like this week's average"

Run: python src/models/train_forecast_model.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import PROCESSED_DATA_DIR

TARGET = "target_temp_max_7d"
TEST_SPLIT_DATE = "2024-09-01"  # train on everything before, test on everything after

FEATURES = [
    "temp_max_lag1", "temp_max_lag2", "temp_max_lag3", "temp_max_lag7", "temp_max_lag14",
    "precip_lag1", "precip_lag2", "precip_lag3", "precip_lag7", "precip_lag14",
    "temp_max_roll3_mean", "temp_max_roll3_std",
    "temp_max_roll7_mean", "temp_max_roll7_std",
    "temp_max_roll14_mean", "temp_max_roll14_std",
    "humidity_roll3_mean", "humidity_roll7_mean", "humidity_roll14_mean",
    "day_of_year_sin", "day_of_year_cos",
    "lat", "lon",
]

# Add static geographic features if present in the data
OPTIONAL_FEATURES = [
    "elevation_m", "distance_to_coast_km",
    "pct_forest", "pct_urban", "pct_cropland", "pct_water",
]


def load_data():
    path = os.path.join(PROCESSED_DATA_DIR, "forecast_features.csv")
    df = pd.read_csv(path, parse_dates=["time"])
    return df


def evaluate(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{label:>24s}  MAE={mae:.3f}°C  RMSE={rmse:.3f}°C  R²={r2:.3f}")
    return mae, rmse, r2


def main():
    df = load_data()

    features = FEATURES + [f for f in OPTIONAL_FEATURES if f in df.columns]
    df = df.dropna(subset=features + [TARGET])

    # ── Time-based split ──────────────────────────────────────────────
    split_date = pd.Timestamp(TEST_SPLIT_DATE)
    train = df[df["time"] < split_date]
    test = df[df["time"] >= split_date]

    print(f"Train: {len(train)} rows ({train['time'].min().date()} to {train['time'].max().date()})")
    print(f"Test:  {len(test)} rows ({test['time'].min().date()} to {test['time'].max().date()})")
    print(f"Cities: {df['city'].nunique()}\n")

    X_train, y_train = train[features], train[TARGET]
    X_test, y_test = test[features], test[TARGET]

    # ── Baseline 1: Persistence ("7 days from now = today's temperature") ─
    persistence_pred = test["temperature_2m_max"].values
    evaluate(y_test, persistence_pred, "Persistence")

    # ── Baseline 2: Smoothed persistence (7 days from now = this week's avg) ─
    smoothed_pred = test["temp_max_roll7_mean"].values
    evaluate(y_test, smoothed_pred, "Smoothed Persistence")

    # ── Real model: XGBoost ───────────────────────────────────────────
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    xgb_pred = model.predict(X_test)
    evaluate(y_test, xgb_pred, "XGBoost")

    # ── Feature importance ────────────────────────────────────────────
    importances = pd.Series(model.feature_importances_, index=features).sort_values(
        ascending=False
    )
    print("\nTop 10 feature importances (XGBoost gain-based):")
    for feat, imp in importances.head(10).items():
        bar = "█" * int(imp * 50)
        print(f"  {feat:>24s}  {imp:.3f}  {bar}")

    # ── Sanity check: worst-predicted cities ──────────────────────────
    test = test.copy()
    test["xgb_pred"] = xgb_pred
    test["abs_error"] = (test["xgb_pred"] - test[TARGET]).abs()
    worst = test.groupby("city")["abs_error"].mean().sort_values(ascending=False).head(5)
    print("\nCities with highest average 7-day forecast error:")
    for city, err in worst.items():
        print(f"  {city:>20s}  {err:.3f}°C avg error")


if __name__ == "__main__":
    main()