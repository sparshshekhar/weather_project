"""
Module 1: Urban Heat Island model.

Predicts heat_island_intensity (satellite surface temp minus ambient air
temp) from weather + pollution + location features.

Uses LEAVE-ONE-CITY-OUT cross-validation rather than a random split. This
matters because our real goal is eventually predicting heat risk for
DISTRICTS we've never sampled before — a random split would let the model
"cheat" by seeing other months from the same city, which is not the
generalization we actually care about.

Run: python src/models/train_heat_island_model.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import PROCESSED_DATA_DIR

TARGET = "heat_island_intensity"

FEATURES = [
    "lat",
    "lon",
    "elevation_m",
    "distance_to_coast_km",
    "pct_forest",
    "pct_urban",
    "pct_cropland",
    "pct_water",
    "humidity_mean",
    "precip_total",
    "windspeed_max",
    "aerosol_index",
    "diurnal_range",
    "is_summer",
    "is_monsoon",
    "is_winter",
]


def load_data():
    path = os.path.join(PROCESSED_DATA_DIR, "heat_island_features.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=FEATURES + [TARGET])
    return df


def evaluate(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{label:>20s}  MAE={mae:.3f}°C  RMSE={rmse:.3f}°C  R²={r2:.3f}")
    return mae, rmse, r2


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]
    groups = df["city"]  # leave-one-city-out grouping

    n_cities = groups.nunique()
    gkf = GroupKFold(n_splits=n_cities)

    print(f"Dataset: {len(df)} rows, {n_cities} cities")
    print(f"Validation: leave-one-city-out ({n_cities} folds)\n")

    # ── Baseline: Linear Regression ──────────────────────────────────
    lr = LinearRegression()
    lr_preds = cross_val_predict(lr, X, y, cv=gkf, groups=groups)
    evaluate(y, lr_preds, "Linear Regression")

    # ── Main model: XGBoost ───────────────────────────────────────────
    xgb_model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    xgb_preds = cross_val_predict(xgb_model, X, y, cv=gkf, groups=groups)
    evaluate(y, xgb_preds, "XGBoost")

    # ── Feature importance (fit on full data for interpretation) ────
    xgb_model.fit(X, y)
    importances = pd.Series(
        xgb_model.feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    print("\nFeature importances (XGBoost gain-based):")
    for feat, imp in importances.items():
        bar = "█" * int(imp * 50)
        print(f"  {feat:>16s}  {imp:.3f}  {bar}")

    # ── Sanity check: which cities does the model struggle with most? ─
    df["xgb_pred"] = xgb_preds
    df["abs_error"] = (df["xgb_pred"] - df[TARGET]).abs()
    worst = (
        df.groupby("city")["abs_error"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )
    print("\nCities with highest average prediction error (leave-city-out):")
    for city, err in worst.items():
        print(f"  {city:>20s}  {err:.3f}°C avg error")


if __name__ == "__main__":
    main()