# India Climate Risk Mapper

Predicting urban heat island intensity across India using satellite
imagery, weather data, elevation, land cover, and coastal proximity —
built on real, public government + satellite data covering 120+ Indian
districts spanning every state and union territory.

## Why this project

Most portfolio ML projects use generic Kaggle datasets. This one uses
real, public Indian government and satellite data to solve a genuinely
useful problem: India has very sparse ground-level climate/pollution
monitoring, so predicting heat and pollution risk in unmonitored areas
from satellite data is a real, unsolved problem — not a toy exercise.

## Architecture

```
Module 1: Urban Heat Island      -> satellite LST + weather + elevation +
          (DONE)                    land cover + coastal distance
Module 2: Pollution (AQI/PM2.5)  -> CPCB stations + weather + satellite
          (planned)                 aerosol data
Module 3: Rainfall Nowcasting     -> satellite cloud imagery sequences
          (planned)                 (hardest — CNN-LSTM on image sequences)
```

## Module 1 results (current)

Predicting **heat island intensity** (satellite surface temp minus
ambient air temp) across 120 districts, validated with **leave-one-city-out
cross-validation** (not a random split — this tests genuine generalization
to districts the model has never seen):

| Model             | MAE        | RMSE       | R²       |
| ----------------- | ---------- | ---------- | -------- |
| Linear Regression | 1.79°C     | 2.42°C     | 0.39     |
| XGBoost           | **1.54°C** | **2.13°C** | **0.53** |

Top features: humidity, monsoon/summer season, % forest cover, % urban
cover, longitude, elevation.

**Known limitation:** the model struggles most on extreme/remote
geographies — deep Northeast forest belt (Tirap, Upper Siang), high
Himalayan terrain (North Sikkim, Srinagar), and small islands (Nicobar).
These are legitimately hard cases with few similar training examples,
not a bug — a good example of honest model evaluation surfacing where a
model's blind spots are, rather than hiding behind an aggregate score.

## 7-day temperature forecasting (current)

A separate, complementary model: predicts max temperature **7 days
ahead**, as ONE global model covering all 121 districts (not one model
per city) — using only weather history you'd realistically have access
to (no future data), validated with a **time-based split** (train on
Jan 2023–Aug 2024, test on Sep–Dec 2024 — never a random split, which
would leak future information).

Benchmarked against two classic forecasting baselines, since beating
"assume next week looks like today" is a real bar, not a strawman:

| Model                | MAE        | RMSE       | R²       |
| -------------------- | ---------- | ---------- | -------- |
| Persistence (naive)  | 1.84°C     | 2.42°C     | 0.84     |
| Smoothed Persistence | 1.69°C     | 2.19°C     | 0.87     |
| XGBoost              | **1.44°C** | **1.89°C** | **0.90** |

~22% MAE reduction over the naive baseline. Recent temperature trend
(7/3/14-day rolling averages) dominates feature importance here — a
useful contrast with Module 1, where static geography (elevation, land
cover) dominated instead. Same features, very different jobs: short-term
forecasting is about momentum, heat island intensity is about place.

**Known limitation:** hardest to forecast in Kashmir valley districts
(Pulwama, Srinagar, Anantnag) and the Thar desert (Jaisalmer) — both
regions have genuinely higher week-to-week temperature volatility, so
this is an honest reflection of harder-to-predict local climate
patterns rather than a modeling gap.

## Setup

```bash
git clone <your-repo-url>
cd india-climate-risk
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# Set up your own API keys (config.py is git-ignored, never committed)
cd src\utils
copy config.example.py config.py     # Windows
# cp config.example.py config.py     # Mac/Linux
# then edit config.py and paste in your own keys
cd ..\..
```

You'll need two free accounts:

- **data.gov.in**: https://data.gov.in/user/register (for CPCB pollution data)
- **Google Earth Engine**: https://earthengine.google.com/signup/ (for satellite data)
  ```bash
  python -c "import ee; ee.Authenticate()"
  ```

## Pipeline (run in order)

```bash
# 1. Spatial backbone: real district boundaries + centroids
python src\pipelines\00_extract_district_centroids.py
python src\pipelines\01_fetch_districts.py

# 2. Weather (free, no key)
python src\pipelines\02_fetch_weather.py

# 3. Pollution — needs data.gov.in key
python src\pipelines\03_fetch_aqi.py

# 4. Satellite: monthly land surface temp + aerosol + elevation — needs GEE
python src\pipelines\05_fetch_lst_monthly.py

# 5. Geographic features: coastal distance + land cover — needs GEE for landcover
python src\pipelines\07_fetch_distance_to_coast.py
python src\pipelines\08_fetch_landcover.py

# 6. Build the modeling table
python src\features\build_heat_features.py

# 7. Train + evaluate Module 1 (leave-one-city-out cross-validation)
python src\models\train_heat_island_model.py

# 8. 7-day temperature forecasting (reuses data from steps above, no new fetching)
python src\features\build_forecast_features.py
python src\models\train_forecast_model.py
```

All satellite/weather pipelines are **resumable** — safe to stop and
restart, they checkpoint progress and skip completed locations.

If something looks wrong (missing rows, unexpected NaNs), run:

```bash
python src\pipelines\06_diagnose_missing_data.py
```

## Roadmap

- [x] Data pipelines: district boundaries, weather, pollution, satellite LST/aerosol
- [x] Feature engineering: elevation, land cover composition, coastal distance
- [x] Module 1: Urban Heat Island model (XGBoost, R²=0.53, leave-city-out validated)
- [x] 7-day temperature forecasting (XGBoost, R²=0.90, beats naive baselines)
- [ ] Module 2: AQI/PM2.5 prediction for unmonitored locations
- [ ] Module 3: Rainfall nowcasting (ConvLSTM on satellite image sequences)
- [ ] Combined dashboard (Streamlit/Folium map of India with all layers)

## Project structure

```
src/
  utils/
    config.example.py   <- template (commit this)
    config.py           <- your real keys (git-ignored, never commit)
    locations.py        <- shared location-list loader
  pipelines/             <- data fetching (numbered, run in order)
  features/
    build_heat_features.py
  models/
    train_heat_island_model.py
data/
  raw/                  <- git-ignored, regenerate via pipelines
  processed/            <- git-ignored, regenerate via feature scripts
```
