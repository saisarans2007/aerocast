# AeroSense AI — Air Pollution Forecasting Platform

An end-to-end machine learning and web application for short-term (1–3 day) ground-level **O₃** and **NO₂** forecasting and India-standard **AQI** health risk assessment, built around the **ISRO Smart India Hackathon (SIH) 2025** multi-site dataset.

---

## Key Features
- **Dual ML Forecasting Pipeline**: Trains separate `O₃` and `NO₂` regression pipelines (`SimpleImputer` + `XGBRegressor`, with `GradientBoostingRegressor` fallback) across 7 monitoring sites (`171,679` hourly records).
- **Chronological Evaluation**: Uses an 85/15 chronological train/test split to prevent temporal data leakage.
- **Live Weather & Air Quality Integration**: Fetches real-time meteorology, geocoding, and air quality from Open-Meteo APIs, with a calibrated seasonal fallback if external APIs are unreachable.
- **Interactive Dashboard**: Displays KPI cards, model confidence meter, health risk recommendations, Chart.js 3-day & 24-hour trends, Leaflet monitoring site map, and Web Speech API alert narration.

---

## Model Performance (Chronological 85/15 Split)
Evaluated on `25,752` held-out chronological samples (trained on `145,927` samples across 7 sites):

| Target | Model | RMSE (µg/m³) | MAE (µg/m³) |
| :--- | :--- | :---: | :---: |
| **O₃** | XGBRegressor | `32.127` | `20.447` |
| **NO₂** | XGBRegressor | `29.572` | `20.169` |

> **Note on inference inputs:** Live city forecasts use real-time Open-Meteo meteorological variables and fallback constants for satellite column features (`NO2_satellite`, `HCHO_satellite`, `ratio_satellite`) when live satellite feeds are unavailable.

---

## Project Structure
```text
PolluteAI/
├── backend/
│   ├── main.py              # FastAPI server & Open-Meteo integration
│   ├── train_models.py      # Data preprocessing, feature engineering & XGBoost training
│   └── model/               # Saved .pkl models and evaluation metadata
├── frontend/
│   ├── index.html           # Dashboard layout
│   ├── style.css            # Styling
│   └── app.js               # Charts, Leaflet map, API calls & TTS
├── Data_SIH_2025/           # 7-site training datasets and site coordinates
├── tests/
│   └── test_api.py          # Unit & API smoke tests
├── requirements.txt
└── start.bat                # Windows one-click train + run script
```

---

## Setup & Usage

1. **Create & activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train models**
   ```bash
   python backend/train_models.py
   ```

4. **Start the FastAPI server**
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
   Open `http://localhost:8000/app` in your browser (API docs at `http://localhost:8000/docs`).

5. **Run tests**
   ```bash
   python -m unittest discover -s tests -v
   ```

---

## API Endpoints
- `GET /` — Health check & model status
- `GET /predict_city?city=Delhi` — 3-day O₃, NO₂, and AQI forecast
- `GET /weather_now?lat=28.61&lon=77.20` — Live Open-Meteo weather
- `GET /sites` — Monitoring site coordinates & live AQI
- `POST /retrain` — Trigger model retraining (supports `X-Admin-Token` header when `AEROSENSE_ADMIN_TOKEN` is set)
