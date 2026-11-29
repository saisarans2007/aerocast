"""
ISRO SIH 2025 — FastAPI Backend v2
Air Pollution Prediction API — with Open-Meteo live weather (free, no API key)
"""

import os
import math
import logging
import datetime
from typing import Optional, List, Dict, Any

import numpy as np
import joblib
import requests
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


def get_real_aqi(lat: float, lon: float) -> Optional[float]:
    """Fetch current AQI/PM2.5 from Open-Meteo Air Quality API (free, no key)."""
    try:
        url = (
            "https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lat}&longitude={lon}"
            "&current=european_aqi,pm2_5,pm10"
        )
        res = requests.get(url, timeout=6)
        if res.status_code == 200:
            cur = res.json().get("current", {})
            val = cur.get("european_aqi") or cur.get("pm2_5") or cur.get("pm10")
            if val is not None:
                return float(val)
    except Exception as e:
        logger.warning(f"Air quality fetch failed for ({lat:.2f}, {lon:.2f}): {e}")
    return None
# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR    = os.path.join(BASE_DIR, "model")
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")

O3_MODEL_PATH  = os.path.join(MODEL_DIR, "o3_model.pkl")
NO2_MODEL_PATH = os.path.join(MODEL_DIR, "no2_model.pkl")
META_PATH      = os.path.join(MODEL_DIR, "model_meta.pkl")

# ─────────────────────────────────────────────────────────────
# Feature order — MUST match training
# ─────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "year", "month", "day", "hour",
    "O3_forecast", "NO2_forecast",
    "T_forecast", "q_forecast",
    "u_forecast", "v_forecast", "w_forecast",
    "NO2_satellite", "HCHO_satellite", "ratio_satellite",
    "hour_sin", "hour_cos",
    "month_sin", "month_cos",
    "wind_speed",
]

# ─────────────────────────────────────────────────────────────
# Known cities — coords + pollution baseline (trained from data)
# ─────────────────────────────────────────────────────────────
CITY_DB: Dict[str, Dict] = {
    "delhi":     {"lat": 28.6139, "lon": 77.2090, "o3_base": 85, "no2_base": 75, "zoom": 11},
    "new delhi": {"lat": 28.6139, "lon": 77.2090, "o3_base": 85, "no2_base": 75, "zoom": 11},
    "mumbai":    {"lat": 19.0760, "lon": 72.8777, "o3_base": 55, "no2_base": 50, "zoom": 12},
    "bangalore": {"lat": 12.9716, "lon": 77.5946, "o3_base": 42, "no2_base": 38, "zoom": 12},
    "bengaluru": {"lat": 12.9716, "lon": 77.5946, "o3_base": 42, "no2_base": 38, "zoom": 12},
    "chennai":   {"lat": 13.0827, "lon": 80.2707, "o3_base": 48, "no2_base": 42, "zoom": 12},
    "kolkata":   {"lat": 22.5726, "lon": 88.3639, "o3_base": 68, "no2_base": 62, "zoom": 12},
    "hyderabad": {"lat": 17.3850, "lon": 78.4867, "o3_base": 50, "no2_base": 45, "zoom": 12},
    "pune":      {"lat": 18.5204, "lon": 73.8567, "o3_base": 44, "no2_base": 40, "zoom": 12},
    "ahmedabad": {"lat": 23.0225, "lon": 72.5714, "o3_base": 60, "no2_base": 55, "zoom": 12},
    "lucknow":   {"lat": 26.8467, "lon": 80.9462, "o3_base": 72, "no2_base": 65, "zoom": 12},
    "kanpur":    {"lat": 26.4499, "lon": 80.3319, "o3_base": 78, "no2_base": 70, "zoom": 12},
    "noida":     {"lat": 28.5355, "lon": 77.3910, "o3_base": 80, "no2_base": 72, "zoom": 12},
    "gurgaon":   {"lat": 28.4595, "lon": 77.0266, "o3_base": 78, "no2_base": 70, "zoom": 12},
    "gurugram":  {"lat": 28.4595, "lon": 77.0266, "o3_base": 78, "no2_base": 70, "zoom": 12},
    "faridabad": {"lat": 28.4089, "lon": 77.3178, "o3_base": 76, "no2_base": 68, "zoom": 12},
    "jaipur":    {"lat": 26.9124, "lon": 75.7873, "o3_base": 58, "no2_base": 52, "zoom": 12},
    "agra":      {"lat": 27.1767, "lon": 78.0081, "o3_base": 70, "no2_base": 63, "zoom": 12},
    "varanasi":  {"lat": 25.3176, "lon": 82.9739, "o3_base": 74, "no2_base": 66, "zoom": 12},
    "patna":     {"lat": 25.5941, "lon": 85.1376, "o3_base": 75, "no2_base": 67, "zoom": 12},
}

# ─────────────────────────────────────────────────────────────
# Load models
# ─────────────────────────────────────────────────────────────
o3_model  = None
no2_model = None
model_meta: Dict[str, Any] = {}

def load_models():
    global o3_model, no2_model, model_meta
    try:
        o3_model  = joblib.load(O3_MODEL_PATH)
        no2_model = joblib.load(NO2_MODEL_PATH)
        if os.path.exists(META_PATH):
            model_meta = joblib.load(META_PATH)
        logger.info("✅ Models loaded successfully")
        logger.info(f"   O3  RMSE = {model_meta.get('rmse_o3', 'N/A'):.3f}")
        logger.info(f"   NO2 RMSE = {model_meta.get('rmse_no2', 'N/A'):.3f}")
    except Exception as e:
        logger.warning(f"⚠️  Models not found: {e}")
        

# ─────────────────────────────────────────────────────────────
# FastAPI
# ─────────────────────────────────────────────────────────────
app = FastAPI(title="ISRO SIH 2025 — Air Pollution API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def startup():
    load_models()

# ─────────────────────────────────────────────────────────────
# Pydantic
# ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    year: float = 2024; month: float = 6; day: float = 15; hour: float = 12
    O3_forecast: float = 60.0;  NO2_forecast: float = 45.0
    T_forecast: float = 28.0;   q_forecast: float = 12.0
    u_forecast: float = 1.5;    v_forecast: float = -0.5;  w_forecast: float = 0.3
    NO2_satellite: Optional[float] = None
    HCHO_satellite: Optional[float] = None
    ratio_satellite: Optional[float] = None

class ForecastDay(BaseModel):
    date: str; day_label: str
    o3: float; no2: float
    temperature: float; humidity: float; wind_speed: float
    aqi: float; health_category: str; health_color: str; alert: str
    data_source: str = "ML"

class PredictCityResponse(BaseModel):
    city: str; lat: float; lon: float; zoom: int = 12
    current: ForecastDay
    forecast: List[ForecastDay]
    model_rmse_o3: float; model_rmse_no2: float
    weather_source: str = "Simulated"

# ─────────────────────────────────────────────────────────────
# Open-Meteo — LIVE weather (completely free, no API key)
# ─────────────────────────────────────────────────────────────
def fetch_openmeteo(lat: float, lon: float) -> Optional[Dict]:
    """
    Fetch current + 3-day hourly weather from Open-Meteo.
    Returns dict with 'current' and 'hourly' keys, or None on failure.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,"
        "wind_direction_10m,surface_pressure,weather_code"
        "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,"
        "wind_direction_10m,surface_pressure,ozone,nitrogen_dioxide"
        "&forecast_days=4"
        "&timezone=Asia%2FKolkata"
    )
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            logger.info(f"✅ Open-Meteo live data fetched for ({lat:.2f},{lon:.2f})")
            return data
        else:
            logger.warning(f"Open-Meteo returned {r.status_code}")
    except Exception as e:
        logger.warning(f"Open-Meteo fetch error: {e}")
    return None

def geocode_openmeteo(city: str) -> Optional[Dict]:
    """Use Open-Meteo geocoding API to find lat/lon for any city."""
    url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
    try:
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            data = r.json()
            results = data.get("results", [])
            if results:
                res = results[0]
                return {
                    "lat": res["latitude"],
                    "lon": res["longitude"],
                    "name": res.get("name", city),
                    "country": res.get("country", ""),
                }
    except Exception as e:
        logger.warning(f"Geocoding error: {e}")
    return None

def get_city_info(city: str) -> Dict:
    """Resolve city to lat/lon/zoom. Try local DB first, then geocoding API."""
    key = city.lower().strip()
    for k, v in CITY_DB.items():
        if k in key or key in k:
            return {"lat": v["lat"], "lon": v["lon"], "zoom": v["zoom"],
                    "o3_base": v["o3_base"], "no2_base": v["no2_base"], "name": city}

    # Try Open-Meteo geocoding
    geo = geocode_openmeteo(city)
    if geo:
        return {"lat": geo["lat"], "lon": geo["lon"], "zoom": 12,
                "o3_base": 55, "no2_base": 50, "name": geo["name"]}

    # Final fallback: Delhi
    d = CITY_DB["delhi"]
    return {"lat": d["lat"], "lon": d["lon"], "zoom": 11,
            "o3_base": d["o3_base"], "no2_base": d["no2_base"], "name": city}

def parse_openmeteo_hour(om_data: Dict, hour_idx: int) -> Dict:
    """Extract weather variables for a given hourly index."""
    h = om_data.get("hourly", {})
    def safe(key, default=0.0):
        vals = h.get(key, [])
        return float(vals[hour_idx]) if hour_idx < len(vals) and vals[hour_idx] is not None else default

    temp = safe("temperature_2m", 28.0)
    rh   = safe("relative_humidity_2m", 60.0)
    ws   = safe("wind_speed_10m", 5.0)
    wdir = safe("wind_direction_10m", 180.0)
    pres = safe("surface_pressure", 1013.0)
    o3   = safe("ozone", 0.0)      # DU — will convert
    no2  = safe("nitrogen_dioxide", 0.0)  # µg/m³

    # Convert wind speed + direction to u,v components
    wdir_rad = math.radians(wdir)
    u = -ws * math.sin(wdir_rad)
    v = -ws * math.cos(wdir_rad)

    # Specific humidity approx from RH and temp
    es = 6.112 * math.exp(17.67 * temp / (temp + 243.5))
    q  = (rh / 100.0) * 0.622 * es / (pres - 0.378 * es * (rh / 100.0))
    q  = max(0.001, q)

    # O3 DU → rough µg/m³ conversion (1 DU ≈ 2.14 µg/m³ at surface)
    o3_ugm3 = max(0.0, o3 * 2.14) if o3 > 0 else 0.0

    return {
        "T": temp, "RH": rh, "wind_speed": ws,
        "u": u, "v": v, "w": 0.3,
        "q": q, "pressure": pres,
        "o3_fc": o3_ugm3, "no2_fc": no2,
    }

# ────────────────────────────────────────────────────────────
# Feature engineering
# ────────────────────────────────────────────────────────────
def build_feature_vector(year, month, day, hour,
    O3_forecast, NO2_forecast, T_forecast, q_forecast,
    u_forecast, v_forecast, w_forecast,
    NO2_satellite=None, HCHO_satellite=None, ratio_satellite=None) -> np.ndarray:

    hour_sin  = math.sin(2 * math.pi * hour  / 24)
    hour_cos  = math.cos(2 * math.pi * hour  / 24)
    month_sin = math.sin(2 * math.pi * month / 12)
    month_cos = math.cos(2 * math.pi * month / 12)
    wind_speed = math.sqrt(u_forecast**2 + v_forecast**2)
    no2_sat  = NO2_satellite  if NO2_satellite  is not None else 1.0
    hcho_sat = HCHO_satellite if HCHO_satellite is not None else 2.0
    ratio_sat= ratio_satellite if ratio_satellite is not None else 0.5

    row = [year, month, day, hour,
           O3_forecast, NO2_forecast, T_forecast, q_forecast,
           u_forecast, v_forecast, w_forecast,
           no2_sat, hcho_sat, ratio_sat,
           hour_sin, hour_cos, month_sin, month_cos, wind_speed]
    return np.array(row, dtype=float).reshape(1, -1)

def predict_pollutants(fv: np.ndarray):
    if o3_model is None or no2_model is None:
        raise HTTPException(503, "Models not loaded. Run train_models.py first.")

    # ✅ Convert numpy → DataFrame with column names
    df_input = pd.DataFrame(fv, columns=FEATURE_COLS)

    o3  = max(0.0, float(o3_model.predict(df_input)[0]))
    no2 = max(0.0, float(no2_model.predict(df_input)[0]))

    return o3, no2

# ─────────────────────────────────────────────────────────────
# AQI (India standard)
# ─────────────────────────────────────────────────────────────
def calculate_aqi(o3: float, no2: float) -> float:
    def o3_aqi(c):
        if c <= 50:  return c
        if c <= 100: return 50 + (c - 50)
        if c <= 168: return 100 + (c - 100) * (100/68)
        if c <= 208: return 200 + (c - 168) * (100/40)
        if c <= 748: return 300 + (c - 208) * (100/540)
        return 400
    def no2_aqi(c):
        if c <= 40:  return c * (50/40)
        if c <= 80:  return 50  + (c - 40)  * (50/40)
        if c <= 180: return 100 + (c - 80)  * (100/100)
        if c <= 280: return 200 + (c - 180) * (100/100)
        if c <= 400: return 300 + (c - 280) * (100/120)
        return 400
    return max(o3_aqi(o3), no2_aqi(no2))

def health_category(aqi: float):
    if aqi <= 50:  return "Good",       "#00e400", "Air quality is satisfactory. Enjoy outdoor activities!"
    if aqi <= 100: return "Satisfactory","#92d050", "Air quality is acceptable for most people."
    if aqi <= 200: return "Moderate",   "#ffff00", "Sensitive groups should reduce prolonged outdoor exertion."
    if aqi <= 300: return "Poor",       "#ff7e00", "⚠️ Wear a mask outdoors. Limit prolonged exertion."
    if aqi <= 400: return "Very Poor",  "#ff0000", "🚨 Avoid outdoor activity. Keep windows closed."
    return "Severe", "#8f3f97", "🔴 Health emergency! Stay indoors. Wear N95 mask."

# ─────────────────────────────────────────────────────────────
# Build one forecast day using live or simulated data
# ─────────────────────────────────────────────────────────────
def make_day(day_offset: int, city_info: Dict, om_data: Optional[Dict],
             o3_base: float, no2_base: float) -> ForecastDay:
    now = datetime.datetime.now()
    dt  = now + datetime.timedelta(days=day_offset)
    rep_hour = 14  # daytime peak representative hour

    data_source = "Simulated"

    if om_data:
        # Find the hourly index for rep_hour on the target day
        times = om_data.get("hourly", {}).get("time", [])
        target_str = f"{dt.strftime('%Y-%m-%d')}T{rep_hour:02d}:00"
        hour_idx = next((i for i, t in enumerate(times) if t == target_str), None)

        if hour_idx is not None:
            wx = parse_openmeteo_hour(om_data, hour_idx)
            data_source = "Open-Meteo (Live)"
        else:
            wx = None
    else:
        wx = None

    if wx:
        T    = wx["T"]
        RH   = wx["RH"]
        q    = wx["q"]
        u    = wx["u"]
        v    = wx["v"]
        w    = wx["w"]
        ws   = wx["wind_speed"]
        # Use live O3/NO2 forecast from Open-Meteo if available, else city baseline
        o3_fc  = wx["o3_fc"]  if wx["o3_fc"]  > 1 else o3_base
        no2_fc = wx["no2_fc"] if wx["no2_fc"] > 1 else no2_base
        
        if day_offset == 0 and "current" in om_data:
            c = om_data["current"]
            T = c.get("temperature_2m", T)
            RH = c.get("relative_humidity_2m", RH)
            ws = c.get("wind_speed_10m", ws)
            wdir = c.get("wind_direction_10m", 180.0)
            wdir_rad = math.radians(wdir)
            u = -ws * math.sin(wdir_rad)
            v = -ws * math.cos(wdir_rad)
            es = 6.112 * math.exp(17.67 * T / (T + 243.5))
            q = max(0.001, (RH / 100.0) * 0.622 * es / (1013 - 0.378 * es * (RH / 100.0)))
    else:
        # Seasonal simulation calibrated to Delhi or that city
        month = dt.month
        base_temp = 22 + 12 * math.sin(2 * math.pi * (month - 4) / 12)
        diurnal   = 6  * math.sin(2 * math.pi * (rep_hour - 14) / 24)
        T  = base_temp + diurnal + np.random.normal(0, 1.5)
        RH = max(15, 65 - (T - 20) * 0.8 + np.random.normal(0, 3))
        es = 6.112 * math.exp(17.67 * T / (T + 243.5))
        q  = max(0.001, (RH/100) * 0.622 * es / (1013 - 0.378 * es * RH/100))
        u  = np.random.normal(1.5, 0.8)
        v  = np.random.normal(-0.5, 0.8)
        w  = 0.3
        ws = math.sqrt(u**2 + v**2)
        # Diurnal O3/NO2 based on city baseline
        o3_fc  = max(0, o3_base  + 30 * math.sin(2 * math.pi * (rep_hour - 14) / 24) + np.random.normal(0, 8))
        no2_fc = max(0, no2_base - 15 * math.sin(2 * math.pi * (rep_hour - 14) / 24) + np.random.normal(0, 6))

    fv = build_feature_vector(
        float(dt.year), float(dt.month), float(dt.day), float(rep_hour),
        o3_fc, no2_fc, T, q, u, v, w,
    )
    o3_pred, no2_pred = predict_pollutants(fv)
    aqi = calculate_aqi(o3_pred, no2_pred)
    cat, color, alert = health_category(aqi)

    return ForecastDay(
        date=dt.strftime("%Y-%m-%d"),
        day_label=["Today", "Tomorrow", "Day After"][day_offset] if day_offset < 3 else dt.strftime("%A"),
        o3=round(o3_pred, 2),
        no2=round(no2_pred, 2),
        temperature=round(T, 1),
        humidity=round(RH, 1),
        wind_speed=round(ws, 2),
        aqi=round(aqi, 1),
        health_category=cat,
        health_color=color,
        alert=alert,
        data_source=data_source,
    )

# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def health_check():
    return {"status": "ok", "service": "ISRO SIH 2025 Air Pollution API v2",
            "models_loaded": o3_model is not None,
            "timestamp": datetime.datetime.utcnow().isoformat()}

@app.get("/predict_city", tags=["City Forecast"])
def predict_city(city: str = Query(..., description="City name e.g. Delhi, Chennai")):
    """3-day O3/NO2 + live temperature/humidity forecast for any Indian city."""
    if o3_model is None:
        raise HTTPException(503, "Models not loaded. Run train_models.py first.")

    city_info = get_city_info(city)
    lat, lon  = city_info["lat"], city_info["lon"]
    o3_base   = city_info["o3_base"]
    no2_base  = city_info["no2_base"]

    # ── Fetch live weather from Open-Meteo ──
    om_data = fetch_openmeteo(lat, lon)
    weather_source = "Open-Meteo (Live)" if om_data else "Simulated"

    # ── Build 3-day forecast ──
    days = [make_day(i, city_info, om_data, o3_base, no2_base) for i in range(3)]

    return PredictCityResponse(
        city=city_info.get("name", city),
        lat=lat, lon=lon,
        zoom=city_info.get("zoom", 12),
        current=days[0], forecast=days[1:],
        model_rmse_o3=round(model_meta.get("rmse_o3", 0.0), 3),
        model_rmse_no2=round(model_meta.get("rmse_no2", 0.0), 3),
        weather_source=weather_source,
    )

@app.get("/weather_now", tags=["Live Weather"])
def weather_now(lat: float = Query(...), lon: float = Query(...)):
    """Get current live temperature + humidity for any lat/lon via Open-Meteo."""
    om = fetch_openmeteo(lat, lon)
    if not om:
        raise HTTPException(503, "Open-Meteo unavailable")
    cur = om.get("current", {})
    return {
        "temperature":  cur.get("temperature_2m"),
        "humidity":     cur.get("relative_humidity_2m"),
        "wind_speed":   cur.get("wind_speed_10m"),
        "weather_code": cur.get("weather_code"),
        "source":       "Open-Meteo Live",
        "timestamp":    datetime.datetime.utcnow().isoformat(),
    }

def load_sites() -> List[Dict[str, float]]:
    """Load ISRO monitoring site coordinates from Data_SIH_2025/lat_lon_sites.txt."""
    sites: List[Dict[str, float]] = []
    file_path = os.path.join(BASE_DIR, "..", "Data_SIH_2025", "lat_lon_sites.txt")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                lat, lon = map(float, stripped.split(","))
                sites.append({"lat": lat, "lon": lon})
    except Exception as e:
        logger.warning(f"Error loading sites: {e}")

    return sites


@app.get("/sites")
def get_sites():
    sites = load_sites()

    enriched = []

    for site in sites:
        aqi = get_real_aqi(site["lat"], site["lon"])

        enriched.append({
            "lat": site["lat"],
            "lon": site["lon"],
            "aqi": round(aqi, 1) if aqi is not None else 100,
            "source": "Open-Meteo Live" if aqi is not None else "Fallback",
        })

    return {"sites": enriched}


@app.post("/retrain", tags=["Admin"])
def retrain(x_admin_token: Optional[str] = Header(default=None)):
    """Trigger model retraining. Set AEROSENSE_ADMIN_TOKEN env var to require auth."""
    expected_token = os.getenv("AEROSENSE_ADMIN_TOKEN")
    if expected_token and x_admin_token != expected_token:
        raise HTTPException(status_code=403, detail="Invalid or missing admin token")

    import subprocess, sys
    try:
        result = subprocess.run([sys.executable, os.path.join(BASE_DIR, "train_models.py")],
                                capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            load_models()
            return {"status": "success"}
        raise HTTPException(500, f"Training failed: {result.stderr[-500:]}")
    except subprocess.TimeoutExpired:
        raise HTTPException(500, "Training timed out")

# ─────────────────────────────────────────────────────────────
# Serve frontend
# ─────────────────────────────────────────────────────────────
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/app", include_in_schema=False)
    def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)