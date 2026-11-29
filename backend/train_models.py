"""
ISRO SIH 2025 - Air Pollution Prediction ML Training Pipeline
Trains O3 and NO2 prediction models using multi-site data
"""

import os
import glob
import logging
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "Data_SIH_2025")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Feature columns (FIXED ORDER — never change)
# ─────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "year", "month", "day", "hour",
    "O3_forecast", "NO2_forecast",
    "T_forecast", "q_forecast",
    "u_forecast", "v_forecast", "w_forecast",
    "NO2_satellite", "HCHO_satellite", "ratio_satellite",
    # engineered
    "hour_sin", "hour_cos",
    "month_sin", "month_cos",
    "wind_speed",
]

TARGET_O3 = "O3_target"
TARGET_NO2 = "NO2_target"


# ─────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────
def load_datasets(data_dir: str) -> pd.DataFrame:
    """Load and combine all site training CSVs from data_dir."""
    pattern = os.path.join(data_dir, "site_*_train_data.csv")
    files = sorted(glob.glob(pattern))
    
    if not files:
        raise FileNotFoundError(f"No training CSVs found in: {data_dir}")
    
    logger.info(f"Found {len(files)} dataset files")
    dfs = []
    for f in files:
        site_id = os.path.basename(f).split("_")[1]
        df = pd.read_csv(f)
        df["site_id"] = int(site_id)
        dfs.append(df)
        logger.info(f"  Loaded {os.path.basename(f)}: {len(df)} rows")
    
    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"Combined dataset: {len(combined)} rows")
    return combined


# ─────────────────────────────────────────────────────────────
# Preprocessing & feature engineering
# ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and engineer features."""
    # Drop rows where BOTH targets are missing
    df = df.dropna(subset=[TARGET_O3, TARGET_NO2], how="all").copy()
    
    # Convert year/month/day/hour to int
    for col in ["year", "month", "day", "hour"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Cyclic time encoding
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    
    # Wind speed magnitude
    df["wind_speed"] = np.sqrt(df["u_forecast"]**2 + df["v_forecast"]**2)
    
    # Clip negative forecasts (physical constraint)
    for col in ["O3_forecast", "NO2_forecast"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    
    # Remove duplicate rows
    subset_cols = ["year", "month", "day", "hour", "site_id"] if "site_id" in df.columns else None
    if subset_cols:
        df = df.drop_duplicates(subset=subset_cols)

    # Sort chronologically so train/test split avoids temporal data leakage
    time_cols = [c for c in ["year", "month", "day", "hour"] if c in df.columns]
    if time_cols:
        df = df.sort_values(time_cols).reset_index(drop=True)

    logger.info(f"After preprocessing: {len(df)} rows")
    return df


def get_features_targets(df: pd.DataFrame):
    """Extract feature matrix and target arrays."""
    # Only use columns that exist
    avail_features = [c for c in FEATURE_COLS if c in df.columns]
    missing_features = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_features:
        logger.warning(f"Missing feature columns (will impute with 0): {missing_features}")
        for c in missing_features:
            df[c] = 0.0
    
    X = df[FEATURE_COLS].copy()
    y_o3 = df[TARGET_O3].copy()
    y_no2 = df[TARGET_NO2].copy()
    
    return X, y_o3, y_no2


# ─────────────────────────────────────────────────────────────
# Model building
# ─────────────────────────────────────────────────────────────
def build_model(target_name: str) -> Pipeline:
    """Return best model pipeline for given target."""
    try:
        from xgboost import XGBRegressor
        logger.info(f"Using XGBoost for {target_name}")
        regressor = XGBRegressor(
            n_estimators=400,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
    except ImportError:
        logger.info(f"XGBoost not available, using GradientBoostingRegressor for {target_name}")
        regressor = GradientBoostingRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
    
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", regressor),
    ])
    return pipeline


# ─────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────
def train_and_save(X, y_o3, y_no2):
    """Train models using a chronological 85/15 split and save to disk."""
    split_idx = int(len(X) * 0.85)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    yo3_train, yo3_test = y_o3.iloc[:split_idx], y_o3.iloc[split_idx:]
    yno2_train, yno2_test = y_no2.iloc[:split_idx], y_no2.iloc[split_idx:]

    logger.info(f"Chronological split — Train size: {len(X_train)}, Test size: {len(X_test)}")

    # ── O3 model ──
    logger.info("Training O3 model...")
    mask_o3 = ~yo3_train.isna()
    o3_model = build_model("O3")
    o3_model.fit(X_train[mask_o3], yo3_train[mask_o3])

    mask_test_o3 = ~yo3_test.isna()
    yo3_pred = o3_model.predict(X_test[mask_test_o3])
    rmse_o3 = float(np.sqrt(mean_squared_error(yo3_test[mask_test_o3], yo3_pred)))
    mae_o3 = float(mean_absolute_error(yo3_test[mask_test_o3], yo3_pred))
    logger.info(f"O3 Model  — RMSE: {rmse_o3:.4f} µg/m³, MAE: {mae_o3:.4f} µg/m³")

    # ── NO2 model ──
    logger.info("Training NO2 model...")
    mask_no2 = ~yno2_train.isna()
    no2_model = build_model("NO2")
    no2_model.fit(X_train[mask_no2], yno2_train[mask_no2])

    mask_test_no2 = ~yno2_test.isna()
    yno2_pred = no2_model.predict(X_test[mask_test_no2])
    rmse_no2 = float(np.sqrt(mean_squared_error(yno2_test[mask_test_no2], yno2_pred)))
    mae_no2 = float(mean_absolute_error(yno2_test[mask_test_no2], yno2_pred))
    logger.info(f"NO2 Model — RMSE: {rmse_no2:.4f} µg/m³, MAE: {mae_no2:.4f} µg/m³")

    # Save
    o3_path = os.path.join(MODEL_DIR, "o3_model.pkl")
    no2_path = os.path.join(MODEL_DIR, "no2_model.pkl")
    meta_path = os.path.join(MODEL_DIR, "model_meta.pkl")

    joblib.dump(o3_model, o3_path)
    joblib.dump(no2_model, no2_path)

    meta = {
        "feature_cols": FEATURE_COLS,
        "split_strategy": "chronological_85_15",
        "rmse_o3": rmse_o3,
        "mae_o3": mae_o3,
        "rmse_no2": rmse_no2,
        "mae_no2": mae_no2,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }
    joblib.dump(meta, meta_path)

    logger.info(f"Models saved → {MODEL_DIR}")
    logger.info(f"  o3_model.pkl  (RMSE={rmse_o3:.3f}, MAE={mae_o3:.3f})")
    logger.info(f"  no2_model.pkl (RMSE={rmse_no2:.3f}, MAE={mae_no2:.3f})")

    return rmse_o3, rmse_no2


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("ISRO SIH 2025 — Air Pollution ML Training Pipeline")
    logger.info("=" * 60)
    
    df = load_datasets(DATA_DIR)
    df = preprocess(df)
    X, y_o3, y_no2 = get_features_targets(df)
    
    logger.info(f"Feature matrix shape: {X.shape}")
    rmse_o3, rmse_no2 = train_and_save(X, y_o3, y_no2)
    
    logger.info("=" * 60)
    logger.info("Training COMPLETE")
    logger.info(f"  O3  RMSE = {rmse_o3:.3f} µg/m³")
    logger.info(f"  NO2 RMSE = {rmse_no2:.3f} µg/m³")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
