"""Pipeline Machine Learning / Deep Learning (LSTM) pour EnergyForecast.

Charge les données nettoyées, prépare les séquences temporelles, charge le modèle
pré-entraîné `models/best_lstm.keras` (sans réentraînement) et calcule les
métriques d'évaluation (MAE, RMSE, R², MAPE).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_CLEAN_PATH = ROOT / "data" / "processed" / "pv_clean.csv"
MODELS_DIR = ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_lstm.keras"
REPORTS_DIR = ROOT / "reports"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
EVALUATION_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.csv"
EXPERIMENTS_PATH = REPORTS_DIR / "lstm_experiments.csv"

FEATURE_PRIORITY = [
    "power_kw",
    "solar_rad_wm2",
    "temp_c",
    "humidity_pct",
    "wind_speed_kmh",
    "pressure_hpa",
    "dewpoint_c",
    "wind_gust_kmh",
    "precip_hourly_mm",
    "rain_daily_mm",
    "wind_dir_deg",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]


def load_clean_data(path: Path = DATA_CLEAN_PATH) -> pd.DataFrame:
    """Charge le dataset photovoltaïque nettoyé et construit l'index temporel."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset introuvable : {path}")

    df = pd.read_csv(path)
    if "usable" in df.columns:
        df = df[df["usable"].astype(bool)].copy()

    base_year = df["year"].astype(int) + 2000
    timestamps = (
        pd.to_datetime(base_year.astype(str) + "-01-01", format="%Y-%m-%d")
        + pd.to_timedelta(df["day_of_year"].astype(int) - 1, unit="D")
        + pd.to_timedelta(df["hour"].astype(int), unit="h")
        + pd.to_timedelta(df["minute"].astype(int), unit="m")
    )
    df["timestamp"] = timestamps
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).set_index("timestamp")
    return df


def prepare_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrège les mesures 5 minutes au pas horaire et ajoute les composantes cycliques."""
    numeric_cols = [
        c for c in df.columns
        if c not in {"year", "step", "day_of_year", "hour", "minute", "units_converted", "meteo_imputed", "usable"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    hourly = df[numeric_cols].resample("1h").mean().interpolate(method="time").dropna()
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly.index.hour / 24.0)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly.index.hour / 24.0)
    hourly["doy_sin"] = np.sin(2 * np.pi * hourly.index.dayofyear / 365.25)
    hourly["doy_cos"] = np.cos(2 * np.pi * hourly.index.dayofyear / 365.25)
    return hourly


def build_sequences(values: np.ndarray, target_idx: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Construit les fenêtres glissantes (X, y) pour prédiction à t+1."""
    xs, ys = [], []
    for i in range(seq_len, len(values)):
        xs.append(values[i - seq_len : i])
        ys.append(values[i, target_idx])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mape_threshold_kw: float = 10.0) -> dict[str, float]:
    """Calcule MAE, RMSE, R² et MAPE (sur les périodes actives >= seuil)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    active = y_true >= mape_threshold_kw
    if np.any(active):
        mape = float(np.mean(np.abs((y_true[active] - y_pred[active]) / y_true[active])) * 100.0)
    else:
        mape = float("nan")

    return {
        "MAE_kW": round(mae, 3),
        "RMSE_kW": round(rmse, 3),
        "R2": round(r2, 4),
        "MAPE_pct": round(mape, 2) if not np.isnan(mape) else None,
    }


def load_best_lstm(model_path: Path = BEST_MODEL_PATH):
    """Charge le modèle Keras pré-entraîné sans le modifier."""
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle LSTM introuvable : {model_path}")
    import tensorflow as tf  # Import paresseux pour éviter le coût au démarrage si non requis

    return tf.keras.models.load_model(model_path, compile=False)


def _select_feature_columns(hourly: pd.DataFrame, n_features: int) -> list[str]:
    ordered = [c for c in FEATURE_PRIORITY if c in hourly.columns]
    remaining = [c for c in hourly.columns if c not in ordered]
    candidates = ordered + remaining
    if len(candidates) < n_features:
        raise ValueError(
            f"Le modèle attend {n_features} variables, mais seulement {len(candidates)} sont disponibles."
        )
    return candidates[:n_features]


def run_lstm_evaluation(save_reports: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exécute l'inférence du modèle `best_lstm.keras` sur le jeu de test et calcule les métriques."""
    model = load_best_lstm()
    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    _, seq_len, n_features = input_shape

    raw_df = load_clean_data()
    hourly = prepare_hourly_features(raw_df)
    feature_cols = _select_feature_columns(hourly, n_features)
    target_idx = feature_cols.index("power_kw")

    years = sorted(hourly.index.year.unique())
    test_year = years[-1]
    train_df = hourly[hourly.index.year < test_year][feature_cols]
    test_df = hourly[hourly.index.year == test_year][feature_cols]

    scaler = MinMaxScaler()
    scaler.fit(train_df.values)

    # Inclure les `seq_len` dernières heures d'entraînement pour amorcer la première séquence du test
    full_test_input = pd.concat([train_df.tail(seq_len), test_df])
    scaled_test = scaler.transform(full_test_input.values)
    X_test, y_test_scaled = build_sequences(scaled_test, target_idx=target_idx, seq_len=seq_len)

    y_pred_scaled = model.predict(X_test, verbose=0).reshape(-1)

    # Inversion de la normalisation uniquement sur la colonne cible power_kw
    power_min = float(scaler.data_min_[target_idx])
    power_range = float(scaler.data_max_[target_idx] - scaler.data_min_[target_idx])
    y_true = y_test_scaled * power_range + power_min
    y_pred = np.clip(y_pred_scaled * power_range + power_min, 0.0, None)

    pred_df = pd.DataFrame(
        {"real_kw": y_true, "pred_kw": y_pred},
        index=test_df.index[: len(y_true)],
    )
    pred_df.index.name = "timestamp"

    lstm_metrics = {"model": "LSTM (best_lstm)", **compute_metrics(y_true, y_pred)}
    persistence_pred = np.roll(y_true, 1)
    persistence_pred[0] = y_true[0]
    baseline_metrics = {"model": "Persistence (t-1h)", **compute_metrics(y_true, persistence_pred)}
    metrics_df = pd.DataFrame([lstm_metrics, baseline_metrics])

    if save_reports:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(TEST_PREDICTIONS_PATH)
        metrics_df.to_csv(EVALUATION_METRICS_PATH, index=False)

    return pred_df, metrics_df


def ensure_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retourne les prédictions et métriques existantes, ou les génère via `best_lstm.keras`."""
    if TEST_PREDICTIONS_PATH.exists() and EVALUATION_METRICS_PATH.exists():
        preds = pd.read_csv(TEST_PREDICTIONS_PATH, index_col=0, parse_dates=True)
        metrics = pd.read_csv(EVALUATION_METRICS_PATH)
        return preds, metrics
    return run_lstm_evaluation(save_reports=True)


def get_dataset_overview() -> dict[str, Any]:
    """Calcule les statistiques descriptives globales du dataset photovoltaïque."""
    df = load_clean_data()
    hourly = prepare_hourly_features(df)
    return {
        "n_rows_5min": int(len(df)),
        "n_hours": int(len(hourly)),
        "n_years": int(hourly.index.year.nunique()),
        "start_date": str(hourly.index.min().date()),
        "end_date": str(hourly.index.max().date()),
        "max_power_kw": round(float(hourly["power_kw"].max()), 2),
        "mean_power_kw": round(float(hourly["power_kw"].mean()), 2),
        "total_energy_mwh": round(float(hourly["power_kw"].sum() / 1000.0), 2),
        "mean_temp_c": round(float(hourly["temp_c"].mean()), 2) if "temp_c" in hourly else None,
        "mean_solar_wm2": round(float(hourly["solar_rad_wm2"].mean()), 2) if "solar_rad_wm2" in hourly else None,
        "hourly_df": hourly,
    }
