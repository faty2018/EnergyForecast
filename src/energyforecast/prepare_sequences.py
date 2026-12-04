"""
prepare_sequences.py  --  Personne A : préparation des données pour le LSTM
Projet EnergyForecast

Entrée  : data/processed/pv_clean.csv  (5 minutes, colonnes year/day_of_year/hour/minute + power_kw + météo)
Sorties : data/sequences/lstm_data.npz   (X_train, y_train, X_val, y_val, X_test, y_test)
          models/scaler_features.joblib
          models/scaler_target.joblib    (pour inverse_transform -> kW)
          data/sequences/config.json     (paramètres à partager avec B et C)

Côté Personne B / C :
    from energyforecast.prepare_sequences import load_sequences
    X_train, y_train, X_val, y_val, X_test, y_test, cfg = load_sequences()
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ----------------------------------------------------------------------
# PARAMÈTRES (à valider avec la Personne B)
# ----------------------------------------------------------------------
DATA_PATH = Path("data/processed/pv_clean.csv")
OUT_DIR = Path("data/sequences")
MODEL_DIR = Path("models")

TARGET_COL = "power_kw"
RESAMPLE_HOURLY = True      # True : 5 min -> 1 h ; False : garder le 5 min
LOOK_BACK = 24              # 24 pas : 24 h si horaire (si 5 min : mettre 288)
HORIZON = 1                 # prédire le pas suivant (t+1 h si horaire)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15            # le reste = test

# Colonnes de repérage temporel : ne sont PAS des variables d'entrée
TIME_COLS = ["year", "step", "day_of_year", "hour", "minute"]
BASE_YEAR = 2000            # year=1 -> 2001, 2 -> 2002, 3 -> 2003 (années fictives, 365 jours chacune)
ADD_TIME_FEATURES = True    # heure et jour de l'année en sin/cos


def build_datetime_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Reconstruit un vrai horodatage à partir de year / day_of_year / hour / minute."""
    start = pd.to_datetime((BASE_YEAR + df["year"]).astype(str), format="%Y")
    ts = (start
          + pd.to_timedelta(df["day_of_year"] - 1, unit="D")
          + pd.to_timedelta(df["hour"], unit="h")
          + pd.to_timedelta(df["minute"], unit="m"))
    return pd.DatetimeIndex(ts)


def load_dataframe(path: Path = DATA_PATH):
    raw = pd.read_csv(path)

    idx = build_datetime_index(raw)
    df = raw.drop(columns=[c for c in TIME_COLS if c in raw.columns])
    df.index = idx
    df.index.name = "datetime"
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # Garder uniquement les colonnes numériques (les booléens units_converted,
    # meteo_imputed, usable sont ignorés)
    df = df.select_dtypes(include=[np.number]).copy()

    if RESAMPLE_HOURLY:
        agg = {c: "mean" for c in df.columns}      # puissance (kW) et météo : moyenne horaire
        if "wind_gust_kmh" in agg:
            agg["wind_gust_kmh"] = "max"
        if "rain_daily_mm" in agg:
            agg["rain_daily_mm"] = "max"
        df = df.resample("1h").agg(agg)

    if df.isna().any().any():
        print("Valeurs manquantes -> interpolation temporelle :")
        print(df.isna().sum()[df.isna().sum() > 0])
        df = df.interpolate(method="time").ffill().bfill()

    if ADD_TIME_FEATURES:
        h = df.index.hour + df.index.minute / 60
        d = df.index.dayofyear
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)
        df["doy_sin"] = np.sin(2 * np.pi * d / 365)
        df["doy_cos"] = np.cos(2 * np.pi * d / 365)

    # La cible est toujours en première colonne
    cols = [TARGET_COL] + [c for c in df.columns if c != TARGET_COL]
    return df[cols], TARGET_COL


def chronological_split_indices(n: int):
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    return n_train, n_train + n_val


def make_sequences(values: np.ndarray, target_idx: int, look_back: int, horizon: int):
    X, y, idx = [], [], []
    for i in range(len(values) - look_back - horizon + 1):
        X.append(values[i : i + look_back])
        t = i + look_back + horizon - 1
        y.append(values[t, target_idx])
        idx.append(t)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(idx)


def prepare():
    df, target = load_dataframe()
    n = len(df)
    end_train, end_val = chronological_split_indices(n)
    print(f"Lignes : {n} | période : {df.index.min()} -> {df.index.max()}")
    print(f"Cible : {target} | {df.shape[1]} variables : {list(df.columns)}")

    # Scalers ajustés UNIQUEMENT sur le train
    scaler_x = MinMaxScaler().fit(df.iloc[:end_train].values)
    scaler_y = MinMaxScaler().fit(df.iloc[:end_train][[target]].values)

    scaled = scaler_x.transform(df.values)
    X, y, idx = make_sequences(scaled, 0, LOOK_BACK, HORIZON)

    m_train = idx < end_train
    m_val = (idx >= end_train) & (idx < end_val)
    m_test = idx >= end_val

    data = {
        "X_train": X[m_train], "y_train": y[m_train],
        "X_val": X[m_val],     "y_val": y[m_val],
        "X_test": X[m_test],   "y_test": y[m_test],
        "dates_test": df.index[idx[m_test]].astype(str).values,
    }
    cfg = {
        "target": target,
        "features": list(df.columns),
        "n_features": int(df.shape[1]),
        "resample_hourly": RESAMPLE_HOURLY,
        "look_back": LOOK_BACK,
        "horizon": HORIZON,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "n_train": int(m_train.sum()),
        "n_val": int(m_val.sum()),
        "n_test": int(m_test.sum()),
        "input_shape": [LOOK_BACK, int(df.shape[1])],
        "scaling": "MinMaxScaler ajusté sur le train uniquement",
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / "lstm_data.npz", **data)
    joblib.dump(scaler_x, MODEL_DIR / "scaler_features.joblib")
    joblib.dump(scaler_y, MODEL_DIR / "scaler_target.joblib")
    with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    print("\nFormes :")
    for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
        print(f"  {k:8s} {data[k].shape}")
    print(f"\nFichiers enregistrés dans {OUT_DIR}/ et {MODEL_DIR}/")
    return data, cfg


def load_sequences(path: Path = OUT_DIR / "lstm_data.npz"):
    d = np.load(path, allow_pickle=True)
    with open(OUT_DIR / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    return (d["X_train"], d["y_train"], d["X_val"], d["y_val"],
            d["X_test"], d["y_test"], cfg)


if __name__ == "__main__":
    prepare()
