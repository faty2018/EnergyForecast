"""Préparation des séquences temporelles pour `notebooks/03_lstm_pipeline.ipynb`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "pv_clean.csv"

TIMESTAMP_COL: str | None = None
TARGET_COL: str | None = None
LOOK_BACK: int = 24
HORIZON: int = 1
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15


def load_dataframe(path: Path = DATA_PATH) -> tuple[pd.DataFrame, str]:
    """Charge `pv_clean.csv`, agrège au pas horaire et place la cible en première colonne."""
    df = pd.read_csv(path)
    if "usable" in df.columns:
        df = df[df["usable"].astype(bool)].copy()

    if TIMESTAMP_COL and TIMESTAMP_COL in df.columns:
        df["datetime"] = pd.to_datetime(df[TIMESTAMP_COL])
    else:
        base_year = df["year"].astype(int) + 2000
        df["datetime"] = (
            pd.to_datetime(base_year.astype(str) + "-01-01", format="%Y-%m-%d")
            + pd.to_timedelta(df["day_of_year"].astype(int) - 1, unit="D")
            + pd.to_timedelta(df["hour"].astype(int), unit="h")
            + pd.to_timedelta(df["minute"].astype(int), unit="m")
        )

    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"]).set_index("datetime")

    drop_cols = {"year", "step", "day_of_year", "hour", "minute", "units_converted", "meteo_imputed", "usable"}
    numeric_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
    hourly = df[numeric_cols].resample("1h").mean()

    missing = hourly.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print("Valeurs manquantes -> interpolation temporelle :")
        print(missing)
    hourly = hourly.interpolate(method="time").dropna()

    hourly["hour_sin"] = np.sin(2 * np.pi * hourly.index.hour / 24.0)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly.index.hour / 24.0)
    hourly["doy_sin"] = np.sin(2 * np.pi * hourly.index.dayofyear / 365.25)
    hourly["doy_cos"] = np.cos(2 * np.pi * hourly.index.dayofyear / 365.25)

    target = TARGET_COL if (TARGET_COL and TARGET_COL in hourly.columns) else "power_kw"
    cols = [target] + [c for c in hourly.columns if c != target]
    return hourly[cols], target


def chronological_split_indices(n: int) -> tuple[int, int]:
    """Retourne les indices de fin de train et de validation (split chronologique)."""
    end_train = int(n * TRAIN_RATIO)
    end_val = int(n * (TRAIN_RATIO + VAL_RATIO))
    return end_train, end_val


def _make_windows(values: np.ndarray, look_back: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(look_back, len(values) - horizon + 1):
        xs.append(values[i - look_back : i])
        ys.append(values[i + horizon - 1, 0])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def prepare() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Prépare X_train/y_train, X_val/y_val, X_test/y_test normalisés sur le train."""
    df, target = load_dataframe()
    n = len(df)
    end_train, end_val = chronological_split_indices(n)

    scaler = MinMaxScaler()
    scaler.fit(df.iloc[:end_train].values)
    scaled = scaler.transform(df.values)

    train_vals = scaled[:end_train]
    val_vals = scaled[end_train - LOOK_BACK : end_val]
    test_vals = scaled[end_val - LOOK_BACK :]

    X_train, y_train = _make_windows(train_vals, LOOK_BACK, HORIZON)
    X_val, y_val = _make_windows(val_vals, LOOK_BACK, HORIZON)
    X_test, y_test = _make_windows(test_vals, LOOK_BACK, HORIZON)

    data = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }
    cfg = {
        "target": target,
        "features": df.columns.tolist(),
        "look_back": LOOK_BACK,
        "horizon": HORIZON,
        "input_shape": [LOOK_BACK, df.shape[1]],
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
    }
    return data, cfg
