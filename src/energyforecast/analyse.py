"""Faits calculés à partir des fichiers réels. Le LLM commente ces chiffres, il n'en crée aucun."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

def predictions():
    return pd.read_csv(ROOT / "reports/test_predictions.csv", index_col=0, parse_dates=True)

def historique(debut, fin):
    """Énergie moyenne par jour (kWh) aux mêmes dates des années précédentes (year 1 = 2001)."""
    d = pd.read_csv(ROOT / "data/processed/pv_clean.csv", usecols=["year", "day_of_year", "power_kw"])
    jours = pd.date_range(debut, fin).dayofyear
    d = d[d.day_of_year.isin(jours) & (d.year < pd.Timestamp(debut).year - 2000)]
    return (d.groupby(["year", "day_of_year"]).power_kw.mean() * 24).groupby("year").mean().round(0)

def resume(debut, fin):
    s = predictions().loc[str(debut):str(fin)]
    if s.empty:
        d = predictions()
        return f"Aucune donnée. Jeu de test : {d.index.min()} à {d.index.max()}."
    j = s.resample("D").sum()
    n = len(j)
    t = j if n <= 14 else s.resample("W").sum()
    ecart = (s.pred_kw - s.real_kw).abs()
    tendance = ""
    if n >= 4:
        a, b = j.pred_kw.iloc[:n // 2].mean(), j.pred_kw.iloc[n // 2:].mean()
        tendance = f"Tendance (2e moitié vs 1re, prédit) : {100 * (b - a) / max(a, 1):+.1f} %\n"
    h = historique(debut, fin)
    return (f"Période {s.index.min()} à {s.index.max()} ({n} jours, jeu de test)\n"
            f"Énergie prédite {s.pred_kw.sum():.0f} kWh, réelle {s.real_kw.sum():.0f} kWh\n"
            f"Moyenne prédite par jour {j.pred_kw.mean():.0f} kWh\n"
            f"Jour le plus fort (prédit) {j.pred_kw.idxmax().date()} : {j.pred_kw.max():.0f} kWh\n"
            f"Jour le plus faible (prédit) {j.pred_kw.idxmin().date()} : {j.pred_kw.min():.0f} kWh\n"
            f"Pic horaire prédit {s.pred_kw.max():.0f} kW le {s.pred_kw.idxmax()}\n"
            f"{tendance}MAE {ecart.mean():.0f} kW, erreur maximale {ecart.max():.0f} kW\n"
            f"Historique, moyenne réelle par jour aux mêmes dates (kWh) par année : {h.to_dict()}\n"
            f"Énergie (kWh) par {'jour' if n <= 14 else 'semaine'} :\n{t.round(0).to_string()}")
