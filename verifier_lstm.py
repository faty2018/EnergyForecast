"""Vérifie que le modèle sauvegardé reproduit les prédictions utilisées par l'assistant."""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "src")
import numpy as np
from tensorflow import keras
from energyforecast import prepare_sequences as ps
from energyforecast.analyse import predictions

data, _ = ps.prepare()
p = keras.models.load_model("models/best_lstm.keras").predict(data["X_test"].astype("float32"), verbose=0).ravel()
csv = predictions().pred_kw.values
assert len(p) == len(csv), "Tailles différentes : relancer la partie évaluation"
garde = csv > 0   # les valeurs négatives ont été ramenées à 0
corr = np.corrcoef(p[garde], csv[garde])[0, 1]
assert corr > 0.98, f"Corrélation {corr:.4f} : CSV périmé, relancer la partie évaluation"
print(f"OK : {len(p)} prédictions, corrélation {corr:.5f}")
