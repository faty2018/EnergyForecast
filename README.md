# EnergyForecast — Prévision Photovoltaïque (LSTM) & Energy Assistant (RAG)

**EnergyForecast** est une application intelligente d'analyse énergétique, de prévision de puissance photovoltaïque (`power_kw`) par réseau de neurones **LSTM**, et d'assistance conversationnelle spécialisée exclusivement dans le domaine de l'énergie (**Energy Assistant**) via une architecture **RAG** (FastEmbed + base vectorielle persistante + LangGraph + Gemini).

## Architecture du projet

```text
EnergyForecast/
├── app.py                              # Interface Streamlit (Dashboard, Energy Forecast, Energy Assistant)
├── pyproject.toml                      # Dépendances Python (>=3.12)
├── .env.example                        # Modèle de configuration des variables d'environnement
├── data/
│   ├── processed/pv_clean.csv          # Données PV nettoyées (pas de 5 minutes)
│   ├── documents/                      # Base documentaire PDF/TXT organisée par catégories (10 thèmes)
│   └── vector_store/                   # Base vectorielle FAISS persistante (index.faiss, chunks.json, manifest.json)
├── models/
│   └── best_lstm.keras                 # Meilleur modèle LSTM pré-entraîné
├── reports/
│   ├── lstm_experiments.csv            # Résultats des expérimentations LSTM
│   ├── evaluation_metrics.csv          # Métriques sur le jeu de test (MAE, RMSE, R², MAPE)
│   └── test_predictions.csv            # Prédictions réelles vs prédites sur le jeu de test
├── src/energyforecast/
│   ├── ml.py                           # Préparation des séries, chargement best_lstm.keras, inférence & métriques
│   ├── rag.py                          # Extraction PDF/TXT, chunking, FastEmbed, base vectorielle persistante
│   ├── analyse.py                      # Calculs factuels par période pour les rapports
│   └── assistant.py                    # Graphe LangGraph (classification domaine -> RAG -> génération)
└── tests/
    └── test_energyforecast.py          # Tests fonctionnels (RAG, Energy Assistant, LSTM)
```

## Installation et configuration

1. **Activer l'environnement Python** (avec `uv` ou `venv`) :
   ```bash
   uv sync
   ```
   *(ou utiliser l'environnement virtuel `.venv` déjà présent)*

2. **Configurer les variables d'environnement** :
   Copier `.env.example` vers `.env` et renseigner votre clé API Google Gemini :
   ```env
   GOOGLE_API_KEY=votre_cle_ici
   GEMINI_MODEL=gemini-3.8-flash
   ```
   > **Note :** En l'absence de `GOOGLE_API_KEY`, le pipeline RAG, la base vectorielle FastEmbed, le filtrage de domaine et l'inférence LSTM fonctionnent localement (l'assistant bascule alors en mode RAG extractif local).

## Exécution

### Lancer l'application Streamlit
```bash
uv run streamlit run app.py
```
*(ou `streamlit run app.py` avec le `.venv` activé)*

### Générer / vérifier les prédictions et métriques LSTM
Au premier lancement de l'application, `ensure_predictions()` génère automatiquement `reports/test_predictions.csv` et `reports/evaluation_metrics.csv` à partir de `models/best_lstm.keras` (sans réentraînement). Vous pouvez aussi exécuter :
```bash
uv run python -c "import sys; sys.path.insert(0, 'src'); from energyforecast.ml import ensure_predictions; p, m = ensure_predictions(); print(m)"
```

### Lancer les tests fonctionnels
```bash
uv run python -m unittest discover -s tests -v
```
