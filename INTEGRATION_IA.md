# Couche IA générative
Pipeline : données -> prétraitement -> LSTM -> reports/*.csv -> analyse (pandas) -> Gemini (LangGraph + RAG) -> Streamlit

| Fichier | Rôle |
|---|---|
| src/energyforecast/analyse.py | calcule les faits (énergie, pics, tendance, historique) |
| src/energyforecast/assistant.py | Gemini, agent LangGraph, outils, RAG, rédaction |
| app.py | graphiques, analyse, rapport, chatbot |
| verifier_lstm.py | contrôle modèle / prédictions |
| docs/ | base documentaire du RAG |

## Lancement
    uv add langgraph langchain-google-genai fastembed streamlit python-dotenv
    copy .env.example .env      (puis mettre la clé de https://aistudio.google.com/api-keys ; .env dans .gitignore)
    uv run python verifier_lstm.py
    uv run streamlit run app.py

## Soutenance
- Le LSTM calcule les chiffres ; Gemini les explique. Il ne remplace pas le modèle et n'est pas entraîné.
- Anti-invention : chiffres calculés en Python, donnés au LLM par outils ; les faits sources sont affichés.
- LangGraph : l'agent choisit un outil, lit le résultat, puis répond. RAG : il retrouve les passages du projet.
- Valeur ajoutée : questions en langage naturel, synthèses et rapports lisibles.
- Limites : prévision à 1 heure sur données historiques ; le LLM peut mal interpréter, à relire.
