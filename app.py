"""Interface Streamlit principale : Dashboard, Energy Forecast (LSTM) et Energy Assistant (RAG)."""
import os
import sys
import uuid
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

sys.path.insert(0, str(Path(__file__).parent / "src"))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from energyforecast.analyse import resume
from energyforecast.assistant import (
    ask_energy_assistant,
    creer_agent,
    rediger,
)
from energyforecast.ml import (
    EXPERIMENTS_PATH,
    ensure_predictions,
    get_dataset_overview,
    run_lstm_evaluation,
)
from energyforecast.rag import get_vector_store

st.set_page_config(
    page_title="EnergyForecast — Prévision PV & Energy Assistant",
    page_icon="☀️",
    layout="wide",
)

st.title("☀️ EnergyForecast : Prévision Photovoltaïque & Energy Assistant")
st.caption("Analyse énergétique, prévision par réseau LSTM et assistant conversationnel RAG spécialisé dans l'énergie.")


@st.cache_resource(show_spinner="Chargement de l'assistant...")
def load_assistant():
    return creer_agent()


@st.cache_data(show_spinner="Chargement des données et métriques LSTM...")
def load_ml_artifacts():
    preds, metrics = ensure_predictions()
    overview = get_dataset_overview()
    return preds, metrics, overview


st.session_state.setdefault("fil", str(uuid.uuid4()))
st.session_state.setdefault("historique", [])  # list of dicts: {role, content, sources}

def onglet_assistant():
    try:
        agent = load_assistant()
        with st.spinner("Indexation des documents..."):
            stats = get_vector_store().get_stats()
    except Exception as e:
        st.error("Impossible de démarrer l'assistant.")
        st.exception(e)
        return

    if stats["total_chunks"] == 0:
        st.warning("Aucun document indexé : placez des fichiers PDF ou TXT dans `data/documents/`, puis rechargez la page.")

    def afficher(msg):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Sources utilisées ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        st.caption(f"**{s['doc_name']}** | page {s['page']} | pertinence {s['score']}")


    zone = st.container()
    with zone:
        for msg in st.session_state.historique:
            afficher(msg)

    question = st.chat_input("Posez votre question sur l'énergie...")

    if not question:
        return

    with zone:
        message = {"role": "user", "content": question}
        afficher(message)
        st.session_state.historique.append(message)

        with st.spinner("Génération de la réponse..."):
            try:
                out = ask_energy_assistant(agent, question, st.session_state.fil)
                reponse = {"role": "assistant", "content": out["answer"], "sources": out["sources"]}
            except Exception as e:
                reponse = {"role": "assistant", "content": f"Erreur : {type(e).__name__} : {e}"}
                st.session_state.fil = str(uuid.uuid4())

        afficher(reponse)
        st.session_state.historique.append(reponse)


try:
    preds_df, metrics_df, overview = load_ml_artifacts()
    ml_ready = True
    ml_error = None
except Exception as e:
    ml_ready = False
    ml_error = str(e)
    preds_df, metrics_df, overview = pd.DataFrame(), pd.DataFrame(), {}

tab_dashboard, tab_forecast, tab_assistant = st.tabs(
    ["📊 Dashboard", "📈 Energy Forecast", "🤖 Energy Assistant"]
)

# ==============================================================================
# A. DASHBOARD
# ==============================================================================
with tab_dashboard:
    st.subheader("Présentation du projet & Statistiques énergétiques")
    st.markdown(
        "**EnergyForecast** combine un modèle Deep Learning **LSTM** (entraîné sur des mesures photovoltaïques "
        "et météorologiques initialement relevées toutes les 5 minutes) avec une architecture **RAG** "
        "(FastEmbed + LangGraph + Groq) dédiée exclusivement au domaine énergétique."
    )

    if not ml_ready:
        st.error(f"Impossible de charger les données/prédictions : {ml_error}")
    else:
        lstm_row = metrics_df.iloc[0] if not metrics_df.empty else {}
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Mesures 5 min", f"{overview['n_rows_5min']:,}".replace(",", " "))
        c2.metric("Puissance max", f"{overview['max_power_kw']:.1f} kW")
        c3.metric("MAE (Test)", f"{lstm_row.get('MAE_kW', 'N/A')} kW")
        c4.metric("RMSE (Test)", f"{lstm_row.get('RMSE_kW', 'N/A')} kW")
        c5.metric("R² (Test)", f"{lstm_row.get('R2', 'N/A')}")

        hourly = overview["hourly_df"]
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### Profil journalier moyen de production (kW)")
            hourly_profile = hourly.groupby(hourly.index.hour)["power_kw"].mean()
            fig1, ax1 = plt.subplots(figsize=(6, 3.5))
            ax1.plot(hourly_profile.index, hourly_profile.values, marker="o", color="#f59e0b", linewidth=2)
            ax1.fill_between(hourly_profile.index, hourly_profile.values, alpha=0.15, color="#f59e0b")
            ax1.set_xlabel("Heure de la journée")
            ax1.set_ylabel("Puissance moyenne (kW)")
            ax1.grid(alpha=0.3)
            st.pyplot(fig1)
            plt.close(fig1)

        with col_right:
            st.markdown("#### Production mensuelle moyenne (kW)")
            monthly_profile = hourly["power_kw"].resample("ME").mean()
            fig2, ax2 = plt.subplots(figsize=(6, 3.5))
            ax2.plot(monthly_profile.index, monthly_profile.values, color="#0ea5e9", linewidth=1.8)
            ax2.set_xlabel("Date")
            ax2.set_ylabel("Puissance moyenne (kW)")
            ax2.grid(alpha=0.3)
            st.pyplot(fig2)
            plt.close(fig2)

        st.markdown("#### Indicateurs de performance du modèle retenu (`best_lstm.keras`)")
        st.dataframe(metrics_df, width="stretch", hide_index=True)

# ==============================================================================
# B. ENERGY FORECAST
# ==============================================================================
with tab_forecast:
    st.subheader("Prévisions LSTM & Analyse de performance")

    if not ml_ready:
        st.error(f"Pipeline ML indisponible : {ml_error}")
    else:
        col_ctrl1, col_ctrl2 = st.columns([3, 1])
        with col_ctrl1:
            min_d = preds_df.index.min().date()
            max_d = preds_df.index.max().date()
            jour = st.date_input("Date de début (fenêtre de 7 jours)", value=min_d, min_value=min_d, max_value=max_d)
        with col_ctrl2:
            st.write("")
            if st.button("🔄 Recalculer les prédictions LSTM"):
                with st.spinner("Inférence du modèle best_lstm.keras en cours..."):
                    preds_df, metrics_df = run_lstm_evaluation(save_reports=True)
                    st.cache_data.clear()
                    st.success("Prédictions et métriques mises à jour.")

        fin = pd.Timestamp(jour) + pd.Timedelta(days=6)
        window_df = preds_df.loc[str(jour) : str(fin.date())]

        st.markdown(f"#### Valeurs réelles vs prédites ({jour} → {fin.date()})")
        st.line_chart(window_df[["real_kw", "pred_kw"]])

        fig_cmp, ax_cmp = plt.subplots(figsize=(10, 3.5))
        ax_cmp.plot(window_df.index, window_df["real_kw"], label="Réel (kW)", color="#10b981", linewidth=1.8)
        ax_cmp.plot(window_df.index, window_df["pred_kw"], label="Prédit LSTM (kW)", color="#ef4444", linestyle="--", linewidth=1.6)
        ax_cmp.set_ylabel("Puissance (kW)")
        ax_cmp.legend()
        ax_cmp.grid(alpha=0.3)
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.markdown("#### Métriques d'évaluation (Test)")
            st.dataframe(metrics_df, width="stretch", hide_index=True)
        with col_m2:
            if EXPERIMENTS_PATH.exists():
                st.markdown("#### Comparaison des architectures LSTM (Validation)")
                exp_df = pd.read_csv(EXPERIMENTS_PATH)[["name", "units", "val_rmse", "val_r2", "n_params"]].round(4)
                st.dataframe(exp_df, width="stretch", hide_index=True)

        st.divider()
        st.markdown("#### Analyse & Rapport automatique sur la période sélectionnée")
        faits = resume(jour, fin.date())
        with st.expander("Données réelles calculées sur la période"):
            st.text(faits)

        col_a, col_b = st.columns(2)
        for label, is_report, col in [("Analyser la période", False, col_a), ("Générer le rapport complet", True, col_b)]:
            if col.button(label):
                try:
                    with st.spinner("Rédaction en cours..."):
                        texte = rediger(faits, is_report)
                    st.session_state.resultat = (
                        f"{jour}_{fin.date()}",
                        texte + "\n\n## Données sources\n```\n" + faits + "\n```",
                    )
                except Exception as e:
                    st.error(f"Erreur LLM : {e}")

        if "resultat" in st.session_state:
            nom, texte = st.session_state.resultat
            st.markdown(texte)
            st.download_button("⬇️ Télécharger le rapport (.md)", texte, f"rapport_{nom}.md")

# ==============================================================================
# C. ENERGY ASSISTANT
# ==============================================================================
with tab_assistant:
    onglet_assistant()