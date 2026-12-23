import sys, uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
import pandas as pd
import streamlit as st
from energyforecast.assistant import REPORTS, creer_agent, llm_texte, rediger
from energyforecast.analyse import resume

st.set_page_config(page_title="EnergyForecast", page_icon="☀️", layout="wide")
st.title("☀️ EnergyForecast : assistant IA")

agent = st.cache_resource(creer_agent)()
st.session_state.setdefault("fil", str(uuid.uuid4()))
st.session_state.setdefault("historique", [])

courbe, analyse, chat = st.tabs(["Prévisions", "Analyse et rapport", "Chatbot"])
with courbe:
    d = pd.read_csv(REPORTS / "test_predictions.csv", index_col=0, parse_dates=True)
    jour = st.date_input("Début (7 jours)", d.index.min(), d.index.min(), d.index.max())
    fin = jour + pd.Timedelta(days=6)
    st.line_chart(d.loc[str(jour): str(fin)])

with analyse:
    st.caption(f"Période : {jour} à {fin} (à choisir dans l'onglet Prévisions)")
    faits = resume(jour, fin)
    with st.expander("Données réelles transmises à Gemini"):
        st.text(faits)
    a, b = st.columns(2)
    for bouton, rapport, col in [("Analyser", False, a), ("Générer le rapport", True, b)]:
        if col.button(bouton):
            try:
                with st.spinner("Gemini rédige..."):
                    texte = rediger(faits, rapport)
                st.session_state.resultat = (f"{jour}_{fin}", texte + "\n\n## Données sources\n```\n" + faits + "\n```")
            except Exception as e:
                st.error(f"Erreur Gemini : {e}")
    if "resultat" in st.session_state:
        nom, texte = st.session_state.resultat
        st.markdown(texte)
        st.download_button("Télécharger (.md)", texte, f"rapport_{nom}.md")

with chat:
    st.caption("Exemples : « Quelles sont les performances du modèle ? » · « Pourquoi un LSTM ? »")
    for role, texte in st.session_state.historique:
        st.chat_message(role).write(texte)

question = st.chat_input("Posez votre question")
if question:
    with chat:
        st.chat_message("user").write(question)
        try:
            with st.spinner("Réflexion..."):
                r = agent.invoke({"messages": [("user", question)]},
                                 {"configurable": {"thread_id": st.session_state.fil}, "recursion_limit": 10})
            reponse = llm_texte(r["messages"][-1])
        except Exception as e:
            reponse = f"Erreur : {e}"
            st.session_state.fil = str(uuid.uuid4())
        st.chat_message("assistant").write(reponse)
    st.session_state.historique += [("user", question), ("assistant", reponse)]
