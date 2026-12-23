"""Assistant IA : agent LangGraph + RAG + LLM Gemini, branché sur les résultats du LSTM."""
import json, os, re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .analyse import resume

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
load_dotenv(ROOT / ".env")

# ---------- RAG : documentation + texte des notebooks ----------
@lru_cache(maxsize=1)
def _index():
    textes = [f.read_text(encoding="utf-8") for f in [ROOT / "README.md", *ROOT.glob("docs/*.md")] if f.exists()]
    for nb in ROOT.glob("notebooks/*.ipynb"):
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        textes.append("\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))
    morceaux = []
    for t in textes:
        for bloc in re.split(r"\n(?=#{1,3} )", t):
            morceaux += [bloc[i:i + 800] for i in range(0, len(bloc), 700) if len(bloc[i:i + 800].strip()) > 40]
    morceaux = list(dict.fromkeys(morceaux))
    modele = TextEmbedding("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return modele, morceaux, _normaliser(modele.embed(morceaux))

def _normaliser(vecteurs):
    import numpy as np
    v = np.array(list(vecteurs))
    return v / np.linalg.norm(v, axis=1, keepdims=True)

@tool
def chercher_documentation(question: str) -> str:
    """Cherche dans la documentation du projet (données, préparation, LSTM, choix, limites)."""
    modele, morceaux, vecteurs = _index()
    scores = vecteurs @ _normaliser(modele.embed([question]))[0]
    return "\n---\n".join(morceaux[i] for i in scores.argsort()[::-1][:3])

# ---------- Outils sur les résultats ----------
def _predictions():
    return pd.read_csv(REPORTS / "test_predictions.csv", index_col=0, parse_dates=True)

@tool
def performances_modele() -> str:
    """Métriques sur le test (MAE, RMSE en kW, R2, baselines) et comparaison des architectures."""
    m = pd.read_csv(REPORTS / "evaluation_metrics.csv").round(3)
    e = pd.read_csv(REPORTS / "lstm_experiments.csv")[["name", "val_rmse", "val_r2", "n_params"]].round(4)
    return f"TEST\n{m.to_string(index=False)}\n\nVALIDATION (échelle normalisée)\n{e.to_string(index=False)}"

@tool
def analyser_periode(debut: str, fin: str) -> str:
    """Résumé d'une période AAAA-MM-JJ : énergie prédite et réelle, pics, tendance, historique."""
    return resume(debut, fin)

@tool
def detail_journee(date: str) -> str:
    """Valeurs heure par heure (réel, prédit, en kW) d'une journée AAAA-MM-JJ du jeu de test."""
    d = _predictions()
    s = d.loc[date:date]
    s = s[(s.real_kw > 0) | (s.pred_kw > 50)]
    if s.empty:
        return f"Aucune donnée. Le test couvre {d.index.min()} à {d.index.max()}."
    return s.round(0).to_string()

@tool
def pires_erreurs(n: int = 5) -> str:
    """Les n heures du test où le modèle s'est le plus trompé."""
    d = _predictions()
    d["erreur"] = d.pred_kw - d.real_kw
    return d.loc[d.erreur.abs().nlargest(min(n, 15)).index].round(0).to_string()

OUTILS = [chercher_documentation, performances_modele, analyser_periode, detail_journee, pires_erreurs]

CONSIGNE = """Tu es l'assistant du projet EnergyForecast (prévision de puissance photovoltaïque par LSTM).
Réponds dans la langue de l'utilisateur, brièvement. Pour tout chiffre ou fait sur le projet, utilise un outil ;
n'invente rien. Si l'information manque, dis-le. Les prédictions portent sur le jeu de test historique,
pas sur le futur réel : le modèle prévoit seulement 1 heure à l'avance. Si on demande « demain » ou
« cette semaine », explique que ce n'est pas disponible et propose une date du jeu de test.
Les recommandations sont des conseils généraux : présente-les comme tels."""

# ---------- Graphe LangGraph : agent <-> outils ----------
def creer_llm():
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY absente du fichier .env")
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"), max_retries=3, timeout=60)

def rediger(faits: str, rapport: bool = False) -> str:
    """Analyse courte ou rapport complet, uniquement à partir des faits fournis."""
    plan = ("un rapport Markdown avec les sections : Résumé, Variations, Périodes fortes et faibles, "
            "Tendances, Recommandations, Limites et incertitudes" if rapport else
            "une analyse brève : évolution, comparaison à l'historique, recommandations")
    consigne = (f"Rédige en français {plan}. Utilise uniquement les chiffres des FAITS, sans en calculer "
                "de nouveaux ni inventer de cause (météo, panne). Ce sont des prévisions à 1 heure "
                "rejouées sur un jeu de test, pas une prévision du futur.")
    return llm_texte(creer_llm().invoke([SystemMessage(consigne), HumanMessage("FAITS\n" + faits)]))

def llm_texte(message) -> str:
    c = message.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") if isinstance(b, dict) else b for b in c)

def creer_agent():
    llm = creer_llm().bind_tools(OUTILS)

    def agent(etat: MessagesState):
        msgs = etat["messages"]
        tours = [i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)]
        recents = msgs[tours[-3:][0]:]   # 3 derniers échanges : économise le quota
        return {"messages": [llm.invoke([SystemMessage(CONSIGNE), *recents])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(OUTILS))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=MemorySaver())
