"""Lit des pages (tableaux, graphes) avec un modèle vision Groq et les ajoute à la base documentaire.

Usage : python lire_graphes.py "nom_du_fichier.pdf" 30 31
"""
import base64
import os
import sys
import time
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "data" / "documents"
SORTIE = DOCS / "visuels"

CONSIGNE = (
    "Extract the data from the tables and charts on this page. Write short blocks of less than 400 characters. "
    "Each block starts with '## ' followed by the figure or table title, and is understandable on its own: "
    "repeat the country, year and unit. Copy only values you can read. Write 'unreadable' instead of guessing, "
    "and mark values estimated from a chart axis with 'approximately'. If the page has no table or chart, reply NONE."
)


def lire_page(client, page) -> str:
    image = base64.b64encode(page.get_pixmap(dpi=130).tobytes("png")).decode()
    reponse = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        reasoning_effort="none",
        max_completion_tokens=900,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": CONSIGNE},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
        ]}],
    )
    return (reponse.choices[0].message.content or "").strip()


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    load_dotenv(ROOT / ".env")
    client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=5)
    trouves = list(DOCS.rglob(sys.argv[1]))
    if not trouves:
        sys.exit(f"Fichier introuvable dans data/documents : {sys.argv[1]}")
    pdf = pymupdf.open(trouves[0])
    SORTIE.mkdir(exist_ok=True)

    for numero in map(int, sys.argv[2:]):
        cible = SORTIE / f"{trouves[0].stem}_page{numero}.txt"
        if cible.exists():
            print("Déjà lue :", cible.name)
            continue
        texte = lire_page(client, pdf[numero - 1])
        if not texte or texte.upper().startswith("NONE"):
            print(f"Page {numero} : aucun tableau ni graphe")
            continue
        cible.write_text(texte, encoding="utf-8")
        print("Enregistré :", cible.name)
        time.sleep(20)  # respecter les limites de l'offre gratuite


if __name__ == "__main__":
    main()