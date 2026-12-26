"""Usage : python diag.py "question" "phrase anglaise attendue dans le PDF" """
import sys

sys.path.insert(0, "src")
from energyforecast.assistant import chercher, requete_anglaise
from energyforecast.rag import contexte_pages, get_vector_store

q = sys.argv[1] if len(sys.argv) > 1 else "Quels sont les obstacles à l'efficacité énergétique au Maroc ?"
attendu = (sys.argv[2] if len(sys.argv) > 2 else "lack of financial resources").lower()


def ok(texte):
    return attendu in " ".join(texte.lower().split())


store = get_vector_store(auto_sync=False)
print("Dans l'index :", [(c.doc_name, c.page) for c in store.chunks if ok(c.text)])
hits = chercher(store, q, requete_anglaise(q))
print("Rang :", next((i for i, h in enumerate(hits, 1) if ok(h.text)), None))
for p in contexte_pages(hits):
    print(p.doc_name, p.page, "<-- BON" if ok(p.text) else "")