import sys
sys.path.insert(0, "src")
from energyforecast import rag

lire, encoder = rag.extract_pages, rag.embed_texts
total = 0

def lire_avec_suivi(path):
    print("Lecture :", path.name, flush=True)
    return lire(path)

def encoder_avec_suivi(textes):
    global total
    vecteurs = encoder(textes)
    total += len(textes)
    print("Passages encodés :", total, flush=True)
    return vecteurs

rag.extract_pages, rag.embed_texts = lire_avec_suivi, encoder_avec_suivi
print(rag.get_vector_store(auto_sync=False).sync_index())