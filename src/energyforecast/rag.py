"""Système RAG spécialisé énergie : chargement PDF/TXT, chunking, FastEmbed et base vectorielle FAISS persistante."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = ROOT / "data" / "documents"
VECTOR_STORE_DIR = ROOT / "data" / "vector_store"
FAISS_INDEX_FILE = VECTOR_STORE_DIR / "index.faiss"
CHUNKS_FILE = VECTOR_STORE_DIR / "chunks.json"
MANIFEST_FILE = VECTOR_STORE_DIR / "manifest.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
INDEX_VERSION = "v4_faiss_450_pages"


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    doc_name: str
    source: str
    page: int
    category: str
    doc_hash: str


@dataclass
class SearchResult:
    text: str
    doc_name: str
    source: str
    page: int
    category: str
    score: float


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    """Charge et met en cache le modèle FastEmbed multilingue (FR/EN)."""
    return TextEmbedding(EMBEDDING_MODEL_NAME, threads=4)


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Génère les embeddings L2-normalisés avec FastEmbed."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    model = get_embedding_model()
    vecs = np.array(list(model.embed(texts, batch_size=32)), dtype=np.float32)
    return _normalize_vectors(vecs)


def clean_text(text: str) -> str:
    """Nettoie le texte extrait tout en préservant la structure en paragraphes."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode_pdf_literal(raw_bytes: bytes) -> str:
    """Décode une chaîne PDF littérale (octal \\ddd, échappements \\( \\) \\n, Latin-1)."""
    out = bytearray()
    i = 0
    n = len(raw_bytes)
    while i < n:
        b = raw_bytes[i]
        if b == 92 and i + 1 < n:  # backslash '\'
            nxt = raw_bytes[i + 1]
            if 48 <= nxt <= 55:  # octal \ddd
                oct_digits = raw_bytes[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
            escape_map = {
                ord("n"): 10,
                ord("r"): 13,
                ord("t"): 9,
                ord("b"): 8,
                ord("f"): 12,
                ord("("): 40,
                ord(")"): 41,
                ord("\\"): 92,
            }
            if nxt in escape_map:
                out.append(escape_map[nxt])
                i += 2
                continue
            i += 2
            continue
        out.append(b)
        i += 1
    return bytes(out).decode("latin-1", errors="ignore")


def _extract_text_from_pdf_stream(data: bytes) -> str:
    """Extrait le texte lisible d'un flux de contenu PDF décompressé."""
    parts: list[str] = []
    # Extraire les blocs BT ... ET ou les opérateurs Tj / TJ
    for m in re.finditer(rb"\(((?:\\.|[^\\()])*)\)\s*Tj|\[((?:\\.|[^\[\]])*)\]\s*TJ", data, flags=re.DOTALL):
        if m.group(1) is not None:
            parts.append(_decode_pdf_literal(m.group(1)))
        elif m.group(2) is not None:
            arr_bytes = m.group(2)
            # Joindre les morceaux d'un tableau TJ en respectant les espacements (kerning < -120)
            tokens = re.findall(rb"\(((?:\\.|[^\\()])*)\)|(-?\d+(?:\.\d+)?)", arr_bytes)
            buf: list[str] = []
            for lit, num in tokens:
                if lit:
                    buf.append(_decode_pdf_literal(lit))
                elif num:
                    try:
                        if float(num) < -120:
                            buf.append(" ")
                    except ValueError:
                        pass
            parts.append("".join(buf))
    return clean_text(" ".join(parts))


def _extract_pdf_pure_python(raw_bytes: bytes) -> list[tuple[int, str]]:
    """Extracteur PDF léger et rapide sans dépendance externe avec numérotation de pages réaliste."""
    # Découpage linéaire par 'endobj' (évite le backtracking lent des regex sur gros PDF)
    objects: dict[int, bytes] = {}
    obj_header_re = re.compile(rb"(\d+)\s+\d+\s+obj\b(.*)$", flags=re.DOTALL)
    for part in raw_bytes.split(b"endobj"):
        m = obj_header_re.search(part)
        if m:
            objects[int(m.group(1))] = m.group(2)

    page_texts: list[str] = []
    page_type_re = re.compile(rb"/Type\s*/Page\b(?!s)")
    contents_re = re.compile(rb"/Contents\s+(?:(\d+)\s+\d+\s+R|\[([^\]]+)\])")
    ref_re = re.compile(rb"(\d+)\s+\d+\s+R")
    stream_re = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", flags=re.DOTALL)

    page_objs = [
        (obj_id, body)
        for obj_id, body in sorted(objects.items())
        if page_type_re.search(body)
    ]

    for _, page_body in page_objs[:120]:
        contents_match = contents_re.search(page_body)
        if not contents_match:
            continue
        stream_ids: list[int] = []
        if contents_match.group(1):
            stream_ids.append(int(contents_match.group(1)))
        elif contents_match.group(2):
            stream_ids.extend(int(x) for x in ref_re.findall(contents_match.group(2)))

        chunks_for_page: list[str] = []
        for sid in stream_ids:
            obj_body = objects.get(sid, b"")
            if len(obj_body) > 500_000:
                continue
            sm = stream_re.search(obj_body)
            if not sm:
                continue
            s_data = sm.group(1)
            try:
                s_data = zlib.decompress(s_data)
            except Exception:
                pass
            txt = _extract_text_from_pdf_stream(s_data)
            if txt:
                chunks_for_page.append(txt)
        joined = clean_text("\n".join(chunks_for_page))
        # Ignorer les pages sans véritable contenu textuel (ex. tableaux purement numériques)
        if len(joined) > 40 and len(re.findall(r"[A-Za-zÀ-ÿ]{3,}", joined)) >= 5:
            page_texts.append(joined)

    if page_texts:
        return [(idx, txt) for idx, txt in enumerate(page_texts, start=1)]

    # Fallback si l'arbre /Page n'est pas standard
    extracted_blocks: list[str] = []
    for sm in stream_re.finditer(raw_bytes):
        data = sm.group(1)
        try:
            data = zlib.decompress(data)
        except Exception:
            pass
        joined = _extract_text_from_pdf_stream(data)
        if len(joined) > 40 and len(re.findall(r"[A-Za-zÀ-ÿ]{3,}", joined)) >= 5:
            extracted_blocks.append(joined)

    return [(idx, block) for idx, block in enumerate(extracted_blocks, start=1)]


def extract_pages(file_path: Path) -> list[tuple[int, str]]:
    """Extrait le texte page par page d'un fichier PDF ou TXT."""
    ext = file_path.suffix.lower()
    if ext == ".txt":
        raw_bytes = file_path.read_bytes()
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                text = clean_text(raw_bytes.decode(enc))
                return [(1, text)] if text else []
            except UnicodeDecodeError:
                continue
        return []

    if ext == ".pdf":
        # 1. pypdf si disponible
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(file_path))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = clean_text(page.extract_text() or "")
                if txt:
                    pages.append((idx, txt))
            if pages:
                return pages
        except ImportError:
            pass

        # 2. PyMuPDF (fitz) si disponible
        try:
            import pymupdf  # type: ignore

            doc = pymupdf.open(str(file_path))
            pages = []
            for idx, page in enumerate(doc, start=1):
                txt = clean_text(page.get_text() or "")
                if txt:
                    pages.append((idx, txt))
            if pages:
                return pages
        except ImportError:
            pass

        # 4. pdfminer.six si disponible
        try:
            from pdfminer.high_level import extract_pages as miner_pages  # type: ignore
            from pdfminer.layout import LTTextContainer  # type: ignore

            pages = []
            for idx, page_layout in enumerate(miner_pages(str(file_path)), start=1):
                texts = [el.get_text() for el in page_layout if isinstance(el, LTTextContainer)]
                txt = clean_text("\n".join(texts))
                if txt:
                    pages.append((idx, txt))
            if pages:
                return pages
        except ImportError:
            pass

        # 5. Fallback Python pur
        return _extract_pdf_pure_python(file_path.read_bytes())

    raise ValueError(f"Format non supporté : {ext}")


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
    """Découpe un texte en chunks cohérents avec chevauchement."""
    if not text:
        return []
    sections = re.split(r"\n(?=#{1,3}\s)", text)
    chunks: list[str] = []
    for section in sections:
        sec = section.strip()
        if len(sec) <= chunk_size:
            if len(sec) >= 40:
                chunks.append(sec)
            continue
        step = max(chunk_size - overlap, 100)
        for start in range(0, len(sec), step):
            piece = sec[start : start + chunk_size].strip()
            if len(piece) >= 40:
                chunks.append(piece)
            if start + chunk_size >= len(sec):
                break
    return chunks


def compute_file_hash(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def _infer_category(file_path: Path, docs_dir: Path) -> str:
    try:
        rel = file_path.relative_to(docs_dir)
        if len(rel.parts) > 1:
            return rel.parts[0]
    except ValueError:
        pass
    return "general"


_MARQUES_REFERENCE = re.compile(
    r"https?://|www\.|\baccessed\b|\bavailable at\b|\((?:19|20)\d\d[a-z]?\)\s*[,.]?\s*[“\"‘]",
    flags=re.IGNORECASE,
)


def est_bibliographie(texte: str) -> bool:
    """Vrai si le passage contient au moins deux marques de référence bibliographique."""
    return len(_MARQUES_REFERENCE.findall(texte)) >= 2


def _tableaux(path: Path, page: int) -> str:
    """Réécrit les tableaux détectés ligne par ligne, avec le nom de colonne devant chaque valeur."""
    try:
        import pymupdf

        lignes = []
        with pymupdf.open(path) as doc:
            for table in doc[page - 1].find_tables().tables:
                rangs = [[" ".join((c or "").split()) for c in r] for r in table.extract()]
                if len(rangs) < 2:
                    continue
                entetes = rangs[0]
                for r in rangs[1:]:
                    lignes.append(" | ".join(f"{e}: {v}" if e else v for e, v in zip(entetes, r) if v))
        return "\n".join(lignes)
    except Exception:
        return ""


@lru_cache(maxsize=8)
def _pages_du_fichier(path: Path, mtime: float) -> dict[int, str]:
    return dict(extract_pages(path))


def contexte_pages(hits: list[SearchResult], max_pages: int = 4, max_car: int = 5000) -> list[SearchResult]:
    """Construit le contexte des meilleures pages sans jamais couper les passages trouvés."""
    groupes: dict[tuple[str, int], list[SearchResult]] = {}
    for h in hits:
        source, page = h.source, h.page
        # Une transcription "nom_page17.txt" renvoie à la page 17 de "nom.pdf"
        m = re.fullmatch(r"(.+)_page(\d+)\.txt", h.doc_name)
        if m:
            pdf = next(DOCUMENTS_DIR.rglob(f"{m.group(1)}.pdf"), None)
            if pdf:
                source, page = pdf.relative_to(ROOT).as_posix(), int(m.group(2))
        groupes.setdefault((source, page), []).append(h)

    pages: list[SearchResult] = []
    for (source, page), trouves in list(groupes.items())[:max_pages]:
        path = ROOT / source
        try:
            texte = _pages_du_fichier(path, path.stat().st_mtime).get(page, "")
        except OSError:
            texte = ""

        entete = ""
        if path.suffix.lower() == ".pdf":
            relue = DOCUMENTS_DIR / "visuels" / f"{path.stem}_page{page}.txt"
            if relue.exists():
                entete = "TRANSCRIPTION DU TABLEAU/GRAPHE (prioritaire) :\n" + relue.read_text(encoding="utf-8")
            else:
                tableaux = _tableaux(path, page)
                if tableaux:
                    entete = "LIGNES DES TABLEAUX :\n" + tableaux

        complet = f"{entete}\n\nTEXTE DE LA PAGE :\n{texte}" if entete else texte
        limite = max(max_car, min(len(entete) + 2500, 6500))

        # Les passages trouvés passent toujours en premier : ils ne sont jamais perdus
        passages: list[str] = []
        taille = 0
        for h in trouves:
            if h.text in passages:
                continue
            if passages and taille + len(h.text) > 2500:
                break
            passages.append(h.text)
            taille += len(h.text)
        complet = "PASSAGES TROUVÉS :\n" + "\n...\n".join(passages) + "\n\nPAGE :\n" + complet

        premier = trouves[0]
        pages.append(SearchResult(complet[:limite], path.name, source, page, premier.category, premier.score))
    return pages


class EnergyVectorStore:
    """Base vectorielle locale persistante sous FAISS pour la documentation énergétique."""

    def __init__(
        self,
        docs_dir: Path = DOCUMENTS_DIR,
        store_dir: Path = VECTOR_STORE_DIR,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.store_dir = Path(store_dir)
        self.index_file = self.store_dir / "index.faiss"
        self.chunks_file = self.store_dir / "chunks.json"
        self.manifest_file = self.store_dir / "manifest.json"

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)

        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks: list[DocumentChunk] = []
        self.manifest: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.index_file.exists() and self.chunks_file.exists() and self.manifest_file.exists():
            try:
                manifest_data = json.loads(self.manifest_file.read_text(encoding="utf-8"))
                if manifest_data.get("__index_version__") != INDEX_VERSION:
                    self._reset_memory()
                    return
                self.index = faiss.read_index(str(self.index_file))
                raw_chunks = json.loads(self.chunks_file.read_text(encoding="utf-8"))
                self.chunks = [DocumentChunk(**c) for c in raw_chunks]
                self.manifest = {k: v for k, v in manifest_data.items() if k != "__index_version__"}
                if self.index.ntotal != len(self.chunks):
                    self._reset_memory()
            except Exception:
                self._reset_memory()

    def _reset_memory(self) -> None:
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks = []
        self.manifest = {}

    def _save(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_file))
        # Supprimer l'ancien format numpy s'il existe encore
        legacy_npy = self.store_dir / "vectors.npy"
        if legacy_npy.exists():
            legacy_npy.unlink()
        self.chunks_file.write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        payload_manifest = {"__index_version__": INDEX_VERSION, **self.manifest}
        self.manifest_file.write_text(
            json.dumps(payload_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _remove_sources_from_memory(self, sources_to_remove: set[str]) -> None:
        if not sources_to_remove or not self.chunks:
            return
        keep_indices = [i for i, c in enumerate(self.chunks) if c.source not in sources_to_remove]
        new_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        if keep_indices and self.index.ntotal > 0:
            kept_vecs = np.vstack([self.index.reconstruct(i) for i in keep_indices]).astype(np.float32)
            new_index.add(kept_vecs)
        self.index = new_index
        self.chunks = [self.chunks[i] for i in keep_indices]
        for src in sources_to_remove:
            self.manifest.pop(src, None)

    def _disk_files_by_source(self) -> dict[str, Path]:
        disk_files = sorted(
            p for p in self.docs_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        disk_by_source: dict[str, Path] = {}
        for p in disk_files:
            try:
                rel = p.relative_to(ROOT).as_posix()
            except ValueError:
                rel = p.as_posix()
            disk_by_source[rel] = p
        return disk_by_source

    def needs_sync(self) -> bool:
        """Vérifie rapidement si FAISS doit être synchronisé avec data/documents/."""
        if not self.index_file.exists() or not self.manifest_file.exists():
            return True
        disk_by_source = self._disk_files_by_source()
        if set(self.manifest.keys()) - set(disk_by_source.keys()):
            return True
        known_hashes = {m.get("doc_hash") for m in self.manifest.values()}
        for rel_source, path in disk_by_source.items():
            meta = self.manifest.get(rel_source)
            file_hash = compute_file_hash(path)
            if meta is None:
                if file_hash not in known_hashes:
                    return True
            elif meta.get("doc_hash") != file_hash:
                return True
        return False

    def sync_index(self, force_reindex: bool = False) -> dict[str, Any]:
        """Synchronise la base vectorielle persistante avec `data/documents/`."""
        if force_reindex:
            self._reset_memory()

        disk_by_source = self._disk_files_by_source()

        # 1. Supprimer de l'index les fichiers absents du disque ou modifiés
        removed_sources = set(self.manifest.keys()) - set(disk_by_source.keys())
        modified_sources: set[str] = set()
        for rel_source, path in disk_by_source.items():
            existing_meta = self.manifest.get(rel_source)
            if existing_meta and existing_meta.get("doc_hash") != compute_file_hash(path):
                modified_sources.add(rel_source)

        to_purge = removed_sources | modified_sources
        if to_purge:
            self._remove_sources_from_memory(to_purge)

        # 2. Identifier fichiers nouveaux, modifiés ou dupliqués
        seen_hashes: dict[str, str] = {
            meta["doc_hash"]: src for src, meta in self.manifest.items()
        }
        seen_chunk_texts: set[str] = {c.text for c in self.chunks}

        new_chunks: list[DocumentChunk] = []
        duplicates_skipped: list[str] = []
        indexed_files = 0

        for rel_source, path in disk_by_source.items():
            file_hash = compute_file_hash(path)
            existing_meta = self.manifest.get(rel_source)

            # Déjà indexé et inchangé
            if existing_meta and existing_meta.get("doc_hash") == file_hash:
                continue

            # Doublon exact d'un autre document déjà indexé
            if file_hash in seen_hashes and seen_hashes[file_hash] != rel_source:
                duplicates_skipped.append(rel_source)
                continue

            pages = extract_pages(path)
            category = _infer_category(path, self.docs_dir)
            doc_chunks_count = 0
            for page_num, page_text in pages:
                for idx, piece in enumerate(chunk_text(page_text)):
                    if piece in seen_chunk_texts:
                        continue
                    seen_chunk_texts.add(piece)
                    chunk_id = hashlib.md5(f"{rel_source}:{page_num}:{idx}:{piece[:40]}".encode("utf-8")).hexdigest()[:12]
                    new_chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            text=piece,
                            doc_name=path.name,
                            source=rel_source,
                            page=page_num,
                            category=category,
                            doc_hash=file_hash,
                        )
                    )
                    doc_chunks_count += 1

            if doc_chunks_count == 0:
                continue

            seen_hashes[file_hash] = rel_source
            self.manifest[rel_source] = {
                "doc_name": path.name,
                "category": category,
                "doc_hash": file_hash,
                "num_chunks": doc_chunks_count,
            }
            indexed_files += 1

        if new_chunks:
            texts_to_embed = [c.text for c in new_chunks]
            for start in range(0, len(texts_to_embed), 128):
                batch_vecs = embed_texts(texts_to_embed[start : start + 128])
                self.index.add(batch_vecs)
            self.chunks.extend(new_chunks)

        if to_purge or new_chunks or force_reindex:
            self._save()

        return {
            "total_documents": len(self.manifest),
            "total_chunks": len(self.chunks),
            "indexed_files": indexed_files,
            "removed_files": len(removed_sources),
            "duplicates_skipped": duplicates_skipped,
        }

    def add_document(self, filename: str, content_bytes: bytes, category: str = "custom") -> dict[str, Any]:
        """Ajoute un nouveau document PDF/TXT, gère les doublons et met à jour l'index."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Extension non supportée : {ext}. Utilisez .pdf ou .txt.")

        new_hash = hashlib.sha256(content_bytes).hexdigest()
        for src, meta in self.manifest.items():
            if meta.get("doc_hash") == new_hash:
                return {"status": "duplicate", "message": f"Document déjà présent dans l'index ({src})."}

        safe_cat = re.sub(r"[^a-zA-Z0-9_\-]", "_", category.strip()) or "custom"
        target_dir = self.docs_dir / safe_cat
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name
        target_path = target_dir / safe_name
        target_path.write_bytes(content_bytes)

        stats = self.sync_index(force_reindex=False)
        return {"status": "added", "path": str(target_path), "stats": stats}

    def delete_document(self, source: str) -> bool:
        """Supprime un document du disque et de la base vectorielle persistante."""
        target = ROOT / source if not Path(source).is_absolute() else Path(source)
        deleted_file = False
        if target.exists() and target.is_file():
            target.unlink()
            deleted_file = True
        if source in self.manifest:
            self._remove_sources_from_memory({source})
            self._save()
            return True
        return deleted_file

    def search(self, query: str, top_k: int = 4, min_score: float = 0.25) -> list[SearchResult]:
        """Recherche sémantique FAISS des passages les plus pertinents."""
        if not query.strip() or len(self.chunks) == 0 or self.index.ntotal == 0:
            return []
        q_vec = embed_texts([query])
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_vec, k)

        results: list[SearchResult] = []
        for score_val, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            sc = float(score_val)
            if sc < min_score:
                continue
            c = self.chunks[int(idx)]
            results.append(
                SearchResult(
                    text=c.text,
                    doc_name=c.doc_name,
                    source=c.source,
                    page=c.page,
                    category=c.category,
                    score=round(sc, 4),
                )
            )
        return results

    def _rangs_mots_cles(self, query: str) -> list[int]:
        """Classe les passages par mots-clés (BM25)."""
        vides = {"the", "and", "for", "what", "are", "between", "about", "les", "des"}

        def mots(t):
            # singulier et pluriel comptent comme le même mot
            return [m[:-1] if len(m) > 4 and m.endswith("s") and not m.endswith("ss") else m
                    for m in re.findall(r"\d+\.\d+|[a-zà-ÿ0-9]{3,}", t.lower()) if m not in vides]

        docs = [Counter(mots(c.text)) for c in self.chunks]
        moyenne = sum(sum(d.values()) for d in docs) / max(len(docs), 1)
        scores = [0.0] * len(docs)
        for mot in set(mots(query)):
            df = sum(1 for d in docs if mot in d)
            if not df:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            for i, d in enumerate(docs):
                tf = d[mot]
                if tf:
                    scores[i] += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * sum(d.values()) / moyenne))
        return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])

    def search_hybride(self, query: str, query_en: str, top_k: int = 10) -> list[SearchResult]:
        """Fusionne la recherche FAISS et la recherche par mots-clés (fusion des rangs)."""
        if not self.chunks or self.index.ntotal == 0:
            return []
        scores, indices = self.index.search(embed_texts([query]), self.index.ntotal)
        dense = {int(i): float(s) for s, i in zip(scores[0], indices[0]) if i >= 0}
        fusion: Counter = Counter()
        # Les mots-clés comptent double : FAISS classe mal sur ces documents
        for poids, rangs in ((1.0, list(dense)), (2.0, self._rangs_mots_cles(query_en))):
            for rang, i in enumerate(rangs[:50], start=1):
                fusion[i] += poids / (60 + rang)
        resultats = []
        for i, _ in fusion.most_common():
            c = self.chunks[i]
            if est_bibliographie(c.text):
                continue
            if len(resultats) == top_k:
                break
            resultats.append(SearchResult(c.text, c.doc_name, c.source, c.page, c.category, round(dense.get(i, 0.0), 4)))
        return resultats

    def search_mixte(self, query: str, query_en: str, top_k: int = 30) -> list[SearchResult]:
        """Alterne mots-clés seuls et recherche fusionnée : les meilleurs mots-clés ne sont jamais écartés."""
        if not self.chunks or self.index.ntotal == 0:
            return []
        fusion = self.search_hybride(query, query_en, top_k)
        mots = []
        q = embed_texts([query])[0]
        for i in self._rangs_mots_cles(query_en):
            c = self.chunks[i]
            if est_bibliographie(c.text):
                continue
            score = float(self.index.reconstruct(i) @ q)
            mots.append(SearchResult(c.text, c.doc_name, c.source, c.page, c.category, round(score, 4)))
            if len(mots) == top_k:
                break
        melange = []
        for k in range(max(len(mots), len(fusion))):
            melange += mots[k : k + 1] + fusion[k : k + 1]
        return melange

    def get_stats(self) -> dict[str, Any]:
        categories = sorted({meta.get("category", "general") for meta in self.manifest.values()})
        return {
            "total_documents": len(self.manifest),
            "total_chunks": len(self.chunks),
            "categories": categories,
            "documents": [
                {"source": src, **meta} for src, meta in sorted(self.manifest.items())
            ],
        }


@lru_cache(maxsize=1)
def _shared_store_singleton() -> EnergyVectorStore:
    """Unique instance FAISS partagée dans tout le processus."""
    return EnergyVectorStore()


def get_vector_store(auto_sync: bool = True) -> EnergyVectorStore:
    """Retourne l'unique instance FAISS persistante partagée (synchronisée automatiquement si nécessaire)."""
    store = _shared_store_singleton()
    if auto_sync and store.needs_sync():
        store.sync_index(force_reindex=False)
    return store