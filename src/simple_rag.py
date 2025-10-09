# simple_rag.py (multi-index by collection)
import os, json, uuid, numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

from tqdm import tqdm
from bs4 import BeautifulSoup
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

from dotenv import load_dotenv
# ---- OpenAI (needs OPENAI_API_KEY in env) ----
load_dotenv()
from openai import OpenAI
_oai = OpenAI(api_key = os.getenv("OPENAI_API_KEY"), base_url = os.getenv("BASE_URL"))


# --------- Roots ----------
DATA_DIR   = Path("./data")
INDEX_ROOT = Path("./index")

# The collections you mentioned; we’ll detect only those that exist:
DEFAULT_COLLECTIONS = ["agent", "foundation_model", "prompt_engineering", "rai"]

# --------- Parsers ----------
def _read_txt(p: Path) -> str:
    return p.read_text(errors="ignore")

def _read_html(p: Path) -> str:
    html = p.read_text(errors="ignore")
    soup = BeautifulSoup(html, "lxml")
    return " ".join(soup.get_text(separator=" ").split())

def _read_pdf(p: Path) -> str:
    reader = PdfReader(str(p))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages)

_LOADERS = {
    ".txt": _read_txt,
    ".html": _read_html,
    ".htm": _read_html,
    ".pdf": _read_pdf,
}

# --------- Collections & paths ----------
def list_collections() -> List[str]:
    """Return the list of collections that both exist under ./data and are allowed."""
    cols = []
    for c in DEFAULT_COLLECTIONS:
        if (DATA_DIR / c).exists() and (DATA_DIR / c).is_dir():
            cols.append(c)
    return cols

def _paths(collection: str):
    """Return (data_dir, index_dir, meta_path, index_path) for a collection."""
    data_dir = DATA_DIR / collection
    index_dir = INDEX_ROOT / collection
    meta_path = index_dir / "meta.jsonl"
    index_path = index_dir / "faiss.index"
    return data_dir, index_dir, meta_path, index_path

# --------- Doc iteration & chunking ----------
def _iter_docs_for_collection(collection: str):
    data_dir, _, _, _ = _paths(collection)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")
    for p in data_dir.rglob("*"):
        if p.is_file():
            fn = _LOADERS.get(p.suffix.lower())
            if not fn:
                continue
            try:
                text = fn(p)
                text = " ".join(text.split())
                if text.strip():
                    yield {"source": str(p), "text": text}
            except Exception as e:
                print(f"[WARN] Failed to parse {p}: {e}")

def _chunk_text(text: str, source: str, chunk_size=800, overlap=150) -> List[Dict[str, str]]:
    chunks = []
    i = 0
    L = len(text)
    step = max(1, chunk_size - overlap)
    while i < L:
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append({"id": str(uuid.uuid4()), "source": source, "text": chunk})
        i += step
    return chunks

# --------- Per-collection index helpers ----------
def _ensure_index_for_collection(collection: str, embed_model_name: str):
    _, index_dir, meta_path, index_path = _paths(collection)
    index_dir.mkdir(parents=True, exist_ok=True)
    emb = SentenceTransformer(embed_model_name)

    if index_path.exists() and meta_path.exists():
        index = faiss.read_index(str(index_path))
        meta_fp = open(meta_path, "a", encoding="utf-8")
    else:
        dim = emb.get_sentence_embedding_dimension()
        index = faiss.IndexFlatIP(dim)  # cosine via normalized vectors
        meta_fp = open(meta_path, "w", encoding="utf-8")
    return emb, index, meta_fp, meta_path, index_path

def _persist(index: faiss.Index, index_path: Path, meta_fp) -> None:
    faiss.write_index(index, str(index_path))
    meta_fp.close()

def _upsert_chunks(index: faiss.Index, meta_fp, emb_model: SentenceTransformer,
                   chunks: List[Dict[str, str]]) -> None:
    if not chunks:
        return
    texts = [c["text"] for c in chunks]
    vecs = emb_model.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    vecs = np.asarray(vecs, dtype="float32")
    index.add(vecs)
    for c in chunks:
        meta_fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta_fp.flush()

def _load_metadata(meta_path: Path) -> List[Dict[str, Any]]:
    metas = []
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    metas.append(json.loads(line))
                except Exception:
                    pass
    return metas

def _search(index: faiss.Index, emb_model: SentenceTransformer, query: str, k: int,
            metas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    q_vec = emb_model.encode([query], normalize_embeddings=True)
    q_vec = np.asarray(q_vec, dtype="float32")
    D, I = index.search(q_vec, k)
    hits = []
    for rank, idx in enumerate(I[0].tolist()):
        if 0 <= idx < len(metas):
            md = metas[idx]
            hits.append({
                "rank": rank + 1,
                "score": float(D[0][rank]),
                "text": md["text"],
                "source": md["source"],
            })
    return hits

# --------- Public API ----------
def build_index(
    collection: Optional[str] = None,
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 800,
    overlap: int = 150,
) -> Dict[str, int]:
    """
    Build FAISS index(es) per collection.
    - If collection is None: build for all detected collections (agent, foundation_model, prompt_engineering, rai).
    - If collection is provided: build only that collection.
    Returns a dict {collection_name: chunks_added}.
    """
    targets = [collection] if collection else list_collections()
    if not targets:
        raise RuntimeError(f"No collections found under {DATA_DIR}. Expected one of: {DEFAULT_COLLECTIONS}")

    results: Dict[str, int] = {}
    for col in targets:
        emb, index, meta_fp, meta_path, index_path = _ensure_index_for_collection(col, embed_model)
        total = 0
        for doc in tqdm(_iter_docs_for_collection(col), desc=f"Indexing ./data/{col}"):
            chunks = _chunk_text(doc["text"], doc["source"], chunk_size=chunk_size, overlap=overlap)
            _upsert_chunks(index, meta_fp, emb, chunks)
            total += len(chunks)
        _persist(index, index_path, meta_fp)
        results[col] = total
    return results

def rebuild_index(
    collection: Optional[str] = None,
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 800,
    overlap: int = 150,
) -> Dict[str, int]:
    """
    Delete existing index dir(s) and rebuild.
    - If collection is None: rebuild ALL detected collections.
    - Else: rebuild ONLY the specified collection.
    """
    targets = [collection] if collection else list_collections()
    if not targets:
        raise RuntimeError(f"No collections found under {DATA_DIR}. Expected one of: {DEFAULT_COLLECTIONS}")

    for col in targets:
        _, index_dir, _, _ = _paths(col)
        if index_dir.exists():
            for p in index_dir.iterdir():
                try:
                    p.unlink()
                except Exception:
                    pass
    return build_index(collection=collection, embed_model=embed_model, chunk_size=chunk_size, overlap=overlap)

def query(
    question: str,
    collection: str,
    k: int = 5,
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    model: str = "gpt-4o-mini",
    temperature: float = 0.1,
    include_context: bool = True,
) -> Dict[str, Any]:
    """
    Query a SINGLE collection’s index. Specify one of:
    {'agent','foundation_model','prompt_engineering','rai'} that exists under ./data.
    Returns: {response, sources, hits, context?}
    """
    # Resolve paths
    _, _, meta_path, index_path = _paths(collection)
    if not index_path.exists() or not meta_path.exists():
        raise RuntimeError(f"Index for collection '{collection}' not found. Build it first with build_index(collection='{collection}').")

    emb = SentenceTransformer(embed_model)
    index = faiss.read_index(str(index_path))
    metas = _load_metadata(meta_path)

    hits = _search(index, emb, question, k, metas)
    context_str = "\n\n---\n\n".join(
        f"[{i+1}] Source: {h['source']}\n{h['text']}" for i, h in enumerate(hits)
    )

    system = (
        "You are a helpful assistant. Use ONLY the provided context to answer, "
        "and cite with [source] after each sentence that uses that source. "
        "If the answer isn't in the context, say you don't know."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context_str}"},
    ]
    resp = _oai.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    answer = resp.choices[0].message.content

    result = {
        "response": answer,
        "sources": [h["source"] for h in hits],
        "hits": hits,
    }
    if include_context:
        result["context"] = context_str
    return result
