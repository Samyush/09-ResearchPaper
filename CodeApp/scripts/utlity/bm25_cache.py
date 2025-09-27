# bm25_cache.py
import json, gzip, hashlib, pickle
from pathlib import Path
from typing import List, Iterable, Optional
from langchain.schema import Document
from langchain_community.retrievers import BM25Retriever

def load_corpus_jsonl(path: Path) -> List[Document]:
    if not path.exists():
        return []
    docs: List[Document] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            docs.append(Document(page_content=o["text"], metadata=o.get("meta") or {}))
    return docs

def corpus_hash(docs: Iterable[Document]) -> str:
    h = hashlib.sha1()
    for d in docs:
        h.update((d.page_content or "").encode("utf-8"))
        # include metadata if you want hash to change when metadata changes:
        h.update(json.dumps(d.metadata, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]

def _cache_path_for(key: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"bm25_{key}.pkl"

def load_cached_bm25(key: str, cache_dir: Path) -> Optional[BM25Retriever]:
    p = _cache_path_for(key, cache_dir)
    if not p.exists():
        return None
    with p.open("rb") as f:
        return pickle.load(f)

def save_cached_bm25(key: str, bm25: BM25Retriever, cache_dir: Path) -> None:
    p = _cache_path_for(key, cache_dir)
    with p.open("wb") as f:
        pickle.dump(bm25, f)

def load_or_build_bm25_from_snapshot(
        corpus_path: Path,
        cache_dir: Path,
        k: int = 3,
) -> Optional[BM25Retriever]:
    """Return a BM25 retriever from cached pickle if the corpus hasn't changed;
    otherwise (re)build from corpus.jsonl.gz and cache it.
    """
    docs = load_corpus_jsonl(corpus_path)
    if not docs:
        return None

    key = corpus_hash(docs)
    cached = load_cached_bm25(key, cache_dir)
    if cached:
        cached.k = k
        return cached

    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = k
    save_cached_bm25(key, bm25, cache_dir)
    return bm25
