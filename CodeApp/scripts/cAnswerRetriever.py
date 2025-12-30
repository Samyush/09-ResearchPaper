# answerRetriever.py
from pathlib import Path
from typing import List
from langchain.retrievers.ensemble import EnsembleRetriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from CodeApp.scripts.utlity.bm25_cache import load_or_build_bm25_from_snapshot
from CodeApp.scripts.utlity.env_loader import CORPUS_PATH, BM25_CACHE_DIR


# paths you already use in your project:
#from config_paths import BM25_CACHE_DIR, CORPUS_PATH  # or define Path("corpus.jsonl.gz"), Path(".bm25_cache")
# if you don't have config_paths.py, just set:

#CORPUS_PATH = Path("corpus.jsonl.gz"); BM25_CACHE_DIR = Path(".bm25_cache")

class AnswerRetriever:

    @staticmethod
    def _docs_from_faiss(db: FAISS) -> List[Document]:
        ids = list(getattr(db, "index_to_docstore_id", {}).values())
        if not ids:
            return []
        ds = db.docstore

        if hasattr(ds, "mget"):
            docs = ds.mget(ids)
            return [d for d in docs if d is not None]

        if hasattr(ds, "search"):
            out = []
            for key in ids:
                try:
                    d = ds.search(key)
                except TypeError:
                    d = ds.search(search=key)
                if d is not None:
                    out.append(d)
            if out:
                return out

        if hasattr(ds, "_dict") and isinstance(ds._dict, dict):
            return [ds._dict[k] for k in ids if k in ds._dict]

        raise RuntimeError("Unsupported docstore interface; cannot extract documents from FAISS.")

    # -------- write snapshot once (called after ingestion or fallback) --------
    @staticmethod
    def _save_snapshot(docs: List[Document], corpus_path: Path):
        import json, gzip
        with gzip.open(corpus_path, "wt", encoding="utf-8") as f:
            for d in docs:
                json.dump({"text": d.page_content, "meta": d.metadata or {}}, f, ensure_ascii=False)
                f.write("\n")

    def build_hybrid_retriever_from_faiss(
            self, db: FAISS, k_vec=2, k_kw=3, w_vec=0.3, w_kw=0.7
    ) -> EnsembleRetriever:
        if db is None:
            raise ValueError("FAISS db is None.")

        # vector retriever
        vector_retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k_vec})

        # 1) try snapshot+cache for instant cold start
        bm25 = load_or_build_bm25_from_snapshot(CORPUS_PATH, BM25_CACHE_DIR, k=k_kw)

        # 2) if snapshot missing/empty, rebuild from FAISS docstore and save snapshot for next time
        if bm25 is None:
            docs = self._docs_from_faiss(db)
            if not docs:
                raise ValueError("No documents in FAISS docstore; cannot build BM25.")
            from langchain_community.retrievers import BM25Retriever
            bm25 = BM25Retriever.from_documents(docs)
            bm25.k = k_kw
            # write snapshot for next cold start
            self._save_snapshot(docs, CORPUS_PATH)

        return EnsembleRetriever(
            retrievers=[vector_retriever, bm25],
            weights=[w_vec, w_kw],
        )
