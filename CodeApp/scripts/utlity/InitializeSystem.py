import os
from pathlib import Path
from typing import Optional

from filelock import FileLock, Timeout
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from CodeApp.scripts.cExtraction_chunking import ExtractionChunking
from CodeApp.scripts.utlity.env_loader import GROQ_API_KEY, embedding_path


class InitializeSystem:

    _db = None          # <- singleton cache
    _emb = None

    def __init__(self, model_name: str | None = None):
        self.modelName = model_name or "openai/gpt-oss-20b"

    def initialize_llm(self):
        # CORRECT param: groq_api_key (lowercase)
        return ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model=self.modelName,
            temperature=0.3,
        )

    @classmethod
    def _embeddings(cls):
        if cls._emb is None:
            cls._emb = HuggingFaceEmbeddings(model_name="BAAI/bge-m3",
                                             #model_kwargs={"device": "cpu"},
                                             )
        return cls._emb

    @staticmethod
    def _faiss_files_present(dir_path: Path) -> bool:
        # Default LC filenames
        idx = dir_path / "index.faiss"
        pkl = dir_path / "index.pkl"
        return idx.exists() and pkl.exists()

    @classmethod
    def _safe_load_faiss(cls, dir_path: Path) -> Optional[FAISS]:
        """Try to load FAISS if files exist; return None if missing/corrupted."""
        emb = cls._embeddings()

        if not dir_path.exists():
            return None
        if not cls._faiss_files_present(dir_path):
            return None

        try:
            return FAISS.load_local(str(dir_path), emb, allow_dangerous_deserialization=True)
        except Exception as e:
            # Corrupted or unreadable index
            print(f"⚠️ FAISS load failed from '{dir_path}': {e}")
            return None

    # @classmethod
    # def get_db(cls) -> FAISS:
    #     """Safe public getter. Loads cached db or rebuilds behind a file lock."""
    #     if cls._db is not None:
    #         return cls._db
    #
    #     dir_path = Path(embedding_path)  # absolute path from .env
    #     dir_path.mkdir(parents=True, exist_ok=True)
    #
    #     # --- 1. Fast path: try load if index exists ---
    #     db = cls._safe_load_faiss(dir_path)
    #     if db is not None:
    #         cls._db = db
    #         return cls._db
    #
    #     # --- 2. Slow path: build under a file lock ---
    #     lock_path = dir_path / ".faiss.build.lock"
    #     lock = FileLock(str(lock_path))
    #
    #     try:
    #         with lock.acquire(timeout=120):
    #             # Double-check: maybe another worker just built it
    #             db = cls._safe_load_faiss(dir_path)
    #             if db is not None:
    #                 cls._db = db
    #                 return cls._db
    #
    #             # 🔴 At this point, no FAISS index -> run ingestion
    #             print("🧱 FAISS not found; running ingestion to build index…")
    #             try:
    #                 ExtractionChunking().hit()  # will process new PDFs and save FAISS
    #             except Exception as e:
    #                 raise RuntimeError(f"Ingestion failed while building FAISS: {e}")
    #
    #             # After ingestion, try load again
    #             db = cls._safe_load_faiss(dir_path)
    #             if db is None:
    #                 raise RuntimeError(
    #                     f"FAISS index still missing after ingestion. "
    #                     f"Check your PDF_PATH and ingestion pipeline."
    #                 )
    #
    #             cls._db = db
    #             return cls._db
    #
    #     except Timeout:
    #         print(f"⏳ Timeout acquiring FAISS build lock at {lock_path}. Retrying load fallback…")
    #         db = cls._safe_load_faiss(dir_path)
    #         if db is None:
    #             raise RuntimeError(
    #                 "Another process appears to be building FAISS, and it’s not ready yet. "
    #                 "Try again in a few seconds."
    #             )
    #         cls._db = db
    #         return cls._db


    @classmethod
    def get_db(cls) -> FAISS:
        if cls._db is not None:
            return cls._db

        emb = cls._embeddings()

        if os.path.exists(embedding_path):
            # Load existing
            cls._db = FAISS.load_local(
                embedding_path, emb, allow_dangerous_deserialization=True
            )
            return cls._db

        # Build index if missing, then load it
        # (ExtractionChunking().hit() should create/save a FAISS at embedding_path)
        ExtractionChunking().hit()

        if not os.path.exists(embedding_path):
            raise RuntimeError(
                f"Expected FAISS index at '{embedding_path}' after building, but it's missing."
            )

        cls._db = FAISS.load_local(
            embedding_path, emb, allow_dangerous_deserialization=True
        )
        return cls._db
