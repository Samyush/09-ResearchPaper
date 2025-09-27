import os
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
            #groq_api_key=GROQ_API_KEY,
            groq_api_key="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",
            model=self.modelName,
            temperature=0.3,
        )

    @classmethod
    def _embeddings(cls):
        if cls._emb is None:
            cls._emb = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
        return cls._emb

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
