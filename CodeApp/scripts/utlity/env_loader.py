import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
pdf_path = os.getenv("PDF_PATH")
processed_log_files = os.getenv("PROCESSED_LOG_FILES")
embedding_path = os.getenv("EMBEDDINGS_PATH")
chunking_text_path = os.getenv("CHUNKING_TEXT_PATH_TEST")

CORPUS_PATH = Path("../../data/corpus/corpus.jsonl.gz")

BM25_CACHE_DIR = Path("../../data/corpus/.bm25_cache")