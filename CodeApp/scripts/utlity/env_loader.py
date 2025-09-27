import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
pdf_path = os.getenv("PDF_PATH")
processed_log_files = os.getenv("PROCESSED_LOG_FILES")
embedding_path = os.getenv("EMBEDDINGS_PATH")
chunking_text_path = os.getenv("CHUNKING_TEXT_PATH_TEST")

CORPUS_PATH = Path(r"G:\My Drive\Colab Notebooks\09-ResearchPaper\CodeApp\data\corpus.jsonl.gz")

BM25_CACHE_DIR = Path(r"G:\My Drive\Colab Notebooks\09-ResearchPaper\CodeApp\data\cache\.bm25_cache")
BM25_CACHE_DIR.mkdir(exist_ok=True)

#the below code also works

# from pathlib import Path
#
# BASE_DIR = Path(__file__).resolve().parent.parent  # goes 2 levels up from current script
# BM25_CACHE_DIR = BASE_DIR / "data" / "cache" / ".bm25_cache"
# BM25_CACHE_DIR.mkdir(parents=True, exist_ok=True)
