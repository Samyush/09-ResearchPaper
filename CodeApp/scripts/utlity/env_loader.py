import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
pdf_path = os.getenv("PDF_PATH")
news_api_key = os.getenv("NEWSAPI_KEY")
processed_log_files = os.getenv("PROCESSED_LOG_FILES")
embedding_path = os.getenv("EMBEDDINGS_PATH")
chunking_text_path = os.getenv("CHUNKING_TEXT_PATH_TEST")