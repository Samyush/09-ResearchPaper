# rag_service.py
import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
import threading
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from CodeApp.scripts.cAnswerRetriever import AnswerRetriever
from CodeApp.scripts.cExtraction_chunking import ExtractionChunking
from CodeApp.scripts.iCommand import run_query, run_ingest
from CodeApp.scripts.utlity.InitializeSystem import InitializeSystem
from CodeApp.scripts.utlity.env_loader import pdf_path

# api.py
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain.prompts import ChatPromptTemplate

app = FastAPI(title="api")

# ---------- globals ----------
_LOCK = threading.RLock()
_DB = None
_HYBRID = None
_LLM = None
_PROMPT = ChatPromptTemplate.from_template(
    "Answer strictly from the context. If not found, say you don't know.\n\n"
    "Question: {question}\n\nContext:\n{context}"
)
_SYS_OK = False
_BOOT_ERROR = None

def _init_once_locked():
    """Try to fully initialize (FAISS + BM25 + LLM). Caller must hold _LOCK."""
    global _DB, _HYBRID, _LLM, _SYS_OK, _BOOT_ERROR

    try:
        sys_init = InitializeSystem()
        _LLM = sys_init.initialize_llm()

        # this is your safety-trap loader with file lock & rebuild fallback
        _DB = InitializeSystem.get_db()

        _HYBRID = AnswerRetriever().build_hybrid_retriever_from_faiss(_DB)

        _SYS_OK = True
        _BOOT_ERROR = None
    except Exception as e:
        _SYS_OK = False
        _BOOT_ERROR = str(e)

def _ensure_ready():
    """Fast path if ready; otherwise try once under lock."""
    if _SYS_OK and _DB is not None and _HYBRID is not None and _LLM is not None:
        return
    with _LOCK:
        if _SYS_OK and _DB is not None and _HYBRID is not None and _LLM is not None:
            return
        _init_once_locked()

class AskRequest(BaseModel):
    question: str
    path: str
    k: int = 4

@app.get("/health")
def health():
    return {"ok": _SYS_OK, "error": (None if _SYS_OK else _BOOT_ERROR)}

@app.post("/refresh")
def refresh():
    """Call this after ingestion (or /upload) finishes."""
    with _LOCK:
        _init_once_locked()
    if not _SYS_OK:
        raise HTTPException(status_code=503, detail=_BOOT_ERROR)
    return {"status": "✅ retriever refreshed"}


@app.post("/ask")
def ask(req: AskRequest):
    _ensure_ready()
    if not _SYS_OK:
        raise HTTPException(status_code=503, detail=f"System not ready: {_BOOT_ERROR}")
    with _LOCK:
        answer = run_query(req.question, _LLM, _HYBRID, _PROMPT)
        return {"answer": answer}

@app.post("/upload")
def upload_pdfs(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    upload_dir = Path(pdf_path)
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for uf in files:
        if not (uf.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF allowed: {uf.filename}")
        dest = upload_dir / uf.filename
        if dest.exists():
            dest = upload_dir / f"{dest.stem}__{uuid.uuid4().hex[:8]}{dest.suffix}"
        with dest.open("wb") as out:
            shutil.copyfileobj(uf.file, out)
        saved.append(dest)

    # Ingest only these files and then refresh
    with _LOCK:
        ExtractionChunking(custom_path=str(upload_dir)).update_index_with_new_pdfs(saved)
        _init_once_locked()  # hot-swap _DB/_HYBRID after ingest

    return {"status": "✅ uploaded+ingested", "count": len(saved)}

