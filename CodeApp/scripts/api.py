# rag_service.py
from fastapi import FastAPI
import threading
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from CodeApp.scripts.cAnswerRetriever import AnswerRetriever
from CodeApp.scripts.iCommand import run_query
from CodeApp.scripts.utlity.InitializeSystem import InitializeSystem

app = FastAPI(title="api")

# --- warm, global state (created once) ---
_LOCK = threading.RLock()
_sys = InitializeSystem()
_LLM = _sys.initialize_llm()
_DB  = InitializeSystem.get_db()
_RET_BUILDER = AnswerRetriever()
_HYBRID = _RET_BUILDER.build_hybrid_retriever_from_faiss(_DB)

_PROMPT = ChatPromptTemplate.from_template(
    "Answer strictly from the context. If not found, say you don't know.\n\n"
    "Question: {question}\n\nContext:\n{context}"
)
class AskRequest(BaseModel):
    question: str
    k: int = 4

@app.post("/ask")
def ask(req: AskRequest):
    with _LOCK:
        answer = run_query(req.question, _LLM, _HYBRID, _PROMPT)
        return {"answer": answer}
