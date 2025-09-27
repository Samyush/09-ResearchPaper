# iMain.py
import argparse
import time

from CodeApp.scripts.cExtraction_chunking import ExtractionChunking


# your modules (adjust import paths if your package layout differs)
  # your ingestion class
# from CodeApp.scripts.utlity.InitializeSystem import InitializeSystem          # FAISS + LLM loader
# from cAnswerRetriever import AnswerRetriever             # hybrid retriever builder
# from langchain.prompts import ChatPromptTemplate


# # --- warm, global state (created once) ---
# _sys = InitializeSystem()
# _LLM = _sys.initialize_llm()
# _DB  = InitializeSystem.get_db()
# _RET_BUILDER = AnswerRetriever()
# _HYBRID = _RET_BUILDER.build_hybrid_retriever_from_faiss(_DB)
#
# _PROMPT = ChatPromptTemplate.from_template(
#     "Answer strictly from the context. If not found, say you don't know.\n\n"
#     "Question: {question}\n\nContext:\n{context}"
# )

def run_ingest(pdf_dir: str | None = None, batch_size: int = 256):
    t0 = time.time()
    ec = ExtractionChunking(custom_path=pdf_dir)
    ec.hit()  # will detect new PDFs, update FAISS, write corpus.jsonl.gz
    print(f"✅ Ingest done in {time.time()-t0:.1f}s")

def run_query(question: str, llm, hybrid, prompt):
    # 1) LLM + FAISS
    # minimal process_question inline (replace with your own if you have one)
    docs = hybrid.get_relevant_documents(question)
    context = "\n\n".join(d.page_content for d in docs)
    messages = prompt.format_messages(question=question, context=context)
    result = llm.invoke(messages)
    print("\n=== Answer ===")
    print(getattr(result, "content", str(result)))
    return {"answer": getattr(result, "content", str(result))}

def command(argv=None):
    parser = argparse.ArgumentParser(prog="news-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest new PDFs and update FAISS")
    p_ingest.add_argument("--pdf-dir", type=str, default=None, help="Folder of PDFs (defaults to env config)")
    p_ingest.add_argument("--batch-size", type=int, default=256, help="Embedding add batch size")

    p_query = sub.add_parser("query", help="Ask a question against the index")
    p_query.add_argument("question", type=str, help="Your question as a quoted string")

    args = parser.parse_args(argv)

    if args.cmd == "ingest":
        run_ingest(pdf_dir=args.pdf_dir, batch_size=args.batch_size)
    elif args.cmd == "query":
        run_query(args.question)
    else:
        parser.print_help()

if __name__ == "__main__":
    command()

##how to
##
# 1) Ingest (will process only new PDFs, update FAISS, write corpus.jsonl.gz)
#python iCommand.py ingest --pdf-dir /path/to/pdfs

# 2) Query (instant BM25 cold start from cache/snapshot)
#python iCommand.py query "what is the overall news about?"
