import os
import json
import gzip
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

# ---- your env values

from utlity.env_loader import (
    pdf_path,
    processed_log_files,
    embedding_path,
    chunking_text_path,  # keep if you need; we won't write per-chunk anymore
)

# ---- extra snapshot/cache paths (optional but helpful at scale)
CORPUS_PATH = Path("corpus.jsonl.gz")   # a compact snapshot of all chunks
BM25_CACHE_DIR = Path(".bm25_cache")    # if later you cache BM25
BM25_CACHE_DIR.mkdir(exist_ok=True)


class ExtractionChunking:
    """Ingest PDFs -> Chunks -> FAISS (persisted).
    Optional: maintains a compact JSONL.gz snapshot of the corpus after each update.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=400,
        add_start_index=True,
    )

    def __init__(self, custom_path: Optional[str] = None):
        self.pdf_files_path = Path(custom_path) if custom_path else Path(pdf_path)
        self.processed_log_file = Path(processed_log_files)
        self.embedding_dir = Path(embedding_path)  # FAISS directory
        self.db: Optional[FAISS] = None
        print("ExtractionChunking class initialized")

    # ---------- basic utils ----------
    def _list_pdf_paths(self) -> List[Path]:
        if not self.pdf_files_path.exists():
            print(f"⚠️ PDF folder not found: {self.pdf_files_path}")
            return []
        return [
            self.pdf_files_path / f
            for f in os.listdir(self.pdf_files_path)
            if f.lower().endswith(".pdf")
        ]

    @staticmethod
    def batched(iterable: Iterable[Document], n: int) -> Iterator[List[Document]]:
        batch: List[Document] = []
        for item in iterable:
            batch.append(item)
            if len(batch) == n:
                yield batch
                batch = []
        if batch:
            yield batch

    def load_processed(self) -> set[str]:
        if self.processed_log_file.exists():
            try:
                with self.processed_log_file.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                    return set(data if isinstance(data, list) else [])
            except json.JSONDecodeError:
                return set()
        return set()

    def save_processed(self, processed_set: set[str]) -> None:
        with self.processed_log_file.open("w", encoding="utf-8") as f:
            json.dump(sorted(processed_set), f, indent=2)

    # ---------- chunking (lazy) ----------
    @staticmethod
    def _chunks_from_page(page_doc: Document, splitter: RecursiveCharacterTextSplitter, metadata: dict) -> Iterator[Document]:
        # split_documents returns a list; iterate and yield to stay memory-light
        for chunk in splitter.split_documents([page_doc]):
            # Merge/overwrite metadata per your needs
            if chunk.metadata:
                chunk.metadata.update(metadata)
            else:
                chunk.metadata = dict(metadata)
            yield chunk

    @staticmethod
    def iter_chunks_from_pdfs(file_paths: Iterable[Path], splitter: RecursiveCharacterTextSplitter) -> Iterator[Document]:
        for file_path in file_paths:
            filename = os.path.basename(str(file_path))
            try:
                loader = PyPDFLoader(str(file_path))
                pages = loader.load_and_split()
            except Exception as ex:
                print(f"⚠️ Skipping '{filename}' due to load error: {ex}")
                continue

            for page_doc in pages:
                meta = {
                    "filename": filename,
                    "page_number": page_doc.metadata.get("page", "unknown"),
                    "publisher": "",
                    "date": "",
                }
                # Yield chunks (do NOT write per-chunk files; too slow & clobbers)
                yield from ExtractionChunking._chunks_from_page(page_doc, splitter, meta)

    # ---------- FAISS ----------
    def _emb(self) -> HuggingFaceEmbeddings:
        # You can tweak encode_kwargs to speed up embeddings on GPU/CPU
        return HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            # encode_kwargs={"batch_size": 64, "normalize_embeddings": True}
        )

    def _load_faiss_if_exists(self) -> Optional[FAISS]:
        if self.embedding_dir.exists():
            return FAISS.load_local(
                str(self.embedding_dir),
                self._emb(),
                allow_dangerous_deserialization=True,
            )
        return None

    # ---------- corpus snapshot (optional but useful at scale) ----------
    # @staticmethod
    # def _all_docs_from_faiss(db: FAISS) -> List[Document]:
    #     ids = list(db.index_to_docstore_id.values())
    #     if not ids:
    #         return []
    #     docs = db.docstore.mget(ids)  # List[Optional[Document]]
    #     return [d for d in docs if d is not None]

    @staticmethod
    def _all_docs_from_faiss(db):
        """
        Return a list[Document] from FAISS docstore across LangChain versions:
        - prefer docstore.mget(ids)
        - else fall back to docstore.search(id) per id
        - else fall back to private _dict
        """
        ids = list(getattr(db, "index_to_docstore_id", {}).values())
        if not ids:
            return []

        ds = db.docstore

        # 1) Preferred public API (newer versions)
        if hasattr(ds, "mget"):
            docs = ds.mget(ids)  # may include None
            return [d for d in docs if d is not None]

        # 2) Older public API: search(key) returns a single Document or None
        if hasattr(ds, "search"):
            out = []
            for key in ids:
                try:
                    d = ds.search(key)
                except TypeError:
                    # Some variants require keyword args: search(search=key)
                    d = ds.search(search=key)
                if d is not None:
                    out.append(d)
            if out:
                return out

        # 3) Last resort: private dict (works with InMemoryDocstore)
        if hasattr(ds, "_dict") and isinstance(ds._dict, dict):
            return [ds._dict[k] for k in ids if k in ds._dict]

        raise RuntimeError("Unsupported docstore interface; cannot extract documents from FAISS.")


    @staticmethod
    def _save_corpus_snapshot_from_docs(docs: Iterable[Document], path: Path = CORPUS_PATH) -> None:
        # Write once after ingestion; compact gzip JSONL
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for d in docs:
                obj = {"text": d.page_content, "meta": d.metadata or {}}
                json.dump(obj, f, ensure_ascii=False)
                f.write("\n")

    # def refresh_snapshot_from_faiss(self) -> None:
    #     if self.db is None:
    #         return
    #     docs = self._all_docs_from_faiss(self.db)
    #     if docs:
    #         self._save_corpus_snapshot_from_docs(docs, CORPUS_PATH)

    def refresh_snapshot_from_faiss(self) -> None:
        if self.db is None:
            return
        docs = self._all_docs_from_faiss(self.db)
        if docs:
            self._save_corpus_snapshot_from_docs(docs, CORPUS_PATH)


    # ---------- main entry points ----------
    def update_index_with_new_pdfs(self, new_pdf_files: List[Path], batch_size: int = 256) -> None:
        if not new_pdf_files:
            print("🟡 No new PDFs to process. Everything is up to date.")
            return

        emb = self._emb()

        # 1) Load existing FAISS (if present), else create on first batch
        self.db = self._load_faiss_if_exists()

        # 2) Stream-add chunks in batches
        total_added = 0
        for batch in self.batched(self.iter_chunks_from_pdfs(new_pdf_files, ExtractionChunking.splitter), n=batch_size):
            if not batch:
                continue
            if self.db is None:
                self.db = FAISS.from_documents(batch, emb)
            else:
                self.db.add_documents(batch)
            total_added += len(batch)

        if self.db is None:
            print("🟡 No chunks produced from the new PDFs.")
            return

        # 3) Save FAISS once at the end
        self.db.save_local(str(self.embedding_dir))
        print(f"✅ FAISS updated. Added {total_added} chunks.")

        # 4) Update processed log
        processed = self.load_processed()
        processed.update(p.name for p in new_pdf_files)
        self.save_processed(processed)
        print(f"📝 Logged {len(new_pdf_files)} new files.")

        # 5) OPTIONAL: snapshot corpus for fast BM25 on restart
        self.refresh_snapshot_from_faiss()

    def hit(self) -> None:
        pdf_files = self._list_pdf_paths()
        processed = self.load_processed()
        new_pdfs = [p for p in pdf_files if p.name not in processed]

        print(f"📄 Total PDFs: {len(pdf_files)}")
        print(f"🆕 New PDFs to process: {len(new_pdfs)}")

        self.update_index_with_new_pdfs(new_pdfs)
