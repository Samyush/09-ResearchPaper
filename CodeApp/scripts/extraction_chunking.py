import os
import json
from utlity.env_loader import pdf_path, processed_log_files, embedding_path, chunking_text_path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import os

class ExtractionChunking:

    pdf_files = None
    # to do initialize db
    db = None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=400,
        add_start_index=True
    )
    def __init__(self, custom_path=None):
        print("ExtractionChunking class initialized")
        # Further initialization or method calls can be added here
        self.pdf_files_path = custom_path if custom_path else pdf_path
        #self.db = None

# 2. Helper to yield file paths

    def iter_pdf_paths(self):
        for f in os.listdir(self.pdf_files_path):
            if f.endswith(".pdf"):
                yield os.path.join(self.pdf_files_path, f)

    @staticmethod
    # 3. Yield chunks lazily
    def iter_chunks_from_pdfs(file_paths, splitter):
        for file_path in file_paths:
            filename = os.path.basename(file_path)
            loader = PyPDFLoader(file_path)
            for page_doc in loader.load_and_split():
                metadata = {
                    "filename": filename,
                    "page_number": page_doc.metadata.get("page", "unknown"),
                    "publisher": "",
                    "date": ""
                }
                for chunk in splitter.split_documents([page_doc]):
                    chunk.metadata.update(metadata)
                    # to write a code to see what is being written

                    with open(chunking_text_path, "w") as f:
                        json.dump(sorted(chunk), f, indent=2)

                    yield chunk

    # 4. Group into batches
    @staticmethod
    def batched( iterable, n):
        batch = []
        for item in iterable:
            batch.append(item)
            if len(batch) == n:
                yield batch
                batch = []
        if batch:
            yield batch

    @staticmethod
    def load_processed():
        if os.path.exists(processed_log_files):
            with open(processed_log_files, "r") as f:
                return set(json.load(f))
        return set()


    def save_processed(self,processed_set):
        with open(processed_log_files, "w") as f:
            json.dump(sorted(processed_set), f, indent=2)

    def update_index_with_new_pdfs(self, new_pdf_files):
        if not new_pdf_files:
            print("🟡 No new PDFs to process. Everything is up to date.")
            return
        print("we are here")
        emb = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

        # 1) Load (once) or create on first batch
        if os.path.exists(embedding_path):
            self.db = FAISS.load_local(embedding_path, emb, allow_dangerous_deserialization=True)
        else:
            self.db = None  # will create with first batch
        print("now we are here")
        # 2) Stream-add in batches (no giant lists in memory)
        total_added = 0
        for batch in self.batched(self.iter_chunks_from_pdfs(new_pdf_files, ExtractionChunking.splitter), n=256):
            if not batch:
                continue
            if self.db is None:
                self.db = FAISS.from_documents(batch, emb)  # create index from first batch
            else:
                self.db.add_documents(batch)
            total_added += len(batch)

        if self.db is None:
            print("🟡 No chunks produced from the new PDFs.")
            return

        # 3) Save once at the end
        self.db.save_local(embedding_path)
        print(f"✅ Vector self.db updated. Added {total_added} chunks.")

        # 4) Update processed log
        processed = ExtractionChunking.load_processed()
        processed.update(os.path.basename(p) for p in new_pdf_files)
        self.save_processed(processed)
        print(f"📝 Logged {len(new_pdf_files)} new files.")


    def hit(self):
        all_items = os.listdir(pdf_path)
        pdf_files = [os.path.join(pdf_path, item) for item in all_items if item.endswith('.pdf')]

        processed = self.load_processed()
        new_pdfs =  [f for f in pdf_files if os.path.basename(f) not in processed]

        print(f"📄 Total PDFs: {len(pdf_files)}")
        print(f"🆕 New PDFs to process: {len(new_pdfs)}")
        self.update_index_with_new_pdfs(new_pdfs)