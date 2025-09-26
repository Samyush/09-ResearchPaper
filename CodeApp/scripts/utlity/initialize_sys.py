import os

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from CodeApp.scripts.ColdStorage_Code_NotInUse.extraction_chunking import ExtractionChunking
from CodeApp.scripts.utlity.env_loader import GROQ_API_KEY, embedding_path


class InitializeSystem:

    modelName = None
    db = None

    def __init__(self, model_name=None):
        self.modelName = model_name if model_name else 'openai/gpt-oss-20b'
        #self.db = None
        self.initialize_db()

    def initialize_llm(self):

        # print('Initializing LLM')
        # print(self.modelName)

        return ChatGroq(GROQ_API_KEY = GROQ_API_KEY,
                        model=self.modelName,
                        temperature=0.3
                        )

    def initialize_db(self):
        print('Initializing system f{self}')
        emb = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

        if os.path.exists(embedding_path):
            db = FAISS.load_local(embedding_path, emb, allow_dangerous_deserialization=True)
            #print(self.db)
            return db
        else:
            #update new pdf to do
            self.db = None  # will create with first batch
            ExtractionChunking().hit()

        print("now we are here")