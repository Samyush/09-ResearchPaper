from langchain.prompts import ChatPromptTemplate
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from typing import List

class AnswerRetriever:
    def __init__(self):
        pass

###
# 2) Pull all Documents stored inside FAISS (texts + metadata)
    def all_docs_from_faiss(self, db: FAISS) -> List:
        # db.index_to_docstore_id: mapping idx -> docstore key
        # db.docstore.search(ids) -> returns Documents
        ids = list(db.index_to_docstore_id.values())
        # Some versions return a dict; normalize to a flat list.
        results = db.docstore.search(ids)
        if isinstance(results, dict):
            return [results[i] for i in ids if i in results]
        return results  # already a list

    # 3) Build the hybrid retriever from FAISS + BM25
    def build_hybrid_retriever_from_faiss(self, db: FAISS, k_vec=2, k_kw=3, w_vec=0.3, w_kw=0.7) -> EnsembleRetriever:
        vector_retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k_vec})
        docs = self.all_docs_from_faiss(db)            # <-- rebuild BM25 from persisted docs
        keyword_retriever = BM25Retriever.from_documents(docs)
        keyword_retriever.k = k_kw
        return EnsembleRetriever(
            retrievers=[vector_retriever, keyword_retriever],
            weights=[w_vec, w_kw],
        )



    def create_custom_prompt_template(self):
        template = """
        You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question
        To answer the question:
        1. Thoroughly analyze the context, identifying key information relevant to the question.
        2. Ensure that all key points are included in the list, covering the relevant aspects based on the context.
        3. Ensure your answer is comprehensive, covering all relevant aspects found in the context.
        4. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response.

        **Note**
        Please be precise and only give answer based on the context and question.Don't make it too long.

        **Important:**
        Base your entire response solely on the information provided in the context.
        Do not give any reasons or extra information for any question. Just give the answer in brief and simple with no reasoning or extra information.
        Do not give any notes just give the factual answer based on the query and context.Answer should be precise.
        Do not include any external knowledge or assumptions not present in the given text
        Question: {question}
        Context: {context}
        """
        return ChatPromptTemplate.from_template(template)

    # def initialize_hybrid_retriever(self,db,chunks):
    #     vectorstore_retreiver=db.as_retriever(search_type="similarity",search_kwargs={"k": 2})
    #     keyword_retriever = BM25Retriever.from_documents(chunks)
    #     keyword_retriever.k =  3
    #     ensemble_retriever = EnsembleRetriever(retrievers=[vectorstore_retreiver,keyword_retriever],weights=[0.3, 0.7])
    #     return ensemble_retriever

    def retrieve_relevant_docs(self, question, ensemble_retriever):
        retrieved_docs = ensemble_retriever.invoke(question)
        print("Retrieved Docs:\n")
        print(retrieved_docs)
        docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
        return docs_content

    def generate_answer(self, context, question, llm, prompt_template):
        prompt_input = {
            "context": context,
            "question": question
        }
        formatted_prompt = prompt_template.format(**prompt_input)
        #answer = llm.stream(formatted_prompt)
        #answer = "".join(chunk.content for chunk in llm.stream(formatted_prompt))
        responses = llm.invoke(formatted_prompt)
        return responses

