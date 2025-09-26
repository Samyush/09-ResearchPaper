from CodeApp.scripts.ColdStorage_Code_NotInUse.answerRetriever import AnswerRetriever
from CodeApp.scripts.utlity.initialize_sys import InitializeSystem


class UserQuery:

    obj = None
    def __init__(self):
        self.obj = AnswerRetriever()

    def process_question(self,question, ensemble_retriever, llm, prompt_template):
        retrieved_docs = ensemble_retriever.invoke(question)

        if not retrieved_docs:
            return "No relevant context found for the query."

        # 🔍 Collect metadata summary
        metadata_summary_lines = []
        seen_keys = set()

        for doc in retrieved_docs:
            meta = doc.metadata
            key = (meta.get("filename"), meta.get("date"), meta.get("publisher"), meta.get("page_number"))
            if key not in seen_keys:
                seen_keys.add(key)
                metadata_summary_lines.append(
                    f"Related article to the question was published on {meta.get('date', 'unknown date')} "
                    f"by {meta.get('publisher', 'unknown publisher')} on page {meta.get('page_number', 'unknown')} "
                    f"in file {meta.get('filename', 'unknown')}."
                )

        metadata_summary = "\n".join(metadata_summary_lines)

        # 📄 Merge content for LLM
        docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
        full_context = f"{metadata_summary}\n\n{docs_content}"

        # 🤖 Ask LLM
        answer = self.obj.generate_answer(full_context, question, llm, prompt_template)
        return answer


    def query_answer(self,question) -> str:

        #to do manage this ll below object InitializeSystem()

        llm=InitializeSystem().initialize_llm()
        custom_rag_prompt = self.obj.create_custom_prompt_template()

        # have to create a different system loader

        db_loaded = InitializeSystem().initialize_db()
        #to load the db from an external instance
        hybrid_retriever = self.obj.build_hybrid_retriever_from_faiss(db_loaded)
        #hybrid_retriever = self.obj.initialize_hybrid_retriever(ExtractionChunking.db,chunks)
        answer = self.process_question(question, hybrid_retriever, llm, custom_rag_prompt)
        return answer
