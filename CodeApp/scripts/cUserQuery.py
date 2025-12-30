# user_query.py (outline)
from CodeApp.scripts.utlity.InitializeSystem import InitializeSystem
from cAnswerRetriever import AnswerRetriever

class UserQuery:
    def __init__(self):
        self.ret = AnswerRetriever()
        # self.obj = self.ret  # if you keep using self.obj in your codebase

    def create_custom_prompt_template(self):
        from langchain_core.prompts import ChatPromptTemplate
        template = """Answer the question strictly using the given context.
        If the answer is not in the context, say you don't know.
        Question: {question}
        Context:
        {context}
        """
        return ChatPromptTemplate.from_template(template)

    def process_question(self, question, retriever, llm, prompt):
        # Your existing logic that:
        # - retrieves docs: retriever.get_relevant_documents(question)
        # - formats prompt with {context} & {question}
        # - calls LLM
        # - returns final answer
        ...
        # Example sketch (replace with your real one):
        docs = retriever.get_relevant_documents(question)
        context = "\n\n".join(d.page_content for d in docs)
        messages = prompt.format_messages(question=question, context=context)
        resp = llm.invoke(messages)
        return getattr(resp, "content", str(resp))

    def query_answer(self, question: str) -> str:
        sys = InitializeSystem()
        llm = sys.initialize_llm()
        prompt = self.create_custom_prompt_template()

        db = InitializeSystem.get_db()  # guaranteed FAISS loaded
        hybrid = self.ret.build_hybrid_retriever_from_faiss(db)

        return self.process_question(question, hybrid, llm, prompt)
