import streamlit as st
import time

# Custom title and introduction text
st.title("Query Your Document")
st.markdown("""
    <h2 style='text-align: center; color: #4CAF50;'>Welcome to the Document Query App!</h2>
    <p style='text-align: center;'>Please select your grade level below to get started with querying the documents.</p>
""", unsafe_allow_html=True)

# Grade selection
grade = st.selectbox(
    "Select your Grade Level:",
    ["Grade 2(cell_cycle)", "Grade 10(tesla)"],
    index=0  # Default to Grade 2
)

# Add a section header based on selected grade
if grade == "Grade 2(cell_cycle)":
    st.subheader("You selected Grade 2! Feel free to ask any questions.")
elif grade == "Grade 10(tesla)":
    st.subheader("You selected Grade 10! Ready for some serious queries?")

# Styling buttons and query box
st.markdown("""
    <style>
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            font-size: 18px;
            border-radius: 12px;
            padding: 10px 20px;
        }
        .stTextInput>div>div>input {
            font-size: 18px;
            padding: 10px;
            border-radius: 8px;
            border: 2px solid #4CAF50;
        }
    </style>
""", unsafe_allow_html=True)

# Optional: input box for the user to query
query = st.text_input("Enter your query here:")

#########################################################################################
import os
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain.agents import create_tool_calling_agent
from langchain.tools.retriever import create_retriever_tool
from langchain.agents import AgentExecutor
from langchain_groq import ChatGroq
from dotenv import load_dotenv



cell_path = "..\..\ML-AI-BishalPandey\data\cell_cycle.pdf"
tesla_path = "..\..\ML-AI-BishalPandey\data\Manual.pdf"

cell_loader = PyPDFLoader(cell_path)
tesla_loader=PyPDFLoader(tesla_path)

cell_doc = cell_loader.load()
tesla_doc=tesla_loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000, chunk_overlap=400, add_start_index=True
)

cell_splits = text_splitter.split_documents(cell_doc)
tesla_splits=text_splitter.split_documents(tesla_doc)

embedding_model_cellcylce = HuggingFaceEmbeddings(model_name='thenlper/gte-large')
embedding_model_tesla = HuggingFaceEmbeddings(model_name='BAAI/bge-m3')

cell_db= FAISS.load_local("../db/cell_cycle", embeddings=embedding_model_cellcylce,allow_dangerous_deserialization=True)
tesla_db= FAISS.load_local("../db/advanced", embeddings=embedding_model_tesla,allow_dangerous_deserialization=True)

cell_vectorstore_retreiver = cell_db.as_retriever(search_type="similarity",search_kwargs={"k": 3})
tesla_vectorstore_retreiver = tesla_db.as_retriever(search_type="similarity",search_kwargs={"k": 3})

cell_keyword_retriever = BM25Retriever.from_documents(cell_splits)
tesla_keyword_retriever = BM25Retriever.from_documents(tesla_splits)
cell_keyword_retriever.k = 3
tesla_keyword_retriever.k=3

cell_ensemble_retriever = EnsembleRetriever(retrievers=[cell_vectorstore_retreiver,cell_keyword_retriever],weights=[0.3, 0.7])
tesla_ensemble_retriever = EnsembleRetriever(retrievers=[tesla_vectorstore_retreiver,tesla_keyword_retriever],weights=[0.3, 0.7])

###############################################################################################################
from langchain.prompts import ChatPromptTemplate
load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")


if query:
    st.write(f"Query: {query}")

    def grade2_retriever(query):
        retrieved_content = cell_ensemble_retriever.invoke(query)
        return retrieved_content  

    def grade10_retriever(query):
        retrieved_content = tesla_ensemble_retriever.invoke(query)
        return retrieved_content 

    
    def create_custom_prompt_template():
        template = """
        You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

        To answer the question:
        1. Thoroughly analyze the context, identifying key information relevant to the question.
        2. Ensure that all key points are included in the list, covering the relevant aspects based on the context.
        3. Ensure your answer is comprehensive, covering all relevant aspects found in the context.
        4. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response.

        **Note**
        Please be precise and only give answer based on the context and question. Don't make it too long.

        **Important:Follow these strictly** 
        Base your entire response solely on the information provided in the context.
        Do not give any reasons or extra information for any question. Just give the answer in brief and simple with no reasoning or extra information.
        Do not give any notes just give the factual answer based on the query and context. Answer should be precise.
        Do not include any external knowledge or assumptions not present in the given text.

        Question: {question}
        Context: {context}
        """
        return ChatPromptTemplate.from_template(template)

   
    def initialize_llm():
        return ChatGroq(groq_api_key=groq_api_key,
                        model="llama3-8b-8192",
                        temperature=0.2)

   
    def check_query_and_retrieve(query, grade):
        if query:
            if grade == "Grade 2(cell_cycle)":
                context = grade2_retriever(query)  
            else:
                context = grade10_retriever(query) 
            return context

    
    def generate_answer(context, question, llm, prompt_template):
        prompt_input = {
            "context": context,
            "question": question
        }
        formatted_prompt = prompt_template.format(**prompt_input)
        answer = llm.invoke(formatted_prompt)
        return answer

    
    def answer_query(question, grade):
        llm = initialize_llm()
        custom_rag_prompt = create_custom_prompt_template()
        context = check_query_and_retrieve(question, grade)
        if context:
            answer = generate_answer(context, question, llm, custom_rag_prompt)
            return answer
        else:
            return "No relevant context found for the query."

    
    answer = answer_query(query, grade)
    # st.write(answer.content)

    placeholder = st.empty()  # Placeholder to update content dynamically
    displayed_text = ""

    for word in answer.content.split():
        displayed_text += word + " "
        placeholder.text(displayed_text)  # Update the text incrementally
        time.sleep(0.1)  # Adjust the speed as needed