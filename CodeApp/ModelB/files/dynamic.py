import streamlit as st
import time
import os

from langchain_community.document_loaders import CSVLoader
from tqdm import tqdm
import tempfile
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

load_dotenv()

st.title("Query Your Document")
st.markdown("""
    <h2 style='text-align: center; color: #4CAF50;'>Welcome to the Document Query App!</h2>
""", unsafe_allow_html=True)

grade = st.selectbox(
    "Please choose your grade level to get started:",
    ["Select Grade", "Grade 1","Grade 2","Grade 3","Grade 5","Grade 10"],
    index=0  # Default option as "Select Grade"
)
if grade != "Select Grade":
    st.write(f"Great choice! You selected {grade}. Let's move to the next step.")
    
    # Step 2: Document Upload Section in Sidebar
    with st.sidebar:
        uploaded_file = st.file_uploader(
            "Upload a document (PDF format only):", 
            type=["pdf", "csv"]
        )

# # Document Upload Section
# uploaded_file = st.file_uploader("Upload a document (PDF format only)", type=["pdf"])
    if uploaded_file is not None:
        st.write("Uploaded Document:", uploaded_file.name)
        uploaded_file_name = uploaded_file.name
        # Get the file extension
        file_extension = uploaded_file_name.split('.')[-1]

        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as temp_file:
        #with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:

        #     uncomment when loading only pdf
             temp_file.write(uploaded_file.read())
             temp_file_path = temp_file.name
             print(temp_file_path)
        # #loading and chunking the documents
        # loader = PyPDFLoader(temp_file_path)
        # documents = loader.load()
        #st.write(f"Document is of length {len(documents)}")

        try:
            if file_extension == "pdf":
                # Handle PDF files
                loader = PyPDFLoader(temp_file_path)
                documents = loader.load()
            elif file_extension == "csv":
                # Handle CSV files
                loader = CSVLoader(file_path=temp_file_path)
                documents = loader.load()
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")

            print(f"Successfully loaded {len(documents)} documents.")
            # Process documents as needed
        finally:
            print("Cleaning up...")
            # Cleanup temporary file
            #os.remove(temp_file_path)

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000, chunk_overlap=400, add_start_index=True
        )

        chunks = text_splitter.split_documents(documents)
        #st.write(f"Document split into {len(chunks)} chunks.")


        #loading embedding model
        embedding_model = HuggingFaceEmbeddings(model_name='BAAI/bge-m3')

        # Function to generate embedding folder name based on file name
        def generate_embedding_folder(file_name):
            base_name = os.path.splitext(file_name)[0]  # Remove the file extension
            return f"{base_name}_embeddings"

        # Example file name (replace with the uploaded file's name)
        uploaded_file_name = uploaded_file.name  # This will come from the user's uploaded file
        embedding_folder = generate_embedding_folder(uploaded_file_name)

        st.write(f"Preparing document for '{uploaded_file_name}'...")

        batch_size = 10
        db = None

        # Check if embeddings for the uploaded file already exist
        if os.path.exists(embedding_folder):
            #st.write(f"Embeddings for '{uploaded_file_name}' found locally. Loading vector database...")
            db = FAISS.load_local(embedding_folder, embedding_model, allow_dangerous_deserialization=True)
        else:
            #st.write(f"No embeddings found for '{uploaded_file_name}'. Creating embeddings...")
            progress_bar = st.progress(0)

            with tqdm(total=len(chunks), desc="Embedding chunks") as pbar:
                for i in range(0, len(chunks), batch_size):
                    batch = chunks[i:i + batch_size]  # Get the current batch

                    if db is None:
                        db = FAISS.from_documents(batch, embedding_model)
                    else:
                        db.add_documents(batch)

                    # Update progress bars
                    pbar.update(len(batch))
                    progress_bar.progress(min((i + batch_size) / len(chunks), 1.0))

            st.write(f"Embeddings for '{uploaded_file_name}' saved in FAISS vector database.")

            # Save the vector store locally in the dynamically generated folder
            db.save_local(embedding_folder)
            #st.write(f"Vector database saved locally as '{embedding_folder}'.")
            print(f"Embeddings will be saved to: {os.path.abspath(embedding_folder)}")

        # Perform similarity search
        # st.write("Performing similarity search...")
        # results = db.similarity_search("Meiosis", k=2)
        # st.write(results)

        st.markdown("""
        <h3 style='text-align: center; color: #4CAF50;'>Ask a Question !</h3>
        """, unsafe_allow_html=True)
        query = st.text_input("Enter your query here:")

        if query:
            groq_api_key=os.getenv("GROQ_API_KEY")
            def create_custom_prompt_template():
                template="""
                You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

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
                Do not include any external knowledge or assumptions not present in the given text.

                Question: {question}
                Context: {context}
                """

                return ChatPromptTemplate.from_template(template)


            def initialize_llm():
                return ChatGroq(groq_api_key=groq_api_key,
                        model="llama3-8b-8192",
                        temperature=0.3)


            def initialize_hybrid_retriever(db,chunks):
                vectorstore_retreiver=db.as_retriever(search_type="similarity",search_kwargs={"k": 2})
                keyword_retriever = BM25Retriever.from_documents(chunks)
                keyword_retriever.k =  3
                ensemble_retriever = EnsembleRetriever(retrievers=[vectorstore_retreiver,keyword_retriever],weights=[0.3, 0.7])
                return ensemble_retriever

            def retrieve_relevant_docs(question, ensemble_retriever):
                retrieved_docs = ensemble_retriever.invoke(question)
                print("Retrieved Docs:\n")
                print(retrieved_docs)
                docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
                return docs_content

            def generate_answer(context, question, llm, prompt_template):
                prompt_input = {
                    "context": context,
                    "question": question
                }
                formatted_prompt = prompt_template.format(**prompt_input)
                answer = llm.stream(formatted_prompt)
                return answer


            def process_question(question, ensemble_retriever, llm, prompt_template):
                docs_content = retrieve_relevant_docs(question, ensemble_retriever)

                if docs_content:
                    answer = generate_answer(docs_content, question, llm, prompt_template)
                    return answer
                else:
                    return "No relevant context found for the query."
                
            def query_answer(question):
                llm=initialize_llm()
                custom_rag_prompt = create_custom_prompt_template()
                hybrid_retriever = initialize_hybrid_retriever(db,chunks)
                answer = process_question(question, hybrid_retriever, llm, custom_rag_prompt)
                return answer
            
            answer = query_answer(query)
            st.write("Answer:", answer)