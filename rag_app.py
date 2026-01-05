
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma

from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.prompts import ChatPromptTemplate

# --- CONFIGURATION ---
FILE_PATH = r"Stock_Market_Performance_2024.pdf"  # Your private PDF
DB_DIR = "./local_vector_db"
LLM_MODEL = "llama3"             # Change to "mistral" or "phi3" if slow
EMBED_MODEL = "nomic-embed-text"

def start_rag():
    # 1. Load and Split Document
    print("--- Loading Document ---")
    loader = PyPDFLoader(FILE_PATH)
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)

    # 2. Setup Embeddings and Vector DB
    print("--- Creating Embeddings (This may take a moment) ---")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=DB_DIR
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # 3. Setup LLM and Prompt
    llm = ChatOllama(model=LLM_MODEL)
    
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, just say that you don't know. "
        "\n\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 4. Create the modern RAG Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 5. Interactive Chat Loop
    print("\n" + "="*30)
    print("RAG AGENT READY (Type 'exit' to quit)")
    print("="*30)
    
    while True:
        user_input = input("\nAsk about your document: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        print("Thinking...")
        response = rag_chain.invoke({"input": user_input})
        
        print("\nAnswer:", response["answer"])

if __name__ == "__main__":
    start_rag()