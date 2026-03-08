import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def get_embeddings():
    """Returns the HuggingFace embeddings model."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def ingest_pdf_to_chroma(pdf_path: str, persist_directory: str = "db") -> Chroma:
    """
    Loads a PDF, splits it into chunks, creates embeddings, and stores them in Chroma.
    
    Args:
        pdf_path: Path to the PDF file.
        persist_directory: Directory to persist the Chroma database.
        
    Returns:
        The initialized Chroma VectorDB instance.
    """
    print(f"Loading document: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=250)
    chunks = text_splitter.split_documents(pages)
    
    print("Generating embeddings and creating VectorDB...")
    embeddings = get_embeddings()
    vectorDB = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"Ingestion complete. Database persisted to {persist_directory}")
    return vectorDB
pdf_path = "./dataset1.pdf"
persist_directory = "db"
vectorDB = ingest_pdf_to_chroma(pdf_path,persist_directory)
