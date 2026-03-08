# PDF RAG Agent

A Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, and LangChain. It allows users to query information from a PDF document using a large language model provided by Groq.

## Features
- **Interactive UI**: Built with Streamlit for an easy-to-use chat interface.
- **Document Ingestion**: Extracts text from PDFs using `PyPDFLoader` and splits it into manageable chunks.
- **Embedded Search**: Utilizes HuggingFace's `all-MiniLM-L6-v2` via `sentence-transformers` for creating embeddings.
- **Vector Database**: Stores embeddings locally using ChromaDB for fast similarity search.
- **LLM Generation**: Connects to the Groq API (specifically using the `llama-3.1-8b-instant` model) to generate concise, context-aware answers.

## Architecture
- `app.py`: The Streamlit frontend providing the chat interface and maintaining session state.
- `ingestion.py`: A script to process `dataset1.pdf`, generate embeddings, and populate the local Chroma vector database in the `db/` folder.
- `retrieval.py`: Handles querying the Chroma vector database, constructing the prompt context, and managing interaction with the Groq API.
- `requirements.txt`: Python package dependencies.
- `.env`: Environment variables configuration file.

## Prerequisites
- Python 3.9+ 
- A [Groq API Key](https://console.groq.com/) 

## Setup Instructions

1. **Clone or Download the Repository**
2. **Create a Virtual Environment** (Optional but recommended):
   ```bash
   python -m venv .venv
   # On Windows use:
   .venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Environment Variables**:
   Create a `.env` file in the root directory (if not exists) and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

## Getting Started

1. **Ingest the PDF**:
   Make sure your target PDF is named `dataset1.pdf` and placed in the project root. Then run the ingestion script to process the document and create the local ChromaDB database.
   ```bash
   python ingestion.py
   ```
2. **Run the Streamlit App**:
   Once the database is created, launch the chat interface:
   ```bash
   streamlit run app.py
   ```
   *Note: If you are using `uv`, you can also run `uv run streamlit run app.py`.*
