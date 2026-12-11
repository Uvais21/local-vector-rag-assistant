# Local Vector-DB RAG Assistant

A privacy-first Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **ChromaDB**, and **Ollama** (`llama3.2` + `nomic-embed-text`).

## Key Features
- **Local Dense Embeddings:** Uses `nomic-embed-text` to generate vector embeddings for multi-page PDF documents completely offline on Apple Silicon.
- **Persistent Vector Storage:** Indexes and queries page-level document chunks in `ChromaDB`.
- **Grounded Source Citations:** Prevents LLM hallucinations by answering strictly from retrieved context and displaying exact page numbers.

## How to Run Locally
1. Install [Ollama](https://ollama.com) and pull the required models:
   `ollama pull llama3.2 && ollama pull nomic-embed-text`
2. Install Python dependencies:
   `pip install -r requirements.txt`
3. Launch the app:
   `streamlit run rag_app.py`
