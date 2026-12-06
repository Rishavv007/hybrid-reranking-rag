# Hybrid Reranking RAG

A local hybrid retrieval system combining BM25, FAISS dense search, Reciprocal Rank Fusion, cross-encoder reranking, and Ollama answer generation.

## Structure

- `app.py`: Streamlit interface
- `main.py`: Uvicorn entry point
- `src/api/`: FastAPI endpoints and request models
- `src/ingestion/`: PDF loading, cleaning, and chunking
- `src/retrival/`: BM25, FAISS indexing, and RRF fusion
- `src/reranking/`: Cross-encoder reranking
- `src/llm.py`: Ollama answer generation

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b
```

## Run

Start the API:

```bash
PYTHONPATH=src python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Start the interface in a second terminal:

```bash
PYTHONPATH=src python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`.
