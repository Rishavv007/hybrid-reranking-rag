import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from api.schemas import HealthResponse, QueryRequest
from ingestion.process_document import process_document
from llm import generate_answer
from reranking.cross_encoder import CrossEncoderReranker
from retrival.hybrid import reciprocal_rank_fusion
from retrival.indexer import ChunkIndex


app = FastAPI(title="Hybrid Reranking RAG API")

_index = None
_reranker = None


@app.on_event("startup")
def restore_index():
    global _index

    if Path("data/index").exists():
        _index = ChunkIndex.load("data/index")


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.post("/index")
async def index_pdf(file: UploadFile):
    global _index

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary:
        temporary.write(await file.read())
        temporary_path = temporary.name

    try:
        chunks = process_document(temporary_path)
        if not chunks:
            raise HTTPException(status_code=400, detail="No text could be extracted from the PDF")

        index = ChunkIndex().build(chunks)

        for chunk in index.chunks:
            chunk["source"] = file.filename

        index.save("data/index")
        _index = index

        return {
            "filename": file.filename,
            "chunk_count": len(chunks),
        }
    finally:
        Path(temporary_path).unlink(missing_ok=True)


@app.post("/query")
def query(request: QueryRequest):
    global _reranker

    if _index is None:
        raise HTTPException(status_code=409, detail="No document index available")

    bm25_results = _index.bm25_search(request.query, request.bm25_top_k)
    dense_results = _index.dense_search(request.query, request.dense_top_k)

    fused_results = reciprocal_rank_fusion(
        [bm25_results, dense_results],
        k=60,
        top_k=request.rrf_top_k,
    )

    if _reranker is None:
        _reranker = CrossEncoderReranker()

    reranked_results = _reranker.rerank(
        request.query,
        fused_results,
        top_k=request.rerank_top_k,
    )

    answer = None
    if request.generate_answer:
        try:
            answer = generate_answer(
                request.query,
                reranked_results,
                model=request.model,
            )
        except Exception as error:
            answer = f"Answer generation unavailable: {error}"

    return {
        "query": request.query,
        "answer": answer,
        "bm25_count": len(bm25_results),
        "dense_count": len(dense_results),
        "fused_count": len(fused_results),
        "results": reranked_results,
    }
