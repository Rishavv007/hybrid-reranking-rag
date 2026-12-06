from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    bm25_top_k: int = Field(default=10, ge=1, le=50)
    dense_top_k: int = Field(default=10, ge=1, le=50)
    rrf_top_k: int = Field(default=10, ge=1, le=50)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    generate_answer: bool = True
    model: str = "llama3.2:3b"


class HealthResponse(BaseModel):
    status: str
