from fastapi import FastAPI
from pydantic import BaseModel, Field
from generator import generate
from retriever import search

app = FastAPI(title="Production RAG", version="1.0.0")

# --- Schemas ---

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    rerank: bool = Field(default=True)

class Citation(BaseModel):
    ref: int
    source: str
    chunk_id: str
    score: float
    snippet: str

class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    latency_ms: int

class SearchResponse(BaseModel):
    results: list[dict]
    latency_ms: int

# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Full pipeline: retrieve → rerank → LLM answer with citations."""
    import time
    t0 = time.time()
    result = generate(req.query, top_k=req.top_k)
    latency = int((time.time() - t0) * 1000)
    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "latency_ms": latency
    }

@app.post("/search", response_model=SearchResponse)
def search_only(req: QueryRequest):
    """Retrieval only (no LLM). Useful for debugging or building custom prompts."""
    import time
    t0 = time.time()
    results = search(req.query, top_k=req.top_k, rerank=req.rerank)
    latency = int((time.time() - t0) * 1000)
    return {"results": results, "latency_ms": latency}   