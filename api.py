import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from config import config
from ingest import ingest_file, ingest_text
from reranker import rerank
from retriever import search

app = FastAPI(title="Mini RAG Pipeline", version="1.0.0")


# ── Request / Response models ────────────────────────────────────────────────

class IngestTextRequest(BaseModel):
    text: str
    source: str = "manual"


class IngestResponse(BaseModel):
    source: str
    chunks_stored: int


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=config.top_k_rerank, ge=1, le=50)
    use_hybrid: bool = True
    use_reranker: bool = True


class ChunkResult(BaseModel):
    id: str
    text: str
    metadata: dict
    score: float


class QueryResponse(BaseModel):
    query: str
    results: list[ChunkResult]
    total_candidates: int


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest/text", response_model=IngestResponse)
def ingest_text_endpoint(req: IngestTextRequest):
    n = ingest_text(req.text, source=req.source)
    return IngestResponse(source=req.source, chunks_stored=n)


@app.post("/ingest/file", response_model=IngestResponse)
async def ingest_file_endpoint(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        n = ingest_file(tmp_path)
    finally:
        os.unlink(tmp_path)
    return IngestResponse(source=file.filename or "upload", chunks_stored=n)


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest):
    candidates = search(
        req.query,
        top_k=config.top_k_retrieve,
        use_hybrid=req.use_hybrid,
    )
    if not candidates:
        raise HTTPException(status_code=404, detail="No documents found. Ingest documents first.")

    if req.use_reranker:
        results = rerank(req.query, candidates, top_n=req.top_k)
        score_key = "rerank_score"
    else:
        results = candidates[: req.top_k]
        score_key = "rrf_score" if req.use_hybrid else "distance"

    return QueryResponse(
        query=req.query,
        results=[
            ChunkResult(
                id=r["id"],
                text=r["text"],
                metadata=r["metadata"],
                score=r.get(score_key, 0.0),
            )
            for r in results
        ],
        total_candidates=len(candidates),
    )
