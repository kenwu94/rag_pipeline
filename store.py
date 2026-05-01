import os
import pickle
from typing import Any

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi

from config import config

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


# ── ChromaDB ────────────────────────────────────────────────────────────────

def get_collection() -> chromadb.Collection:
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=config.chroma_path)
        _collection = _client.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ── BM25 index (persisted alongside Chroma) ─────────────────────────────────

def _load_bm25() -> tuple[BM25Okapi | None, list[str]]:
    if os.path.exists(config.bm25_path):
        with open(config.bm25_path, "rb") as f:
            data = pickle.load(f)
        return data["index"], data["ids"]
    return None, []


def _save_bm25(index: BM25Okapi, ids: list[str]) -> None:
    with open(config.bm25_path, "wb") as f:
        pickle.dump({"index": index, "ids": ids}, f)


def _rebuild_bm25() -> None:
    """Rebuild BM25 from the full Chroma collection. O(n) — acceptable for a mini pipeline."""
    col = get_collection()
    all_docs = col.get(include=["documents"])
    if not all_docs["ids"]:
        return
    tokenized = [doc.lower().split() for doc in all_docs["documents"]]
    _save_bm25(BM25Okapi(tokenized), all_docs["ids"])


# ── Public write API ─────────────────────────────────────────────────────────

def add_chunks(chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
    col = get_collection()
    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    _rebuild_bm25()


# ── Public read helpers used by retriever ───────────────────────────────────

def dense_query(
    query_embedding: np.ndarray, top_k: int
) -> list[dict[str, Any]]:
    col = get_collection()
    results = col.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "id": doc_id,
            "text": text,
            "metadata": meta,
            "distance": dist,
        }
        for doc_id, text, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def sparse_query(query: str, top_k: int) -> list[dict[str, Any]]:
    bm25, ids = _load_bm25()
    if bm25 is None or not ids:
        return []

    scores = bm25.get_scores(query.lower().split())
    top_idx = [i for i in np.argsort(scores)[::-1][:top_k] if scores[i] > 0]
    if not top_idx:
        return []

    top_ids = [ids[i] for i in top_idx]
    col = get_collection()
    fetched = col.get(ids=top_ids, include=["documents", "metadatas"])
    doc_map = {
        d_id: {"text": text, "metadata": meta}
        for d_id, text, meta in zip(
            fetched["ids"], fetched["documents"], fetched["metadatas"]
        )
    }

    return [
        {
            "id": ids[i],
            "text": doc_map[ids[i]]["text"],
            "metadata": doc_map[ids[i]]["metadata"],
            "bm25_score": float(scores[i]),
        }
        for i in top_idx
        if ids[i] in doc_map
    ]
