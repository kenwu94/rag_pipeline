from typing import Any

from config import config
from embedder import embed
from store import dense_query, sparse_query


def _reciprocal_rank_fusion(
    dense_hits: list[dict], sparse_hits: list[dict], k: int = 60
) -> list[dict]:
    """
    Merge ranked lists via RRF: score(d) = sum(1 / (k + rank_i)).
    k=60 is the standard default from the original RRF paper.
    """
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits):
        scores[hit["id"]] = scores.get(hit["id"], 0.0) + 1.0 / (k + rank + 1)
        docs[hit["id"]] = hit

    for rank, hit in enumerate(sparse_hits):
        scores[hit["id"]] = scores.get(hit["id"], 0.0) + 1.0 / (k + rank + 1)
        docs.setdefault(hit["id"], hit)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"rrf_score": score, **docs[doc_id]} for doc_id, score in ranked]


def search(
    query: str,
    top_k: int | None = None,
    use_hybrid: bool = True,
) -> list[dict[str, Any]]:
    """
    Return up to `top_k` candidate chunks before reranking.
    Dense-only when use_hybrid=False; hybrid (RRF) otherwise.
    """
    if top_k is None:
        top_k = config.top_k_retrieve

    query_vec = embed([query])
    dense_hits = dense_query(query_vec, top_k)

    if not use_hybrid:
        return dense_hits

    sparse_hits = sparse_query(query, top_k)
    return _reciprocal_rank_fusion(dense_hits, sparse_hits)
