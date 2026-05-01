from typing import Any

from sentence_transformers import CrossEncoder

from config import config

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(config.reranker_model)
    return _model


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    """
    Cross-encoder reranking: scores every (query, chunk) pair jointly,
    which is slower than bi-encoder ANN but significantly more precise.
    Only run on the shortlist — never the full index.
    """
    if not candidates:
        return []
    if top_n is None:
        top_n = config.top_k_rerank

    model = _get_model()
    scores = model.predict([(query, c["text"]) for c in candidates])

    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    return [{"rerank_score": float(score), **doc} for score, doc in ranked[:top_n]]
