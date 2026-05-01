import numpy as np
from sentence_transformers import SentenceTransformer
from config import config

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(config.embedding_model)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised embeddings, shape (len(texts), dim)."""
    return _get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
