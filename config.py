from dataclasses import dataclass


@dataclass
class Config:
    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Models
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    chroma_path: str = "./chroma_db"
    collection_name: str = "documents"
    bm25_path: str = "./bm25_index.pkl"

    # Retrieval
    top_k_retrieve: int = 20   # candidates passed to reranker
    top_k_rerank: int = 5      # final results returned to caller


config = Config()
