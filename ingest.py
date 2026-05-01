import os

from chunker import chunk_document
from embedder import embed
from store import add_chunks


def ingest_text(text: str, source: str = "manual") -> int:
    """Chunk, embed, and store raw text. Returns number of chunks stored."""
    chunks = chunk_document(text, source=source)
    if not chunks:
        return 0
    embeddings = embed([c["text"] for c in chunks])
    add_chunks(chunks, embeddings)
    return len(chunks)


def ingest_file(filepath: str) -> int:
    """Load a .txt file and ingest it. Returns number of chunks stored."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)
    with open(filepath, encoding="utf-8") as f:
        text = f.read()
    return ingest_text(text, source=os.path.basename(filepath))
