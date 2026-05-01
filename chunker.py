from typing import Any
from config import config

# Tried in order; falls back to the next if the current separator isn't present.
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_recursive(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Recursively split text, trying each separator in order."""
    if not text:
        return []

    # Find the first separator that appears in the text
    separator = separators[-1]
    remaining_seps = []
    for i, sep in enumerate(separators):
        if sep in text:
            separator = sep
            remaining_seps = separators[i + 1:]
            break

    parts = text.split(separator)
    chunks: list[str] = []
    current = ""

    for part in parts:
        piece = part + separator if separator else part
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current:
                chunks.append(current.strip())
            # Piece alone is too large — recurse with a finer separator
            if len(piece) > chunk_size and remaining_seps:
                chunks.extend(_split_recursive(piece, remaining_seps, chunk_size))
                current = ""
            else:
                current = piece

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_document(text: str, source: str = "unknown") -> list[dict[str, Any]]:
    """
    Split a document into overlapping chunks.
    Each chunk carries an `id` and `metadata` for downstream storage.
    """
    raw = _split_recursive(text, _SEPARATORS, config.chunk_size)

    chunks = []
    for i, chunk_text in enumerate(raw):
        # Prepend the tail of the previous chunk to preserve cross-boundary context
        overlap = ""
        if i > 0 and config.chunk_overlap > 0:
            overlap = raw[i - 1][-config.chunk_overlap:].strip() + " "

        chunks.append({
            "id": f"{source}_chunk_{i}",
            "text": (overlap + chunk_text).strip(),
            "metadata": {"source": source, "chunk_id": i},
        })

    return chunks
