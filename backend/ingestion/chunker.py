"""
ingestion/chunker.py
Splits contract text into overlapping chunks for embedding.
Uses clause-aware splitting — respects paragraph and sentence boundaries.
"""

import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))


def chunk_text(text: str, doc_id: str) -> list[dict]:
    """
    Split text into chunks with metadata.
    Returns list of dicts: {text, doc_id, chunk_index, char_start}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        length_function=len,
    )

    raw_chunks = splitter.split_text(text)

    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunks.append({
            "text": chunk_text.strip(),
            "doc_id": doc_id,
            "chunk_index": i,
            "chunk_id": f"{doc_id}_chunk_{i}",
        })

    return chunks
