"""
retrieval/retriever.py
Combines query embedding + vector search to retrieve relevant contract chunks.
"""

import os
from backend.embeddings.embedder import embed_query
from backend.vector_store.chroma_store import query_similar

TOP_K = int(os.getenv("TOP_K_RESULTS", 5))


def retrieve(query: str, doc_id: str = None, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the query and retrieve top-K relevant chunks.

    Args:
        query: User's natural language question
        doc_id: Optional — restrict search to a specific contract
        top_k: Number of results to return

    Returns:
        List of chunk dicts with text, doc_id, chunk_index, distance
    """
    query_vec = embed_query(query)
    results = query_similar(query_vec, top_k=top_k, doc_id=doc_id)
    return results


def format_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a single context string for the LLM prompt.
    Includes source labels for citation.
    """
    parts = []
    for i, chunk in enumerate(chunks):
        parts.append(
            f"[Source {i+1} | Doc: {chunk['doc_id']} | Chunk: {chunk['chunk_index']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)
