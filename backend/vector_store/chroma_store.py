"""
vector_store/chroma_store.py
Manages ChromaDB — a free local vector database.
Handles storing, retrieving, and deleting contract embeddings.
"""

import os
import chromadb
from chromadb.config import Settings

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
COLLECTION_NAME = "legalease_contracts"

_client = None
_collection = None


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = get_client()
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def store_chunks(chunks: list[dict], embeddings: list[list[float]]):
    """
    Store chunks and their embeddings in ChromaDB.
    chunks: list of {text, doc_id, chunk_index, chunk_id}
    embeddings: corresponding list of float vectors
    """
    collection = get_collection()

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_id": c["doc_id"],
            "chunk_index": c["chunk_index"],
        }
        for c in chunks
    ]

    # Upsert so re-uploads don't duplicate
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB.")


def query_similar(query_embedding: list[float], top_k: int = 5, doc_id: str = None) -> list[dict]:
    """
    Find top-K most similar chunks.
    Optionally filter by doc_id to search within a specific contract.
    Returns list of {text, doc_id, chunk_index, distance}
    """
    collection = get_collection()

    where = {"doc_id": doc_id} if doc_id else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for i in range(len(results["documents"][0])):
        output.append({
            "text": results["documents"][0][i],
            "doc_id": results["metadatas"][0][i]["doc_id"],
            "chunk_index": results["metadatas"][0][i]["chunk_index"],
            "distance": results["distances"][0][i],
        })

    return output


def list_documents() -> list[str]:
    """Return unique doc_ids stored in the DB."""
    collection = get_collection()
    results = collection.get(include=["metadatas"])
    doc_ids = list({m["doc_id"] for m in results["metadatas"]})
    return sorted(doc_ids)


def delete_document(doc_id: str):
    """Delete all chunks belonging to a document."""
    collection = get_collection()
    collection.delete(where={"doc_id": doc_id})
    print(f"Deleted document: {doc_id}")


def get_chunk_count() -> int:
    """Total number of chunks stored."""
    return get_collection().count()
