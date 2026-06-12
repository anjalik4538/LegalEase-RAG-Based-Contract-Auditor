"""
api/main.py
FastAPI REST backend for LegalEase.
Endpoints: upload contract, audit query, list docs, delete doc, summarize.
"""

import os
import uuid
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from backend.ingestion.parser import parse_document
from backend.ingestion.chunker import chunk_text
from backend.embeddings.embedder import embed_texts
from backend.vector_store.chroma_store import (
    store_chunks, list_documents, delete_document, get_chunk_count
)
from backend.retrieval.retriever import retrieve, format_context
from backend.llm.auditor import audit, summarize_contract

CONTRACTS_FOLDER = Path(os.getenv("CONTRACTS_FOLDER", "./data/sample_contracts"))
CONTRACTS_FOLDER.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="LegalEase API",
    description="RAG-based Contract Auditor",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ──────────────────────────────────────────────

class AuditRequest(BaseModel):
    query: str
    doc_id: str = None
    top_k: int = 5


class AuditResponse(BaseModel):
    query: str
    answer: str
    risk_level: str
    doc_id: str = None
    sources_used: int
    model_used: str
    tokens_used: int


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "LegalEase API is running!", "docs": "/docs"}


@app.post("/upload")
async def upload_contract(file: UploadFile = File(...)):
    """Upload and index a contract document (PDF, DOCX, TXT)."""
    allowed_ext = {".pdf", ".docx", ".txt"}
    ext = Path(file.filename).suffix.lower()

    if ext not in allowed_ext:
        raise HTTPException(400, f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")

    # Save file
    doc_id = f"{Path(file.filename).stem}_{uuid.uuid4().hex[:6]}"
    save_path = CONTRACTS_FOLDER / f"{doc_id}{ext}"

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Parse → chunk → embed → store
    parsed = parse_document(str(save_path))
    chunks = chunk_text(parsed["text"], doc_id=doc_id)

    if not chunks:
        raise HTTPException(400, "Could not extract text from document.")

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)
    store_chunks(chunks, embeddings)

    return {
        "message": "Contract indexed successfully!",
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks_created": len(chunks),
        "char_count": parsed["char_count"],
    }


@app.post("/audit", response_model=AuditResponse)
def audit_contract(request: AuditRequest):
    """Ask a question about an indexed contract."""
    if not request.query.strip():
        raise HTTPException(400, "Query cannot be empty.")

    chunks = retrieve(request.query, doc_id=request.doc_id, top_k=request.top_k)

    if not chunks:
        raise HTTPException(404, "No relevant contract text found. Upload a contract first.")

    context = format_context(chunks)
    result = audit(request.query, context)

    return AuditResponse(
        query=request.query,
        answer=result["answer"],
        risk_level=result["risk_level"],
        doc_id=request.doc_id,
        sources_used=len(chunks),
        model_used=result["model_used"],
        tokens_used=result["tokens_used"],
    )


@app.get("/documents")
def get_documents():
    """List all indexed contract documents."""
    docs = list_documents()
    total_chunks = get_chunk_count()
    return {"documents": docs, "total_chunks": total_chunks}


@app.delete("/documents/{doc_id}")
def remove_document(doc_id: str):
    """Remove a document from the index."""
    delete_document(doc_id)
    return {"message": f"Document '{doc_id}' deleted successfully."}


@app.post("/summarize/{doc_id}")
def get_summary(doc_id: str):
    """Generate a quick summary of an indexed contract."""
    chunks = retrieve("contract overview parties obligations terms", doc_id=doc_id, top_k=8)

    if not chunks:
        raise HTTPException(404, f"Document '{doc_id}' not found.")

    context = format_context(chunks)
    summary = summarize_contract(context)

    return {"doc_id": doc_id, "summary": summary}
