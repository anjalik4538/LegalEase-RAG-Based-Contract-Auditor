"""
test_pipeline.py
Quick smoke test — runs the full RAG pipeline without the API server.
Useful to verify everything is installed correctly.

Usage:
    python test_pipeline.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

print("="*55)
print("  LegalEase — Pipeline Test")
print("="*55)

# ── Step 1: Parse ──────────────────────────────────────────
print("\n[1/5] Parsing sample contract...")
from backend.ingestion.parser import parse_document

sample = ROOT / "data/sample_contracts/sample_nda.txt"
parsed = parse_document(str(sample))
print(f"  ✅ Parsed {parsed['char_count']} characters from {parsed['filename']}")

# ── Step 2: Chunk ──────────────────────────────────────────
print("\n[2/5] Chunking text...")
from backend.ingestion.chunker import chunk_text

chunks = chunk_text(parsed["text"], doc_id="test_nda")
print(f"  ✅ Created {len(chunks)} chunks")

# ── Step 3: Embed ──────────────────────────────────────────
print("\n[3/5] Generating embeddings (first run downloads model ~90MB)...")
from backend.embeddings.embedder import embed_texts, embed_query

texts = [c["text"] for c in chunks]
embeddings = embed_texts(texts)
print(f"  ✅ Generated {len(embeddings)} embeddings of dimension {len(embeddings[0])}")

# ── Step 4: Store + Retrieve ───────────────────────────────
print("\n[4/5] Storing in ChromaDB and retrieving...")
from backend.vector_store.chroma_store import store_chunks, query_similar, get_chunk_count
from backend.retrieval.retriever import retrieve, format_context

store_chunks(chunks, embeddings)
print(f"  ✅ Total chunks in DB: {get_chunk_count()}")

query = "What are the confidentiality obligations?"
results = retrieve(query, doc_id="test_nda", top_k=3)
print(f"  ✅ Retrieved {len(results)} chunks for query: '{query}'")
for i, r in enumerate(results):
    print(f"     [{i+1}] Distance: {r['distance']:.4f} | Chunk {r['chunk_index']}")

# ── Step 5: LLM Audit ─────────────────────────────────────
print("\n[5/5] Testing LLM audit (requires GROQ_API_KEY)...")
groq_key = os.getenv("GROQ_API_KEY", "")
if not groq_key or groq_key == "your_groq_api_key_here":
    print("  ⚠️  GROQ_API_KEY not set — skipping LLM test.")
    print("     Get free key at: https://console.groq.com")
else:
    from backend.llm.auditor import audit
    context = format_context(results)
    result = audit(query, context)
    print(f"  ✅ LLM responded successfully!")
    print(f"     Risk Level: {result['risk_level']}")
    print(f"     Tokens used: {result['tokens_used']}")
    print(f"\n  Answer preview:\n  {result['answer'][:300]}...")

print("\n" + "="*55)
print("  All tests passed! Run `python run.py` to start the app.")
print("="*55 + "\n")
