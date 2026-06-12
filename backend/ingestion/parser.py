"""
ingestion/parser.py
Parses PDF, DOCX, and TXT contract files into plain text.
"""

import os
import fitz  # PyMuPDF
from docx import Document


def parse_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    doc = fitz.open(file_path)
    pages_text = []
    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages_text.append(f"[Page {page_num + 1}]\n{text}")
    doc.close()
    return "\n\n".join(pages_text)


def parse_docx(file_path: str) -> str:
    """Extract text from a DOCX file."""
    doc = Document(file_path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    return "\n\n".join(paragraphs)


def parse_txt(file_path: str) -> str:
    """Read plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def parse_document(file_path: str) -> dict:
    """
    Auto-detect file type and parse.
    Returns dict with 'text', 'filename', 'extension'.
    """
    ext = os.path.splitext(file_path)[-1].lower()
    filename = os.path.basename(file_path)

    if ext == ".pdf":
        text = parse_pdf(file_path)
    elif ext in (".docx", ".doc"):
        text = parse_docx(file_path)
    elif ext == ".txt":
        text = parse_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, DOCX, or TXT.")

    return {
        "text": text,
        "filename": filename,
        "extension": ext,
        "char_count": len(text),
    }
