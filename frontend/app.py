"""
frontend/app.py
Gradio UI for LegalEase — works locally and on Google Colab / Hugging Face Spaces.
"""

import os
import sys
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr

API_BASE = "http://127.0.0.1:8000"

RISK_COLORS = {
    "HIGH": "🔴",
    "MEDIUM": "🟡",
    "LOW": "🟢",
    "UNKNOWN": "⚪",
}

EXAMPLE_QUERIES = [
    "What are the termination clauses in this contract?",
    "Find any liability or indemnification clauses.",
    "What are the payment terms and penalties?",
    "Are there any non-compete or non-disclosure clauses?",
    "What is the governing law and jurisdiction?",
    "Identify any auto-renewal clauses.",
    "What are the force majeure provisions?",
    "Summarize the intellectual property ownership terms.",
]


def upload_contract(file):
    if file is None:
        return "Please select a file to upload.", gr.update(choices=[])
    try:
        filename = Path(file).name
        with open(file, "rb") as f:
            response = requests.post(
                f"{API_BASE}/upload",
                files={"file": (filename, f)},
                timeout=120,
            )
        if response.status_code == 200:
            data = response.json()
            msg = (
                f"✅ Contract indexed successfully!\n\n"
                f"📄 File: {data['filename']}\n"
                f"🆔 Doc ID: {data['doc_id']}\n"
                f"📦 Chunks created: {data['chunks_created']}\n"
                f"📝 Characters: {data['char_count']:,}"
            )
            docs = get_document_list()
            return msg, gr.update(choices=docs)
        else:
            return f"❌ Error: {response.json().get('detail', 'Upload failed')}", gr.update()
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to backend. Make sure the API server is running.", gr.update()
    except Exception as e:
        return f"❌ Error: {str(e)}", gr.update()


def get_document_list():
    try:
        response = requests.get(f"{API_BASE}/documents", timeout=10)
        if response.status_code == 200:
            return response.json().get("documents", [])
    except Exception:
        pass
    return []


def refresh_documents():
    docs = get_document_list()
    if docs:
        msg = f"📚 {len(docs)} document(s) indexed."
    else:
        msg = "No documents indexed yet. Upload a contract first."
    return gr.update(choices=docs), msg


def refresh_summary_docs():
    docs = get_document_list()
    return gr.update(choices=docs)


def audit_query(query, doc_id, top_k):
    if not query.strip():
        return "Please enter a query.", "", ""
    try:
        payload = {
            "query": query,
            "doc_id": doc_id if doc_id and doc_id != "All documents" else None,
            "top_k": int(top_k),
        }
        response = requests.post(
            f"{API_BASE}/audit",
            json=payload,
            timeout=60,
        )
        if response.status_code == 200:
            data = response.json()
            risk = data["risk_level"]
            risk_icon = RISK_COLORS.get(risk, "⚪")
            risk_display = f"{risk_icon} {risk}"
            info = (
                f"Model: {data['model_used']} | "
                f"Sources used: {data['sources_used']} | "
                f"Tokens: {data['tokens_used']}"
            )
            return data["answer"], risk_display, info
        else:
            detail = response.json().get("detail", "Audit failed.")
            return f"❌ {detail}", "", ""
    except requests.exceptions.ConnectionError:
        return "❌ Cannot connect to backend. Make sure the API server is running.", "", ""
    except Exception as e:
        return f"❌ Error: {str(e)}", "", ""


def get_summary(doc_id):
    if not doc_id or doc_id.strip() == "":
        return "Please select a specific document to summarize."
    doc_id = doc_id.strip()
    try:
        response = requests.post(f"{API_BASE}/summarize/{doc_id}", timeout=60)
        if response.status_code == 200:
            return response.json()["summary"]
        else:
            return f"❌ {response.json().get('detail', 'Summary failed.')}"
    except Exception as e:
        return f"❌ Error: {str(e)}"


# ── Build UI ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="LegalEase — Contract Auditor", theme=gr.themes.Soft()) as demo:

    gr.Markdown("# ⚖️ LegalEase — RAG-Based Contract Auditor\nUpload a legal contract and ask questions about it using AI.")

    with gr.Tabs():

        # Tab 1: Upload
        with gr.TabItem("📤 Upload Contract"):
            with gr.Row():
                with gr.Column(scale=1):
                    file_input = gr.File(
                        label="Select Contract (PDF / DOCX / TXT)",
                        file_types=[".pdf", ".docx", ".txt"],
                    )
                    upload_btn = gr.Button("Upload & Index", variant="primary")
                with gr.Column(scale=1):
                    upload_output = gr.Textbox(label="Upload Status", lines=7, interactive=False)

            doc_dropdown_upload = gr.Dropdown(
                label="Indexed Documents",
                choices=get_document_list(),
                interactive=False,
            )

            upload_btn.click(
                fn=upload_contract,
                inputs=[file_input],
                outputs=[upload_output, doc_dropdown_upload],
            )

        # Tab 2: Audit
        with gr.TabItem("🔍 Audit Contract"):
            with gr.Row():
                with gr.Column(scale=2):
                    query_input = gr.Textbox(
                        label="Your Query",
                        placeholder="e.g. What are the termination clauses?",
                        lines=3,
                    )
                    with gr.Row():
                        doc_filter = gr.Dropdown(
                            label="Filter by Document",
                            choices=["All documents"] + get_document_list(),
                            value="All documents",
                        )
                        top_k_slider = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Top-K")

                    audit_btn = gr.Button("Audit", variant="primary", size="lg")
                    refresh_btn = gr.Button("Refresh Documents", size="sm")

                with gr.Column(scale=1):
                    gr.Markdown("**Example Queries**")
                    for ex in EXAMPLE_QUERIES[:4]:
                        ex_btn = gr.Button(ex, size="sm")
                        ex_btn.click(fn=lambda e=ex: e, outputs=query_input)

            gr.Markdown("---")

            with gr.Row():
                audit_output = gr.Textbox(label="Audit Result", lines=12, interactive=False)
                with gr.Column(scale=1):
                    risk_output = gr.Textbox(label="Risk Level", interactive=False)
                    info_output = gr.Textbox(label="Info", interactive=False)

            audit_btn.click(
                fn=audit_query,
                inputs=[query_input, doc_filter, top_k_slider],
                outputs=[audit_output, risk_output, info_output],
            )
            refresh_btn.click(
                fn=refresh_documents,
                outputs=[doc_filter, info_output],
            )

        # Tab 3: Summary
        with gr.TabItem("📋 Contract Summary"):
            gr.Markdown("Generate a structured summary of an indexed contract.")
            with gr.Row():
                doc_for_summary = gr.Dropdown(
                    label="Select Document",
                    choices=get_document_list(),
                    interactive=True,
                    allow_custom_value=False,
                )
                refresh_summary_btn = gr.Button("🔄 Refresh", size="sm")
                summarize_btn = gr.Button("Generate Summary", variant="primary")

            summary_output = gr.Textbox(label="Contract Summary", lines=15, interactive=False)

            refresh_summary_btn.click(fn=refresh_summary_docs, outputs=[doc_for_summary])
            summarize_btn.click(fn=get_summary, inputs=[doc_for_summary], outputs=[summary_output])

        # Tab 4: About
        with gr.TabItem("ℹ️ About"):
            gr.Markdown("""
## How LegalEase Works

1. **Upload** → PDF/DOCX is parsed and split into overlapping chunks
2. **Index** → Each chunk is converted to a vector embedding (sentence-transformers)
3. **Query** → Your question is embedded and matched to the most similar chunks
4. **Audit** → Top-K chunks + your query are sent to the LLM (Groq)
5. **Report** → Structured audit with risk level and recommendations

## Tech Stack
| Component | Tool | Cost |
|-----------|------|------|
| Embedding | sentence-transformers | Free (local) |
| Vector DB | ChromaDB | Free (local) |
| LLM | Groq (LLaMA 3) | Free tier |
| Backend | FastAPI | Free |
| UI | Gradio | Free |
            """)

if __name__ == "__main__":
    try:
        import google.colab
        share = True
        print("Google Colab detected — generating public link...")
    except ImportError:
        share = False

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=share,
        show_error=True,
    )