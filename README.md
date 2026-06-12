# ⚖️ LegalEase — RAG-Based Contract Auditor

**AI-powered contract analysis and auditing system built using Retrieval-Augmented Generation (RAG).**
Upload legal contracts (PDF, DOCX, TXT), ask natural language questions, and receive AI-generated insights including risk analysis, red flags, and recommendations.

## ✨ Features

* 📄 Supports **PDF, DOCX, and TXT** contract files
* 🔍 Semantic search using **RAG (Retrieval-Augmented Generation)**
* 🤖 AI-powered contract auditing with **LLaMA 3**
* ⚠️ Detects potential risks and red-flag clauses
* 📋 Generates concise summaries and recommendations
* 🌐 Interactive **Gradio** interface
* ⚡ REST APIs powered by **FastAPI**
* 💾 Local vector storage with **ChromaDB**

---

## 🏗️ System Architecture

```text
Contract File (PDF / DOCX / TXT)
            │
            ▼
      Text Extraction
            │
            ▼
      Text Chunking
            │
            ▼
   Sentence Embeddings
            │
            ▼
   ChromaDB Vector Store
            │
     User Query
            │
            ▼
     Similarity Search
            │
            ▼
    LLaMA 3 (Groq API)
            │
            ▼
AI Audit Report + Risk Analysis
```

---

## 🛠️ Tech Stack

| Category        | Technology                                 |
| --------------- | ------------------------------------------ |
| Language        | Python                                     |
| Backend         | FastAPI, Uvicorn                           |
| Frontend        | Gradio                                     |
| RAG Framework   | LangChain                                  |
| Embeddings      | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB                                   |
| LLM             | LLaMA 3 (via Groq API)                     |
| PDF Parsing     | PyMuPDF                                    |
| DOCX Parsing    | python-docx                                |

---

## 🚀 Getting Started

### Prerequisites

* Python 3.9+
* Groq API Key
* 2 GB free disk space (for embedding model download)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd legalease

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Add your GROQ_API_KEY inside .env

# Run the application
python run.py
```

### Access the Application

* **Gradio UI:** `http://localhost:7860`
* **FastAPI Docs:** `http://localhost:8000/docs`

---

## 📂 Project Structure

```text
legalease/
├── backend/
│   ├── ingestion/
│   ├── embeddings/
│   ├── vector_store/
│   ├── retrieval/
│   ├── llm/
│   └── api/
├── frontend/
├── data/
├── notebooks/
├── run.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🔗 API Endpoints

| Method | Endpoint              | Description                  |
| ------ | --------------------- | ---------------------------- |
| GET    | `/`                   | Health Check                 |
| POST   | `/upload`             | Upload & Index Contract      |
| POST   | `/audit`              | Run RAG-based Contract Audit |
| GET    | `/documents`          | List Indexed Documents       |
| DELETE | `/documents/{doc_id}` | Delete a Document            |
| POST   | `/summarize/{doc_id}` | Generate Contract Summary    |

---

## 💡 Example Queries

* What are the termination clauses?
* Find liability and indemnification clauses.
* What are the payment terms and penalties?
* Identify non-compete or NDA obligations.
* What is the governing law and jurisdiction?
* Summarize the force majeure provisions.

---

## 🔐 Environment Variables

| Variable          | Description                |
| ----------------- | -------------------------- |
| `GROQ_API_KEY`    | Groq API Key               |
| `LLM_MODEL`       | LLaMA 3 model name         |
| `EMBEDDING_MODEL` | Sentence Transformer model |
| `CHROMA_DB_PATH`  | Local vector database path |
| `CHUNK_SIZE`      | Text chunk size            |
| `CHUNK_OVERLAP`   | Chunk overlap size         |
| `TOP_K_RESULTS`   | Number of retrieved chunks |

---

## 🎯 Future Improvements

* Multi-document comparison
* Clause extraction and classification
* Contract version comparison
* PDF audit report export
* Role-based user authentication

---

## 👩‍💻 Author

**Anjali Kumari**
B.Tech CSE Student | AI & Data Science Enthusiast
Passionate about Generative AI, NLP, and Full Stack Development.

⭐ If you found this project useful, consider giving it a **star**!
