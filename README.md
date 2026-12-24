# DocuMind – RAG-Based Document Intelligence System

A production-oriented Retrieval-Augmented Generation (RAG) Document Intelligence System where users can upload documents, extract structured text with source attribution, and (in future modules) ask questions grounded in retrieved evidence.

> **Current Status:** Modules 1–14 and Module 4 (Document Intelligence, Structure-Aware Chunking, Metadata-Aware & Cross-Document Retrieval, Advanced RAG Evaluation & Optimization, PostgreSQL & Authentication, and React Workspace UI) are implemented.

---

## Technology Stack

### Current Architecture
- **Frontend:** React 19, Vite, JavaScript
- **Backend:** Python 3.11+, FastAPI, Uvicorn, SQLAlchemy, Alembic, Pydantic Settings
- **Relational Database:** PostgreSQL (user accounts, document ownership, conversations, messages)
- **Vector Store:** Qdrant Local (`documind_chunks`, 384-D cosine vectors)
- **Embeddings & Reranking:** `BAAI/bge-small-en-v1.5` (384-D) and `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **LLMs:** Google Gemini (`gemini-3.5-flash-lite` primary) and Ollama (`qwen2.5:3b` retained)
- **Document Parsing:** PyMuPDF (`fitz`), `python-docx`, `python-pptx`, `csv`, `openpyxl`, `xlrd`, UTF-8/UTF-16/CP1252 TXT
- **Testing:** Pytest (backend), Node `--test` + Vite build (frontend)

---

## Supported Formats & Limits

- **Allowed formats:** `.pdf`, `.docx`, `.pptx`, `.txt`, `.csv`, `.xlsx`, `.xls`
- **Maximum file size:** `10 MB` (`10485760` bytes, configurable via `MAX_UPLOAD_SIZE_BYTES`)
- **Source attribution preserved per format:**
  - **PDF:** `page_number`, `total_pages`, document metadata
  - **DOCX:** `block_type` (`paragraph` / `table`), `paragraph_index` / `table_index`, ordered blocks, document metadata
  - **PPTX:** `slide_number`, `slide_title`, `has_tables`, `total_slides`, presentation metadata
  - **TXT:** `line_start`, `line_end`, `encoding`
  - **CSV:** `row_number`, `headers`, `row_data`
  - **Excel:** `sheet_name`, `sheet_index`, `row_number`, `headers`, `row_data`, `total_sheets`

---

## Setup & Running

### Backend Setup & Run
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Backend Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Frontend Setup & Run
```powershell
cd frontend
npm install
npm run dev
```

---

## Available API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health status and metadata |
| `POST` | `/api/documents/upload` | Upload a single document (`multipart/form-data`, field `file`) |
| `GET` | `/api/documents` | List metadata for all uploaded documents |
| `GET` | `/api/documents/{document_id}` | Get metadata for a specific document |
| `DELETE` | `/api/documents/{document_id}` | Delete stored file, metadata, and extraction output |
| `POST` | `/api/documents/{document_id}/extract` | Parse stored document and persist structured sections with source metadata |
| `GET` | `/api/documents/{document_id}/extraction` | Retrieve persisted extraction result for a document |
| `POST` | `/api/documents/{document_id}/chunk` | Clean & chunk extracted content (accepts optional `{ "chunk_size", "chunk_overlap" }`) |
| `GET` | `/api/documents/{document_id}/chunks` | Retrieve persisted chunks and metadata for a document |
| `GET` | `/api/documents/{document_id}/chunks/{chunk_id}` | Inspect a single chunk and its source metadata |
| `POST` | `/api/documents/{document_id}/embed` | Generate & persist 384-D BGE embeddings for document chunks |
| `GET` | `/api/documents/{document_id}/embeddings` | Retrieve document embeddings (`?offset=0&limit=50&include_vectors=false`) |
| `POST` | `/api/embeddings/query` | Generate a 384-D BGE query embedding (with retrieval instruction prefix) |
| `GET` | `/api/embeddings/{chunk_id}` | Retrieve a single chunk's embedding record |
| `POST` | `/api/documents/{document_id}/index` | Upsert document chunk embeddings & payloads into Qdrant |
| `GET` | `/api/documents/{document_id}/index` | Get Qdrant indexing status and point summaries for a document |
| `DELETE` | `/api/documents/{document_id}/index` | Delete all Qdrant points for a document |
| `POST` | `/api/retrieval/search` | Retrieval (`semantic`, `keyword`, or `hybrid`) with optional dedup, reranking & context selection |
| `POST` | `/api/retrieval/evaluate` | Evaluate retrieval quality (Precision@K, Recall@K, MRR, NDCG@K) |
| `GET` | `/api/evaluation/datasets` | List built-in versioned evaluation datasets (`documind-eval-v1`, `documind-eval-v2`) |
| `GET` | `/api/evaluation/dataset` | Retrieve a reproducible evaluation dataset |
| `POST` | `/api/evaluation/run` | Run deterministic or real-retrieval RAG evaluation (owner-scoped) |
| `GET` | `/api/evaluation/history` | List authenticated user's persisted evaluation runs |
| `GET` | `/api/evaluation/reports/{evaluation_id}` | Retrieve an owner-scoped evaluation report |
| `GET` | `/api/docs` | Interactive Swagger UI documentation |
| `GET` | `/api/redoc` | ReDoc API documentation |

### Example Extraction Response (`POST /api/documents/{document_id}/extract`)

```json
{
  "document_id": "550e8400-e29b-41d4-a716-446655440000",
  "filename": "sample.pdf",
  "file_type": "pdf",
  "extraction_status": "completed",
  "extracted_at": "2026-12-17T07:40:00Z",
  "total_pages": 2,
  "total_sections": 2,
  "document_metadata": {
    "title": "Sample Report"
  },
  "sections": [
    {
      "section_index": 1,
      "content": "Extracted text from page 1...",
      "source": {
        "type": "pdf",
        "page_number": 1
      }
    }
  ]
}
```

---

## Embeddings (Module 5)

- **What embeddings are:** Dense numerical vectors (`384` floats) that represent semantic meaning so future retrieval modules can compare document chunks and user queries in the same vector space.
- **Model:** `BAAI/bge-small-en-v1.5` via `sentence-transformers` (384 dimensions, runs on `cpu` by default via `EMBEDDING_DEVICE=cpu`).
- **Query instruction prefix:** Query embeddings automatically prepend `"Represent this sentence for searching relevant passages: "` (document chunk embeddings do not).
- **Example (`POST /api/embeddings/query`):**
  ```json
  { "query": "What is retrieval-augmented generation?" }
  ```

---

## Vector Database (Module 6 – Qdrant)

- **Storage mode:** Local persistent Qdrant (`QDRANT_PATH=qdrant`, resolved under `storage/qdrant/`).
- **Collection:** `documind_chunks` (`QDRANT_COLLECTION_NAME`), `384`-dimensional vectors (`QDRANT_VECTOR_SIZE`), `Cosine` distance, keyword payload index on `document_id`.
- **Lifecycle:** `POST /api/documents/{id}/index` idempotently upserts points and prunes stale points on re-indexing; `DELETE /api/documents/{id}` deletes Qdrant vectors first so failed cleanups do not leave orphaned vectors.

---

## Semantic Retrieval (Module 7)

- **Endpoint:** `POST /api/retrieval/search`
- **Score semantics:** Qdrant `Distance.COSINE` returns cosine similarity in `[-1.0, 1.0]` (higher is more similar).
- **Defaults:** `DEFAULT_TOP_K=5`, `MAX_TOP_K=50`, `DEFAULT_MIN_SCORE` unset (`None`, no threshold unless specified).
- **Filters (`filters`):** Optional `document_id`, `content_type`, `page_number`, `slide_number`, `sheet_name` combined with `AND`.

---

## Retrieval Optimization (Module 8)

- **Hybrid Search:** `search_mode="hybrid"` combines Qdrant cosine search with bounded BM25 keyword search via Reciprocal Rank Fusion (`RRF_K=60`).
- **Duplicate Handling:** `deduplicate=true` removes exact & near-duplicate chunks (`Jaccard >= 0.85`) within the same document while preserving cross-document matches.
- **Reranking:** `rerank=true` scores top candidates with local CPU `cross-encoder/ms-marco-MiniLM-L-6-v2` (lazy-loaded & thread-safe cached).
- **Context Selection:** `select_context=true` enforces `max_context_chunks` (`5`), `max_context_tokens` (`1500`), and `max_context_chars` (`6000`).
- **Evaluation:** `POST /api/retrieval/evaluate` computes `Precision@K`, `Recall@K`, `MRR`, and `NDCG@K` from explicit ground-truth relevance judgments.

---

## LLM Integration & RAG Generation (Module 9)

- **Architecture:** Provider-independent `BaseLLMProvider` interface (`backend/app/llm/base.py`) with async `httpx` implementations for **Gemini Flash** (`gemini-3.5-flash-lite`) and **Ollama + Qwen** (`qwen2.5:3b`), centralized `create_llm_provider` factory (no silent fallback on failure), and separated RAG prompt templates (`backend/app/prompts/rag_prompts.py`).
- **Pipeline:** `POST /api/generation/answer` runs Modules 7 & 8 retrieval (`semantic`/`keyword`/`hybrid`, optional `deduplicate`, `rerank`, `select_context`) -> checks empty results and `confidence_threshold` -> constructs a context-grounded prompt isolating trusted instructions from untrusted document chunks -> calls the selected LLM -> returns the answer with traceable `sources` citations.
- **Gemini Setup:** Set `DEFAULT_LLM_PROVIDER=gemini`, `GEMINI_API_KEY=<your-key>` (backend `.env` only, never `VITE_*`), and `GEMINI_MODEL=gemini-3.5-flash-lite`.
- **Ollama + Qwen Setup:** Install Ollama locally, pull a Qwen model (e.g., `ollama pull qwen2.5:3b`), and set `DEFAULT_LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, `OLLAMA_MODEL=qwen2.5:3b`.
- **Example (`POST /api/generation/answer`):**
  ```json
  {
    "question": "How is the dataset stored?",
    "search_mode": "hybrid",
    "top_k": 5,
    "rerank": true,
    "select_context": true,
    "provider": "gemini"
  }
  ```
- **Hallucination-Control Limitations:** Prompting and confidence thresholds mitigate—but do not mathematically eliminate—hallucinations. Models can still misinterpret complex tables or multi-hop context; always inspect the returned `sources` citations and `insufficient_context` flag.

---

## PostgreSQL & Authentication (Module 11)

- **Relational Database:** SQLAlchemy 2.0 ORM (`users`, `documents`, `conversations`, `messages`) with PostgreSQL (`postgresql+psycopg://...`) configured via `DATABASE_URL` in `backend/.env`.
- **Migrations (Alembic):**
  ```powershell
  cd backend
  .\.venv\Scripts\alembic.exe upgrade head
  # Rollback:
  .\.venv\Scripts\alembic.exe downgrade base
  ```
- **Authentication & Security:**
  - `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
  - Password hashing with **Argon2id** (`argon2-cffi`).
  - **JWT (`HS256`)** delivered via `HttpOnly` cookie (`documind_access_token`) + double-submit `X-CSRF-Token` header (`documind_csrf_token`) for cookie-based mutations, plus `Authorization: Bearer <token>` support for API/Swagger clients.
- **Multi-User Isolation:**
  - All documents, conversations, and messages are scoped by `owner_id` in SQLAlchemy repositories.
  - Qdrant points include `owner_id` in their payload and enforce `owner_id` filtering across semantic, keyword, and hybrid search.

---

## Known Limitations

- **Image-only / scanned PDFs:** OCR is outside Module 3 scope; PDFs with no extractable text return `422 Unprocessable Entity` (`NO_EXTRACTABLE_TEXT`).
- **Encrypted PDFs:** Password-protected PDFs are rejected (`422`, `ENCRYPTED_PDF`).
- **Chunk / Extraction / Embedding payloads:** Large extraction, chunk, and embedding JSON artifacts remain stored under `storage/` while relational metadata, ownership, conversations, and messages are persisted in PostgreSQL.
