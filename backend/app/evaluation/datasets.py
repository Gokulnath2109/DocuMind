"""Deterministic, reproducible evaluation dataset for DocuMind RAG testing."""

from app.evaluation.schemas import (
    EvalChunkSample,
    EvalDataset,
    EvalDocumentSample,
    EvalQueryCase,
)

DEFAULT_RAG_EVAL_DATASET = EvalDataset(
    dataset_id="documind-eval-v1",
    name="DocuMind Core RAG Evaluation Dataset",
    description=(
        "Reproducible benchmark dataset covering supervised/unsupervised learning, "
        "RAG retrieval/grounding, FastAPI/Qdrant architecture, and an out-of-scope query."
    ),
    documents=[
        EvalDocumentSample(
            document_id="eval-doc-ml",
            title="Machine Learning Fundamentals.pdf",
            content_type="pdf",
        ),
        EvalDocumentSample(
            document_id="eval-doc-rag",
            title="DocuMind Architecture Notes.docx",
            content_type="docx",
        ),
        EvalDocumentSample(
            document_id="eval-doc-sec",
            title="Security and Auth Spec.txt",
            content_type="txt",
        ),
    ],
    chunks=[
        EvalChunkSample(
            chunk_id="eval-c1",
            document_id="eval-doc-ml",
            chunk_index=0,
            content=(
                "Supervised learning trains predictive models using labeled input-output pairs, "
                "such as classification and regression tasks."
            ),
            source_metadata={"type": "pdf", "page_number": 1},
        ),
        EvalChunkSample(
            chunk_id="eval-c2",
            document_id="eval-doc-ml",
            chunk_index=1,
            content=(
                "Unsupervised learning discovers hidden patterns or groupings in unlabeled datasets "
                "using algorithms like k-means clustering and PCA."
            ),
            source_metadata={"type": "pdf", "page_number": 2},
        ),
        EvalChunkSample(
            chunk_id="eval-c3",
            document_id="eval-doc-rag",
            chunk_index=0,
            content=(
                "DocuMind uses BAAI/bge-small-en-v1.5 384-dimensional embeddings stored in Qdrant "
                "with cosine similarity and hybrid BM25 + RRF retrieval."
            ),
            source_metadata={"type": "docx", "block_type": "paragraph"},
        ),
        EvalChunkSample(
            chunk_id="eval-c4",
            document_id="eval-doc-rag",
            chunk_index=1,
            content=(
                "CrossEncoder reranking (ms-marco-MiniLM-L-6-v2) re-scores top candidates before "
                "context selection enforces token and character budgets."
            ),
            source_metadata={"type": "docx", "block_type": "paragraph"},
        ),
        EvalChunkSample(
            chunk_id="eval-c5",
            document_id="eval-doc-sec",
            chunk_index=0,
            content=(
                "Authentication issues HttpOnly JWT cookies paired with a CSRF double-submit cookie "
                "validated via constant-time comparison on mutating HTTP requests."
            ),
            source_metadata={"type": "txt", "line_start": 1, "line_end": 4},
        ),
        EvalChunkSample(
            chunk_id="eval-c6",
            document_id="eval-doc-sec",
            chunk_index=1,
            content=(
                "Passwords are hashed with Argon2id, and every document and conversation query "
                "enforces strict owner_id isolation."
            ),
            source_metadata={"type": "txt", "line_start": 5, "line_end": 8},
        ),
    ],
    queries=[
        EvalQueryCase(
            query_id="q-ml-supervised",
            query="How do supervised and unsupervised learning differ?",
            expected_chunk_ids=["eval-c1", "eval-c2"],
            expected_document_ids=["eval-doc-ml"],
            reference_answer=(
                "Supervised learning trains models on labeled input-output pairs for tasks like "
                "classification and regression, whereas unsupervised learning discovers hidden "
                "patterns in unlabeled data using clustering or PCA."
            ),
        ),
        EvalQueryCase(
            query_id="q-rag-retrieval",
            query="Which embedding model and retrieval fusion method does DocuMind use?",
            expected_chunk_ids=["eval-c3", "eval-c4"],
            expected_document_ids=["eval-doc-rag"],
            reference_answer=(
                "DocuMind uses BAAI/bge-small-en-v1.5 384-dimensional embeddings in Qdrant with "
                "hybrid BM25 and RRF fusion, optionally followed by CrossEncoder reranking."
            ),
        ),
        EvalQueryCase(
            query_id="q-auth-csrf",
            query="How does DocuMind protect mutating API requests and user passwords?",
            expected_chunk_ids=["eval-c5", "eval-c6"],
            expected_document_ids=["eval-doc-sec"],
            reference_answer=(
                "Mutating requests validate a CSRF double-submit cookie against the X-CSRF-Token "
                "header, while passwords are hashed using Argon2id."
            ),
        ),
        EvalQueryCase(
            query_id="q-no-relevant",
            query="What is the boiling point of liquid nitrogen in Kelvin?",
            expected_chunk_ids=[],
            expected_document_ids=[],
            reference_answer=(
                "The provided documents do not contain information about the boiling point of liquid nitrogen."
            ),
            notes="Negative test case with zero relevant chunks in the corpus.",
        ),
    ],
)
