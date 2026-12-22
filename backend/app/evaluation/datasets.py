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
            expect_insufficient_context=True,
            expected_chunk_ids=[],
            expected_document_ids=[],
            reference_answer=(
                "The provided documents do not contain information about the boiling point of liquid nitrogen."
            ),
            notes="Negative test case with zero relevant chunks in the corpus.",
        ),
    ],
)


ADVANCED_RAG_EVAL_DATASET = EvalDataset(
    dataset_id="documind-eval-v2",
    version="2.0",
    name="DocuMind Advanced & Regression Benchmark Dataset",
    description=(
        "Versioned Module 4 benchmark covering factual, multi-section, multi-document, "
        "chapter/section/subsection/page constraints, code/table structured content, "
        "ambiguous/follow-up queries, and insufficient-context abstention."
    ),
    documents=[
        EvalDocumentSample(document_id="eval-py", title="py_book.pdf", content_type="pdf"),
        EvalDocumentSample(document_id="eval-ml", title="ml_book.pdf", content_type="pdf"),
        EvalDocumentSample(document_id="eval-spec", title="DocuMind Spec.docx", content_type="docx"),
    ],
    chunks=[
        EvalChunkSample(
            chunk_id="v2-py-21",
            document_id="eval-py",
            chunk_index=1,
            content="An assignment statement creates a new variable and gives it a value: message = 'hello'.",
            source_metadata={
                "type": "pdf", "page_number": 31, "page_numbers": [31],
                "chapter_number": "2", "section_number": "2.1", "content_type": "definition",
            },
        ),
        EvalChunkSample(
            chunk_id="v2-py-22",
            document_id="eval-py",
            chunk_index=2,
            content="Variable names can contain letters and numbers, cannot begin with a number, and cannot be Python keywords.",
            source_metadata={
                "type": "pdf", "page_number": 32, "page_numbers": [31, 32],
                "chapter_number": "2", "section_number": "2.2", "content_type": "explanation",
            },
        ),
        EvalChunkSample(
            chunk_id="v2-py-23",
            document_id="eval-py",
            chunk_index=3,
            content="An expression is a combination of values, variables, and operators. >>> 42 evaluates to 42.",
            source_metadata={
                "type": "pdf", "page_number": 32, "page_numbers": [32, 33],
                "chapter_number": "2", "section_number": "2.3", "subsection_number": "2.3.1",
                "content_type": "code_example", "structure_type": "code_block",
            },
        ),
        EvalChunkSample(
            chunk_id="v2-ml-22",
            document_id="eval-ml",
            chunk_index=1,
            content="The k-NN method predicts outputs using the k nearest training data points on page 32.",
            source_metadata={
                "type": "pdf", "page_number": 32, "page_numbers": [32],
                "chapter_number": "2", "section_number": "2.2", "content_type": "explanation",
            },
        ),
        EvalChunkSample(
            chunk_id="v2-spec-tbl",
            document_id="eval-spec",
            chunk_index=1,
            content="| Stage | Component |\n| --- | --- |\n| Retrieval | Hybrid BGE + BM25 + RRF |",
            source_metadata={
                "type": "docx", "block_type": "table",
                "chapter_number": "1", "section_number": "1.1", "content_type": "table",
            },
        ),
    ],
    queries=[
        EvalQueryCase(
            query_id="v2-factual-assign",
            category="factual",
            query="What does an assignment statement do in Python?",
            expected_chunk_ids=["v2-py-21"],
            expected_document_ids=["eval-py"],
            reference_answer="An assignment statement creates a new variable and gives it a value [Source 1].",
        ),
        EvalQueryCase(
            query_id="v2-sec-23",
            category="section_constraint",
            is_regression=True,
            query="Explain expressions in Section 2.3 of the Python book only.",
            expected_chunk_ids=["v2-py-23"],
            expected_document_ids=["eval-py"],
            expected_section_number="2.3",
            reference_answer="An expression is a combination of values, variables, and operators such as 42 [Source 1].",
        ),
        EvalQueryCase(
            query_id="v2-subsec-231",
            category="subsection_constraint",
            is_regression=True,
            query="Explain Subsection 2.3.1 of the Python book.",
            expected_chunk_ids=["v2-py-23"],
            expected_document_ids=["eval-py"],
            expected_subsection_number="2.3.1",
            reference_answer="An expression combines values, variables, and operators [Source 1].",
        ),
        EvalQueryCase(
            query_id="v2-page-32-py",
            category="page_constraint",
            is_regression=True,
            query="Explain variable names and expressions on page 32 of the Python book.",
            expected_chunk_ids=["v2-py-22", "v2-py-23"],
            expected_document_ids=["eval-py"],
            expected_page_number=32,
            reference_answer="Variable names cannot begin with a number [Source 1], and expressions combine values and operators [Source 2].",
        ),
        EvalQueryCase(
            query_id="v2-code-table",
            category="structured_table",
            query="Which retrieval component is listed in the architecture table?",
            expected_chunk_ids=["v2-spec-tbl"],
            expected_document_ids=["eval-spec"],
            reference_answer="The table lists Hybrid BGE + BM25 + RRF for Retrieval [Source 1].",
        ),
        EvalQueryCase(
            query_id="v2-multi-doc",
            category="multi_document",
            query="Compare Python variable expressions and k-NN training data.",
            expected_chunk_ids=["v2-py-23", "v2-ml-22"],
            expected_document_ids=["eval-py", "eval-ml"],
            reference_answer="Python expressions combine values and operators [Source 1], whereas k-NN uses nearest training data points [Source 2].",
        ),
        EvalQueryCase(
            query_id="v2-ch99-empty",
            category="insufficient_context",
            is_regression=True,
            expect_insufficient_context=True,
            query="Summarize Chapter 99 of the Python book only.",
            expected_chunk_ids=[],
            expected_document_ids=[],
            expected_chapter_number="99",
            reference_answer="Insufficient context in retrieved documents: no matching indexed content for chapter_number=99.",
        ),
    ],
)


EVAL_DATASETS_BY_ID = {
    DEFAULT_RAG_EVAL_DATASET.dataset_id: DEFAULT_RAG_EVAL_DATASET,
    ADVANCED_RAG_EVAL_DATASET.dataset_id: ADVANCED_RAG_EVAL_DATASET,
}


def get_eval_dataset(dataset_id: str | None) -> EvalDataset:
    if dataset_id and dataset_id in EVAL_DATASETS_BY_ID:
        return EVAL_DATASETS_BY_ID[dataset_id]
    return DEFAULT_RAG_EVAL_DATASET
