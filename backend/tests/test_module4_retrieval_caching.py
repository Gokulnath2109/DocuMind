"""Module 4 validation tests for MatchText case variants and mtime-validated retrieval caches."""

from concurrent.futures import ThreadPoolExecutor
import os
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from qdrant_client import QdrantClient

from app.core.config import Settings
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.intelligence_repository import (
    JsonDocumentIntelligenceRepository,
    _TITLE_CACHE,
)
from app.repositories.qdrant_repository import QdrantVectorRepository
from app.schemas.document_intelligence import DocumentQualityReport, StructuredDocument
from app.schemas.extraction import (
    ExtractedSection,
    ExtractionResult,
    SourceInfo,
)
from app.schemas.retrieval import RetrievalFilters, RetrievalSearchRequest
from app.services.retrieval_service import (
    RetrievalService,
    _PAGE_MAP_CACHE,
    _PAGE_MAP_CACHE_MAX_ENTRIES,
)


def _index_sample_chunks(qdrant_repo: QdrantVectorRepository, owner_id: str) -> None:
    qdrant_repo.ensure_collection()
    docs = [
        ("c-prose", "doc-1", 0, "Variables in python bind names to objects dynamically."),
        ("c-acronym", "doc-1", 1, "SQL and REST APIs use JSON payloads."),
        ("c-upper-long", "doc-1", 2, "CHAPTER HEADING: SUPERVISED LEARNING OVERVIEW"),
        ("c-mixed", "doc-1", 3, "CrossEncoder and PyTorch accelerate neural reranking."),
        ("c-ident", "doc-1", 4, "Set camelCaseVar and MAX_RETRIES before calling runTask."),
        ("c-other-owner", "doc-2", 0, "Other owner secret camelCaseVar and SUPERVISED notes."),
    ]
    from qdrant_client.models import PointStruct

    points = [
        PointStruct(
            id=f"00000000-0000-0000-0000-00000000000{idx}",
            vector=[0.1] * 4,
            payload={
                "chunk_id": cid,
                "document_id": did,
                "chunk_index": cidx,
                "content": text,
                "content_type": "text",
                "owner_id": "owner-b" if cid == "c-other-owner" else owner_id,
                "source_metadata": {"page_number": 1},
            },
        )
        for idx, (cid, did, cidx, text) in enumerate(docs, start=1)
    ]
    qdrant_repo._client.upsert(collection_name=qdrant_repo._collection_name, points=points)


def test_matchtext_case_variants_and_owner_isolation():
    client = QdrantClient(":memory:")
    repo = QdrantVectorRepository(
        client=client,
        collection_name="test_matchtext_cov",
        vector_size=4,
    )
    _index_sample_chunks(repo, owner_id="owner-a")

    # 1. Lowercase prose query
    prose = repo.scroll_keyword_candidates(["variables", "bind"], limit=10, owner_id="owner-a")
    assert any(c.chunk_id == "c-prose" for c in prose)

    # 2. Uppercase acronyms (short & long uppercase heading from lowercase query)
    acr = repo.scroll_keyword_candidates(["sql", "json"], limit=10, owner_id="owner-a")
    assert any(c.chunk_id == "c-acronym" for c in acr)
    upper_long = repo.scroll_keyword_candidates(["supervised"], limit=10, owner_id="owner-a")
    assert any(c.chunk_id == "c-upper-long" for c in upper_long)

    # 3. Mixed-case technical terms
    mixed = repo.scroll_keyword_candidates(["CrossEncoder", "PyTorch"], limit=10, owner_id="owner-a")
    assert any(c.chunk_id == "c-mixed" for c in mixed)

    # 4. Case-sensitive identifiers & variable names
    ident = repo.scroll_keyword_candidates(["camelCaseVar", "MAX_RETRIES"], limit=10, owner_id="owner-a")
    assert any(c.chunk_id == "c-ident" for c in ident)
    assert all(c.chunk_id != "c-other-owner" for c in ident)

    # 5. Multiple terms across chunks
    multi = repo.scroll_keyword_candidates(["variables", "sql", "PyTorch"], limit=10, owner_id="owner-a")
    found_ids = {c.chunk_id for c in multi}
    assert {"c-prose", "c-acronym", "c-mixed"}.issubset(found_ids)


def test_title_cache_invalidation_and_thread_safety(tmp_path: Path):
    _TITLE_CACHE.clear()
    repo = JsonDocumentIntelligenceRepository(tmp_path / "intel")

    def _make_doc(doc_id: str, title: str) -> StructuredDocument:
        return StructuredDocument(
            document_id=doc_id,
            filename=f"{doc_id}.pdf",
            document_type="pdf",
            document_title=title,
            analyzed_at=datetime.now(timezone.utc),
            total_pages=1,
            blocks=[],
            quality_report=DocumentQualityReport(total_pages=1, total_blocks=0),
        )

    repo.save(_make_doc("doc-a", "Python Book V1"))
    repo.save(_make_doc("doc-b", "ML Book V1"))
    assert repo.get_title_by_document_id("doc-a") == "Python Book V1"
    assert repo.get_title_by_document_id("doc-b") == "ML Book V1"

    # Update via save() invalidates & updates cache
    repo.save(_make_doc("doc-a", "Python Book V2"))
    assert repo.get_title_by_document_id("doc-a") == "Python Book V2"
    assert repo.get_title_by_document_id("doc-b") == "ML Book V1"

    # Direct file edit with bumped mtime_ns invalidates cache
    p = repo._file_for("doc-a")
    raw = p.read_text(encoding="utf-8").replace("Python Book V2", "Python Book V3")
    p.write_text(raw, encoding="utf-8")
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert repo.get_title_by_document_id("doc-a") == "Python Book V3"

    # Thread-safe concurrent reads
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: repo.get_title_by_document_id("doc-a"), range(20)))
    assert all(r == "Python Book V3" for r in results)

    # Delete invalidates cache
    assert repo.delete_by_document_id("doc-a") is True
    assert repo.get_title_by_document_id("doc-a") is None


def test_page_map_cache_invalidation_and_bounded_eviction(tmp_path: Path):
    _PAGE_MAP_CACHE.clear()
    settings = Settings(storage_dir=tmp_path / "storage")
    ext_repo = JsonExtractionRepository(settings.extractions_dir)

    def _save_ext(doc_id: str, page_text: str) -> None:
        ext = ExtractionResult(
            document_id=doc_id,
            filename=f"{doc_id}.pdf",
            file_type="pdf",
            extracted_at=datetime.now(timezone.utc),
            total_pages=35,
            total_sections=1,
            sections=[
                ExtractedSection(
                    section_index=0,
                    content=page_text,
                    source=SourceInfo(type="pdf_page", page_number=32),
                )
            ],
        )
        ext_repo.save(ext)

    _save_ext(
        "doc-p1",
        "Original page 32 variables text explaining how Python assignment statements bind names to values in memory.",
    )
    emb_svc = MagicMock()
    emb_svc.embed_query.return_value = MagicMock(vector=[0.1] * settings.qdrant_vector_size)

    from app.schemas.retrieval import RetrievedChunk

    def _make_svc(doc_id: str) -> RetrievalService:
        qdrant = MagicMock()
        qdrant.search_points.return_value = [
            RetrievedChunk(
                chunk_id=f"ch-{doc_id}",
                document_id=doc_id,
                chunk_index=0,
                content=(
                    "Original page 32 variables text explaining how Python assignment statements bind names to values in memory.\n"
                    "Next page 33 content about operator precedence and expressions."
                ),
                similarity_score=0.9,
                source_metadata={"page_number": 32, "page_numbers": [32, 33]},
            )
        ]
        return RetrievalService(
            settings=settings,
            embedding_service=emb_svc,
            qdrant_repository=qdrant,
            extraction_repository=ext_repo,
        )

    svc = _make_svc("doc-p1")
    req = RetrievalSearchRequest(
        query="Explain page 32",
        search_mode="semantic",
        top_k=5,
        rerank=False,
        deduplicate=False,
        select_context=False,
        metadata_aware=True,
        filters=RetrievalFilters(page_number=32),
    )
    res1 = svc.search(req, owner_id="owner-1")
    assert len(res1.results) == 1
    assert "Original page 32 variables text" in res1.results[0].content

    # Modify extraction file on disk and bump mtime_ns -> cache must invalidate
    _save_ext(
        "doc-p1",
        "Updated page 32 assignment text explaining dynamic typing and object references in Python.",
    )
    p = ext_repo._file_for_document("doc-p1")
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    svc_updated = RetrievalService(
        settings=settings,
        embedding_service=emb_svc,
        qdrant_repository=MagicMock(
            search_points=MagicMock(
                return_value=[
                    RetrievedChunk(
                        chunk_id="ch-doc-p1-v2",
                        document_id="doc-p1",
                        chunk_index=0,
                        content=(
                            "Updated page 32 assignment text explaining dynamic typing and object references in Python.\n"
                            "Next page 33 content about operator precedence and expressions."
                        ),
                        similarity_score=0.9,
                        source_metadata={"page_number": 32, "page_numbers": [32, 33]},
                    )
                ]
            )
        ),
        extraction_repository=ext_repo,
    )
    res2 = svc_updated.search(req, owner_id="owner-1")
    assert "Updated page 32 assignment text" in res2.results[0].content

    # Bounded eviction: insert > _PAGE_MAP_CACHE_MAX_ENTRIES documents
    for i in range(_PAGE_MAP_CACHE_MAX_ENTRIES + 4):
        did = f"doc-evict-{i}"
        _save_ext(
            did,
            f"Original page 32 variables text explaining how Python assignment statements bind names to values in memory {i}.",
        )
        _make_svc(did).search(req, owner_id="owner-1")
    assert len(_PAGE_MAP_CACHE) <= _PAGE_MAP_CACHE_MAX_ENTRIES
