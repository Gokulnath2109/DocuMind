"""Qdrant vector database repository for collection, point, and filter operations."""

import hashlib
import os
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
from weakref import WeakKeyDictionary

if TYPE_CHECKING:
    from app.core.config import Settings

from fastapi import status
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchText,
    MatchValue,
    MatchAny,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import AppError
from app.schemas.retrieval import RetrievalFilters, RetrievedChunk
from app.schemas.vector_index import IndexedPointSummary

_QDRANT_CLIENT_CACHE: Dict[Tuple[str, ...], QdrantClient] = {}
_QDRANT_CLIENT_LOCK = threading.Lock()
# Per-client re-entrant lock serializing local SQLite-backed QdrantClient calls within one process.
_QDRANT_OP_LOCKS: WeakKeyDictionary[QdrantClient, threading.RLock] = WeakKeyDictionary()
_QDRANT_OP_LOCKS_GUARD = threading.Lock()


def get_qdrant_client_lock(client: QdrantClient) -> threading.RLock:
    """Return the per-client RLock used to serialize QdrantClient operations in-process."""
    with _QDRANT_OP_LOCKS_GUARD:
        lock = _QDRANT_OP_LOCKS.get(client)
        if lock is None:
            lock = threading.RLock()
            _QDRANT_OP_LOCKS[client] = lock
        return lock


def _normalize_qdrant_path(qdrant_path: Path) -> Path:
    """Create directory if needed before resolve() so Windows GetFinalPathNameByHandle is consistent."""
    qdrant_path.mkdir(parents=True, exist_ok=True)
    return Path(os.path.normcase(str(qdrant_path.resolve())))


def _remote_cache_key(url: str, api_key: Optional[str]) -> Tuple[str, ...]:
    normalized_url = url.strip().rstrip("/")
    key_hash = hashlib.sha256((api_key or "").encode("utf-8")).hexdigest() if api_key else ""
    return ("remote", normalized_url, key_hash)


def get_cached_qdrant_client(
    qdrant_path: Optional[Path] = None,
    *,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> QdrantClient:
    """Thread-safe lazy initializer for local persistent or remote QdrantClient."""
    clean_url = url.strip().rstrip("/") if url and url.strip() else None
    clean_key = api_key.strip() if api_key and api_key.strip() else None

    if clean_url is not None:
        lowered = clean_url.lower()
        if not (lowered.startswith("http://") or lowered.startswith("https://")):
            raise AppError(
                code="QDRANT_CONFIG_ERROR",
                message="QDRANT_URL must start with 'http://' or 'https://'.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        cache_key = _remote_cache_key(clean_url, clean_key)
        with _QDRANT_CLIENT_LOCK:
            client = _QDRANT_CLIENT_CACHE.get(cache_key)
            if client is not None:
                return client
            try:
                kwargs: Dict[str, Any] = {"url": clean_url}
                if clean_key:
                    kwargs["api_key"] = clean_key
                client = QdrantClient(**kwargs)
            except Exception as exc:
                raise AppError(
                    code="QDRANT_CONNECTION_ERROR",
                    message="Unable to connect to remote Qdrant server.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc
            _QDRANT_CLIENT_CACHE[cache_key] = client
            return client

    if qdrant_path is None:
        raise AppError(
            code="QDRANT_CONFIG_ERROR",
            message="Either QDRANT_URL or QDRANT_PATH must be configured.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    with _QDRANT_CLIENT_LOCK:
        resolved = _normalize_qdrant_path(qdrant_path)
        cache_key = ("local", str(resolved))
        client = _QDRANT_CLIENT_CACHE.get(cache_key)
        if client is not None:
            return client
        try:
            client = QdrantClient(path=str(resolved))
        except Exception as exc:
            raise AppError(
                code="QDRANT_CONNECTION_ERROR",
                message="Unable to initialize local Qdrant storage.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            ) from exc
        _QDRANT_CLIENT_CACHE[cache_key] = client
        return client


def get_qdrant_client_for_settings(settings: "Settings") -> QdrantClient:
    """Return the cached QdrantClient configured by Settings (remote URL or local path)."""
    if settings.qdrant_url:
        return get_cached_qdrant_client(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    return get_cached_qdrant_client(settings.resolved_qdrant_path)


def close_cached_qdrant_clients(
    qdrant_path: Optional[Path] = None,
    *,
    url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> None:
    """Close and evict cached QdrantClient(s) to release local file locks or network pools."""
    with _QDRANT_CLIENT_LOCK:
        if url is not None:
            cache_key = _remote_cache_key(url, api_key)
            client = _QDRANT_CLIENT_CACHE.pop(cache_key, None)
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            return

        if qdrant_path is not None:
            resolved = (
                _normalize_qdrant_path(qdrant_path)
                if qdrant_path.exists()
                else Path(os.path.normcase(str(qdrant_path.resolve())))
            )
            client = _QDRANT_CLIENT_CACHE.pop(("local", str(resolved)), None)
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            return

        for client in _QDRANT_CLIENT_CACHE.values():
            try:
                client.close()
            except Exception:
                pass
        _QDRANT_CLIENT_CACHE.clear()


def point_id_for_chunk(chunk_id: str) -> str:
    """Return a deterministic valid UUID string for a chunk_id."""
    try:
        return str(uuid.UUID(chunk_id))
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def _document_filter(document_id: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchValue(value=document_id),
            )
        ]
    )


def _build_search_filter(
    filters: Optional[RetrievalFilters],
    owner_id: Optional[str] = None,
) -> Optional[Filter]:
    """Build a Qdrant Filter combining owner_id and requested metadata filters with AND."""
    must_conditions: List[Any] = []
    if owner_id is not None:
        must_conditions.append(
            FieldCondition(
                key="owner_id",
                match=MatchValue(value=owner_id),
            )
        )
    if filters is None:
        return Filter(must=must_conditions) if must_conditions else None
    if filters.document_id is not None:
        must_conditions.append(
            FieldCondition(
                key="document_id",
                match=MatchValue(value=filters.document_id),
            )
        )
    if filters.content_type is not None:
        must_conditions.append(
            FieldCondition(
                key="content_type",
                match=MatchValue(value=filters.content_type),
            )
        )
    if filters.page_number is not None:
        must_conditions.append(
            Filter(
                should=[
                    FieldCondition(
                        key="source_metadata.page_number",
                        match=MatchValue(value=filters.page_number),
                    ),
                    FieldCondition(
                        key="source_metadata.page_numbers",
                        match=MatchValue(value=filters.page_number),
                    ),
                ]
            )
        )
    if filters.slide_number is not None:
        must_conditions.append(
            Filter(
                should=[
                    FieldCondition(
                        key="source_metadata.slide_number",
                        match=MatchValue(value=filters.slide_number),
                    ),
                    FieldCondition(
                        key="source_metadata.slide_numbers",
                        match=MatchValue(value=filters.slide_number),
                    ),
                ]
            )
        )
    if filters.sheet_name is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.sheet_name",
                match=MatchValue(value=filters.sheet_name),
            )
        )
    if filters.chapter is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.chapter",
                match=MatchValue(value=filters.chapter),
            )
        )
    if filters.chapter_number is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.chapter_number",
                match=MatchValue(value=filters.chapter_number),
            )
        )
    if filters.section is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.section",
                match=MatchValue(value=filters.section),
            )
        )
    if filters.section_number is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.section_number",
                match=MatchValue(value=filters.section_number),
            )
        )
    if filters.subsection is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.subsection",
                match=MatchValue(value=filters.subsection),
            )
        )
    if filters.subsection_number is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.subsection_number",
                match=MatchValue(value=filters.subsection_number),
            )
        )
    if filters.semantic_content_type is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.content_type",
                match=MatchValue(value=filters.semantic_content_type),
            )
        )
    if filters.structure_type is not None:
        must_conditions.append(
            FieldCondition(
                key="source_metadata.structure_type",
                match=MatchValue(value=filters.structure_type),
            )
        )

    if not must_conditions:
        return None
    return Filter(must=must_conditions)


class QdrantVectorRepository:
    """Encapsulates all Qdrant collection, upsert, filter, and delete operations."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_size: int = 384,
        upsert_batch_size: int = 64,
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._vector_size = vector_size
        self._upsert_batch_size = upsert_batch_size
        self._lock = get_qdrant_client_lock(client)

    def ensure_collection(self) -> None:
        """Create the collection if missing, or validate existing collection config."""
        with self._lock:
            try:
                exists = self._client.collection_exists(self._collection_name)
            except Exception as exc:
                raise AppError(
                    code="QDRANT_CONNECTION_ERROR",
                    message="Failed to inspect Qdrant collection.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

            if not exists:
                try:
                    self._client.create_collection(
                        collection_name=self._collection_name,
                        vectors_config=VectorParams(
                            size=self._vector_size,
                            distance=Distance.COSINE,
                        ),
                    )
                    self._client.create_payload_index(
                        collection_name=self._collection_name,
                        field_name="document_id",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    self._client.create_payload_index(
                        collection_name=self._collection_name,
                        field_name="owner_id",
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    return
                except Exception as exc:
                    raise AppError(
                        code="QDRANT_COLLECTION_ERROR",
                        message=f"Failed to create Qdrant collection '{self._collection_name}'.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    ) from exc

            # Validate existing collection configuration without recreating it.
            try:
                info = self._client.get_collection(self._collection_name)
            except Exception as exc:
                raise AppError(
                    code="QDRANT_CONNECTION_ERROR",
                    message=f"Failed to read configuration for collection '{self._collection_name}'.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

            vectors_cfg = info.config.params.vectors
            if not isinstance(vectors_cfg, VectorParams):
                raise AppError(
                    code="QDRANT_COLLECTION_MISMATCH",
                    message=f"Collection '{self._collection_name}' uses an unsupported vector schema.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

            if vectors_cfg.size != self._vector_size or vectors_cfg.distance != Distance.COSINE:
                raise AppError(
                    code="QDRANT_COLLECTION_MISMATCH",
                    message=(
                        f"Collection '{self._collection_name}' configuration mismatch: "
                        f"expected size={self._vector_size}, distance=Cosine; "
                        f"got size={vectors_cfg.size}, distance={vectors_cfg.distance}."
                    ),
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                )

    def _scroll_document_records(
        self, document_id: str, with_payload: bool
    ) -> List[Any]:
        records: List[Any] = []
        next_offset = None
        doc_filter = _document_filter(document_id)

        while True:
            batch, next_offset = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=doc_filter,
                limit=100,
                offset=next_offset,
                with_payload=with_payload,
                with_vectors=False,
            )
            records.extend(batch)
            if next_offset is None:
                break
        return records

    def upsert_document_points(
        self,
        document_id: str,
        points: Sequence[PointStruct],
    ) -> Tuple[int, int]:
        """Idempotently upsert all document points, verify storage, and prune stale points.

        Returns (indexed_count, stale_points_removed).
        """
        with self._lock:
            return self._upsert_document_points_locked(document_id, points)

    def _upsert_document_points_locked(
        self,
        document_id: str,
        points: Sequence[PointStruct],
    ) -> Tuple[int, int]:
        self.ensure_collection()

        try:
            existing_records = self._scroll_document_records(document_id, with_payload=False)
            existing_ids = {str(r.id) for r in existing_records}
        except Exception as exc:
            raise AppError(
                code="QDRANT_QUERY_ERROR",
                message="Failed to inspect existing Qdrant points prior to indexing.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        new_ids = {str(p.id) for p in points}
        written_new_ids: List[str] = []

        try:
            for start in range(0, len(points), self._upsert_batch_size):
                batch = list(points[start : start + self._upsert_batch_size])
                self._client.upsert(
                    collection_name=self._collection_name,
                    points=batch,
                    wait=True,
                )
                for p in batch:
                    pid = str(p.id)
                    if pid not in existing_ids:
                        written_new_ids.append(pid)
        except Exception as exc:
            # Best-effort rollback of newly written points so partial state is not left behind.
            if written_new_ids:
                try:
                    self._client.delete(
                        collection_name=self._collection_name,
                        points_selector=PointIdsList(points=written_new_ids),
                        wait=True,
                    )
                except Exception:
                    pass
            raise AppError(
                code="QDRANT_UPSERT_ERROR",
                message="Failed while upserting vectors into Qdrant.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        # Verify all expected points are present before pruning stale points or marking indexed.
        try:
            verified_records = self._scroll_document_records(document_id, with_payload=False)
            verified_ids = {str(r.id) for r in verified_records}
        except Exception as exc:
            raise AppError(
                code="QDRANT_VERIFICATION_ERROR",
                message="Failed to verify stored points in Qdrant after upsert.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if not new_ids.issubset(verified_ids):
            raise AppError(
                code="QDRANT_VERIFICATION_ERROR",
                message="Qdrant verification failed: not all expected points were persisted.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        stale_ids = sorted(existing_ids - new_ids)
        if stale_ids:
            try:
                self._client.delete(
                    collection_name=self._collection_name,
                    points_selector=PointIdsList(points=stale_ids),
                    wait=True,
                )
            except Exception as exc:
                raise AppError(
                    code="QDRANT_DELETE_ERROR",
                    message="Failed to remove stale Qdrant points after re-indexing.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

        return len(points), len(stale_ids)

    def get_document_points(self, document_id: str) -> List[IndexedPointSummary]:
        """Return all indexed point summaries belonging to a single document."""
        with self._lock:
            try:
                if not self._client.collection_exists(self._collection_name):
                    return []
                records = self._scroll_document_records(document_id, with_payload=True)
            except Exception as exc:
                raise AppError(
                    code="QDRANT_QUERY_ERROR",
                    message="Failed to query Qdrant points for document.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

        summaries: List[IndexedPointSummary] = []
        for rec in records:
            payload = rec.payload or {}
            summaries.append(
                IndexedPointSummary(
                    point_id=str(rec.id),
                    document_id=str(payload.get("document_id", document_id)),
                    chunk_id=str(payload.get("chunk_id", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    content=str(payload.get("content", "")),
                    content_type=str(payload.get("content_type", "text")),
                    source_metadata=dict(payload.get("source_metadata", {})),
                    model_name=str(payload.get("model_name", "")),
                    dimensions=int(payload.get("dimensions", 0)),
                )
            )

        summaries.sort(key=lambda item: item.chunk_index)
        return summaries

    def delete_document_points(self, document_id: str) -> int:
        """Delete all Qdrant points for a document and return the count deleted."""
        with self._lock:
            try:
                if not self._client.collection_exists(self._collection_name):
                    return 0
                doc_filter = _document_filter(document_id)
                count_res = self._client.count(
                    collection_name=self._collection_name,
                    count_filter=doc_filter,
                    exact=True,
                )
                existing_count = int(count_res.count)
                if existing_count == 0:
                    return 0

                self._client.delete(
                    collection_name=self._collection_name,
                    points_selector=FilterSelector(filter=doc_filter),
                    wait=True,
                )
                return existing_count
            except Exception as exc:
                raise AppError(
                    code="QDRANT_DELETE_ERROR",
                    message="Failed to delete document vectors from Qdrant.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

    def search_points(
        self,
        query_vector: Sequence[float],
        top_k: int,
        min_score: Optional[float] = None,
        filters: Optional[RetrievalFilters] = None,
        owner_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Search Qdrant for the top-K most similar points matching optional filters."""
        with self._lock:
            try:
                exists = self._client.collection_exists(self._collection_name)
            except Exception as exc:
                raise AppError(
                    code="QDRANT_CONNECTION_ERROR",
                    message="Failed to inspect Qdrant collection before search.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

            if not exists:
                raise AppError(
                    code="COLLECTION_NOT_FOUND",
                    message=f"Qdrant collection '{self._collection_name}' does not exist. Index a document first.",
                    status_code=status.HTTP_404_NOT_FOUND,
                )

            query_filter = _build_search_filter(filters, owner_id=owner_id)
            try:
                response = self._client.query_points(
                    collection_name=self._collection_name,
                    query=list(query_vector),
                    query_filter=query_filter,
                    limit=top_k,
                    score_threshold=min_score,
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception as exc:
                raise AppError(
                    code="QDRANT_SEARCH_ERROR",
                    message="Failed to execute semantic search in Qdrant.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

        results: List[RetrievedChunk] = []
        for pt in response.points:
            payload = pt.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    document_id=str(payload.get("document_id", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    content=str(payload.get("content", "")),
                    similarity_score=float(pt.score),
                    content_type=str(payload.get("content_type", "text")),
                    source_metadata=dict(payload.get("source_metadata", {})),
                )
            )

        results.sort(key=lambda r: r.similarity_score, reverse=True)
        return results

    def scroll_keyword_candidates(
        self,
        query_terms: Sequence[str],
        limit: int,
        filters: Optional[RetrievalFilters] = None,
        owner_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Fetch bounded candidate points matching metadata filters and any query term."""
        with self._lock:
            try:
                exists = self._client.collection_exists(self._collection_name)
            except Exception as exc:
                raise AppError(
                    code="QDRANT_CONNECTION_ERROR",
                    message="Failed to inspect Qdrant collection before keyword search.",
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                ) from exc

            if not exists:
                raise AppError(
                    code="COLLECTION_NOT_FOUND",
                    message=f"Qdrant collection '{self._collection_name}' does not exist. Index a document first.",
                    status_code=status.HTTP_404_NOT_FOUND,
                )

            if not query_terms:
                return []

            # Prefer substantive terms (>=2 chars) in MatchText pre-filter when available,
            # so 1-char variables like "n" do not flood the scroll window with unrelated chunks.
            substantive_terms = [t for t in query_terms if len(t) >= 2]
            prefilter_terms = substantive_terms if substantive_terms else list(query_terms)

            # Include original casing + case variants because Qdrant local-mode MatchText is case-sensitive.
            text_conditions: List[FieldCondition] = []
            seen_variants: set[str] = set()
            for term in prefilter_terms[:10]:
                for variant in (term, term.lower(), term.capitalize(), term.upper()):
                    if variant and variant not in seen_variants:
                        seen_variants.add(variant)
                        text_conditions.append(
                            FieldCondition(key="content", match=MatchText(text=variant))
                        )

            base_filter = _build_search_filter(filters, owner_id=owner_id)
            must_conditions: List[Any] = list(base_filter.must) if base_filter and base_filter.must else []
            must_conditions.append(Filter(should=text_conditions))
            scroll_filter = Filter(must=must_conditions)

            # Paginate scroll up to a safe scan cap so storage-order cutoffs do not miss top BM25 matches.
            max_scan = max(limit * 10, 1000)
            page_size = min(250, max_scan)
            collected_points: List[Any] = []
            next_offset: Any = None
            try:
                while len(collected_points) < max_scan:
                    batch_limit = min(page_size, max_scan - len(collected_points))
                    batch, next_offset = self._client.scroll(
                        collection_name=self._collection_name,
                        scroll_filter=scroll_filter,
                        limit=batch_limit,
                        offset=next_offset,
                        with_payload=True,
                        with_vectors=False,
                    )
                    if not batch:
                        break
                    collected_points.extend(batch)
                    if next_offset is None:
                        break
            except Exception as exc:
                raise AppError(
                    code="QDRANT_SEARCH_ERROR",
                    message="Failed to execute keyword candidate search in Qdrant.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

        candidates: List[RetrievedChunk] = []
        for pt in collected_points:
            payload = pt.payload or {}
            candidates.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    document_id=str(payload.get("document_id", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    content=str(payload.get("content", "")),
                    similarity_score=0.0,
                    content_type=str(payload.get("content_type", "text")),
                    source_metadata=dict(payload.get("source_metadata", {})),
                )
            )
        return candidates

    def get_chunks_by_indices(
        self,
        document_id: str,
        chunk_indices: Sequence[int],
        owner_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Fetch specific chunk_index neighbors for a document within owner scope."""
        if not chunk_indices:
            return []
        with self._lock:
            try:
                if not self._client.collection_exists(self._collection_name):
                    return []
                must_conditions: List[Any] = [
                    FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                    FieldCondition(key="chunk_index", match=MatchAny(any=list(chunk_indices))),
                ]
                if owner_id is not None:
                    must_conditions.append(
                        FieldCondition(key="owner_id", match=MatchValue(value=owner_id))
                    )
                points, _ = self._client.scroll(
                    collection_name=self._collection_name,
                    scroll_filter=Filter(must=must_conditions),
                    limit=len(chunk_indices),
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception:
                return []

        neighbors: List[RetrievedChunk] = []
        for pt in points:
            payload = pt.payload or {}
            neighbors.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", pt.id)),
                    document_id=str(payload.get("document_id", document_id)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    content=str(payload.get("content", "")),
                    similarity_score=0.0,
                    content_type=str(payload.get("content_type", "text")),
                    source_metadata=dict(payload.get("source_metadata", {})),
                    retrieval_sources=["adjacent"],
                )
            )
        neighbors.sort(key=lambda c: c.chunk_index)
        return neighbors
