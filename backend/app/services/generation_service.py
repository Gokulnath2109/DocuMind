"""Context-grounded RAG answer generation service with hallucination controls."""

import json
from pathlib import Path
import re
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional, Sequence

from app.core.config import Settings
from app.core.context_selector import order_adjacent_chunks
from app.core.keyword_search import tokenize_keywords
from app.core.query_understanding import extract_qualified_identifiers
from app.llm.base import BaseLLMProvider, LLMGenerationRequest
from app.llm.factory import create_llm_provider
from app.prompts.rag_prompts import INSUFFICIENT_CONTEXT_ANSWER, build_rag_prompt
from app.schemas.generation import (
    DocumentDisambiguationCandidate,
    GenerationMetadataSummary,
    GenerationRequest,
    GenerationResponse,
    RetrievalMetadataSummary,
    SourceCitation,
)
from app.schemas.retrieval import RetrievalSearchRequest, RetrievedChunk
from app.services.retrieval_service import RetrievalService

ProviderFactory = Callable[[Settings, Optional[str]], BaseLLMProvider]


_CHAPTER_TRANSITION_RE = re.compile(
    r"^\s*(?:\d+\s+)?chapter\s+\d+\b", re.IGNORECASE
)
_SECTION_HEADING_RE = re.compile(r"\b\d+\.\d+\s+[A-Z]")


def _build_content_preview(
    content: str,
    max_chars: int = 240,
    query: Optional[str] = None,
) -> str:
    """Build a meaningful passage preview without mutating the original chunk."""
    collapsed = " ".join((content or "").split())
    if len(collapsed) <= max_chars:
        return collapsed

    query_terms = [
        t for t in dict.fromkeys(tokenize_keywords(query or "")) if len(t) >= 2
    ]
    if not query_terms:
        return collapsed[: max_chars - 3].rstrip() + "..."

    # Build candidate start offsets at word boundaries (and sentence boundaries)
    step = max(32, max_chars // 5)
    starts = [0]
    for m in re.finditer(r"(?<=[.!?])\s+", collapsed):
        starts.append(m.end())
    pos = step
    while pos < len(collapsed) - 40:
        space_idx = collapsed.rfind(" ", 0, pos)
        if space_idx > 0:
            starts.append(space_idx + 1)
        pos += step
    starts = sorted(set(s for s in starts if 0 <= s < len(collapsed)))

    best_start = 0
    best_score = (-1, -1, -1.0, 0)
    for start in starts:
        window = collapsed[start : start + max_chars]
        w_lower = window.lower()
        distinct_hits = sum(1 for term in query_terms if re.search(rf"\b{re.escape(term)}\b", w_lower))
        if distinct_hits == 0:
            # Also allow substring match for partial/stem overlap (e.g. reassign / reassignment)
            distinct_hits = sum(1 for term in query_terms if term in w_lower)
        total_hits = sum(w_lower.count(term) for term in query_terms)
        heading_bonus = 1 if _SECTION_HEADING_RE.search(window) else 0
        transition_penalty = -1 if _CHAPTER_TRANSITION_RE.match(window) else 0
        candidate_score = (
            distinct_hits,
            total_hits + heading_bonus + transition_penalty,
            -start / max(len(collapsed), 1),
            0,
        )
        if candidate_score > best_score:
            best_score = candidate_score
            best_start = start

    if best_score[0] == 0:
        return collapsed[: max_chars - 3].rstrip() + "..."

    prefix = "..." if best_start > 0 else ""
    budget = max_chars - len(prefix)
    snippet = collapsed[best_start : best_start + budget]
    if best_start + budget < len(collapsed):
        trim_budget = max(20, budget - 3)
        raw_cut = collapsed[best_start : best_start + trim_budget]
        last_space = raw_cut.rfind(" ")
        if last_space > trim_budget // 2:
            raw_cut = raw_cut[:last_space]
        snippet = raw_cut.rstrip() + "..."
    return f"{prefix}{snippet}"


def _resolve_dominant_pdf_page(
    chunk: RetrievedChunk,
    extractions_dir: Optional[Path] = None,
    page_text_cache: Optional[Dict[str, Dict[int, str]]] = None,
) -> Dict[str, Any]:
    """Resolve dominant PDF page at runtime for multi-page chunks using persisted extraction text."""
    meta = dict(chunk.source_metadata)
    if meta.get("type") != "pdf" or extractions_dir is None:
        return meta

    page_numbers = meta.get("page_numbers")
    if not isinstance(page_numbers, list) or len(page_numbers) <= 1:
        return meta

    valid_pages = sorted({p for p in page_numbers if isinstance(p, int)})
    if len(valid_pages) <= 1:
        return meta

    doc_pages: Optional[Dict[int, str]] = None
    if page_text_cache is not None and chunk.document_id in page_text_cache:
        doc_pages = page_text_cache[chunk.document_id]
    else:
        extraction_path = extractions_dir / f"{chunk.document_id}.json"
        if extraction_path.exists() and extraction_path.is_file():
            try:
                raw = json.loads(extraction_path.read_text(encoding="utf-8"))
                loaded: Dict[int, str] = {}
                for sec in raw.get("sections", []):
                    src = sec.get("source") or {}
                    pno = src.get("page_number")
                    if isinstance(pno, int):
                        norm = " ".join((sec.get("content") or "").split()).lower()
                        loaded[pno] = f"{loaded.get(pno, '')} {norm}".strip()
                doc_pages = loaded
                if page_text_cache is not None:
                    page_text_cache[chunk.document_id] = doc_pages
            except Exception:
                doc_pages = None

    if not doc_pages:
        return meta

    # Score each contributing page by how many chunk lines/segments match that page's text.
    scores: Dict[int, int] = {p: 0 for p in valid_pages}
    segments = [
        " ".join(seg.split()).lower()
        for seg in chunk.content.splitlines()
        if len(seg.strip()) >= 8
    ]
    if not segments:
        segments = [" ".join(chunk.content.split()).lower()]

    for seg in segments:
        for pno in valid_pages:
            page_txt = doc_pages.get(pno, "")
            if page_txt and seg in page_txt:
                scores[pno] += len(seg)

    if any(v > 0 for v in scores.values()):
        dominant = max(valid_pages, key=lambda p: (scores[p], -p))
        meta["page_number"] = dominant
        meta["page_numbers"] = valid_pages

    return meta


def _to_source_citation(
    source_number: int,
    chunk: RetrievedChunk,
    query: Optional[str] = None,
    extractions_dir: Optional[Path] = None,
    page_text_cache: Optional[Dict[str, Dict[int, str]]] = None,
) -> SourceCitation:
    resolved_meta = _resolve_dominant_pdf_page(
        chunk,
        extractions_dir=extractions_dir,
        page_text_cache=page_text_cache,
    )
    sliced_page = (chunk.matched_metadata or {}).get("page_sliced_to")
    if isinstance(sliced_page, int) and sliced_page >= 1:
        resolved_meta = dict(resolved_meta)
        resolved_meta["sliced_to_page"] = sliced_page
        resolved_meta["page_number"] = sliced_page
    return SourceCitation(
        source_number=source_number,
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        similarity_score=chunk.similarity_score,
        rerank_score=chunk.rerank_score,
        content_type=chunk.content_type,
        source_metadata=resolved_meta,
        content_preview=_build_content_preview(chunk.content, query=query),
        content=chunk.content,
    )


_SOURCE_CITE_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)

_CONTRASTIVE_GAP_RE = re.compile(
    r"(?:^|\n|\.\s+)"
    r"(?:however|although|yet|unfortunately|note\s+that)\b[^.\n]{0,120}"
    r"\b(?:documents?|sources?|context|text)\b[^.\n]{0,80}"
    r"\b(?:do\s+not|does\s+not|don't|doesn't|cannot|can't|lack|lacks|missing|not\s+(?:establish|specify|mention|provide|state|include|rank|determine))",
    re.IGNORECASE,
)

_META_LIMITATION_RE = re.compile(
    r"\b(?:cannot\s+provide\s+a\s+reliable|cannot\s+establish\b[^.\n]{0,80}\bbased\s+on\s+(?:these|the)\s+(?:documents|sources)|"
    r"the\s+(?:provided\s+)?(?:documents|sources|context)\s+(?:do\s+not|does\s+not)\s+(?:establish|specify|state|rank|determine)\s+(?:which|whether|how|why|what|the))",
    re.IGNORECASE,
)

_UNFAMILIAR_REFUSAL_RE = re.compile(
    r"\b(?:cannot\s+answer|unable\s+to\s+answer|cannot\s+determine|unable\s+to\s+determine|"
    r"no\s+(?:relevant\s+)?information|not\s+(?:mentioned|stated|found|included|available)\s+in\s+(?:the|these)|"
    r"outside\s+the\s+(?:provided|given)\s+(?:documents|context|text)|"
    r"beyond\s+the\s+(?:provided|given)\s+(?:documents|context|text)|"
    r"(?:documents|sources|context|text)\s+(?:do\s+not|does\s+not|don't|doesn't)\s+(?:contain|provide|mention|cover|address|have))\b",
    re.IGNORECASE,
)


def _extract_citation_numbers(
    answer_text: str,
    valid_source_numbers: Optional[set[int]] = None,
) -> tuple[set[int], set[int]]:
    """Return (valid_cited_numbers, invalid_cited_numbers)."""
    cited = {int(m.group(1)) for m in _SOURCE_CITE_RE.finditer(answer_text)}
    if valid_source_numbers is None:
        return cited, set()
    return cited & valid_source_numbers, cited - valid_source_numbers


def _is_insufficient_answer(answer_text: str) -> bool:
    normalized = " ".join(answer_text.lower().split())
    markers = (
        "do not contain sufficient information",
        "does not contain sufficient information",
        "do not contain enough information",
        "does not contain enough information",
        "not enough information to answer",
        "not enough information in the provided",
        "insufficient information to answer",
        "insufficient information in the provided",
        "cannot determine from the provided",
        "cannot be answered from the provided",
        "no information in the provided documents",
        "not mentioned in the provided documents",
        "not provided in the context",
    )
    if any(marker in normalized for marker in markers):
        return True
    valid_cites, _ = _extract_citation_numbers(answer_text)
    if not valid_cites and _UNFAMILIAR_REFUSAL_RE.search(normalized):
        return True
    return False


def _is_truncated_finish_reason(finish_reason: Optional[str]) -> bool:
    """Return True if the provider finish_reason indicates output-token truncation."""
    if not finish_reason:
        return False
    norm = finish_reason.strip().lower()
    return norm in {"max_tokens", "length", "max_length", "truncated"} or "max_token" in norm


def _classify_context_sufficiency(
    answer_text: str,
    valid_source_numbers: Optional[set[int]] = None,
) -> tuple[Literal["sufficient", "partial", "insufficient"], List[int]]:
    """Classify an LLM answer using citation validation and structural gap cues.

    Returns (sufficiency_state, invalid_citation_numbers).
    """
    normalized = " ".join(answer_text.lower().split())
    valid_cites, invalid_cites = _extract_citation_numbers(
        answer_text, valid_source_numbers=valid_source_numbers
    )
    has_grounded_opening = normalized.startswith(
        ("according to the provided documents", "based on the provided documents")
    )
    has_valid_citation = bool(valid_cites)
    has_contrastive_gap = bool(
        _CONTRASTIVE_GAP_RE.search(answer_text) or _META_LIMITATION_RE.search(normalized)
    )

    if (has_valid_citation or (has_grounded_opening and not invalid_cites)) and has_contrastive_gap:
        return "partial", sorted(invalid_cites)

    if not has_valid_citation and (
        _is_insufficient_answer(answer_text) or bool(_UNFAMILIAR_REFUSAL_RE.search(normalized))
    ):
        return "insufficient", sorted(invalid_cites)

    if _is_insufficient_answer(answer_text) and not has_valid_citation:
        return "insufficient", sorted(invalid_cites)

    if valid_source_numbers and not has_valid_citation:
        return "partial", sorted(invalid_cites)

    return "sufficient", sorted(invalid_cites)


def _finalize_generation_checks(
    answer_text: str,
    valid_source_numbers: set[int],
    finish_reason: Optional[str],
    warnings: List[str],
) -> tuple[Literal["sufficient", "partial", "insufficient"], Literal["completed", "incomplete", "insufficient_context"], bool]:
    """Validate citations, zero-citation grounding, and output truncation consistently."""
    context_sufficiency, invalid_cites = _classify_context_sufficiency(
        answer_text,
        valid_source_numbers=valid_source_numbers,
    )
    valid_cites, _ = _extract_citation_numbers(
        answer_text,
        valid_source_numbers=valid_source_numbers,
    )
    if invalid_cites:
        warnings.append(
            f"Answer referenced non-existent source numbers: {invalid_cites}."
        )
    if valid_source_numbers and not valid_cites and context_sufficiency != "insufficient":
        warnings.append(
            "Answer did not include valid inline [Source N] citations; grounding could not be verified."
        )

    is_truncated = _is_truncated_finish_reason(finish_reason)
    if is_truncated:
        warnings.append(
            f"Generation was truncated (finish_reason={finish_reason}); the answer may be incomplete."
        )

    if context_sufficiency == "insufficient":
        warnings.append(
            "The LLM indicated that the retrieved context does not contain sufficient information."
        )
        return context_sufficiency, "insufficient_context", True

    if context_sufficiency == "partial" and not (
        valid_source_numbers and not valid_cites
    ):
        warnings.append(
            "The retrieved context only partially answered the question; missing details were not inferred."
        )

    status_val: Literal["completed", "incomplete", "insufficient_context"] = (
        "incomplete" if is_truncated else "completed"
    )
    return context_sufficiency, status_val, False


class GenerationService:
    """Orchestrates Modules 7 & 8 retrieval with provider-independent LLM generation."""

    def _collect_document_metadata_map(
        self, chunks: Sequence[RetrievedChunk]
    ) -> Dict[str, Dict[str, str]]:
        """Collect available filename/title metadata for retrieved documents without inventing fields."""
        doc_repo = getattr(self._retrieval_service, "_document_repository", None)
        intel_repo = getattr(self._retrieval_service, "_intelligence_repository", None)
        if doc_repo is None and intel_repo is None:
            return {}

        out: Dict[str, Dict[str, str]] = {}
        seen: set[str] = set()
        for ch in chunks:
            doc_id = ch.document_id
            if not doc_id or doc_id in seen:
                continue
            seen.add(doc_id)
            info: Dict[str, str] = {}
            if doc_repo is not None:
                get_doc = getattr(doc_repo, "get_by_id", None)
                if callable(get_doc):
                    try:
                        doc = get_doc(doc_id)
                        if doc is not None and getattr(doc, "original_filename", None):
                            info["filename"] = str(doc.original_filename)
                    except Exception:
                        pass
            if intel_repo is not None:
                get_title = getattr(intel_repo, "get_title_by_document_id", None)
                if callable(get_title):
                    try:
                        title = get_title(doc_id)
                        if title:
                            info["title"] = str(title)
                    except Exception:
                        pass
            if info:
                out[doc_id] = info
        return out

    def _resolve_max_output_tokens(
        self,
        question: str,
        requested: Optional[int],
    ) -> int:
        if requested is not None:
            return requested
        if len(extract_qualified_identifiers(question)) >= 2:
            return max(self._settings.llm_max_output_tokens, 1536)
        return self._settings.llm_max_output_tokens

    def __init__(
        self,
        settings: Settings,
        retrieval_service: RetrievalService,
        provider_factory: Optional[ProviderFactory] = None,
    ) -> None:
        self._settings = settings
        self._retrieval_service = retrieval_service
        self._provider_factory = provider_factory or create_llm_provider

    async def generate_answer(
        self,
        request: GenerationRequest,
        retrieval_query: Optional[str] = None,
        conversation_history: Optional[str] = None,
        owner_id: Optional[str] = None,
    ) -> GenerationResponse:
        """Retrieve relevant context, enforce grounding checks, and generate an answer."""
        provider = self._provider_factory(self._settings, request.provider)

        temperature = (
            request.temperature
            if request.temperature is not None
            else self._settings.llm_temperature
        )
        max_output_tokens = self._resolve_max_output_tokens(
            request.question, request.max_output_tokens
        )
        timeout_seconds = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self._settings.llm_timeout_seconds
        )
        confidence_threshold = (
            request.confidence_threshold
            if request.confidence_threshold is not None
            else self._settings.retrieval_confidence_threshold
        )

        effective_retrieval_query = (
            retrieval_query.strip()
            if retrieval_query and retrieval_query.strip()
            else request.question
        )
        retrieval_req = RetrievalSearchRequest(
            query=effective_retrieval_query,
            search_mode=request.search_mode,
            top_k=request.top_k,
            min_score=request.min_score,
            filters=request.filters,
            deduplicate=request.deduplicate,
            rerank=request.rerank,
            select_context=request.select_context,
            max_context_tokens=request.max_context_tokens,
            max_context_chars=request.max_context_chars,
            preserve_document_order=bool(request.preserve_document_order),
        )
        if owner_id is not None:
            retrieval_resp = self._retrieval_service.search(
                retrieval_req,
                owner_id=owner_id,
            )
        else:
            retrieval_resp = self._retrieval_service.search(retrieval_req)
        chunks = retrieval_resp.results
        if not request.preserve_document_order and len(chunks) > 1:
            chunks = order_adjacent_chunks(chunks)

        retrieval_meta = RetrievalMetadataSummary(
            search_mode=retrieval_resp.search_mode,
            top_k=retrieval_resp.top_k,
            min_score=retrieval_resp.min_score,
            total_retrieved=retrieval_resp.total_results,
            deduplicated=retrieval_resp.deduplicated,
            reranked=retrieval_resp.reranked,
            context_selected=retrieval_resp.context_selected,
            duplicates_removed=retrieval_resp.duplicates_removed,
            total_tokens=retrieval_resp.total_tokens,
            confidence_threshold=confidence_threshold,
        )
        default_gen_meta = GenerationMetadataSummary(
            provider=provider.provider_name,
            model=provider.model_name,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            context_sufficiency="insufficient",
        )

        if not chunks:
            mc = retrieval_resp.metadata_constraints or {}
            explicit_mc = mc.get("explicit") or {}
            doc_res = mc.get("document_resolution") or {}
            disamb_candidates: List[DocumentDisambiguationCandidate] = []
            pending_q: Optional[str] = None
            if doc_res.get("status") == "ambiguous" and doc_res.get("candidates"):
                disamb_candidates = [
                    DocumentDisambiguationCandidate(
                        document_id=str(c["document_id"]),
                        filename=str(c["filename"]),
                    )
                    for c in doc_res["candidates"]
                    if c.get("document_id") and c.get("filename")
                ]
                pending_q = request.question
                ref_label = doc_res.get("requested_reference") or "your query"
                answer_text = (
                    f"Multiple documents match '{ref_label}'. "
                    "Please select the document you want to search:"
                )
                warn_msg = (
                    f"Ambiguous document reference '{ref_label}' matched multiple documents."
                )
            elif mc.get("missing_qualified_identifier"):
                missing_id = mc["missing_qualified_identifier"]
                answer_text = (
                    f"{INSUFFICIENT_CONTEXT_ANSWER} "
                    f"No matching content for {missing_id} was found in the selected document."
                )
                warn_msg = f"Requested identifier '{missing_id}' was not found in the selected document."
            elif mc.get("no_matching_content") and explicit_mc:
                constraint_desc = ", ".join(f"{k}={v}" for k, v in explicit_mc.items())
                answer_text = (
                    f"{INSUFFICIENT_CONTEXT_ANSWER} "
                    f"No matching indexed content was found for the requested constraint ({constraint_desc})."
                )
                warn_msg = f"No matching document chunks were retrieved for constraint: {constraint_desc}."
            else:
                answer_text = INSUFFICIENT_CONTEXT_ANSWER
                warn_msg = "No matching document chunks were retrieved for this question."
            return GenerationResponse(
                question=request.question,
                answer=answer_text,
                status="insufficient_context",
                context_sufficiency="insufficient",
                insufficient_context=True,
                warnings=[warn_msg],
                sources=[],
                disambiguation_candidates=disamb_candidates,
                pending_question=pending_q,
                retrieval_metadata=retrieval_meta,
                generation_metadata=default_gen_meta,
            )

        page_text_cache: Dict[str, Dict[int, str]] = {}
        citations: List[SourceCitation] = [
            _to_source_citation(
                idx,
                chunk,
                query=request.question,
                extractions_dir=self._settings.extractions_dir,
                page_text_cache=page_text_cache,
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

        semantic_scores = [
            chunk.similarity_score
            for chunk in chunks
            if retrieval_resp.search_mode == "semantic"
            or (chunk.retrieval_sources and "semantic" in chunk.retrieval_sources)
            or chunk.similarity_score != 0.0
        ]
        warnings: List[str] = []
        if confidence_threshold is not None:
            if retrieval_resp.search_mode == "keyword" or not semantic_scores:
                warnings.append(
                    "Confidence threshold applies to cosine similarity scores and was not enforced for keyword-only results."
                )
            else:
                top_score = max(semantic_scores)
                if top_score < confidence_threshold:
                    return GenerationResponse(
                        question=request.question,
                        answer=INSUFFICIENT_CONTEXT_ANSWER,
                        status="insufficient_context",
                        context_sufficiency="insufficient",
                        insufficient_context=True,
                        warnings=[
                            (
                                f"Top retrieval similarity score ({top_score:.4f}) is below "
                                f"the configured confidence threshold ({confidence_threshold:.4f})."
                            )
                        ],
                        sources=citations,
                        retrieval_metadata=retrieval_meta,
                        generation_metadata=default_gen_meta,
                    )

        doc_meta_map = self._collect_document_metadata_map(chunks)
        prompt_bundle = build_rag_prompt(
            request.question,
            chunks,
            conversation_history=conversation_history,
            document_metadata_by_id=doc_meta_map,
        )
        llm_response = await provider.generate(
            LLMGenerationRequest(
                system_prompt=prompt_bundle.system_prompt,
                user_prompt=prompt_bundle.user_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                timeout_seconds=timeout_seconds,
            )
        )

        valid_source_nums = {c.source_number for c in citations}
        context_sufficiency, final_status, insufficient = _finalize_generation_checks(
            llm_response.text,
            valid_source_numbers=valid_source_nums,
            finish_reason=llm_response.finish_reason,
            warnings=warnings,
        )
        if insufficient:
            return GenerationResponse(
                question=request.question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                status="insufficient_context",
                context_sufficiency="insufficient",
                insufficient_context=True,
                warnings=warnings,
                sources=[],
                retrieval_metadata=retrieval_meta,
                generation_metadata=GenerationMetadataSummary(
                    provider=llm_response.provider,
                    model=llm_response.model,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    finish_reason=llm_response.finish_reason,
                    usage=llm_response.usage,
                    context_sufficiency="insufficient",
                ),
            )

        return GenerationResponse(
            question=request.question,
            answer=llm_response.text,
            status=final_status,
            context_sufficiency=context_sufficiency,
            insufficient_context=insufficient,
            warnings=warnings,
            sources=citations,
            retrieval_metadata=retrieval_meta,
            generation_metadata=GenerationMetadataSummary(
                provider=llm_response.provider,
                model=llm_response.model,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                finish_reason=llm_response.finish_reason,
                usage=llm_response.usage,
                context_sufficiency=context_sufficiency,
            ),
        )

    async def generate_answer_stream(
        self,
        request: GenerationRequest,
        retrieval_query: Optional[str] = None,
        conversation_history: Optional[str] = None,
        owner_id: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Retrieve context, yield metadata, stream LLM chunks, and yield final GenerationResponse."""
        provider = self._provider_factory(self._settings, request.provider)

        temperature = (
            request.temperature
            if request.temperature is not None
            else self._settings.llm_temperature
        )
        max_output_tokens = self._resolve_max_output_tokens(
            request.question, request.max_output_tokens
        )
        timeout_seconds = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self._settings.llm_timeout_seconds
        )
        confidence_threshold = (
            request.confidence_threshold
            if request.confidence_threshold is not None
            else self._settings.retrieval_confidence_threshold
        )

        effective_retrieval_query = (
            retrieval_query.strip()
            if retrieval_query and retrieval_query.strip()
            else request.question
        )
        retrieval_req = RetrievalSearchRequest(
            query=effective_retrieval_query,
            search_mode=request.search_mode,
            top_k=request.top_k,
            min_score=request.min_score,
            filters=request.filters,
            deduplicate=request.deduplicate,
            rerank=request.rerank,
            select_context=request.select_context,
            max_context_tokens=request.max_context_tokens,
            max_context_chars=request.max_context_chars,
            preserve_document_order=bool(request.preserve_document_order),
        )
        if owner_id is not None:
            retrieval_resp = self._retrieval_service.search(
                retrieval_req,
                owner_id=owner_id,
            )
        else:
            retrieval_resp = self._retrieval_service.search(retrieval_req)
        chunks = retrieval_resp.results
        if not request.preserve_document_order and len(chunks) > 1:
            chunks = order_adjacent_chunks(chunks)

        retrieval_meta = RetrievalMetadataSummary(
            search_mode=retrieval_resp.search_mode,
            top_k=retrieval_resp.top_k,
            min_score=retrieval_resp.min_score,
            total_retrieved=retrieval_resp.total_results,
            deduplicated=retrieval_resp.deduplicated,
            reranked=retrieval_resp.reranked,
            context_selected=retrieval_resp.context_selected,
            duplicates_removed=retrieval_resp.duplicates_removed,
            total_tokens=retrieval_resp.total_tokens,
            confidence_threshold=confidence_threshold,
        )
        default_gen_meta = GenerationMetadataSummary(
            provider=provider.provider_name,
            model=provider.model_name,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            context_sufficiency="insufficient",
        )

        if not chunks:
            mc = retrieval_resp.metadata_constraints or {}
            explicit_mc = mc.get("explicit") or {}
            doc_res = mc.get("document_resolution") or {}
            disamb_candidates_stream: List[DocumentDisambiguationCandidate] = []
            pending_q_stream: Optional[str] = None
            if doc_res.get("status") == "ambiguous" and doc_res.get("candidates"):
                disamb_candidates_stream = [
                    DocumentDisambiguationCandidate(
                        document_id=str(c["document_id"]),
                        filename=str(c["filename"]),
                    )
                    for c in doc_res["candidates"]
                    if c.get("document_id") and c.get("filename")
                ]
                pending_q_stream = request.question
                ref_label = doc_res.get("requested_reference") or "your query"
                answer_text = (
                    f"Multiple documents match '{ref_label}'. "
                    "Please select the document you want to search:"
                )
                warn_msg = (
                    f"Ambiguous document reference '{ref_label}' matched multiple documents."
                )
            elif mc.get("missing_qualified_identifier"):
                missing_id = mc["missing_qualified_identifier"]
                answer_text = (
                    f"{INSUFFICIENT_CONTEXT_ANSWER} "
                    f"No matching content for {missing_id} was found in the selected document."
                )
                warn_msg = f"Requested identifier '{missing_id}' was not found in the selected document."
            elif mc.get("no_matching_content") and explicit_mc:
                constraint_desc = ", ".join(f"{k}={v}" for k, v in explicit_mc.items())
                answer_text = (
                    f"{INSUFFICIENT_CONTEXT_ANSWER} "
                    f"No matching indexed content was found for the requested constraint ({constraint_desc})."
                )
                warn_msg = f"No matching document chunks were retrieved for constraint: {constraint_desc}."
            else:
                answer_text = INSUFFICIENT_CONTEXT_ANSWER
                warn_msg = "No matching document chunks were retrieved for this question."
            yield {
                "type": "metadata",
                "sources": [],
                "retrieval_metadata": retrieval_meta,
                "provider": provider.provider_name,
                "model": provider.model_name,
            }
            yield {"type": "chunk", "delta": answer_text}
            yield {
                "type": "complete",
                "response": GenerationResponse(
                    question=request.question,
                    answer=answer_text,
                    status="insufficient_context",
                    context_sufficiency="insufficient",
                    insufficient_context=True,
                    warnings=[warn_msg],
                    sources=[],
                    disambiguation_candidates=disamb_candidates_stream,
                    pending_question=pending_q_stream,
                    retrieval_metadata=retrieval_meta,
                    generation_metadata=default_gen_meta,
                ),
            }
            return

        page_text_cache: Dict[str, Dict[int, str]] = {}
        citations: List[SourceCitation] = [
            _to_source_citation(
                idx,
                chunk,
                query=request.question,
                extractions_dir=self._settings.extractions_dir,
                page_text_cache=page_text_cache,
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

        semantic_scores = [
            chunk.similarity_score
            for chunk in chunks
            if retrieval_resp.search_mode == "semantic"
            or (chunk.retrieval_sources and "semantic" in chunk.retrieval_sources)
            or chunk.similarity_score != 0.0
        ]
        warnings: List[str] = []
        if confidence_threshold is not None:
            if retrieval_resp.search_mode == "keyword" or not semantic_scores:
                warnings.append(
                    "Confidence threshold applies to cosine similarity scores and was not enforced for keyword-only results."
                )
            else:
                top_score = max(semantic_scores)
                if top_score < confidence_threshold:
                    yield {
                        "type": "metadata",
                        "sources": citations,
                        "retrieval_metadata": retrieval_meta,
                        "provider": provider.provider_name,
                        "model": provider.model_name,
                    }
                    yield {"type": "chunk", "delta": INSUFFICIENT_CONTEXT_ANSWER}
                    yield {
                        "type": "complete",
                        "response": GenerationResponse(
                            question=request.question,
                            answer=INSUFFICIENT_CONTEXT_ANSWER,
                            status="insufficient_context",
                            context_sufficiency="insufficient",
                            insufficient_context=True,
                            warnings=[
                                (
                                    f"Top retrieval similarity score ({top_score:.4f}) is below "
                                    f"the configured confidence threshold ({confidence_threshold:.4f})."
                                )
                            ],
                            sources=citations,
                            retrieval_metadata=retrieval_meta,
                            generation_metadata=default_gen_meta,
                        ),
                    }
                    return

        yield {
            "type": "metadata",
            "provisional": True,
            "sources": citations,
            "retrieval_metadata": retrieval_meta,
            "provider": provider.provider_name,
            "model": provider.model_name,
        }

        doc_meta_map = self._collect_document_metadata_map(chunks)
        prompt_bundle = build_rag_prompt(
            request.question,
            chunks,
            conversation_history=conversation_history,
            document_metadata_by_id=doc_meta_map,
        )
        llm_req = LLMGenerationRequest(
            system_prompt=prompt_bundle.system_prompt,
            user_prompt=prompt_bundle.user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

        collected_parts: List[str] = []
        finish_reason: Optional[str] = None
        usage: Optional[Dict[str, Any]] = None
        async for chunk in provider.generate_stream(llm_req):
            if chunk.text:
                collected_parts.append(chunk.text)
                yield {"type": "chunk", "delta": chunk.text}
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.usage:
                usage = chunk.usage

        full_text = "".join(collected_parts).strip()
        valid_source_nums = {c.source_number for c in citations}
        context_sufficiency, final_status, insufficient = _finalize_generation_checks(
            full_text,
            valid_source_numbers=valid_source_nums,
            finish_reason=finish_reason,
            warnings=warnings,
        )

        yield {
            "type": "complete",
            "response": GenerationResponse(
                question=request.question,
                answer=INSUFFICIENT_CONTEXT_ANSWER if insufficient else full_text,
                status=final_status,
                context_sufficiency=context_sufficiency,
                insufficient_context=insufficient,
                warnings=warnings,
                sources=[] if insufficient else citations,
                retrieval_metadata=retrieval_meta,
                generation_metadata=GenerationMetadataSummary(
                    provider=provider.provider_name,
                    model=provider.model_name,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    finish_reason=finish_reason,
                    usage=usage,
                    context_sufficiency=context_sufficiency,
                ),
            ),
        }
