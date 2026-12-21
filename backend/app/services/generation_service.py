"""Context-grounded RAG answer generation service with hallucination controls."""

import re
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional

from app.core.config import Settings
from app.llm.base import BaseLLMProvider, LLMGenerationRequest
from app.llm.factory import create_llm_provider
from app.prompts.rag_prompts import INSUFFICIENT_CONTEXT_ANSWER, build_rag_prompt
from app.schemas.generation import (
    GenerationMetadataSummary,
    GenerationRequest,
    GenerationResponse,
    RetrievalMetadataSummary,
    SourceCitation,
)
from app.schemas.retrieval import RetrievalSearchRequest, RetrievedChunk
from app.services.retrieval_service import RetrievalService

ProviderFactory = Callable[[Settings, Optional[str]], BaseLLMProvider]


def _build_content_preview(content: str, max_chars: int = 240) -> str:
    collapsed = " ".join(content.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _to_source_citation(
    source_number: int, chunk: RetrievedChunk
) -> SourceCitation:
    return SourceCitation(
        source_number=source_number,
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        chunk_index=chunk.chunk_index,
        similarity_score=chunk.similarity_score,
        rerank_score=chunk.rerank_score,
        content_type=chunk.content_type,
        source_metadata=dict(chunk.source_metadata),
        content_preview=_build_content_preview(chunk.content),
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

    return "sufficient", sorted(invalid_cites)


class GenerationService:
    """Orchestrates Modules 7 & 8 retrieval with provider-independent LLM generation."""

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
        max_output_tokens = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else self._settings.llm_max_output_tokens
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
            return GenerationResponse(
                question=request.question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                status="insufficient_context",
                context_sufficiency="insufficient",
                insufficient_context=True,
                warnings=[
                    "No matching document chunks were retrieved for this question."
                ],
                sources=[],
                retrieval_metadata=retrieval_meta,
                generation_metadata=default_gen_meta,
            )

        citations: List[SourceCitation] = [
            _to_source_citation(idx, chunk)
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

        prompt_bundle = build_rag_prompt(
            request.question,
            chunks,
            conversation_history=conversation_history,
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
        context_sufficiency, invalid_cites = _classify_context_sufficiency(
            llm_response.text,
            valid_source_numbers=valid_source_nums,
        )
        if invalid_cites:
            warnings.append(
                f"Answer referenced non-existent source numbers: {invalid_cites}."
            )
        insufficient = context_sufficiency == "insufficient"
        if insufficient:
            warnings.append(
                "The LLM indicated that the retrieved context does not contain sufficient information."
            )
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
        elif context_sufficiency == "partial":
            warnings.append(
                "The retrieved context only partially answered the question; missing details were not inferred."
            )

        return GenerationResponse(
            question=request.question,
            answer=llm_response.text,
            status="completed",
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
        max_output_tokens = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else self._settings.llm_max_output_tokens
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
            yield {
                "type": "metadata",
                "sources": [],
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
                        "No matching document chunks were retrieved for this question."
                    ],
                    sources=[],
                    retrieval_metadata=retrieval_meta,
                    generation_metadata=default_gen_meta,
                ),
            }
            return

        citations: List[SourceCitation] = [
            _to_source_citation(idx, chunk)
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
            "sources": citations,
            "retrieval_metadata": retrieval_meta,
            "provider": provider.provider_name,
            "model": provider.model_name,
        }

        prompt_bundle = build_rag_prompt(
            request.question,
            chunks,
            conversation_history=conversation_history,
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
        context_sufficiency, invalid_cites = _classify_context_sufficiency(
            full_text,
            valid_source_numbers=valid_source_nums,
        )
        if invalid_cites:
            warnings.append(
                f"Answer referenced non-existent source numbers: {invalid_cites}."
            )
        insufficient = context_sufficiency == "insufficient"
        if insufficient:
            warnings.append(
                "The LLM indicated that the retrieved context does not contain sufficient information."
            )
        elif context_sufficiency == "partial":
            warnings.append(
                "The retrieved context only partially answered the question; missing details were not inferred."
            )

        yield {
            "type": "complete",
            "response": GenerationResponse(
                question=request.question,
                answer=INSUFFICIENT_CONTEXT_ANSWER if insufficient else full_text,
                status="insufficient_context" if insufficient else "completed",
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
