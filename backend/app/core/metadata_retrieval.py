"""Module 3: Metadata-aware scoring, reranking blending, and transparency helpers."""

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.query_understanding import QueryMetadataIntent, extract_qualified_identifiers
from app.schemas.retrieval import RetrievedChunk

_WORD_RE = re.compile(r"\b\d+(?:\.\d+)+(?:[a-zA-Z](?![A-Za-z0-9]))?|\w+")
_DOTTED_ID_RE = re.compile(r"\b(\d+\.\d+(?:\.\d+)?)\b")
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "by", "from", "what", "which", "who", "how", "why",
    "chapter", "section", "page", "explain", "define", "example", "code", "show",
}


def _meaningful_terms(text: str) -> set[str]:
    return {
        w.lower()
        for w in _WORD_RE.findall(text)
        if len(w) >= 2 and w.lower() not in _STOPWORDS
    }


def is_equation_definition(content: str, num: str) -> bool:
    """Return True if *num* appears as a standalone/display equation label rather than a prose back-ref."""
    if not content or not num:
        return False
    suffix_opt = "" if num[-1].isalpha() else "[a-z]?"
    # Standalone line "(10.13)" or end-of-equation punctuation "..., (10.15)" or ". (10.14)"
    if re.search(rf"(?:^|\n)\s*\({re.escape(num)}{suffix_opt}\)\s*[.,;:]?\s*(?:\n|$)", content):
        return True
    # Equation number right after comma/period at end of display math line, not preceded by "into/in/from/to/see/equation"
    for m in re.finditer(rf"(?<![\d.])\({re.escape(num)}{suffix_opt}\)", content):
        prefix = content[max(0, m.start() - 25) : m.start()].lower()
        if not re.search(r"\b(?:into|in|from|using|according\s+to|solving|see|equation|eq\.?)\s*$", prefix):
            after = content[m.end() : m.end() + 4]
            if not after or after[0] in ("\n", "\r"):
                return True
    return False


def is_method_block(content: str, num: str, qualifier: str = "method") -> bool:
    """Return True if *content* contains the actual algorithm/method block for *num*."""
    if not content or not num:
        return False
    kw = "algorithm" if qualifier == "algorithm" else "method"
    if re.search(rf"\b{kw}\s+{re.escape(num)}\s*:", content, re.IGNORECASE):
        return True
    has_method = bool(re.search(rf"\b{kw}\s+{re.escape(num)}(?!\d)", content, re.IGNORECASE))
    has_pseudocode = bool(
        re.search(r"\b(?:Data|Result|Input|Output)\s*:", content)
        or re.search(r"\buntil\s+convergence\b", content, re.IGNORECASE)
    )
    return has_method and has_pseudocode


def compute_metadata_alignment(
    chunk: RetrievedChunk,
    query: str,
    intent: QueryMetadataIntent,
) -> Tuple[float, Dict[str, Any]]:
    """Compute explainable metadata alignment score in [0.0, 1.0] and matched signals."""
    meta = chunk.source_metadata or {}
    score = 0.0
    signals: List[str] = []

    chunk_ch = meta.get("chapter")
    chunk_ch_num = meta.get("chapter_number")
    chunk_sec = meta.get("section")
    chunk_sec_num = meta.get("section_number")
    chunk_sub = meta.get("subsection")
    chunk_sub_num = meta.get("subsection_number")
    chunk_ct = meta.get("content_type")
    chunk_st = meta.get("structure_type")
    heading_path = meta.get("heading_path")
    chunk_page = meta.get("page_number")
    chunk_pages = meta.get("page_numbers") or []

    # 1. Explicit chapter / section / subsection / page matches
    if intent.explicit_chapter_number is not None and str(chunk_ch_num or "") == str(
        intent.explicit_chapter_number
    ):
        score += 0.35
        signals.append("chapter_number_match")
    elif intent.explicit_chapter and chunk_ch and intent.explicit_chapter.lower() in str(chunk_ch).lower():
        score += 0.35
        signals.append("chapter_match")

    if intent.explicit_subsection_number is not None and str(chunk_sub_num or "") == str(
        intent.explicit_subsection_number
    ):
        score += 0.35
        signals.append("subsection_number_match")
    elif intent.explicit_section_number is not None and str(chunk_sec_num or "") == str(
        intent.explicit_section_number
    ):
        score += 0.35
        signals.append("section_number_match")
    elif intent.explicit_section and chunk_sec and intent.explicit_section.lower() in str(chunk_sec).lower():
        score += 0.35
        signals.append("section_match")

    if intent.explicit_page_number is not None:
        if chunk_page == intent.explicit_page_number or intent.explicit_page_number in chunk_pages:
            score += 0.25
            signals.append("page_match")

    # 2. Heading-path lexical overlap with query
    if heading_path:
        q_terms = _meaningful_terms(query)
        h_terms = _meaningful_terms(str(heading_path))
        if q_terms and h_terms:
            overlap = len(q_terms & h_terms) / len(q_terms)
            if overlap > 0.0:
                score += min(0.20, 0.20 * overlap)
                signals.append("heading_path_overlap")

    # 3. Content-type alignment (explicit filter > inferred intent)
    if intent.explicit_semantic_content_type and chunk_ct == intent.explicit_semantic_content_type:
        score += 0.20
        signals.append("explicit_content_type_match")
    elif chunk_ct and chunk_ct in intent.inferred_content_types:
        idx = intent.inferred_content_types.index(chunk_ct)
        score += 0.15 if idx == 0 else 0.08
        signals.append(f"inferred_content_type:{chunk_ct}")

    # 4. Structure-type alignment
    if intent.explicit_structure_type and chunk_st == intent.explicit_structure_type:
        score += 0.15
        signals.append("explicit_structure_type_match")
    elif chunk_st and chunk_st in intent.inferred_structure_types:
        score += 0.10
        signals.append(f"inferred_structure_type:{chunk_st}")

    # 5. Qualified exact dotted-identifier match (e.g., Method 10.3 vs Equation (10.3), 10.16a/b/c)
    q_qualified = [
        (qual, num)
        for qual, num in extract_qualified_identifiers(query or "")
        if num != str(intent.explicit_section_number or "")
        and num != str(intent.explicit_subsection_number or "")
        and qual not in ("section", "subsection")
    ]
    matched_dotted: List[str] = []
    id_weight_sum = 0.0
    if q_qualified and chunk.content:
        for qual, num in q_qualified:
            if qual in ("method", "algorithm"):
                if is_method_block(chunk.content, num, qualifier=qual):
                    matched_dotted.append(f"{qual}:{num}:block")
                    id_weight_sum += 1.25
                elif re.search(rf"\b{qual}\s+{re.escape(num)}(?!\d)", chunk.content, re.IGNORECASE):
                    matched_dotted.append(f"{qual}:{num}")
                    id_weight_sum += 0.65
            elif qual == "figure":
                if re.search(rf"\b(?:figure|fig\.?)\s+{re.escape(num)}(?!\d)", chunk.content, re.IGNORECASE):
                    matched_dotted.append(f"{qual}:{num}")
                    id_weight_sum += 1.0
            elif qual == "table":
                if re.search(rf"\b(?:table|tbl\.?)\s+{re.escape(num)}(?!\d)", chunk.content, re.IGNORECASE):
                    matched_dotted.append(f"{qual}:{num}")
                    id_weight_sum += 1.0
            else:
                if is_equation_definition(chunk.content, num):
                    matched_dotted.append(f"{qual or 'eq'}:{num}:def")
                    id_weight_sum += 1.15
                else:
                    suffix_opt = "" if num[-1].isalpha() else "(?:[a-z])?"
                    end_bound = r"(?![\da-z])" if num[-1].isalpha() else r"(?!\d)"
                    if re.search(rf"(?<![\d.]){re.escape(num)}{suffix_opt}{end_bound}", chunk.content, re.IGNORECASE):
                        matched_dotted.append(f"{qual}:{num}" if qual else num)
                        id_weight_sum += 0.35
        if matched_dotted:
            ratio = min(1.2, id_weight_sum / len(q_qualified))
            score += 0.40 * ratio
            signals.append(f"exact_identifier_match:{','.join(matched_dotted)}")

    bounded = round(min(1.0, score), 4)
    matched_info = {
        k: v
        for k, v in {
            "chapter": chunk_ch,
            "section": chunk_sec,
            "subsection": chunk_sub,
            "heading_path": heading_path,
            "content_type": chunk_ct,
            "structure_type": chunk_st,
            "page_number": chunk_page,
            "signals": signals or None,
        }.items()
        if v is not None
    }
    return bounded, matched_info


def apply_metadata_reranking(
    chunks: Sequence[RetrievedChunk],
    query: str,
    intent: QueryMetadataIntent,
    max_bonus: float = 0.10,
) -> List[RetrievedChunk]:
    """Apply controlled metadata bonus without promoting irrelevant candidates."""
    if not chunks:
        return []

    scored: List[Tuple[float, RetrievedChunk]] = []
    for rank_idx, chunk in enumerate(chunks):
        meta_score, matched_info = compute_metadata_alignment(chunk, query, intent)
        base_signal = (
            chunk.rerank_score
            if chunk.rerank_score is not None
            else (chunk.rrf_score if chunk.rrf_score is not None else chunk.similarity_score)
        )
        # Preserve original rank stability when metadata score is 0; add small bounded bonus,
        # plus a stronger boost when the chunk contains an explicit dotted identifier (e.g. 10.13, 10.3).
        has_id_match = any(
            s.startswith("exact_identifier_match:")
            for s in (matched_info.get("signals") or [])
        )
        id_bonus = 2.5 * meta_score if (has_id_match and chunk.rerank_score is not None) else 0.0
        combined = float(base_signal) + (max_bonus * meta_score) + id_bonus - (rank_idx * 1e-6)
        updated = chunk.model_copy(
            update={
                "metadata_score": meta_score,
                "matched_metadata": matched_info,
            }
        )
        scored.append((combined, updated))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored]


_BOILERPLATE_SLICE_LINE_RE = re.compile(
    r"^(?:\d{1,4}|©.*|https?://\S+|online\s+draft\b.*|.*\bversion\s+\d+(?:\.\d+)*\b.*)$",
    re.IGNORECASE,
)
_MEANINGFUL_SHORT_RE = re.compile(r"(?:>>>|def\s+\w+|class\s+\w+|=|:=|\b(?:is|means|refers\s+to)\b)")


def _is_substantive_page_slice(
    sliced_body: str,
    meta: Dict[str, Any],
    repeated_lines: Optional[set[str]] = None,
) -> bool:
    """Return True if a multi-page slice contains meaningful content beyond headers/copyright/stubs."""
    chapter_txt = str(meta.get("chapter") or "").lower()
    section_txt = str(meta.get("section") or "").lower()
    meaningful_lines: List[str] = []
    for raw_ln in sliced_body.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        low = ln.lower()
        if _BOILERPLATE_SLICE_LINE_RE.match(ln):
            continue
        if repeated_lines and " ".join(low.split()) in repeated_lines:
            continue
        if chapter_txt and low in chapter_txt and len(ln) <= len(chapter_txt) + 12:
            continue
        if section_txt and low == section_txt:
            continue
        meaningful_lines.append(ln)

    if not meaningful_lines:
        return False
    joined = " ".join(meaningful_lines)
    non_ws = len("".join(joined.split()))
    if non_ws >= 30:
        return True
    # Preserve legitimate short code, formulas, or definitions
    return bool(_MEANINGFUL_SHORT_RE.search(joined)) and non_ws >= 6


def slice_chunk_to_exact_page(
    chunk: RetrievedChunk,
    target_page: int,
    page_text: str,
    repeated_lines: Optional[set[str]] = None,
) -> Optional[RetrievedChunk]:
    """Restrict a multi-page chunk to text attributable to target_page, or exclude if unslicable/stub."""
    meta = chunk.source_metadata or {}
    pages = meta.get("page_numbers") or []
    if len(pages) <= 1 and (meta.get("page_number") == target_page or target_page in pages):
        return chunk
    if not page_text or not page_text.strip():
        return None

    norm_page = " ".join(page_text.lower().split())
    raw = chunk.content
    prefix = ""
    body = raw
    if raw.startswith("[") and "]\n" in raw:
        idx = raw.index("]\n")
        prefix = raw[: idx + 2]
        body = raw[idx + 2 :]

    kept_lines: List[str] = []
    for para in body.split("\n\n"):
        para_clean = para.strip()
        if not para_clean:
            continue
        norm_para = " ".join(para_clean.lower().split())
        if (len(norm_para) >= 12 or (_MEANINGFUL_SHORT_RE.search(para_clean) and len(norm_para) >= 6)) and norm_para in norm_page:
            kept_lines.append(para_clean)
            continue
        matched_sub: List[str] = []
        for ln in para_clean.splitlines():
            ln_clean = ln.strip()
            norm_ln = " ".join(ln_clean.lower().split())
            if (len(norm_ln) >= 10 or (_MEANINGFUL_SHORT_RE.search(ln_clean) and len(norm_ln) >= 6)) and norm_ln in norm_page:
                matched_sub.append(ln_clean)
            elif len(norm_ln) >= 25:
                for sent in re.split(r"(?<=[.!?])\s+", ln_clean):
                    ns = " ".join(sent.lower().split())
                    if len(ns) >= 12 and ns in norm_page:
                        matched_sub.append(sent.strip())
        if matched_sub:
            kept_lines.append("\n".join(matched_sub))

    if not kept_lines:
        return None

    sliced_body = "\n\n".join(kept_lines)
    if not _is_substantive_page_slice(sliced_body, meta, repeated_lines=repeated_lines):
        return None

    matched_meta = dict(chunk.matched_metadata or {})
    matched_meta["page_sliced_to"] = target_page
    return chunk.model_copy(
        update={
            "content": f"{prefix}{sliced_body}",
            "matched_metadata": matched_meta,
        }
    )
