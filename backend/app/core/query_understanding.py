"""Module 3: Query understanding layer for metadata-aware retrieval."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from app.schemas.document import DocumentMetadata
from app.schemas.retrieval import RetrievalFilters

_WORD_NUMBERS: Dict[str, str] = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20",
}
_CHAPTER_REF_RE = re.compile(
    r"\b(?:chapter|ch\.?)\s+(\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    re.IGNORECASE,
)
_SUBSECTION_REF_RE = re.compile(
    r"\b(?:subsection|subsec\.?)?\s*(\d+\.\d+\.\d+)\b", re.IGNORECASE
)
_SECTION_REF_RE = re.compile(
    r"\b(?:section|sec\.?)?\s*(\d+\.\d+)\b", re.IGNORECASE
)
_EXPLICIT_SUBSECTION_REF_RE = re.compile(
    r"\b(?:subsection|subsec\.?|section|sec\.?|§)\s*(\d+\.\d+\.\d+)\b", re.IGNORECASE
)
_EXPLICIT_SECTION_REF_RE = re.compile(
    r"\b(?:section|sec\.?|§)\s*(\d+\.\d+)\b", re.IGNORECASE
)
_NON_SECTION_NUMBER_PREFIX_RE = re.compile(
    r"(?:\b(?:method|algorithm|alg\.?|equation|equations|eq\.?|eqs\.?|figure|fig\.?|table|tbl\.?|"
    r"theorem|lemma|proposition|corollary|definition|example|exercise|problem|listing|box|step|"
    r"python|version|v)\s*[([]?\s*$|[([]\s*$)",
    re.IGNORECASE,
)
_PAGE_REF_RE = re.compile(
    r"\b(?:on\s+page|page|pg\.?|p\.)\s*(\d{1,4})\b", re.IGNORECASE
)

_DEFINITION_PATTERNS = re.compile(
    r"\b(?:define|definition\s+of|what\s+is\s+(?:a|an|the)?|what\s+does\s+.+?\s+mean|meaning\s+of)\b",
    re.IGNORECASE,
)
_CODE_PATTERNS = re.compile(
    r"\b(?:code\s+example|python\s+code|code\s+snippet|snippet|implementation|syntax|how\s+to\s+(?:write|code|implement)|example\s+code)\b",
    re.IGNORECASE,
)
_EXAMPLE_PATTERNS = re.compile(
    r"\b(?:example\s+of|give\s+(?:me\s+)?an\s+example|show\s+an\s+example|for\s+example|illustrate)\b",
    re.IGNORECASE,
)
_EXERCISE_PATTERNS = re.compile(
    r"\b(?:exercise|exercises|practice\s+problem|homework|quiz)\b",
    re.IGNORECASE,
)
_TABLE_PATTERNS = re.compile(
    r"\b(?:table\s+of|in\s+a\s+table|tabular|comparison\s+table|summary\s+table)\b",
    re.IGNORECASE,
)
_EXPLANATION_PATTERNS = re.compile(
    r"\b(?:explain|how\s+does|how\s+do|why\s+does|why\s+do|difference\s+between|describe)\b",
    re.IGNORECASE,
)
_FILENAME_REF_RE = re.compile(
    r"\b([A-Za-z0-9_\-]+\.(?:pdf|docx|pptx|txt|csv|xlsx|xls))\b",
    re.IGNORECASE,
)
_DOC_PHRASE_RE = re.compile(
    r"\b(?:(?:in|of|from|on|about|using)\s+)?(?:the\s+)?"
    r"([A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){0,2}?)\s+"
    r"(?:book|document|manual|guide|paper|file)\b",
    re.IGNORECASE,
)
_DOC_ALIASES: Dict[str, List[str]] = {
    "python": ["py", "python", "think python"],
    "py": ["py", "python"],
    "ml": ["ml", "machine learning"],
    "machine learning": ["ml", "machine learning"],
}
_GENERIC_DOC_WORDS = {
    "the", "a", "an", "this", "that", "my", "your", "our", "same", "uploaded",
    "in", "of", "from", "on", "about", "using", "for", "with", "to", "by", "at",
    "use", "consult", "check", "search", "see", "open", "refer", "only",
    "explain", "summarize", "describe", "show", "list", "read", "compare", "find",
}


@dataclass
class QueryMetadataIntent:
    """Structured query intent separating explicit constraints from soft inferred preferences."""

    raw_query: str
    explicit_chapter_number: Optional[str] = None
    explicit_section_number: Optional[str] = None
    explicit_subsection_number: Optional[str] = None
    explicit_page_number: Optional[int] = None
    explicit_chapter: Optional[str] = None
    explicit_section: Optional[str] = None
    explicit_subsection: Optional[str] = None
    explicit_semantic_content_type: Optional[str] = None
    explicit_structure_type: Optional[str] = None
    inferred_content_types: List[str] = field(default_factory=list)
    inferred_structure_types: List[str] = field(default_factory=list)
    constraint_sources: Dict[str, str] = field(default_factory=dict)

    @property
    def has_parsed_hard_constraints(self) -> bool:
        return any(
            v is not None
            for v in (
                self.explicit_chapter_number,
                self.explicit_section_number,
                self.explicit_subsection_number,
                self.explicit_page_number,
            )
        )

    def to_transparency_dict(self) -> Dict[str, Any]:
        return {
            "explicit": {
                k: v
                for k, v in {
                    "chapter_number": self.explicit_chapter_number,
                    "chapter": self.explicit_chapter,
                    "section_number": self.explicit_section_number,
                    "section": self.explicit_section,
                    "subsection_number": self.explicit_subsection_number,
                    "subsection": self.explicit_subsection,
                    "page_number": self.explicit_page_number,
                    "semantic_content_type": self.explicit_semantic_content_type,
                    "structure_type": self.explicit_structure_type,
                }.items()
                if v is not None
            },
            "inferred": {
                "content_types": list(self.inferred_content_types),
                "structure_types": list(self.inferred_structure_types),
            },
            "constraint_sources": dict(self.constraint_sources),
        }


def _find_structural_ref(
    query: str,
    explicit_re: re.Pattern[str],
    bare_re: re.Pattern[str],
) -> Optional[str]:
    """Match explicit section/subsection refs, or bare X.Y only when not an equation/method/figure ref."""
    m_exp = explicit_re.search(query)
    if m_exp:
        return m_exp.group(1)
    for m in bare_re.finditer(query):
        prefix = query[: m.start(1)]
        if _NON_SECTION_NUMBER_PREFIX_RE.search(prefix):
            continue
        return m.group(1)
    return None


def parse_query_intent(
    query: str,
    explicit_filters: Optional[RetrievalFilters] = None,
) -> QueryMetadataIntent:
    """Extract explicit structural constraints and soft semantic intent from query + filters."""
    intent = QueryMetadataIntent(raw_query=query)

    # 1. User-supplied explicit filters take highest precedence
    if explicit_filters is not None:
        if explicit_filters.chapter is not None:
            intent.explicit_chapter = explicit_filters.chapter
            intent.constraint_sources["chapter"] = "explicit_filter"
        if explicit_filters.chapter_number is not None:
            intent.explicit_chapter_number = explicit_filters.chapter_number
            intent.constraint_sources["chapter_number"] = "explicit_filter"
        if explicit_filters.section is not None:
            intent.explicit_section = explicit_filters.section
            intent.constraint_sources["section"] = "explicit_filter"
        if explicit_filters.section_number is not None:
            intent.explicit_section_number = explicit_filters.section_number
            intent.constraint_sources["section_number"] = "explicit_filter"
        if explicit_filters.subsection is not None:
            intent.explicit_subsection = explicit_filters.subsection
            intent.constraint_sources["subsection"] = "explicit_filter"
        if explicit_filters.subsection_number is not None:
            intent.explicit_subsection_number = explicit_filters.subsection_number
            intent.constraint_sources["subsection_number"] = "explicit_filter"
        if explicit_filters.page_number is not None:
            intent.explicit_page_number = explicit_filters.page_number
            intent.constraint_sources["page_number"] = "explicit_filter"
        if explicit_filters.semantic_content_type is not None:
            intent.explicit_semantic_content_type = explicit_filters.semantic_content_type
            intent.constraint_sources["semantic_content_type"] = "explicit_filter"
        if explicit_filters.structure_type is not None:
            intent.explicit_structure_type = explicit_filters.structure_type
            intent.constraint_sources["structure_type"] = "explicit_filter"

    # 2. Explicit structural references parsed from query text
    if intent.explicit_chapter_number is None and intent.explicit_chapter is None:
        m_ch = _CHAPTER_REF_RE.search(query)
        if m_ch:
            raw_ch = m_ch.group(1).lower()
            intent.explicit_chapter_number = _WORD_NUMBERS.get(raw_ch, m_ch.group(1))
            intent.constraint_sources["chapter_number"] = "explicit_query"

    if intent.explicit_subsection_number is None and intent.explicit_subsection is None:
        sub_num = _find_structural_ref(query, _EXPLICIT_SUBSECTION_REF_RE, _SUBSECTION_REF_RE)
        if sub_num:
            intent.explicit_subsection_number = sub_num
            intent.constraint_sources["subsection_number"] = "explicit_query"

    if intent.explicit_section_number is None and intent.explicit_section is None:
        sec_num = _find_structural_ref(query, _EXPLICIT_SECTION_REF_RE, _SECTION_REF_RE)
        if sec_num:
            # Avoid colliding with subsection prefix if subsection already matched
            if not (
                intent.explicit_subsection_number
                and intent.explicit_subsection_number.startswith(f"{sec_num}.")
            ):
                intent.explicit_section_number = sec_num
                intent.constraint_sources["section_number"] = "explicit_query"

    if intent.explicit_page_number is None:
        m_pg = _PAGE_REF_RE.search(query)
        if m_pg:
            pg = int(m_pg.group(1))
            if pg >= 1:
                intent.explicit_page_number = pg
                intent.constraint_sources["page_number"] = "explicit_query"

    # 3. Soft inferred content-type / structure-type intent (never hard filters)
    if _DEFINITION_PATTERNS.search(query):
        intent.inferred_content_types.extend(["definition", "explanation"])
        intent.constraint_sources.setdefault("content_type", "inferred")
    if _CODE_PATTERNS.search(query):
        intent.inferred_content_types.extend(["code_example", "example"])
        intent.inferred_structure_types.append("code_block")
        intent.constraint_sources.setdefault("content_type", "inferred")
    if _EXAMPLE_PATTERNS.search(query):
        intent.inferred_content_types.extend(["example", "code_example"])
        intent.constraint_sources.setdefault("content_type", "inferred")
    if _EXERCISE_PATTERNS.search(query):
        intent.inferred_content_types.append("exercise")
        intent.constraint_sources.setdefault("content_type", "inferred")
    if _TABLE_PATTERNS.search(query):
        intent.inferred_content_types.append("table")
        intent.inferred_structure_types.append("table")
        intent.constraint_sources.setdefault("structure_type", "inferred")
    if _EXPLANATION_PATTERNS.search(query) and not intent.inferred_content_types:
        intent.inferred_content_types.extend(["explanation", "definition"])
        intent.constraint_sources.setdefault("content_type", "inferred")

    # Preserve order, deduplicate
    intent.inferred_content_types = list(dict.fromkeys(intent.inferred_content_types))
    intent.inferred_structure_types = list(dict.fromkeys(intent.inferred_structure_types))
    return intent


@dataclass(frozen=True)
class DocumentResolutionResult:
    """Outcome of resolving an explicit natural-language document reference."""

    requested_reference: Optional[str] = None
    status: str = "none"  # "none" | "resolved" | "ambiguous" | "unmatched"
    document_id: Optional[str] = None
    matched_filename: Optional[str] = None
    candidate_ids: List[str] = field(default_factory=list)


def extract_document_reference(query: str) -> Optional[str]:
    """Extract an explicit filename or '<name> book/document/...' reference, if any."""
    m_file = _FILENAME_REF_RE.search(query)
    if m_file:
        return m_file.group(1).strip()

    for m in _DOC_PHRASE_RE.finditer(query):
        phrase = " ".join(m.group(1).strip().split())
        tokens = phrase.split()
        # If an article or preposition appears inside the captured span (e.g. "Use the Python"),
        # keep only the noun phrase after the last determiner/preposition.
        last_marker = -1
        for idx, tok in enumerate(tokens):
            if tok.lower() in {"the", "a", "an", "in", "of", "from", "on", "about", "using", "to"}:
                last_marker = idx
        if last_marker >= 0 and last_marker + 1 < len(tokens):
            tokens = tokens[last_marker + 1 :]
        words = [w for w in tokens if w.lower() not in _GENERIC_DOC_WORDS]
        if words:
            return " ".join(words)
    return None


def resolve_document_reference(
    query: str,
    documents: Sequence[DocumentMetadata],
    owner_id: Optional[str] = None,
    title_by_doc_id: Optional[Dict[str, str]] = None,
) -> DocumentResolutionResult:
    """Resolve an explicit document reference strictly against owner-scoped documents."""
    ref = extract_document_reference(query)
    if not ref:
        return DocumentResolutionResult(status="none")

    ref_low = ref.lower()
    owned_docs = [
        d
        for d in documents
        if owner_id is None or d.owner_id is None or d.owner_id == owner_id
    ]
    indexed_docs = [d for d in owned_docs if d.processing_status == "indexed"]
    pool = indexed_docs or owned_docs

    exact_file_matches: List[DocumentMetadata] = []
    alias_matches: List[DocumentMetadata] = []
    search_terms = _DOC_ALIASES.get(ref_low, [ref_low])

    for doc in pool:
        fname_low = doc.original_filename.lower()
        stem_low = fname_low.rsplit(".", 1)[0].replace("_", " ").replace("-", " ")
        title_low = (title_by_doc_id or {}).get(doc.document_id, "").lower()

        if fname_low == ref_low or stem_low == ref_low or (title_low and title_low == ref_low):
            exact_file_matches.append(doc)
            continue

        haystack = f"{stem_low} {title_low}".strip()
        if any(
            re.search(rf"\b{re.escape(term)}\b", haystack)
            for term in search_terms
        ):
            alias_matches.append(doc)

    matches = exact_file_matches or alias_matches
    if not matches:
        return DocumentResolutionResult(
            requested_reference=ref,
            status="unmatched",
        )

    if len(matches) == 1:
        chosen = matches[0]
        return DocumentResolutionResult(
            requested_reference=ref,
            status="resolved",
            document_id=chosen.document_id,
            matched_filename=chosen.original_filename,
            candidate_ids=[chosen.document_id],
        )

    distinct_files = {(d.original_filename.lower(), d.file_size) for d in matches}
    if len(distinct_files) == 1:
        chosen = max(matches, key=lambda d: d.upload_timestamp)
        return DocumentResolutionResult(
            requested_reference=ref,
            status="resolved",
            document_id=chosen.document_id,
            matched_filename=chosen.original_filename,
            candidate_ids=[d.document_id for d in matches],
        )

    return DocumentResolutionResult(
        requested_reference=ref,
        status="ambiguous",
        candidate_ids=[d.document_id for d in matches],
    )


_COMPOUND_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "do", "does", "did", "how", "what", "why", "when",
    "which", "work", "works", "differ", "between", "compare", "explain", "describe",
}

_COMPOUND_TEMPLATES = [
    re.compile(
        r"^\s*how\s+(?:do|does)\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)\s+work\s*\??\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:what\s+(?:is|are)\s+the\s+differences?\s+between|compare)\s+(.+?)\s+(?:and|vs\.?|versus|with|to)\s+(.+?)\s*\??\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:explain|describe|summarize|what\s+are|what\s+is)\s+(.+?)\s+(?:and|vs\.?|versus|as\s+well\s+as)\s+(.+?)\s*\??\s*$",
        re.IGNORECASE,
    ),
]


def _is_substantive_clause(clause: str) -> bool:
    tokens = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9\-_]+", clause)
        if t.lower() not in _COMPOUND_STOPWORDS and len(t) >= 2
    ]
    return len(tokens) >= 1 and len(clause.strip()) >= 4


_DOTTED_ID_RE_LOCAL = re.compile(r"\b\d+\.\d+(?:\.\d+)?\b")
_QUALIFIED_ID_SCAN_RE = re.compile(
    r"(?:\b(?P<qual>methods?|algorithms?|alg\.?|equations?|eqs?\.?|figures?|figs?\.?|"
    r"tables?|tbls?\.?|sections?|secs?\.?|subsections?|subsecs?\.?)\s*)?"
    r"[([]?(?P<num>\d+\.\d+(?:\.\d+)?)(?P<part>[a-z])?[)\]]?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[.?!]\s+")


def _canonical_qualifier(raw_qual: Optional[str]) -> Optional[str]:
    if not raw_qual:
        return None
    q = raw_qual.lower().rstrip(".")
    if q.startswith("method"):
        return "method"
    if q.startswith(("algorithm", "alg")):
        return "algorithm"
    if q.startswith(("equation", "eq")):
        return "equation"
    if q.startswith(("figure", "fig")):
        return "figure"
    if q.startswith(("table", "tbl")):
        return "table"
    if q.startswith(("subsection", "subsec")):
        return "subsection"
    if q.startswith(("section", "sec")):
        return "section"
    return q


def extract_qualified_identifiers(query: str) -> List[tuple[Optional[str], str]]:
    """Extract (canonical_qualifier, dotted_number) pairs in appearance order.

    Propagates plural qualifiers such as 'Equations (10.13), (10.14), (10.15)'
    to subsequent parenthesized items in the same list.
    """
    if not query:
        return []
    results: List[tuple[Optional[str], str]] = []
    seen: set[tuple[Optional[str], str]] = set()
    active_list_qual: Optional[str] = None
    last_end = 0

    for m in _QUALIFIED_ID_SCAN_RE.finditer(query):
        num = m.group("num")
        part = (m.group("part") or "").lower()
        raw_qual = m.group("qual")
        qual = _canonical_qualifier(raw_qual)
        between = query[last_end : m.start()]
        if qual is not None:
            active_list_qual = qual if (raw_qual and raw_qual.lower().endswith("s")) else None
        elif active_list_qual is not None and re.match(r"^[\s,()\[\]and]+$", between, re.IGNORECASE):
            qual = active_list_qual
        else:
            active_list_qual = None
        last_end = m.end()

        full_num = f"{num}{part}" if part and qual in ("equation", None) else num
        key = (qual, full_num)
        if key not in seen:
            seen.add(key)
            results.append(key)

    return results


def _normalize_compound_clauses(clauses: List[str]) -> List[str]:
    """Propagate shared topic suffixes and resolve simple 'its/their' back-references."""
    if len(clauses) < 2:
        return clauses

    first = clauses[0]
    last = clauses[-1]

    # Resolve "what are its main types" -> "main types of <first>"
    out = list(clauses)
    for idx in range(1, len(out)):
        m_pron = re.match(
            r"^(?:what\s+(?:is|are)\s+)?(?:its|their)\s+(.+)$",
            out[idx],
            re.IGNORECASE,
        )
        if m_pron:
            out[idx] = f"{m_pron.group(1).strip()} of {first}"

    # Propagate "Equation" prefix for lists like "Equations (10.13), (10.15), and (10.16)..."
    if re.match(r"^equations?\b", first, re.IGNORECASE):
        for idx in range(1, len(out)):
            if re.match(r"^\(?\d+\.\d+", out[idx]):
                out[idx] = f"Equation {out[idx]}"

    # Propagate shared trailing " of/for/in <topic>" from last clause to earlier short clauses,
    # unless the clause already has an explicit numbered reference (e.g. Equation 10.13).
    m_suf = re.search(r"\s+((?:of|for|in)\s+(.+))$", out[-1], re.IGNORECASE)
    if m_suf:
        shared_suffix = m_suf.group(1).strip()
        topic_tail = m_suf.group(2).strip().lower()
        for idx in range(len(out) - 1):
            low_clause = out[idx].lower()
            if (
                not re.search(r"\b(?:of|for|in)\b", out[idx], re.IGNORECASE)
                and not _DOTTED_ID_RE_LOCAL.search(out[idx])
                and topic_tail not in low_clause
            ):
                out[idx] = f"{out[idx]} {shared_suffix}"

    return out


def extract_compound_subqueries(query: str) -> List[str]:
    """Split explicit multi-concept or multi-equation queries into focused sub-queries.

    Prevents splitting across sentence boundaries and preserves the original topic
    alongside focused identifier queries when multiple equations/methods are requested.
    """
    raw = (query or "").strip()
    cleaned = raw.rstrip("?.!").strip()
    if not cleaned:
        return []

    # Multi-equation / multi-identifier decomposition (e.g. Equations 10.13, 10.14, 10.15, 10.16, Method 10.3)
    qualified_ids = [
        (qual, num)
        for qual, num in extract_qualified_identifiers(cleaned)
        if qual not in ("section", "subsection")
    ]
    if len(qualified_ids) >= 2:
        sub_queries: List[str] = []
        seen_sq: set[str] = set()

        # Preserve the primary explanatory sentence/topic first when multi-sentence or topical
        sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(cleaned) if s.strip()]
        if len(sentences) >= 2:
            topic_sentence = sentences[0].rstrip("?.!").strip()
            if _is_substantive_clause(topic_sentence):
                sub_queries.append(topic_sentence)
                seen_sq.add(topic_sentence.lower())

        for qual, num in qualified_ids:
            if qual == "method":
                sq = f"Method {num}"
            elif qual == "algorithm":
                sq = f"Algorithm {num}"
            elif qual == "equation":
                sq = f"Equation ({num})"
            elif qual == "figure":
                sq = f"Figure {num}"
            elif qual == "table":
                sq = f"Table {num}"
            else:
                sq = num
            if sq.lower() not in seen_sq:
                seen_sq.add(sq.lower())
                sub_queries.append(sq)

        if len(sub_queries) >= 2:
            return sub_queries

    # Apply compound templates independently within each sentence (never across sentence boundaries)
    sentences = [
        s.strip().rstrip("?.!").strip()
        for s in _SENTENCE_BOUNDARY_RE.split(cleaned)
        if s.strip()
    ]
    collected: List[str] = []
    seen_collected: set[str] = set()
    for sent_clean in sentences:
        if not sent_clean:
            continue
        for idx, pattern in enumerate(_COMPOUND_TEMPLATES):
            match = pattern.match(sent_clean)
            if not match:
                continue
            left = match.group(1).strip(" ,;:")
            right = match.group(2).strip(" ,;:")
            # Support 3-concept lists like "A, B, and C" in the left group
            left_parts = [p.strip(" ,;:") for p in left.split(",") if p.strip(" ,;:")]
            clauses = (left_parts + [right]) if 1 <= len(left_parts) <= 2 else [left, right]
            clauses = _normalize_compound_clauses(clauses)
            if not all(_is_substantive_clause(c) for c in clauses):
                break
            emitted = [f"How does {c} work?" for c in clauses] if idx == 0 else clauses
            for item in emitted:
                low = item.lower()
                if low not in seen_collected:
                    seen_collected.add(low)
                    collected.append(item)
            break

    return collected
