"""Follow-up question detection and standalone retrieval query rewriting."""

import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from app.core.config import Settings
from app.llm.base import BaseLLMProvider, LLMGenerationRequest
from app.llm.factory import create_llm_provider
from app.prompts.rag_prompts import sanitize_untrusted_text
from app.schemas.conversation import ChatMessage

ProviderFactory = Callable[[Settings, Optional[str]], BaseLLMProvider]

_FOLLOWUP_PATTERNS = re.compile(
    r"\b("
    r"it|its|it's|they|them|their|theirs|this|that|these|those|such|"
    r"former|latter|above|previous|earlier|same|"
    r"summarize\s+everything|everything\s+we\s+discussed|"
    r"what\s+about|how\s+about|why\s+was\s+that|tell\s+me\s+more|elaborate"
    r")\b",
    re.IGNORECASE,
)

_REWRITE_SYSTEM_PROMPT = """You are a search-query rewriter for a document retrieval system.

Given <conversation_history> and <latest_question>, rewrite <latest_question> into a concise, self-contained search query so a vector/keyword retriever can find the right documents without needing the chat history.

Rules:
1. Resolve pronouns and ambiguous references (e.g. "it", "its", "that database", "its limitations") using ONLY entities and topics explicitly mentioned in <conversation_history>.
2. Preserve ALL explicit document names (e.g. "Python book", "ML book", filenames), chapter numbers, section/subsection numbers, page numbers, and qualifiers like "only" verbatim.
3. Do NOT invent facts, names, or topics not present in <conversation_history> or <latest_question>.
4. If <latest_question> is already self-contained, return it unchanged.
5. Output ONLY the rewritten standalone query text—no quotes, no explanations, no preamble."""

_STRUCTURAL_SELF_CONTAINED_RE = re.compile(
    r"\b(?:chapter|ch\.?|section|sec\.?|subsection|subsec\.?|page|pg\.?|book|document)\b",
    re.IGNORECASE,
)
_FILENAME_REF_RE = re.compile(
    r"\b[A-Za-z0-9_\-]+\.(?:pdf|docx|pptx|txt|csv|xlsx|xls)\b",
    re.IGNORECASE,
)
_UNRESOLVED_PRONOUN_RE = re.compile(
    r"\b(?:it|its|it's|they|them|their|theirs|he|she|former|latter|above|previous|earlier)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[.?!]+\s+")
_CONNECTOR_PREFIX_RE = re.compile(
    r"^(?:in|from|within|under|on|of)\s+",
    re.IGNORECASE,
)
_DOTTED_ID_RE = re.compile(r"\b(\d+\.\d+(?:\.\d+)?[a-z]?)\b", re.IGNORECASE)
_TRUNCATED_TRAILING_NUM_RE = re.compile(r"(?<!\.)\b\d+\.$")
_PRESERVE_TOKENS_RE = re.compile(
    r"(?:\b(?:(?:in|from|within|under|on|of)\s+)?(?:chapter|ch\.?)\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
    r"|\b(?:(?:in|from|within|under|on|of)\s+)?(?:subsection|subsec\.?|section|sec\.?)\s+\d+(?:\.\d+)+\b"
    r"|\b(?:(?:in|from|within|under|on)\s+)?(?:page|pg\.?|p\.)\s*\d{1,4}\b"
    r"|\b(?:method|algorithm|alg\.?|equation|equations|eq\.?|eqs\.?|figure|fig\.?|table|tbl\.?)\s+\(?\d+(?:\.\d+)+[a-z]?\)?"
    r"|\b(?:(?:in|from|within|under|on)\s+)?[A-Za-z0-9_\-]+\.(?:pdf|docx|pptx|txt|csv|xlsx|xls)\b"
    r"|\b(?:(?:in|from|within|under|on)\s+)?(?:[A-Za-z0-9\-]+\s+){1,3}(?:book|document|manual|guide|paper|file)\b"
    r"|\bonly\b)",
    re.IGNORECASE,
)


def _is_truncated_finish_reason(finish_reason: Optional[str]) -> bool:
    """Return True if the provider finish_reason indicates output-token truncation."""
    if not finish_reason:
        return False
    norm = finish_reason.strip().lower()
    return norm in {"max_tokens", "length", "max_length", "truncated"} or "max_token" in norm


def _contains_token_boundary(haystack_lower: str, needle_lower: str) -> bool:
    """Check whether needle_lower appears in haystack_lower with safe identifier boundaries."""
    pattern = rf"(?<![A-Za-z0-9.]){re.escape(needle_lower)}(?![A-Za-z0-9.])"
    return bool(re.search(pattern, haystack_lower))


def _is_corrupted_rewrite(original: str, rewritten: str) -> bool:
    """Detect truncated numbers, unbalanced parens, or lost dotted identifiers."""
    if not rewritten or len(rewritten) > 600:
        return True
    if _TRUNCATED_TRAILING_NUM_RE.search(rewritten) and not _TRUNCATED_TRAILING_NUM_RE.search(
        original.strip()
    ):
        return True
    if original.count("(") == original.count(")") and rewritten.count("(") != rewritten.count(")"):
        return True
    rewritten_low = rewritten.lower()
    for m in _DOTTED_ID_RE.finditer(original):
        ident = m.group(1).lower()
        if not _contains_token_boundary(rewritten_low, ident):
            return True
    return False


@dataclass(frozen=True)
class FollowupResolution:
    """Result of evaluating and optionally rewriting a conversational question."""

    original_question: str
    resolved_query: str
    was_rewritten: bool


class FollowupQueryResolver:
    """Detects context-dependent follow-ups and rewrites them via BaseLLMProvider."""

    def __init__(
        self,
        settings: Settings,
        provider_factory: Optional[ProviderFactory] = None,
    ) -> None:
        self._settings = settings
        self._provider_factory = provider_factory or create_llm_provider

    def needs_resolution(
        self, question: str, history: Sequence[ChatMessage]
    ) -> bool:
        """Return True when history exists and the question appears context-dependent."""
        if not history:
            return False
        cleaned = question.strip()
        if not cleaned:
            return False
        # Self-contained structural/document queries (e.g. "page 32 of the Python book")
        # should not be rewritten unless they contain a cross-turn unresolved pronoun.
        has_structural_or_file = bool(
            _STRUCTURAL_SELF_CONTAINED_RE.search(cleaned)
            or _FILENAME_REF_RE.search(cleaned)
        )
        if has_structural_or_file:
            if not _UNRESOLVED_PRONOUN_RE.search(cleaned):
                return False
            sentences = [s for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
            if len(sentences) >= 2 and not _UNRESOLVED_PRONOUN_RE.search(sentences[0]):
                return False
            words_all = cleaned.split()
            if len(words_all) >= 14 and not _UNRESOLVED_PRONOUN_RE.search(
                " ".join(words_all[:6])
            ):
                return False
        if _FOLLOWUP_PATTERNS.search(cleaned):
            return True
        words = cleaned.split()
        # Only short 1-2 word elliptical fragments (e.g. "Why?", "Limitations?") need history rewriting.
        # Self-contained 3-4 word questions like "Define Python variables" should not be contaminated.
        return len(words) <= 2

    async def resolve(
        self,
        question: str,
        history: Sequence[ChatMessage],
        provider_name: Optional[str] = None,
        enable_rewrite: Optional[bool] = None,
        timeout_seconds: Optional[float] = None,
    ) -> FollowupResolution:
        """Rewrite a context-dependent follow-up into a standalone retrieval query."""
        should_rewrite = (
            self._settings.followup_rewriting_enabled_default
            if enable_rewrite is None
            else enable_rewrite
        )
        if not should_rewrite or not self.needs_resolution(question, history):
            return FollowupResolution(
                original_question=question,
                resolved_query=question,
                was_rewritten=False,
            )

        history_lines = []
        for msg in history[-4:]:
            role = "User" if msg.role == "user" else "Assistant"
            history_lines.append(f"{role}: {sanitize_untrusted_text(msg.content[:240])}")
        history_block = "\n".join(history_lines)

        user_prompt = (
            "<conversation_history>\n"
            f"{history_block}\n"
            "</conversation_history>\n\n"
            "<latest_question>\n"
            f"{sanitize_untrusted_text(question)}\n"
            "</latest_question>"
        )

        provider = self._provider_factory(self._settings, provider_name)
        token_budget = max(256, min(512, len(question.split()) * 4 + 64))
        llm_resp = await provider.generate(
            LLMGenerationRequest(
                system_prompt=_REWRITE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_output_tokens=token_budget,
                timeout_seconds=(
                    timeout_seconds
                    if timeout_seconds is not None
                    else self._settings.llm_timeout_seconds
                ),
            )
        )
        if _is_truncated_finish_reason(getattr(llm_resp, "finish_reason", None)):
            return FollowupResolution(
                original_question=question,
                resolved_query=question,
                was_rewritten=False,
            )

        rewritten = llm_resp.text.strip().strip('"').strip("'")
        if not rewritten or len(rewritten) > 600:
            return FollowupResolution(
                original_question=question,
                resolved_query=question,
                was_rewritten=False,
            )
        if _TRUNCATED_TRAILING_NUM_RE.search(rewritten) and not _TRUNCATED_TRAILING_NUM_RE.search(
            question.strip()
        ):
            return FollowupResolution(
                original_question=question,
                resolved_query=question,
                was_rewritten=False,
            )

        # Preserve any explicit document/structural constraints from the original question
        missing_constraints: list[str] = []
        seen_cores: set[str] = set()
        rewritten_low = rewritten.lower()
        for m in _PRESERVE_TOKENS_RE.finditer(question):
            raw_tok = " ".join(m.group(0).strip().split())
            core_tok = _CONNECTOR_PREFIX_RE.sub("", raw_tok).strip()
            core_low = core_tok.lower()
            if not core_low or core_low in seen_cores:
                continue
            if not _contains_token_boundary(rewritten_low, core_low):
                seen_cores.add(core_low)
                missing_constraints.append(raw_tok)
        if missing_constraints:
            rewritten = f"{rewritten} {' '.join(missing_constraints)}".strip()

        if _is_corrupted_rewrite(question, rewritten):
            return FollowupResolution(
                original_question=question,
                resolved_query=question,
                was_rewritten=False,
            )

        was_changed = rewritten.lower() != question.strip().lower()
        return FollowupResolution(
            original_question=question,
            resolved_query=rewritten,
            was_rewritten=was_changed,
        )
