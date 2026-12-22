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
    r"\b(?:chapter|ch\.?|section|sec\.?|subsection|page|pg\.?|book|document)\b",
    re.IGNORECASE,
)
_UNRESOLVED_PRONOUN_RE = re.compile(
    r"\b(?:it|its|it's|they|them|their|theirs|he|she|former|latter|above|previous|earlier)\b",
    re.IGNORECASE,
)
_PRESERVE_TOKENS_RE = re.compile(
    r"(?:\b(?:chapter|ch\.?)\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
    r"|\b(?:subsection|section|sec\.?)\s+\d+(?:\.\d+)+\b"
    r"|\b(?:on\s+)?(?:page|pg\.?|p\.)\s*\d{1,4}\b"
    r"|\b[A-Za-z0-9_\-]+\.(?:pdf|docx|pptx|txt|csv|xlsx|xls)\b"
    r"|\b(?:[A-Za-z0-9\-]+\s+){1,3}(?:book|document|manual|guide|paper|file)\b"
    r"|\bonly\b)",
    re.IGNORECASE,
)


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
        # Self-contained structural/document queries (e.g. "Use that page only" with "page 32 of the Python book")
        # should not be rewritten unless they also contain an unresolved pronoun like "it"/"its"/"they".
        if _STRUCTURAL_SELF_CONTAINED_RE.search(cleaned) and not _UNRESOLVED_PRONOUN_RE.search(cleaned):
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
        llm_resp = await provider.generate(
            LLMGenerationRequest(
                system_prompt=_REWRITE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.0,
                max_output_tokens=64,
                timeout_seconds=(
                    timeout_seconds
                    if timeout_seconds is not None
                    else self._settings.llm_timeout_seconds
                ),
            )
        )
        rewritten = llm_resp.text.strip().strip('"').strip("'")
        if not rewritten or len(rewritten) > 400:
            return FollowupResolution(
                original_question=question,
                resolved_query=question,
                was_rewritten=False,
            )
        # Preserve any explicit document/structural constraints from the original question
        missing_constraints = [
            m.group(0).strip()
            for m in _PRESERVE_TOKENS_RE.finditer(question)
            if m.group(0).strip().lower() not in rewritten.lower()
        ]
        if missing_constraints:
            rewritten = f"{rewritten} {' '.join(missing_constraints)}".strip()
        was_changed = rewritten.lower() != question.strip().lower()
        return FollowupResolution(
            original_question=question,
            resolved_query=rewritten,
            was_rewritten=was_changed,
        )
