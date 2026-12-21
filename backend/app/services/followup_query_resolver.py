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
2. Do NOT invent facts, names, or topics not present in <conversation_history> or <latest_question>.
3. If <latest_question> is already self-contained, return it unchanged.
4. Output ONLY the rewritten standalone query text—no quotes, no explanations, no preamble."""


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
        was_changed = rewritten.lower() != question.strip().lower()
        return FollowupResolution(
            original_question=question,
            resolved_query=rewritten,
            was_rewritten=was_changed,
        )
