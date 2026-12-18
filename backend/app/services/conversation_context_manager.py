"""Conversation history windowing and budget management for Module 10."""

from typing import List, Sequence

from app.core.chunker import estimate_token_count
from app.prompts.rag_prompts import sanitize_untrusted_text
from app.schemas.conversation import ChatMessage


class ConversationContextManager:
    """Selects recent conversation turns within configurable window and budget limits."""

    def select_history(
        self,
        messages: Sequence[ChatMessage],
        max_messages: int,
        max_tokens: int,
        max_chars: int,
    ) -> List[ChatMessage]:
        """Return the most recent messages in chronological order fitting within budgets."""
        if not messages or max_messages <= 0 or max_tokens <= 0 or max_chars <= 0:
            return []

        windowed = list(messages[-max_messages:])
        selected_reversed: List[ChatMessage] = []
        used_tokens = 0
        used_chars = 0

        for msg in reversed(windowed):
            formatted_len = len(msg.role) + 2 + len(msg.content)
            msg_tokens = max(1, estimate_token_count(msg.content))
            if selected_reversed and (
                used_tokens + msg_tokens > max_tokens
                or used_chars + formatted_len > max_chars
            ):
                break
            if not selected_reversed and (
                msg_tokens > max_tokens or formatted_len > max_chars
            ):
                # Trim a single oversized recent message rather than dropping all context.
                trimmed_content = msg.content[: max(1, max_chars - len(msg.role) - 2)]
                selected_reversed.append(msg.model_copy(update={"content": trimmed_content}))
                break
            selected_reversed.append(msg)
            used_tokens += msg_tokens
            used_chars += formatted_len

        selected_reversed.reverse()
        return selected_reversed

    def format_history_for_prompt(
        self, messages: Sequence[ChatMessage], max_message_chars: int = 360
    ) -> str:
        """Render selected messages into a compact, role-labeled transcript."""
        if not messages:
            return ""
        lines: List[str] = []
        for msg in messages:
            label = "User" if msg.role == "user" else "Assistant"
            raw = msg.content.strip()
            if len(raw) > max_message_chars:
                raw = raw[: max_message_chars - 3].rstrip() + "..."
            safe_text = sanitize_untrusted_text(raw)
            lines.append(f"{label}: {safe_text}")
        return "\n".join(lines)
