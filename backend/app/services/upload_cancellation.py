"""Thread-safe cooperative cancellation registry for active document uploads."""

from dataclasses import dataclass, field
import threading
from typing import Dict, Optional, Tuple

from fastapi import status

from app.core.exceptions import AppError


class UploadCancelledError(AppError):
    """Raised internally when an active upload/ingestion is cancelled by the owner."""

    def __init__(self, message: str = "Document upload was cancelled.") -> None:
        super().__init__(
            code="UPLOAD_CANCELLED",
            message=message,
            status_code=status.HTTP_409_CONFLICT,
        )


@dataclass
class UploadCancellationToken:
    """Tracks cancellation and completion state for a single upload request."""

    owner_id: str
    upload_id: str
    cancelled: bool = False
    completed: bool = False
    processing_active: bool = False
    document_id: Optional[str] = None
    done_event: threading.Event = field(default_factory=threading.Event)

    def is_cancelled(self) -> bool:
        with _REGISTRY_LOCK:
            return self.cancelled


_REGISTRY_LOCK = threading.Lock()
_UPLOADS_BY_KEY: Dict[Tuple[str, str], UploadCancellationToken] = {}
_TOKENS_BY_DOCUMENT_ID: Dict[str, UploadCancellationToken] = {}


def register_upload(owner_id: str, upload_id: str) -> UploadCancellationToken:
    """Register (or return existing) cancellation token for an owner's upload_id."""
    key = (owner_id, upload_id)
    with _REGISTRY_LOCK:
        existing = _UPLOADS_BY_KEY.get(key)
        if existing is not None:
            return existing
        token = UploadCancellationToken(owner_id=owner_id, upload_id=upload_id)
        _UPLOADS_BY_KEY[key] = token
        return token


def bind_document(owner_id: str, upload_id: str, document_id: str) -> UploadCancellationToken:
    """Associate a persisted document_id with an upload token."""
    key = (owner_id, upload_id)
    with _REGISTRY_LOCK:
        token = _UPLOADS_BY_KEY.get(key)
        if token is None:
            token = UploadCancellationToken(owner_id=owner_id, upload_id=upload_id)
            _UPLOADS_BY_KEY[key] = token
        token.document_id = document_id
        _TOKENS_BY_DOCUMENT_ID[document_id] = token
        return token


def begin_processing(document_id: str) -> Optional[UploadCancellationToken]:
    """Mark processing as active for a document if tracked by an upload token."""
    with _REGISTRY_LOCK:
        token = _TOKENS_BY_DOCUMENT_ID.get(document_id)
        if token is not None:
            token.processing_active = True
            token.done_event.clear()
        return token


def finish_processing(document_id: str, *, completed: bool) -> None:
    """Mark processing finished and notify any waiting cancellation request."""
    with _REGISTRY_LOCK:
        token = _TOKENS_BY_DOCUMENT_ID.get(document_id)
        if token is not None:
            token.processing_active = False
            if completed and not token.cancelled:
                token.completed = True
            token.done_event.set()


def try_mark_completed(document_id: str) -> bool:
    """Atomically mark a document as indexed unless cancellation was already requested.

    Returns True if completion was recorded, False if the upload was already cancelled.
    """
    with _REGISTRY_LOCK:
        token = _TOKENS_BY_DOCUMENT_ID.get(document_id)
        if token is None:
            return True
        if token.cancelled:
            return False
        token.completed = True
        return True


def is_document_cancelled(document_id: str) -> bool:
    """Return True if an upload token for this document has been cancelled."""
    with _REGISTRY_LOCK:
        token = _TOKENS_BY_DOCUMENT_ID.get(document_id)
        return bool(token and token.cancelled)


def request_cancel(
    owner_id: str,
    upload_id: str,
    *,
    wait_seconds: float = 10.0,
) -> dict:
    """Request cancellation for an owner's upload_id and optionally wait for cleanup.

    Returns a dict with keys: status, cancelled, document_id.
    """
    key = (owner_id, upload_id)
    with _REGISTRY_LOCK:
        token = _UPLOADS_BY_KEY.get(key)
        if token is None:
            # Pre-register as cancelled in case /cancel arrives slightly before /upload.
            token = UploadCancellationToken(
                owner_id=owner_id,
                upload_id=upload_id,
                cancelled=True,
            )
            _UPLOADS_BY_KEY[key] = token
            return {
                "status": "cancelled_before_persistence",
                "cancelled": True,
                "document_id": None,
            }

        if token.completed:
            return {
                "status": "already_indexed",
                "cancelled": False,
                "document_id": token.document_id,
            }

        token.cancelled = True
        doc_id = token.document_id
        should_wait = token.processing_active
        done_event = token.done_event

    if should_wait and wait_seconds > 0:
        done_event.wait(timeout=wait_seconds)

    with _REGISTRY_LOCK:
        if token.completed:
            return {
                "status": "already_indexed",
                "cancelled": False,
                "document_id": token.document_id,
            }
        still_running = token.processing_active

    return {
        "status": "cancelling" if still_running else "cancelled",
        "cancelled": True,
        "document_id": doc_id,
    }


def clear_upload(owner_id: str, upload_id: str) -> None:
    """Remove upload tracking entries after terminal handling."""
    key = (owner_id, upload_id)
    with _REGISTRY_LOCK:
        token = _UPLOADS_BY_KEY.pop(key, None)
        if token is not None and token.document_id is not None:
            _TOKENS_BY_DOCUMENT_ID.pop(token.document_id, None)
