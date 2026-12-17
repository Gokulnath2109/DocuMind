"""Local filesystem storage service for uploaded documents."""

import os
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile, status

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.file_validation import (
    sanitize_filename,
    validate_extension,
    validate_file_content,
    validate_mime_type,
)


@dataclass(frozen=True)
class StoredFileResult:
    """Internal result returned after securely storing an uploaded file."""

    document_id: str
    original_filename: str
    stored_filename: str
    file_extension: str
    mime_type: str
    file_size: int
    storage_path: str


class LocalStorageService:
    """Handles streaming uploads, validation, and safe local file operations."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._documents_dir = settings.documents_dir.resolve()

    def _ensure_documents_dir(self) -> None:
        try:
            self._documents_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise AppError(
                code="STORAGE_ERROR",
                message="Unable to access document storage directory.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

    def _resolve_safe_path(self, target_path: Path) -> Path:
        resolved = target_path.resolve()
        if self._documents_dir not in resolved.parents:
            raise AppError(
                code="INVALID_STORAGE_PATH",
                message="Resolved path escapes the configured storage directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        return resolved

    async def save_upload(self, upload_file: UploadFile) -> StoredFileResult:
        """Validate, stream to disk with size enforcement, and store securely."""
        original_filename = sanitize_filename(upload_file.filename)
        extension = validate_extension(original_filename, self._settings)
        mime_type = validate_mime_type(upload_file.content_type, extension)

        self._ensure_documents_dir()

        document_id = str(uuid.uuid4())
        stored_filename = f"{document_id}{extension}"
        temp_path = self._resolve_safe_path(self._documents_dir / f".tmp-{document_id}")
        final_path = self._resolve_safe_path(self._documents_dir / stored_filename)

        total_bytes = 0
        max_bytes = self._settings.max_upload_size_bytes
        chunk_size = self._settings.upload_chunk_size_bytes

        try:
            try:
                with temp_path.open("wb") as buffer:
                    while True:
                        chunk = await upload_file.read(chunk_size)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            limit_label = (
                                f"{max_bytes // (1024 * 1024)} MB"
                                if max_bytes >= 1024 * 1024
                                else f"{max_bytes} bytes"
                            )
                            raise AppError(
                                code="FILE_TOO_LARGE",
                                message=f"File exceeds the maximum allowed size of {limit_label}.",
                                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            )
                        buffer.write(chunk)
            except AppError:
                raise
            except OSError as exc:
                raise AppError(
                    code="STORAGE_ERROR",
                    message="Failed to write uploaded file to storage.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

            if total_bytes == 0:
                raise AppError(
                    code="EMPTY_FILE",
                    message="Uploaded file is empty.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                )

            validate_file_content(temp_path, extension)

            try:
                os.replace(temp_path, final_path)
            except OSError as exc:
                raise AppError(
                    code="STORAGE_ERROR",
                    message="Failed to finalize stored document.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ) from exc

            return StoredFileResult(
                document_id=document_id,
                original_filename=original_filename,
                stored_filename=stored_filename,
                file_extension=extension,
                mime_type=mime_type,
                file_size=total_bytes,
                storage_path=str(final_path),
            )
        except Exception:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise

    def delete_file(self, storage_path: str) -> bool:
        """Delete a stored file if it exists within the documents directory.

        Returns True if the file was deleted, False if it was already missing.
        """
        if not storage_path:
            return False

        target = Path(storage_path)
        resolved = self._resolve_safe_path(target)

        if not resolved.exists():
            return False

        try:
            resolved.unlink()
            return True
        except OSError as exc:
            raise AppError(
                code="STORAGE_ERROR",
                message="Failed to remove document file from storage.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
