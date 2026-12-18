"""Base parser interface and shared file-access guards."""

from abc import ABC, abstractmethod
from pathlib import Path

from fastapi import status

from app.core.exceptions import AppError
from app.schemas.extraction import ParsedDocument


class BaseParser(ABC):
    """Abstract base class implemented by all format-specific document parsers."""

    @abstractmethod
    def parse(self, file_path: Path) -> ParsedDocument:
        """Extract structured sections and source metadata from file_path."""

    @staticmethod
    def ensure_readable_file(file_path: Path) -> None:
        """Verify that the target file exists, is a regular file, and is non-empty."""
        if not file_path.exists() or not file_path.is_file():
            raise AppError(
                code="DOCUMENT_FILE_MISSING",
                message="Stored document file could not be found.",
                status_code=status.HTTP_404_NOT_FOUND,
            )
        try:
            size = file_path.stat().st_size
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while accessing the stored document.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except OSError as exc:
            raise AppError(
                code="STORAGE_ERROR",
                message="Unable to read the stored document file.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if size == 0:
            raise AppError(
                code="EMPTY_DOCUMENT",
                message="Document file is empty and contains no extractable content.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )
