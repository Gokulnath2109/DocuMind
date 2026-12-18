"""Security-focused file validation utilities for document uploads."""

import csv
import io
import re
import zipfile
from pathlib import Path
from typing import Dict, Set

from fastapi import status

from app.core.config import Settings
from app.core.exceptions import AppError

ALLOWED_MIME_TYPES: Dict[str, Set[str]] = {
    ".pdf": {"application/pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    },
    ".pptx": {
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    },
    ".txt": {"text/plain"},
    ".csv": {
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
    },
    ".xlsx": {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    },
    ".xls": {
        "application/vnd.ms-excel",
    },
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_DOCX_REQUIRED_ENTRIES = {"[Content_Types].xml", "word/document.xml"}
_PPTX_REQUIRED_ENTRIES = {"[Content_Types].xml", "ppt/presentation.xml"}
_XLSX_REQUIRED_ENTRIES = {"[Content_Types].xml", "xl/workbook.xml"}
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def sanitize_filename(raw_filename: str | None) -> str:
    """Extract a safe display filename, stripping any path traversal components."""
    if not raw_filename or not raw_filename.strip():
        raise AppError(
            code="INVALID_FILENAME",
            message="Uploaded file must have a valid filename.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    # Split on both POSIX and Windows separators regardless of host OS.
    basename = raw_filename.replace("\\", "/").split("/")[-1]
    cleaned = _CONTROL_CHARS_RE.sub("", basename).strip()

    if not cleaned or cleaned in {".", ".."}:
        raise AppError(
            code="INVALID_FILENAME",
            message="Uploaded file must have a valid filename.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    return cleaned


def validate_extension(filename: str, settings: Settings) -> str:
    """Validate and return the lowercase file extension."""
    ext = Path(filename).suffix.lower()
    if not ext or ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        raise AppError(
            code="UNSUPPORTED_FILE_TYPE",
            message=f"Unsupported file extension. Allowed formats: {allowed}.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return ext


def validate_mime_type(content_type: str | None, extension: str) -> str:
    """Validate the client-supplied MIME type against the allowed types for extension."""
    normalized = (content_type or "").split(";")[0].strip().lower()
    allowed_mimes = ALLOWED_MIME_TYPES.get(extension, set())

    if not normalized or normalized not in allowed_mimes:
        raise AppError(
            code="INVALID_MIME_TYPE",
            message=f"MIME type '{normalized or 'unknown'}' is not valid for {extension} files.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return normalized


def validate_file_content(file_path: Path, extension: str) -> None:
    """Verify file magic bytes / internal structure matches the declared extension."""
    if extension == ".pdf":
        _validate_pdf(file_path)
    elif extension == ".docx":
        _validate_ooxml_zip(file_path, "DOCX", _DOCX_REQUIRED_ENTRIES)
    elif extension == ".pptx":
        _validate_ooxml_zip(file_path, "PPTX", _PPTX_REQUIRED_ENTRIES)
    elif extension == ".xlsx":
        _validate_ooxml_zip(file_path, "XLSX", _XLSX_REQUIRED_ENTRIES)
    elif extension == ".xls":
        _validate_xls(file_path)
    elif extension == ".txt":
        _validate_txt(file_path)
    elif extension == ".csv":
        _validate_csv(file_path)


def _validate_pdf(file_path: Path) -> None:
    with file_path.open("rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message="File content does not match a valid PDF document.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


def _validate_ooxml_zip(
    file_path: Path, label: str, required_entries: Set[str]
) -> None:
    if not zipfile.is_zipfile(file_path):
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message=f"File content does not match a valid {label} document.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile as exc:
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message=f"{label} archive is corrupted or unreadable.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc

    if not required_entries.issubset(names):
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message=f"ZIP archive is not a valid {label} document structure.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


def _validate_xls(file_path: Path) -> None:
    with file_path.open("rb") as f:
        header = f.read(len(_OLE2_MAGIC))
    if header != _OLE2_MAGIC:
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message="File content does not match a valid XLS workbook.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


def _read_utf8_text(file_path: Path, extension: str) -> str:
    raw = file_path.read_bytes()
    if b"\x00" in raw:
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message=f"Binary content is not allowed in {extension} files.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message=f"{extension} file must be valid UTF-8 text.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc


def _validate_txt(file_path: Path) -> None:
    text = _read_utf8_text(file_path, ".txt")
    if not text.strip():
        raise AppError(
            code="EMPTY_FILE",
            message="Uploaded text file contains no readable content.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


def _validate_csv(file_path: Path) -> None:
    text = _read_utf8_text(file_path, ".csv")
    try:
        rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise AppError(
            code="INVALID_FILE_SIGNATURE",
            message="File content is not valid CSV data.",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc

    if not rows:
        raise AppError(
            code="EMPTY_FILE",
            message="Uploaded CSV file contains no data rows.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
