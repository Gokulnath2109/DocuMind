"""Plain text (.txt) document parser."""

from pathlib import Path
from typing import List, Tuple

from fastapi import status

from app.core.exceptions import AppError
from app.parsers.base_parser import BaseParser
from app.schemas.extraction import ExtractedSection, ParsedDocument, SourceInfo

_ENCODINGS_TO_TRY = ("utf-8-sig", "utf-16", "cp1252")


class TxtParser(BaseParser):
    """Extracts text blocks from TXT files while preserving line ranges and encoding."""

    def parse(self, file_path: Path) -> ParsedDocument:
        self.ensure_readable_file(file_path)

        try:
            raw_bytes = file_path.read_bytes()
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while reading text file.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except OSError as exc:
            raise AppError(
                code="STORAGE_ERROR",
                message="Unable to read text file.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if b"\x00" in raw_bytes:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="Binary content cannot be parsed as plain text.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        text = ""
        detected_encoding = ""
        for enc in _ENCODINGS_TO_TRY:
            try:
                text = raw_bytes.decode(enc)
                detected_encoding = "utf-8" if enc == "utf-8-sig" else enc
                break
            except UnicodeDecodeError:
                continue

        if not detected_encoding:
            raise AppError(
                code="INVALID_ENCODING",
                message="Text file encoding is not supported or is corrupted.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        lines = text.splitlines()
        blocks: List[Tuple[int, int, str]] = []
        current_lines: List[str] = []
        block_start = 0

        for line_num, line in enumerate(lines, start=1):
            if line.strip():
                if not current_lines:
                    block_start = line_num
                current_lines.append(line.rstrip())
            else:
                if current_lines:
                    blocks.append((block_start, line_num - 1, "\n".join(current_lines)))
                    current_lines = []

        if current_lines:
            blocks.append((block_start, len(lines), "\n".join(current_lines)))

        if not blocks:
            raise AppError(
                code="NO_EXTRACTABLE_TEXT",
                message="Text file contains only whitespace and no readable content.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        sections = [
            ExtractedSection(
                section_index=idx,
                content=content,
                source=SourceInfo(
                    type="txt",
                    line_start=start,
                    line_end=end,
                    encoding=detected_encoding,
                ),
            )
            for idx, (start, end, content) in enumerate(blocks, start=1)
        ]

        return ParsedDocument(
            file_type="txt",
            total_sections=len(sections),
            document_metadata={
                "encoding": detected_encoding,
                "total_lines": len(lines),
            },
            sections=sections,
        )
