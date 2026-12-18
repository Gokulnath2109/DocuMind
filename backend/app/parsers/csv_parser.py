"""CSV document parser using Python's built-in csv module."""

import csv
import io
from pathlib import Path
from typing import List, Tuple

from fastapi import status

from app.core.exceptions import AppError
from app.parsers._tabular import normalize_table_rows
from app.parsers.base_parser import BaseParser
from app.schemas.extraction import ExtractedSection, ParsedDocument, SourceInfo


class CsvParser(BaseParser):
    """Extracts structured row records and column relationships from CSV files."""

    def parse(self, file_path: Path) -> ParsedDocument:
        self.ensure_readable_file(file_path)

        try:
            raw_bytes = file_path.read_bytes()
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while reading CSV file.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except OSError as exc:
            raise AppError(
                code="STORAGE_ERROR",
                message="Unable to read CSV file.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc

        if b"\x00" in raw_bytes:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="Binary content cannot be parsed as CSV.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise AppError(
                code="INVALID_ENCODING",
                message="CSV file must be valid UTF-8 encoded text.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        if not text.strip():
            raise AppError(
                code="NO_EXTRACTABLE_TEXT",
                message="CSV file contains no readable data.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        try:
            reader = csv.reader(io.StringIO(text, newline=""))
            raw_rows: List[Tuple[int, List[str]]] = []
            for row_num, row in enumerate(reader, start=1):
                if any(cell.strip() for cell in row):
                    raw_rows.append((row_num, row))
        except csv.Error as exc:
            raise AppError(
                code="MALFORMED_CSV",
                message="CSV file structure is malformed and cannot be parsed.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        headers, structured_rows = normalize_table_rows(raw_rows)
        if not structured_rows:
            raise AppError(
                code="NO_EXTRACTABLE_TEXT",
                message="CSV file contains no extractable rows.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        sections = [
            ExtractedSection(
                section_index=idx,
                content=formatted,
                source=SourceInfo(
                    type="csv",
                    row_number=row_num,
                    headers=headers,
                    row_data=row_dict,
                ),
            )
            for idx, (row_num, row_dict, formatted) in enumerate(structured_rows, start=1)
        ]

        return ParsedDocument(
            file_type="csv",
            total_sections=len(sections),
            document_metadata={
                "encoding": "utf-8",
                "headers": headers,
                "row_count": len(sections),
            },
            sections=sections,
        )
