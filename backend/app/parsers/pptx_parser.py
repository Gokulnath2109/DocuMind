"""PPTX presentation parser using python-pptx."""

from pathlib import Path
from typing import Any, Dict, List

from fastapi import status
from pptx import Presentation

from app.core.exceptions import AppError
from app.parsers.base_parser import BaseParser
from app.schemas.extraction import ExtractedSection, ParsedDocument, SourceInfo


class PptxParser(BaseParser):
    """Extracts slide-by-slide text from shapes and tables in PPTX presentations."""

    @staticmethod
    def _extract_table(table: Any, table_index: int) -> tuple[Dict[str, Any], str] | None:
        """Extract structured rows and formatted text from a PowerPoint table."""
        rows_data: List[List[str]] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows_data.append(cells)

        if not rows_data:
            return None

        column_count = len(table.columns) if hasattr(table, "columns") else len(rows_data[0])
        formatted_text = "\n".join(" | ".join(r) for r in rows_data)
        table_meta: Dict[str, Any] = {
            "table_index": table_index,
            "row_count": len(rows_data),
            "column_count": column_count,
            "rows": rows_data,
        }
        return table_meta, formatted_text

    def parse(self, file_path: Path) -> ParsedDocument:
        self.ensure_readable_file(file_path)

        try:
            prs = Presentation(str(file_path))
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while opening PPTX presentation.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except Exception as exc:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="PPTX file is corrupted or cannot be parsed.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        props = prs.core_properties
        document_metadata: Dict[str, Any] = {
            key: value.strip()
            for key, value in {
                "title": props.title or "",
                "author": props.author or "",
                "subject": props.subject or "",
            }.items()
            if isinstance(value, str) and value.strip()
        }

        total_slides = len(prs.slides)
        if total_slides == 0:
            raise AppError(
                code="EMPTY_DOCUMENT",
                message="PPTX presentation contains no slides.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        sections: List[ExtractedSection] = []
        for slide_idx, slide in enumerate(prs.slides, start=1):
            slide_parts: List[str] = []
            tables: List[Dict[str, Any]] = []
            slide_title = ""

            if slide.shapes.title and slide.shapes.title.has_text_frame:
                slide_title = slide.shapes.title.text_frame.text.strip()

            for shape in slide.shapes:
                if shape.has_text_frame:
                    paragraphs = [
                        p.text.strip()
                        for p in shape.text_frame.paragraphs
                        if p.text.strip()
                    ]
                    if paragraphs:
                        slide_parts.append("\n".join(paragraphs))
                elif shape.has_table:
                    extracted = self._extract_table(shape.table, len(tables) + 1)
                    if extracted is not None:
                        table_meta, formatted_table = extracted
                        tables.append(table_meta)
                        slide_parts.append(formatted_table)

            slide_text = "\n\n".join(slide_parts).strip()
            if not slide_text:
                continue

            has_tables = len(tables) > 0
            source_kwargs: Dict[str, Any] = {
                "type": "pptx",
                "slide_number": slide_idx,
                "has_tables": has_tables,
            }
            if has_tables:
                source_kwargs["tables"] = tables
            if slide_title:
                source_kwargs["slide_title"] = slide_title

            sections.append(
                ExtractedSection(
                    section_index=len(sections) + 1,
                    content=slide_text,
                    source=SourceInfo(**source_kwargs),
                )
            )

        if not sections:
            raise AppError(
                code="NO_EXTRACTABLE_TEXT",
                message="PPTX presentation contains no extractable text.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        return ParsedDocument(
            file_type="pptx",
            total_slides=total_slides,
            total_sections=len(sections),
            document_metadata=document_metadata,
            sections=sections,
        )
