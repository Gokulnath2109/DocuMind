"""DOCX document parser using python-docx."""

from pathlib import Path
from typing import Any, Dict, List

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import status

from app.core.exceptions import AppError
from app.parsers.base_parser import BaseParser
from app.schemas.extraction import ExtractedSection, ParsedDocument, SourceInfo


class DocxParser(BaseParser):
    """Extracts paragraphs and tables in document order from DOCX files."""

    def parse(self, file_path: Path) -> ParsedDocument:
        self.ensure_readable_file(file_path)

        try:
            doc = Document(str(file_path))
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while opening DOCX document.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except Exception as exc:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="DOCX file is corrupted or cannot be parsed.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        props = doc.core_properties
        document_metadata: Dict[str, Any] = {
            key: value.strip()
            for key, value in {
                "title": props.title or "",
                "author": props.author or "",
                "subject": props.subject or "",
            }.items()
            if isinstance(value, str) and value.strip()
        }

        sections: List[ExtractedSection] = []
        paragraph_index = 0
        table_index = 0

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, doc)
                text = paragraph.text.strip()
                if not text:
                    continue
                paragraph_index += 1
                style_name = (
                    paragraph.style.name.strip()
                    if paragraph.style is not None and paragraph.style.name
                    else None
                )
                source_kwargs: Dict[str, Any] = {
                    "type": "docx",
                    "block_type": "paragraph",
                    "paragraph_index": paragraph_index,
                }
                if style_name:
                    source_kwargs["style_name"] = style_name
                sections.append(
                    ExtractedSection(
                        section_index=len(sections) + 1,
                        content=text,
                        source=SourceInfo(**source_kwargs),
                    )
                )
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows_data: List[List[str]] = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        rows_data.append(cells)
                if not rows_data:
                    continue
                table_index += 1
                formatted_table = "\n".join(" | ".join(r) for r in rows_data)
                sections.append(
                    ExtractedSection(
                        section_index=len(sections) + 1,
                        content=formatted_table,
                        source=SourceInfo(
                            type="docx",
                            block_type="table",
                            table_index=table_index,
                            row_count=len(rows_data),
                            rows=rows_data,
                        ),
                    )
                )

        if not sections:
            raise AppError(
                code="NO_EXTRACTABLE_TEXT",
                message="DOCX document contains no extractable paragraphs or tables.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        return ParsedDocument(
            file_type="docx",
            total_sections=len(sections),
            document_metadata=document_metadata,
            sections=sections,
        )
