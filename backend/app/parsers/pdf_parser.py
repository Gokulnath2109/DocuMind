"""PDF document parser using PyMuPDF (fitz)."""

from pathlib import Path
from typing import Any, Dict, List

import fitz
from fastapi import status

from app.core.exceptions import AppError
from app.parsers.base_parser import BaseParser
from app.schemas.extraction import ExtractedSection, ParsedDocument, SourceInfo


class PdfParser(BaseParser):
    """Extracts page-by-page text and metadata from PDF documents."""

    @staticmethod
    def _extract_layout_lines(page: fitz.Page) -> List[Dict[str, Any]]:
        """Extract lightweight line-level font size, bold, and y-position hints."""
        layout: List[Dict[str, Any]] = []
        try:
            page_dict = page.get_text("dict")
        except Exception:
            return layout

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in spans).strip()
                if not line_text:
                    continue
                max_size = max(float(s.get("size", 0.0)) for s in spans)
                is_bold = any(
                    bool(int(s.get("flags", 0)) & 16)
                    or "bold" in str(s.get("font", "")).lower()
                    for s in spans
                )
                bbox = line.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                layout.append(
                    {
                        "text": line_text,
                        "font_size": round(max_size, 2),
                        "is_bold": is_bold,
                        "y0": round(float(bbox[1]), 1),
                    }
                )
        return layout

    def parse(self, file_path: Path) -> ParsedDocument:
        self.ensure_readable_file(file_path)

        try:
            doc = fitz.open(file_path)
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while opening PDF document.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except Exception as exc:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="PDF file is corrupted or cannot be opened.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        try:
            if doc.is_encrypted or doc.needs_pass:
                raise AppError(
                    code="ENCRYPTED_PDF",
                    message="Encrypted PDF documents are not supported for extraction.",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise AppError(
                    code="EMPTY_DOCUMENT",
                    message="PDF document contains no pages.",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            raw_meta = doc.metadata or {}
            document_metadata: Dict[str, Any] = {
                key: value.strip()
                for key, value in {
                    "title": raw_meta.get("title", ""),
                    "author": raw_meta.get("author", ""),
                    "subject": raw_meta.get("subject", ""),
                    "creator": raw_meta.get("creator", ""),
                }.items()
                if isinstance(value, str) and value.strip()
            }

            sections: List[ExtractedSection] = []
            for page_num in range(1, total_pages + 1):
                page = doc[page_num - 1]
                text = page.get_text("text").strip()
                if not text:
                    continue
                layout_lines = self._extract_layout_lines(page)
                sections.append(
                    ExtractedSection(
                        section_index=len(sections) + 1,
                        content=text,
                        source=SourceInfo(
                            type="pdf",
                            page_number=page_num,
                            layout_lines=layout_lines,
                        ),
                    )
                )

            if not sections:
                raise AppError(
                    code="NO_EXTRACTABLE_TEXT",
                    message=(
                        "No extractable text was found in this PDF. "
                        "It may be an image-only or scanned document."
                    ),
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            return ParsedDocument(
                file_type="pdf",
                total_pages=total_pages,
                total_sections=len(sections),
                document_metadata=document_metadata,
                sections=sections,
            )
        finally:
            doc.close()
