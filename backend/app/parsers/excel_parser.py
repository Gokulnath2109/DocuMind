"""Excel (.xlsx and .xls) workbook parser."""

from pathlib import Path
from typing import Any, List, Tuple

import openpyxl
import xlrd
from fastapi import status

from app.core.exceptions import AppError
from app.parsers._tabular import normalize_table_rows
from app.parsers.base_parser import BaseParser
from app.schemas.extraction import ExtractedSection, ParsedDocument, SourceInfo


class ExcelParser(BaseParser):
    """Extracts worksheets, rows, headers, and cell values from XLSX and XLS files."""

    def parse(self, file_path: Path) -> ParsedDocument:
        self.ensure_readable_file(file_path)
        ext = file_path.suffix.lower()

        if ext == ".xlsx":
            return self._parse_xlsx(file_path)
        if ext == ".xls":
            return self._parse_xls(file_path)

        raise AppError(
            code="UNSUPPORTED_FILE_TYPE",
            message=f"Unsupported Excel format: {ext}.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    def _parse_xlsx(self, file_path: Path) -> ParsedDocument:
        try:
            workbook = openpyxl.load_workbook(
                filename=str(file_path),
                read_only=True,
                data_only=True,
            )
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while opening XLSX workbook.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except Exception as exc:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="XLSX workbook is corrupted or cannot be opened.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        try:
            sheet_names = list(workbook.sheetnames)
            if not sheet_names:
                raise AppError(
                    code="EMPTY_DOCUMENT",
                    message="XLSX workbook contains no worksheets.",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            sections: List[ExtractedSection] = []
            for sheet_idx, sheet_name in enumerate(sheet_names, start=1):
                sheet = workbook[sheet_name]
                raw_rows: List[Tuple[int, List[Any]]] = []
                for row_num, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                    cells = list(row)
                    if any(c is not None and str(c).strip() for c in cells):
                        raw_rows.append((row_num, cells))

                headers, structured = normalize_table_rows(raw_rows)
                for row_num, row_dict, formatted in structured:
                    sections.append(
                        ExtractedSection(
                            section_index=len(sections) + 1,
                            content=formatted,
                            source=SourceInfo(
                                type="excel",
                                sheet_name=sheet_name,
                                sheet_index=sheet_idx,
                                row_number=row_num,
                                headers=headers,
                                row_data=row_dict,
                            ),
                        )
                    )

            if not sections:
                raise AppError(
                    code="NO_EXTRACTABLE_TEXT",
                    message="Excel workbook contains no non-empty worksheet data.",
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                )

            return ParsedDocument(
                file_type="xlsx",
                total_sheets=len(sheet_names),
                total_sections=len(sections),
                document_metadata={"sheet_names": sheet_names},
                sections=sections,
            )
        finally:
            workbook.close()

    def _parse_xls(self, file_path: Path) -> ParsedDocument:
        try:
            workbook = xlrd.open_workbook(filename=str(file_path))
        except PermissionError as exc:
            raise AppError(
                code="FILE_PERMISSION_ERROR",
                message="Permission denied while opening XLS workbook.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            ) from exc
        except Exception as exc:
            raise AppError(
                code="EXTRACTION_FAILED",
                message="XLS workbook is corrupted or cannot be opened.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            ) from exc

        sheet_names = workbook.sheet_names()
        if not sheet_names:
            raise AppError(
                code="EMPTY_DOCUMENT",
                message="XLS workbook contains no worksheets.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        sections: List[ExtractedSection] = []
        for sheet_idx, sheet_name in enumerate(sheet_names, start=1):
            sheet = workbook.sheet_by_index(sheet_idx - 1)
            raw_rows: List[Tuple[int, List[Any]]] = []
            for r in range(sheet.nrows):
                cells = [sheet.cell_value(r, c) for c in range(sheet.ncols)]
                if any(c is not None and str(c).strip() for c in cells):
                    raw_rows.append((r + 1, cells))

            headers, structured = normalize_table_rows(raw_rows)
            for row_num, row_dict, formatted in structured:
                sections.append(
                    ExtractedSection(
                        section_index=len(sections) + 1,
                        content=formatted,
                        source=SourceInfo(
                            type="excel",
                            sheet_name=sheet_name,
                            sheet_index=sheet_idx,
                            row_number=row_num,
                            headers=headers,
                            row_data=row_dict,
                        ),
                    )
                )

        if not sections:
            raise AppError(
                code="NO_EXTRACTABLE_TEXT",
                message="Excel workbook contains no non-empty worksheet data.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        return ParsedDocument(
            file_type="xls",
            total_sheets=len(sheet_names),
            total_sections=len(sections),
            document_metadata={"sheet_names": sheet_names},
            sections=sections,
        )
