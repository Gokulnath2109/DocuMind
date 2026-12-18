"""Factory mapping file extensions to their corresponding parser."""

from typing import Dict

from fastapi import status

from app.core.exceptions import AppError
from app.parsers.base_parser import BaseParser
from app.parsers.csv_parser import CsvParser
from app.parsers.docx_parser import DocxParser
from app.parsers.excel_parser import ExcelParser
from app.parsers.pdf_parser import PdfParser
from app.parsers.pptx_parser import PptxParser
from app.parsers.txt_parser import TxtParser

_PARSER_REGISTRY: Dict[str, BaseParser] = {
    ".pdf": PdfParser(),
    ".docx": DocxParser(),
    ".pptx": PptxParser(),
    ".txt": TxtParser(),
    ".csv": CsvParser(),
    ".xlsx": ExcelParser(),
    ".xls": ExcelParser(),
}


def get_parser(file_extension: str) -> BaseParser:
    """Return a parser instance for the given normalized file extension."""
    normalized = file_extension.lower().strip()
    if not normalized.startswith("."):
        normalized = f".{normalized}"

    parser = _PARSER_REGISTRY.get(normalized)
    if parser is None:
        raise AppError(
            code="UNSUPPORTED_FILE_TYPE",
            message=f"No parser is registered for '{normalized}' files.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return parser
