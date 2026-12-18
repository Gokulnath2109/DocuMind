"""Unit tests for each modular document parser and parser factory."""

from pathlib import Path

import fitz
import openpyxl
import pytest
from docx import Document as DocxDocument
from pptx import Presentation

from app.core.exceptions import AppError
from app.parsers.csv_parser import CsvParser
from app.parsers.docx_parser import DocxParser
from app.parsers.excel_parser import ExcelParser
from app.parsers.parser_factory import get_parser
from app.parsers.pdf_parser import PdfParser
from app.parsers.pptx_parser import PptxParser
from app.parsers.txt_parser import TxtParser


def _make_pdf(path: Path, pages: list[str], title: str = "") -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if title:
        doc.set_metadata({"title": title, "author": "DocuMind"})
    doc.save(str(path))
    doc.close()
    return path


def _make_docx(path: Path, paragraphs: list[str], tables: list[list[list[str]]] | None = None) -> Path:
    doc = DocxDocument()
    doc.core_properties.title = "Docx Title"
    doc.core_properties.author = "Alice"
    for p in paragraphs:
        doc.add_paragraph(p)
    for tbl_data in tables or []:
        table = doc.add_table(rows=len(tbl_data), cols=len(tbl_data[0]))
        for r_idx, row in enumerate(tbl_data):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    doc.save(str(path))
    return path


def _make_pptx(path: Path, slides_spec: list[dict]) -> Path:
    prs = Presentation()
    prs.core_properties.title = "Deck Title"
    for spec in slides_spec:
        layout = prs.slide_layouts[1] if spec.get("title") or spec.get("body") else prs.slide_layouts[6]
        slide = prs.slides.add_slide(layout)
        if spec.get("title") and slide.shapes.title:
            slide.shapes.title.text = spec["title"]
        if spec.get("body") and len(slide.placeholders) > 1:
            slide.placeholders[1].text = spec["body"]
        tables_to_add = list(spec.get("tables", []))
        if spec.get("table"):
            tables_to_add.append(spec["table"])
        for t_idx, rows in enumerate(tables_to_add):
            shape = slide.shapes.add_table(
                len(rows),
                len(rows[0]),
                100000,
                100000 + t_idx * 1200000,
                4000000,
                1000000,
            )
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    shape.table.cell(r_idx, c_idx).text = val
    prs.save(str(path))
    return path


def _make_xlsx(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = openpyxl.Workbook()
    default_ws = wb.active
    first = True
    for name, rows in sheets.items():
        ws = default_ws if first else wb.create_sheet(title=name)
        if first:
            ws.title = name
            first = False
        for row in rows:
            ws.append(row)
    wb.save(str(path))
    wb.close()
    return path


# ---------------------------------------------------------------------------
# Normal cases
# ---------------------------------------------------------------------------


def test_pdf_parser_multipage_preserves_page_numbers_and_metadata(tmp_path: Path) -> None:
    pdf_path = _make_pdf(
        tmp_path / "multi.pdf",
        ["First page content", "Second page content", "Third page content"],
        title="Annual Report",
    )
    result = PdfParser().parse(pdf_path)

    assert result.file_type == "pdf"
    assert result.total_pages == 3
    assert result.total_sections == 3
    assert result.document_metadata["title"] == "Annual Report"
    assert [s.source.page_number for s in result.sections] == [1, 2, 3]
    assert "Second page content" in result.sections[1].content


def test_docx_parser_preserves_paragraphs_and_tables_in_order(tmp_path: Path) -> None:
    docx_path = _make_docx(
        tmp_path / "combo.docx",
        ["Intro paragraph", "Second paragraph"],
        tables=[[["Metric", "Value"], ["Accuracy", "99%"]]],
    )
    result = DocxParser().parse(docx_path)

    assert result.file_type == "docx"
    assert result.total_sections == 3
    assert result.document_metadata["title"] == "Docx Title"
    assert result.sections[0].source.block_type == "paragraph"
    assert result.sections[0].source.paragraph_index == 1
    assert result.sections[1].source.paragraph_index == 2
    assert result.sections[2].source.block_type == "table"
    assert result.sections[2].source.table_index == 1
    assert "Accuracy | 99%" in result.sections[2].content


def test_pptx_parser_multislide_with_shapes_and_tables(tmp_path: Path) -> None:
    pptx_path = _make_pptx(
        tmp_path / "slides.pptx",
        [
            {"title": "Slide One", "body": "Overview text"},
            {"title": "Slide Two", "table": [["ColA", "ColB"], ["1", "2"]]},
        ],
    )
    result = PptxParser().parse(pptx_path)

    assert result.file_type == "pptx"
    assert result.total_slides == 2
    assert result.total_sections == 2
    assert result.sections[0].source.slide_number == 1
    assert result.sections[1].source.slide_number == 2
    assert result.sections[1].source.has_tables is True
    assert "ColA | ColB" in result.sections[1].content


def test_txt_parser_multiline_unicode_and_line_ranges(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Line 1 café\nLine 2 naïve\n\nLine 4 résumé\n", encoding="utf-8")

    result = TxtParser().parse(txt_path)
    assert result.file_type == "txt"
    assert result.total_sections == 2
    assert result.sections[0].source.line_start == 1
    assert result.sections[0].source.line_end == 2
    assert result.sections[1].source.line_start == 4
    assert result.sections[1].source.line_end == 4
    assert result.sections[0].source.encoding == "utf-8"
    assert "café" in result.sections[0].content


def test_csv_parser_headers_rows_and_missing_values(tmp_path: Path) -> None:
    csv_path = tmp_path / "items.csv"
    csv_path.write_text("name,role,notes\nAlice,Engineer,\nBob,Analyst,Lead\n", encoding="utf-8")

    result = CsvParser().parse(csv_path)
    assert result.file_type == "csv"
    assert result.total_sections == 2
    assert result.sections[0].source.row_number == 2
    assert result.sections[0].source.headers == ["name", "role", "notes"]
    assert result.sections[0].source.row_data == {"name": "Alice", "role": "Engineer", "notes": ""}
    assert result.sections[1].source.row_number == 3
    assert "notes: Lead" in result.sections[1].content


def test_excel_parser_multisheet_and_empty_sheet(tmp_path: Path) -> None:
    xlsx_path = _make_xlsx(
        tmp_path / "book.xlsx",
        {
            "Sales": [["Region", "Revenue"], ["North", 1000], ["South", 2000]],
            "EmptySheet": [],
            "Costs": [["Item", "Amount"], ["Hosting", 250]],
        },
    )
    result = ExcelParser().parse(xlsx_path)

    assert result.file_type == "xlsx"
    assert result.total_sheets == 3
    assert result.total_sections == 3
    assert result.sections[0].source.sheet_name == "Sales"
    assert result.sections[0].source.sheet_index == 1
    assert result.sections[0].source.row_number == 2
    assert result.sections[2].source.sheet_name == "Costs"
    assert result.sections[2].source.sheet_index == 3


# ---------------------------------------------------------------------------
# Edge & Failure cases
# ---------------------------------------------------------------------------


def test_pdf_image_only_raises_no_extractable_text(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "blank.pdf", ["", "   "])
    with pytest.raises(AppError) as exc_info:
        PdfParser().parse(pdf_path)
    assert exc_info.value.code == "NO_EXTRACTABLE_TEXT"
    assert exc_info.value.status_code == 422


def test_docx_without_paragraphs_table_only_succeeds_and_empty_fails(tmp_path: Path) -> None:
    table_only = _make_docx(tmp_path / "table_only.docx", [], tables=[[["A", "B"], ["1", "2"]]])
    res = DocxParser().parse(table_only)
    assert res.total_sections == 1

    empty_docx = _make_docx(tmp_path / "empty.docx", [])
    with pytest.raises(AppError) as exc_info:
        DocxParser().parse(empty_docx)
    assert exc_info.value.code == "NO_EXTRACTABLE_TEXT"


def test_pptx_empty_slides_raises_no_extractable_text(tmp_path: Path) -> None:
    pptx_path = _make_pptx(tmp_path / "empty_slides.pptx", [{}])
    with pytest.raises(AppError) as exc_info:
        PptxParser().parse(pptx_path)
    assert exc_info.value.code == "NO_EXTRACTABLE_TEXT"


def test_whitespace_and_empty_files_fail(tmp_path: Path) -> None:
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_bytes(b"")
    with pytest.raises(AppError) as e1:
        TxtParser().parse(empty_txt)
    assert e1.value.code == "EMPTY_DOCUMENT"

    ws_txt = tmp_path / "ws.txt"
    ws_txt.write_text("   \n\t  \n", encoding="utf-8")
    with pytest.raises(AppError) as e2:
        TxtParser().parse(ws_txt)
    assert e2.value.code == "NO_EXTRACTABLE_TEXT"


def test_corrupted_files_and_invalid_csv_encoding(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\ncorrupted bytes")
    with pytest.raises(AppError):
        PdfParser().parse(bad_pdf)

    bad_docx = tmp_path / "bad.docx"
    bad_docx.write_bytes(b"not a zip")
    with pytest.raises(AppError):
        DocxParser().parse(bad_docx)

    bad_pptx = tmp_path / "bad.pptx"
    bad_pptx.write_bytes(b"not a zip")
    with pytest.raises(AppError):
        PptxParser().parse(bad_pptx)

    bad_xlsx = tmp_path / "bad.xlsx"
    bad_xlsx.write_bytes(b"not an xlsx")
    with pytest.raises(AppError):
        ExcelParser().parse(bad_xlsx)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_bytes(b"\xff\xfe\x00\x00invalid")
    with pytest.raises(AppError):
        CsvParser().parse(bad_csv)


def test_large_valid_txt_within_limit(tmp_path: Path) -> None:
    large_txt = tmp_path / "large.txt"
    large_txt.write_text("\n".join(f"Paragraph line {i}" for i in range(5000)), encoding="utf-8")
    result = TxtParser().parse(large_txt)
    assert result.total_sections == 1
    assert result.sections[0].source.line_start == 1
    assert result.sections[0].source.line_end == 5000


def test_parser_factory_unsupported_extension_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AppError) as exc_info:
        get_parser(".json")
    assert exc_info.value.code == "UNSUPPORTED_FILE_TYPE"

    with pytest.raises(AppError) as missing_exc:
        PdfParser().parse(tmp_path / "missing.pdf")
    assert missing_exc.value.code == "DOCUMENT_FILE_MISSING"


def test_pptx_slide_without_tables_omits_table_metadata(tmp_path: Path) -> None:
    pptx_path = _make_pptx(
        tmp_path / "no_tables.pptx",
        [{"title": "Intro", "body": "Plain slide text"}],
    )
    result = PptxParser().parse(pptx_path)

    assert result.total_slides == 1
    source_dict = result.sections[0].source.model_dump()
    assert source_dict["type"] == "pptx"
    assert source_dict["slide_number"] == 1
    assert source_dict["has_tables"] is False
    assert "tables" not in source_dict
    assert "Plain slide text" in result.sections[0].content


def test_pptx_single_table_with_empty_cells_preserves_structure(tmp_path: Path) -> None:
    pptx_path = _make_pptx(
        tmp_path / "single_table.pptx",
        [
            {
                "title": "Benchmark",
                "table": [
                    ["Paper Title", "Methodology", "Dataset", "Accuracy"],
                    ["Paper A", "CNN", "", "95%"],
                    ["", "Transformer", "ImageNet", "98%"],
                ],
            }
        ],
    )
    result = PptxParser().parse(pptx_path)

    assert result.total_sections == 1
    sec = result.sections[0]
    assert "Paper Title | Methodology | Dataset | Accuracy" in sec.content
    assert "Paper A | CNN |  | 95%" in sec.content

    source_dict = sec.source.model_dump()
    assert source_dict["has_tables"] is True
    assert len(source_dict["tables"]) == 1
    tbl = source_dict["tables"][0]
    assert tbl["table_index"] == 1
    assert tbl["row_count"] == 3
    assert tbl["column_count"] == 4
    assert tbl["rows"] == [
        ["Paper Title", "Methodology", "Dataset", "Accuracy"],
        ["Paper A", "CNN", "", "95%"],
        ["", "Transformer", "ImageNet", "98%"],
    ]


def test_pptx_multiple_tables_on_same_slide_and_across_slides(tmp_path: Path) -> None:
    pptx_path = _make_pptx(
        tmp_path / "multi_tables.pptx",
        [
            {"title": "Overview", "body": "No tables here"},
            {
                "title": "Results",
                "tables": [
                    [["Metric", "Score"], ["F1", "0.91"]],
                    [["Model", "Params", "Latency"], ["Small", "22M", "12ms"], ["Base", "110M", "34ms"]],
                ],
            },
            {
                "title": "Summary",
                "table": [["Stage", "Status"], ["Parsing", "Done"]],
            },
        ],
    )
    result = PptxParser().parse(pptx_path)

    assert result.total_slides == 3
    assert result.total_sections == 3
    assert [s.source.slide_number for s in result.sections] == [1, 2, 3]

    s1 = result.sections[0].source.model_dump()
    assert s1["has_tables"] is False
    assert "tables" not in s1

    s2 = result.sections[1].source.model_dump()
    assert s2["has_tables"] is True
    assert len(s2["tables"]) == 2
    assert s2["tables"][0] == {
        "table_index": 1,
        "row_count": 2,
        "column_count": 2,
        "rows": [["Metric", "Score"], ["F1", "0.91"]],
    }
    assert s2["tables"][1] == {
        "table_index": 2,
        "row_count": 3,
        "column_count": 3,
        "rows": [
            ["Model", "Params", "Latency"],
            ["Small", "22M", "12ms"],
            ["Base", "110M", "34ms"],
        ],
    }

    s3 = result.sections[2].source.model_dump()
    assert s3["has_tables"] is True
    assert len(s3["tables"]) == 1
    assert s3["tables"][0]["table_index"] == 1
    assert s3["tables"][0]["rows"] == [["Stage", "Status"], ["Parsing", "Done"]]
