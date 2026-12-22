"""Comprehensive tests for Module 1: Document Intelligence."""

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from pptx import Presentation

from app.core.config import Settings, get_settings
from app.intelligence.content_classifier import classify_block_content
from app.intelligence.quality_analyzer import analyze_document_quality
from app.intelligence.structure_detector import detect_document_structure
from app.main import create_app
from app.parsers.docx_parser import DocxParser
from app.parsers.pdf_parser import PdfParser
from app.parsers.pptx_parser import PptxParser
from app.repositories.document_repository import JsonDocumentRepository
from app.repositories.extraction_repository import JsonExtractionRepository
from app.repositories.intelligence_repository import JsonDocumentIntelligenceRepository
from app.schemas.extraction import ExtractedSection, ExtractionResult, SourceInfo
from app.services.document_intelligence_service import DocumentIntelligenceService
from app.services.extraction_service import ExtractionService
from tests.conftest import apply_legacy_auth_and_db


def _make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_structure_pdf_with_chapters_sections_code_and_tables(tmp_path: Path) -> None:
    pdf_path = tmp_path / "structured.pdf"
    pdf_path.write_bytes(
        _make_pdf(
            [
                "Chapter 1 Variables\n\n1.1 Assignment\n\nA variable is a name that refers to a value.\n\n>>> x = 42\n>>> print(x)",
                "1.2 Tables\n\n| Name | Type |\n| --- | --- |\n| x | int |",
            ]
        )
    )
    parsed = PdfParser().parse(pdf_path)
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="structured.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=parsed.total_pages,
        total_sections=parsed.total_sections,
        document_metadata=parsed.document_metadata,
        sections=parsed.sections,
    )
    svc = DocumentIntelligenceService(JsonDocumentIntelligenceRepository(tmp_path / "intel"))
    structured = svc.analyze_extraction(ext)

    assert structured.total_chapters >= 1
    assert "Chapter 1 Variables" in structured.chapters
    assert any(b.metadata.structure_type == "code_block" for b in structured.blocks)
    assert any(b.metadata.content_type == "code_example" for b in structured.blocks)
    assert any(b.metadata.content_type == "definition" for b in structured.blocks)
    # Chapter/section inheritance
    code_blk = next(b for b in structured.blocks if b.metadata.structure_type == "code_block")
    assert code_blk.metadata.chapter == "Chapter 1 Variables"
    assert code_blk.metadata.section == "1.1 Assignment"
    assert code_blk.metadata.page_number == 1


def test_structure_pdf_without_explicit_headings_marks_no_invented_chapters(tmp_path: Path) -> None:
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="plain.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=3,
        total_sections=3,
        sections=[
            ExtractedSection(
                section_index=1,
                content="This is an ordinary prose paragraph describing general observations in plain text.",
                source=SourceInfo(type="pdf", page_number=1),
            ),
            ExtractedSection(
                section_index=2,
                content="Another paragraph continuing the discussion without any chapter or section headings.",
                source=SourceInfo(type="pdf", page_number=2),
            ),
            ExtractedSection(
                section_index=3,
                content="ok",
                source=SourceInfo(type="pdf", page_number=3),
            ),
        ],
    )
    svc = DocumentIntelligenceService(JsonDocumentIntelligenceRepository(tmp_path / "intel"))
    structured = svc.analyze_extraction(ext)
    assert structured.total_chapters == 0
    assert structured.total_sections == 0
    assert all(b.metadata.chapter is None for b in structured.blocks)
    assert any(b.metadata.structure_type == "unknown" for b in structured.blocks)
    assert any(i.issue_type == "missing_structure" for i in structured.quality_report.issues)


def test_structure_docx_hierarchy_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_paragraph("System Architecture Guide", style="Title")
    doc.add_paragraph("Chapter 1 Overview", style="Heading 1")
    doc.add_paragraph("1.1 Design Goals", style="Heading 2")
    doc.add_paragraph("DocuMind separates parsing from retrieval for modularity.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Module"
    tbl.cell(0, 1).text = "Role"
    tbl.cell(1, 0).text = "Intelligence"
    tbl.cell(1, 1).text = "Structure"
    doc.save(str(docx_path))

    parsed = DocxParser().parse(docx_path)
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="sample.docx",
        file_type="docx",
        extracted_at=datetime.now(timezone.utc),
        total_sections=parsed.total_sections,
        document_metadata=parsed.document_metadata,
        sections=parsed.sections,
    )
    title, blocks = detect_document_structure(ext)
    assert title == "System Architecture Guide"
    assert any(b.structure_type == "chapter" for b in blocks)
    assert any(b.structure_type == "section" for b in blocks)
    assert any(b.structure_type == "table" for b in blocks)
    para = next(b for b in blocks if b.structure_type == "paragraph")
    assert para.chapter == "Chapter 1 Overview"
    assert para.section == "1.1 Design Goals"


def test_structure_pptx_slides(tmp_path: Path) -> None:
    pptx_path = tmp_path / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "RAG Pipeline Overview"
    slide.placeholders[1].text = "Vector retrieval finds relevant passages."
    prs.save(str(pptx_path))

    parsed = PptxParser().parse(pptx_path)
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="deck.pptx",
        file_type="pptx",
        extracted_at=datetime.now(timezone.utc),
        total_slides=parsed.total_slides,
        total_sections=parsed.total_sections,
        document_metadata=parsed.document_metadata,
        sections=parsed.sections,
    )
    title, blocks = detect_document_structure(ext)
    assert title == "RAG Pipeline Overview"
    assert any(b.slide_number == 1 and b.structure_type == "paragraph" for b in blocks)


def test_content_classification_all_categories() -> None:
    assert classify_block_content("A variable is a name that refers to a value.", "paragraph")[0] == "definition"
    assert classify_block_content(
        "When you assign a new value to an existing variable, Python updates the reference to point to the new object.",
        "paragraph",
    )[0] == "explanation"
    assert classify_block_content(">>> x = 10\n>>> print(x)", "code_block")[0] == "code_example"
    assert classify_block_content("Exercise 2.2. Compute the volume of a sphere.", "paragraph")[0] == "exercise"
    assert classify_block_content("variable: A name that refers to a value.", "paragraph")[0] == "reference"
    assert classify_block_content("2.3 Expressions . . . . . . . . . 13", "paragraph")[0] == "navigation"
    assert classify_block_content("Preface\nI wrote this book to teach problem solving.", "paragraph", page_number=4)[0] == "front_matter"
    assert classify_block_content("In conclusion, modular pipelines improve maintainability.", "paragraph")[0] == "conclusion"
    assert classify_block_content("...", "unknown")[0] == "unknown"


def test_metadata_missing_page_and_preservation(tmp_path: Path) -> None:
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="notes.txt",
        file_type="txt",
        extracted_at=datetime.now(timezone.utc),
        total_sections=1,
        sections=[
            ExtractedSection(
                section_index=1,
                content="Plain text note without page number or heading.",
                source=SourceInfo(type="txt", line_start=1, line_end=1, encoding="utf-8"),
            )
        ],
    )
    svc = DocumentIntelligenceService(JsonDocumentIntelligenceRepository(tmp_path / "intel"))
    structured = svc.analyze_extraction(ext)
    meta = structured.blocks[0].metadata
    assert meta.page_number is None
    assert meta.chapter is None
    assert meta.extra.get("line_start") == 1
    assert meta.extra.get("encoding") == "utf-8"


def test_quality_analysis_detects_all_issues_without_deleting_content(tmp_path: Path) -> None:
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="noisy.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=5,
        total_sections=4,
        sections=[
            ExtractedSection(
                section_index=1,
                content="DocuMind Header 1\n\n2.1 Overview . . . . . . . . 5\n\nDocuMind Footer 1",
                source=SourceInfo(type="pdf", page_number=1),
            ),
            ExtractedSection(
                section_index=2,
                content="DocuMind Header 2\n\nThis paragraph is duplicated verbatim across pages in the document.\n\nDocuMind Footer 2",
                source=SourceInfo(type="pdf", page_number=2),
            ),
            ExtractedSection(
                section_index=3,
                content="DocuMind Header 3\n\nThis paragraph is duplicated verbatim across pages in the document.\n\nDocuMind Footer 3",
                source=SourceInfo(type="pdf", page_number=3),
            ),
            ExtractedSection(
                section_index=4,
                content="Garbled text \ufffd\ufffd\ufffd\ufffd\n\nhi\n\n" + ("x " * 400),
                source=SourceInfo(type="pdf", page_number=5),
            ),
        ],
    )
    svc = DocumentIntelligenceService(JsonDocumentIntelligenceRepository(tmp_path / "intel"))
    structured = svc.analyze_extraction(ext)
    qr = structured.quality_report
    issue_types = {i.issue_type for i in qr.issues}

    assert 4 in qr.empty_pages
    assert "empty_page" in issue_types
    assert "repeated_header_footer" in issue_types
    assert "duplicate_content" in issue_types
    assert "navigation_only_page" in issue_types
    assert "short_block" in issue_types
    assert "garbled_text" in issue_types
    assert qr.error_count >= 1
    assert qr.warning_count >= 4
    # No content silently deleted
    assert structured.total_blocks >= 8


def test_optional_intelligence_failure_does_not_break_extraction(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    doc_repo = JsonDocumentRepository(settings.metadata_file)
    ext_repo = JsonExtractionRepository(settings.extractions_dir)

    pdf_path = settings.documents_dir / "sample.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(_make_pdf(["A variable is a name that refers to a value."]))

    from app.schemas.document import DocumentMetadata
    doc_id = str(uuid.uuid4())
    doc_repo.create(
        DocumentMetadata(
            document_id=doc_id,
            original_filename="sample.pdf",
            stored_filename="sample.pdf",
            file_extension=".pdf",
            mime_type="application/pdf",
            file_size=pdf_path.stat().st_size,
            storage_path=str(pdf_path),
            upload_timestamp=datetime.now(timezone.utc),
            processing_status="uploaded",
        )
    )

    class _FailingIntel:
        def analyze_extraction(self, extraction: Any) -> Any:
            raise RuntimeError("Simulated intelligence failure")

    ext_svc = ExtractionService(
        settings=settings,
        document_repository=doc_repo,
        extraction_repository=ext_repo,
        intelligence_service=_FailingIntel(),  # type: ignore[arg-type]
    )
    result = ext_svc.extract_document(doc_id)
    assert result.extraction_status == "completed"
    assert doc_repo.get_by_id(doc_id).processing_status == "extracted"


def test_api_document_intelligence_endpoints(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    apply_legacy_auth_and_db(app, tmp_path)

    pdf_bytes = _make_pdf(["Chapter 1 Intro\n\nA variable is a name that refers to a value."])
    with TestClient(app) as tc:
        up = tc.post(
            "/api/documents/upload",
            files={"file": ("intro.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        assert up.status_code == 201
        doc_id = up.json()["document"]["document_id"]

        ext = tc.post(f"/api/documents/{doc_id}/extract")
        assert ext.status_code == 200

        detail = tc.get(f"/api/documents/{doc_id}")
        assert detail.status_code == 200
        intel_summary = detail.json().get("intelligence")
        assert intel_summary is not None
        assert intel_summary["total_chapters"] >= 1

        full = tc.get(f"/api/documents/{doc_id}/intelligence")
        assert full.status_code == 200
        assert full.json()["document_id"] == doc_id
        assert len(full.json()["blocks"]) >= 1


def test_regression_chapter_and_section_false_positive_rejection() -> None:
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="book.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=5,
        total_sections=5,
        sections=[
            ExtractedSection(
                section_index=1,
                content="9 Washburn Ave\n\nPreface\n\nChapter 12 (written by David Sumpter) discusses ethics.",
                source=SourceInfo(
                    type="pdf",
                    page_number=1,
                    layout_lines=[
                        {"text": "9 Washburn Ave", "font_size": 10.0, "is_bold": False, "y0": 50.0},
                        {"text": "Preface", "font_size": 16.0, "is_bold": True, "y0": 90.0},
                        {"text": "Chapter 12 (written by David Sumpter) discusses ethics.", "font_size": 11.0, "is_bold": False, "y0": 130.0},
                    ],
                ),
            ),
            ExtractedSection(
                section_index=2,
                content="Chapter 8. Categorical input variables can be handled later.\n\nChapter 1, and he initiated discussion.\n\nChapter 4.",
                source=SourceInfo(
                    type="pdf",
                    page_number=2,
                    layout_lines=[
                        {"text": "Chapter 8. Categorical input variables can be handled later.", "font_size": 11.0, "is_bold": False, "y0": 70.0},
                        {"text": "Chapter 1, and he initiated discussion.", "font_size": 11.0, "is_bold": False, "y0": 100.0},
                        {"text": "Chapter 4.", "font_size": 11.0, "is_bold": False, "y0": 130.0},
                    ],
                ),
            ),
            ExtractedSection(
                section_index=3,
                content="Contents\n\n1.1 What is a program? . . . . . . . 1\n\n11.1 Defining the ML Problem . . . . . 287",
                source=SourceInfo(type="pdf", page_number=3),
            ),
            ExtractedSection(
                section_index=4,
                content="Chapter 2\nVariables, expressions and\nstatements\n\n2.1\nAssignment statements\n\n32.23 km/h, 12.50 km/h, 42.85 km/h\n\n4.5 5 5.5 6 6.5 7 0 0.5 1\n\nChapter 7.\n6Since neither depends on data\n\nChapter 3. First, the function was assumed to be linear in the model parameters,\n\n2.7 A region partition, where each region cor-",
                source=SourceInfo(
                    type="pdf",
                    page_number=4,
                    layout_lines=[
                        {"text": "Chapter 2", "font_size": 18.0, "is_bold": True, "y0": 60.0},
                        {"text": "Variables, expressions and", "font_size": 18.0, "is_bold": True, "y0": 82.0},
                        {"text": "statements", "font_size": 18.0, "is_bold": True, "y0": 104.0},
                        {"text": "2.1", "font_size": 14.0, "is_bold": True, "y0": 140.0},
                        {"text": "Assignment statements", "font_size": 14.0, "is_bold": True, "y0": 160.0},
                        {"text": "32.23 km/h, 12.50 km/h, 42.85 km/h", "font_size": 11.0, "is_bold": False, "y0": 200.0},
                        {"text": "4.5 5 5.5 6 6.5 7 0 0.5 1", "font_size": 10.0, "is_bold": False, "y0": 230.0},
                        {"text": "Chapter 7.", "font_size": 8.9, "is_bold": False, "y0": 260.0},
                        {"text": "6Since neither depends on data", "font_size": 8.9, "is_bold": False, "y0": 272.0},
                        {"text": "Chapter 3. First, the function was assumed to be linear in the model parameters,", "font_size": 11.0, "is_bold": True, "y0": 290.0},
                        {"text": "2.7 A region partition, where each region cor-", "font_size": 10.5, "is_bold": True, "y0": 320.0},
                    ],
                ),
            ),
            ExtractedSection(
                section_index=5,
                content="3 Ensemble Methods\n\n3 Ensemble Methods",
                source=SourceInfo(
                    type="pdf",
                    page_number=5,
                    layout_lines=[
                        {"text": "3 Ensemble Methods", "font_size": 19.0, "is_bold": True, "y0": 60.0},
                        {"text": "3 Ensemble Methods", "font_size": 10.9, "is_bold": False, "y0": 20.0},
                    ],
                ),
            ),
        ],
    )
    _, blocks = detect_document_structure(ext)
    chapters = [b.text for b in blocks if b.structure_type == "chapter"]
    sections = [b.text for b in blocks if b.structure_type == "section"]

    assert chapters == ["Chapter 2 Variables, expressions and statements", "3 Ensemble Methods"]
    assert sections == ["2.1 Assignment statements"]
    # False preface/TOC blocks must not inherit into Chapter 2
    p4_blocks = [b for b in blocks if b.page_number == 4]
    assert all(b.chapter == "Chapter 2 Variables, expressions and statements" for b in p4_blocks)
    assert p4_blocks[-1].section == "2.1 Assignment statements"


def test_regression_classification_definitions_preface_toc_and_syntax_error() -> None:
    assert classify_block_content("A variable is a name that refers to a value.", "paragraph")[0] == "definition"
    assert classify_block_content("Regression means that the output is numerical.", "paragraph")[0] == "definition"
    assert classify_block_content("What happened next is the cool part. Jeff Elkner adopted my book.", "paragraph")[0] != "definition"
    assert classify_block_content("The reason for this distinction is that regression and classification differ.", "paragraph")[0] != "definition"
    assert classify_block_content("What happened next is the cool part.", "paragraph", chapter=None, heading="Preface")[0] == "front_matter"
    assert classify_block_content("SyntaxError: invalid syntax", "paragraph")[0] == "code_example"
    assert classify_block_content("11.1 Defining the Machine Learning Problem . . . .", "paragraph", heading=None)[0] == "navigation"


def test_regression_quality_analyzer_math_symbols_copyright_and_chapter_opener(tmp_path: Path) -> None:
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="math_book.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=5,
        total_sections=5,
        sections=[
            ExtractedSection(
                section_index=p,
                content=(
                    f"Chapter {p} Linear Models\n\n"
                    f"We minimize ∑ (yᵢ - αxᵢ - β)² for x ∈ ℝⁿ.\n\n"
                    "This material is published by Cambridge University Press. Personal use only."
                ),
                source=SourceInfo(type="pdf", page_number=p),
            )
            for p in range(1, 4)
        ] + [
            ExtractedSection(
                section_index=4,
                content="1.1 Intro . . . . 1\n\n1.2 Methods . . . . 5",
                source=SourceInfo(type="pdf", page_number=4),
            )
        ],
    )
    svc = DocumentIntelligenceService(JsonDocumentIntelligenceRepository(tmp_path / "intel"))
    structured = svc.analyze_extraction(ext)
    qr = structured.quality_report

    assert qr.garbled_block_count == 0
    assert qr.duplicate_block_count == 0  # repeated copyright footer excluded from duplicates
    assert 4 in qr.navigation_pages
    assert 1 not in qr.navigation_pages and 2 not in qr.navigation_pages


def test_regression_math_ellipses_do_not_trigger_toc_suppression() -> None:
    ext = ExtractionResult(
        document_id=str(uuid.uuid4()),
        filename="ml_math.pdf",
        file_type="pdf",
        extracted_at=datetime.now(timezone.utc),
        total_pages=4,
        total_sections=4,
        sections=[
            ExtractedSection(
                section_index=1,
                content=(
                    "1.1 Intro . . . . . . 1\n"
                    "6.1 The Neural Network Model . . . . . . 143\n"
                    "8.1 Creating Features . . . . . . 199"
                ),
                source=SourceInfo(type="pdf", page_number=1),
            ),
            ExtractedSection(
                section_index=2,
                content=(
                    "5 Learning Parametric Models\n\n"
                    "Consider inputs x1, ..., xn and weights w1, ..., wn.\n"
                    "This section introduces parametric models for regression.\n"
                    "Each parameter is estimated from observed training samples.\n"
                    "We evaluate generalization using held-out validation data."
                ),
                source=SourceInfo(
                    type="pdf",
                    page_number=2,
                    layout_lines=[
                        {"text": "5 Learning Parametric Models", "font_size": 19.4, "is_bold": True, "y0": 100.0},
                        {"text": "Consider inputs x1, ..., xn and weights w1, ..., wn.", "font_size": 11.0, "is_bold": False, "y0": 140.0},
                        {"text": "This section introduces parametric models for regression.", "font_size": 11.0, "is_bold": False, "y0": 154.0},
                        {"text": "Each parameter is estimated from observed training samples.", "font_size": 11.0, "is_bold": False, "y0": 168.0},
                        {"text": "We evaluate generalization using held-out validation data.", "font_size": 11.0, "is_bold": False, "y0": 182.0},
                    ],
                ),
            ),
            ExtractedSection(
                section_index=3,
                content=(
                    "6 Neural Networks and Deep Learning\n\n"
                    "We stack layers z1, . . ., zL and activations a1, ..., aL.\n\n"
                    "6.1 The Neural Network Model\n\n"
                    "6.2 Training a Neural Network"
                ),
                source=SourceInfo(
                    type="pdf",
                    page_number=3,
                    layout_lines=[
                        {"text": "6 Neural Networks and Deep Learning", "font_size": 19.4, "is_bold": True, "y0": 136.0},
                        {"text": "We stack layers z1, . . ., zL and activations a1, ..., aL.", "font_size": 11.0, "is_bold": False, "y0": 176.0},
                        {"text": "6.1 The Neural Network Model", "font_size": 14.0, "is_bold": True, "y0": 210.0},
                        {"text": "6.2 Training a Neural Network", "font_size": 14.0, "is_bold": True, "y0": 250.0},
                    ],
                ),
            ),
            ExtractedSection(
                section_index=4,
                content=(
                    "8 Non-linear Input Transformations\n"
                    "and Kernels\n\n"
                    "For feature maps phi(x1), ..., phi(xn) and k(x1, . . ., xn).\n\n"
                    "8.1 Creating Features by Non-linear Input Transformations"
                ),
                source=SourceInfo(
                    type="pdf",
                    page_number=4,
                    layout_lines=[
                        {"text": "8 Non-linear Input Transformations", "font_size": 19.4, "is_bold": True, "y0": 138.0},
                        {"text": "and Kernels", "font_size": 19.4, "is_bold": True, "y0": 163.0},
                        {"text": "For feature maps phi(x1), ..., phi(xn) and k(x1, . . ., xn).", "font_size": 11.0, "is_bold": False, "y0": 208.0},
                        {"text": "8.1 Creating Features by Non-linear Input Transformations", "font_size": 14.0, "is_bold": True, "y0": 248.0},
                    ],
                ),
            ),
        ],
    )
    _, blocks = detect_document_structure(ext)
    chapters = [b.text for b in blocks if b.structure_type == "chapter"]
    sections = [b.text for b in blocks if b.structure_type == "section"]

    assert chapters == [
        "5 Learning Parametric Models",
        "6 Neural Networks and Deep Learning",
        "8 Non-linear Input Transformations and Kernels",
    ]
    assert sections == [
        "6.1 The Neural Network Model",
        "6.2 Training a Neural Network",
        "8.1 Creating Features by Non-linear Input Transformations",
    ]
    # Page 1 TOC must not pollute chapters/sections; pages 3 & 4 must inherit Chapters 6 & 8
    assert all(b.chapter is None and b.section is None for b in blocks if b.page_number == 1)
    p3_secs = [b for b in blocks if b.page_number == 3 and b.structure_type == "section"]
    assert all(b.chapter == "6 Neural Networks and Deep Learning" for b in p3_secs)
    p4_secs = [b for b in blocks if b.page_number == 4 and b.structure_type == "section"]
    assert all(b.chapter == "8 Non-linear Input Transformations and Kernels" for b in p4_secs)
