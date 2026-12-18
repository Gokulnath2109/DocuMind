"""Unit tests for text cleaning, chunking, metadata preservation, and table handling."""

from datetime import datetime, timezone

from app.core.chunker import DocumentChunker, estimate_token_count
from app.core.text_cleaner import clean_text
from app.schemas.chunk import ChunkingConfig
from app.schemas.extraction import ExtractedSection, ExtractionResult, SourceInfo


def _make_extraction(
    file_type: str,
    sections: list[ExtractedSection],
    filename: str = "sample.txt",
) -> ExtractionResult:
    return ExtractionResult(
        document_id="550e8400-e29b-41d4-a716-446655440000",
        filename=filename,
        file_type=file_type,
        extracted_at=datetime.now(timezone.utc),
        total_sections=len(sections),
        sections=sections,
    )


# ---------------------------------------------------------------------------
# Text cleaning tests
# ---------------------------------------------------------------------------


def test_clean_text_normalizes_whitespace_blank_lines_and_control_chars() -> None:
    raw = "\ufeffHello\x00   world\t\t!\r\n\r\n\r\n\r\nSecond\u200b   line.  \r\n"
    cleaned = clean_text(raw)
    assert cleaned == "Hello world !\n\nSecond line."


def test_clean_text_preserves_unicode_math_urls_and_identifiers() -> None:
    raw = (
        "# Heading 1\n"
        "- Item A: α + β ≤ ∑(x²) ± 0.05\n"
        "- URL: https://docs.example.com/v1/rag?id=DOC_2026-01\n"
        "- Café résumé naïve"
    )
    cleaned = clean_text(raw)
    assert "# Heading 1" in cleaned
    assert "α + β ≤ ∑(x²) ± 0.05" in cleaned
    assert "https://docs.example.com/v1/rag?id=DOC_2026-01" in cleaned
    assert "Café résumé naïve" in cleaned


def test_clean_text_handles_empty_and_whitespace() -> None:
    assert clean_text("") == ""
    assert clean_text("   \r\n\t\n  ") == ""


# ---------------------------------------------------------------------------
# Chunking & overlap tests
# ---------------------------------------------------------------------------


def test_chunker_short_document_single_chunk() -> None:
    ext = _make_extraction(
        "txt",
        [
            ExtractedSection(
                section_index=1,
                content="Short intro paragraph.",
                source=SourceInfo(type="txt", line_start=1, line_end=1, encoding="utf-8"),
            )
        ],
    )
    chunks = DocumentChunker(ChunkingConfig(chunk_size=100, chunk_overlap=20)).chunk_extraction(ext)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 1
    assert chunks[0].content == "Short intro paragraph."
    assert chunks[0].token_count == estimate_token_count("Short intro paragraph.")


def test_chunker_respects_size_limits_overlap_and_sequential_indices() -> None:
    sentences = [f"Sentence number {i} explains retrieval augmented generation." for i in range(1, 25)]
    text = " ".join(sentences)
    ext = _make_extraction(
        "pdf",
        [
            ExtractedSection(
                section_index=1,
                content=text,
                source=SourceInfo(type="pdf", page_number=1),
            )
        ],
        filename="long.pdf",
    )
    config = ChunkingConfig(chunk_size=60, chunk_overlap=15)
    chunks = DocumentChunker(config).chunk_extraction(ext)

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(1, len(chunks) + 1))
    for chunk in chunks:
        assert chunk.token_count <= 60
        assert chunk.source_metadata["page_number"] == 1

    # Verify overlap carries context from end of chunk 0 into start of chunk 1
    assert "Sentence number" in chunks[0].content
    last_sentence_of_c0 = chunks[0].content.split("\n\n")[-1]
    assert last_sentence_of_c0 in chunks[1].content

    # Verify no content is missing (all 24 sentences appear somewhere)
    combined = " ".join(c.content for c in chunks)
    for i in range(1, 25):
        assert f"Sentence number {i} " in combined


def test_chunker_handles_oversized_single_paragraph_without_periods() -> None:
    words = [f"token{i}" for i in range(120)]
    ext = _make_extraction(
        "txt",
        [
            ExtractedSection(
                section_index=1,
                content=" ".join(words),
                source=SourceInfo(type="txt", line_start=1, line_end=1, encoding="utf-8"),
            )
        ],
    )
    chunks = DocumentChunker(ChunkingConfig(chunk_size=50, chunk_overlap=10)).chunk_extraction(ext)
    assert len(chunks) >= 3
    for c in chunks:
        assert c.token_count <= 50
    combined = " ".join(c.content for c in chunks)
    for w in words:
        assert w in combined


def test_chunker_merges_short_sections_and_preserves_all_contributing_sources() -> None:
    ext = _make_extraction(
        "docx",
        [
            ExtractedSection(
                section_index=1,
                content="First short paragraph.",
                source=SourceInfo(type="docx", block_type="paragraph", paragraph_index=1),
            ),
            ExtractedSection(
                section_index=2,
                content="Second short paragraph.",
                source=SourceInfo(type="docx", block_type="paragraph", paragraph_index=2),
            ),
        ],
        filename="notes.docx",
    )
    chunks = DocumentChunker(ChunkingConfig(chunk_size=100, chunk_overlap=10)).chunk_extraction(ext)
    assert len(chunks) == 1
    assert chunks[0].source_metadata["paragraph_indices"] == [1, 2]
    assert [r.section_index for r in chunks[0].contributing_sections] == [1, 2]


# ---------------------------------------------------------------------------
# Metadata & Table tests across formats
# ---------------------------------------------------------------------------


def test_docx_large_table_splits_with_repeated_headers_and_empty_cells() -> None:
    rows = [["Paper", "Algorithm", "Accuracy"]] + [
        [f"Paper_{i}", "CNN" if i % 2 == 0 else "", f"{90 + (i % 10)}%"]
        for i in range(1, 20)
    ]
    ext = _make_extraction(
        "docx",
        [
            ExtractedSection(
                section_index=1,
                content="table placeholder",
                source=SourceInfo(
                    type="docx",
                    block_type="table",
                    table_index=1,
                    row_count=len(rows),
                    rows=rows,
                ),
            )
        ],
        filename="tables.docx",
    )
    chunks = DocumentChunker(ChunkingConfig(chunk_size=65, chunk_overlap=10)).chunk_extraction(ext)
    assert len(chunks) >= 2
    for c in chunks:
        assert c.content_type == "table"
        assert c.source_metadata["table_index"] == 1
        assert c.source_metadata["headers"] == ["Paper", "Algorithm", "Accuracy"]
        assert "| Paper | Algorithm | Accuracy |" in c.content
        assert "| --- | --- | --- |" in c.content


def test_pptx_mixed_text_and_table_preserves_slide_and_table_metadata() -> None:
    ext = _make_extraction(
        "pptx",
        [
            ExtractedSection(
                section_index=1,
                content="Results Overview\n\nModel | Score\nBGE | 0.92",
                source=SourceInfo(
                    type="pptx",
                    slide_number=4,
                    slide_title="Results Overview",
                    has_tables=True,
                    tables=[
                        {
                            "table_index": 1,
                            "row_count": 2,
                            "column_count": 2,
                            "rows": [["Model", "Score"], ["BGE", "0.92"]],
                        }
                    ],
                ),
            )
        ],
        filename="deck.pptx",
    )
    chunks = DocumentChunker(ChunkingConfig(chunk_size=200, chunk_overlap=20)).chunk_extraction(ext)
    assert len(chunks) == 2
    assert chunks[0].content_type == "text"
    assert chunks[0].source_metadata["slide_number"] == 4
    assert chunks[0].source_metadata["slide_title"] == "Results Overview"
    assert chunks[1].content_type == "table"
    assert chunks[1].source_metadata["slide_number"] == 4
    assert chunks[1].source_metadata["table_index"] == 1
    assert "| Model | Score |" in chunks[1].content


def test_csv_and_excel_preserve_headers_rows_and_sheet_boundaries() -> None:
    csv_ext = _make_extraction(
        "csv",
        [
            ExtractedSection(
                section_index=1,
                content="id: 1 | name: Alice",
                source=SourceInfo(
                    type="csv",
                    row_number=2,
                    headers=["id", "name"],
                    row_data={"id": "1", "name": "Alice"},
                ),
            ),
            ExtractedSection(
                section_index=2,
                content="id: 2 | name: Bob",
                source=SourceInfo(
                    type="csv",
                    row_number=3,
                    headers=["id", "name"],
                    row_data={"id": "2", "name": "Bob"},
                ),
            ),
        ],
        filename="people.csv",
    )
    csv_chunks = DocumentChunker(ChunkingConfig(chunk_size=150, chunk_overlap=0)).chunk_extraction(csv_ext)
    assert len(csv_chunks) == 1
    assert csv_chunks[0].source_metadata["row_start"] == 2
    assert csv_chunks[0].source_metadata["row_end"] == 3
    assert "| id | name |" in csv_chunks[0].content

    excel_ext = _make_extraction(
        "xlsx",
        [
            ExtractedSection(
                section_index=1,
                content="Metric: Revenue",
                source=SourceInfo(
                    type="excel",
                    sheet_name="Sales",
                    sheet_index=1,
                    row_number=2,
                    headers=["Metric"],
                    row_data={"Metric": "Revenue"},
                ),
            ),
            ExtractedSection(
                section_index=2,
                content="Cost: Hosting",
                source=SourceInfo(
                    type="excel",
                    sheet_name="Costs",
                    sheet_index=2,
                    row_number=2,
                    headers=["Cost"],
                    row_data={"Cost": "Hosting"},
                ),
            ),
        ],
        filename="finances.xlsx",
    )
    excel_chunks = DocumentChunker(ChunkingConfig(chunk_size=200, chunk_overlap=0)).chunk_extraction(excel_ext)
    # Different worksheets must never be merged into the same chunk
    assert len(excel_chunks) == 2
    assert excel_chunks[0].source_metadata["sheet_name"] == "Sales"
    assert excel_chunks[1].source_metadata["sheet_name"] == "Costs"
