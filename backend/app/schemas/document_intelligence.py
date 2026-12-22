"""Pydantic schemas for Module 1: Document Intelligence (structure, classification, metadata, quality)."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

StructureType = Literal[
    "document_title",
    "chapter",
    "section",
    "subsection",
    "heading",
    "subheading",
    "paragraph",
    "list",
    "table",
    "code_block",
    "page_boundary",
    "unknown",
]

ContentType = Literal[
    "definition",
    "explanation",
    "example",
    "code_example",
    "exercise",
    "table",
    "reference",
    "navigation",
    "front_matter",
    "conclusion",
    "unknown",
]


class EnrichedBlockMetadata(BaseModel):
    """Rich structural, provenance, and classification metadata for a document block."""

    document_id: str
    document_title: Optional[str] = None
    document_type: str
    page_number: Optional[int] = None
    page_numbers: List[int] = Field(default_factory=list)
    slide_number: Optional[int] = None
    sheet_name: Optional[str] = None
    chapter: Optional[str] = None
    section: Optional[str] = None
    subsection: Optional[str] = None
    heading: Optional[str] = None
    structure_type: StructureType = "unknown"
    content_type: ContentType = "unknown"
    classification_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    extra: Dict[str, Any] = Field(default_factory=dict)


class StructuredBlock(BaseModel):
    """A single structurally detected and classified document block (Module 2 input)."""

    block_id: str
    block_index: int
    source_section_index: int
    text: str
    char_count: int
    token_estimate: int
    metadata: EnrichedBlockMetadata


class QualityIssue(BaseModel):
    """A single extraction or structural quality finding."""

    severity: Literal["warning", "error"]
    issue_type: Literal[
        "repeated_header_footer",
        "duplicate_content",
        "empty_page",
        "navigation_only_page",
        "short_block",
        "garbled_text",
        "missing_structure",
        "unusual_page_distribution",
    ]
    message: str
    page_numbers: List[int] = Field(default_factory=list)
    block_indices: List[int] = Field(default_factory=list)


class DocumentQualityReport(BaseModel):
    """Structured document extraction and structural quality report."""

    total_pages: Optional[int] = None
    total_blocks: int = 0
    empty_pages: List[int] = Field(default_factory=list)
    navigation_pages: List[int] = Field(default_factory=list)
    repeated_headers_footers: List[str] = Field(default_factory=list)
    duplicate_block_count: int = 0
    short_block_count: int = 0
    garbled_block_count: int = 0
    has_structure: bool = False
    warning_count: int = 0
    error_count: int = 0
    issues: List[QualityIssue] = Field(default_factory=list)


class StructuredDocument(BaseModel):
    """Complete Document Intelligence output consumed by Module 2 and the UI."""

    document_id: str
    filename: str
    document_type: str
    document_title: Optional[str] = None
    analyzed_at: datetime
    total_pages: Optional[int] = None
    total_chapters: int = 0
    total_sections: int = 0
    total_blocks: int = 0
    chapters: List[str] = Field(default_factory=list)
    sections: List[str] = Field(default_factory=list)
    content_type_distribution: Dict[str, int] = Field(default_factory=dict)
    structure_type_distribution: Dict[str, int] = Field(default_factory=dict)
    blocks: List[StructuredBlock] = Field(default_factory=list)
    quality_report: DocumentQualityReport


class DocumentIntelligenceSummary(BaseModel):
    """Compact Document Intelligence summary for document detail views."""

    document_id: str
    document_title: Optional[str] = None
    document_type: str
    analyzed_at: datetime
    total_chapters: int = 0
    total_sections: int = 0
    total_blocks: int = 0
    content_type_distribution: Dict[str, int] = Field(default_factory=dict)
    structure_type_distribution: Dict[str, int] = Field(default_factory=dict)
    quality_warning_count: int = 0
    quality_error_count: int = 0
    pages_with_issues: List[int] = Field(default_factory=list)
    quality_issues: List[QualityIssue] = Field(default_factory=list)

    @classmethod
    def from_structured(cls, doc: StructuredDocument) -> "DocumentIntelligenceSummary":
        """Create a compact UI/API summary from a full StructuredDocument."""
        issue_pages = sorted(
            {
                p
                for issue in doc.quality_report.issues
                for p in issue.page_numbers
                if isinstance(p, int)
            }
        )
        return cls(
            document_id=doc.document_id,
            document_title=doc.document_title,
            document_type=doc.document_type,
            analyzed_at=doc.analyzed_at,
            total_chapters=doc.total_chapters,
            total_sections=doc.total_sections,
            total_blocks=doc.total_blocks,
            content_type_distribution=dict(doc.content_type_distribution),
            structure_type_distribution=dict(doc.structure_type_distribution),
            quality_warning_count=doc.quality_report.warning_count,
            quality_error_count=doc.quality_report.error_count,
            pages_with_issues=issue_pages,
            quality_issues=list(doc.quality_report.issues),
        )
