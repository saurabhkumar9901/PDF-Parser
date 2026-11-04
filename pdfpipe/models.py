from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"

BlockType = Literal[
    "text", "heading", "list", "table", "picture", "caption", "formula", "other"
]


class BBox(BaseModel):
    """Axis-aligned box in PDF points, origin top-left, y growing downward."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


class Cell(BaseModel):
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    text: str = ""
    bbox: BBox | None = None
    column_header: bool = False
    row_header: bool = False


class Table(BaseModel):
    num_rows: int
    num_cols: int
    cells: list[Cell] = Field(default_factory=list)
    markdown: str = ""


class Block(BaseModel):
    id: str = ""
    type: BlockType = "text"
    page_no: int
    reading_order: int = 0
    level: int = 0
    bbox: BBox | None = None
    text: str | None = None
    markdown: str | None = None
    table: Table | None = None
    caption: str | None = None
    image_path: str | None = None


class PageRoute(str, Enum):
    fast = "fast"
    docling = "docling"
    ocr = "ocr"


class Page(BaseModel):
    page_no: int
    width: float
    height: float
    rotation: int = 0
    route: PageRoute
    blocks: list[Block] = Field(default_factory=list)
    markdown: str = ""


class ROI(BaseModel):
    id: str
    doc_id: str
    page_no: int
    kind: Literal["table", "picture", "caption"]
    bbox: BBox
    image_path: str
    text: str | None = None
    embedded: bool = False


class DocumentResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    doc_id: str
    source_name: str
    sha256: str
    page_count: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    pages: list[Page] = Field(default_factory=list)
    rois: list[ROI] = Field(default_factory=list)
    markdown: str = ""
    warnings: list[str] = Field(default_factory=list)


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"


class Job(BaseModel):
    id: str
    doc_id: str
    status: JobStatus
    progress: int = 0
    total: int = 0
    error: str | None = None
    created_at: float
    updated_at: float
