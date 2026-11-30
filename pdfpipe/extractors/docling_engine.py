from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from ..config import Settings
from ..models import BBox, Block, Cell, Table

_converters: dict[tuple[bool, str], Any] = {}
_lock = threading.Lock()
_log = logging.getLogger(__name__)


def _table_structure_options(settings: Settings) -> Any:
    """Docling table-structure options for the configured engine.

    V1 remains the default. V2 is the TableFormerV2 preview, kept behind a flag
    so it can be measured without changing the production path.
    """
    from docling.datamodel.pipeline_options import (
        TableFormerMode,
        TableStructureOptions,
    )

    if settings.table_structure_engine == "v2":
        try:
            from docling.datamodel.pipeline_options import TableStructureV2Options
        except ImportError:
            _log.warning(
                "table_structure_engine=v2 requested, but this Docling build has "
                "no TableStructureV2Options; falling back to TableFormer V1."
            )
        else:
            return TableStructureV2Options(do_cell_matching=True)

    if settings.table_structure_engine == "granite":
        try:
            from docling.datamodel.pipeline_options import (
                GraniteVisionTableStructureOptions,
            )
        except ImportError:
            _log.warning(
                "table_structure_engine=granite requested, but this Docling build "
                "has no GraniteVisionTableStructureOptions; falling back to "
                "TableFormer V1."
            )
        else:
            return GraniteVisionTableStructureOptions()

    return TableStructureOptions(
        mode=TableFormerMode.ACCURATE,
        do_cell_matching=True,
    )


def _build_converter(do_ocr: bool, settings: Settings) -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = do_ocr
    options.do_table_structure = True
    options.table_structure_options = _table_structure_options(settings)
    if settings.artifacts_path is not None:
        options.artifacts_path = settings.artifacts_path

    if do_ocr:
        try:
            from docling.datamodel.pipeline_options import RapidOcrOptions

            options.ocr_options = RapidOcrOptions(lang=[settings.ocr_lang])
        except Exception:  # older/newer docling without RapidOCR: keep the default engine
            pass

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
        }
    )


def get_converter(do_ocr: bool, settings: Settings) -> Any:
    """Converters are expensive to build (models load inside), so cache them.

    The cache key includes the table engine so an A/B run can hold both
    converters in the same process.
    """
    key = (do_ocr, settings.table_structure_engine)
    with _lock:
        converter = _converters.get(key)
        if converter is None:
            converter = _build_converter(do_ocr, settings)
            _converters[key] = converter
        return converter


def convert_range(
    source: str | Path,
    start: int,
    end: int,
    do_ocr: bool,
    settings: Settings,
) -> tuple[Any, int]:
    """Convert an inclusive 1-based page range.

    Returns (document, offset) where offset maps docling-local page numbers back to
    source page numbers. Some docling versions renumber a page_range subset to 1..n.
    """
    converter = get_converter(do_ocr, settings)
    result = converter.convert(str(source), page_range=(start, end))
    document = result.document

    keys = sorted(document.pages.keys())
    offset = start - keys[0] if keys else start - 1
    return document, offset


def _bbox(raw: Any, page_height: float) -> BBox | None:
    if raw is None:
        return None
    try:
        converted = raw.to_top_left_origin(page_height=page_height)
        left, top, right, bottom = converted.l, converted.t, converted.r, converted.b
    except Exception:
        left, right = raw.l, raw.r
        if "BOTTOMLEFT" in str(getattr(raw, "coord_origin", "")).upper():
            top, bottom = page_height - raw.t, page_height - raw.b
        else:
            top, bottom = raw.t, raw.b
    x0, x1 = sorted((float(left), float(right)))
    y0, y1 = sorted((float(top), float(bottom)))
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def _kind(item: Any) -> str:
    name = type(item).__name__
    raw_label = getattr(item, "label", "")
    label = str(getattr(raw_label, "value", raw_label)).lower()
    if name == "TableItem" or label == "table":
        return "table"
    if name == "PictureItem" or label == "picture":
        return "picture"
    if label == "caption":
        return "caption"
    if name in ("SectionHeaderItem", "TitleItem") or label in ("section_header", "title"):
        return "heading"
    if name == "ListItem" or label == "list_item":
        return "list"
    if name == "FormulaItem" or label == "formula":
        return "formula"
    return "text"


def _caption_text(item: Any, document: Any) -> str | None:
    parts: list[str] = []
    for ref in getattr(item, "captions", None) or []:
        try:
            caption = ref.resolve(document)
        except Exception:
            continue
        text = (getattr(caption, "text", "") or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts) or None


def _table(item: Any, document: Any, page_height: float) -> Table:
    data = getattr(item, "data", None)
    grid = list(getattr(data, "grid", None) or [])

    cells: list[Cell] = []
    seen: set[tuple[int, int]] = set()
    for row_index, row in enumerate(grid):
        for col_index, raw_cell in enumerate(row):
            start_row = getattr(raw_cell, "start_row_offset_idx", None)
            start_col = getattr(raw_cell, "start_col_offset_idx", None)
            if not isinstance(start_row, int) or start_row < 0:
                start_row = row_index
            if not isinstance(start_col, int) or start_col < 0:
                start_col = col_index
            key = (start_row, start_col)
            if key in seen:
                continue
            seen.add(key)
            cells.append(
                Cell(
                    row=start_row,
                    col=start_col,
                    row_span=max(1, int(getattr(raw_cell, "row_span", 1) or 1)),
                    col_span=max(1, int(getattr(raw_cell, "col_span", 1) or 1)),
                    text=(getattr(raw_cell, "text", "") or "").strip(),
                    bbox=_bbox(getattr(raw_cell, "bbox", None), page_height),
                    column_header=bool(getattr(raw_cell, "column_header", False)),
                    row_header=bool(getattr(raw_cell, "row_header", False)),
                )
            )

    markdown = ""
    for call in (
        lambda: item.export_to_markdown(doc=document),
        lambda: item.export_to_markdown(document),
        lambda: item.export_to_markdown(),
    ):
        try:
            markdown = call() or ""
            break
        except Exception:
            continue

    return Table(
        num_rows=int(getattr(data, "num_rows", 0) or len(grid)),
        num_cols=int(
            getattr(data, "num_cols", 0)
            or max((len(row) for row in grid), default=0)
        ),
        cells=cells,
        markdown=markdown.strip(),
    )


def page_blocks(
    document: Any,
    local_page_no: int,
    offset: int,
    page_height: float,
) -> list[Block]:
    """Flatten docling items for one page into our schema, preserving reading order."""
    blocks: list[Block] = []
    for item, level in document.iterate_items():
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        page_no = int(prov[0].page_no)
        if page_no != local_page_no:
            continue

        kind = _kind(item)
        text = (getattr(item, "text", "") or "").strip()
        block = Block(
            type=kind,  # type: ignore[arg-type]
            page_no=local_page_no + offset,
            reading_order=len(blocks),
            level=int(level or 0),
            bbox=_bbox(prov[0].bbox, page_height),
            text=text or None,
        )
        if kind == "table":
            block.table = _table(item, document, page_height)
            block.markdown = block.table.markdown
            block.caption = _caption_text(item, document)
        elif kind == "picture":
            block.caption = _caption_text(item, document)
        else:
            block.markdown = text or None
        blocks.append(block)
    return blocks
