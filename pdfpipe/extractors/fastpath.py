from __future__ import annotations

import statistics

import pymupdf

from ..models import BBox, Block


def extract_page(page: pymupdf.Page) -> list[Block]:
    """Plain-text extraction for pages the router judged unambiguous.

    PyMuPDF returns blocks in a reading order that is good enough for single-column
    text. Multi-column pages never reach this path: the router sends them to Docling.
    """
    raw = page.get_text("dict")

    sizes = [
        span.get("size", 0.0)
        for block in raw["blocks"]
        if block.get("type") == 0
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    median_size = statistics.median(sizes) if sizes else 10.0

    blocks: list[Block] = []
    for raw_block in raw["blocks"]:
        if raw_block.get("type") != 0:
            continue
        lines: list[str] = []
        max_size = 0.0
        for line in raw_block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            if not text.strip():
                continue
            lines.append(text.rstrip())
            max_size = max(
                max_size,
                max((span.get("size", 0.0) for span in line.get("spans", [])), default=0.0),
            )
        if not lines:
            continue
        x0, y0, x1, y1 = raw_block["bbox"]
        blocks.append(
            Block(
                type="heading" if max_size >= median_size * 1.15 else "text",
                page_no=page.number + 1,
                bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
                text=" ".join(lines).strip(),
            )
        )

    blocks.sort(key=lambda b: (round((b.bbox.y0 if b.bbox else 0.0) / 3.0), b.bbox.x0 if b.bbox else 0.0))
    for order, block in enumerate(blocks):
        block.reading_order = order
    return blocks
