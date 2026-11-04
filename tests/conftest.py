from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest


@pytest.fixture
def synthetic_pdf(tmp_path: Path) -> Path:
    """3 pages: plain text, ruled table, image-only (scanned stand-in)."""
    path = tmp_path / "synthetic.pdf"
    doc = pymupdf.open()

    text_page = doc.new_page(width=595, height=842)
    y = 72.0
    for index in range(24):
        text_page.insert_text(
            (72, y),
            f"Plain paragraph line {index}: lorem ipsum dolor sit amet consectetur.",
            fontsize=11,
        )
        y += 18

    table_page = doc.new_page(width=595, height=842)
    table_page.insert_text((72, 60), "Table 1: Quarterly figures", fontsize=12)
    left, top, right = 72.0, 90.0, 523.0
    rows, cols = 6, 4
    row_height = 24.0
    col_width = (right - left) / cols
    for row in range(rows + 1):
        y = top + row * row_height
        table_page.draw_line((left, y), (right, y), width=1)
    for col in range(cols + 1):
        x = left + col * col_width
        table_page.draw_line((x, top), (x, top + rows * row_height), width=1)
    for row in range(rows):
        for col in range(cols):
            table_page.insert_text(
                (left + col * col_width + 4, top + row * row_height + 16),
                f"r{row}c{col}",
                fontsize=8,
            )

    image_page = doc.new_page(width=595, height=842)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 600, 800), 0)
    pixmap.clear_with(255)
    image_page.insert_image(image_page.rect, pixmap=pixmap)

    doc.save(path)
    doc.close()
    return path
