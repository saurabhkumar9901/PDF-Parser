from __future__ import annotations

from pathlib import Path

import pymupdf

from pdfpipe.probe import probe


def test_repeated_logo_is_counted_once(tmp_path: Path) -> None:
    path = tmp_path / "logo.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    logo = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 50), 0)
    logo.clear_with(200)
    rect = pymupdf.Rect(500, 20, 540, 70)
    for _ in range(4):
        page.insert_image(rect, pixmap=logo)

    doc.save(path)
    doc.close()

    signal = probe(path)[0]
    single = (40 * 50) / (595 * 842)
    assert signal.image_ratio < single * 2
