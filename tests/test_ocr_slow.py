from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from pdfpipe.config import Settings
from pdfpipe.models import PageRoute
from pdfpipe.pipeline import process_pdf
from pdfpipe.store import ArtifactStore


def _scanned_page_pdf(path: Path, sentence: str) -> Path:
    """Draw text, rasterize it, then keep only the raster: a simulated scan."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), sentence, fontsize=18)
    pixmap = page.get_pixmap(dpi=150)
    doc.delete_page(0)

    scan = doc.new_page(width=595, height=842)
    scan.insert_image(scan.rect, pixmap=pixmap)
    doc.save(path)
    doc.close()
    return path


@pytest.mark.slow
def test_ocr_recovers_text_from_a_page_without_a_text_layer(tmp_path: Path) -> None:
    source = _scanned_page_pdf(tmp_path / "scan.pdf", "QUARTERLY REVENUE 123456")
    settings = Settings(data_dir=tmp_path / "data", embed_enabled=False)
    store = ArtifactStore(settings.data_dir)

    result = process_pdf(source, "scan", store, settings)

    page = result.pages[0]
    assert page.route == PageRoute.ocr
    text = " ".join(block.text or "" for block in page.blocks).upper()
    assert "REVENUE" in text
