from __future__ import annotations

from pathlib import Path

import pymupdf

from pdfpipe.models import BBox
from pdfpipe.roi import PageRenderer, render_page


def test_crop_matches_requested_dpi(synthetic_pdf: Path) -> None:
    with pymupdf.open(str(synthetic_pdf)) as doc:
        page = doc[1]
        renderer = PageRenderer(page, 200)
        crop = renderer.crop(BBox(x0=72, y0=90, x1=523, y1=234), padding_pt=0, min_px=8)

    assert crop is not None
    # 451 x 144 points at 200 DPI is 1253 x 400 pixels (+/- rounding)
    assert abs(crop.width - 1253) <= 2
    assert abs(crop.height - 400) <= 2


def test_tiny_region_is_skipped(synthetic_pdf: Path) -> None:
    with pymupdf.open(str(synthetic_pdf)) as doc:
        renderer = PageRenderer(doc[1], 200)
        assert renderer.crop(BBox(x0=10, y0=10, x1=10.5, y1=10.5), 0, 8) is None


def test_render_page_dimensions(synthetic_pdf: Path) -> None:
    with pymupdf.open(str(synthetic_pdf)) as doc:
        image = render_page(doc[0], 72)

    assert abs(image.width - 595) <= 1
    assert abs(image.height - 842) <= 1
