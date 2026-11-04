from __future__ import annotations

from pathlib import Path

import pymupdf

from pdfpipe.extractors.fastpath import extract_page


def test_extracts_text_blocks_in_reading_order(synthetic_pdf: Path) -> None:
    with pymupdf.open(str(synthetic_pdf)) as doc:
        blocks = extract_page(doc[0])

    assert blocks
    assert all(block.bbox is not None for block in blocks)
    assert [block.reading_order for block in blocks] == list(range(len(blocks)))
    joined = " ".join(block.text or "" for block in blocks)
    assert "Plain paragraph line 0" in joined

    for block in blocks:
        assert block.bbox.x0 < block.bbox.x1
        assert block.bbox.y0 < block.bbox.y1
        assert 0 <= block.bbox.x0 <= 595
        assert 0 <= block.bbox.y1 <= 842
