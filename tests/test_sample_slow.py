from __future__ import annotations

from pathlib import Path

import pytest

from pdfpipe.config import Settings
from pdfpipe.embeddings import make_embedder
from pdfpipe.pipeline import process_pdf
from pdfpipe.search import VectorIndex
from pdfpipe.store import ArtifactStore

SAMPLE = Path("samples/360ONE-MF-March 2026.pdf")


@pytest.mark.slow
@pytest.mark.skipif(not SAMPLE.exists(), reason="sample PDF not present")
def test_sample_end_to_end(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        embedder="stub",
        embed_pages=False,
        embed_rois=True,
    )
    store = ArtifactStore(settings.data_dir)

    result = process_pdf(SAMPLE, "sample", store, settings)

    assert result.page_count == 21
    assert result.schema_version == "1.0"

    tables = [b for page in result.pages for b in page.blocks if b.type == "table"]
    assert len(tables) >= 10
    assert all(block.table is not None for block in tables)
    assert all(block.table.markdown for block in tables)

    cells = [cell for block in tables for cell in block.table.cells]
    with_bbox = [cell for cell in cells if cell.bbox is not None]
    assert len(with_bbox) / len(cells) >= 0.90

    assert any(page.route.value == "fast" for page in result.pages)
    assert any(page.route.value == "docling" for page in result.pages)

    assert result.rois
    assert all(Path(roi.image_path).exists() for roi in result.rois)
    assert store.result_path("sample").exists()
    assert store.vectors_path("sample").exists()

    query = make_embedder(settings).embed_queries(["scheme performance"])[0]
    hits = VectorIndex(store.root).search(query, k=5)
    assert len(hits) == 5
    assert all("score" in hit for hit in hits)
