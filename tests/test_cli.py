from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from pdfpipe import __main__ as cli
from pdfpipe.config import Settings
from pdfpipe.models import DocumentResult, Page, PageRoute


def test_ingest_creates_doc_dir_and_copies_source(
    synthetic_pdf: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Path] = {}

    def fake_process(source, doc_id, store, settings):
        seen["source"] = Path(source)
        assert Path(source).exists()
        return DocumentResult(
            doc_id=doc_id,
            source_name=Path(source).name,
            sha256=doc_id,
            page_count=1,
            pages=[Page(page_no=1, width=595, height=842, route=PageRoute.fast)],
            markdown="",
        )

    monkeypatch.setattr(cli, "process_pdf", fake_process)
    settings = Settings(data_dir=tmp_path / "data", embed_enabled=False)

    cli._ingest(
        argparse.Namespace(files=[str(synthetic_pdf)], no_embeddings=True), settings
    )

    source = seen["source"]
    assert source.exists()
    assert source.name == "source.pdf"
    assert source.parent.parent == settings.data_dir.resolve()
