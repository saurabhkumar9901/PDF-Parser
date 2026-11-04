from __future__ import annotations

from pathlib import Path

import pytest

from pdfpipe.config import Settings
from pdfpipe.models import PageRoute
from pdfpipe.probe import PageSignals, probe, route_page


def signals(**overrides) -> PageSignals:
    base = dict(
        page_no=1,
        width=595.0,
        height=842.0,
        rotation=0,
        chars=800,
        images=0,
        image_ratio=0.0,
        drawings=0,
        tables=0,
    )
    base.update(overrides)
    return PageSignals(**base)


@pytest.fixture
def settings() -> Settings:
    return Settings()


def test_plain_page_uses_fast_path(settings: Settings) -> None:
    assert route_page(signals(), settings) == PageRoute.fast


def test_table_page_uses_docling(settings: Settings) -> None:
    assert route_page(signals(tables=1), settings) == PageRoute.docling


def test_vector_ruled_page_uses_docling(settings: Settings) -> None:
    assert route_page(signals(drawings=400), settings) == PageRoute.docling


def test_large_image_page_uses_docling(settings: Settings) -> None:
    assert route_page(signals(image_ratio=0.4), settings) == PageRoute.docling


def test_textless_page_forces_ocr(settings: Settings) -> None:
    assert route_page(signals(chars=0, images=1, image_ratio=1.0), settings) == PageRoute.ocr


def test_blank_page_uses_fast_path(settings: Settings) -> None:
    assert route_page(signals(chars=0, images=0, drawings=0), settings) == PageRoute.fast


def test_probe_synthetic_pdf(synthetic_pdf: Path) -> None:
    page_signals = probe(synthetic_pdf)
    assert [signal.page_no for signal in page_signals] == [1, 2, 3]
    assert page_signals[0].chars > 200
    assert page_signals[2].chars == 0
