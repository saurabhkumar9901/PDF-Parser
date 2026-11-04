from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .config import Settings
from .models import PageRoute


@dataclass
class PageSignals:
    page_no: int
    width: float
    height: float
    rotation: int
    chars: int
    images: int
    image_ratio: float
    drawings: int
    tables: int


def _image_ratio(page: pymupdf.Page) -> float:
    area = page.rect.width * page.rect.height
    if area <= 0:
        return 0.0
    covered = 0.0
    seen: set[tuple[float, float, float, float]] = set()
    for info in page.get_images(full=True):
        try:
            rects = page.get_image_rects(info[0])
        except Exception:
            continue
        for rect in rects:
            clipped = rect & page.rect
            if clipped.is_empty:
                continue
            # The same logo is often stamped several times per page; count it once.
            key = (
                round(clipped.x0, 1),
                round(clipped.y0, 1),
                round(clipped.x1, 1),
                round(clipped.y1, 1),
            )
            if key in seen:
                continue
            seen.add(key)
            covered += abs(clipped.width * clipped.height)
    return min(1.0, covered / area)


def probe(path: str | Path, max_pages: int | None = None) -> list[PageSignals]:
    """Cheap per-page signals used by the router. No models, no OCR."""
    signals: list[PageSignals] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            if max_pages is not None and page.number >= max_pages:
                break
            text = page.get_text("text")
            try:
                table_count = len(page.find_tables().tables)
            except Exception:
                table_count = 0
            signals.append(
                PageSignals(
                    page_no=page.number + 1,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                    rotation=int(page.rotation),
                    chars=len(text.strip()),
                    images=len(page.get_images(full=True)),
                    image_ratio=_image_ratio(page),
                    drawings=len(page.get_drawings()),
                    tables=table_count,
                )
            )
    return signals


def route_page(signal: PageSignals, settings: Settings) -> PageRoute:
    """Conservative three-way routing.

    Blank pages short-circuit to the fast path. Pages with any real raster content,
    vector ruling or detected tables go to Docling even if they also hold text.
    """
    if signal.chars == 0 and signal.image_ratio == 0.0 and signal.drawings == 0:
        return PageRoute.fast
    if signal.chars < settings.ocr_min_chars:
        return PageRoute.ocr
    if (
        signal.chars >= settings.fast_path_min_chars
        and signal.image_ratio <= settings.fast_path_max_image_ratio
        and signal.drawings <= settings.fast_path_max_drawings
        and signal.tables == 0
    ):
        return PageRoute.fast
    return PageRoute.docling


def route_pages(
    signals: list[PageSignals], settings: Settings
) -> list[PageRoute]:
    return [route_page(signal, settings) for signal in signals]
