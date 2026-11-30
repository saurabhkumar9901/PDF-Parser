from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pymupdf

from .config import Settings
from .embeddings import make_embedder
from .extractors import docling_engine, fastpath
from .models import Block, DocumentResult, Page, PageRoute, ROI
from .probe import PageSignals, probe, route_pages
from .roi import PageRenderer, render_page
from .store import ArtifactStore
from .table_refine import refine_table

ROI_KINDS = {"table", "picture", "caption"}
ProgressCallback = Callable[[int, int], None]


def _docling_groups(
    signals: list[PageSignals], routes: list[PageRoute]
) -> list[tuple[int, int, bool]]:
    """Contiguous runs of pages that need Docling, with the OCR flag per run."""
    groups: list[tuple[int, int, bool]] = []
    run: list[tuple[int, bool]] = []

    for signal, route in zip(signals, routes):
        needs_docling = route in (PageRoute.docling, PageRoute.ocr)
        if not needs_docling:
            if run:
                groups.append((run[0][0], run[-1][0], any(ocr for _, ocr in run)))
                run = []
            continue
        run.append((signal.page_no, route == PageRoute.ocr))

    if run:
        groups.append((run[0][0], run[-1][0], any(ocr for _, ocr in run)))
    return groups


def _page_markdown(page: Page) -> str:
    parts: list[str] = []
    rendered_captions: set[str] = set()

    for block in page.blocks:
        if block.type == "caption":
            text = (block.text or "").strip()
            if text and text not in rendered_captions:
                parts.append(text)
                rendered_captions.add(text)
            continue

        if block.type == "table":
            if block.caption:
                parts.append(f"**{block.caption}**")
                rendered_captions.add(block.caption.strip())
            if block.table and block.table.markdown:
                parts.append(block.table.markdown)
        elif block.type == "picture":
            if block.caption:
                parts.append(f"**{block.caption}**")
                rendered_captions.add(block.caption.strip())
            if block.image_path:
                parts.append(f"![{block.caption or 'image'}]({block.image_path})")
        elif block.type == "heading":
            depth = max(2, min(6, (block.level or 0) + 2))
            parts.append("#" * depth + " " + (block.text or ""))
        elif block.type == "list":
            parts.append("- " + (block.text or ""))
        elif block.type == "formula":
            parts.append("$$" + (block.text or "") + "$$")
        elif block.text:
            parts.append(block.text)

    return "\n\n".join(part for part in parts if part.strip())


def process_pdf(
    source: str | Path,
    doc_id: str,
    store: ArtifactStore,
    settings: Settings,
    progress: ProgressCallback | None = None,
) -> DocumentResult:
    source = Path(source)

    with pymupdf.open(str(source)) as pdf:
        actual_pages = pdf.page_count
    if actual_pages > settings.max_pages:
        raise ValueError(f"PDF has {actual_pages} pages, limit is {settings.max_pages}")

    signals = probe(source, settings.max_pages)
    if not signals:
        raise ValueError("PDF contains no pages")

    routes = route_pages(signals, settings)
    page_count = len(signals)
    total_steps = page_count * 2
    done = 0

    def report(steps: int = 1) -> None:
        nonlocal done
        done = min(done + steps, total_steps)
        if progress is not None:
            progress(done, total_steps)

    warnings: list[str] = []
    heights = {signal.page_no: signal.height for signal in signals}
    blocks_by_page: dict[int, list[Block]] = {}

    with pymupdf.open(str(source)) as pdf:
        for signal, route in zip(signals, routes):
            if route == PageRoute.fast:
                blocks_by_page[signal.page_no] = fastpath.extract_page(
                    pdf[signal.page_no - 1]
                )
                report()

    for start, end, do_ocr in _docling_groups(signals, routes):
        document, offset = docling_engine.convert_range(
            source, start, end, do_ocr=do_ocr, settings=settings
        )
        for page_no in range(start, end + 1):
            blocks_by_page[page_no] = docling_engine.page_blocks(
                document, page_no - offset, offset, heights[page_no]
            )
        report(end - start + 1)

    pages: list[Page] = []
    for signal, route in zip(signals, routes):
        blocks = blocks_by_page.get(signal.page_no, [])
        for index, block in enumerate(blocks):
            block.id = f"p{signal.page_no:04d}_b{index:03d}"
            block.reading_order = index
        pages.append(
            Page(
                page_no=signal.page_no,
                width=signal.width,
                height=signal.height,
                rotation=signal.rotation,
                route=route,
                blocks=blocks,
            )
        )

    rois: list[ROI] = []
    vector_entries: list[tuple[str, np.ndarray, dict]] = []
    embedder = None
    embedding_ok = settings.embed_enabled
    if embedding_ok:
        try:
            embedder = make_embedder(settings)
        except Exception as exc:  # model not installed / weights unavailable
            warnings.append(f"embeddings disabled: {type(exc).__name__}: {exc}")
            embedding_ok = False

    store.vectors_path(doc_id).unlink(missing_ok=True)
    store.manifest_path(doc_id).unlink(missing_ok=True)
    crops_dir = store.crops_dir(doc_id)

    def embed(images):
        nonlocal embedding_ok
        if not embedding_ok or embedder is None:
            return None
        try:
            return embedder.embed_images(images)
        except Exception as exc:
            warnings.append(f"embeddings disabled: {type(exc).__name__}: {exc}")
            embedding_ok = False
            return None

    with pymupdf.open(str(source)) as pdf:
        for page in pages:
            pdf_page = pdf[page.page_no - 1]
            renderer = PageRenderer(pdf_page, settings.crop_dpi)

            for block in page.blocks:
                if block.type not in ROI_KINDS or block.bbox is None:
                    continue
                if block.type == "table" and block.table is not None:
                    block.table = refine_table(
                        block.table,
                        block.bbox,
                        pdf_page,
                        renderer,
                        settings.crop_padding_pt,
                        settings.min_crop_px,
                    )
                    block.markdown = block.table.markdown
                image = renderer.crop(
                    block.bbox, settings.crop_padding_pt, settings.min_crop_px
                )
                if image is None:
                    continue
                image_path = crops_dir / f"{block.id}.png"
                image.save(image_path)
                block.image_path = str(image_path)

                text = block.caption or (
                    block.table.markdown[:500] if block.table else block.text
                )
                roi = ROI(
                    id=block.id,
                    doc_id=doc_id,
                    page_no=page.page_no,
                    kind=block.type,  # type: ignore[arg-type]
                    bbox=block.bbox,
                    image_path=str(image_path),
                    text=text,
                )
                rois.append(roi)

                if settings.embed_rois:
                    vectors = embed([image])
                    if vectors is not None:
                        roi.embedded = True
                        vector_entries.append(
                            (
                                block.id,
                                vectors[0],
                                {
                                    "key": block.id,
                                    "doc_id": doc_id,
                                    "scope": "roi",
                                    "page_no": page.page_no,
                                    "roi_id": block.id,
                                    "kind": block.type,
                                    "image_path": str(image_path),
                                    "text": (text or "")[:500],
                                },
                            )
                        )

            if settings.embed_pages:
                page_image = render_page(pdf_page, settings.embed_page_dpi)
                key = f"page_p{page.page_no:04d}"
                vectors = embed([page_image])
                if vectors is not None:
                    vector_entries.append(
                        (
                            key,
                            vectors[0],
                            {
                                "key": key,
                                "doc_id": doc_id,
                                "scope": "page",
                                "page_no": page.page_no,
                                "roi_id": None,
                                "kind": "page",
                                "image_path": None,
                                "text": None,
                            },
                        )
                    )

            report()

    for page in pages:
        page.markdown = _page_markdown(page)

    table_cells = [
        cell
        for page in pages
        for block in page.blocks
        if block.type == "table" and block.table is not None
        for cell in block.table.cells
    ]
    missing_boxes = sum(1 for cell in table_cells if cell.bbox is None)
    if missing_boxes:
        warnings.append(
            f"{missing_boxes}/{len(table_cells)} table cells have no bbox "
            "(dropped by docling cell matching)"
        )

    markdown = "\n\n".join(
        f"<!-- page {page.page_no} -->\n\n{page.markdown}" for page in pages
    )

    if vector_entries:
        store.write_vectors(doc_id, vector_entries)

    result = DocumentResult(
        doc_id=doc_id,
        source_name=source.name,
        sha256=doc_id,
        page_count=page_count,
        pages=pages,
        rois=rois,
        markdown=markdown,
        warnings=warnings,
    )
    store.save_result(result)
    return result
