"""Spike: compare Microsoft Table Transformer against Docling on saved table crops.

Usage:
    python tools/tatr_spike.py --doc-id <sha256> [--data-dir data] [--out DIR]

Reads ``data/<doc-id>/document.json`` and the 200 DPI crops referenced by its
table ROIs, runs TATR + Microsoft's post-processing, and writes a comparison
report. Nothing in ``pdfpipe`` or the stored document is modified.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tatr.recognizer import DEFAULT_MODEL, TatrRecognizer  # noqa: E402

TARGET_TERMS = ("Capital Small Finance", "Oswal Pumps")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _ocr_tokens(image: Image.Image, engine: Any) -> list[dict[str, Any]]:
    result = engine(np.asarray(image))
    if result is None or result.boxes is None:
        return []

    tokens: list[dict[str, Any]] = []
    for index, (box, text, score) in enumerate(
        zip(result.boxes.tolist(), result.txts, result.scores)
    ):
        xs = [point[0] for point in box]
        ys = [point[1] for point in box]
        tokens.append(
            {
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "text": text,
                "category": "cell",
                "score": float(score),
                # extract_text_from_spans sorts by these; one OCR line per token.
                "span_num": index,
                "line_num": 0,
                "block_num": 0,
            }
        )
    return tokens


def _cells_by_row(cells: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        for row_num in cell["row_nums"]:
            by_row[row_num].append(cell)
    return by_row


def _find_cell(cells: list[dict[str, Any]], term: str) -> dict[str, Any] | None:
    needle = _norm(term)
    for cell in cells:
        if needle in _norm(cell.get("cell text", "")):
            return cell
    return None


def _docling_cell(table: dict[str, Any], term: str) -> dict[str, Any] | None:
    needle = _norm(term)
    for cell in table.get("cells", []):
        if needle in _norm(cell.get("text", "")):
            return cell
    return None


def _target_check(
    cells: list[dict[str, Any]],
    cell_getter,
) -> dict[str, Any]:
    found = {term: cell_getter(cells, term) for term in TARGET_TERMS}
    first, second = (found[term] for term in TARGET_TERMS)
    if first is None or second is None:
        return {
            "found": {term: cell is not None for term, cell in found.items()},
            "separate": None,
            "rows": {
                term: (cell.get("row_nums") if cell else None)
                for term, cell in found.items()
            },
        }

    first_rows = set(first.get("row_nums", []))
    second_rows = set(second.get("row_nums", []))
    return {
        "found": {term: True for term in TARGET_TERMS},
        "separate": not bool(first_rows & second_rows),
        "rows": {
            TARGET_TERMS[0]: sorted(first_rows),
            TARGET_TERMS[1]: sorted(second_rows),
        },
    }


def _docling_target_check(table: dict[str, Any]) -> dict[str, Any]:
    def getter(cells: list[dict[str, Any]], term: str) -> dict[str, Any] | None:
        return _docling_cell({"cells": cells}, term)

    cells = table.get("cells", [])
    found = {term: getter(cells, term) for term in TARGET_TERMS}
    first, second = (found[term] for term in TARGET_TERMS)
    if first is None or second is None:
        return {
            "found": {term: cell is not None for term, cell in found.items()},
            "separate": None,
            "rows": {term: (cell.get("row") if cell else None) for term, cell in found.items()},
        }
    return {
        "found": {term: True for term in TARGET_TERMS},
        "separate": first.get("row") != second.get("row"),
        "rows": {
            TARGET_TERMS[0]: [first.get("row")],
            TARGET_TERMS[1]: [second.get("row")],
        },
    }


def _target_rows_markdown(
    cells: list[dict[str, Any]], window: int = 2
) -> list[str]:
    by_row = _cells_by_row(cells)
    hit_rows = sorted(
        row_num
        for row_num, row_cells in by_row.items()
        if any(
            _norm(term) in _norm(cell.get("cell text", ""))
            for cell in row_cells
            for term in TARGET_TERMS
        )
    )
    if not hit_rows:
        return []

    wanted: set[int] = set()
    for row_num in hit_rows:
        wanted.update(range(max(0, row_num - window), row_num + window + 1))

    lines: list[str] = []
    for row_num in sorted(wanted):
        row_cells = sorted(
            by_row.get(row_num, []), key=lambda cell: min(cell["column_nums"])
        )
        texts = [cell.get("cell text", "") for cell in row_cells]
        lines.append(f"| {row_num} | " + " | ".join(texts) + " |")
    return lines


def run(args: argparse.Namespace) -> int:
    doc_dir = args.data_dir / args.doc_id
    document_path = doc_dir / "document.json"
    if not document_path.exists():
        print(f"missing {document_path}", file=sys.stderr)
        return 2

    document = json.loads(document_path.read_text(encoding="utf-8"))
    blocks = {
        block["id"]: block
        for page in document["pages"]
        for block in page["blocks"]
    }
    table_rois = [roi for roi in document["rois"] if roi["kind"] == "table"]
    if args.limit:
        table_rois = table_rois[: args.limit]

    thresholds = {key: args.threshold for key in ("table", "table row", "table column",
                                                  "table column header",
                                                  "table projected row header",
                                                  "table spanning cell")}
    recognizer = TatrRecognizer(
        model_name=args.model,
        device=args.device,
        thresholds=thresholds,
        shortest_edge=args.shortest_edge,
    )

    from rapidocr import RapidOCR

    ocr = RapidOCR(
        params={"Rec.lang_type": "en", "Global.log_level": "warning"}
    )

    out_dir = args.out or (doc_dir / "tatr_spike")
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: list[dict[str, Any]] = []
    for roi in table_rois:
        block = blocks.get(roi["id"])
        if block is None or block.get("table") is None:
            continue

        image_path = Path(roi["image_path"])
        if not image_path.exists():
            image_path = doc_dir / "crops" / f"{roi['id']}.png"
        image = Image.open(image_path).convert("RGB")

        started = time.perf_counter()
        tokens = _ocr_tokens(image, ocr)
        results = recognizer.recognize(image, tokens)
        elapsed = time.perf_counter() - started

        if not results:
            reports.append(
                {
                    "block_id": roi["id"],
                    "page_no": roi["page_no"],
                    "error": "TATR produced no table structure",
                }
            )
            continue

        result = max(results, key=lambda item: item["confidence"])
        cells = result["cells"]
        table = block["table"]

        (out_dir / f"tatr_{roi['id']}.html").write_text(
            result["html"], encoding="utf-8"
        )
        (out_dir / f"tatr_{roi['id']}.json").write_text(
            json.dumps(cells, indent=2), encoding="utf-8"
        )

        docling_missing_bbox = sum(
            1 for cell in table.get("cells", []) if cell.get("bbox") is None
        )
        tatr_empty = sum(
            1 for cell in cells if not (cell.get("cell text") or "").strip()
        )

        report = {
            "block_id": roi["id"],
            "page_no": roi["page_no"],
            "seconds": round(elapsed, 2),
            "image": list(image.size),
            "ocr_tokens": len(tokens),
            "docling": {
                "rows": table.get("num_rows"),
                "cols": table.get("num_cols"),
                "cells": len(table.get("cells", [])),
                "missing_bbox": docling_missing_bbox,
                "target": _docling_target_check(table),
            },
            "tatr": {
                "rows": result["rows"],
                "cols": result["columns"],
                "cells": len(cells),
                "empty_text": tatr_empty,
                "confidence": round(result["confidence"], 3),
                "target": _target_check(cells, _find_cell),
            },
        }
        reports.append(report)

        print(
            f"\n{roi['id']}  {image.size[0]}x{image.size[1]}  {elapsed:.1f}s  "
            f"tokens={len(tokens)}"
        )
        print(
            "  Docling: "
            f"rows={report['docling']['rows']} cols={report['docling']['cols']} "
            f"cells={report['docling']['cells']} "
            f"missing_bbox={docling_missing_bbox}"
        )
        print(
            "  TATR:    "
            f"rows={report['tatr']['rows']} cols={report['tatr']['cols']} "
            f"cells={report['tatr']['cells']} "
            f"empty_text={tatr_empty} confidence={report['tatr']['confidence']}"
        )
        docling_target = report["docling"]["target"]
        tatr_target = report["tatr"]["target"]
        print(
            "  Capital/Oswal separate: "
            f"docling={docling_target['separate']} tatr={tatr_target['separate']}"
        )

        if roi["id"] == args.focus:
            lines = _target_rows_markdown(cells)
            if lines:
                print("  TATR rows around target:")
                print("  | row | cells |")
                print("  |---:|---|")
                for line in lines:
                    print("  " + line)

    (out_dir / "report.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )

    summary = ["# TATR vs Docling", ""]
    summary.append(
        "| block | doc rows | tatr rows | doc cells | tatr cells | "
        "doc missing bbox | tatr empty | separate (doc/tatr) | seconds |"
    )
    summary.append("|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for report in reports:
        if "error" in report:
            summary.append(f"| {report['block_id']} | - | - | - | - | - | - | {report['error']} | - |")
            continue
        summary.append(
            "| {block_id} | {drows} | {trows} | {dcells} | {tcells} | "
            "{missing} | {empty} | {dsep}/{tsep} | {seconds} |".format(
                block_id=report["block_id"],
                drows=report["docling"]["rows"],
                trows=report["tatr"]["rows"],
                dcells=report["docling"]["cells"],
                tcells=report["tatr"]["cells"],
                missing=report["docling"]["missing_bbox"],
                empty=report["tatr"]["empty_text"],
                dsep=report["docling"]["target"]["separate"],
                tsep=report["tatr"]["target"]["separate"],
                seconds=report["seconds"],
            )
        )
    (out_dir / "report.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"\nreport: {out_dir / 'report.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--shortest-edge",
        type=int,
        default=0,
        help="override the processor shortest edge (default: model's 800)",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--focus",
        default="p0001_b016",
        help="block id whose target rows are printed in detail",
    )
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
