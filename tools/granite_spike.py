"""Spike: IBM Granite Vision 4.1 4B table structure on saved table crops.

Granite Vision is a VLM that emits OTSL (structure + cell text in one pass),
so unlike TATR it does not depend on OCR token alignment at all.

This reuses Docling's own loader and preprocessing
(``GraniteVisionTableStructureModel``) so the numbers reflect the real
integration. Nothing in ``pdfpipe`` or the stored document is modified.

Usage:
    python tools/granite_spike.py --doc-id <sha256>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.models.stages.table_structure.table_structure_model_granite_vision import (
    GraniteVisionTableStructureModel,
)
from docling.utils.otsl import parse_otsl_output

TARGET_TERMS = ("Capital Small Finance", "Oswal Pumps")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _docling_target(table: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, dict[str, Any] | None] = {}
    for term in TARGET_TERMS:
        needle = _norm(term)
        found[term] = next(
            (
                cell
                for cell in table.get("cells", [])
                if needle in _norm(cell.get("text", ""))
            ),
            None,
        )
    first, second = (found[term] for term in TARGET_TERMS)
    if first is None or second is None:
        return {
            "found": {term: cell is not None for term, cell in found.items()},
            "separate": None,
            "rows": {
                term: (cell.get("row") if cell else None)
                for term, cell in found.items()
            },
        }
    return {
        "found": {term: True for term in TARGET_TERMS},
        "separate": first.get("row") != second.get("row"),
        "rows": {
            TARGET_TERMS[0]: [first.get("row")],
            TARGET_TERMS[1]: [second.get("row")],
        },
    }


def _otsl_target(cells: list[Any]) -> dict[str, Any]:
    found: dict[str, Any | None] = {}
    for term in TARGET_TERMS:
        needle = _norm(term)
        found[term] = next(
            (cell for cell in cells if needle in _norm(getattr(cell, "text", ""))), None
        )
    first, second = (found[term] for term in TARGET_TERMS)
    if first is None or second is None:
        return {
            "found": {term: cell is not None for term, cell in found.items()},
            "separate": None,
            "rows": {
                term: (
                    [cell.start_row_offset_idx, cell.end_row_offset_idx - 1]
                    if cell
                    else None
                )
                for term, cell in found.items()
            },
        }
    first_rows = set(range(first.start_row_offset_idx, first.end_row_offset_idx))
    second_rows = set(range(second.start_row_offset_idx, second.end_row_offset_idx))
    return {
        "found": {term: True for term in TARGET_TERMS},
        "separate": not bool(first_rows & second_rows),
        "rows": {
            TARGET_TERMS[0]: [first.start_row_offset_idx, first.end_row_offset_idx - 1],
            TARGET_TERMS[1]: [second.start_row_offset_idx, second.end_row_offset_idx - 1],
        },
    }


def _grid_preview(cells: list[Any], num_rows: int, num_cols: int) -> list[list[str]]:
    grid = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    for cell in cells:
        text = (getattr(cell, "text", "") or "").strip()
        for row in range(cell.start_row_offset_idx, cell.end_row_offset_idx):
            for col in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                if row < num_rows and col < num_cols:
                    grid[row][col] = text
    return grid


def _rows_around(grid: list[list[str]], window: int = 2) -> list[str]:
    hits = [
        index
        for index, row in enumerate(grid)
        if any(_norm(term) in _norm(" ".join(row)) for term in TARGET_TERMS)
    ]
    if not hits:
        return []
    wanted: set[int] = set()
    for index in hits:
        wanted.update(range(max(0, index - window), index + window + 1))
    return [
        f"| {index} | " + " | ".join(grid[index]) + " |" for index in sorted(wanted)
    ]


def run(args: argparse.Namespace) -> int:
    doc_dir = args.data_dir / args.doc_id
    document_path = doc_dir / "document.json"
    if not document_path.exists():
        print(f"missing {document_path}", file=sys.stderr)
        return 2

    document = json.loads(document_path.read_text(encoding="utf-8"))
    blocks = {
        block["id"]: block for page in document["pages"] for block in page["blocks"]
    }
    table_rois = [roi for roi in document["rois"] if roi["kind"] == "table"]
    if args.block:
        table_rois = [roi for roi in table_rois if roi["id"] in set(args.block)]
    if args.limit:
        table_rois = table_rois[: args.limit]

    out_dir = args.out or (doc_dir / "granite_spike")
    out_dir.mkdir(parents=True, exist_ok=True)

    load_started = time.perf_counter()
    model = GraniteVisionTableStructureModel(
        enabled=True,
        artifacts_path=args.artifacts_path,
        options=GraniteVisionTableStructureModel.get_options_type()(),
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU),
    )
    load_seconds = time.perf_counter() - load_started
    processor = model._processor
    vlm = model._model
    print(f"loaded in {load_seconds:.1f}s  max_length={model._model_max_length}")

    max_new_tokens = min(args.max_new_tokens, model._model_max_length)

    reports: list[dict[str, Any]] = []
    for roi in table_rois:
        block = blocks.get(roi["id"])
        if block is None or block.get("table") is None:
            continue

        image_path = Path(roi["image_path"])
        if not image_path.exists():
            image_path = doc_dir / "crops" / f"{roi['id']}.png"
        image = Image.open(image_path).convert("RGB")

        conversation = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "<tables_otsl>"}],
            }
        ]
        text = processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text], images=[image], return_tensors="pt", padding=True, do_pad=True
        ).to(model.device)

        input_tokens = int(inputs["input_ids"].shape[1])
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = vlm.generate(
                **inputs, max_new_tokens=max_new_tokens, use_cache=True
            )
        elapsed = time.perf_counter() - started

        generated = output_ids[0, inputs["input_ids"].shape[1] :]
        raw_text = processor.decode(generated, skip_special_tokens=True)
        hit_cap = len(generated) >= max_new_tokens

        otsl_seq, cells, num_rows, num_cols = parse_otsl_output(raw_text)
        grid = _grid_preview(cells, num_rows, num_cols)

        (out_dir / f"granite_{roi['id']}.otsl.txt").write_text(
            raw_text, encoding="utf-8"
        )
        (out_dir / f"granite_{roi['id']}.md").write_text(
            "\n".join(
                "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |"
                for row in grid
            ),
            encoding="utf-8",
        )

        table = block["table"]
        docling_cells = table.get("cells", [])
        report = {
            "block_id": roi["id"],
            "page_no": roi["page_no"],
            "seconds": round(elapsed, 2),
            "image": list(image.size),
            "input_tokens": input_tokens,
            "generated_tokens": int(len(generated)),
            "hit_max_new_tokens": bool(hit_cap),
            "docling": {
                "rows": table.get("num_rows"),
                "cols": table.get("num_cols"),
                "cells": len(docling_cells),
                "missing_bbox": sum(
                    1 for cell in docling_cells if cell.get("bbox") is None
                ),
                "empty": sum(
                    1 for cell in docling_cells if not (cell.get("text") or "").strip()
                ),
                "target": _docling_target(table),
            },
            "granite": {
                "rows": num_rows,
                "cols": num_cols,
                "cells": len(cells),
                "empty": sum(1 for cell in cells if not (cell.text or "").strip()),
                "otsl_tokens": len(otsl_seq),
                "target": _otsl_target(cells),
            },
        }
        reports.append(report)

        print(
            f"\n{roi['id']}  {image.size[0]}x{image.size[1]}  {elapsed:.1f}s  "
            f"input={input_tokens} out={len(generated)}"
            f"{' (CAPPED)' if hit_cap else ''}"
        )
        print(
            f"  Docling: rows={report['docling']['rows']} "
            f"cols={report['docling']['cols']} cells={report['docling']['cells']} "
            f"empty={report['docling']['empty']}"
        )
        print(
            f"  Granite: rows={num_rows} cols={num_cols} cells={len(cells)} "
            f"empty={report['granite']['empty']} otsl_tokens={len(otsl_seq)}"
        )
        print(
            "  Capital/Oswal separate: "
            f"docling={report['docling']['target']['separate']} "
            f"granite={report['granite']['target']['separate']}"
        )
        if roi["id"] == args.focus:
            lines = _rows_around(grid)
            if lines:
                print("  Granite rows around target:")
                for line in lines:
                    print("  " + line)

    (out_dir / "report.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )

    lines = ["# Granite Vision 4.1 4B vs Docling", ""]
    lines.append(
        "| block | doc rows | gr rows | doc cells | gr cells | doc empty | "
        "gr empty | separate (doc/gr) | tokens | seconds |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for report in reports:
        lines.append(
            "| {block} | {drows} | {grows} | {dcells} | {gcells} | {dempty} | "
            "{gempty} | {dsep}/{gsep} | {tokens} | {seconds} |".format(
                block=report["block_id"],
                drows=report["docling"]["rows"],
                grows=report["granite"]["rows"],
                dcells=report["docling"]["cells"],
                gcells=report["granite"]["cells"],
                dempty=report["docling"]["empty"],
                gempty=report["granite"]["empty"],
                dsep=report["docling"]["target"]["separate"],
                gsep=report["granite"]["target"]["separate"],
                tokens=report["generated_tokens"],
                seconds=report["seconds"],
            )
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nreport: {out_dir / 'report.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--artifacts-path", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--block",
        action="append",
        default=[],
        help="only these block ids (repeatable)",
    )
    parser.add_argument("--focus", default="p0001_b016")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
