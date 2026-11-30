"""Compare saved Granite Vision OTSL output against Docling's stored table grid.

Reads ``data/<doc-id>/granite_spike/granite_<block>.otsl.txt`` and
``document.json``; does not load any model. Measures the thing that actually
matters for the reported bug: how many Docling rows end up merged into one
Granite cell.

Usage:
    python tools/granite_compare.py --doc-id <sha256> [--block p0001_b016]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from docling.utils.otsl import parse_otsl_output


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _grid(cells, num_rows: int, num_cols: int) -> list[list[str]]:
    grid = [["" for _ in range(num_cols)] for _ in range(num_rows)]
    for cell in cells:
        for row in range(cell.start_row_offset_idx, cell.end_row_offset_idx):
            for col in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                if row < num_rows and col < num_cols:
                    grid[row][col] = (cell.text or "").strip()
    return grid


def _docling_rows(table: dict) -> list[list[str]]:
    rows: dict[int, list[str]] = {}
    for cell in table.get("cells", []):
        rows.setdefault(cell["row"], []).append((cell["col"], cell.get("text", "")))
    return [
        [text for _col, text in sorted(rows[index])] for index in sorted(rows)
    ]


def _row_labels(rows: list[list[str]]) -> list[str]:
    """First non-empty cell of each row, i.e. the company-name column."""
    labels = []
    for row in rows:
        label = next((cell for cell in row if cell.strip()), "")
        labels.append(label.strip())
    return labels


def run(args: argparse.Namespace) -> int:
    doc_dir = args.data_dir / args.doc_id
    document = json.loads((doc_dir / "document.json").read_text(encoding="utf-8"))
    blocks = {
        block["id"]: block for page in document["pages"] for block in page["blocks"]
    }
    spike_dir = args.out or (doc_dir / "granite_spike")

    block_ids = args.block or [
        roi["id"] for roi in document["rois"] if roi["kind"] == "table"
    ]

    for block_id in block_ids:
        otsl_path = spike_dir / f"granite_{block_id}.otsl.txt"
        block = blocks.get(block_id)
        if not otsl_path.exists() or block is None or block.get("table") is None:
            print(f"{block_id}: missing output or table")
            continue

        _seq, cells, num_rows, num_cols = parse_otsl_output(
            otsl_path.read_text(encoding="utf-8")
        )
        grid = _grid(cells, num_rows, num_cols)
        docling_rows = _docling_rows(block["table"])
        docling_labels = [label for label in _row_labels(docling_rows) if label]
        granite_cells = [
            (cell.text or "").strip() for cell in cells if (cell.text or "").strip()
        ]

        # For each Docling row label, find the Granite cell that contains it and
        # count how many Docling labels share that same Granite cell.
        owners: dict[str, list[str]] = {}
        unmatched: list[str] = []
        for label in docling_labels:
            needle = _norm(label)
            match = next(
                (text for text in granite_cells if needle and needle in _norm(text)),
                None,
            )
            if match is None:
                unmatched.append(label)
            else:
                owners.setdefault(match, []).append(label)

        sizes = Counter(len(labels) for labels in owners.values())
        merged = {text: labels for text, labels in owners.items() if len(labels) > 1}

        print(f"\n=== {block_id} ===")
        print(
            f"Docling rows={len(docling_rows)} cells={len(block['table'].get('cells', []))} | "
            f"Granite rows={num_rows} cols={num_cols} cells={len(cells)}"
        )
        print(
            f"row labels: docling={len(docling_labels)} matched={len(owners) - len(merged) + len(merged)} "
            f"unmatched={len(unmatched)}"
        )
        print(f"docling labels per granite cell: {dict(sorted(sizes.items()))}")
        if unmatched:
            print("unmatched labels:")
            for label in unmatched[:10]:
                print(f"  - {label!r}")
        if merged:
            print("merged cells:")
            for text, labels in list(merged.items())[:8]:
                print(f"  - {text[:90]!r} <- {labels}")

        target = [
            label
            for label in docling_labels
            if _norm("Capital Small Finance") in _norm(label)
            or _norm("Oswal Pumps") in _norm(label)
        ]
        if target:
            print(f"target labels: {target}")
            for text, labels in owners.items():
                if any(
                    _norm("Capital Small Finance") in _norm(label)
                    or _norm("Oswal Pumps") in _norm(label)
                    for label in labels
                ):
                    print(f"  target cell: {text!r}")
                    print(f"  target cell labels: {labels}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc-id", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--block", action="append", default=[])
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
