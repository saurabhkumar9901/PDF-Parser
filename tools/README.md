# TATR spike

Compares Microsoft Table Transformer (TATR) against Docling's TableFormer on the
200 DPI table crops already stored under `data/<doc-id>/crops/`.

This is an exploratory tool, not part of the `pdfpipe` package.

## Requirements

- `transformers` (already available through the `models` extra)
- `timm` — TATR's ResNet backbone:

```powershell
.\.venv\Scripts\python.exe -m pip install timm --no-deps
```

## Run

```powershell
.\.venv\Scripts\python.exe tools\tatr_spike.py --doc-id <sha256>
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--limit N` | only the first N table crops |
| `--threshold` | override the 0.5 structure threshold |
| `--shortest-edge` | override the processor input size (default 800) |
| `--focus` | block id whose target rows are printed in detail |
| `--out` | report directory (default `data/<doc-id>/tatr_spike`) |

Outputs per table: `tatr_<block>.html`, `tatr_<block>.json`, plus `report.md`
and `report.json`.

## What it compares

- rows / columns / cells: Docling grid vs TATR post-processed grid
- cells without a bbox: Docling's cell-matcher drops
- empty cells: TATR cells with no assigned OCR text
- whether `Capital Small Finance` and `Oswal Pumps` land in separate rows

## Granite Vision 4.1 4B — attempted, not viable on this CPU

The model loads (≈13 s, 8 GB bf16) but `generate()` crashes the process on this
machine (Ryzen 5 5600GT, CPU-only, torch 2.13) even with `attn_implementation="eager"`
and `use_cache=False`. Reproduced on a 673×1006 crop with `max_new_tokens=4`.
Conclusion: not deployable on the target CPU; TableFormer V1 stays the default.

## Result on the sample factsheet

`doc-id = c272b5e0...cdff074`, 6 table crops, CPU, TATR v1.0 at threshold 0.5:

| block | Docling rows | TATR rows | Docling cells | TATR cells |
|---|---:|---:|---:|---:|
| p0001_b015 | 11 | 9 | 22 | 18 |
| p0001_b016 | 48 | **25** | 142 | **75** |
| p0001_b017 | 41 | 40 | 121 | 118 |
| p0002_b022 | 6 | 6 | 18 | 18 |
| p0002_b033 | 6 | 4 | 46 | 36 |
| p0002_b035 | 8 | 8 | 40 | 40 |

On the dense financial table (`p0001_b016`) TATR merges adjacent rows in pairs
(25 rows instead of 48) and still puts `Capital Small Finance Bank Limited` and
`Oswal Pumps Limited` in the same cell. Lowering the threshold to 0.3 and raising
the input size to 1200 did not change that outcome.

Conclusion: TATR is not a drop-in fix for the row-merge failure; TableFormer V1
accurate remains the better CPU default.
