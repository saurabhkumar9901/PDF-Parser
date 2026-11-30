# pdfpipe

Layout-aware PDF extraction (Docling + PyMuPDF) with region-of-interest crops and
ColPali multi-vector embeddings, exposed as a small async HTTP service.

## Pipeline

```
PDF
 └─ probe (PyMuPDF, per page: chars, raster area, vector lines, tables)
     └─ router
         ├─ fast      → PyMuPDF text blocks            (plain pages only)
         ├─ docling   → Docling layout + TableFormer   (tables, figures, columns)
         └─ ocr       → Docling + RapidOCR             (no text layer)
             └─ normalize → DocumentResult (pages, blocks, tables as cells + markdown)
                 ├─ crops: table / picture / caption @ 600 DPI PNG
                 └─ embeddings: ColSmol-500M multi-vector, per ROI and per page
                     └─ MaxSim search (NumPy, brute force)
```

Routing is deliberately conservative: a page bypasses Docling only when it has no
raster content worth mentioning, no vector ruling, no detected table, and enough
text. A missed table costs more than the seconds Docling would have spent.

## Run

```powershell
cd "D:\PDF Processing"

# first time (torch must be installed before docling resolves it)
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps

# tests (fast, no model weights needed)
.\.venv\Scripts\python.exe -m pytest -q

# ingest without the API
.\.venv\Scripts\python.exe -m pdfpipe ingest "samples\360ONE-MF-March 2026.pdf"

# service
.\.venv\Scripts\python.exe -m pdfpipe serve
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | multipart upload → `202 {job_id, doc_id, status}` |
| `GET` | `/jobs/{job_id}` | status, progress, error |
| `GET` | `/documents/{doc_id}` | full `DocumentResult`; `?inline=true` adds base64 crops |
| `GET` | `/documents/{doc_id}/crops/{name}` | one crop PNG |
| `POST` | `/search` | `{query, k, scope: all\|roi\|page}` → MaxSim hits |
| `GET` | `/health` | config + queue counts |

Uploads are content-addressed by SHA-256: re-uploading identical bytes returns the
cached result instead of reprocessing.

## Output shape

```json
{
  "schema_version": "1.0",
  "doc_id": "<sha256>",
  "page_count": 21,
  "pages": [
    {
      "page_no": 7,
      "route": "docling",
      "blocks": [
        {
          "id": "p0007_b003",
          "type": "table",
          "bbox": {"x0": 34.0, "y0": 120.5, "x1": 561.0, "y1": 380.2},
          "caption": "Scheme performance",
          "table": {
            "num_rows": 6,
            "num_cols": 4,
            "markdown": "| ... |",
            "cells": [{"row": 0, "col": 1, "row_span": 1, "col_span": 2, "text": "..."}]
          },
          "image_path": "D:\\PDF Processing\\data\\<id>\\crops\\p0007_b003.png"
        }
      ]
    }
  ],
  "rois": [{"id": "p0007_b003", "kind": "table", "image_path": "...", "embedded": true}],
  "markdown": "<!-- page 1 --> ..."
}
```

Coordinates are PDF points with a top-left origin. Table cells keep `row_span`,
`col_span` and per-cell `bbox`; Markdown flattens spans by design, so the cells are
the lossless representation.

## Configuration

All settings are environment variables with the `PDFPIPE_` prefix (or a `.env` file):

| Variable | Default | Notes |
|---|---|---|
| `PDFPIPE_DATA_DIR` | `data` | artifacts + `jobs.db` |
| `PDFPIPE_HOST` / `PDFPIPE_PORT` | `127.0.0.1` / `8000` | localhost only by default |
| `PDFPIPE_FAST_PATH_MIN_CHARS` | `200` | below this a "plain" page is suspicious |
| `PDFPIPE_FAST_PATH_MAX_IMAGE_RATIO` | `0.02` | raster coverage allowed on fast pages |
| `PDFPIPE_FAST_PATH_MAX_DRAWINGS` | `20` | vector lines allowed on fast pages |
| `PDFPIPE_OCR_MIN_CHARS` | `50` | below this OCR is forced |
| `PDFPIPE_CROP_DPI` | `200` | crop resolution |
| `PDFPIPE_OCR_LANG` | `en` | RapidOCR language list |
| `PDFPIPE_TABLE_STRUCTURE_ENGINE` | `v1` | `v2` A/B tests the TableFormerV2 preview |
| `PDFPIPE_IMAGES_SCALE` | `2.0` | Scaling factor for Docling's internal page render (layout + TableFormer + OCR). `2.0` upscales dense scanned tables and often fixes row banding. |
| `PDFPIPE_EMBED_ENABLED` | `true` | master switch |
| `PDFPIPE_EMBEDDER` | `colsmol` | `stub` for tests |
| `PDFPIPE_COLPALI_MODEL` | `vidore/ColSmolVLM-500M-Base-22750` | `vidore/ColSmolVLM-Instruct-256M-base` for slower machines |
| `PDFPIPE_EMBEDDING_DEVICE` | `cpu` | `cuda` if available |
| `PDFPIPE_EMBED_PAGES` / `PDFPIPE_EMBED_ROIS` | `true` | index both scopes |
| `PDFPIPE_MAX_UPLOAD_MB` | `100` | |
| `PDFPIPE_MAX_PAGES` | `500` | |
| `PDFPIPE_START_WORKER` | `true` | disable for deterministic tests |

## First run

Docling downloads its layout, TableFormer and RapidOCR weights on the first
conversion (~hundreds of MB). ColSmol (`vidore/ColSmolVLM-500M-Base-22750`, a
self-contained ColIdefics3 checkpoint, ~878 MB) downloads on the first embedding
call. If you only want to validate extraction, run with
`PDFPIPE_EMBED_ENABLED=false` first. The 256 M variant is selectable via
`PDFPIPE_COLPALI_MODEL=vidore/ColSmolVLM-Instruct-256M-base`.

## Known limits

- **Per-page conversion.** Docling runs on contiguous runs of pages, so a table that
  continues across a page break is stitched as two tables. Page order and per-page
  reading order are preserved.
- **Table cells without boxes.** Docling's cell matcher drops cells it cannot align to a
  row/column band (~5% on the sample factsheet); those cells keep their text and spans
  but have `bbox: null`, and the run records a warning with the count.
- **TableFormerV2 is a preview, not an upgrade.** `PDFPIPE_TABLE_STRUCTURE_ENGINE=v2`
  exists for A/B runs, but on the scanned 150 DPI factsheet it fragmented the table
  grid into hundreds of single-cell lines and ran ~2.7x slower than V1 accurate.
  Keep the default on `v1`.
- **OCR is verified on simulated scans only.** The branch is wired to RapidOCR and
  covered by a rasterized-page test, but the sample corpus is born-digital, so real
  scanner artifacts (skew, speckle, low DPI) remain unproven.
- **CPU cost.** ColSmol on CPU is ~2-3 s per image; the 21-page sample (153 ROIs +
  21 page images) took ~56 min end-to-end, almost all of it in embedding. Disable with
  `PDFPIPE_EMBED_ENABLED=false` when you only need extraction.
- **Brute-force search.** `VectorIndex` reloads manifests per query; fine for
  thousands of ROIs, not for millions.
- **No auth.** Bind to localhost unless you put it behind a proxy.
