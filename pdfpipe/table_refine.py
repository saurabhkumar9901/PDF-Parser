from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from .models import BBox, Cell, Table
from .roi import PageRenderer

_log = logging.getLogger(__name__)
_ocr_lock = threading.Lock()
_ocr_engine: Any = None


@dataclass
class _Atom:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    col: int = 0
    col_span: int = 1
    score: float = 1.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


def _get_ocr() -> Any:
    """Lazy-load and cache RapidOCR so model initialization happens at most once."""
    global _ocr_engine
    with _ocr_lock:
        if _ocr_engine is None:
            from rapidocr import RapidOCR

            _ocr_engine = RapidOCR(params={"Global.use_cls": False})
        return _ocr_engine


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def needs_refinement(table: Table) -> bool:
    """Return True when a table's cells show signs of merged or misaligned rows."""
    if table.num_cols < 2 or table.num_rows < 2:
        return False

    single_row_heights = [
        c.bbox.height
        for c in table.cells
        if c.bbox is not None and c.row_span == 1 and c.text.strip()
    ]
    if len(single_row_heights) < 4:
        return False

    h_med = _median(single_row_heights)
    if h_med <= 0:
        return False

    by_row: dict[int, list[Cell]] = {}
    for cell in table.cells:
        by_row.setdefault(cell.row, []).append(cell)

    row_yranges: list[tuple[int, float, float]] = []
    for row_idx in sorted(by_row):
        row_cells = by_row[row_idx]
        boxes = [c.bbox for c in row_cells if c.bbox is not None]
        if not boxes:
            continue
        row_y0 = min(b.y0 for b in boxes)
        row_y1 = max(b.y1 for b in boxes)
        row_yranges.append((row_idx, row_y0, row_y1))

        has_tall = any(
            c.bbox is not None and c.row_span == 1 and c.bbox.height >= 1.55 * h_med
            for c in row_cells
        )
        has_empty = any(not c.text.strip() for c in row_cells)
        if has_tall and has_empty:
            return True

    # Vertical overlap between adjacent rows indicates staggered / misaligned cells.
    for (_, y0_a, y1_a), (_, y0_b, _) in zip(row_yranges, row_yranges[1:]):
        if y0_b < y1_a - 0.25 * h_med:
            return True

    return False


def _column_intervals(table: Table) -> list[tuple[float, float]] | None:
    """Estimate [x0, x1] bounds per column from single-column cells."""
    col_xs: dict[int, list[tuple[float, float]]] = {
        c: [] for c in range(table.num_cols)
    }
    for cell in table.cells:
        if cell.col_span == 1 and cell.bbox is not None and cell.text.strip():
            if 0 <= cell.col < table.num_cols:
                col_xs[cell.col].append((cell.bbox.x0, cell.bbox.x1))

    if any(not col_xs[c] for c in range(table.num_cols)):
        return None

    return [
        (min(x0 for x0, _ in col_xs[c]), max(x1 for _, x1 in col_xs[c]))
        for c in range(table.num_cols)
    ]


def _column_intervals_from_atoms(
    atoms: list[_Atom], expected_cols: int
) -> list[tuple[float, float]] | None:
    """Discover column [x0, x1] intervals from horizontal text density valleys."""
    if not atoms or expected_cols < 2:
        return None
    x_min = int(min(a.x0 for a in atoms))
    x_max = int(max(a.x1 for a in atoms)) + 1
    if x_max <= x_min:
        return None

    cov = [0] * (x_max - x_min + 1)
    for atom in atoms:
        start = max(0, int(atom.x0) - x_min)
        end = min(len(cov) - 1, int(atom.x1) - x_min)
        for x in range(start, end + 1):
            cov[x] += 1

    peak = max(cov)
    if peak < 2:
        return None
    thresh = max(1, int(0.12 * peak))

    cols: list[tuple[float, float]] = []
    in_col = False
    col_start = 0
    for idx, count in enumerate(cov):
        if count > thresh and not in_col:
            in_col = True
            col_start = idx + x_min
        elif count <= thresh and in_col:
            in_col = False
            if idx + x_min - col_start >= 5:
                cols.append((float(col_start), float(idx + x_min - 1)))
    if in_col and x_max - col_start >= 5:
        cols.append((float(col_start), float(x_max)))

    return cols if len(cols) == expected_cols else None


def _extract_native_atoms(
    pdf_page: Any, table_bbox: BBox, sep_x: list[float]
) -> list[_Atom]:
    """Extract line-level atoms from a native PDF text layer inside table_bbox."""
    pad = 2.0
    words = pdf_page.get_text("words") or []
    inside = [
        w
        for w in words
        if w[0] >= table_bbox.x0 - pad
        and w[2] <= table_bbox.x1 + pad
        and w[1] >= table_bbox.y0 - pad
        and w[3] <= table_bbox.y1 + pad
        and str(w[4]).strip()
    ]
    if not inside:
        return []

    # Group words into line spans within each column separator bucket.
    inside.sort(key=lambda w: ((w[1] + w[3]) * 0.5, w[0]))
    med_h = _median([float(w[3] - w[1]) for w in inside]) or 8.0

    def bucket(x0: float, x1: float) -> int:
        xc = (x0 + x1) * 0.5
        for idx, sx in enumerate(sep_x):
            if xc < sx:
                return idx
        return len(sep_x)

    lines: list[list[tuple[float, float, float, float, str, int]]] = []
    for w in inside:
        x0, y0, x1, y1, txt = float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4]).strip()
        yc = (y0 + y1) * 0.5
        bkt = bucket(x0, x1)
        placed = False
        for line in reversed(lines):
            lyc = sum((it[1] + it[3]) * 0.5 for it in line) / len(line)
            if abs(yc - lyc) <= 0.35 * med_h and line[-1][5] == bkt:
                if x0 - line[-1][2] <= 2.5 * med_h:
                    line.append((x0, y0, x1, y1, txt, bkt))
                    placed = True
                    break
        if not placed:
            lines.append([(x0, y0, x1, y1, txt, bkt)])

    atoms: list[_Atom] = []
    for line in lines:
        line.sort(key=lambda it: it[0])
        atoms.append(
            _Atom(
                x0=min(it[0] for it in line),
                y0=min(it[1] for it in line),
                x1=max(it[2] for it in line),
                y1=max(it[3] for it in line),
                text=" ".join(it[4] for it in line),
            )
        )
    return atoms


def _retry_low_score_atoms(
    pdf_page: Any, atoms: list[_Atom], ocr: Any, threshold: float = 0.85
) -> None:
    """Re-read low-confidence OCR boxes at 200 DPI where small digits are often clearer."""
    low = [a for a in atoms if a.score < threshold]
    if not low or pdf_page is None:
        return
    fallback_renderer = PageRenderer(pdf_page, dpi=200)
    scale = 200.0 / 72.0
    pad_pt = 12.0
    for atom in low:
        bbox = BBox(x0=atom.x0, y0=atom.y0, x1=atom.x1, y1=atom.y1)
        crop = fallback_renderer.crop(bbox, pad_pt, 4)
        if crop is None:
            continue
        res = ocr(np.array(crop))
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if boxes is None or txts is None or scores is None:
            continue
        origin_y = round(max(0.0, (bbox.y0 - pad_pt) * scale)) / scale
        best: tuple[float, str] | None = None
        for box, txt, sc in zip(boxes, txts, scores):
            clean = str(txt or "").strip()
            if not clean or sc is None:
                continue
            ys = [float(p[1]) / scale + origin_y for p in box]
            yc = 0.5 * (min(ys) + max(ys))
            if abs(yc - atom.yc) <= max(2.0, atom.height * 0.6):
                if best is None or float(sc) > best[0]:
                    best = (float(sc), clean)
        if best is not None and best[0] > atom.score:
            atom.score, atom.text = best


def _extract_ocr_atoms(
    renderer: Any,
    table_bbox: BBox,
    padding_pt: float,
    min_px: int,
    pdf_page: Any = None,
) -> list[_Atom]:
    """Render the table crop and run RapidOCR to get line-level boxes in PDF points."""
    image = renderer.crop(table_bbox, padding_pt, min_px)
    if image is None:
        return []

    ocr = _get_ocr()
    result = ocr(np.array(image))
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if boxes is None or txts is None:
        return []
    if scores is None:
        scores = [1.0] * len(txts)

    scale = renderer._dpi / 72.0
    origin_x = round(max(0.0, (table_bbox.x0 - padding_pt) * scale)) / scale
    origin_y = round(max(0.0, (table_bbox.y0 - padding_pt) * scale)) / scale

    atoms: list[_Atom] = []
    for box, text, score in zip(boxes, txts, scores):
        clean = str(text or "").strip()
        if not clean:
            continue
        xs = [float(p[0]) / scale + origin_x for p in box]
        ys = [float(p[1]) / scale + origin_y for p in box]
        atoms.append(
            _Atom(
                x0=min(xs),
                y0=min(ys),
                x1=max(xs),
                y1=max(ys),
                text=clean,
                score=float(score) if score is not None else 1.0,
            )
        )
    _retry_low_score_atoms(pdf_page, atoms, ocr)
    return atoms


def _assign_columns(
    atoms: list[_Atom], col_bounds: list[tuple[float, float]], sep_x: list[float]
) -> None:
    num_cols = len(col_bounds)
    for atom in atoms:
        hits: list[tuple[float, int]] = []
        significant: list[int] = []
        for c in range(num_cols):
            left = sep_x[c - 1] if c > 0 else -1e9
            right = sep_x[c] if c < num_cols - 1 else 1e9
            overlap = min(atom.x1, right) - max(atom.x0, left)
            if overlap > 0:
                hits.append((overlap, c))
            content_ov = min(atom.x1, col_bounds[c][1]) - max(atom.x0, col_bounds[c][0])
            if content_ov > 10.0:
                significant.append(c)

        if len(significant) > 1:
            atom.col = min(significant)
            atom.col_span = max(significant) - min(significant) + 1
        elif hits:
            atom.col = max(hits, key=lambda t: t[0])[1]
            atom.col_span = 1
        else:
            centers = [0.5 * (a + b) for a, b in col_bounds]
            xc = 0.5 * (atom.x0 + atom.x1)
            atom.col = min(range(num_cols), key=lambda c: abs(centers[c] - xc))
            atom.col_span = 1


def _cluster_rows(
    atoms: list[_Atom], col_start: int = 0, col_end: int | None = None
) -> list[list[_Atom]]:
    """Group atomic line boxes into visual rows, keeping wrapped cells intact."""
    ordered = sorted(atoms, key=lambda a: (a.yc, a.x0))
    med_h = _median([a.height for a in ordered])
    if med_h <= 0:
        return [ordered] if ordered else []

    if col_end is None:
        col_end = max((a.col + a.col_span for a in ordered), default=1)
    panel_cols = max(1, col_end - col_start)

    def is_banner(atom: _Atom) -> bool:
        return atom.col_span >= panel_cols

    # Pass 1: tight y-bands so distinct visual lines never merge prematurely.
    bands: list[list[_Atom]] = []
    for atom in ordered:
        if is_banner(atom):
            bands.append([atom])
            continue
        placed = False
        for band in reversed(bands):
            if any(is_banner(x) for x in band):
                continue
            band_yc = sum(x.yc for x in band) / len(band)
            if abs(atom.yc - band_yc) <= 0.30 * med_h:
                band.append(atom)
                placed = True
                break
        if not placed:
            bands.append([atom])

    def band_yc(band: list[_Atom]) -> float:
        return sum(x.yc for x in band) / len(band)

    def band_cols(band: list[_Atom]) -> set[int]:
        return {x.col for x in band if not is_banner(x)}

    # Pass 2: merge (A, B, C) triples where B sits vertically between A and C
    # in disjoint columns (middle-aligned neighbor of a 2-line wrapped cell).
    pass2: list[list[_Atom]] = []
    i = 0
    while i < len(bands):
        if i + 2 < len(bands):
            a_band, b_band, c_band = bands[i], bands[i + 1], bands[i + 2]
            if not any(is_banner(x) for x in a_band + b_band + c_band):
                cols_a, cols_b, cols_c = (
                    band_cols(a_band),
                    band_cols(b_band),
                    band_cols(c_band),
                )
                ya, yb, yc = band_yc(a_band), band_yc(b_band), band_yc(c_band)
                if (
                    cols_a.isdisjoint(cols_b)
                    and cols_c.isdisjoint(cols_b)
                    and (yb - ya) <= 0.75 * med_h
                    and (yc - yb) <= 0.75 * med_h
                    and (yc - ya) <= 1.35 * med_h
                ):
                    pass2.append(a_band + b_band + c_band)
                    i += 3
                    continue
        pass2.append(bands[i])
        i += 1

    # Pass 3: merge (A, B) wrapped pairs where A holds the leading column and B
    # holds the trailing value column (e.g. top-aligned name + bottom-aligned %).
    last_col = col_end - 1
    merged: list[list[_Atom]] = []
    i = 0
    while i < len(pass2):
        if i + 1 < len(pass2) and panel_cols >= 3:
            a_band, b_band = pass2[i], pass2[i + 1]
            if not any(is_banner(x) for x in a_band + b_band):
                cols_a, cols_b = band_cols(a_band), band_cols(b_band)
                if (
                    band_yc(b_band) - band_yc(a_band) <= 1.25 * med_h
                    and col_start in cols_a
                    and last_col not in cols_a
                    and last_col in cols_b
                    and (col_start not in cols_b or len(cols_a) == 1)
                ):
                    merged.append(a_band + b_band)
                    i += 2
                    continue
        merged.append(pass2[i])
        i += 1

    return merged


_TWO_DEC_PCT_RE = re.compile(r"^\d+\.\d{2}%$")
_THREE_DIGIT_PCT_RE = re.compile(r"^(\d)(\d{2})%$")


def _normalize_dropped_decimals(rows: list[list[Cell]], num_cols: int) -> None:
    """Restore dropped decimal points (e.g. '104%' -> '1.04%') in 2-decimal % columns."""
    for c_idx in range(num_cols):
        col_cells = [
            cell
            for row in rows
            for cell in row
            if cell.col == c_idx
            and cell.col_span == 1
            and not cell.column_header
            and cell.text.strip()
        ]
        two_dec = [
            float(c.text.strip()[:-1])
            for c in col_cells
            if _TWO_DEC_PCT_RE.match(c.text.strip())
        ]
        pct_like = [c for c in col_cells if c.text.strip().endswith("%")]
        if len(two_dec) < 5 or len(two_dec) < 0.6 * len(pct_like):
            continue
        hi = max(two_dec)
        lo = min(two_dec)
        for cell in col_cells:
            m = _THREE_DIGIT_PCT_RE.match(cell.text.strip())
            if not m:
                continue
            candidate = float(f"{m.group(1)}.{m.group(2)}")
            if lo - 1.0 <= candidate <= hi + 1.0:
                cell.text = f"{m.group(1)}.{m.group(2)}%"


def _table_markdown(rows: list[list[Cell]], num_cols: int) -> str:
    """Render rebuilt rows into clean GFM markdown."""
    if not rows or num_cols <= 0:
        return ""

    grid_text: list[list[str]] = [[""] * num_cols for _ in range(len(rows))]
    for r_idx, row_cells in enumerate(rows):
        for cell in row_cells:
            text = cell.text.replace("|", "\\|").strip()
            for offset in range(cell.col_span):
                if cell.col + offset < num_cols:
                    grid_text[r_idx][cell.col + offset] = text

    # If row 0 is a full-width banner/title and row 1 is column headers, fold row 0
    # into row 1 with " - " to match Docling's markdown convention.
    start_row = 0
    if (
        len(rows) >= 2
        and len(rows[0]) == 1
        and rows[0][0].col_span == num_cols
        and any(c.column_header for c in rows[1])
    ):
        banner = rows[0][0].text.replace("|", "\\|").strip()
        header = [
            f"{banner} - {h}" if h else banner for h in grid_text[1]
        ]
        grid_text = [header] + grid_text[2:]
        start_row = 0

    lines: list[str] = []
    for idx, row in enumerate(grid_text[start_row:]):
        lines.append("| " + " | ".join(row) + " |")
        if idx == 0:
            lines.append("| " + " | ".join("---" for _ in range(num_cols)) + " |")
    return "\n".join(lines)


def _reconcile_low_confidence_atoms(table: Table, atoms: list[_Atom]) -> None:
    """Prefer original Docling cell text when an unmerged cell matches a low-score OCR atom."""
    for cell in table.cells:
        if (
            cell.bbox is None
            or cell.col_span != 1
            or cell.row_span != 1
            or not cell.text.strip()
        ):
            continue
        matching = [
            atom
            for atom in atoms
            if atom.col_span == 1
            and atom.col == cell.col
            and min(atom.y1, cell.bbox.y1) - max(atom.y0, cell.bbox.y0)
            > 0.3 * min(atom.height, cell.bbox.height)
        ]
        if len(matching) != 1:
            continue
        atom = matching[0]
        if atom.score < 0.85 and not (cell.text.strip().isdigit() and "." in atom.text):
            atom.text = cell.text.strip()


def _is_two_panel_table(atoms: list[_Atom], num_cols: int) -> bool:
    """Detect side-by-side repeated-header tables (e.g. two 3-col halves)."""
    if num_cols < 4 or num_cols % 2 != 0:
        return False
    half = num_cols // 2
    left_rows = _cluster_rows([a for a in atoms if a.col < half], 0, half)
    right_rows = _cluster_rows([a for a in atoms if a.col >= half], half, num_cols)
    if not left_rows or not right_rows:
        return False

    def sig(row: list[_Atom], offset: int) -> list[str]:
        cols = [""] * half
        for a in sorted(row, key=lambda x: (x.yc, x.x0)):
            idx = a.col - offset
            if 0 <= idx < half:
                cols[idx] = (cols[idx] + " " + a.text).strip().lower()
        return cols

    return sig(left_rows[0], 0) == sig(right_rows[0], half) and any(sig(left_rows[0], 0))


def refine_table_from_atoms(table: Table, atoms: list[_Atom]) -> Table | None:
    """Rebuild a Table's cells and markdown from atomic line boxes."""
    if not atoms:
        return None

    col_bounds = _column_intervals_from_atoms(atoms, table.num_cols)
    if col_bounds is None:
        col_bounds = _column_intervals(table)
    if col_bounds is None:
        return None

    sep_x = [
        0.5 * (col_bounds[c][1] + col_bounds[c + 1][0])
        for c in range(table.num_cols - 1)
    ]
    _assign_columns(atoms, col_bounds, sep_x)
    _reconcile_low_confidence_atoms(table, atoms)

    if _is_two_panel_table(atoms, table.num_cols):
        half = table.num_cols // 2
        left_rows = _cluster_rows([a for a in atoms if a.col < half], 0, half)
        right_rows = _cluster_rows(
            [a for a in atoms if a.col >= half], half, table.num_cols
        )
        n_rows = max(len(left_rows), len(right_rows))
        row_groups = [
            (left_rows[i] if i < len(left_rows) else [])
            + (right_rows[i] if i < len(right_rows) else [])
            for i in range(n_rows)
        ]
    else:
        row_groups = _cluster_rows(atoms, 0, table.num_cols)
    if not row_groups:
        return None

    header_yranges = [
        (c.bbox.y0, c.bbox.y1)
        for c in table.cells
        if c.column_header and c.bbox is not None
    ]

    def is_header_row(group: list[_Atom]) -> bool:
        if not header_yranges:
            return False
        yc = sum(a.yc for a in group) / len(group)
        return any(y0 <= yc <= y1 for y0, y1 in header_yranges)

    new_cells: list[Cell] = []
    rows_for_md: list[list[Cell]] = []
    for r_idx, group in enumerate(row_groups):
        header_flag = is_header_row(group)
        spanning = [a for a in group if a.col_span > 1]
        row_cells: list[Cell] = []
        if spanning and len(group) == len(spanning):
            spanning.sort(key=lambda a: (a.yc, a.x0))
            col_start = min(a.col for a in spanning)
            col_end = max(a.col + a.col_span for a in spanning)
            cell = Cell(
                row=r_idx,
                col=col_start,
                row_span=1,
                col_span=col_end - col_start,
                text=" ".join(a.text for a in spanning),
                bbox=BBox(
                    x0=min(a.x0 for a in spanning),
                    y0=min(a.y0 for a in spanning),
                    x1=max(a.x1 for a in spanning),
                    y1=max(a.y1 for a in spanning),
                ),
                column_header=header_flag,
            )
            row_cells.append(cell)
        else:
            by_col: dict[int, list[_Atom]] = {c: [] for c in range(table.num_cols)}
            for atom in group:
                by_col[atom.col].append(atom)
            for c_idx in range(table.num_cols):
                col_atoms = sorted(by_col[c_idx], key=lambda a: (a.yc, a.x0))
                if col_atoms:
                    cell = Cell(
                        row=r_idx,
                        col=c_idx,
                        row_span=1,
                        col_span=1,
                        text=" ".join(a.text for a in col_atoms),
                        bbox=BBox(
                            x0=min(a.x0 for a in col_atoms),
                            y0=min(a.y0 for a in col_atoms),
                            x1=max(a.x1 for a in col_atoms),
                            y1=max(a.y1 for a in col_atoms),
                        ),
                        column_header=header_flag,
                    )
                else:
                    cell = Cell(
                        row=r_idx,
                        col=c_idx,
                        row_span=1,
                        col_span=1,
                        text="",
                        bbox=None,
                        column_header=header_flag,
                    )
                row_cells.append(cell)
        new_cells.extend(row_cells)
        rows_for_md.append(row_cells)

    _normalize_dropped_decimals(rows_for_md, table.num_cols)
    markdown = _table_markdown(rows_for_md, table.num_cols)
    return Table(
        num_rows=len(row_groups),
        num_cols=table.num_cols,
        cells=new_cells,
        markdown=markdown,
    )


def refine_table(
    table: Table,
    table_bbox: BBox,
    pdf_page: Any,
    renderer: Any,
    padding_pt: float = 4.0,
    min_px: int = 8,
) -> Table:
    """Refine a table with merged/misaligned rows using native PDF words or RapidOCR."""
    if not needs_refinement(table):
        return table

    col_bounds = _column_intervals(table)
    sep_x = (
        [
            0.5 * (col_bounds[c][1] + col_bounds[c + 1][0])
            for c in range(table.num_cols - 1)
        ]
        if col_bounds is not None
        else []
    )
    atoms = _extract_native_atoms(pdf_page, table_bbox, sep_x)
    if not atoms:
        try:
            atoms = _extract_ocr_atoms(renderer, table_bbox, padding_pt, min_px, pdf_page=pdf_page)
        except Exception as exc:
            _log.warning("Table OCR refinement failed: %s", exc)
            return table

    refined = refine_table_from_atoms(table, atoms)
    return refined if refined is not None else table
