"""Microsoft Table Transformer structure recognition for the spike.

The post-processing in this module is adapted from Microsoft's
``table-transformer`` repository (MIT), ``src/inference.py``:
https://github.com/microsoft/table-transformer

The vendored ``postprocess.py`` next to this file is Microsoft's original.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import torch
from fitz import Rect
from PIL import Image
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

from . import postprocess

STRUCTURE_CLASS_THRESHOLDS = {
    "table": 0.5,
    "table column": 0.5,
    "table row": 0.5,
    "table column header": 0.5,
    "table projected row header": 0.5,
    "table spanning cell": 0.5,
    "no object": 10,
}

DEFAULT_MODEL = "microsoft/table-transformer-structure-recognition"


def _box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    x_c, y_c, w, h = boxes.unbind(-1)
    return torch.stack(
        [x_c - 0.5 * w, y_c - 0.5 * h, x_c + 0.5 * w, y_c + 0.5 * h], dim=-1
    )


def _rescale_bboxes(out_bbox: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    img_w, img_h = size
    boxes = _box_cxcywh_to_xyxy(out_bbox)
    return boxes * torch.tensor(
        [img_w, img_h, img_w, img_h], dtype=torch.float32, device=boxes.device
    )


def objects_from_outputs(
    outputs: Any, image_size: tuple[int, int], id2label: dict[int, str]
) -> list[dict[str, Any]]:
    """Convert raw DETR outputs into TATR's object dictionaries."""
    logits = outputs["logits"] if "logits" in outputs else outputs["pred_logits"]
    probs = logits.softmax(-1)
    scores, labels = probs.max(-1)
    boxes = _rescale_bboxes(outputs["pred_boxes"][0], image_size)

    objects: list[dict[str, Any]] = []
    for score, label, box in zip(
        scores[0].tolist(), labels[0].tolist(), boxes.tolist()
    ):
        # transformers v5 adds a trailing "no object" class that is absent
        # from config.id2label.
        name = id2label.get(int(label), "no object")
        if name == "no object":
            continue
        objects.append(
            {"label": name, "score": float(score), "bbox": [float(v) for v in box]}
        )
    return objects


def iob(bbox1: Sequence[float], bbox2: Sequence[float]) -> float:
    intersection = Rect(bbox1).intersect(bbox2)
    area = Rect(bbox1).get_area()
    return intersection.get_area() / area if area > 0 else 0.0


def align_headers(
    headers: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Adjust the header boundary to the convex hull of the rows it covers."""
    aligned_headers: list[dict[str, Any]] = []

    for row in rows:
        row["column header"] = False

    header_row_nums: list[int] = []
    for header in headers:
        for row_num, row in enumerate(rows):
            row_height = row["bbox"][3] - row["bbox"][1]
            min_row_overlap = max(row["bbox"][1], header["bbox"][1])
            max_row_overlap = min(row["bbox"][3], header["bbox"][3])
            overlap_height = max_row_overlap - min_row_overlap
            if row_height and overlap_height / row_height >= 0.5:
                header_row_nums.append(row_num)

    if not header_row_nums:
        return aligned_headers

    header_rect = Rect()
    if header_row_nums[0] > 0:
        header_row_nums = list(range(header_row_nums[0] + 1)) + header_row_nums

    last_row_num = -1
    for row_num in header_row_nums:
        if row_num == last_row_num + 1:
            row = rows[row_num]
            row["column header"] = True
            header_rect = header_rect.include_rect(row["bbox"])
            last_row_num = row_num
        else:
            break

    aligned_headers.append({"bbox": list(header_rect)})
    return aligned_headers


def refine_table_structure(
    table_structure: dict[str, Any], class_thresholds: dict[str, float]
) -> dict[str, Any]:
    rows = table_structure["rows"]
    columns = table_structure["columns"]

    column_headers = table_structure["column headers"]
    column_headers = postprocess.apply_threshold(
        column_headers, class_thresholds["table column header"]
    )
    column_headers = postprocess.nms(column_headers)
    column_headers = align_headers(column_headers, rows)

    spanning_cells = [
        elem for elem in table_structure["spanning cells"] if not elem["projected row header"]
    ]
    projected_row_headers = [
        elem for elem in table_structure["spanning cells"] if elem["projected row header"]
    ]
    spanning_cells = postprocess.apply_threshold(
        spanning_cells, class_thresholds["table spanning cell"]
    )
    projected_row_headers = postprocess.apply_threshold(
        projected_row_headers, class_thresholds["table projected row header"]
    )
    spanning_cells += projected_row_headers
    spanning_cells = postprocess.align_supercells(spanning_cells, rows, columns)
    spanning_cells = postprocess.nms_supercells(spanning_cells)

    postprocess.header_supercell_tree(spanning_cells)

    table_structure["columns"] = columns
    table_structure["rows"] = rows
    table_structure["spanning cells"] = spanning_cells
    table_structure["column headers"] = column_headers
    return table_structure


def objects_to_structures(
    objects: list[dict[str, Any]],
    tokens: list[dict[str, Any]],
    class_thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    """Turn raw objects into a consistent set of rows, columns and headers."""
    tables = [obj for obj in objects if obj["label"] == "table"]
    table_structures: list[dict[str, Any]] = []

    for table in tables:
        table_objects = [obj for obj in objects if iob(obj["bbox"], table["bbox"]) >= 0.5]
        table_tokens = [token for token in tokens if iob(token["bbox"], table["bbox"]) >= 0.5]

        columns = [obj for obj in table_objects if obj["label"] == "table column"]
        rows = [obj for obj in table_objects if obj["label"] == "table row"]
        column_headers = [
            obj for obj in table_objects if obj["label"] == "table column header"
        ]
        spanning_cells = [
            obj for obj in table_objects if obj["label"] == "table spanning cell"
        ]
        for obj in spanning_cells:
            obj["projected row header"] = False
        projected_row_headers = [
            obj for obj in table_objects if obj["label"] == "table projected row header"
        ]
        for obj in projected_row_headers:
            obj["projected row header"] = True
        spanning_cells += projected_row_headers

        for obj in rows:
            obj["column header"] = False
            for header_obj in column_headers:
                if iob(obj["bbox"], header_obj["bbox"]) >= 0.5:
                    obj["column header"] = True

        rows = postprocess.refine_rows(rows, table_tokens, class_thresholds["table row"])
        columns = postprocess.refine_columns(
            columns, table_tokens, class_thresholds["table column"]
        )

        row_rect = Rect()
        for obj in rows:
            row_rect.include_rect(obj["bbox"])
        column_rect = Rect()
        for obj in columns:
            column_rect.include_rect(obj["bbox"])
        table["row_column_bbox"] = [
            column_rect[0],
            row_rect[1],
            column_rect[2],
            row_rect[3],
        ]
        table["bbox"] = table["row_column_bbox"]

        columns = postprocess.align_columns(columns, table["row_column_bbox"])
        rows = postprocess.align_rows(rows, table["row_column_bbox"])

        structure: dict[str, Any] = {
            "rows": rows,
            "columns": columns,
            "column headers": column_headers,
            "spanning cells": spanning_cells,
        }

        if len(rows) > 0 and len(columns) > 1:
            structure = refine_table_structure(structure, class_thresholds)

        table_structures.append(structure)

    return table_structures


def structure_to_cells(
    table_structure: dict[str, Any], tokens: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], float]:
    """Convert refined rows/columns/spans into cells with assigned text."""
    columns = table_structure["columns"]
    rows = table_structure["rows"]
    spanning_cells = table_structure["spanning cells"]
    cells: list[dict[str, Any]] = []
    subcells: list[dict[str, Any]] = []

    for column_num, column in enumerate(columns):
        for row_num, row in enumerate(rows):
            column_rect = Rect(list(column["bbox"]))
            row_rect = Rect(list(row["bbox"]))
            cell_rect = row_rect.intersect(column_rect)
            header = "column header" in row and row["column header"]
            cell = {
                "bbox": list(cell_rect),
                "column_nums": [column_num],
                "row_nums": [row_num],
                "column header": header,
            }

            cell["subcell"] = False
            for spanning_cell in spanning_cells:
                spanning_rect = Rect(list(spanning_cell["bbox"]))
                if (
                    spanning_rect.intersect(cell_rect).get_area()
                    / cell_rect.get_area()
                ) > 0.5:
                    cell["subcell"] = True
                    break

            if cell["subcell"]:
                subcells.append(cell)
            else:
                cell["projected row header"] = False
                cells.append(cell)

    for spanning_cell in spanning_cells:
        spanning_rect = Rect(list(spanning_cell["bbox"]))
        cell_columns: set[int] = set()
        cell_rows: set[int] = set()
        cell_rect: Rect | None = None
        header = True
        for subcell in subcells:
            subcell_rect = Rect(list(subcell["bbox"]))
            subcell_area = subcell_rect.get_area()
            if (
                subcell_rect.intersect(spanning_rect).get_area() / subcell_area
            ) > 0.5:
                if cell_rect is None:
                    cell_rect = Rect(list(subcell["bbox"]))
                else:
                    cell_rect.include_rect(Rect(list(subcell["bbox"])))
                cell_rows = cell_rows.union(set(subcell["row_nums"]))
                cell_columns = cell_columns.union(set(subcell["column_nums"]))
                header = (
                    header
                    and "column header" in subcell
                    and subcell["column header"]
                )
        if len(cell_rows) > 0 and len(cell_columns) > 0 and cell_rect is not None:
            cells.append(
                {
                    "bbox": list(cell_rect),
                    "column_nums": list(cell_columns),
                    "row_nums": list(cell_rows),
                    "column header": header,
                    "projected row header": spanning_cell["projected row header"],
                }
            )

    _, _, cell_match_scores = postprocess.slot_into_containers(cells, tokens)
    try:
        mean_match_score = sum(cell_match_scores) / len(cell_match_scores)
        min_match_score = min(cell_match_scores)
        confidence_score = (mean_match_score + min_match_score) / 2
    except ZeroDivisionError:
        confidence_score = 0.0

    for cell in cells:
        column_rect = Rect()
        for column_num in cell["column_nums"]:
            column_rect.include_rect(list(columns[column_num]["bbox"]))
        row_rect = Rect()
        for row_num in cell["row_nums"]:
            row_rect.include_rect(list(rows[row_num]["bbox"]))
        cell["bbox"] = list(column_rect.intersect(row_rect))

    span_nums_by_cell, _, _ = postprocess.slot_into_containers(
        cells,
        tokens,
        overlap_threshold=0.001,
        unique_assignment=True,
        forced_assignment=False,
    )

    for cell, cell_span_nums in zip(cells, span_nums_by_cell):
        cell_spans = [tokens[num] for num in cell_span_nums]
        cell["cell text"] = postprocess.extract_text_from_spans(
            cell_spans, remove_integer_superscripts=False
        )
        cell["spans"] = cell_spans

    num_rows = len(rows)
    rows = postprocess.sort_objects_top_to_bottom(rows)
    num_columns = len(columns)
    columns = postprocess.sort_objects_left_to_right(columns)

    min_y_values_by_row: dict[int, list[float]] = defaultdict(list)
    max_y_values_by_row: dict[int, list[float]] = defaultdict(list)
    min_x_values_by_column: dict[int, list[float]] = defaultdict(list)
    max_x_values_by_column: dict[int, list[float]] = defaultdict(list)
    for cell in cells:
        min_row = min(cell["row_nums"])
        max_row = max(cell["row_nums"])
        min_column = min(cell["column_nums"])
        max_column = max(cell["column_nums"])
        for span in cell["spans"]:
            min_x_values_by_column[min_column].append(span["bbox"][0])
            min_y_values_by_row[min_row].append(span["bbox"][1])
            max_x_values_by_column[max_column].append(span["bbox"][2])
            max_y_values_by_row[max_row].append(span["bbox"][3])

    for row_num, row in enumerate(rows):
        if min_x_values_by_column[0]:
            row["bbox"][0] = min(min_x_values_by_column[0])
        if min_y_values_by_row[row_num]:
            row["bbox"][1] = min(min_y_values_by_row[row_num])
        if max_x_values_by_column[num_columns - 1]:
            row["bbox"][2] = max(max_x_values_by_column[num_columns - 1])
        if max_y_values_by_row[row_num]:
            row["bbox"][3] = max(max_y_values_by_row[row_num])

    for column_num, column in enumerate(columns):
        if min_x_values_by_column[column_num]:
            column["bbox"][0] = min(min_x_values_by_column[column_num])
        if min_y_values_by_row[0]:
            column["bbox"][1] = min(min_y_values_by_row[0])
        if max_x_values_by_column[column_num]:
            column["bbox"][2] = max(max_x_values_by_column[column_num])
        if max_y_values_by_row[num_rows - 1]:
            column["bbox"][3] = max(max_y_values_by_row[num_rows - 1])

    for cell in cells:
        row_rect = Rect()
        column_rect = Rect()
        for row_num in cell["row_nums"]:
            row_rect.include_rect(list(rows[row_num]["bbox"]))
        for column_num in cell["column_nums"]:
            column_rect.include_rect(list(columns[column_num]["bbox"]))
        cell_rect = row_rect.intersect(column_rect)
        if cell_rect.get_area() > 0:
            cell["bbox"] = list(cell_rect)

    return cells, confidence_score


def cells_to_html(cells: list[dict[str, Any]]) -> str:
    """Render TATR cells as an HTML table (Microsoft's export format)."""
    import xml.etree.ElementTree as ET

    cells = sorted(cells, key=lambda k: min(k["column_nums"]))
    cells = sorted(cells, key=lambda k: min(k["row_nums"]))

    table = ET.Element("table")
    current_row = -1
    row: Any = None

    for cell in cells:
        this_row = min(cell["row_nums"])

        attrib = {}
        colspan = len(cell["column_nums"])
        if colspan > 1:
            attrib["colspan"] = str(colspan)
        rowspan = len(cell["row_nums"])
        if rowspan > 1:
            attrib["rowspan"] = str(rowspan)
        if this_row > current_row:
            current_row = this_row
            if cell["column header"]:
                cell_tag = "th"
                row = ET.SubElement(table, "thead")
            else:
                cell_tag = "td"
                row = ET.SubElement(table, "tr")
        tcell = ET.SubElement(row, cell_tag, attrib=attrib)
        tcell.text = cell["cell text"]

    return ET.tostring(table, encoding="unicode", short_empty_elements=False)


class TatrRecognizer:
    """Hugging Face Table Transformer with Microsoft's post-processing."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        thresholds: dict[str, float] | None = None,
        shortest_edge: int = 0,
    ) -> None:
        self.device = device
        self.shortest_edge = shortest_edge
        self.thresholds = dict(STRUCTURE_CLASS_THRESHOLDS)
        if thresholds:
            self.thresholds.update(thresholds)

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = (
            TableTransformerForObjectDetection.from_pretrained(model_name)
            .to(device)
            .eval()
        )

    def recognize(
        self, image: Image.Image, tokens: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {}
        if self.shortest_edge:
            kwargs["size"] = {
                "shortest_edge": self.shortest_edge,
                "longest_edge": int(self.shortest_edge * 1333 / 800),
            }
        inputs = self.processor(
            images=image, return_tensors="pt", **kwargs
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        objects = objects_from_outputs(
            outputs, image.size, self.model.config.id2label
        )
        if not any(obj["label"] == "table" for obj in objects):
            objects.append(
                {
                    "label": "table",
                    "score": 1.0,
                    "bbox": [0.0, 0.0, float(image.width), float(image.height)],
                }
            )

        structures = objects_to_structures(objects, tokens, self.thresholds)
        results: list[dict[str, Any]] = []
        for structure in structures:
            cells, confidence = structure_to_cells(structure, tokens)
            results.append(
                {
                    "rows": len(structure["rows"]),
                    "columns": len(structure["columns"]),
                    "cells": cells,
                    "confidence": confidence,
                    "html": cells_to_html(cells),
                }
            )
        return results
