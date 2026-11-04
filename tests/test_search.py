from __future__ import annotations

from pathlib import Path

import numpy as np

from pdfpipe.search import VectorIndex, maxsim
from pdfpipe.store import ArtifactStore


def _meta(key: str, scope: str, doc_id: str) -> dict:
    return {
        "key": key,
        "doc_id": doc_id,
        "scope": scope,
        "page_no": 1,
        "roi_id": key if scope == "roi" else None,
        "kind": "table" if scope == "roi" else "page",
        "image_path": None,
        "text": None,
    }


def test_maxsim_sums_best_patch_per_query_token() -> None:
    query = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    document = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert maxsim(query, document) == 2.0


def test_search_ranks_relevant_document_first(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.write_vectors(
        "doc-a",
        [
            (
                "roi1",
                np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
                _meta("roi1", "roi", "doc-a"),
            )
        ],
    )
    store.write_vectors(
        "doc-b",
        [
            (
                "page1",
                np.array([[0.0, 1.0]], dtype=np.float32),
                _meta("page1", "page", "doc-b"),
            )
        ],
    )

    index = VectorIndex(tmp_path)
    results = index.search(np.array([[1.0, 0.0]], dtype=np.float32), k=5)

    assert [item["key"] for item in results] == ["roi1", "page1"]
    assert results[0]["score"] > results[1]["score"]


def test_search_scope_filter(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    store.write_vectors("doc-a", [("roi1", np.ones((1, 2), np.float32), _meta("roi1", "roi", "doc-a"))])
    store.write_vectors("doc-b", [("page1", np.ones((1, 2), np.float32), _meta("page1", "page", "doc-b"))])

    index = VectorIndex(tmp_path)
    results = index.search(np.ones((1, 2), np.float32), k=5, scope="page")
    assert [item["key"] for item in results] == ["page1"]
