from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def maxsim(query: np.ndarray, document: np.ndarray) -> float:
    """ColBERT late interaction: every query token takes its best document patch."""
    return float((query @ document.T).max(axis=1).sum())


class VectorIndex:
    """Brute-force MaxSim over every manifest on disk.

    Rebuilt per query. That is deliberate: corpora here are small (thousands of
    vectors) and a cache would only add staleness bugs.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def search(self, query: np.ndarray, k: int, scope: str = "all") -> list[dict]:
        query = np.asarray(query, dtype=np.float32)
        results: list[dict] = []

        for manifest_path in self.root.glob("*/vectors.jsonl"):
            archive_path = manifest_path.with_suffix(".npz")
            if not archive_path.exists():
                continue
            with np.load(archive_path) as archive:
                for line in manifest_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    meta = json.loads(line)
                    if scope != "all" and meta.get("scope") != scope:
                        continue
                    key = meta.get("key")
                    if key not in archive.files:
                        continue
                    results.append({**meta, "score": maxsim(query, archive[key])})

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:k]
