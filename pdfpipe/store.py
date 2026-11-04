from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

from .models import DocumentResult


class ArtifactStore:
    """Content-addressed artifact layout under a single data directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def doc_dir(self, doc_id: str) -> Path:
        return self.root / doc_id

    def source_path(self, doc_id: str) -> Path:
        return self.doc_dir(doc_id) / "source.pdf"

    def crops_dir(self, doc_id: str) -> Path:
        path = self.doc_dir(doc_id) / "crops"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def result_path(self, doc_id: str) -> Path:
        return self.doc_dir(doc_id) / "document.json"

    def markdown_path(self, doc_id: str) -> Path:
        return self.doc_dir(doc_id) / "document.md"

    def vectors_path(self, doc_id: str) -> Path:
        return self.doc_dir(doc_id) / "vectors.npz"

    def manifest_path(self, doc_id: str) -> Path:
        return self.doc_dir(doc_id) / "vectors.jsonl"

    def save_result(self, result: DocumentResult) -> None:
        self.doc_dir(result.doc_id).mkdir(parents=True, exist_ok=True)
        self.result_path(result.doc_id).write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )
        self.markdown_path(result.doc_id).write_text(result.markdown, encoding="utf-8")

    def load_result(self, doc_id: str) -> DocumentResult | None:
        path = self.result_path(doc_id)
        if not path.exists():
            return None
        return DocumentResult.model_validate_json(path.read_text(encoding="utf-8"))

    def write_vectors(
        self,
        doc_id: str,
        entries: list[tuple[str, np.ndarray, dict]],
    ) -> None:
        if not entries:
            return
        self.doc_dir(doc_id).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.vectors_path(doc_id), **{key: array for key, array, _ in entries}
        )
        with open(self.manifest_path(doc_id), "w", encoding="utf-8") as handle:
            for _, _, meta in entries:
                handle.write(json.dumps(meta) + "\n")


class JobStore:
    """Durable job queue. One row per document, claimed by a single worker."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _init(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    total INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at)"
            )

    def enqueue(self, doc_id: str) -> dict:
        job_id = uuid.uuid4().hex
        now = time.time()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO jobs (id, doc_id, status, created_at, updated_at) VALUES (?, ?, 'queued', ?, ?)",
                (job_id, doc_id, now, now),
            )
        return self.get(job_id)  # type: ignore[return-value]

    def get(self, job_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row else None

    def latest_for_doc(self, doc_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE doc_id = ? ORDER BY created_at DESC LIMIT 1",
                (doc_id,),
            ).fetchone()
        return dict(row) if row else None

    def claim_next(self) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            updated = connection.execute(
                "UPDATE jobs SET status = 'running', updated_at = ? WHERE id = ? AND status = 'queued'",
                (time.time(), row["id"]),
            )
            if updated.rowcount != 1:
                return None
        return self.get(row["id"])

    def progress(self, job_id: str, done: int, total: int) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET progress = ?, total = ?, updated_at = ? WHERE id = ?",
                (done, total, time.time(), job_id),
            )

    def finish(self, job_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'completed', progress = total, updated_at = ? WHERE id = ?",
                (time.time(), job_id),
            )

    def fail(self, job_id: str, error: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
                (error[:2000], time.time(), job_id),
            )

    def counts(self) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
            ).fetchall()
        return {row["status"]: row["n"] for row in rows}
