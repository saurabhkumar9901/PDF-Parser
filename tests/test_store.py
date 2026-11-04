from __future__ import annotations

from pathlib import Path

from pdfpipe.models import DocumentResult, Page, PageRoute
from pdfpipe.store import ArtifactStore, JobStore


def test_job_lifecycle(tmp_path: Path) -> None:
    jobs = JobStore(tmp_path / "jobs.db")
    job = jobs.enqueue("abc")
    assert job["status"] == "queued"

    claimed = jobs.claim_next()
    assert claimed is not None
    assert claimed["id"] == job["id"]
    assert claimed["status"] == "running"
    assert jobs.claim_next() is None

    jobs.progress(job["id"], 3, 10)
    jobs.finish(job["id"])

    finished = jobs.get(job["id"])
    assert finished is not None
    assert finished["status"] == "completed"
    assert finished["progress"] == 10


def test_failed_job_records_error(tmp_path: Path) -> None:
    jobs = JobStore(tmp_path / "jobs.db")
    job = jobs.enqueue("abc")
    jobs.claim_next()
    jobs.fail(job["id"], "boom")
    failed = jobs.get(job["id"])
    assert failed is not None
    assert failed["status"] == "failed"
    assert failed["error"] == "boom"


def test_artifact_roundtrip(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "data")
    result = DocumentResult(
        doc_id="deadbeef",
        source_name="x.pdf",
        sha256="deadbeef",
        page_count=1,
        pages=[Page(page_no=1, width=595, height=842, route=PageRoute.fast)],
        markdown="hello",
    )
    store.save_result(result)

    loaded = store.load_result("deadbeef")
    assert loaded is not None
    assert loaded.markdown == "hello"
    assert store.load_result("missing") is None
