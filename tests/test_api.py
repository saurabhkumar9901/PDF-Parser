from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pdfpipe import pipeline as pipeline_module
from pdfpipe.api import create_app, process_next_job
from pdfpipe.config import Settings
from pdfpipe.models import DocumentResult, Page, PageRoute


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", start_worker=False, embed_enabled=False)


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_process(source, doc_id, store, settings, progress=None):
        if progress is not None:
            progress(1, 1)
        result = DocumentResult(
            doc_id=doc_id,
            source_name=Path(source).name,
            sha256=doc_id,
            page_count=1,
            pages=[
                Page(
                    page_no=1,
                    width=595,
                    height=842,
                    route=PageRoute.fast,
                    markdown="hello",
                )
            ],
            markdown="hello",
        )
        store.save_result(result)
        return result

    monkeypatch.setattr(pipeline_module, "process_pdf", fake_process)


def test_upload_process_and_fetch(
    synthetic_pdf: Path,
    settings: Settings,
    fake_pipeline: None,
) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("sample.pdf", synthetic_pdf.read_bytes(), "application/pdf")},
        )
        assert response.status_code == 202
        payload = response.json()
        assert payload["status"] == "queued"

        assert process_next_job(app.state.pdf) is True

        job = client.get(f"/jobs/{payload['job_id']}").json()
        assert job["status"] == "completed"

        document = client.get(f"/documents/{payload['doc_id']}")
        assert document.status_code == 200
        body = document.json()
        assert body["markdown"] == "hello"
        assert body["schema_version"] == "1.0"


def test_duplicate_upload_is_cached(
    synthetic_pdf: Path,
    settings: Settings,
    fake_pipeline: None,
) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        first = client.post(
            "/documents",
            files={"file": ("sample.pdf", synthetic_pdf.read_bytes(), "application/pdf")},
        ).json()
        process_next_job(app.state.pdf)

        second = client.post(
            "/documents",
            files={"file": ("sample.pdf", synthetic_pdf.read_bytes(), "application/pdf")},
        )
        assert second.status_code == 202
        assert second.json()["status"] == "completed"
        assert second.json()["doc_id"] == first["doc_id"]


def test_rejects_non_pdf(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("bad.pdf", b"not really a pdf", "application/pdf")},
        )
    assert response.status_code == 400


def test_unknown_resources_return_404(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/jobs/nope").status_code == 404
        assert client.get("/documents/nope").status_code == 404


def test_search_disabled_returns_409(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post("/search", json={"query": "revenue"})
    assert response.status_code == 409


def test_health(settings: Settings) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
