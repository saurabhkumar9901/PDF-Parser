from __future__ import annotations

import base64
import hashlib
import os
import re
import sys
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pymupdf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import pipeline
from .config import Settings, get_settings
from .embeddings import make_embedder
from .search import VectorIndex
from .store import ArtifactStore, JobStore


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=10, ge=1, le=100)
    scope: Literal["all", "roi", "page"] = "all"


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = ArtifactStore(settings.data_dir)
        self.jobs = JobStore(settings.jobs_db)
        self.worker: Worker | None = None


def _job_payload(job: dict) -> dict:
    return {
        "job_id": job["id"],
        "doc_id": job["doc_id"],
        "status": job["status"],
        "progress": job["progress"],
        "total": job["total"],
        "error": job["error"],
    }


def _data_uri(path: Path) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def _discard(path: Path) -> None:
    """Best-effort cleanup: PyMuPDF can hold a failed-open handle on Windows."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def process_next_job(state: AppState) -> bool:
    """Claim and run one queued job. Returns False when the queue is empty."""
    job = state.jobs.claim_next()
    if job is None:
        return False

    doc_id = job["doc_id"]
    source = state.store.source_path(doc_id)
    try:
        pipeline.process_pdf(
            source,
            doc_id,
            state.store,
            state.settings,
            progress=lambda done, total: state.jobs.progress(job["id"], done, total),
        )
        state.jobs.finish(job["id"])
    except Exception as exc:
        state.jobs.fail(job["id"], f"{type(exc).__name__}: {exc}")
    return True


class Worker(threading.Thread):
    def __init__(self, state: AppState) -> None:
        super().__init__(daemon=True, name="pdfpipe-worker")
        self.state = state
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                if not process_next_job(self.state):
                    self._stop.wait(0.5)
            except Exception as exc:  # a dead worker would strand every later upload
                print(
                    f"worker error: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                self._stop.wait(1.0)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    state = AppState(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.start_worker:
            worker = Worker(state)
            worker.start()
            state.worker = worker
        yield
        if state.worker is not None:
            state.worker.stop()

    app = FastAPI(title="pdfpipe", version="0.1.0", lifespan=lifespan)
    app.state.pdf = state

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "data_dir": str(state.store.root),
            "embedder": settings.embedder if settings.embed_enabled else "disabled",
            "model": settings.colpali_model,
            "jobs": state.jobs.counts(),
        }

    @app.post("/documents", status_code=202)
    async def create_document(file: UploadFile = File(...)) -> dict:
        tmp_dir = state.store.root / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{uuid.uuid4().hex}.part"

        digest = hashlib.sha256()
        size = 0
        try:
            with open(tmp_path, "wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"file exceeds {settings.max_upload_mb} MB",
                        )
                    digest.update(chunk)
                    handle.write(chunk)

            if size == 0:
                raise HTTPException(status_code=400, detail="empty file")

            try:
                with pymupdf.open(str(tmp_path)) as pdf:
                    page_count = pdf.page_count
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"not a readable PDF: {exc}"
                ) from exc

            if page_count > settings.max_pages:
                raise HTTPException(
                    status_code=413,
                    detail=f"{page_count} pages exceeds the limit of {settings.max_pages}",
                )
        except HTTPException:
            _discard(tmp_path)
            raise
        except Exception:
            _discard(tmp_path)
            raise

        doc_id = digest.hexdigest()
        state.store.doc_dir(doc_id).mkdir(parents=True, exist_ok=True)
        os.replace(tmp_path, state.store.source_path(doc_id))

        existing = state.jobs.latest_for_doc(doc_id)
        if existing and existing["status"] in ("queued", "running"):
            return _job_payload(existing)

        if state.store.result_path(doc_id).exists():
            return {
                "job_id": existing["id"] if existing else None,
                "doc_id": doc_id,
                "status": "completed",
                "progress": 0,
                "total": 0,
                "error": None,
                "cached": True,
            }

        return _job_payload(state.jobs.enqueue(doc_id))

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_payload(job)

    @app.get("/documents/{doc_id}")
    def get_document(doc_id: str, inline: bool = False) -> dict:
        if not _ID_PATTERN.match(doc_id):
            raise HTTPException(status_code=404, detail="document not found")
        result = state.store.load_result(doc_id)
        if result is None:
            raise HTTPException(status_code=404, detail="document not found")
        payload = result.model_dump(mode="json")
        if inline:
            payload["images"] = {
                roi.id: _data_uri(Path(roi.image_path))
                for roi in result.rois
                if Path(roi.image_path).exists()
            }
        return payload

    @app.get("/documents/{doc_id}/crops/{name}")
    def get_crop(doc_id: str, name: str) -> FileResponse:
        if not _ID_PATTERN.match(doc_id):
            raise HTTPException(status_code=404, detail="crop not found")
        if Path(name).name != name:
            raise HTTPException(status_code=400, detail="invalid crop name")
        path = state.store.crops_dir(doc_id) / name
        if not path.exists():
            raise HTTPException(status_code=404, detail="crop not found")
        return FileResponse(path, media_type="image/png")

    @app.post("/search")
    def search(request: SearchRequest) -> dict:
        if not settings.embed_enabled:
            raise HTTPException(status_code=409, detail="embeddings are disabled")
        query_vector = make_embedder(settings).embed_queries([request.query])[0]
        results = VectorIndex(state.store.root).search(
            query_vector, request.k, request.scope
        )
        return {"query": request.query, "results": results}

    return app


def main() -> None:  # pragma: no cover - convenience entry point
    import uvicorn

    settings = get_settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":  # pragma: no cover
    main()
