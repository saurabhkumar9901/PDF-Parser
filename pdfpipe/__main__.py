from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .pipeline import process_pdf
from .store import ArtifactStore


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _serve(args: argparse.Namespace, settings: Settings) -> None:
    import uvicorn

    from .api import create_app

    uvicorn.run(
        create_app(settings),
        host=args.host or settings.host,
        port=args.port or settings.port,
    )


def _ingest(args: argparse.Namespace, settings: Settings) -> None:
    updates: dict[str, Any] = {}
    if args.no_embeddings:
        updates["embed_enabled"] = False
    if getattr(args, "table_engine", None):
        updates["table_structure_engine"] = args.table_engine
    if getattr(args, "artifacts_path", None):
        updates["artifacts_path"] = args.artifacts_path
    if updates:
        settings = settings.model_copy(update=updates)

    store = ArtifactStore(settings.data_dir)
    for raw in args.files:
        path = Path(raw)
        doc_id = _sha256(path)
        destination = store.source_path(doc_id)
        if path.resolve() != destination.resolve():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)

        result = process_pdf(destination, doc_id, store, settings)
        tables = sum(
            1 for page in result.pages for block in page.blocks if block.type == "table"
        )
        print(
            f"{path.name}: pages={result.page_count} tables={tables} "
            f"rois={len(result.rois)} doc_id={doc_id}"
        )
        for warning in result.warnings:
            print(f"  warning: {warning}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pdfpipe")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run the HTTP service")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)

    ingest = subparsers.add_parser("ingest", help="process PDFs without the API")
    ingest.add_argument("files", nargs="+")
    ingest.add_argument("--no-embeddings", action="store_true")
    ingest.add_argument(
        "--table-engine",
        choices=["v1", "v2", "granite"],
        help="table structure engine (default: PDFPIPE_TABLE_STRUCTURE_ENGINE)",
    )
    ingest.add_argument(
        "--artifacts-path",
        type=Path,
        default=None,
        help="directory containing downloaded model artifacts",
    )

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "serve":
        _serve(args, settings)
    elif args.command == "ingest":
        _ingest(args, settings)


if __name__ == "__main__":
    main()
