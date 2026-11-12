from __future__ import annotations

import hashlib
import threading
from typing import Protocol

import numpy as np
from PIL import Image

from .config import Settings


class Embedder(Protocol):
    def embed_images(self, images: list[Image.Image]) -> list[np.ndarray]: ...

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]: ...


class StubEmbedder:
    """Deterministic stand-in so the pipeline is testable without model weights."""

    def __init__(self, dim: int = 32, patches: int = 4) -> None:
        self.dim = dim
        self.patches = patches

    def _vectors(self, seed_bytes: bytes, patches: int) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        return rng.standard_normal((patches, self.dim), dtype=np.float32)

    def embed_images(self, images: list[Image.Image]) -> list[np.ndarray]:
        out = []
        for image in images:
            payload = image.convert("RGB").resize((16, 16)).tobytes()
            out.append(self._vectors(payload, self.patches))
        return out

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vectors(text.encode("utf-8"), self.patches) for text in texts]


class ColSmolEmbedder:
    """ColIdefics3 (ColSmol) multi-vector retriever, CPU or CUDA.

    Loads a self-contained ColIdefics3 checkpoint (e.g.
    ``vidore/ColSmolVLM-500M-Base-22750``). The 256 M variant is selectable via
    ``PDFPIPE_COLPALI_MODEL`` (e.g. ``vidore/ColSmolVLM-Instruct-256M-base``).
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._processor = None
        self._torch = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from colpali_engine.models import ColIdefics3, ColIdefics3Processor

            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
            self._model = (
                ColIdefics3.from_pretrained(
                    self.model_name,
                    torch_dtype=dtype,
                    device_map=self.device,
                )
                .eval()
            )
            self._processor = ColIdefics3Processor.from_pretrained(self.model_name)
            self._torch = torch

    def _forward(self, batch) -> list[np.ndarray]:
        torch = self._torch
        with torch.no_grad():
            embeddings = self._model(**batch)
        return [row.detach().cpu().float().numpy() for row in embeddings]

    def embed_images(self, images: list[Image.Image]) -> list[np.ndarray]:
        self._load()
        batch = self._processor.process_images(images).to(self._model.device)
        return self._forward(batch)

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]:
        self._load()
        batch = self._processor.process_queries(texts).to(self._model.device)
        return self._forward(batch)


_embedders: dict[tuple[str, str, str], Embedder] = {}
_embedders_lock = threading.Lock()


def make_embedder(settings: Settings) -> Embedder:
    key = (settings.embedder, settings.colpali_model, settings.embedding_device)
    with _embedders_lock:
        embedder = _embedders.get(key)
        if embedder is None:
            if settings.embedder == "stub":
                embedder = StubEmbedder()
            else:
                embedder = ColSmolEmbedder(settings.colpali_model, settings.embedding_device)
            _embedders[key] = embedder
        return embedder
