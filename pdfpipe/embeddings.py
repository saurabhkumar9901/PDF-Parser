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
    """ColSmol multi-vector retriever via sentence-transformers.

    ``vidore/colSmol-500M`` (and ``...-256M``) ship as sentence-transformers
    ``MultiVectorEncoder`` models, so we use that loader rather than colpali_engine's
    ``ColIdefics3`` (which expects a base VLM + LoRA adapter layout).
    """

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from sentence_transformers import MultiVectorEncoder

            self._model = MultiVectorEncoder(self.model_name, device=self.device)

    def embed_images(self, images: list[Image.Image]) -> list[np.ndarray]:
        self._load()
        arrays = self._model.encode_document(
            images, convert_to_numpy=True, show_progress_bar=False
        )
        if isinstance(arrays, np.ndarray):
            arrays = [arrays]
        return [np.asarray(array, dtype=np.float32) for array in arrays]

    def embed_queries(self, texts: list[str]) -> list[np.ndarray]:
        self._load()
        arrays = self._model.encode_query(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        if isinstance(arrays, np.ndarray):
            arrays = [arrays]
        return [np.asarray(array, dtype=np.float32) for array in arrays]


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
