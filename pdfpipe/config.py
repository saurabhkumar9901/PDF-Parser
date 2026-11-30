from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every field is overridable via PDFPIPE_<FIELD> env vars."""

    model_config = SettingsConfigDict(
        env_prefix="PDFPIPE_", env_file=".env", extra="ignore"
    )

    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    port: int = 8000
    start_worker: bool = True

    # --- page router (points and ratios are measured on the source page) ---
    # A page takes the PyMuPDF fast path only when it is unambiguously plain text.
    fast_path_min_chars: int = 200
    fast_path_max_image_ratio: float = 0.02
    fast_path_max_drawings: int = 20
    # Below this many characters a page is treated as scanned and OCR is forced.
    ocr_min_chars: int = 50

    # --- crops ---
    crop_dpi: int = 600
    crop_padding_pt: float = 4.0
    min_crop_px: int = 8

    # --- docling ---
    ocr_lang: str = "en"
    # Table structure engine. "v1" is the production TableFormer; "v2" selects
    # the TableFormerV2 preview model for A/B measurements.
    table_structure_engine: Literal["v1", "v2"] = "v1"
    # Scaling factor for the page images fed to Docling's layout + TableFormer
    # + OCR stages. 1.0 is standard; 2.0 upscales the internal render which
    # often fixes row banding on dense scanned tables without code changes.
    images_scale: float = 2.0

    # --- embeddings ---
    embed_enabled: bool = True
    embedder: Literal["colsmol", "stub"] = "colsmol"
    colpali_model: str = "vidore/ColSmolVLM-500M-Base-22750"
    embedding_device: str = "cpu"
    embed_pages: bool = True
    embed_rois: bool = True
    embed_page_dpi: int = 150
    embed_batch_size: int = 4

    # --- limits ---
    max_upload_mb: int = 100
    max_pages: int = 500

    @property
    def jobs_db(self) -> Path:
        return self.data_dir / "jobs.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    return Settings()
