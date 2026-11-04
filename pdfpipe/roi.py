from __future__ import annotations

from PIL import Image
import pymupdf

from .models import BBox


def render_page(page: pymupdf.Page, dpi: int) -> Image.Image:
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


class PageRenderer:
    """Renders a page once at a fixed DPI and crops many regions from it."""

    def __init__(self, page: pymupdf.Page, dpi: int) -> None:
        self._page = page
        self._dpi = dpi
        self._image: Image.Image | None = None

    @property
    def image(self) -> Image.Image:
        if self._image is None:
            self._image = render_page(self._page, self._dpi)
        return self._image

    def crop(
        self,
        bbox: BBox,
        padding_pt: float,
        min_px: int,
    ) -> Image.Image | None:
        scale = self._dpi / 72.0
        left = max(0.0, (bbox.x0 - padding_pt) * scale)
        top = max(0.0, (bbox.y0 - padding_pt) * scale)
        right = min(float(self.image.width), (bbox.x1 + padding_pt) * scale)
        bottom = min(float(self.image.height), (bbox.y1 + padding_pt) * scale)

        if right - left < min_px or bottom - top < min_px:
            return None
        return self.image.crop((round(left), round(top), round(right), round(bottom)))
