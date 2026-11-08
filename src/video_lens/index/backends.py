"""Which embedder, OCR engine and captioner to use: injected ones win, else the registries."""
from __future__ import annotations

from dataclasses import dataclass

from video_lens.config import Settings
from video_lens.index.caption_base import Captioner, available_captioner
from video_lens.index.embed_base import Embedder, get_embedder
from video_lens.index.ocr_base import OcrEngine, available_ocr

__all__ = ["IndexBackends"]


@dataclass(frozen=True)
class IndexBackends:
    """Optional overrides (tests inject fakes); an unset field falls back to the registry."""

    embedder: Embedder | None = None
    ocr: OcrEngine | None = None
    captioner: Captioner | None = None

    def resolve_embedder(self, settings: Settings) -> Embedder:
        """The embedder to use; raises ``IndexUnavailable`` when there is none."""
        return self.embedder if self.embedder is not None else get_embedder(settings)

    def resolve_ocr(self) -> OcrEngine | None:
        """The OCR engine to use, or ``None`` when no engine can run."""
        return self.ocr if self.ocr is not None else available_ocr()

    def resolve_captioner(self, settings: Settings) -> Captioner | None:
        """The captioner to use, or ``None`` when no model can run."""
        return self.captioner if self.captioner is not None else available_captioner(settings)
