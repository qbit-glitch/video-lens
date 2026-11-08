"""On-screen text with Apple's Vision framework (macOS, no model download)."""
from __future__ import annotations

import logging
from pathlib import Path

from video_lens.index.ocr_base import register_ocr

__all__ = ["AppleVisionOcr"]

logger = logging.getLogger(__name__)


@register_ocr("apple-vision")
class AppleVisionOcr:
    """VNRecognizeTextRequest at the accurate level, through pyobjc."""

    name = "apple-vision"

    def available(self) -> bool:
        """True when pyobjc's Vision bindings import (macOS with the ``ocr`` extra)."""
        try:
            import Foundation  # noqa: F401
            import Vision  # noqa: F401
        except ImportError:
            return False
        return True

    def read(self, image: Path) -> str:
        """Recognised lines of ``image`` joined by newlines; empty when there is no text."""
        import Foundation
        import Vision

        url = Foundation.NSURL.fileURLWithPath_(str(image))
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(True)
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"Vision text request failed: {error}")
        lines: list[str] = []
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if candidates:
                lines.append(str(candidates[0].string()))
        return "\n".join(lines)
