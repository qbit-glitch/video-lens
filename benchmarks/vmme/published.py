"""Published Video-MME results, accepted only with a verifiable source.

Every entry needs an ``https`` URL, a verbatim quote that contains the number as written, and
the date it was retrieved. Validation happens when the object is built, so an unsourced
number cannot reach a report by any route.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

__all__ = ["SETTINGS", "SPLITS", "PublishedResult", "UnsourcedResult", "load_published"]

SPLITS = ("overall", "short", "medium", "long")
SETTINGS = ("no_subtitles", "subtitles")


class UnsourcedResult(ValueError):
    """A published number that cannot be traced to its source."""


def _number_forms(value: float) -> list[str]:
    """How the number may appear as written: its exact form, never a rounding of it."""
    forms = {repr(value)}
    if round(value, 1) == value:
        forms.add(f"{value:.1f}")
    if value == int(value):
        forms.add(str(int(value)))
    return sorted(forms, key=len, reverse=True)


def _quote_has_number(quote: str, value: float) -> bool:
    return any(re.search(rf"(?<![\d.]){re.escape(form)}(?![\d]|\.\d)", quote)
               for form in _number_forms(value))


@dataclass(frozen=True)
class PublishedResult:
    """One published Video-MME accuracy (0-100) with its provenance."""

    model: str
    paper: str
    venue: str
    year: int
    split: str
    setting: str
    accuracy: float
    source_url: str
    quote: str
    retrieved_on: str
    notes: str = ""
    locator: str = ""  # where in the source: table, row, column ('Table 3, medium, w/o subs')

    def __post_init__(self) -> None:
        who = f"{self.model} / {self.paper}"
        if not self.model.strip() or not self.paper.strip():
            raise UnsourcedResult("a published result needs a model and a paper name")
        if not self.source_url.startswith("https://"):
            raise UnsourcedResult(f"{who}: source_url must start with https://")
        if not self.quote.strip():
            raise UnsourcedResult(f"{who}: a verbatim quote is required")
        if not self.locator.strip():
            raise UnsourcedResult(f"{who}: a locator (table, row, column) is required")
        if self.split not in SPLITS or self.setting not in SETTINGS:
            raise UnsourcedResult(f"{who}: split must be one of {SPLITS} and setting one of "
                                  f"{SETTINGS}")
        if not 0.0 <= self.accuracy <= 100.0:
            raise UnsourcedResult(f"{who}: accuracy {self.accuracy} is outside 0-100")
        try:
            date.fromisoformat(self.retrieved_on)
        except ValueError as exc:
            raise UnsourcedResult(f"{who}: retrieved_on must be an ISO date") from exc
        if not _quote_has_number(self.quote, self.accuracy):
            raise UnsourcedResult(f"{who}: the quote does not contain the number "
                                  f"{self.accuracy} as written")


def load_published(path: Path) -> list[PublishedResult]:
    """Load and validate the registry; any bad entry raises :class:`UnsourcedResult`."""
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise UnsourcedResult(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise UnsourcedResult(f"{path} must contain a JSON list")
    rows: list[PublishedResult] = []
    for item in data:
        try:
            rows.append(PublishedResult(**item))
        except TypeError as exc:
            raise UnsourcedResult(f"missing field or unknown field in an entry: {exc}") from exc
    return rows
