"""Pydantic and dataclass schemas for the FAX collector."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    """Validated entry loaded from backend/sources.yaml."""

    name: str
    type: Literal["rss", "api", "scrape"]
    url: str
    field_hint: str
    credibility: float = Field(ge=0.0, le=1.0)
    adapter: str | None = None
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class CollectedItem:
    """Normalized article metadata emitted by a source adapter (headline + snippet only)."""

    url: str
    title: str
    snippet: str
    published_at: datetime | None
    raw_hash: str


@dataclass(frozen=True, slots=True)
class SourceRunResult:
    """Per-source execution stats for logging and CLI summaries."""

    source_name: str
    source_type: str
    status: Literal["ok", "error"]
    fetched_count: int = 0
    inserted_count: int = 0
    skipped_duplicate_count: int = 0
    error: str | None = None
