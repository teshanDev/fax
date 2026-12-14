"""Watchlist loader and entity importance scorer (never discounts personal/legal/health/family)."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

import yaml

from app.db.models import Article, Story

HIGH_LEVERAGE_EVENT_TYPES = frozenset(
    {"scandal", "lawsuit", "health", "family", "leadership_change"}
)


@dataclass(frozen=True, slots=True)
class WatchlistEntry:
    """High-leverage entity definition loaded from backend/watchlist.yaml."""

    name: str
    category: str
    weight: float
    aliases: tuple[str, ...]
    finnhub_ticker: str | None = None


class Watchlist:
    """Matches stories against high-leverage entities without discounting sensitive events."""

    def __init__(self, entries: list[WatchlistEntry]) -> None:
        self.entries = entries
        self._patterns: list[tuple[WatchlistEntry, list[re.Pattern[str]]]] = [
            (
                entry,
                [
                    re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
                    for term in (entry.name, *entry.aliases)
                    if term.strip()
                ],
            )
            for entry in entries
        ]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Watchlist":
        """Load watchlist entities and weights from YAML."""
        file_path = Path(path)
        if not file_path.is_absolute():
            backend_root = Path(__file__).resolve().parents[2]
            candidate = backend_root / file_path
            if candidate.exists():
                file_path = candidate

        if not file_path.exists():
            return cls([])

        raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        entries: list[WatchlistEntry] = []
        for item in raw.get("entities") or []:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            entries.append(
                WatchlistEntry(
                    name=str(item["name"]),
                    category=str(item.get("category") or "other"),
                    weight=float(item.get("weight") or 0.5),
                    aliases=tuple(str(a) for a in (item.get("aliases") or [])),
                    finnhub_ticker=(
                        str(item["finnhub_ticker"]).upper()
                        if item.get("finnhub_ticker")
                        else None
                    ),
                )
            )
        return cls(entries)

    def score_story(
        self,
        story: Story,
        articles: list[Article],
    ) -> tuple[float, list[str]]:
        """Compute entity_importance in [0.0, 1.5] and matched entity names."""
        parts = [story.representative_title]
        for art in articles:
            parts.append(art.title)
            if art.snippet:
                parts.append(art.snippet)

        if story.entities_json:
            try:
                parsed = json.loads(story.entities_json)
                if isinstance(parsed, dict):
                    for key in ("people", "companies", "tickers", "institutions"):
                        vals = parsed.get(key) or []
                        parts.extend(str(v) for v in vals)
            except ValueError:
                pass

        haystack = "\n".join(parts)
        matched: list[WatchlistEntry] = []
        for entry, patterns in self._patterns:
            if any(pat.search(haystack) for pat in patterns):
                matched.append(entry)

        if not matched:
            return 0.0, []

        weights = sorted((m.weight for m in matched), reverse=True)
        score = weights[0] + 0.25 * sum(weights[1:])

        # Personal, legal, health, or family stories about watchlist entities are NEVER discounted.
        if story.event_type in HIGH_LEVERAGE_EVENT_TYPES:
            score *= 1.15

        return round(min(1.5, score), 4), [m.name for m in matched]
