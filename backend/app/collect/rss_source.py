"""RSS/Atom ingestion adapter powered by requests + feedparser."""

import feedparser

from app.collect.base import BaseSource
from app.collect.models import CollectedItem
from app.collect.normalize import canonicalize_url, clean_text, compute_raw_hash, parse_datetime


class RSSSource(BaseSource):
    """Fetches and parses RSS/Atom feeds with snippet truncation and normalization."""

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        known_urls = existing_urls or set()
        session, should_close = self._get_session()
        try:
            response = session.get(self.config.url, timeout=self.timeout_seconds)
            response.raise_for_status()
            feed = feedparser.parse(response.content)
        finally:
            if should_close:
                session.close()

        if getattr(feed, "bozo", False) and not getattr(feed, "entries", None):
            exc = getattr(feed, "bozo_exception", None)
            raise RuntimeError(f"Malformed RSS feed: {exc}")

        items: list[CollectedItem] = []
        for entry in feed.entries:
            raw_link = entry.get("link") or ""
            url = canonicalize_url(raw_link)
            if not url or url in known_urls:
                continue

            title = clean_text(entry.get("title"), max_chars=500)
            if not title:
                continue

            raw_summary = entry.get("summary") or entry.get("description") or ""
            snippet = clean_text(raw_summary, max_chars=500)
            published_at = parse_datetime(
                entry.get("published_parsed")
                or entry.get("updated_parsed")
                or entry.get("published")
                or entry.get("updated")
            )
            items.append(
                CollectedItem(
                    url=url,
                    title=title,
                    snippet=snippet,
                    published_at=published_at,
                    raw_hash=compute_raw_hash(title, snippet),
                )
            )
        return items
