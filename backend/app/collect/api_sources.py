"""API-based source adapters (Hacker News, Finnhub, CSE, World Bank)."""

from typing import Any

import requests

from app.collect.base import BaseSource
from app.collect.models import CollectedItem, SourceConfig
from app.collect.normalize import canonicalize_url, clean_text, compute_raw_hash, parse_datetime
from app.core.config import settings


class HackerNewsSource(BaseSource):
    """Fetches top stories from the official Hacker News Firebase API."""

    def __init__(
        self,
        config: SourceConfig,
        *,
        max_items: int = 30,
        session: requests.Session | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        super().__init__(config, session=session, timeout_seconds=timeout_seconds)
        self.max_items = max_items

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        known_urls = existing_urls or set()
        base_v0 = self.config.url.rsplit("/", 1)[0]
        session, should_close = self._get_session()
        try:
            resp = session.get(self.config.url, timeout=self.timeout_seconds)
            resp.raise_for_status()
            story_ids = resp.json()
            if not isinstance(story_ids, list):
                raise RuntimeError("Unexpected Hacker News topstories payload")

            items: list[CollectedItem] = []
            for story_id in story_ids[: self.max_items]:
                hn_discussion_url = canonicalize_url(
                    f"https://news.ycombinator.com/item?id={story_id}"
                )
                if hn_discussion_url in known_urls:
                    continue

                item_resp = session.get(
                    f"{base_v0}/item/{story_id}.json",
                    timeout=self.timeout_seconds,
                )
                item_resp.raise_for_status()
                data = item_resp.json()
                if not isinstance(data, dict) or data.get("deleted") or data.get("dead"):
                    continue

                title = clean_text(data.get("title"), max_chars=500)
                if not title:
                    continue

                url = canonicalize_url(data.get("url") or hn_discussion_url)
                if not url or url in known_urls:
                    continue

                raw_snippet = data.get("text") or (
                    f"HN score {data.get('score', 0)}, {data.get('descendants', 0)} comments"
                )
                snippet = clean_text(raw_snippet, max_chars=500)
                published_at = parse_datetime(data.get("time"))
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
        finally:
            if should_close:
                session.close()


class FinnhubNewsSource(BaseSource):
    """Fetches market news from Finnhub using FINNHUB_API_KEY from env."""

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        api_key = settings.finnhub_api_key.get_secret_value()
        if not api_key:
            raise RuntimeError("FINNHUB_API_KEY is not configured")

        known_urls = existing_urls or set()
        session, should_close = self._get_session()
        try:
            resp = session.get(
                self.config.url,
                headers={"X-Finnhub-Token": api_key},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if should_close:
                session.close()

        if not isinstance(payload, list):
            raise RuntimeError("Unexpected Finnhub response format")

        items: list[CollectedItem] = []
        for entry in payload:
            if not isinstance(entry, dict):
                continue
            url = canonicalize_url(entry.get("url") or "")
            if not url or url in known_urls:
                continue
            title = clean_text(entry.get("headline"), max_chars=500)
            if not title:
                continue
            snippet = clean_text(entry.get("summary"), max_chars=500)
            published_at = parse_datetime(entry.get("datetime"))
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


class CSEAnnouncementsSource(BaseSource):
    """Fetches approved company announcements from Colombo Stock Exchange (cse.lk)."""

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        known_urls = existing_urls or set()
        session, should_close = self._get_session()
        try:
            resp = session.post(self.config.url, data={}, timeout=self.timeout_seconds)
            resp.raise_for_status()
            payload: Any = resp.json()
        finally:
            if should_close:
                session.close()

        if isinstance(payload, dict):
            rows = (
                payload.get("approvedAnnouncements")
                or payload.get("approvedAnnouncement")
                or payload.get("reqApprovedAnnouncement")
                or payload.get("data")
                or []
            )
        elif isinstance(payload, list):
            rows = payload
        else:
            raise RuntimeError("Unexpected CSE announcements payload")

        items: list[CollectedItem] = []
        for entry in rows[:50]:
            if not isinstance(entry, dict):
                continue
            ann_id = entry.get("announcementId") or entry.get("id")
            symbol = clean_text(str(entry.get("symbol") or ""), max_chars=40)
            company = clean_text(str(entry.get("companyName") or entry.get("company") or ""), max_chars=120)
            category = clean_text(
                str(entry.get("announcementCategory") or entry.get("category") or "Announcement"),
                max_chars=120,
            )
            remarks = clean_text(str(entry.get("remarks") or entry.get("description") or ""), max_chars=400)

            title_parts = [part for part in (symbol or company, category) if part]
            title = " - ".join(title_parts) if title_parts else remarks[:120]
            if not title:
                continue

            snippet = clean_text(f"{company}: {remarks}".strip(": "), max_chars=500)
            raw_url = entry.get("path") or (
                f"https://www.cse.lk/pages/company-announcements/company-announcements.component.html?id={ann_id}"
                if ann_id is not None
                else ""
            )
            if raw_url.startswith("/"):
                raw_url = f"https://www.cse.lk{raw_url}"
            url = canonicalize_url(raw_url)
            if not url or url in known_urls:
                continue

            published_at = parse_datetime(
                entry.get("createdDate") or entry.get("uploadedDate") or entry.get("dateOfAnnouncement")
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


class WorldBankNewsSource(BaseSource):
    """Fetches global economic news from the World Bank Search v2 API."""

    def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
        known_urls = existing_urls or set()
        session, should_close = self._get_session()
        try:
            resp = session.get(self.config.url, timeout=self.timeout_seconds)
            resp.raise_for_status()
            payload = resp.json()
        finally:
            if should_close:
                session.close()

        documents = payload.get("documents") if isinstance(payload, dict) else None
        if not isinstance(documents, dict):
            raise RuntimeError("Unexpected World Bank API response format")

        items: list[CollectedItem] = []
        for key, entry in documents.items():
            if key == "facets" or not isinstance(entry, dict):
                continue
            url = canonicalize_url(_unwrap_wb_field(entry.get("url")))
            if not url or url in known_urls:
                continue
            title = clean_text(_unwrap_wb_field(entry.get("title")), max_chars=500)
            if not title:
                continue
            snippet = clean_text(
                _unwrap_wb_field(entry.get("descr")) or _unwrap_wb_field(entry.get("contenttype")),
                max_chars=500,
            )
            published_at = parse_datetime(_unwrap_wb_field(entry.get("lnchdt")))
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


def _unwrap_wb_field(val: Any) -> str:
    if isinstance(val, dict):
        return str(val.get("cdata!") or val.get("value") or "")
    if val is None:
        return ""
    return str(val)


API_ADAPTERS: dict[str, type[BaseSource]] = {
    "hacker_news": HackerNewsSource,
    "finnhub": FinnhubNewsSource,
    "cse": CSEAnnouncementsSource,
    "world_bank": WorldBankNewsSource,
}
