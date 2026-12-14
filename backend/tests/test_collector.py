"""Tests for the FAX Collector, scrapers, dedupe, and /debug/articles (no live network)."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.collect.api_sources import CSEAnnouncementsSource, HackerNewsSource, WorldBankNewsSource
from app.collect.base import BaseSource
from app.collect.models import CollectedItem, SourceConfig
from app.collect.normalize import compute_raw_hash
from app.collect.registry import load_sources
from app.collect.rss_source import RSSSource
from app.collect.scrapers import CBSLPressReleasesScraper, DailyFTScraper, DailyMirrorScraper
from app.collect.service import CollectorService
from app.core.config import Settings
from app.db.session import Base, get_db_session
from app.main import app

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _mock_response(*, text: str = "", content: bytes = b"", json_data: Any = None, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.content = content or text.encode("utf-8")
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


async def _create_test_session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(bind=engine, expire_on_commit=False), engine


def test_sources_yaml_loads_all_required_sources() -> None:
    sources_path = Path(__file__).resolve().parents[1] / "sources.yaml"
    configs = load_sources(sources_path)
    names = {c.name for c in configs}
    expected = {
        "Hacker News",
        "The Verge",
        "Ars Technica",
        "TechCrunch",
        "EconomyNext",
        "Daily FT",
        "Daily Mirror Business",
        "Newswire",
        "CBSL Press Releases",
        "CSE Announcements",
        "Finnhub News",
        "Reuters Business & World",
        "IMF News",
        "World Bank News",
    }
    assert expected.issubset(names)


def test_rss_and_scrapers_parse_recorded_fixtures() -> None:
    rss_bytes = (FIXTURES / "sample_rss.xml").read_bytes()
    rss_session = MagicMock()
    rss_session.get.return_value = _mock_response(content=rss_bytes)
    rss_cfg = SourceConfig(
        name="Tech Sample",
        type="rss",
        url="https://example.com/rss",
        field_hint="tech",
        credibility=0.8,
    )
    rss_items = RSSSource(rss_cfg, session=rss_session).fetch()
    assert len(rss_items) == 2
    # Tracking query parameters are stripped cleanly
    assert rss_items[0].url == "https://example.com/news/openai-pricing"
    assert rss_items[0].snippet == "Lower token costs benefit freelance AI agent builders."

    # Daily FT scraper
    ft_html = (FIXTURES / "daily_ft.html").read_text(encoding="utf-8")
    ft_session = MagicMock()
    ft_session.get.return_value = _mock_response(text=ft_html)
    ft_cfg = SourceConfig(
        name="Daily FT",
        type="scrape",
        adapter="daily_ft",
        url="https://www.ft.lk/business",
        field_hint="sri_lanka_legal_economic",
        credibility=0.85,
    )
    ft_items = DailyFTScraper(ft_cfg, session=ft_session).fetch()
    assert len(ft_items) == 1
    assert "Treasury bill yields" in ft_items[0].title

    # Daily Mirror scraper
    dm_html = (FIXTURES / "daily_mirror.html").read_text(encoding="utf-8")
    dm_session = MagicMock()
    dm_session.get.return_value = _mock_response(text=dm_html)
    dm_cfg = SourceConfig(
        name="Daily Mirror Business",
        type="scrape",
        adapter="daily_mirror",
        url="https://www.dailymirror.lk/business",
        field_hint="sri_lanka_legal_economic",
        credibility=0.8,
    )
    dm_items = DailyMirrorScraper(dm_cfg, session=dm_session).fetch()
    assert len(dm_items) == 1
    assert "LKR holds steady" in dm_items[0].title

    # CBSL scraper
    cbsl_html = (FIXTURES / "cbsl_press.html").read_text(encoding="utf-8")
    cbsl_session = MagicMock()
    cbsl_session.get.return_value = _mock_response(text=cbsl_html)
    cbsl_cfg = SourceConfig(
        name="CBSL Press Releases",
        type="scrape",
        adapter="cbsl",
        url="https://www.cbsl.gov.lk/en/press/press-releases",
        field_hint="sri_lanka_legal_economic",
        credibility=0.98,
    )
    cbsl_items = CBSLPressReleasesScraper(cbsl_cfg, session=cbsl_session).fetch()
    assert len(cbsl_items) == 1
    assert cbsl_items[0].url == "https://www.cbsl.gov.lk/en/node/18999"


def test_api_adapters_and_unchanged_item_skip() -> None:
    hn_session = MagicMock()
    hn_session.get.side_effect = [
        _mock_response(json_data=[101, 102]),
        _mock_response(
            json_data={
                "id": 102,
                "title": "Ask HN: Freelance AI agent stack",
                "text": "What frameworks are working in production?",
                "time": 1765600000,
            }
        ),
    ]
    hn_cfg = SourceConfig(
        name="Hacker News",
        type="api",
        adapter="hacker_news",
        url="https://hacker-news.firebaseio.com/v0/topstories.json",
        field_hint="tech",
        credibility=0.78,
    )
    # 101 is already known -> never refetched
    items = HackerNewsSource(hn_cfg, session=hn_session).fetch(
        existing_urls={"https://news.ycombinator.com/item?id=101"}
    )
    assert len(items) == 1
    assert items[0].url == "https://news.ycombinator.com/item?id=102"
    assert hn_session.get.call_count == 2  # topstories + item 102 only

    # CSE Announcements
    cse_session = MagicMock()
    cse_session.post.return_value = _mock_response(
        json_data={
            "approvedAnnouncements": [
                {
                    "announcementId": 9001,
                    "symbol": "JKH.N0000",
                    "company": "John Keells Holdings PLC",
                    "announcementCategory": "Dividend",
                    "remarks": "Interim dividend declared.",
                    "createdDate": 1797004778000,
                }
            ]
        }
    )
    cse_cfg = SourceConfig(
        name="CSE Announcements",
        type="api",
        adapter="cse",
        url="https://www.cse.lk/api/approvedAnnouncement",
        field_hint="markets",
        credibility=0.98,
    )
    cse_items = CSEAnnouncementsSource(cse_cfg, session=cse_session).fetch()
    assert len(cse_items) == 1
    assert "JKH.N0000" in cse_items[0].title

    # World Bank API (including cdata! wrapped values)
    wb_session = MagicMock()
    wb_session.get.return_value = _mock_response(
        json_data={
            "documents": {
                "facets": {},
                "D1": {
                    "title": {"cdata!": "South Asia Economic Update"},
                    "url": "https://www.worldbank.org/en/news/feature/2026/12/13/sa",
                    "descr": {"cdata!": "Regional growth outlook."},
                    "lnchdt": "2026-12-13T00:00:00Z",
                },
            }
        }
    )
    wb_cfg = SourceConfig(
        name="World Bank News",
        type="api",
        adapter="world_bank",
        url="https://search.worldbank.org/api/v2/news?format=json&rows=20&os=0",
        field_hint="global_economics",
        credibility=0.95,
    )
    wb_items = WorldBankNewsSource(wb_cfg, session=wb_session).fetch()
    assert len(wb_items) == 1
    assert wb_items[0].title == "South Asia Economic Update"


def test_collector_isolates_failures_dedupes_and_serves_debug_endpoint() -> None:
    class _StaticSource(BaseSource):
        def __init__(self, config: SourceConfig, items: list[CollectedItem]) -> None:
            super().__init__(config)
            self._items = items
            self.seen_existing_counts: list[int] = []

        def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
            known = existing_urls or set()
            self.seen_existing_counts.append(len(known))
            return [item for item in self._items if item.url not in known]

    class _FailingSource(BaseSource):
        def fetch(self, *, existing_urls: set[str] | None = None) -> list[CollectedItem]:
            raise RuntimeError("503 Service Unavailable")

    async def run() -> None:
        session_factory, engine = await _create_test_session_factory()
        try:
            shared_hash = compute_raw_hash("Shared Story", "Same content")
            src1_cfg = SourceConfig(
                name="Source A",
                type="rss",
                url="https://a.example.com/rss",
                field_hint="tech",
                credibility=0.8,
            )
            src2_cfg = SourceConfig(
                name="Broken Source",
                type="scrape",
                url="https://broken.example.com",
                field_hint="sri_lanka_legal_economic",
                credibility=0.8,
            )
            src3_cfg = SourceConfig(
                name="Source C",
                type="rss",
                url="https://c.example.com/rss",
                field_hint="markets",
                credibility=0.9,
            )

            src1 = _StaticSource(
                src1_cfg,
                [
                    CollectedItem(
                        url="https://a.example.com/1",
                        title="Shared Story",
                        snippet="Same content",
                        published_at=datetime.now(UTC),
                        raw_hash=shared_hash,
                    )
                ],
            )
            src3 = _StaticSource(
                src3_cfg,
                [
                    # Different URL, identical raw_hash -> must dedupe by hash!
                    CollectedItem(
                        url="https://c.example.com/mirror",
                        title="Shared Story",
                        snippet="Same content",
                        published_at=datetime.now(UTC),
                        raw_hash=shared_hash,
                    ),
                    CollectedItem(
                        url="https://c.example.com/2",
                        title="CSE Gains 1.2%",
                        snippet="Banking stocks rallied.",
                        published_at=datetime.now(UTC),
                        raw_hash=compute_raw_hash("CSE Gains 1.2%", "Banking stocks rallied."),
                    ),
                ],
            )

            adapters = {
                "Source A": src1,
                "Broken Source": _FailingSource(src2_cfg),
                "Source C": src3,
            }
            service = CollectorService(
                settings=Settings(),
                session_factory=session_factory,
                adapter_factory=lambda cfg: adapters[cfg.name],
            )

            first_run = await service.collect_once([src1_cfg, src2_cfg, src3_cfg])
            by_name = {r.source_name: r for r in first_run}
            assert by_name["Source A"].status == "ok"
            assert by_name["Source A"].inserted_count == 1
            assert by_name["Broken Source"].status == "error"
            assert "503 Service Unavailable" in (by_name["Broken Source"].error or "")
            assert by_name["Source C"].status == "ok"
            assert by_name["Source C"].inserted_count == 1
            assert by_name["Source C"].skipped_duplicate_count == 1

            # Second run: known URLs are passed to sources so unchanged items aren't refetched
            second_run = await service.collect_once([src1_cfg, src3_cfg])
            assert all(r.inserted_count == 0 for r in second_run)
            assert src1.seen_existing_counts[1] == 2

            # Verify GET /debug/articles?limit=50
            async def override_db():
                async with session_factory() as session:
                    yield session

            app.dependency_overrides[get_db_session] = override_db
            try:
                with TestClient(app) as client:
                    resp = client.get("/debug/articles?limit=50")
                assert resp.status_code == 200
                data = resp.json()
                assert len(data) == 2
                assert {item["title"] for item in data} == {"Shared Story", "CSE Gains 1.2%"}
            finally:
                app.dependency_overrides.clear()
        finally:
            await engine.dispose()

    asyncio.run(run())
