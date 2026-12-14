"""Tests for the understanding layer: embeddings, clusterer, classifier, watchlist, funnel."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.db.models import Article, Source, Story
from app.db.session import Base
from app.llm.base import LLMProvider, ProviderEmbeddingResult, ProviderStructuredResult
from app.llm.pricing import ModelPricing, PricingCatalog
from app.llm.rate_limit import AsyncRateLimiter
from app.llm.repository import LLMRepository
from app.llm.service import LLMService
from app.understand.clusterer import cluster_articles
from app.understand.embeddings import embed_pending_articles
from app.understand.funnel import select_candidates
from app.understand.pipeline import run_understanding_pipeline
from app.understand.watchlist import Watchlist

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class _StubUnderstandingProvider(LLMProvider):
    """Deterministic fake provider for embeddings and batched classification."""

    name = "openai"

    def __init__(self) -> None:
        self.embed_calls: list[list[str]] = []
        self.chat_calls: list[list[dict[str, Any]]] = []

    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_input: str,
        schema_model: type[BaseModel],
        temperature: float = 0.0,
    ) -> ProviderStructuredResult:
        batch = json.loads(user_input)
        self.chat_calls.append(batch)

        classified = []
        for item in batch:
            title_lower = item["title"].lower()
            if "scandal" in title_lower or "ceo" in title_lower:
                field = "stocks"
                event_type = "scandal"
                entities = {
                    "people": ["Sam Altman"],
                    "companies": ["OpenAI"],
                    "tickers": [],
                    "institutions": [],
                }
            elif "cbsl" in title_lower or "treasury" in title_lower:
                field = "lk_legal_econ"
                event_type = "policy"
                entities = {
                    "people": [],
                    "companies": ["CAL"],
                    "tickers": [],
                    "institutions": ["CBSL"],
                }
            elif "fed" in title_lower or "imf" in title_lower:
                field = "global_econ"
                event_type = "macro_data"
                entities = {
                    "people": [],
                    "companies": [],
                    "tickers": [],
                    "institutions": ["IMF"],
                }
            else:
                field = "tech"
                event_type = "product"
                entities = {
                    "people": [],
                    "companies": [],
                    "tickers": [],
                    "institutions": [],
                }

            classified.append(
                {
                    "story_id": item["story_id"],
                    "field": field,
                    "entities": entities,
                    "event_type": event_type,
                }
            )

        return ProviderStructuredResult(
            raw_text=json.dumps({"items": classified}),
            prompt_tokens=len(batch) * 120,
            completion_tokens=len(batch) * 45,
            provider="openai",
            model=model,
        )

    async def embed(
        self,
        *,
        model: str,
        texts: list[str],
        dimensions: int,
    ) -> ProviderEmbeddingResult:
        import hashlib
        import math

        self.embed_calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            if "cbsl rate decision" in low:
                vec = [1.0] + [0.0] * (dimensions - 1)
            elif "scandal" in low:
                vec = [0.0, 1.0] + [0.0] * (dimensions - 2)
            else:
                # Deterministic pseudo-random unit vector per distinct text
                digest = hashlib.sha256(low.encode("utf-8")).digest()
                raw = [
                    ((digest[(2 * d) % 32] << 8) | digest[(2 * d + 1) % 32]) / 32768.0 - 1.0
                    for d in range(dimensions)
                ]
                # Keep first two dims small so unrelated stories don't collide with CBSL/scandal
                raw[0] *= 0.05
                raw[1] *= 0.05
                norm = math.sqrt(sum(x * x for x in raw)) or 1.0
                vec = [round(x / norm, 6) for x in raw]
            vectors.append(vec)
        return ProviderEmbeddingResult(
            vectors=vectors,
            prompt_tokens=len(texts) * 25,
            provider="openai",
            model=model,
        )


async def _noop_sleep(_: float) -> None:
    return None


async def _setup_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(bind=engine, expire_on_commit=False), engine


def _make_settings(*, funnel_limit: int = 60) -> Settings:
    return Settings(
        llm_provider="openai",
        llm_fallback_provider="gemini",
        llm_cheap_model="test-cheap-openai",
        llm_mid_model="test-mid-openai",
        llm_strong_model="test-strong-openai",
        embedding_model="test-embed-openai",
        embedding_dim=16,
        watchlist_file=str(Path(__file__).resolve().parents[1] / "watchlist.yaml"),
        cluster_similarity_threshold=0.85,
        cluster_time_window_hours=48,
        candidate_funnel_limit=funnel_limit,
        candidate_window_hours=36,
        daily_budget_usd=5.0,
        monthly_budget_usd=20.0,
        llm_rate_limit_rpm=6000,
        openai_api_key=SecretStr("sk-test"),
    )


def _make_pricing() -> PricingCatalog:
    # Realistic cheap-tier & small-embedding test rates (per 1M tokens)
    return PricingCatalog(
        {
            "openai": {
                "test-cheap-openai": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
                "test-embed-openai": ModelPricing(input_per_1m=0.02, output_per_1m=0.0),
            }
        }
    )


def _build_llm_service(session_factory, provider: LLMProvider, cfg: Settings) -> LLMService:
    return LLMService(
        settings=cfg,
        repository=LLMRepository(session_factory),
        providers={"openai": provider},
        pricing=_make_pricing(),
        rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
        retry_base_delay=0.0,
        sleep_fn=_noop_sleep,
    )


def test_embeddings_skip_already_embedded_and_clusterer_merges_with_time_window() -> None:
    async def run() -> None:
        sf, engine = await _setup_db()
        try:
            cfg = _make_settings()
            provider = _StubUnderstandingProvider()
            llm = _build_llm_service(sf, provider, cfg)
            now = datetime.now(UTC)

            async with sf() as session:
                s1 = Source(
                    name="Source 1",
                    type="rss",
                    url="https://s1.example.com",
                    field_hint="lk_legal_econ",
                    credibility=0.9,
                )
                s2 = Source(
                    name="Source 2",
                    type="scrape",
                    url="https://s2.example.com",
                    field_hint="lk_legal_econ",
                    credibility=0.85,
                )
                session.add_all([s1, s2])
                await session.flush()

                # Two articles on same event within 2 hours, one already embedded
                a1 = Article(
                    source_id=s1.id,
                    url="https://s1.example.com/cbsl-1",
                    title="CBSL rate decision keeps policy rate steady",
                    snippet="Central bank cites stable inflation.",
                    published_at=now - timedelta(hours=2),
                    fetched_at=now,
                    field_hint="lk_legal_econ",
                    raw_hash="hash-a1",
                    embedding=[1.0] + [0.0] * 15,  # already embedded -> must be skipped!
                )
                a2 = Article(
                    source_id=s2.id,
                    url="https://s2.example.com/cbsl-2",
                    title="CBSL rate decision holds steady at review",
                    snippet="Markets react to CBSL hold.",
                    published_at=now,
                    fetched_at=now,
                    field_hint="lk_legal_econ",
                    raw_hash="hash-a2",
                )
                # Same topic but 72 hours earlier -> outside 48h window -> separate story!
                a3 = Article(
                    source_id=s1.id,
                    url="https://s1.example.com/cbsl-old",
                    title="CBSL rate decision preview",
                    snippet="Old preview from 3 days ago.",
                    published_at=now - timedelta(hours=72),
                    fetched_at=now,
                    field_hint="lk_legal_econ",
                    raw_hash="hash-a3",
                )
                session.add_all([a1, a2, a3])
                await session.commit()

            embedded_count = await embed_pending_articles(sf, llm)
            assert embedded_count == 2  # a1 skipped, only a2 and a3 embedded
            assert len(provider.embed_calls) == 1
            assert len(provider.embed_calls[0]) == 2

            stats = await cluster_articles(sf, similarity_threshold=0.85, time_window_hours=48)
            assert stats.articles_clustered == 3
            assert stats.new_stories == 2
            assert stats.merged_into_existing == 1

            async with sf() as session:
                stories = (
                    await session.execute(select(Story).order_by(Story.last_updated.desc()))
                ).scalars().all()
            assert len(stories) == 2
            recent_story = stories[0]
            assert recent_story.article_count == 2
            assert recent_story.source_count == 2
            # 1 new distinct source over 2 hours = 0.5/hr
            assert recent_story.velocity == pytest.approx(0.5, abs=0.01)
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_ceo_personal_scandal_survives_candidate_funnel_and_reports_cost() -> None:
    async def run() -> None:
        sf, engine = await _setup_db()
        try:
            cfg = _make_settings(funnel_limit=60)
            provider = _StubUnderstandingProvider()
            llm = _build_llm_service(sf, provider, cfg)
            now = datetime.now(UTC)

            async with sf() as session:
                tech_src = Source(
                    name="Tech Blog",
                    type="rss",
                    url="https://tech.example.com",
                    field_hint="tech",
                    credibility=0.80,
                )
                wire_src = Source(
                    name="Business Wire",
                    type="rss",
                    url="https://wire.example.com",
                    field_hint="stocks",
                    credibility=0.85,
                )
                session.add_all([tech_src, wire_src])
                await session.flush()

                # Load CEO scandal fixture + 99 generic articles = 100 total articles
                scandal_fixture = json.loads(
                    (FIXTURES_DIR / "ceo_scandal_story.json").read_text(encoding="utf-8")
                )
                articles: list[Article] = [
                    Article(
                        source_id=wire_src.id,
                        url=scandal_fixture["url"],
                        title=scandal_fixture["title"],
                        snippet=scandal_fixture["snippet"],
                        published_at=now - timedelta(hours=1),
                        fetched_at=now,
                        field_hint=scandal_fixture["field_hint"],
                        raw_hash="hash-ceo-scandal",
                    )
                ]

                for i in range(99):
                    # Make 10 articles older than 36h so window-drop is also exercised
                    age_hrs = 50 if i < 10 else (i % 12) + 1
                    articles.append(
                        Article(
                            source_id=tech_src.id,
                            url=f"https://tech.example.com/item-{i}",
                            title=f"Minor developer tool update #{i}",
                            snippet=f"Release notes for minor plugin version {i}.",
                            published_at=now - timedelta(hours=age_hrs),
                            fetched_at=now,
                            field_hint="tech",
                            raw_hash=f"hash-minor-{i}",
                        )
                    )
                session.add_all(articles)
                await session.commit()

            report = await run_understanding_pipeline(
                settings=cfg,
                llm_service=llm,
                session_factory=sf,
            )

            assert report.articles_embedded == 100
            assert report.stories_classified == 100
            # Batched 20 per call -> 100 stories = 5 classifier calls
            assert len(provider.chat_calls) == 5
            assert report.funnel.selected_count == 60
            assert report.funnel.dropped_outside_window == 10
            assert report.funnel.dropped_below_cutoff == 30

            # Verify the CEO personal scandal story was NOT discounted and survived the funnel
            async with sf() as session:
                scandal_story = (
                    await session.execute(
                        select(Story).where(Story.representative_title.contains("scandal"))
                    )
                ).scalar_one()
                assert scandal_story.event_type == "scandal"
                assert scandal_story.field == "stocks"
                assert scandal_story.entity_importance >= 1.0
                assert scandal_story.is_candidate is True
                assert scandal_story.drop_reason is None

            usage_report = await LLMRepository(sf).get_usage_report()
            assert usage_report.month_total_usd > 0.0
            stage_names = {s.stage for s in usage_report.stages}
            assert {"understanding_embed", "classifier"} == stage_names
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_watchlist_does_not_discount_personal_legal_health_or_family_events() -> None:
    watchlist = Watchlist.from_yaml(Path(__file__).resolve().parents[1] / "watchlist.yaml")
    now = datetime.now(UTC)

    base_story = Story(
        representative_title="OpenAI product update",
        centroid_embedding=[1.0, 0.0, 0.0, 0.0],
        first_seen=now,
        last_updated=now,
        event_type="product",
    )
    scandal_story = Story(
        representative_title="OpenAI CEO Sam Altman faces personal scandal",
        centroid_embedding=[1.0, 0.0, 0.0, 0.0],
        first_seen=now,
        last_updated=now,
        event_type="scandal",
    )
    health_story = Story(
        representative_title="NVIDIA CEO Jensen Huang announces medical leave for health issue",
        centroid_embedding=[1.0, 0.0, 0.0, 0.0],
        first_seen=now,
        last_updated=now,
        event_type="health",
    )

    prod_score, _ = watchlist.score_story(base_story, [])
    scandal_score, _ = watchlist.score_story(scandal_story, [])
    health_score, _ = watchlist.score_story(health_story, [])

    assert prod_score > 0.9
    assert scandal_score >= prod_score
    assert health_score >= prod_score


def test_embed_pending_articles_blocks_mixing_openai_and_gemini_vectors() -> None:
    from app.llm.exceptions import ConfigurationError

    async def run() -> None:
        sf, engine = await _setup_db()
        try:
            openai_cfg = _make_settings()
            openai_provider = _StubUnderstandingProvider()
            openai_llm = _build_llm_service(sf, openai_provider, openai_cfg)
            now = datetime.now(UTC)

            async with sf() as session:
                src = Source(
                    name="Wire",
                    type="rss",
                    url="https://wire.example.com",
                    field_hint="tech",
                    credibility=0.85,
                )
                session.add(src)
                await session.flush()
                session.add(
                    Article(
                        source_id=src.id,
                        url="https://wire.example.com/1",
                        title="Article one",
                        snippet="OpenAI embedded article",
                        published_at=now,
                        fetched_at=now,
                        field_hint="tech",
                        raw_hash="hash-mix-1",
                    )
                )
                await session.commit()

            assert await embed_pending_articles(sf, openai_llm) == 1

            async with sf() as session:
                src = (await session.execute(select(Source))).scalar_one()
                session.add(
                    Article(
                        source_id=src.id,
                        url="https://wire.example.com/2",
                        title="Article two",
                        snippet="Pending article after provider switch",
                        published_at=now,
                        fetched_at=now,
                        field_hint="tech",
                        raw_hash="hash-mix-2",
                    )
                )
                await session.commit()

            gemini_cfg = Settings(
                llm_provider="gemini",
                llm_fallback_provider="",
                llm_cheap_model="gemini-3.5-flash-lite",
                llm_mid_model="gemini-3.8-flash",
                llm_strong_model="gemini-3.8-flash",
                embedding_model="gemini-embedding-2",
                embedding_dim=16,
                gemini_api_key=SecretStr("gm-test"),
            )
            gemini_llm = LLMService(
                settings=gemini_cfg,
                repository=LLMRepository(sf),
                providers={"gemini": openai_provider},
                pricing=PricingCatalog(
                    {"gemini": {"gemini-embedding-2": ModelPricing(0.20, 0.0)}}
                ),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            with pytest.raises(ConfigurationError, match="must never be compared"):
                await embed_pending_articles(sf, gemini_llm)
        finally:
            await engine.dispose()

    asyncio.run(run())
