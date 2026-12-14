"""Tests for the Judgment Layer: Verifier, Impact Analyst, Life-Impact, Anomaly, Ranker, Feed API."""

import asyncio
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
from pydantic import BaseModel, SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.db.models import Article, MarketAnomaly, Source, Story
from app.db.session import Base, get_db_session
from app.judge.anomaly import detect_market_anomalies
from app.judge.pipeline import run_judgment_pipeline
from app.judge.ranker import RankingConfig
from app.judge.schemas import load_candidate_contexts
from app.llm.base import LLMProvider, ProviderEmbeddingResult, ProviderStructuredResult
from app.llm.pricing import ModelPricing, PricingCatalog
from app.llm.rate_limit import AsyncRateLimiter
from app.llm.repository import LLMRepository
from app.llm.service import LLMService
from app.main import app
from app.understand.watchlist import Watchlist


class _StubJudgmentProvider(LLMProvider):
    """Fake provider tracking model tiers and returning realistic structured responses."""

    name = "openai"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []  # (model, schema_name)

    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_input: str,
        schema_model: type[BaseModel],
        temperature: float = 0.0,
    ) -> ProviderStructuredResult:
        schema_name = schema_model.__name__
        self.calls.append((model, schema_name))

        if schema_name == "MoveExplanation":
            data = json.loads(user_input)
            return ProviderStructuredResult(
                raw_text=json.dumps(
                    {
                        "explanation": f"{data['symbol']} surged on strong AI datacenter guidance."
                    }
                ),
                prompt_tokens=180,
                completion_tokens=40,
                provider="openai",
                model=model,
            )

        batch = json.loads(user_input)
        out_items: list[dict[str, Any]] = []

        if "VerificationItem" in schema_name:
            for item in batch:
                # Intentionally try returning "Confirmed" even on gossip to verify guard overrides it
                out_items.append(
                    {
                        "story_id": item["story_id"],
                        "confidence": "Confirmed",
                        "verification_reason": "Corroborated or primary check.",
                    }
                )
            prompt_tok, compl_tok = len(batch) * 140, len(batch) * 35

        elif "ImpactAnalysisItem" in schema_name:
            for item in batch:
                title = item["title"].lower()
                is_high = any(k in title for k in ("cbsl", "nvidia", "nvda", "scandal", "gold"))
                theme = "same_theme" if "same theme" in title else f"theme_{item['story_id'] % 7}"
                out_items.append(
                    {
                        "story_id": item["story_id"],
                        "who_depends": "Investors, lenders, and AI infrastructure buyers.",
                        "exposed_chains": "Fixed income markets and GPU supply chains.",
                        "worst_consequence": "Repricing of yields or equity multiples.",
                        "affected_assets": ["LKR bonds", "NVDA", "XAU/USD"],
                        "second_order_effect": "Tighter credit and freelance client budget shifts.",
                        "market_impact": 8.5 if is_high else 4.0,
                        "reasoning": "Direct downstream balance-sheet exposure.",
                        "theme": theme,
                    }
                )
            prompt_tok, compl_tok = len(batch) * 260, len(batch) * 110

        elif "LifeImpactItem" in schema_name:
            for item in batch:
                title = item["title"].lower()
                if "cbsl" in title or "cal" in title:
                    score, why, tags = (
                        9.2,
                        "Affects your LKR 50,000 CAL Fixed Income fund yields.",
                        ["cal_fixed_income", "cbsl_rates"],
                    )
                elif "nvidia" in title or "ai agent" in title:
                    score, why, tags = (
                        8.1,
                        "Impacts AI tooling economics and freelance AI automation demand.",
                        ["freelance_ai", "ai_tools"],
                    )
                elif "gold" in title:
                    score, why, tags = (
                        7.8,
                        "Moves LKR value of your 1g 22kt gold holding.",
                        ["gold_22kt"],
                    )
                else:
                    score, why, tags = 2.0, "Irrelevant filler reason should be cleared.", []
                out_items.append(
                    {
                        "story_id": item["story_id"],
                        "life_impact": score,
                        "why_it_affects_you": why,
                        "matched_profile_tags": tags,
                    }
                )
            prompt_tok, compl_tok = len(batch) * 200, len(batch) * 55
        else:
            raise AssertionError(f"Unexpected schema {schema_name}")

        return ProviderStructuredResult(
            raw_text=json.dumps({"items": out_items}),
            prompt_tokens=prompt_tok,
            completion_tokens=compl_tok,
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
        raise AssertionError("Embed not expected in judgment tests")


async def _noop_sleep(_: float) -> None:
    return None


async def _setup_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(bind=engine, expire_on_commit=False), engine


def _make_settings(*, daily_budget_usd: float = 5.0, finnhub_key: str = "") -> Settings:
    backend_dir = Path(__file__).resolve().parents[1]
    return Settings(
        llm_provider="openai",
        llm_fallback_provider="gemini",
        llm_cheap_model="test-cheap-openai",
        llm_mid_model="test-mid-openai",
        llm_strong_model="test-strong-openai",
        embedding_model="test-embed-openai",
        embedding_dim=4,
        watchlist_file=str(backend_dir / "watchlist.yaml"),
        ranking_file=str(backend_dir / "ranking.yaml"),
        daily_budget_usd=daily_budget_usd,
        monthly_budget_usd=20.0,
        llm_rate_limit_rpm=6000,
        finnhub_anomaly_pct=3.0,
        finnhub_rate_limit_rpm=6000,
        openai_api_key=SecretStr("sk-test"),
        finnhub_api_key=SecretStr(finnhub_key),
    )


def _make_pricing() -> PricingCatalog:
    return PricingCatalog(
        {
            "openai": {
                "test-mid-openai": ModelPricing(input_per_1m=0.50, output_per_1m=1.50),
                "test-strong-openai": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
            }
        }
    )


def _build_llm(sf, provider: LLMProvider, cfg: Settings) -> LLMService:
    return LLMService(
        settings=cfg,
        repository=LLMRepository(sf),
        providers={"openai": provider},
        pricing=_make_pricing(),
        rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
        retry_base_delay=0.0,
        sleep_fn=_noop_sleep,
    )


def test_judgment_tiers_diversity_rumor_rule_and_feed_endpoints() -> None:
    async def run() -> None:
        sf, engine = await _setup_db()
        try:
            cfg = _make_settings()
            provider = _StubJudgmentProvider()
            llm = _build_llm(sf, provider, cfg)
            now = datetime.now(UTC)

            async with sf() as session:
                blog_src = Source(
                    name="Tech Blog",
                    type="rss",
                    url="https://blog.example.com",
                    field_hint="tech",
                    credibility=0.70,
                )
                official_src = Source(
                    name="CBSL Press Releases",
                    type="scrape",
                    url="https://cbsl.gov.lk",
                    field_hint="lk_legal_econ",
                    credibility=0.98,
                )
                session.add_all([blog_src, official_src])
                await session.flush()

                stories_to_add: list[tuple[Story, int, str]] = []

                # 1) Single-source CEO personal scandal -> must be labeled "Unverified rumor"
                s_rumor = Story(
                    representative_title="OpenAI CEO personal scandal rumored ahead of board vote",
                    centroid_embedding=[0.0, 1.0, 0.0, 0.0],
                    first_seen=now - timedelta(hours=2),
                    last_updated=now - timedelta(hours=1),
                    article_count=1,
                    source_count=1,
                    velocity=0.0,
                    field="stocks",
                    event_type="scandal",
                    entity_importance=1.15,
                    is_candidate=True,
                )
                stories_to_add.append((s_rumor, blog_src.id, "https://blog.example.com/rumor"))

                # 2) Official CBSL release -> high life_impact, Confirmed, rank #1 in lk_legal_econ
                s_cbsl = Story(
                    representative_title="CBSL cuts policy rate affecting CAL Fixed Income yields",
                    centroid_embedding=[1.0, 0.0, 0.0, 0.0],
                    first_seen=now - timedelta(hours=1),
                    last_updated=now,
                    article_count=1,
                    source_count=1,
                    velocity=1.0,
                    field="lk_legal_econ",
                    event_type="policy",
                    entity_importance=1.0,
                    is_candidate=True,
                )
                stories_to_add.append((s_cbsl, official_src.id, "https://cbsl.gov.lk/pr-1"))

                # 3) 5 tech stories all in "same_theme" -> diversity cap must keep at most 3
                for i in range(5):
                    s_same = Story(
                        representative_title=f"Same theme AI agent update #{i}",
                        centroid_embedding=[0.2, 0.2, 0.2, 0.2],
                        first_seen=now - timedelta(hours=i + 1),
                        last_updated=now - timedelta(hours=i),
                        article_count=1,
                        source_count=1,
                        velocity=0.5,
                        field="tech",
                        event_type="product",
                        entity_importance=0.8,
                        is_candidate=True,
                    )
                    stories_to_add.append((s_same, blog_src.id, f"https://blog.example.com/same-{i}"))

                # 4) Additional distinct stories across fields (53 more = 60 total candidates)
                fields = ("tech", "lk_legal_econ", "stocks", "global_econ")
                for i in range(53):
                    fld = fields[i % 4]
                    title = f"Gold market outlook #{i}" if fld == "global_econ" and i < 8 else f"Market story #{i}"
                    st = Story(
                        representative_title=title,
                        centroid_embedding=[0.3, 0.3, 0.3, 0.3],
                        first_seen=now - timedelta(hours=4),
                        last_updated=now - timedelta(hours=1),
                        article_count=1,
                        source_count=2,
                        velocity=1.2,
                        field=fld,
                        event_type="macro_data",
                        entity_importance=0.5,
                        is_candidate=True,
                    )
                    stories_to_add.append((st, blog_src.id, f"https://blog.example.com/other-{i}"))

                for st, _, _ in stories_to_add:
                    session.add(st)
                await session.flush()

                for idx, (st, src_id, url) in enumerate(stories_to_add):
                    session.add(
                        Article(
                            source_id=src_id,
                            story_id=st.story_id,
                            url=url,
                            title=st.representative_title,
                            snippet="Recorded fixture snippet.",
                            published_at=st.last_updated,
                            fetched_at=now,
                            field_hint=st.field or "tech",
                            raw_hash=f"hash-j-{idx}",
                        )
                    )
                await session.commit()

            report = await run_judgment_pipeline(settings=cfg, llm_service=llm, session_factory=sf)
            assert report.candidates_loaded == 60
            assert report.ranking.total_selected <= 40

            # Verify tier separation: Verifier + Life-Impact used MID, Impact Analyst used STRONG
            models_by_schema = {schema: model for model, schema in provider.calls}
            assert models_by_schema["VerificationItemBatch"] == "test-mid-openai"
            assert models_by_schema["LifeImpactItemBatch"] == "test-mid-openai"
            assert models_by_schema["ImpactAnalysisItemBatch"] == "test-strong-openai"

            async with sf() as session:
                rumor_row = await session.get(Story, s_rumor.story_id)
                assert rumor_row is not None
                assert rumor_row.confidence == "Unverified rumor"

                cbsl_row = await session.get(Story, s_cbsl.story_id)
                assert cbsl_row is not None
                assert cbsl_row.confidence == "Confirmed"
                assert cbsl_row.daily_rank == 1
                assert "CAL Fixed Income" in (cbsl_row.why_it_affects_you or "")

                same_theme_selected = (
                    await session.execute(
                        select(Story).where(
                            Story.field == "tech",
                            Story.theme == "same_theme",
                            Story.selected_for_feed.is_(True),
                        )
                    )
                ).scalars().all()
                assert len(same_theme_selected) <= 3

                # Irrelevant stories (life_impact < 4.0) must have empty why_it_affects_you
                low_life = (
                    await session.execute(
                        select(Story).where(Story.life_impact < 4.0)
                    )
                ).scalars().all()
                assert all(not st.why_it_affects_you for st in low_life)

            # Verify ranking.yaml sets life_impact highest
            ranking_cfg = RankingConfig.from_yaml(cfg.ranking_file)
            assert ranking_cfg.weights.life_impact > ranking_cfg.weights.market_impact

            # Verify GET /feed?field=...&limit=10 and GET /feed/all
            async def override_db():
                async with sf() as session:
                    yield session

            app.dependency_overrides[get_db_session] = override_db
            try:
                with TestClient(app) as client:
                    r_field = client.get("/feed?field=lk_legal_econ&limit=10")
                    assert r_field.status_code == 200
                    lk_items = r_field.json()
                    assert len(lk_items) >= 1
                    assert lk_items[0]["daily_rank"] == 1
                    assert lk_items[0]["confidence"] == "Confirmed"
                    assert len(lk_items[0]["sources"]) >= 1

                    r_all = client.get("/feed/all")
                    assert r_all.status_code == 200
                    all_data = r_all.json()
                    assert all_data["total"] == report.ranking.total_selected
                    assert set(all_data["fields"].keys()) == {"tech", "lk_legal_econ", "stocks", "global_econ"}
            finally:
                app.dependency_overrides.clear()
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_market_anomaly_polls_watchlist_tickers_and_boosts_related_stories() -> None:
    async def run() -> None:
        sf, engine = await _setup_db()
        try:
            cfg = _make_settings(finnhub_key="fh-secret-test")
            provider = _StubJudgmentProvider()
            llm = _build_llm(sf, provider, cfg)
            now = datetime.now(UTC)

            async with sf() as session:
                src = Source(
                    name="Markets Feed",
                    type="rss",
                    url="https://mkt.example.com",
                    field_hint="stocks",
                    credibility=0.85,
                )
                session.add(src)
                await session.flush()

                nvda_story = Story(
                    representative_title="NVIDIA announces next-gen AI inference chips",
                    centroid_embedding=[0.1, 0.2, 0.3, 0.4],
                    first_seen=now - timedelta(hours=2),
                    last_updated=now,
                    article_count=1,
                    source_count=1,
                    velocity=0.5,
                    field="stocks",
                    event_type="product",
                    entity_importance=0.95,
                    is_candidate=True,
                )
                session.add(nvda_story)
                await session.flush()
                session.add(
                    Article(
                        source_id=src.id,
                        story_id=nvda_story.story_id,
                        url="https://mkt.example.com/nvda-1",
                        title=nvda_story.representative_title,
                        snippet="Datacenter GPU demand rises.",
                        published_at=now,
                        fetched_at=now,
                        field_hint="stocks",
                        raw_hash="hash-nvda-1",
                    )
                )
                await session.commit()

            polled_symbols: list[str] = []

            def finnhub_handler(request: httpx.Request) -> httpx.Response:
                sym = request.url.params.get("symbol", "")
                if request.url.path.endswith("/quote"):
                    polled_symbols.append(sym)
                    if sym == "NVDA":
                        return httpx.Response(200, json={"c": 148.5, "dp": 6.4})
                    return httpx.Response(200, json={"c": 100.0, "dp": 0.4})
                if request.url.path.endswith("/company-news"):
                    return httpx.Response(
                        200,
                        json=[{"headline": "NVIDIA beats datacenter revenue guidance", "summary": "Strong AI demand."}],
                    )
                return httpx.Response(404)

            watchlist = Watchlist.from_yaml(cfg.watchlist_file)
            contexts = await load_candidate_contexts(sf)
            async with httpx.AsyncClient(transport=httpx.MockTransport(finnhub_handler)) as client:
                anomalies = await detect_market_anomalies(
                    sf,
                    llm,
                    watchlist,
                    contexts,
                    settings=cfg,
                    http_client=client,
                    rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                )

            assert len(anomalies) == 1
            assert anomalies[0].symbol == "NVDA"
            assert nvda_story.story_id in anomalies[0].boosted_story_ids
            # Only watchlist finnhub tickers were polled
            assert set(polled_symbols) == {"GOOGL", "MSFT", "NVDA", "AAPL", "META", "AMZN", "TSLA", "TSM"}

            async with sf() as session:
                updated_story = await session.get(Story, nvda_story.story_id)
                assert updated_story is not None
                assert updated_story.anomaly_boost == pytest.approx(1.5)
                assert "NVDA" in (updated_story.anomaly_note or "")
                anomaly_rows = (await session.execute(select(MarketAnomaly))).scalars().all()
                assert len(anomaly_rows) == 1
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_budget_exhausted_falls_back_to_rule_based_and_marks_unscored_by_ai() -> None:
    async def run() -> None:
        sf, engine = await _setup_db()
        try:
            # Tiny daily budget forces immediate fallback on first LLM call
            cfg = _make_settings(daily_budget_usd=0.0001)
            provider = _StubJudgmentProvider()
            llm = _build_llm(sf, provider, cfg)
            now = datetime.now(UTC)

            # Seed existing spend >= daily cap
            await LLMRepository(sf).record_usage(
                stage="classifier",
                provider="openai",
                model="test-cheap-openai",
                operation="chat",
                prompt_tokens=1000,
                completion_tokens=100,
                estimated_cost_usd=0.0002,
                cache_hit=False,
            )

            async with sf() as session:
                src = Source(
                    name="CBSL Press Releases",
                    type="scrape",
                    url="https://cbsl.gov.lk",
                    field_hint="lk_legal_econ",
                    credibility=0.98,
                )
                session.add(src)
                await session.flush()

                st = Story(
                    representative_title="CBSL policy rate decision and T-bill auction",
                    centroid_embedding=[1.0, 0.0, 0.0, 0.0],
                    first_seen=now - timedelta(hours=1),
                    last_updated=now,
                    article_count=1,
                    source_count=1,
                    velocity=0.0,
                    field="lk_legal_econ",
                    event_type="policy",
                    entity_importance=1.0,
                    is_candidate=True,
                )
                session.add(st)
                await session.flush()
                session.add(
                    Article(
                        source_id=src.id,
                        story_id=st.story_id,
                        url="https://cbsl.gov.lk/pr-budget",
                        title=st.representative_title,
                        snippet="Policy rate unchanged.",
                        published_at=now,
                        fetched_at=now,
                        field_hint="lk_legal_econ",
                        raw_hash="hash-budget-1",
                    )
                )
                await session.commit()

            report = await run_judgment_pipeline(settings=cfg, llm_service=llm, session_factory=sf)
            assert report.verified_by_ai == 0
            assert report.impact_analyzed_by_ai == 0
            assert report.life_scored_by_ai == 0
            assert report.ranking.total_selected == 1
            assert len(provider.calls) == 0

            async with sf() as session:
                db_st = await session.get(Story, st.story_id)
                assert db_st is not None
                assert db_st.ai_status == "unscored by AI"
                assert db_st.confidence == "Confirmed"
                assert db_st.life_impact >= 7.0
                assert db_st.final_score > 0.0
                assert db_st.selected_for_feed is True
        finally:
            await engine.dispose()

    asyncio.run(run())
