"""Unit tests for the FAX LLM layer using a fake provider (zero real API calls)."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, SecretStr
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.db.session import Base
from app.llm.base import LLMProvider, ModelTier, ProviderEmbeddingResult, ProviderStructuredResult
from app.llm.exceptions import (
    BudgetExceededError,
    ConfigurationError,
    InvalidStructuredOutputError,
    ProviderError,
    ProviderTransientError,
)
from app.llm.pricing import ModelPricing, PricingCatalog
from app.llm.rate_limit import AsyncRateLimiter
from app.llm.repository import LLMRepository
from app.llm.service import LLMService
from app.llm.usage import format_usage_report


class StoryScore(BaseModel):
    """Sample structured output schema for tests."""

    title: str
    impact_score: int


@dataclass
class FakeCall:
    model: str
    system_prompt: str
    user_input: str


class FakeProvider(LLMProvider):
    """In-memory fake provider with scripted chat and embedding handlers."""

    def __init__(
        self,
        name: str,
        *,
        chat_handler: Callable[[FakeCall], ProviderStructuredResult] | None = None,
        embed_handler: Callable[[str, list[str], int], ProviderEmbeddingResult] | None = None,
    ) -> None:
        self.name = name
        self._chat_handler = chat_handler
        self._embed_handler = embed_handler
        self.chat_calls: list[FakeCall] = []
        self.embed_calls: list[tuple[str, list[str], int]] = []

    async def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        user_input: str,
        schema_model: type[BaseModel],
        temperature: float = 0.0,
    ) -> ProviderStructuredResult:
        call = FakeCall(model=model, system_prompt=system_prompt, user_input=user_input)
        self.chat_calls.append(call)
        if self._chat_handler is None:
            raise AssertionError(f"Unexpected chat call to {self.name}")
        return self._chat_handler(call)

    async def embed(
        self,
        *,
        model: str,
        texts: list[str],
        dimensions: int,
    ) -> ProviderEmbeddingResult:
        self.embed_calls.append((model, list(texts), dimensions))
        if self._embed_handler is None:
            raise AssertionError(f"Unexpected embed call to {self.name}")
        return self._embed_handler(model, texts, dimensions)


async def _noop_sleep(_: float) -> None:
    return None


async def _create_test_repo() -> tuple[LLMRepository, Any]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    return LLMRepository(session_factory), engine


def _make_settings(
    *,
    daily_budget_usd: float = 1.0,
    monthly_budget_usd: float = 10.0,
    max_retries: int = 1,
) -> Settings:
    return Settings(
        llm_provider="openai",
        llm_fallback_provider="gemini",
        llm_cheap_model="test-cheap-openai",
        llm_mid_model="test-mid-openai",
        llm_strong_model="test-strong-openai",
        embedding_model="test-embed-openai",
        embedding_dim=4,
        llm_fallback_cheap_model="test-cheap-gemini",
        llm_fallback_embedding_model="test-embed-gemini",
        daily_budget_usd=daily_budget_usd,
        monthly_budget_usd=monthly_budget_usd,
        llm_max_retries=max_retries,
        llm_rate_limit_rpm=6000,
        openai_api_key=SecretStr("sk-secret-do-not-log"),
        gemini_api_key=SecretStr("gm-secret-do-not-log"),
    )


def _make_pricing() -> PricingCatalog:
    return PricingCatalog(
        {
            "openai": {
                "test-cheap-openai": ModelPricing(input_per_1m=1.0, output_per_1m=2.0),
                "test-embed-openai": ModelPricing(input_per_1m=0.5, output_per_1m=0.0),
            },
            "gemini": {
                "test-cheap-gemini": ModelPricing(input_per_1m=0.0, output_per_1m=0.0),
                "test-embed-gemini": ModelPricing(input_per_1m=0.0, output_per_1m=0.0),
            },
        }
    )


def test_cache_hit_avoids_duplicate_provider_call() -> None:
    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            openai = FakeProvider(
                "openai",
                chat_handler=lambda call: ProviderStructuredResult(
                    raw_text='{"title":"CBSL rate cut","impact_score":95}',
                    prompt_tokens=1000,
                    completion_tokens=500,
                    provider="openai",
                    model=call.model,
                ),
            )
            service = LLMService(
                settings=_make_settings(),
                repository=repo,
                providers={"openai": openai, "gemini": FakeProvider("gemini")},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            first = await service.generate_structured(
                stage="impact_analyst",
                system_prompt="Score impact",
                user_input="CBSL cuts policy rate",
                schema_model=StoryScore,
                tier=ModelTier.CHEAP,
            )
            second = await service.generate_structured(
                stage="impact_analyst",
                system_prompt="Score impact",
                user_input="CBSL cuts policy rate",
                schema_model=StoryScore,
                tier=ModelTier.CHEAP,
            )

            assert first.cache_hit is False
            assert second.cache_hit is True
            assert second.estimated_cost_usd == 0.0
            assert second.data == first.data
            assert len(openai.chat_calls) == 1
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_budget_stop_and_graceful_stage_skip() -> None:
    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            # Cost of 1,000,000 input tokens at $1/1M = $1.00, hitting daily cap of $0.50
            openai = FakeProvider(
                "openai",
                chat_handler=lambda call: ProviderStructuredResult(
                    raw_text='{"title":"First story","impact_score":80}',
                    prompt_tokens=600_000,
                    completion_tokens=0,
                    provider="openai",
                    model=call.model,
                ),
            )
            service = LLMService(
                settings=_make_settings(daily_budget_usd=0.50, monthly_budget_usd=5.0),
                repository=repo,
                providers={"openai": openai, "gemini": FakeProvider("gemini")},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            # First call succeeds and spends $0.60 (>= $0.50 daily cap)
            first = await service.generate_structured(
                stage="classifier",
                system_prompt="Classify",
                user_input="Story 1",
                schema_model=StoryScore,
            )
            assert first.estimated_cost_usd == pytest.approx(0.6)

            # Second uncached call must be blocked before calling provider
            with pytest.raises(BudgetExceededError) as exc_info:
                await service.generate_structured(
                    stage="classifier",
                    system_prompt="Classify",
                    user_input="Story 2",
                    schema_model=StoryScore,
                )
            assert exc_info.value.period == "daily"
            assert len(openai.chat_calls) == 1

            # Pipeline helper skips stage gracefully and returns fallback default
            skipped = await service.run_stage_safely(
                "classifier",
                lambda: service.generate_structured(
                    stage="classifier",
                    system_prompt="Classify",
                    user_input="Story 3",
                    schema_model=StoryScore,
                ),
                default=None,
            )
            assert skipped is None
            assert len(openai.chat_calls) == 1

            # CLI report formats today's and month's spend by stage
            report = await repo.get_usage_report()
            rendered = format_usage_report(report)
            assert "classifier" in rendered
            assert "0.600000" in rendered
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_fallback_to_gemini_on_primary_failure() -> None:
    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            def failing_openai(_: FakeCall) -> ProviderStructuredResult:
                raise ProviderTransientError("openai", 429, "rate limit exceeded")

            openai = FakeProvider("openai", chat_handler=failing_openai)
            gemini = FakeProvider(
                "gemini",
                chat_handler=lambda call: ProviderStructuredResult(
                    raw_text='{"title":"Fallback result","impact_score":77}',
                    prompt_tokens=200,
                    completion_tokens=50,
                    provider="gemini",
                    model=call.model,
                ),
            )
            service = LLMService(
                settings=_make_settings(max_retries=1),
                repository=repo,
                providers={"openai": openai, "gemini": gemini},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            res = await service.generate_structured(
                stage="verifier",
                system_prompt="Verify",
                user_input="Headline X",
                schema_model=StoryScore,
            )

            # OpenAI tried initial + 1 retry = 2 calls, then fell back to Gemini
            assert len(openai.chat_calls) == 2
            assert len(gemini.chat_calls) == 1
            assert gemini.chat_calls[0].model == "test-cheap-gemini"
            assert res.provider == "gemini"
            assert res.data.title == "Fallback result"
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_invalid_json_retries_once_then_succeeds_or_raises() -> None:
    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            attempts = {"count": 0}

            def flaky_json(call: FakeCall) -> ProviderStructuredResult:
                attempts["count"] += 1
                if attempts["count"] == 1:
                    return ProviderStructuredResult(
                        raw_text="{not valid json",
                        prompt_tokens=100,
                        completion_tokens=20,
                        provider="openai",
                        model=call.model,
                    )
                return ProviderStructuredResult(
                    raw_text='{"title":"Recovered","impact_score":88}',
                    prompt_tokens=120,
                    completion_tokens=30,
                    provider="openai",
                    model=call.model,
                )

            openai = FakeProvider("openai", chat_handler=flaky_json)
            service = LLMService(
                settings=_make_settings(),
                repository=repo,
                providers={"openai": openai, "gemini": FakeProvider("gemini")},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            res = await service.generate_structured(
                stage="writer",
                system_prompt="Write summary",
                user_input="Story A",
                schema_model=StoryScore,
            )
            assert res.data.title == "Recovered"
            assert len(openai.chat_calls) == 2
            assert "failed JSON schema validation" in openai.chat_calls[1].user_input

            # Always invalid JSON -> retries once (2 total attempts) then raises
            always_bad = FakeProvider(
                "openai",
                chat_handler=lambda call: ProviderStructuredResult(
                    raw_text='{"wrong_field": 1}',
                    prompt_tokens=50,
                    completion_tokens=10,
                    provider="openai",
                    model=call.model,
                ),
            )
            bad_service = LLMService(
                settings=_make_settings(),
                repository=repo,
                providers={"openai": always_bad, "gemini": FakeProvider("gemini")},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )
            with pytest.raises(InvalidStructuredOutputError):
                await bad_service.generate_structured(
                    stage="writer",
                    system_prompt="Write summary",
                    user_input="Story B",
                    schema_model=StoryScore,
                )
            assert len(always_bad.chat_calls) == 2
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_batch_helper_and_embedding_cache_and_secret_safety() -> None:
    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            def batch_chat(call: FakeCall) -> ProviderStructuredResult:
                import json

                items = json.loads(call.user_input)
                payload = {
                    "items": [
                        {"title": str(item), "impact_score": idx + 1}
                        for idx, item in enumerate(items)
                    ]
                }
                return ProviderStructuredResult(
                    raw_text=json.dumps(payload),
                    prompt_tokens=100,
                    completion_tokens=50,
                    provider="openai",
                    model=call.model,
                )

            def embed_fn(model: str, texts: list[str], dim: int) -> ProviderEmbeddingResult:
                vectors = [[float(idx + 1)] * dim for idx, _ in enumerate(texts)]
                return ProviderEmbeddingResult(
                    vectors=vectors,
                    prompt_tokens=len(texts) * 10,
                    provider="openai",
                    model=model,
                )

            openai = FakeProvider("openai", chat_handler=batch_chat, embed_handler=embed_fn)
            cfg = _make_settings()
            service = LLMService(
                settings=cfg,
                repository=repo,
                providers={"openai": openai, "gemini": FakeProvider("gemini")},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            # 25 items with default batch_size=20 -> 2 calls (20 + 5)
            batch_out = await service.generate_structured_batch(
                stage="classifier",
                system_prompt="Classify batch",
                items=[f"headline-{i}" for i in range(25)],
                item_schema=StoryScore,
            )
            assert len(batch_out) == 25
            assert len(openai.chat_calls) == 2

            # Embeddings: first call embeds 2 texts, second call embeds only 1 new text
            vecs_1 = await service.embed_texts(stage="deduper", texts=["alpha", "beta"])
            vecs_2 = await service.embed_texts(stage="deduper", texts=["alpha", "gamma"])
            assert len(vecs_1) == 2 and len(vecs_1[0]) == 4
            assert len(vecs_2) == 2 and vecs_2[0] == vecs_1[0]
            assert openai.embed_calls[0][1] == ["alpha", "beta"]
            assert openai.embed_calls[1][1] == ["gamma"]

            # SecretStr ensures raw keys never appear in repr(settings)
            assert "sk-secret-do-not-log" not in repr(cfg)
            assert "gm-secret-do-not-log" not in repr(cfg)
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_pricing_yaml_loads_placeholders_without_crashing() -> None:
    yaml_path = Path(__file__).resolve().parents[1] / "llm_pricing.yaml"
    catalog = PricingCatalog.from_yaml(yaml_path)
    # Placeholder entries with null prices safely estimate $0.00
    assert catalog.estimate_cost_usd("openai", "example-cheap-model", 1000, 500) == 0.0

    # Configured OpenAI & Gemini pricing entries
    assert catalog.estimate_cost_usd("openai", "gpt-6-luna", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert catalog.estimate_cost_usd("openai", "gpt-6.1-terra", 1_000_000, 1_000_000) == pytest.approx(6.00)
    assert catalog.estimate_cost_usd("openai", "text-embedding-3-small", 1_000_000, 0) == pytest.approx(0.02)

    assert catalog.estimate_cost_usd("gemini", "gemini-3.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(2.80)
    assert catalog.estimate_cost_usd("gemini", "gemini-3.8-flash", 1_000_000, 1_000_000) == pytest.approx(4.50)
    assert catalog.estimate_cost_usd("gemini", "gemini-embedding-2", 1_000_000, 0) == pytest.approx(0.20)


def test_embedding_fallback_is_disabled_and_dim_mismatch_fails() -> None:
    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            def failing_embed(_model: str, _texts: list[str], _dim: int) -> ProviderEmbeddingResult:
                raise ProviderTransientError("openai", 429, "rate limit")

            openai = FakeProvider("openai", embed_handler=failing_embed)
            gemini = FakeProvider(
                "gemini",
                embed_handler=lambda m, texts, d: ProviderEmbeddingResult(
                    vectors=[[0.1] * d for _ in texts],
                    prompt_tokens=10,
                    provider="gemini",
                    model=m,
                ),
            )
            service = LLMService(
                settings=_make_settings(max_retries=1),
                repository=repo,
                providers={"openai": openai, "gemini": gemini},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )

            with pytest.raises(ConfigurationError, match="Embedding fallback is disabled"):
                service.resolve_embedding_model(for_fallback=True)

            with pytest.raises(ProviderError, match="embedding fallback is disabled"):
                await service.embed_texts(stage="deduper", texts=["hello"])

            # Retried on primary only; Gemini embed was NEVER called
            assert len(openai.embed_calls) == 2
            assert len(gemini.embed_calls) == 0

            # Dimension mismatch against EMBEDDING_DIM / pgvector column fails clearly
            bad_dim_openai = FakeProvider(
                "openai",
                embed_handler=lambda m, texts, _d: ProviderEmbeddingResult(
                    vectors=[[0.1, 0.2] for _ in texts],  # wrong dim (2 != 4)
                    prompt_tokens=10,
                    provider="openai",
                    model=m,
                ),
            )
            dim_service = LLMService(
                settings=_make_settings(),
                repository=repo,
                providers={"openai": bad_dim_openai, "gemini": gemini},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
                retry_base_delay=0.0,
                sleep_fn=_noop_sleep,
            )
            with pytest.raises(ProviderError, match="does not fit pgvector column dimension 4"):
                await dim_service.embed_texts(stage="deduper", texts=["hello"])
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_gemini_primary_defaults_no_openai_fallback_and_429_backoff() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.llm_provider == "gemini"
    assert defaults.llm_fallback_provider == ""
    assert defaults.llm_cheap_model == "gemini-3.5-flash-lite"
    assert defaults.llm_mid_model == "gemini-3.5-flash-lite"
    assert defaults.llm_strong_model == "gemini-3.8-flash"
    assert defaults.embedding_model == "gemini-embedding-2"
    assert defaults.embedding_dim == 1536
    assert defaults.llm_rate_limit_rpm == 10

    async def run() -> None:
        repo, engine = await _create_test_repo()
        try:
            sleeps: list[float] = []

            async def track_sleep(seconds: float) -> None:
                sleeps.append(seconds)

            attempts = {"count": 0}

            def chat_429_then_ok(call: FakeCall) -> ProviderStructuredResult:
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise ProviderTransientError(
                        "gemini",
                        429,
                        "quota exceeded",
                        retry_after_seconds=9.0,
                    )
                return ProviderStructuredResult(
                    raw_text='{"title":"Recovered after 429","impact_score":90}',
                    prompt_tokens=10,
                    completion_tokens=5,
                    provider="gemini",
                    model=call.model,
                )

            gemini = FakeProvider("gemini", chat_handler=chat_429_then_ok)
            openai = FakeProvider(
                "openai",
                chat_handler=lambda _c: (_ for _ in ()).throw(AssertionError("OpenAI must not be called")),
            )
            cfg = Settings(
                llm_provider="gemini",
                llm_fallback_provider="openai",  # even if set, gemini -> openai fallback is blocked
                llm_cheap_model="gemini-3.5-flash-lite",
                llm_mid_model="gemini-3.5-flash-lite",
                llm_strong_model="gemini-3.8-flash",
                embedding_model="gemini-embedding-2",
                embedding_dim=4,
                llm_rate_limit_rpm=10,
                llm_max_retries=2,
                openai_api_key=SecretStr(""),
                gemini_api_key=SecretStr("gm-only"),
            )
            service = LLMService(
                settings=cfg,
                repository=repo,
                providers={"gemini": gemini, "openai": openai},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=track_sleep),
                retry_base_delay=2.0,
                sleep_fn=track_sleep,
            )

            res = await service.generate_structured(
                stage="classifier",
                system_prompt="Classify",
                user_input="Story",
                schema_model=StoryScore,
                tier=ModelTier.CHEAP,
            )
            assert res.provider == "gemini"
            assert res.data.title == "Recovered after 429"
            assert len(openai.chat_calls) == 0
            assert any(s >= 9.0 for s in sleeps)

            # Persistent 429 fails without ever falling back to OpenAI
            always_429 = FakeProvider(
                "gemini",
                chat_handler=lambda _c: (_ for _ in ()).throw(
                    ProviderTransientError("gemini", 429, "rate limit")
                ),
            )
            fail_service = LLMService(
                settings=cfg,
                repository=repo,
                providers={"gemini": always_429, "openai": openai},
                pricing=_make_pricing(),
                rate_limiter=AsyncRateLimiter(6000, sleep_fn=track_sleep),
                retry_base_delay=0.0,
                sleep_fn=track_sleep,
            )
            with pytest.raises(ProviderTransientError):
                await fail_service.generate_structured(
                    stage="classifier",
                    system_prompt="Classify",
                    user_input="Story 2",
                    schema_model=StoryScore,
                )
            assert len(openai.chat_calls) == 0
        finally:
            await engine.dispose()

    asyncio.run(run())
