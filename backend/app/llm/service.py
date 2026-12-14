"""Provider-agnostic LLM & embedding service with caching, retries, fallback, and budget guard."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError, create_model

from app.core.config import Settings
from app.core.config import settings as default_settings
from app.db.session import get_session_factory
from app.llm.base import (
    LLMProvider,
    ModelTier,
    ProviderEmbeddingResult,
    ProviderStructuredResult,
)
from app.llm.exceptions import (
    BudgetExceededError,
    ConfigurationError,
    InvalidStructuredOutputError,
    ProviderError,
    ProviderTransientError,
)
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider
from app.llm.pricing import PricingCatalog
from app.llm.rate_limit import AsyncRateLimiter, retry_with_backoff
from app.llm.repository import LLMRepository

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)
TDefault = TypeVar("TDefault")


@dataclass(frozen=True, slots=True)
class LLMResult(Generic[TModel]):
    """Validated structured output along with attribution and cost metadata."""

    data: TModel
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    cache_hit: bool


def compute_cache_key(*parts: str) -> str:
    """Compute deterministic SHA-256 hex digest over ordered string parts."""
    payload = json.dumps(list(parts), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMService:
    """Orchestrates structured LLM calls, batching, embeddings, caching, and budgets."""

    def __init__(
        self,
        *,
        settings: Settings,
        repository: LLMRepository,
        providers: dict[str, LLMProvider] | None = None,
        pricing: PricingCatalog | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        retry_base_delay: float = 2.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._pricing = pricing or PricingCatalog.from_yaml(settings.llm_pricing_file)
        self._rate_limiter = rate_limiter or AsyncRateLimiter(
            requests_per_minute=settings.llm_rate_limit_rpm,
            sleep_fn=sleep_fn,
        )
        self._retry_base_delay = retry_base_delay
        self._sleep_fn = sleep_fn
        self._providers: dict[str, LLMProvider] = (
            {k.lower(): v for k, v in providers.items()}
            if providers is not None
            else self._build_default_providers(settings)
        )

    @property
    def primary_provider(self) -> str:
        """Configured primary provider name (lowercased)."""
        return self._settings.llm_provider.lower()

    @staticmethod
    def _build_default_providers(settings: Settings) -> dict[str, LLMProvider]:
        return {
            "openai": OpenAIProvider(api_key=settings.openai_api_key.get_secret_value()),
            "gemini": GeminiProvider(api_key=settings.gemini_api_key.get_secret_value()),
        }

    def resolve_model(self, tier: ModelTier | str, *, for_fallback: bool = False) -> str:
        """Resolve a tier or explicit model string from Settings (never hardcoded)."""
        tier_key = str(tier).lower()
        tier_map: dict[str, tuple[str, str]] = {
            ModelTier.CHEAP: (
                self._settings.llm_cheap_model,
                self._settings.llm_fallback_cheap_model,
            ),
            ModelTier.MID: (
                self._settings.llm_mid_model,
                self._settings.llm_fallback_mid_model,
            ),
            ModelTier.STRONG: (
                self._settings.llm_strong_model,
                self._settings.llm_fallback_strong_model,
            ),
        }
        if tier_key in tier_map:
            primary_model, fallback_model = tier_map[tier_key]
            resolved = (fallback_model or primary_model) if for_fallback else primary_model
            if not resolved:
                env_name = f"LLM_{tier_key.upper()}_MODEL"
                raise ConfigurationError(f"{env_name} must be configured in environment")
            return resolved
        return str(tier)

    def resolve_embedding_model(self, *, for_fallback: bool = False) -> str:
        """Resolve embedding model from Settings (never hardcoded)."""
        if for_fallback:
            raise ConfigurationError(
                "Embedding fallback is disabled: OpenAI and Gemini vectors must never be compared."
            )
        model = self._settings.embedding_model
        if not model:
            raise ConfigurationError("EMBEDDING_MODEL must be configured in environment")
        return model

    def _get_provider(self, name: str) -> LLMProvider:
        provider = self._providers.get(name.lower())
        if provider is None:
            raise ConfigurationError(f"Unknown LLM provider: {name}")
        return provider

    async def _enforce_budget(self) -> None:
        today_usd, month_usd = await self._repository.get_spend_totals()
        daily_limit = self._settings.daily_budget_usd
        monthly_limit = self._settings.monthly_budget_usd

        if daily_limit > 0 and today_usd >= daily_limit:
            raise BudgetExceededError("daily", today_usd, daily_limit)
        if monthly_limit > 0 and month_usd >= monthly_limit:
            raise BudgetExceededError("monthly", month_usd, monthly_limit)

    async def _invoke_with_retry(
        self,
        provider: LLMProvider,
        model: str,
        fn_for_provider: Callable[[LLMProvider, str], Awaitable[Any]],
    ) -> Any:
        async def _attempt() -> Any:
            await self._rate_limiter.acquire()
            return await fn_for_provider(provider, model)

        return await retry_with_backoff(
            _attempt,
            max_retries=self._settings.llm_max_retries,
            base_delay=self._retry_base_delay,
            sleep_fn=self._sleep_fn,
        )

    async def _call_provider_with_fallback(
        self,
        *,
        primary_model: str,
        fallback_model: str,
        fn_for_provider: Callable[[LLMProvider, str], Awaitable[Any]],
    ) -> Any:
        primary_name = self._settings.llm_provider.lower()
        fallback_name = self._settings.llm_fallback_provider.lower()
        primary = self._get_provider(primary_name)

        try:
            return await self._invoke_with_retry(primary, primary_model, fn_for_provider)
        except (ProviderTransientError, ProviderError, ConfigurationError) as exc:
            if (
                not fallback_name
                or fallback_name == primary_name
                or fallback_name not in self._providers
                or (primary_name == "gemini" and fallback_name == "openai")
            ):
                raise
            logger.warning(
                "Primary provider %s failed (%s); falling back to %s",
                primary_name,
                type(exc).__name__,
                fallback_name,
            )
            fallback = self._get_provider(fallback_name)
            return await self._invoke_with_retry(fallback, fallback_model, fn_for_provider)

    async def generate_structured(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_input: str,
        schema_model: type[TModel],
        tier: ModelTier | str = ModelTier.CHEAP,
        temperature: float = 0.0,
        use_cache: bool = True,
    ) -> LLMResult[TModel]:
        """Generate Pydantic-validated JSON output with DB caching, retry, fallback, and budget guard."""
        primary_model = self.resolve_model(tier, for_fallback=False)
        fallback_model = self.resolve_model(tier, for_fallback=True)
        cache_key = compute_cache_key(
            primary_model,
            system_prompt,
            user_input,
            schema_model.__name__,
        )

        if use_cache:
            cached = await self._repository.get_cached_response(cache_key)
            if cached is not None:
                validated = schema_model.model_validate_json(cached.response_json)
                await self._repository.record_usage(
                    stage=stage,
                    provider=cached.provider,
                    model=cached.model,
                    operation="chat",
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    cache_hit=True,
                )
                return LLMResult(
                    data=validated,
                    provider=cached.provider,
                    model=cached.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    estimated_cost_usd=0.0,
                    cache_hit=True,
                )

        await self._enforce_budget()

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost = 0.0
        current_input = user_input
        last_error: Exception | None = None

        # Up to 2 attempts: initial call + 1 automatic retry on invalid JSON/schema output
        for attempt in range(2):
            result: ProviderStructuredResult = await self._call_provider_with_fallback(
                primary_model=primary_model,
                fallback_model=fallback_model,
                fn_for_provider=lambda prov, mdl, text=current_input: prov.generate_structured(
                    model=mdl,
                    system_prompt=system_prompt,
                    user_input=text,
                    schema_model=schema_model,
                    temperature=temperature,
                ),
            )
            call_cost = self._pricing.estimate_cost_usd(
                result.provider,
                result.model,
                result.prompt_tokens,
                result.completion_tokens,
            )
            total_prompt_tokens += result.prompt_tokens
            total_completion_tokens += result.completion_tokens
            total_cost += call_cost

            await self._repository.record_usage(
                stage=stage,
                provider=result.provider,
                model=result.model,
                operation="chat",
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                estimated_cost_usd=call_cost,
                cache_hit=False,
            )

            try:
                validated = schema_model.model_validate_json(result.raw_text)
                if use_cache:
                    await self._repository.save_cached_response(
                        cache_key=cache_key,
                        provider=result.provider,
                        model=result.model,
                        response_json=validated.model_dump_json(),
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                    )
                return LLMResult(
                    data=validated,
                    provider=result.provider,
                    model=result.model,
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    estimated_cost_usd=round(total_cost, 8),
                    cache_hit=False,
                )
            except (ValidationError, ValueError) as exc:
                last_error = exc
                if attempt == 0:
                    logger.warning(
                        "Invalid structured output on stage=%s (%s); retrying once",
                        stage,
                        type(exc).__name__,
                    )
                    current_input = (
                        f"{user_input}\n\n"
                        "Previous response failed JSON schema validation with error:\n"
                        f"{exc}\n"
                        "Return ONLY valid JSON matching the schema."
                    )

        raise InvalidStructuredOutputError(
            f"Structured output validation failed after retry on stage '{stage}': {last_error}"
        )

    async def generate_structured_batch(
        self,
        *,
        stage: str,
        system_prompt: str,
        items: Sequence[Any],
        item_schema: type[TModel],
        batch_size: int = 20,
        tier: ModelTier | str = ModelTier.CHEAP,
        temperature: float = 0.0,
        use_cache: bool = True,
    ) -> list[TModel]:
        """Process items in batches of up to `batch_size` (default 20) per LLM call."""
        if not items:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        batch_wrapper = create_model(
            f"{item_schema.__name__}Batch",
            items=(list[item_schema], ...),  # type: ignore[valid-type]
        )
        results: list[TModel] = []

        for start in range(0, len(items), batch_size):
            chunk = list(items[start : start + batch_size])
            serialized_chunk = json.dumps(
                [
                    item.model_dump() if isinstance(item, BaseModel) else item
                    for item in chunk
                ],
                ensure_ascii=False,
            )
            batch_res = await self.generate_structured(
                stage=stage,
                system_prompt=system_prompt,
                user_input=serialized_chunk,
                schema_model=batch_wrapper,
                tier=tier,
                temperature=temperature,
                use_cache=use_cache,
            )
            results.extend(batch_res.data.items)  # type: ignore[attr-defined]

        return results

    async def embed_texts(
        self,
        *,
        stage: str,
        texts: Sequence[str],
        use_cache: bool = True,
    ) -> list[list[float]]:
        """Generate and cache pgvector-ready embeddings with dimension EMBEDDING_DIM.

        Fallback across embedding providers is disabled so vectors from different
        providers (e.g., OpenAI and Gemini) are never compared in the same space.
        """
        if not texts:
            return []

        primary_name = self._settings.llm_provider.lower()
        primary = self._get_provider(primary_name)
        primary_model = self.resolve_embedding_model(for_fallback=False)
        dim = self._settings.embedding_dim

        keys = [compute_cache_key(primary_name, primary_model, str(dim), text) for text in texts]
        cached_map: dict[str, list[float]] = {}
        if use_cache:
            cached_map = await self._repository.get_cached_embeddings(keys)

        missing_indices = [idx for idx, key in enumerate(keys) if key not in cached_map]
        if not missing_indices:
            await self._repository.record_usage(
                stage=stage,
                provider=primary_name,
                model=primary_model,
                operation="embedding",
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
                cache_hit=True,
            )
            return [cached_map[key] for key in keys]

        await self._enforce_budget()

        missing_texts = [texts[idx] for idx in missing_indices]
        try:
            embed_res: ProviderEmbeddingResult = await self._invoke_with_retry(
                primary,
                primary_model,
                lambda prov, mdl: prov.embed(
                    model=mdl,
                    texts=missing_texts,
                    dimensions=dim,
                ),
            )
        except ConfigurationError as exc:
            raise ConfigurationError(
                f"{exc} (embedding fallback is disabled to prevent comparing OpenAI and Gemini vectors)"
            ) from exc
        except (ProviderTransientError, ProviderError) as exc:
            raise ProviderError(
                primary_name,
                f"Embedding failed on primary provider '{primary_name}' ({exc}); "
                "embedding fallback is disabled so vectors from different providers "
                "are never compared.",
                status_code=exc.status_code,
            ) from exc

        for vec in embed_res.vectors:
            if len(vec) != dim:
                raise ProviderError(
                    embed_res.provider,
                    f"Embedding output size {len(vec)} does not fit pgvector column dimension {dim}",
                )

        call_cost = self._pricing.estimate_cost_usd(
            embed_res.provider,
            embed_res.model,
            embed_res.prompt_tokens,
            0,
        )
        await self._repository.record_usage(
            stage=stage,
            provider=embed_res.provider,
            model=embed_res.model,
            operation="embedding",
            prompt_tokens=embed_res.prompt_tokens,
            completion_tokens=0,
            estimated_cost_usd=call_cost,
            cache_hit=False,
        )

        to_save: list[tuple[str, str, str, int, list[float]]] = []
        for idx, vector in zip(missing_indices, embed_res.vectors, strict=True):
            key = keys[idx]
            cached_map[key] = vector
            to_save.append((key, embed_res.provider, embed_res.model, dim, vector))

        if use_cache:
            await self._repository.save_cached_embeddings(to_save)

        return [cached_map[key] for key in keys]

    @staticmethod
    async def run_stage_safely(
        stage: str,
        fn: Callable[[], Awaitable[TDefault]],
        *,
        default: TDefault | None = None,
    ) -> TDefault | None:
        """Execute a pipeline stage and skip gracefully if BudgetExceededError occurs."""
        try:
            return await fn()
        except BudgetExceededError as exc:
            logger.warning("Budget guard triggered; skipping stage '%s': %s", stage, exc)
            return default


def get_llm_service(settings: Settings | None = None) -> LLMService:
    """Construct an LLMService wired to the configured database session factory."""
    cfg = settings or default_settings
    repository = LLMRepository(get_session_factory())
    return LLMService(settings=cfg, repository=repository)
