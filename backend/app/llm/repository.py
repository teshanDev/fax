"""Async database repository for LLM cache, embedding cache, and usage tracking."""

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import EmbeddingCache, LLMCache, LLMUsage


@dataclass(frozen=True, slots=True)
class StageUsageSummary:
    """Aggregated spend and token counts for a single pipeline stage."""

    stage: str
    today_cost_usd: float
    month_cost_usd: float
    today_calls: int
    month_calls: int
    month_cache_hits: int
    month_prompt_tokens: int
    month_completion_tokens: int


@dataclass(frozen=True, slots=True)
class UsageReport:
    """Today's and this month's spend totals and per-stage breakdown."""

    today_total_usd: float
    month_total_usd: float
    stages: list[StageUsageSummary]


class LLMRepository:
    """Handles persistence for llm_cache, embedding_cache, and llm_usage."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_cached_response(self, cache_key: str) -> LLMCache | None:
        """Fetch a cached structured LLM response by cache_key."""
        async with self._session_factory() as session:
            result = await session.execute(
                select(LLMCache).where(LLMCache.cache_key == cache_key)
            )
            return result.scalar_one_or_none()

    async def save_cached_response(
        self,
        *,
        cache_key: str,
        provider: str,
        model: str,
        response_json: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        """Persist a structured LLM response into llm_cache (idempotent on cache_key)."""
        async with self._session_factory() as session:
            bind = session.get_bind()
            if bind is not None and bind.dialect.name == "postgresql":
                stmt = (
                    pg_insert(LLMCache)
                    .values(
                        cache_key=cache_key,
                        provider=provider,
                        model=model,
                        response_json=response_json,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                    .on_conflict_do_nothing(index_elements=["cache_key"])
                )
                await session.execute(stmt)
            else:
                existing = await session.execute(
                    select(LLMCache.id).where(LLMCache.cache_key == cache_key)
                )
                if existing.scalar_one_or_none() is None:
                    session.add(
                        LLMCache(
                            cache_key=cache_key,
                            provider=provider,
                            model=model,
                            response_json=response_json,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                        )
                    )
            await session.commit()

    async def get_cached_embeddings(self, cache_keys: list[str]) -> dict[str, list[float]]:
        """Fetch cached embedding vectors keyed by cache_key."""
        if not cache_keys:
            return {}
        async with self._session_factory() as session:
            result = await session.execute(
                select(EmbeddingCache).where(EmbeddingCache.cache_key.in_(cache_keys))
            )
            rows = result.scalars().all()
            return {row.cache_key: list(row.embedding) for row in rows}

    async def save_cached_embeddings(
        self,
        items: list[tuple[str, str, str, int, list[float]]],
    ) -> None:
        """Persist multiple embeddings: (cache_key, provider, model, dimensions, vector)."""
        if not items:
            return
        async with self._session_factory() as session:
            bind = session.get_bind()
            is_pg = bind is not None and bind.dialect.name == "postgresql"
            if is_pg:
                values = [
                    {
                        "cache_key": cache_key,
                        "provider": provider,
                        "model": model,
                        "dimensions": dimensions,
                        "embedding": vector,
                    }
                    for cache_key, provider, model, dimensions, vector in items
                ]
                stmt = (
                    pg_insert(EmbeddingCache)
                    .values(values)
                    .on_conflict_do_nothing(index_elements=["cache_key"])
                )
                await session.execute(stmt)
            else:
                keys = [item[0] for item in items]
                existing_res = await session.execute(
                    select(EmbeddingCache.cache_key).where(EmbeddingCache.cache_key.in_(keys))
                )
                existing_keys = set(existing_res.scalars().all())
                for cache_key, provider, model, dimensions, vector in items:
                    if cache_key in existing_keys:
                        continue
                    existing_keys.add(cache_key)
                    session.add(
                        EmbeddingCache(
                            cache_key=cache_key,
                            provider=provider,
                            model=model,
                            dimensions=dimensions,
                            embedding=vector,
                        )
                    )
            await session.commit()

    async def record_usage(
        self,
        *,
        stage: str,
        provider: str,
        model: str,
        operation: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
        cache_hit: bool,
    ) -> None:
        """Insert a usage record into llm_usage."""
        async with self._session_factory() as session:
            session.add(
                LLMUsage(
                    stage=stage,
                    provider=provider,
                    model=model,
                    operation=operation,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    estimated_cost_usd=estimated_cost_usd,
                    cache_hit=cache_hit,
                )
            )
            await session.commit()

    async def get_spend_totals(self, now: datetime | None = None) -> tuple[float, float]:
        """Return (today_spend_usd, month_spend_usd) in UTC."""
        ref = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        day_start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        month_start = day_start.replace(day=1)

        async with self._session_factory() as session:
            today_expr = func.coalesce(
                func.sum(
                    case(
                        (LLMUsage.created_at >= day_start, LLMUsage.estimated_cost_usd),
                        else_=0.0,
                    )
                ),
                0.0,
            )
            month_expr = func.coalesce(func.sum(LLMUsage.estimated_cost_usd), 0.0)
            result = await session.execute(
                select(today_expr, month_expr).where(LLMUsage.created_at >= month_start)
            )
            today_val, month_val = result.one()
            return float(today_val or 0.0), float(month_val or 0.0)

    async def get_usage_report(self, now: datetime | None = None) -> UsageReport:
        """Return today's and this month's spend totals grouped by pipeline stage."""
        ref = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        day_start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        month_start = day_start.replace(day=1)

        async with self._session_factory() as session:
            today_cost = func.coalesce(
                func.sum(
                    case(
                        (LLMUsage.created_at >= day_start, LLMUsage.estimated_cost_usd),
                        else_=0.0,
                    )
                ),
                0.0,
            )
            month_cost = func.coalesce(func.sum(LLMUsage.estimated_cost_usd), 0.0)
            today_calls = func.coalesce(
                func.sum(case((LLMUsage.created_at >= day_start, 1), else_=0)),
                0,
            )
            month_calls = func.count(LLMUsage.id)
            month_hits = func.coalesce(
                func.sum(case((LLMUsage.cache_hit.is_(True), 1), else_=0)),
                0,
            )
            month_prompt = func.coalesce(func.sum(LLMUsage.prompt_tokens), 0)
            month_completion = func.coalesce(func.sum(LLMUsage.completion_tokens), 0)

            result = await session.execute(
                select(
                    LLMUsage.stage,
                    today_cost,
                    month_cost,
                    today_calls,
                    month_calls,
                    month_hits,
                    month_prompt,
                    month_completion,
                )
                .where(LLMUsage.created_at >= month_start)
                .group_by(LLMUsage.stage)
                .order_by(month_cost.desc(), LLMUsage.stage.asc())
            )

            stages: list[StageUsageSummary] = []
            today_total = 0.0
            month_total = 0.0
            for row in result.all():
                t_cost = float(row[1] or 0.0)
                m_cost = float(row[2] or 0.0)
                today_total += t_cost
                month_total += m_cost
                stages.append(
                    StageUsageSummary(
                        stage=str(row[0]),
                        today_cost_usd=t_cost,
                        month_cost_usd=m_cost,
                        today_calls=int(row[3] or 0),
                        month_calls=int(row[4] or 0),
                        month_cache_hits=int(row[5] or 0),
                        month_prompt_tokens=int(row[6] or 0),
                        month_completion_tokens=int(row[7] or 0),
                    )
                )

            return UsageReport(
                today_total_usd=today_total,
                month_total_usd=month_total,
                stages=stages,
            )
