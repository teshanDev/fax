"""Article embedding stage: embeds title+snippet and skips already-embedded articles."""

import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Article, EmbeddingCache
from app.llm.exceptions import BudgetExceededError, ConfigurationError
from app.llm.service import LLMService

logger = logging.getLogger(__name__)


async def embed_pending_articles(
    session_factory: async_sessionmaker[AsyncSession],
    llm_service: LLMService,
    *,
    batch_size: int = 50,
) -> int:
    """Embed articles missing embeddings (`embedding IS NULL`), skipping already embedded ones."""
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(Article)
                .where(Article.embedding.is_(None))
                .order_by(Article.id.asc())
            )
        ).scalars().all()

        if not rows:
            logger.info("Embeddings: 0 pending articles (all already embedded)")
            return 0

        has_embedded = (
            await session.execute(
                select(Article.id).where(Article.embedding.is_not(None)).limit(1)
            )
        ).scalar_one_or_none()
        if has_embedded is not None:
            active_provider = llm_service.primary_provider
            active_model = llm_service.resolve_embedding_model(for_fallback=False)
            cached_sources = (
                await session.execute(
                    select(EmbeddingCache.provider, EmbeddingCache.model).distinct()
                )
            ).all()
            for cached_provider, cached_model in cached_sources:
                if str(cached_provider).lower() != active_provider or str(cached_model) != active_model:
                    raise ConfigurationError(
                        f"Existing article embeddings were generated with {cached_provider}/{cached_model}; "
                        f"cannot mix with {active_provider}/{active_model} because vectors from "
                        "different providers/models must never be compared."
                    )

    embedded_count = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        texts = [
            f"{art.title}\n{art.snippet}".strip() if art.snippet else art.title
            for art in chunk
        ]
        try:
            vectors = await llm_service.embed_texts(
                stage="understanding_embed",
                texts=texts,
            )
        except BudgetExceededError as exc:
            logger.warning(
                "Budget exceeded during embeddings after %d/%d articles (%s); continuing pipeline",
                embedded_count,
                len(rows),
                exc,
            )
            break

        async with session_factory() as session:
            for art, vec in zip(chunk, vectors, strict=True):
                db_art = await session.get(Article, art.id)
                if db_art is not None and db_art.embedding is None:
                    db_art.embedding = vec
            await session.commit()

        embedded_count += len(chunk)

    logger.info("Embeddings: embedded %d articles (skipped already-embedded)", embedded_count)
    return embedded_count
