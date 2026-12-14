"""Debug endpoints for inspecting collected articles."""

from datetime import datetime

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Article, Source
from app.db.session import get_db_session

router = APIRouter(prefix="/debug", tags=["debug"])


class DebugArticleOut(BaseModel):
    """Serialized article metadata returned by GET /debug/articles."""

    id: int
    source_id: int
    source_name: str
    field_hint: str
    url: str
    title: str
    snippet: str
    published_at: datetime | None
    fetched_at: datetime
    raw_hash: str


@router.get("/articles", response_model=list[DebugArticleOut])
async def list_debug_articles(
    limit: int = Query(default=50, ge=1, le=200),
    session: AsyncSession = Depends(get_db_session),
) -> list[DebugArticleOut]:
    """Return the most recently fetched/published articles for inspection."""
    stmt = (
        select(Article, Source.name)
        .join(Source, Article.source_id == Source.id)
        .order_by(desc(Article.fetched_at), desc(Article.id))
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    return [
        DebugArticleOut(
            id=article.id,
            source_id=article.source_id,
            source_name=source_name,
            field_hint=article.field_hint,
            url=article.url,
            title=article.title,
            snippet=article.snippet,
            published_at=article.published_at,
            fetched_at=article.fetched_at,
            raw_hash=article.raw_hash,
        )
        for article, source_name in rows
    ]
