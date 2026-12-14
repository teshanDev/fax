"""Feed endpoints serving the ranked daily intelligence feed with full scoring debug fields."""

from datetime import datetime
import json

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Article, Source, Story
from app.db.session import get_db_session
from app.judge.schemas import CANONICAL_FIELDS

router = APIRouter(prefix="/feed", tags=["feed"])

_FIELD_ALIASES: dict[str, str] = {
    "tech": "tech",
    "lk_legal_econ": "lk_legal_econ",
    "sri lankan legal/economic": "lk_legal_econ",
    "sri_lanka_legal_economic": "lk_legal_econ",
    "stocks": "stocks",
    "stock market": "stocks",
    "stock market (cse + global)": "stocks",
    "markets": "stocks",
    "global_econ": "global_econ",
    "global economics": "global_econ",
    "global_economics": "global_econ",
}


class FeedSourceLink(BaseModel):
    """Original source link attached to a surfaced story."""

    source_name: str
    url: str
    title: str
    published_at: datetime | None


class FeedStoryOut(BaseModel):
    """Ranked story item exposing all scores, reasoning, confidence, and source links."""

    story_id: int
    daily_rank: int | None
    field: str
    title: str
    theme: str | None
    event_type: str | None
    confidence: str | None
    verification_reason: str | None
    ai_status: str

    final_score: float
    life_impact: float
    why_it_affects_you: str | None
    matched_profile_tags: list[str]

    market_impact: float
    market_reasoning: str | None
    who_depends: str | None
    exposed_chains: str | None
    worst_consequence: str | None
    affected_assets: list[str]
    second_order_effect: str | None

    entity_importance: float
    velocity: float
    source_count: int
    article_count: int
    anomaly_boost: float
    anomaly_note: str | None

    first_seen: datetime
    last_updated: datetime
    sources: list[FeedSourceLink]


class FeedAllOut(BaseModel):
    """Complete daily feed across all 4 fields (up to 40 stories)."""

    total: int
    fields: dict[str, list[FeedStoryOut]]


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return [str(x) for x in val] if isinstance(val, list) else []
    except ValueError:
        return []


def _resolve_field_param(raw_field: str) -> str:
    key = raw_field.strip().lower()
    canonical = _FIELD_ALIASES.get(key)
    if canonical is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown field '{raw_field}'. Expected one of: {', '.join(CANONICAL_FIELDS)}",
        )
    return canonical


async def _serialize_stories(
    session: AsyncSession,
    stories: list[Story],
) -> list[FeedStoryOut]:
    if not stories:
        return []
    story_ids = [s.story_id for s in stories]
    rows = (
        await session.execute(
            select(Article, Source.name)
            .join(Source, Article.source_id == Source.id)
            .where(Article.story_id.in_(story_ids))
            .order_by(Article.id.asc())
        )
    ).all()

    links_by_story: dict[int, list[FeedSourceLink]] = {}
    for art, src_name in rows:
        if art.story_id is None:
            continue
        links_by_story.setdefault(art.story_id, []).append(
            FeedSourceLink(
                source_name=str(src_name),
                url=art.url,
                title=art.title,
                published_at=art.published_at,
            )
        )

    out: list[FeedStoryOut] = []
    for s in stories:
        out.append(
            FeedStoryOut(
                story_id=s.story_id,
                daily_rank=s.daily_rank,
                field=s.field or "tech",
                title=s.representative_title,
                theme=s.theme,
                event_type=s.event_type,
                confidence=s.confidence,
                verification_reason=s.verification_reason,
                ai_status=s.ai_status,
                final_score=s.final_score,
                life_impact=s.life_impact,
                why_it_affects_you=s.why_it_affects_you or None,
                matched_profile_tags=_parse_json_list(s.matched_profile_tags_json),
                market_impact=s.market_impact,
                market_reasoning=s.market_reasoning,
                who_depends=s.who_depends,
                exposed_chains=s.exposed_chains,
                worst_consequence=s.worst_consequence,
                affected_assets=_parse_json_list(s.affected_assets_json),
                second_order_effect=s.second_order_effect,
                entity_importance=s.entity_importance,
                velocity=s.velocity,
                source_count=s.source_count,
                article_count=s.article_count,
                anomaly_boost=s.anomaly_boost,
                anomaly_note=s.anomaly_note,
                first_seen=s.first_seen,
                last_updated=s.last_updated,
                sources=links_by_story.get(s.story_id, []),
            )
        )
    return out


@router.get("", response_model=list[FeedStoryOut])
async def get_field_feed(
    field: str = Query(..., description="Target field: tech | lk_legal_econ | stocks | global_econ"),
    limit: int = Query(default=10, ge=1, le=50),
    session: AsyncSession = Depends(get_db_session),
) -> list[FeedStoryOut]:
    """Return top ranked stories for one field with all scores and reasoning."""
    canonical_field = _resolve_field_param(field)
    stories = (
        await session.execute(
            select(Story)
            .where(Story.selected_for_feed.is_(True), Story.field == canonical_field)
            .order_by(Story.daily_rank.asc(), Story.final_score.desc())
            .limit(limit)
        )
    ).scalars().all()
    return await _serialize_stories(session, list(stories))


@router.get("/all", response_model=FeedAllOut)
async def get_all_feeds(
    session: AsyncSession = Depends(get_db_session),
) -> FeedAllOut:
    """Return the full ranked daily feed (up to 10 per field = 40 stories)."""
    stories = (
        await session.execute(
            select(Story)
            .where(Story.selected_for_feed.is_(True))
            .order_by(Story.field.asc(), Story.daily_rank.asc(), Story.final_score.desc())
        )
    ).scalars().all()

    serialized = await _serialize_stories(session, list(stories))
    grouped: dict[str, list[FeedStoryOut]] = {f: [] for f in CANONICAL_FIELDS}
    for item in serialized:
        if item.field in grouped:
            grouped[item.field].append(item)

    return FeedAllOut(total=len(serialized), fields=grouped)
