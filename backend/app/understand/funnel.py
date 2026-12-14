"""Candidate funnel: reduces stories to top N daily candidates using cheap signals only."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Article, Source, Story
from app.understand.watchlist import Watchlist

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FunnelReport:
    """Audit metrics for candidate selection and drop reasons."""

    total_evaluated: int
    selected_count: int
    dropped_outside_window: int
    dropped_below_cutoff: int
    candidate_story_ids: list[int]


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def compute_candidate_score(
    *,
    entity_importance: float,
    velocity: float,
    source_count: int,
    age_hours: float,
    window_hours: int,
    max_credibility: float,
) -> float:
    """Compute cheap-signal candidate score without calling any MID/STRONG LLM."""
    recency_score = max(0.0, 1.0 - (max(0.0, age_hours) / max(1, window_hours)))
    source_score = min(1.0, max(1, source_count) / 5.0)
    velocity_score = min(1.0, max(0.0, velocity) / 3.0)
    credibility_score = min(1.0, max(0.0, max_credibility))
    entity_score = min(1.5, max(0.0, entity_importance))

    score = (
        0.35 * entity_score
        + 0.20 * velocity_score
        + 0.15 * source_score
        + 0.15 * recency_score
        + 0.15 * credibility_score
    )
    return round(score, 6)


async def select_candidates(
    session_factory: async_sessionmaker[AsyncSession],
    watchlist: Watchlist,
    *,
    limit: int = 60,
    window_hours: int = 36,
    now: datetime | None = None,
) -> FunnelReport:
    """Score all stories via cheap signals and keep only top `limit` candidates."""
    ref_now = _to_utc(now) if now is not None else datetime.now(UTC)
    window_cutoff = ref_now - timedelta(hours=window_hours)

    async with session_factory() as session:
        stories = (await session.execute(select(Story))).scalars().all()
        if not stories:
            logger.info("Candidate funnel: 0 stories to evaluate")
            return FunnelReport(0, 0, 0, 0, [])

        story_ids = [s.story_id for s in stories]
        art_rows = (
            await session.execute(
                select(Article, Source.credibility)
                .join(Source, Article.source_id == Source.id)
                .where(Article.story_id.in_(story_ids))
            )
        ).all()

        articles_by_story: dict[int, list[Article]] = {}
        cred_by_story: dict[int, float] = {}
        for art, cred in art_rows:
            if art.story_id is None:
                continue
            articles_by_story.setdefault(art.story_id, []).append(art)
            cred_by_story[art.story_id] = max(cred_by_story.get(art.story_id, 0.0), float(cred))

        in_window: list[tuple[Story, float]] = []
        dropped_window = 0

        for story in stories:
            member_articles = articles_by_story.get(story.story_id, [])
            entity_imp, _ = watchlist.score_story(story, member_articles)
            story.entity_importance = entity_imp

            last_ts = _to_utc(story.last_updated)
            if last_ts < window_cutoff:
                story.is_candidate = False
                story.candidate_score = 0.0
                story.drop_reason = "outside_time_window"
                dropped_window += 1
                continue

            age_hours = (ref_now - last_ts).total_seconds() / 3600.0
            score = compute_candidate_score(
                entity_importance=entity_imp,
                velocity=story.velocity,
                source_count=story.source_count,
                age_hours=age_hours,
                window_hours=window_hours,
                max_credibility=cred_by_story.get(story.story_id, 0.5),
            )
            story.candidate_score = score
            in_window.append((story, score))

        in_window.sort(key=lambda pair: (pair[1], _to_utc(pair[0].last_updated)), reverse=True)

        selected_ids: list[int] = []
        dropped_cutoff = 0
        for idx, (story, _) in enumerate(in_window):
            if idx < limit:
                story.is_candidate = True
                story.drop_reason = None
                selected_ids.append(story.story_id)
            else:
                story.is_candidate = False
                story.drop_reason = "below_top_k_cutoff"
                dropped_cutoff += 1

        await session.commit()

    logger.info(
        "Candidate funnel: evaluated=%d selected=%d dropped_outside_window=%d dropped_below_cutoff=%d",
        len(stories),
        len(selected_ids),
        dropped_window,
        dropped_cutoff,
    )
    return FunnelReport(
        total_evaluated=len(stories),
        selected_count=len(selected_ids),
        dropped_outside_window=dropped_window,
        dropped_below_cutoff=dropped_cutoff,
        candidate_story_ids=selected_ids,
    )
