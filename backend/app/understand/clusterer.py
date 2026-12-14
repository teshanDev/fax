"""Event clusterer: groups embedded articles into `stories` using cosine similarity + time window."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
import math

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Article, Story

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ClusteringStats:
    """Summary of a clustering pass."""

    articles_clustered: int
    new_stories: int
    merged_into_existing: int


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def normalize_vector(vec: list[float]) -> list[float]:
    """Return an L2-normalized vector (or zero-vector if norm is 0)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0.0:
        return list(vec)
    return [x / norm for x in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_velocity(source_count: int, first_seen: datetime, last_updated: datetime) -> float:
    """Compute velocity as new distinct sources per hour."""
    if source_count <= 1:
        return 0.0
    elapsed_hours = (_to_utc(last_updated) - _to_utc(first_seen)).total_seconds() / 3600.0
    effective_hours = max(elapsed_hours, 0.5)
    return round((source_count - 1) / effective_hours, 4)


@dataclass
class _StoryState:
    story: Story
    centroid: list[float]
    source_ids: set[int]


async def cluster_articles(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    similarity_threshold: float = 0.82,
    time_window_hours: int = 48,
) -> ClusteringStats:
    """Cluster embedded, ungrouped articles into existing or new `stories`."""
    async with session_factory() as session:
        pending = (
            await session.execute(
                select(Article)
                .where(Article.story_id.is_(None), Article.embedding.is_not(None))
                .order_by(func.coalesce(Article.published_at, Article.fetched_at).asc(), Article.id.asc())
            )
        ).scalars().all()

        if not pending:
            logger.info("Clusterer: 0 unclustered embedded articles")
            return ClusteringStats(0, 0, 0)

        earliest_article_ts = _to_utc(pending[0].published_at or pending[0].fetched_at)
        window_delta = timedelta(hours=time_window_hours)
        cutoff = earliest_article_ts - window_delta

        existing_stories = (
            await session.execute(
                select(Story).where(Story.last_updated >= cutoff)
            )
        ).scalars().all()

        story_ids = [s.story_id for s in existing_stories]
        story_sources_map: dict[int, set[int]] = {sid: set() for sid in story_ids}
        if story_ids:
            src_rows = (
                await session.execute(
                    select(Article.story_id, Article.source_id)
                    .where(Article.story_id.in_(story_ids))
                    .distinct()
                )
            ).all()
            for sid, src_id in src_rows:
                if sid is not None:
                    story_sources_map.setdefault(sid, set()).add(src_id)

        active_states = [
            _StoryState(
                story=s,
                centroid=normalize_vector(list(s.centroid_embedding)),
                source_ids=story_sources_map.get(s.story_id, set()),
            )
            for s in existing_stories
        ]

        new_stories = 0
        merged = 0

        for article in pending:
            art_vec = normalize_vector(list(article.embedding or []))
            art_ts = _to_utc(article.published_at or article.fetched_at)

            best_state: _StoryState | None = None
            best_sim = -1.0

            for state in active_states:
                st_last = _to_utc(state.story.last_updated)
                st_first = _to_utc(state.story.first_seen)
                if abs((art_ts - st_last).total_seconds()) > window_delta.total_seconds() and (
                    abs((art_ts - st_first).total_seconds()) > window_delta.total_seconds()
                ):
                    continue
                sim = cosine_similarity(art_vec, state.centroid)
                if sim >= similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_state = state

            if best_state is not None:
                story = best_state.story
                old_count = story.article_count
                new_count = old_count + 1
                # Incremental centroid update
                updated_centroid = normalize_vector(
                    [
                        ((c * old_count) + v) / new_count
                        for c, v in zip(best_state.centroid, art_vec, strict=True)
                    ]
                )
                best_state.centroid = updated_centroid
                story.centroid_embedding = updated_centroid

                if art_ts < _to_utc(story.first_seen):
                    story.first_seen = art_ts
                if art_ts > _to_utc(story.last_updated):
                    story.last_updated = art_ts

                best_state.source_ids.add(article.source_id)
                story.article_count = new_count
                story.source_count = len(best_state.source_ids)
                story.velocity = compute_velocity(
                    story.source_count,
                    story.first_seen,
                    story.last_updated,
                )
                article.story_id = story.story_id
                merged += 1
            else:
                story = Story(
                    representative_title=article.title,
                    centroid_embedding=art_vec,
                    first_seen=art_ts,
                    last_updated=art_ts,
                    article_count=1,
                    source_count=1,
                    velocity=0.0,
                )
                session.add(story)
                await session.flush()
                article.story_id = story.story_id
                active_states.append(
                    _StoryState(
                        story=story,
                        centroid=art_vec,
                        source_ids={article.source_id},
                    )
                )
                new_stories += 1

        await session.commit()

    logger.info(
        "Clusterer: clustered=%d new_stories=%d merged=%d",
        len(pending),
        new_stories,
        merged,
    )
    return ClusteringStats(
        articles_clustered=len(pending),
        new_stories=new_stories,
        merged_into_existing=merged,
    )
