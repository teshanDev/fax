"""Final scorer and top-10-per-field ranker with theme diversity."""

from dataclasses import dataclass
from datetime import UTC, datetime
import logging
import math
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
import yaml

from app.db.models import Article, Source, Story
from app.judge.schemas import CANONICAL_FIELDS, FIELD_HINT_MAP

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RankingWeights:
    """Component weights loaded from backend/ranking.yaml."""

    life_impact: float = 0.40
    market_impact: float = 0.20
    entity_importance: float = 0.15
    velocity: float = 0.10
    source_credibility: float = 0.08
    recency_decay: float = 0.07


@dataclass(frozen=True, slots=True)
class RankingConfig:
    """Full ranking and diversity configuration loaded from YAML."""

    weights: RankingWeights
    per_field_limit: int = 10
    max_per_theme: int = 3
    recency_half_life_hours: float = 18.0
    anomaly_boost_points: float = 1.5

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RankingConfig":
        file_path = Path(path)
        if not file_path.is_absolute():
            backend_root = Path(__file__).resolve().parents[2]
            candidate = backend_root / file_path
            if candidate.exists():
                file_path = candidate

        if not file_path.exists():
            return cls(weights=RankingWeights())

        raw = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        w = raw.get("weights") or {}
        s = raw.get("selection") or {}
        weights = RankingWeights(
            life_impact=float(w.get("life_impact", 0.40)),
            market_impact=float(w.get("market_impact", 0.20)),
            entity_importance=float(w.get("entity_importance", 0.15)),
            velocity=float(w.get("velocity", 0.10)),
            source_credibility=float(w.get("source_credibility", 0.08)),
            recency_decay=float(w.get("recency_decay", 0.07)),
        )
        return cls(
            weights=weights,
            per_field_limit=int(s.get("per_field_limit", 10)),
            max_per_theme=int(s.get("max_per_theme", 3)),
            recency_half_life_hours=float(s.get("recency_half_life_hours", 18.0)),
            anomaly_boost_points=float(s.get("anomaly_boost_points", 1.5)),
        )


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def compute_final_score(
    *,
    life_impact: float,
    market_impact: float,
    entity_importance: float,
    velocity: float,
    source_credibility: float,
    age_hours: float,
    anomaly_boost: float,
    config: RankingConfig,
) -> float:
    """Compute final score on ~0-10+ scale using weights from ranking.yaml."""
    w = config.weights
    norm_life = min(1.0, max(0.0, life_impact / 10.0))
    norm_market = min(1.0, max(0.0, market_impact / 10.0))
    norm_entity = min(1.0, max(0.0, entity_importance / 1.5))
    norm_velocity = min(1.0, max(0.0, velocity / 3.0))
    norm_cred = min(1.0, max(0.0, source_credibility))
    half_life = max(1.0, config.recency_half_life_hours)
    recency = math.pow(0.5, max(0.0, age_hours) / half_life)

    weighted = (
        w.life_impact * norm_life
        + w.market_impact * norm_market
        + w.entity_importance * norm_entity
        + w.velocity * norm_velocity
        + w.source_credibility * norm_cred
        + w.recency_decay * recency
    )
    return round((weighted * 10.0) + max(0.0, anomaly_boost), 4)


@dataclass(frozen=True, slots=True)
class RankingSummary:
    """Counts of selected stories per field after diversity filtering."""

    selected_by_field: dict[str, int]
    total_selected: int


async def rank_and_select_feed(
    session_factory: async_sessionmaker[AsyncSession],
    config: RankingConfig,
    *,
    now: datetime | None = None,
) -> RankingSummary:
    """Compute final_score on candidates and pick top 10 per field (max 3 per theme)."""
    ref_now = _to_utc(now) if now is not None else datetime.now(UTC)

    async with session_factory() as session:
        # Clear previous feed selection flags
        await session.execute(
            update(Story).values(selected_for_feed=False, daily_rank=None)
        )

        candidates = (
            await session.execute(
                select(Story).where(Story.is_candidate.is_(True))
            )
        ).scalars().all()

        if not candidates:
            await session.commit()
            return RankingSummary({f: 0 for f in CANONICAL_FIELDS}, 0)

        story_ids = [s.story_id for s in candidates]
        art_rows = (
            await session.execute(
                select(Article.story_id, Article.field_hint, Source.credibility)
                .join(Source, Article.source_id == Source.id)
                .where(Article.story_id.in_(story_ids))
            )
        ).all()

        cred_by_story: dict[int, float] = {}
        hint_by_story: dict[int, str] = {}
        for sid, hint, cred in art_rows:
            if sid is None:
                continue
            cred_by_story[sid] = max(cred_by_story.get(sid, 0.0), float(cred))
            if sid not in hint_by_story and hint:
                hint_by_story[sid] = str(hint)

        by_field: dict[str, list[Story]] = {f: [] for f in CANONICAL_FIELDS}
        for story in candidates:
            age_hours = (ref_now - _to_utc(story.last_updated)).total_seconds() / 3600.0
            story.final_score = compute_final_score(
                life_impact=story.life_impact,
                market_impact=story.market_impact,
                entity_importance=story.entity_importance,
                velocity=story.velocity,
                source_credibility=cred_by_story.get(story.story_id, 0.5),
                age_hours=age_hours,
                anomaly_boost=story.anomaly_boost,
                config=config,
            )
            story.judged_at = ref_now

            resolved_field = story.field or FIELD_HINT_MAP.get(
                hint_by_story.get(story.story_id, ""), "tech"
            )
            if resolved_field not in by_field:
                resolved_field = "tech"
            story.field = resolved_field
            by_field[resolved_field].append(story)

        selected_counts: dict[str, int] = {}
        total_selected = 0

        for field_name in CANONICAL_FIELDS:
            field_stories = sorted(
                by_field[field_name],
                key=lambda s: (s.final_score, _to_utc(s.last_updated)),
                reverse=True,
            )
            theme_counts: dict[str, int] = {}
            rank = 0
            for story in field_stories:
                if rank >= config.per_field_limit:
                    break
                theme_key = (story.theme or f"story_{story.story_id}").strip().lower()
                if theme_counts.get(theme_key, 0) >= config.max_per_theme:
                    continue
                theme_counts[theme_key] = theme_counts.get(theme_key, 0) + 1
                rank += 1
                story.daily_rank = rank
                story.selected_for_feed = True
                total_selected += 1
            selected_counts[field_name] = rank

        await session.commit()

    logger.info("Final ranking complete: selected_by_field=%s total=%d", selected_counts, total_selected)
    return RankingSummary(selected_by_field=selected_counts, total_selected=total_selected)
