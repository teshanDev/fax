"""Shared schemas and candidate context loader for the FAX Judgment Layer."""

import json
from dataclasses import dataclass
from datetime import UTC
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Article, Source, Story

CANONICAL_FIELDS: tuple[str, ...] = ("tech", "lk_legal_econ", "stocks", "global_econ")

FIELD_HINT_MAP: dict[str, str] = {
    "tech": "tech",
    "sri_lanka_legal_economic": "lk_legal_econ",
    "lk_legal_econ": "lk_legal_econ",
    "markets": "stocks",
    "stocks": "stocks",
    "global_economics": "global_econ",
    "global_econ": "global_econ",
}


@dataclass(slots=True)
class StoryContext:
    """Candidate story bundled with member articles and source credibility signals."""

    story: Story
    articles: list[Article]
    source_names: list[str]
    source_urls: list[str]
    max_credibility: float
    has_official_source: bool

    def to_prompt_dict(self) -> dict:
        """Compact representation for structured LLM prompts (never full article bodies)."""
        return {
            "story_id": self.story.story_id,
            "title": self.story.representative_title,
            "field": self.story.field or FIELD_HINT_MAP.get(
                self.articles[0].field_hint if self.articles else "", "tech"
            ),
            "event_type": self.story.event_type or "other",
            "entities": _safe_json_load(self.story.entities_json, default={}),
            "source_count": self.story.source_count,
            "max_credibility": round(self.max_credibility, 2),
            "has_official_source": self.has_official_source,
            "sources": self.source_names[:5],
            "snippets": [
                f"[{name}] {art.title}: {art.snippet}".strip(": ")
                for art, name in zip(self.articles[:4], self.source_names[:4], strict=False)
            ],
        }


def _safe_json_load(raw: str | None, *, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except ValueError:
        return default


def story_needs_ai_pass(story: Story, existing_value: object) -> bool:
    """Return True if a story still needs AI scoring/verification or was updated after judgment."""
    if existing_value is None or story.ai_status == "unscored by AI":
        return True
    if story.judged_at is None:
        return False
    last_utc = story.last_updated.astimezone(UTC) if story.last_updated.tzinfo else story.last_updated.replace(tzinfo=UTC)
    judged_utc = story.judged_at.astimezone(UTC) if story.judged_at.tzinfo else story.judged_at.replace(tzinfo=UTC)
    return last_utc > judged_utc


async def load_candidate_contexts(
    session_factory: async_sessionmaker[AsyncSession],
) -> list[StoryContext]:
    """Load candidate stories (`is_candidate == True`) with their articles and sources."""
    async with session_factory() as session:
        stories = (
            await session.execute(
                select(Story)
                .where(Story.is_candidate.is_(True))
                .order_by(Story.candidate_score.desc(), Story.story_id.asc())
            )
        ).scalars().all()
        if not stories:
            return []

        story_ids = [s.story_id for s in stories]
        rows = (
            await session.execute(
                select(Article, Source.name, Source.credibility)
                .join(Source, Article.source_id == Source.id)
                .where(Article.story_id.in_(story_ids))
                .order_by(Article.id.asc())
            )
        ).all()

    by_story: dict[int, list[tuple[Article, str, float]]] = {}
    for art, src_name, cred in rows:
        if art.story_id is not None:
            by_story.setdefault(art.story_id, []).append((art, str(src_name), float(cred)))

    contexts: list[StoryContext] = []
    for story in stories:
        entries = by_story.get(story.story_id, [])
        articles = [e[0] for e in entries]
        src_names = list(dict.fromkeys(e[1] for e in entries))
        src_urls = [e[0].url for e in entries]
        max_cred = max((e[2] for e in entries), default=0.5)
        has_official = max_cred >= 0.92 or any(
            kw in name.lower()
            for name in src_names
            for kw in ("cbsl", "cse", "imf", "world bank", "sec")
        )
        contexts.append(
            StoryContext(
                story=story,
                articles=articles,
                source_names=src_names,
                source_urls=src_urls,
                max_credibility=max_cred,
                has_official_source=has_official,
            )
        )
    return contexts


class ImpactAnalysisItem(BaseModel):
    """Structured STRONG-tier downstream market impact analysis for one story."""

    story_id: int
    who_depends: str
    exposed_chains: str
    worst_consequence: str
    affected_assets: list[str] = Field(default_factory=list)
    second_order_effect: str
    market_impact: float = Field(ge=0.0, le=10.0)
    reasoning: str
    theme: str


class LifeImpactItem(BaseModel):
    """Structured personal life-impact score for one story."""

    story_id: int
    life_impact: float = Field(ge=0.0, le=10.0)
    why_it_affects_you: str = ""
    matched_profile_tags: list[str] = Field(default_factory=list)


class VerificationItem(BaseModel):
    """Structured MID-tier confidence verification for one story."""

    story_id: int
    confidence: Literal["Confirmed", "Developing", "Unverified rumor"]
    verification_reason: str
