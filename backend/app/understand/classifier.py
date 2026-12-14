"""CHEAP-tier batched story classifier (field, entities, event_type)."""

from datetime import UTC, datetime
import json
import logging
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Article, Story
from app.llm.base import ModelTier
from app.llm.exceptions import BudgetExceededError
from app.llm.service import LLMService

logger = logging.getLogger(__name__)

FieldCategory = Literal["tech", "lk_legal_econ", "stocks", "global_econ"]
EventType = Literal[
    "earnings",
    "lawsuit",
    "leadership_change",
    "scandal",
    "health",
    "family",
    "policy",
    "regulation",
    "macro_data",
    "product",
    "outage",
    "M&A",
    "other",
]

CLASSIFIER_SYSTEM_PROMPT = """You are a news-intelligence classifier for FAX.
For each story in the JSON array, return one classification object with the matching `story_id`:
1. `field`: exactly one of:
   - `tech` (AI, software, hardware, big tech, startups, cyber, developer tools)
   - `lk_legal_econ` (Sri Lankan economy, CBSL, taxes, electricity/fuel, laws, education/SLIIT, telecom)
   - `stocks` (Colombo Stock Exchange / CSE, global equities, company earnings, corporate leadership/scandals affecting stocks)
   - `global_econ` (global macro, Fed/ECB/IMF/World Bank, inflation, USD, gold/XAU, oil, sovereign debt)
2. `entities`: extract named `people`, `companies`, `tickers`, and `institutions` explicitly mentioned or clearly implicated.
3. `event_type`: exactly one of `earnings`, `lawsuit`, `leadership_change`, `scandal`, `health`, `family`, `policy`, `regulation`, `macro_data`, `product`, `outage`, `M&A`, `other`.

CRITICAL RULE: Never dismiss or downgrade leadership, personal scandal, lawsuit, health, or family stories involving executives, central bankers, or major companies. Classify their true downstream `field` (e.g. `stocks` or `tech`) and exact `event_type` (`scandal`, `health`, `family`, `lawsuit`, `leadership_change`)."""


class ClassifiedEntities(BaseModel):
    """Structured named entities extracted for a story."""

    people: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)
    tickers: list[str] = Field(default_factory=list)
    institutions: list[str] = Field(default_factory=list)


class StoryClassification(BaseModel):
    """Structured classification output for a single story cluster."""

    story_id: int
    field: FieldCategory
    entities: ClassifiedEntities
    event_type: EventType


async def classify_pending_stories(
    session_factory: async_sessionmaker[AsyncSession],
    llm_service: LLMService,
    *,
    batch_size: int = 20,
) -> int:
    """Classify unclassified stories in batches of up to 20 using the CHEAP model tier."""
    async with session_factory() as session:
        stories = (
            await session.execute(
                select(Story)
                .where(Story.classified_at.is_(None))
                .order_by(Story.last_updated.desc(), Story.story_id.asc())
            )
        ).scalars().all()

        if not stories:
            logger.info("Classifier: 0 pending stories")
            return 0

        story_ids = [s.story_id for s in stories]
        articles = (
            await session.execute(
                select(Article)
                .where(Article.story_id.in_(story_ids))
                .order_by(Article.id.asc())
            )
        ).scalars().all()

    articles_by_story: dict[int, list[Article]] = {}
    for art in articles:
        if art.story_id is not None:
            articles_by_story.setdefault(art.story_id, []).append(art)

    payload_items = []
    for story in stories:
        member_articles = articles_by_story.get(story.story_id, [])[:3]
        payload_items.append(
            {
                "story_id": story.story_id,
                "title": story.representative_title,
                "field_hint": member_articles[0].field_hint if member_articles else "",
                "snippets": [
                    f"{a.title}: {a.snippet}".strip(": ")
                    for a in member_articles
                ],
            }
        )

    classified_count = 0
    for start in range(0, len(payload_items), batch_size):
        chunk = payload_items[start : start + batch_size]
        try:
            results = await llm_service.generate_structured_batch(
                stage="classifier",
                system_prompt=CLASSIFIER_SYSTEM_PROMPT,
                items=chunk,
                item_schema=StoryClassification,
                batch_size=batch_size,
                tier=ModelTier.CHEAP,
            )
        except BudgetExceededError as exc:
            logger.warning(
                "Budget exceeded during classification after %d/%d stories (%s); keeping partial progress",
                classified_count,
                len(payload_items),
                exc,
            )
            break

        now = datetime.now(UTC)
        async with session_factory() as session:
            for item in results:
                db_story = await session.get(Story, item.story_id)
                if db_story is None:
                    continue
                db_story.field = item.field
                db_story.entities_json = json.dumps(item.entities.model_dump(), ensure_ascii=False)
                db_story.event_type = item.event_type
                db_story.classified_at = now
                classified_count += 1
            await session.commit()

    logger.info("Classifier: classified %d stories", classified_count)
    return classified_count
