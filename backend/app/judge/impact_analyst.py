"""Impact Analyst (STRONG tier, batched): downstream market & supply-chain consequences."""

import json
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Story
from app.judge.schemas import FIELD_HINT_MAP, ImpactAnalysisItem, StoryContext, story_needs_ai_pass
from app.llm.base import ModelTier
from app.llm.exceptions import BudgetExceededError
from app.llm.service import LLMService

logger = logging.getLogger(__name__)

IMPACT_ANALYST_SYSTEM_PROMPT = """You are the FAX Senior Impact Analyst (STRONG tier).
Evaluate downstream consequences—never surface tone. Leadership, legal, health, and family stories about high-leverage people/companies must be scored on real market, supply-chain, regulatory, and counterparty risk.
For each story, return one structured object matching `story_id` answering:
- `who_depends`: who depends on this person/company/institution
- `exposed_chains`: what supply chains, investors, or contracts are exposed
- `worst_consequence`: worst plausible market consequence
- `affected_assets`: list of industries, currencies, or commodities that could move
- `second_order_effect`: one concrete second-order effect
- `market_impact`: float 0.0 to 10.0
- `reasoning`: concise synthesis of downstream risk
- `theme`: short 1-3 word lowercase theme slug for diversity grouping (e.g. "ai_chips", "sri_lanka_rates", "ceo_governance", "gold_macro")"""


def rule_based_market_impact(ctx: StoryContext) -> ImpactAnalysisItem:
    """Deterministic fallback market impact when AI budget is exhausted."""
    story = ctx.story
    base = min(6.0, story.entity_importance * 4.5)
    if (story.event_type or "").lower() in {"scandal", "lawsuit", "leadership_change", "policy", "macro_data"}:
        base += 2.0
    base += min(2.0, (story.source_count - 1) * 0.6 + story.velocity * 0.3)
    score = round(min(10.0, max(0.5, base)), 2)

    field = story.field or FIELD_HINT_MAP.get(
        ctx.articles[0].field_hint if ctx.articles else "", "tech"
    )
    theme = f"{field}_{(story.event_type or 'general').lower()}"
    return ImpactAnalysisItem(
        story_id=story.story_id,
        who_depends="Rule-based fallback: investors, customers, and counterparties.",
        exposed_chains="Rule-based fallback: downstream sector exposure.",
        worst_consequence="Rule-based fallback: potential volatility or policy repricing.",
        affected_assets=[field],
        second_order_effect="Rule-based fallback: delayed capital allocation or repricing.",
        market_impact=score,
        reasoning="Unscored by AI due to budget limit; scored from entity importance, event type, and velocity.",
        theme=theme,
    )


def _apply_impact_item(db_story: Story, item: ImpactAnalysisItem, *, ai_scored: bool) -> None:
    db_story.who_depends = item.who_depends
    db_story.exposed_chains = item.exposed_chains
    db_story.worst_consequence = item.worst_consequence
    db_story.affected_assets_json = json.dumps(item.affected_assets, ensure_ascii=False)
    db_story.second_order_effect = item.second_order_effect
    db_story.market_impact = float(item.market_impact)
    db_story.market_reasoning = item.reasoning
    db_story.theme = (item.theme or "general").strip().lower()[:64]
    if not ai_scored:
        db_story.ai_status = "unscored by AI"


async def analyze_market_impact(
    session_factory: async_sessionmaker[AsyncSession],
    llm_service: LLMService,
    contexts: list[StoryContext],
    *,
    batch_size: int = 10,
) -> int:
    """Score candidate stories with the STRONG model tier, falling back cleanly on budget limit."""
    pending = [ctx for ctx in contexts if story_needs_ai_pass(ctx.story, ctx.story.market_reasoning)]
    if not pending:
        return 0

    ctx_by_id = {ctx.story.story_id: ctx for ctx in pending}
    payload_items = [ctx.to_prompt_dict() for ctx in pending]
    ai_count = 0

    for start in range(0, len(payload_items), batch_size):
        chunk = payload_items[start : start + batch_size]
        chunk_ids = [item["story_id"] for item in chunk]
        try:
            results = await llm_service.generate_structured_batch(
                stage="impact_analyst",
                system_prompt=IMPACT_ANALYST_SYSTEM_PROMPT,
                items=chunk,
                item_schema=ImpactAnalysisItem,
                batch_size=batch_size,
                tier=ModelTier.STRONG,
            )
            async with session_factory() as session:
                for res in results:
                    db_story = await session.get(Story, res.story_id)
                    if db_story is None:
                        continue
                    _apply_impact_item(db_story, res, ai_scored=True)
                    ai_count += 1
                await session.commit()
        except BudgetExceededError as exc:
            logger.warning("Impact Analyst budget exceeded (%s); using rule-based fallback", exc)
            remaining_ids = chunk_ids + [
                item["story_id"] for item in payload_items[start + batch_size :]
            ]
            async with session_factory() as session:
                for sid in remaining_ids:
                    db_story = await session.get(Story, sid)
                    if db_story is None:
                        continue
                    fallback = rule_based_market_impact(ctx_by_id[sid])
                    _apply_impact_item(db_story, fallback, ai_scored=False)
                await session.commit()
            break

    return ai_count
