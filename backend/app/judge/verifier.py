"""Confidence verifier (MID tier + deterministic single-source gossip & budget fallback)."""

import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Story
from app.judge.schemas import StoryContext, VerificationItem, story_needs_ai_pass
from app.llm.base import ModelTier
from app.llm.exceptions import BudgetExceededError
from app.llm.service import LLMService

logger = logging.getLogger(__name__)

_GOSSIP_EVENT_TYPES = frozenset({"scandal", "health", "family"})

VERIFIER_SYSTEM_PROMPT = """You are the FAX Verifier.
Assign a confidence label to each story based on source_count, source credibility, and whether an official/primary source is present:
- "Confirmed": corroborated by an official/primary source (e.g. central bank, exchange filing, regulator, company statement) or >= 2 independent reputable outlets.
- "Developing": credible early or single-source news reporting where key facts are unfolding (not gossip).
- "Unverified rumor": single-source gossip, personal/scandal/health/family claim without official/primary corroboration, or speculative leak.

CRITICAL RULE: Any single-source gossip/personal/scandal/health/family story without official/primary confirmation MUST be labeled "Unverified rumor"."""


def rule_based_confidence(ctx: StoryContext) -> tuple[str, str]:
    """Deterministic fallback confidence labeling when AI budget is exhausted."""
    event_type = (ctx.story.event_type or "").lower()
    if ctx.story.source_count <= 1 and event_type in _GOSSIP_EVENT_TYPES and not ctx.has_official_source:
        return (
            "Unverified rumor",
            "Single-source personal/gossip report without official or multi-outlet corroboration.",
        )
    if ctx.has_official_source or (ctx.story.source_count >= 2 and ctx.max_credibility >= 0.75):
        return (
            "Confirmed",
            f"Corroborated across {ctx.story.source_count} source(s) (max credibility {ctx.max_credibility:.2f}).",
        )
    return (
        "Developing",
        f"Early report from {ctx.story.source_count} source(s) awaiting further corroboration.",
    )


async def verify_candidates(
    session_factory: async_sessionmaker[AsyncSession],
    llm_service: LLMService,
    contexts: list[StoryContext],
    *,
    batch_size: int = 20,
) -> int:
    """Assign confidence labels to candidates using MID tier, falling back cleanly on budget stop."""
    pending = [ctx for ctx in contexts if story_needs_ai_pass(ctx.story, ctx.story.confidence)]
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
                stage="verifier",
                system_prompt=VERIFIER_SYSTEM_PROMPT,
                items=chunk,
                item_schema=VerificationItem,
                batch_size=batch_size,
                tier=ModelTier.MID,
            )
            async with session_factory() as session:
                for res in results:
                    ctx = ctx_by_id.get(res.story_id)
                    db_story = await session.get(Story, res.story_id)
                    if ctx is None or db_story is None:
                        continue
                    confidence = res.confidence
                    reason = res.verification_reason
                    # Hard safety invariant: single-source gossip without official source must stay rumor
                    if (
                        ctx.story.source_count <= 1
                        and (ctx.story.event_type or "").lower() in _GOSSIP_EVENT_TYPES
                        and not ctx.has_official_source
                    ):
                        confidence = "Unverified rumor"
                    db_story.confidence = confidence
                    db_story.verification_reason = reason
                    ai_count += 1
                await session.commit()
        except BudgetExceededError as exc:
            logger.warning("Verifier budget exceeded (%s); applying rule-based fallback", exc)
            async with session_factory() as session:
                for sid in chunk_ids:
                    ctx = ctx_by_id[sid]
                    db_story = await session.get(Story, sid)
                    if db_story is None:
                        continue
                    conf, reason = rule_based_confidence(ctx)
                    db_story.confidence = conf
                    db_story.verification_reason = reason
                    db_story.ai_status = "unscored by AI"
                await session.commit()
            # Apply fallback to any remaining un-iterated chunks as well
            remaining_ids = [item["story_id"] for item in payload_items[start + batch_size :]]
            if remaining_ids:
                async with session_factory() as session:
                    for sid in remaining_ids:
                        ctx = ctx_by_id[sid]
                        db_story = await session.get(Story, sid)
                        if db_story is None:
                            continue
                        conf, reason = rule_based_confidence(ctx)
                        db_story.confidence = conf
                        db_story.verification_reason = reason
                        db_story.ai_status = "unscored by AI"
                    await session.commit()
            break

    return ai_count
