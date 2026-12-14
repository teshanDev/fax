"""Personal Life-Impact Scorer (MID tier by default, grounded in PROJECT_CONTEXT.md profile)."""

import json
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Story
from app.judge.schemas import LifeImpactItem, StoryContext, story_needs_ai_pass
from app.llm.base import ModelTier
from app.llm.exceptions import BudgetExceededError
from app.llm.service import LLMService

logger = logging.getLogger(__name__)

LIFE_IMPACT_SYSTEM_PROMPT = """You are scoring news stories by IMPACT ON ONE SPECIFIC PERSON'S LIFE:
Profile (from PROJECT_CONTEXT.md):
- Education & Location: 3rd-year BSc IT student at SLIIT (Malabe), AI specialization, living with parents in Pitawalgoda, Urugamuwa-Madayama, Sri Lanka.
- Work & Career: Freelance AI agent/automation developer; building a career in IT/AI.
- Assets & Money:
  * LKR 50,000 in CAL Fixed Income unit trust fund (directly affected by CBSL policy rates, T-bill/bond yields, inflation, LKR/USD).
  * 1g of 22kt gold (directly affected by XAU/USD and Sri Lankan gold price / LKR/USD).
- Cost of Living & Policy: Sri Lankan fuel, electricity, tax, internet/telecom costs, and local legal changes affecting students, freelancers, or investors.
- Freelancing & AI Ecosystem: AI model/API pricing, agent tools, Upwork/Fiverr/Stripe/Payoneer/Wise, FX/remittance rules, IT hiring.
- Low-weight topic: music/AI-music copyright (score <= 2 unless major precedent).

For each story, output:
- `story_id`
- `life_impact`: 0.0 to 10.0
- `why_it_affects_you`: concise one-line explanation ONLY if genuinely relevant (`life_impact >= 4.0`); otherwise return "" (empty string).
- `matched_profile_tags`: list of matched tags from ["cal_fixed_income", "cbsl_rates", "gold_22kt", "lkr_usd", "freelance_ai", "ai_tools", "sliit_education", "it_career", "cost_of_living", "telecom", "lk_law", "music_low_weight"]."""

_PROFILE_RULES: list[tuple[str, float, tuple[str, ...], str]] = [
    ("cbsl_rates", 8.5, ("cbsl", "policy rate", "monetary policy", "t-bill", "treasury bill", "bond yield", "cal fixed"), "Impacts CAL Fixed Income yields and Sri Lankan deposit/bond returns."),
    ("gold_22kt", 8.0, ("gold", "xau", "bullion", "22kt"), "Directly affects the LKR value of your 1g 22kt gold holding."),
    ("lkr_usd", 7.5, ("lkr", "rupee", "exchange rate", "remittance", "forex", "imf"), "Affects USD freelance earnings conversion, inflation, and gold price in LKR."),
    ("freelance_ai", 7.5, ("openai", "anthropic", "gemini", "ai agent", "llm", "token pricing", "upwork", "fiverr", "payoneer", "wise", "stripe"), "Directly affects your AI agent tooling costs or freelance payment channels."),
    ("cost_of_living", 7.0, ("electricity", "tariff", "pucsl", "ceb", "fuel", "petrol", "diesel", "vat", "inland revenue", "tax"), "Impacts household living costs or Sri Lankan freelancer/investor taxes."),
    ("sliit_education", 7.0, ("sliit", "university", "ugc", "higher education", "student"), "Directly relates to Sri Lankan university and IT degree policy."),
    ("telecom", 6.5, ("dialog", "slt", "trcsl", "internet", "broadband", "fiber", "telecom"), "Impacts internet/telecom costs and reliability for remote AI work."),
    ("it_career", 6.0, ("software engineer", "ai engineer", "tech layoff", "hiring", "developer job"), "Signals IT/AI hiring and career trajectory."),
    ("music_low_weight", 1.5, ("music copyright", "ai music", "songwriting", "beat production"), ""),
]


def rule_based_life_impact(ctx: StoryContext) -> LifeImpactItem:
    """Deterministic profile-based fallback when AI budget is exhausted."""
    haystack = " ".join(
        [ctx.story.representative_title]
        + [f"{a.title} {a.snippet}" for a in ctx.articles[:3]]
    ).lower()

    matched_tags: list[str] = []
    best_score = 1.0
    best_reason = ""
    for tag, score, keywords, reason in _PROFILE_RULES:
        if any(kw in haystack for kw in keywords):
            matched_tags.append(tag)
            if score > best_score:
                best_score = score
                best_reason = reason

    if not matched_tags and ctx.story.entity_importance >= 0.8:
        best_score = 4.5
        best_reason = "Involves a high-leverage watchlist entity with potential downstream impact."

    return LifeImpactItem(
        story_id=ctx.story.story_id,
        life_impact=round(best_score, 2),
        why_it_affects_you=best_reason if best_score >= 4.0 else "",
        matched_profile_tags=matched_tags,
    )


def _apply_life_impact(db_story: Story, item: LifeImpactItem, *, ai_scored: bool) -> None:
    score = float(item.life_impact)
    db_story.life_impact = score
    # Only persist "why this affects you" when genuinely relevant
    db_story.why_it_affects_you = item.why_it_affects_you.strip() if score >= 4.0 else ""
    db_story.matched_profile_tags_json = json.dumps(item.matched_profile_tags, ensure_ascii=False)
    if ai_scored and db_story.ai_status != "unscored by AI":
        db_story.ai_status = "scored"
    elif not ai_scored:
        db_story.ai_status = "unscored by AI"


async def score_life_impact(
    session_factory: async_sessionmaker[AsyncSession],
    llm_service: LLMService,
    contexts: list[StoryContext],
    *,
    batch_size: int = 10,
    tier: ModelTier = ModelTier.MID,
) -> int:
    """Score personal life impact (0-10) for candidates, falling back cleanly on budget limit."""
    pending = [
        ctx for ctx in contexts if story_needs_ai_pass(ctx.story, ctx.story.matched_profile_tags_json)
    ]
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
                stage="life_impact",
                system_prompt=LIFE_IMPACT_SYSTEM_PROMPT,
                items=chunk,
                item_schema=LifeImpactItem,
                batch_size=batch_size,
                tier=tier,
            )
            async with session_factory() as session:
                for res in results:
                    db_story = await session.get(Story, res.story_id)
                    if db_story is None:
                        continue
                    _apply_life_impact(db_story, res, ai_scored=True)
                    ai_count += 1
                await session.commit()
        except BudgetExceededError as exc:
            logger.warning("Life-Impact scorer budget exceeded (%s); using rule-based fallback", exc)
            remaining_ids = chunk_ids + [
                item["story_id"] for item in payload_items[start + batch_size :]
            ]
            async with session_factory() as session:
                for sid in remaining_ids:
                    db_story = await session.get(Story, sid)
                    if db_story is None:
                        continue
                    fallback = rule_based_life_impact(ctx_by_id[sid])
                    _apply_life_impact(db_story, fallback, ai_scored=False)
                await session.commit()
            break

    return ai_count
