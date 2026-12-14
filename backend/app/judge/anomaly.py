"""Market anomaly detector: polls watchlist tickers via Finnhub free tier with rate limits."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import json
import logging

import httpx
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models import MarketAnomaly, Story
from app.judge.schemas import StoryContext
from app.llm.base import ModelTier
from app.llm.exceptions import BudgetExceededError
from app.llm.rate_limit import AsyncRateLimiter
from app.llm.service import LLMService
from app.understand.watchlist import Watchlist, WatchlistEntry

logger = logging.getLogger(__name__)


class MoveExplanation(BaseModel):
    """Structured explanation for an abnormal ticker move."""

    explanation: str


@dataclass(frozen=True, slots=True)
class DetectedAnomaly:
    """Abnormal price move detected for a watchlist ticker."""

    symbol: str
    entry_name: str
    price: float
    change_pct: float
    explanation: str
    boosted_story_ids: list[int]


async def _fetch_quote(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    symbol: str,
) -> tuple[float, float] | None:
    resp = await client.get(
        "https://finnhub.io/api/v1/quote",
        params={"symbol": symbol},
        headers={"X-Finnhub-Token": api_key},
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    if not isinstance(data, dict):
        return None
    price = float(data.get("c") or 0.0)
    change_pct = float(data.get("dp") or 0.0)
    if price <= 0.0:
        return None
    return price, change_pct


async def _fetch_company_headlines(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    symbol: str,
    now: datetime,
) -> list[str]:
    to_date = now.date().isoformat()
    from_date = (now - timedelta(days=2)).date().isoformat()
    resp = await client.get(
        "https://finnhub.io/api/v1/company-news",
        params={"symbol": symbol, "from": from_date, "to": to_date},
        headers={"X-Finnhub-Token": api_key},
    )
    if resp.status_code != 200:
        return []
    rows = resp.json()
    if not isinstance(rows, list):
        return []
    return [
        f"{row.get('headline', '')}: {row.get('summary', '')}".strip(": ")
        for row in rows[:5]
        if isinstance(row, dict) and row.get("headline")
    ]


def _story_matches_entry(ctx: StoryContext, entry: WatchlistEntry) -> bool:
    parts = [ctx.story.representative_title] + [a.title for a in ctx.articles[:3]]
    if ctx.story.entities_json:
        parts.append(ctx.story.entities_json)
    haystack = " ".join(parts).lower()
    terms = [entry.name, *entry.aliases]
    if entry.finnhub_ticker:
        terms.append(entry.finnhub_ticker)
    return any(term.lower() in haystack for term in terms if term.strip())


async def detect_market_anomalies(
    session_factory: async_sessionmaker[AsyncSession],
    llm_service: LLMService,
    watchlist: Watchlist,
    contexts: list[StoryContext],
    *,
    settings: Settings,
    anomaly_boost_points: float = 1.5,
    http_client: httpx.AsyncClient | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
) -> list[DetectedAnomaly]:
    """Poll only watchlist tickers on Finnhub, boost matching stories, and explain moves."""
    api_key = settings.finnhub_api_key.get_secret_value()
    ticker_entries = [e for e in watchlist.entries if e.finnhub_ticker]
    if not api_key or not ticker_entries:
        if not api_key:
            logger.info("Market anomaly check skipped: FINNHUB_API_KEY not configured")
        return []

    limiter = rate_limiter or AsyncRateLimiter(requests_per_minute=settings.finnhub_rate_limit_rpm)
    now = datetime.now(UTC)
    detected: list[DetectedAnomaly] = []

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=10.0)
    try:
        for entry in ticker_entries:
            symbol = entry.finnhub_ticker or ""
            await limiter.acquire()
            quote = await _fetch_quote(client, api_key=api_key, symbol=symbol)
            if quote is None:
                continue
            price, change_pct = quote
            if abs(change_pct) < settings.finnhub_anomaly_pct:
                continue

            await limiter.acquire()
            company_news = await _fetch_company_headlines(
                client,
                api_key=api_key,
                symbol=symbol,
                now=now,
            )
            matching_contexts = [ctx for ctx in contexts if _story_matches_entry(ctx, entry)]
            story_headlines = [ctx.story.representative_title for ctx in matching_contexts[:5]]
            evidence = company_news + story_headlines

            explanation = (
                f"{symbol} moved {change_pct:+.2f}% (price {price:.2f}). "
                + (evidence[0] if evidence else "No matching news headlines found.")
            )
            if evidence:
                try:
                    llm_res = await llm_service.generate_structured(
                        stage="anomaly_lookup",
                        system_prompt=(
                            "Answer in 1-2 concise sentences: what explains this abnormal stock move? "
                            "Cite only the provided headlines/snippets."
                        ),
                        user_input=json.dumps(
                            {
                                "symbol": symbol,
                                "company": entry.name,
                                "change_pct": round(change_pct, 2),
                                "price": price,
                                "headlines": evidence[:8],
                            },
                            ensure_ascii=False,
                        ),
                        schema_model=MoveExplanation,
                        tier=ModelTier.MID,
                    )
                    explanation = llm_res.data.explanation.strip() or explanation
                except BudgetExceededError:
                    logger.warning("Budget exceeded during anomaly lookup for %s; using headline fallback", symbol)

            boosted_ids: list[int] = []
            async with session_factory() as session:
                session.add(
                    MarketAnomaly(
                        symbol=symbol,
                        price=price,
                        change_pct=change_pct,
                        explanation=explanation,
                        detected_at=now,
                    )
                )
                for ctx in matching_contexts:
                    db_story = await session.get(Story, ctx.story.story_id)
                    if db_story is not None:
                        db_story.anomaly_boost = max(db_story.anomaly_boost, anomaly_boost_points)
                        db_story.anomaly_note = f"{symbol} {change_pct:+.2f}%: {explanation}"
                        boosted_ids.append(db_story.story_id)
                await session.commit()

            detected.append(
                DetectedAnomaly(
                    symbol=symbol,
                    entry_name=entry.name,
                    price=price,
                    change_pct=change_pct,
                    explanation=explanation,
                    boosted_story_ids=boosted_ids,
                )
            )
    finally:
        if owns_client:
            await client.aclose()

    logger.info("Market anomaly check complete: detected=%d", len(detected))
    return detected
