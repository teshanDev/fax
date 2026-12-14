"""Orchestrates the Judgment Layer pipeline end-to-end."""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, settings as default_settings
from app.db.session import get_session_factory
from app.judge.anomaly import DetectedAnomaly, detect_market_anomalies
from app.judge.impact_analyst import analyze_market_impact
from app.judge.life_impact import score_life_impact
from app.judge.ranker import RankingConfig, RankingSummary, rank_and_select_feed
from app.judge.schemas import load_candidate_contexts
from app.judge.verifier import verify_candidates
from app.llm.base import ModelTier
from app.llm.service import LLMService, get_llm_service
from app.understand.watchlist import Watchlist


@dataclass(frozen=True, slots=True)
class JudgmentReport:
    """Summary of a full judgment run across all candidate stories."""

    candidates_loaded: int
    anomalies_detected: list[DetectedAnomaly]
    verified_by_ai: int
    impact_analyzed_by_ai: int
    life_scored_by_ai: int
    ranking: RankingSummary


async def run_judgment_pipeline(
    *,
    settings: Settings | None = None,
    llm_service: LLMService | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    life_impact_tier: ModelTier = ModelTier.MID,
) -> JudgmentReport:
    """Run anomaly check, verifier, impact analyst, life-impact scorer, and top-40 ranker."""
    cfg = settings or default_settings
    sf = session_factory or get_session_factory()
    llm = llm_service or get_llm_service(cfg)
    watchlist = Watchlist.from_yaml(cfg.watchlist_file)
    ranking_cfg = RankingConfig.from_yaml(cfg.ranking_file)

    contexts = await load_candidate_contexts(sf)
    anomalies = await detect_market_anomalies(
        sf,
        llm,
        watchlist,
        contexts,
        settings=cfg,
        anomaly_boost_points=ranking_cfg.anomaly_boost_points,
    )
    verified_ai = await verify_candidates(sf, llm, contexts, batch_size=20)
    impact_ai = await analyze_market_impact(sf, llm, contexts, batch_size=10)
    life_ai = await score_life_impact(sf, llm, contexts, batch_size=10, tier=life_impact_tier)
    ranking = await rank_and_select_feed(sf, ranking_cfg)

    return JudgmentReport(
        candidates_loaded=len(contexts),
        anomalies_detected=anomalies,
        verified_by_ai=verified_ai,
        impact_analyzed_by_ai=impact_ai,
        life_scored_by_ai=life_ai,
        ranking=ranking,
    )
