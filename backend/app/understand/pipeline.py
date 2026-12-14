"""Orchestrates the full understanding layer: embed -> cluster -> classify -> watchlist/funnel."""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, settings as default_settings
from app.db.session import get_session_factory
from app.llm.service import LLMService, get_llm_service
from app.understand.classifier import classify_pending_stories
from app.understand.clusterer import ClusteringStats, cluster_articles
from app.understand.embeddings import embed_pending_articles
from app.understand.funnel import FunnelReport, select_candidates
from app.understand.watchlist import Watchlist


@dataclass(frozen=True, slots=True)
class UnderstandingReport:
    """End-to-end metrics from running the understanding pipeline."""

    articles_embedded: int
    clustering: ClusteringStats
    stories_classified: int
    funnel: FunnelReport


async def run_understanding_pipeline(
    *,
    settings: Settings | None = None,
    llm_service: LLMService | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> UnderstandingReport:
    """Run embeddings, clustering, CHEAP classification, and candidate funnel selection."""
    cfg = settings or default_settings
    sf = session_factory or get_session_factory()
    llm = llm_service or get_llm_service(cfg)
    watchlist = Watchlist.from_yaml(cfg.watchlist_file)

    embedded = await embed_pending_articles(sf, llm)
    clustering = await cluster_articles(
        sf,
        similarity_threshold=cfg.cluster_similarity_threshold,
        time_window_hours=cfg.cluster_time_window_hours,
    )
    classified = await classify_pending_stories(sf, llm, batch_size=20)
    funnel = await select_candidates(
        sf,
        watchlist,
        limit=cfg.candidate_funnel_limit,
        window_hours=cfg.candidate_window_hours,
    )

    return UnderstandingReport(
        articles_embedded=embedded,
        clustering=clustering,
        stories_classified=classified,
        funnel=funnel,
    )
