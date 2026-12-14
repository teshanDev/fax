"""News & market data collector package."""

from app.collect.models import CollectedItem, SourceConfig, SourceRunResult
from app.collect.registry import load_sources
from app.collect.service import CollectorService, run_collection_once

__all__ = [
    "CollectedItem",
    "CollectorService",
    "SourceConfig",
    "SourceRunResult",
    "load_sources",
    "run_collection_once",
]
