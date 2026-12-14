"""Collector orchestration: source syncing, per-source isolation, dedupe, and persistence."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
import logging

import requests
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.collect.api_sources import API_ADAPTERS
from app.collect.base import BaseSource, create_http_session
from app.collect.models import CollectedItem, SourceConfig, SourceRunResult
from app.collect.registry import load_sources
from app.collect.rss_source import RSSSource
from app.collect.scrapers import SCRAPER_ADAPTERS
from app.core.config import Settings, settings as default_settings
from app.db.models import Article, Source
from app.db.session import get_session_factory

logger = logging.getLogger(__name__)


def build_source_adapter(
    config: SourceConfig,
    *,
    session: requests.Session | None = None,
    timeout_seconds: float = 15.0,
) -> BaseSource:
    """Instantiate the appropriate RSS, API, or scraper adapter for a SourceConfig."""
    if config.type == "rss":
        return RSSSource(config, session=session, timeout_seconds=timeout_seconds)

    adapter_key = (config.adapter or config.name.lower().replace(" ", "_")).lower()
    if config.type == "api":
        cls = API_ADAPTERS.get(adapter_key)
        if cls is None:
            raise ValueError(f"No API adapter registered for '{config.name}' (key='{adapter_key}')")
        return cls(config, session=session, timeout_seconds=timeout_seconds)

    if config.type == "scrape":
        cls = SCRAPER_ADAPTERS.get(adapter_key)
        if cls is None:
            raise ValueError(f"No scraper registered for '{config.name}' (key='{adapter_key}')")
        return cls(config, session=session, timeout_seconds=timeout_seconds)

    raise ValueError(f"Unsupported source type: {config.type}")


class CollectorService:
    """Runs collection across all registered sources with per-source error isolation."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        adapter_factory: Callable[[SourceConfig], BaseSource] | None = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._adapter_factory = adapter_factory

    async def _sync_sources(self, configs: list[SourceConfig]) -> dict[str, int]:
        """Upsert configured sources into the `sources` table and return {name: id}."""
        async with self._session_factory() as session:
            existing_res = await session.execute(select(Source))
            existing_by_name = {src.name: src for src in existing_res.scalars().all()}

            for cfg in configs:
                src = existing_by_name.get(cfg.name)
                if src is None:
                    src = Source(
                        name=cfg.name,
                        type=cfg.type,
                        url=cfg.url,
                        field_hint=cfg.field_hint,
                        credibility=cfg.credibility,
                        enabled=cfg.enabled,
                    )
                    session.add(src)
                    existing_by_name[cfg.name] = src
                else:
                    src.type = cfg.type
                    src.url = cfg.url
                    src.field_hint = cfg.field_hint
                    src.credibility = cfg.credibility
                    src.enabled = cfg.enabled

            await session.commit()
            for src in existing_by_name.values():
                await session.refresh(src)
            return {name: src.id for name, src in existing_by_name.items()}

    async def _load_existing_keys(self) -> tuple[set[str], set[str]]:
        async with self._session_factory() as session:
            res = await session.execute(select(Article.url, Article.raw_hash))
            urls: set[str] = set()
            hashes: set[str] = set()
            for url, raw_hash in res.all():
                urls.add(url)
                hashes.add(raw_hash)
            return urls, hashes

    async def _record_source_status(
        self,
        *,
        source_id: int,
        status: str,
        error: str | None,
    ) -> None:
        async with self._session_factory() as session:
            src = await session.get(Source, source_id)
            if src is not None:
                src.last_fetched_at = datetime.now(UTC)
                src.last_status = status
                src.last_error = error[:1000] if error else None
                await session.commit()

    async def _insert_articles(
        self,
        *,
        source_id: int,
        field_hint: str,
        items: list[CollectedItem],
        known_urls: set[str],
        known_hashes: set[str],
    ) -> tuple[int, int]:
        """Dedupe by URL and raw_hash, insert new articles, and return (inserted, skipped)."""
        new_rows: list[dict] = []
        skipped = 0
        now = datetime.now(UTC)

        for item in items:
            if item.url in known_urls or item.raw_hash in known_hashes:
                skipped += 1
                continue
            known_urls.add(item.url)
            known_hashes.add(item.raw_hash)
            new_rows.append(
                {
                    "source_id": source_id,
                    "url": item.url,
                    "title": item.title,
                    "snippet": item.snippet,
                    "published_at": item.published_at,
                    "fetched_at": now,
                    "field_hint": field_hint,
                    "raw_hash": item.raw_hash,
                }
            )

        if not new_rows:
            return 0, skipped

        async with self._session_factory() as session:
            bind = session.get_bind()
            if bind is not None and bind.dialect.name == "postgresql":
                stmt = pg_insert(Article).values(new_rows).on_conflict_do_nothing()
                await session.execute(stmt)
            else:
                for row in new_rows:
                    session.add(Article(**row))
            await session.commit()

        return len(new_rows), skipped

    async def collect_once(
        self,
        configs: list[SourceConfig] | None = None,
    ) -> list[SourceRunResult]:
        """Fetch all enabled sources independently; fail per-source, never globally."""
        source_configs = (
            configs if configs is not None else load_sources(self._settings.sources_file)
        )
        source_ids = await self._sync_sources(source_configs)
        known_urls, known_hashes = await self._load_existing_keys()

        results: list[SourceRunResult] = []
        http_session = create_http_session()
        try:
            for cfg in source_configs:
                if not cfg.enabled:
                    continue
                source_id = source_ids[cfg.name]
                try:
                    adapter = (
                        self._adapter_factory(cfg)
                        if self._adapter_factory is not None
                        else build_source_adapter(
                            cfg,
                            session=http_session,
                            timeout_seconds=self._settings.collect_timeout_seconds,
                        )
                    )
                    # Snapshot of known URLs so adapters skip unchanged items without extra fetches
                    snapshot_urls = set(known_urls)
                    items = await asyncio.to_thread(adapter.fetch, existing_urls=snapshot_urls)
                    inserted, skipped = await self._insert_articles(
                        source_id=source_id,
                        field_hint=cfg.field_hint,
                        items=items,
                        known_urls=known_urls,
                        known_hashes=known_hashes,
                    )
                    await self._record_source_status(source_id=source_id, status="ok", error=None)
                    res = SourceRunResult(
                        source_name=cfg.name,
                        source_type=cfg.type,
                        status="ok",
                        fetched_count=len(items),
                        inserted_count=inserted,
                        skipped_duplicate_count=skipped,
                    )
                    logger.info(
                        "Collector [%s] OK: fetched=%d inserted=%d skipped=%d",
                        cfg.name,
                        res.fetched_count,
                        res.inserted_count,
                        res.skipped_duplicate_count,
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    await self._record_source_status(
                        source_id=source_id,
                        status="error",
                        error=err_msg,
                    )
                    res = SourceRunResult(
                        source_name=cfg.name,
                        source_type=cfg.type,
                        status="error",
                        error=err_msg,
                    )
                    logger.warning("Collector [%s] FAILED: %s", cfg.name, err_msg)

                results.append(res)
        finally:
            http_session.close()

        ok_count = sum(1 for r in results if r.status == "ok")
        err_count = sum(1 for r in results if r.status == "error")
        total_inserted = sum(r.inserted_count for r in results)
        logger.info(
            "Collection run complete: sources_ok=%d sources_failed=%d total_inserted=%d",
            ok_count,
            err_count,
            total_inserted,
        )
        return results


async def run_collection_once(settings: Settings | None = None) -> list[SourceRunResult]:
    """Convenience helper to run a single collection cycle with default DB session."""
    cfg = settings or default_settings
    service = CollectorService(settings=cfg, session_factory=get_session_factory())
    return await service.collect_once()
