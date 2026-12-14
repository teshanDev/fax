"""APScheduler 30-minute collector runner."""

import asyncio
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from app.collect.service import run_collection_once
from app.core.config import settings

logger = logging.getLogger(__name__)


async def run_scheduled_collector() -> None:
    """Start APScheduler to execute collection every COLLECT_INTERVAL_MINUTES (default 30)."""
    scheduler = AsyncIOScheduler()
    interval_minutes = settings.collect_interval_minutes

    async def _job() -> None:
        await run_collection_once(settings)

    scheduler.add_job(
        _job,
        trigger=IntervalTrigger(minutes=interval_minutes),
        id="fax_collector",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("APScheduler collector started (interval=%d minutes)", interval_minutes)

    await _job()
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        scheduler.shutdown(wait=False)
