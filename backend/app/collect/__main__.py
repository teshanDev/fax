"""CLI entrypoint: `python -m app.collect --once` or scheduled mode."""

import argparse
import asyncio
import logging

from app.collect.models import SourceRunResult
from app.collect.scheduler import run_scheduled_collector
from app.collect.service import run_collection_once
from app.db.session import dispose_engine


def format_collection_summary(results: list[SourceRunResult]) -> str:
    """Format per-source collection counts and failures as a readable report."""
    header = f"{'Source':<28} {'Type':<7} {'Status':<7} {'Fetched':>8} {'Inserted':>9} {'Skipped':>8}  Error"
    lines = [header, "-" * len(header)]
    for res in results:
        err = res.error or ""
        lines.append(
            f"{res.source_name:<28} "
            f"{res.source_type:<7} "
            f"{res.status:<7} "
            f"{res.fetched_count:>8d} "
            f"{res.inserted_count:>9d} "
            f"{res.skipped_duplicate_count:>8d}  "
            f"{err}"
        )

    ok_count = sum(1 for r in results if r.status == "ok")
    fail_count = sum(1 for r in results if r.status == "error")
    total_fetched = sum(r.fetched_count for r in results)
    total_inserted = sum(r.inserted_count for r in results)
    lines.append("")
    lines.append(
        f"Summary: {ok_count} succeeded, {fail_count} failed, "
        f"{total_fetched} fetched, {total_inserted} inserted."
    )
    return "\n".join(lines)


async def _run(once: bool) -> int:
    try:
        if once:
            results = await run_collection_once()
            print(format_collection_summary(results))
            return 0
        await run_scheduled_collector()
        return 0
    finally:
        await dispose_engine()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="FAX news collector CLI")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single collection cycle across all sources and exit.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(once=args.once)))


if __name__ == "__main__":
    main()
