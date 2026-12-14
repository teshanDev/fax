"""CLI entrypoint for running the understanding layer (`python -m app.understand --once`)."""

import argparse
import asyncio
import logging

from app.db.session import dispose_engine, get_session_factory
from app.llm.repository import LLMRepository
from app.llm.usage import format_usage_report
from app.understand.pipeline import run_understanding_pipeline


async def _run() -> int:
    try:
        report = await run_understanding_pipeline()
        usage_report = await LLMRepository(get_session_factory()).get_usage_report()
        print("Understanding Layer Summary")
        print(f"  Articles embedded    : {report.articles_embedded}")
        print(
            f"  Clustering           : clustered={report.clustering.articles_clustered}, "
            f"new_stories={report.clustering.new_stories}, "
            f"merged={report.clustering.merged_into_existing}"
        )
        print(f"  Stories classified   : {report.stories_classified}")
        print(
            f"  Candidate funnel     : evaluated={report.funnel.total_evaluated}, "
            f"selected={report.funnel.selected_count}, "
            f"dropped_window={report.funnel.dropped_outside_window}, "
            f"dropped_cutoff={report.funnel.dropped_below_cutoff}"
        )
        print("")
        print(format_usage_report(usage_report))
        return 0
    finally:
        await dispose_engine()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="FAX understanding layer CLI")
    parser.add_argument("--once", action="store_true", help="Run one understanding pass and exit.")
    parser.parse_args()
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
