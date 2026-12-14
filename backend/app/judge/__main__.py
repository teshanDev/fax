"""CLI entrypoint (`python -m app.judge --once`) printing the ranked 40 stories and stage spend."""

import argparse
import asyncio
import logging

from sqlalchemy import select

from app.db.models import Story
from app.db.session import dispose_engine, get_session_factory
from app.judge.pipeline import run_judgment_pipeline
from app.judge.schemas import CANONICAL_FIELDS
from app.llm.repository import LLMRepository
from app.llm.usage import format_usage_report


async def _format_ranked_40() -> str:
    sf = get_session_factory()
    async with sf() as session:
        stories = (
            await session.execute(
                select(Story)
                .where(Story.selected_for_feed.is_(True))
                .order_by(Story.field.asc(), Story.daily_rank.asc())
            )
        ).scalars().all()

    by_field: dict[str, list[Story]] = {f: [] for f in CANONICAL_FIELDS}
    for s in stories:
        if s.field in by_field:
            by_field[s.field].append(s)

    lines: list[str] = ["FAX Daily Top 40 Ranked Feed", "=" * 80]
    for field_name in CANONICAL_FIELDS:
        items = by_field[field_name]
        lines.append(f"\n[{field_name}] ({len(items)} stories)")
        for s in items:
            why = f" | Why: {s.why_it_affects_you}" if s.why_it_affects_you else ""
            lines.append(
                f"  #{s.daily_rank or '?':>2} score={s.final_score:5.2f} "
                f"(life={s.life_impact:4.1f}, mkt={s.market_impact:4.1f}, "
                f"conf={s.confidence or 'N/A'}, ai={s.ai_status}) "
                f"{s.representative_title}{why}"
            )
    return "\n".join(lines)


async def _run() -> int:
    try:
        report = await run_judgment_pipeline()
        feed_text = await _format_ranked_40()
        usage_report = await LLMRepository(get_session_factory()).get_usage_report()
        print(feed_text)
        print("")
        print(
            f"Judgment Summary: candidates={report.candidates_loaded}, "
            f"selected={report.ranking.total_selected}, "
            f"anomalies={len(report.anomalies_detected)}, "
            f"ai_verified={report.verified_by_ai}, "
            f"ai_impact={report.impact_analyzed_by_ai}, "
            f"ai_life={report.life_scored_by_ai}"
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
    parser = argparse.ArgumentParser(description="FAX judgment & ranking CLI")
    parser.add_argument("--once", action="store_true", help="Run judgment and print top 40.")
    parser.parse_args()
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
