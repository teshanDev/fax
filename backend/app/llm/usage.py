"""CLI for printing today's and this month's LLM spend by pipeline stage."""

import asyncio

from app.core.config import settings
from app.db.session import dispose_engine, get_session_factory
from app.llm.repository import LLMRepository, UsageReport


def format_usage_report(report: UsageReport) -> str:
    """Format spend totals and per-stage breakdown as a readable text table."""
    lines = [
        "FAX LLM Usage Summary (UTC)",
        f"  Today's Spend : ${report.today_total_usd:.6f} / ${settings.daily_budget_usd:.2f} daily cap",
        f"  Month Spend   : ${report.month_total_usd:.6f} / ${settings.monthly_budget_usd:.2f} monthly cap",
        "",
    ]

    if not report.stages:
        lines.append("No LLM usage recorded this month.")
        return "\n".join(lines)

    header = (
        f"{'Stage':<20} {'Today $':>12} {'Month $':>12} "
        f"{'Calls':>7} {'Hits':>7} {'Prompt Tok':>12} {'Compl Tok':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for row in report.stages:
        lines.append(
            f"{row.stage:<20} "
            f"{row.today_cost_usd:>12.6f} "
            f"{row.month_cost_usd:>12.6f} "
            f"{row.month_calls:>7d} "
            f"{row.month_cache_hits:>7d} "
            f"{row.month_prompt_tokens:>12d} "
            f"{row.month_completion_tokens:>12d}"
        )

    return "\n".join(lines)


async def _main() -> None:
    repo = LLMRepository(get_session_factory())
    try:
        report = await repo.get_usage_report()
        print(format_usage_report(report))
    finally:
        await dispose_engine()


if __name__ == "__main__":
    asyncio.run(_main())
