"""End-to-end CLI (`python -m app.run_all`) running collect -> understand -> judge on real data."""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass, field

from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.collect.models import SourceRunResult
from app.collect.registry import load_sources
from app.collect.service import CollectorService
from app.core.config import Settings
from app.core.config import settings as default_settings
from app.db.models import LLMUsage, Story
from app.db.session import dispose_engine, get_session_factory
from app.judge.pipeline import JudgmentReport, run_judgment_pipeline
from app.judge.schemas import CANONICAL_FIELDS, FIELD_HINT_MAP
from app.llm.repository import LLMRepository, UsageReport
from app.llm.service import LLMService, get_llm_service
from app.understand.pipeline import UnderstandingReport, run_understanding_pipeline


@dataclass(frozen=True, slots=True)
class RunStageCost:
    """LLM cost and cache stats recorded during this run for one stage."""

    stage: str
    cost_usd: float
    calls: int
    cache_hits: int
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class RunCostSummary:
    """Real LLM spend and cache hits for this run plus cumulative budget totals."""

    run_cost_usd: float
    run_calls: int
    run_cache_hits: int
    run_prompt_tokens: int
    run_completion_tokens: int
    stages: list[RunStageCost]
    today_total_usd: float
    month_total_usd: float
    daily_budget_usd: float
    monthly_budget_usd: float


@dataclass(frozen=True, slots=True)
class CollectStageSummary:
    """Aggregated metrics for the collect stage."""

    sources_total: int
    sources_ok: int
    sources_failed: int
    fetched: int
    inserted: int
    skipped_duplicates: int
    fetched_by_field: dict[str, int]
    inserted_by_field: dict[str, int]
    results: list[SourceRunResult]


@dataclass(frozen=True, slots=True)
class RunAllReport:
    """Full execution report across collect, understand, judge, errors, and LLM cost."""

    collect: CollectStageSummary | None = None
    understand: UnderstandingReport | None = None
    understand_candidates_by_field: dict[str, int] = field(default_factory=dict)
    judge: JudgmentReport | None = None
    unscored_by_ai_count: int = 0
    errors: list[str] = field(default_factory=list)
    cost: RunCostSummary | None = None
    stopped_stage: str | None = None
    stop_reason: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.stopped_stage is None and self.stop_reason is None


def _empty_field_counts() -> dict[str, int]:
    return {f: 0 for f in CANONICAL_FIELDS}


def _summarize_collect(
    results: list[SourceRunResult],
    source_field_hints: dict[str, str],
) -> tuple[CollectStageSummary, list[str]]:
    fetched_by_field = _empty_field_counts()
    inserted_by_field = _empty_field_counts()
    errors: list[str] = []

    for res in results:
        raw_hint = source_field_hints.get(res.source_name, "")
        canonical = FIELD_HINT_MAP.get(raw_hint, raw_hint or "other")
        if canonical not in fetched_by_field:
            fetched_by_field[canonical] = 0
            inserted_by_field[canonical] = 0
        fetched_by_field[canonical] += res.fetched_count
        inserted_by_field[canonical] += res.inserted_count
        if res.status == "error":
            errors.append(f"[collect] {res.source_name}: {res.error or 'unknown error'}")

    summary = CollectStageSummary(
        sources_total=len(results),
        sources_ok=sum(1 for r in results if r.status == "ok"),
        sources_failed=sum(1 for r in results if r.status == "error"),
        fetched=sum(r.fetched_count for r in results),
        inserted=sum(r.inserted_count for r in results),
        skipped_duplicates=sum(r.skipped_duplicate_count for r in results),
        fetched_by_field=fetched_by_field,
        inserted_by_field=inserted_by_field,
        results=results,
    )
    return summary, errors


async def _count_candidate_stories_by_field(
    session_factory: async_sessionmaker[AsyncSession],
) -> dict[str, int]:
    counts = _empty_field_counts()
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(Story.field, func.count(Story.story_id))
                .where(Story.is_candidate.is_(True))
                .group_by(Story.field)
            )
        ).all()
    for field_name, cnt in rows:
        key = str(field_name) if field_name else "unclassified"
        counts[key] = counts.get(key, 0) + int(cnt or 0)
    return counts


async def _count_unscored_candidates(
    session_factory: async_sessionmaker[AsyncSession],
) -> int:
    async with session_factory() as session:
        val = (
            await session.execute(
                select(func.count(Story.story_id)).where(
                    Story.is_candidate.is_(True),
                    Story.ai_status == "unscored by AI",
                )
            )
        ).scalar_one()
    return int(val or 0)


async def _get_max_usage_id(session_factory: async_sessionmaker[AsyncSession]) -> int:
    try:
        async with session_factory() as session:
            val = (await session.execute(select(func.coalesce(func.max(LLMUsage.id), 0)))).scalar_one()
            return int(val or 0)
    except Exception:  # noqa: BLE001 - baseline query may fail if DB/tables are unready
        return 0


async def _collect_run_cost(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    baseline_usage_id: int,
    cfg: Settings,
) -> RunCostSummary:
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(
                    LLMUsage.stage,
                    func.coalesce(func.sum(LLMUsage.estimated_cost_usd), 0.0),
                    func.count(LLMUsage.id),
                    func.coalesce(func.sum(case((LLMUsage.cache_hit.is_(True), 1), else_=0)), 0),
                    func.coalesce(func.sum(LLMUsage.prompt_tokens), 0),
                    func.coalesce(func.sum(LLMUsage.completion_tokens), 0),
                )
                .where(LLMUsage.id > baseline_usage_id)
                .group_by(LLMUsage.stage)
                .order_by(LLMUsage.stage.asc())
            )
        ).all()

    stages = [
        RunStageCost(
            stage=str(row[0]),
            cost_usd=float(row[1] or 0.0),
            calls=int(row[2] or 0),
            cache_hits=int(row[3] or 0),
            prompt_tokens=int(row[4] or 0),
            completion_tokens=int(row[5] or 0),
        )
        for row in rows
    ]

    usage_report: UsageReport = await LLMRepository(session_factory).get_usage_report()
    return RunCostSummary(
        run_cost_usd=round(sum(s.cost_usd for s in stages), 8),
        run_calls=sum(s.calls for s in stages),
        run_cache_hits=sum(s.cache_hits for s in stages),
        run_prompt_tokens=sum(s.prompt_tokens for s in stages),
        run_completion_tokens=sum(s.completion_tokens for s in stages),
        stages=stages,
        today_total_usd=usage_report.today_total_usd,
        month_total_usd=usage_report.month_total_usd,
        daily_budget_usd=cfg.daily_budget_usd,
        monthly_budget_usd=cfg.monthly_budget_usd,
    )


async def _safe_collect_run_cost(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    baseline_usage_id: int,
    cfg: Settings,
) -> RunCostSummary | None:
    try:
        return await _collect_run_cost(
            session_factory,
            baseline_usage_id=baseline_usage_id,
            cfg=cfg,
        )
    except Exception:  # noqa: BLE001 - cost summary must not mask primary stop reason
        return None


async def run_all_pipeline(
    *,
    settings: Settings | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    llm_service: LLMService | None = None,
    collector_service: CollectorService | None = None,
) -> RunAllReport:
    """Execute collect -> understand -> judge, stopping cleanly on failure or zero items."""
    cfg = settings or default_settings
    sf = session_factory or get_session_factory()
    baseline_usage_id = await _get_max_usage_id(sf)
    errors: list[str] = []

    # Load source field hints for per-field collection reporting
    source_field_hints: dict[str, str] = {}
    try:
        for src_cfg in load_sources(cfg.sources_file):
            source_field_hints[src_cfg.name] = src_cfg.field_hint
    except Exception as exc:  # noqa: BLE001 - isolate stage failure and stop cleanly
        errors.append(f"[collect] Failed to load sources registry: {type(exc).__name__}: {exc}")
        return RunAllReport(
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="collect",
            stop_reason=f"Collection aborted: unable to load {cfg.sources_file} ({exc}).",
        )

    # 1. Collect
    collector = collector_service or CollectorService(settings=cfg, session_factory=sf)
    try:
        collect_results = await collector.collect_once()
    except Exception as exc:  # noqa: BLE001 - isolate stage failure and stop cleanly
        errors.append(f"[collect] Stage crashed: {type(exc).__name__}: {exc}")
        return RunAllReport(
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="collect",
            stop_reason=f"Stage 'collect' failed: {type(exc).__name__}: {exc}",
        )

    collect_summary, collect_errors = _summarize_collect(collect_results, source_field_hints)
    errors.extend(collect_errors)

    if collect_summary.sources_total == 0:
        return RunAllReport(
            collect=collect_summary,
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="collect",
            stop_reason="Stage 'collect' executed 0 enabled sources.",
        )

    if collect_summary.sources_ok == 0:
        return RunAllReport(
            collect=collect_summary,
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="collect",
            stop_reason=(
                f"Stage 'collect' failed: all {collect_summary.sources_total} source(s) errored."
            ),
        )

    if collect_summary.fetched == 0:
        return RunAllReport(
            collect=collect_summary,
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="collect",
            stop_reason="Stage 'collect' returned 0 items across all reachable sources.",
        )

    # 2. Understand (uses cache + enforces daily/monthly budget caps)
    llm = llm_service or get_llm_service(cfg)
    try:
        understand_report = await run_understanding_pipeline(
            settings=cfg,
            llm_service=llm,
            session_factory=sf,
        )
    except Exception as exc:  # noqa: BLE001 - isolate stage failure and stop cleanly
        errors.append(f"[understand] Stage failed: {type(exc).__name__}: {exc}")
        return RunAllReport(
            collect=collect_summary,
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="understand",
            stop_reason=f"Stage 'understand' failed: {type(exc).__name__}: {exc}",
        )

    candidates_by_field = await _count_candidate_stories_by_field(sf)
    if understand_report.funnel.selected_count == 0:
        return RunAllReport(
            collect=collect_summary,
            understand=understand_report,
            understand_candidates_by_field=candidates_by_field,
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="understand",
            stop_reason=(
                "Stage 'understand' returned 0 candidate stories for judgment "
                f"(evaluated={understand_report.funnel.total_evaluated}, "
                f"dropped_window={understand_report.funnel.dropped_outside_window}, "
                f"dropped_cutoff={understand_report.funnel.dropped_below_cutoff})."
            ),
        )

    # 3. Judge (uses cache + enforces daily/monthly budget caps)
    try:
        judge_report = await run_judgment_pipeline(
            settings=cfg,
            llm_service=llm,
            session_factory=sf,
        )
    except Exception as exc:  # noqa: BLE001 - isolate stage failure and stop cleanly
        errors.append(f"[judge] Stage failed: {type(exc).__name__}: {exc}")
        return RunAllReport(
            collect=collect_summary,
            understand=understand_report,
            understand_candidates_by_field=candidates_by_field,
            errors=errors,
            cost=await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg),
            stopped_stage="judge",
            stop_reason=f"Stage 'judge' failed: {type(exc).__name__}: {exc}",
        )

    unscored_count = await _count_unscored_candidates(sf)
    if unscored_count > 0:
        errors.append(
            f"[judge] Budget cap reached during judgment: {unscored_count} candidate story/stories "
            "marked 'unscored by AI' via rule-based fallback."
        )

    cost_summary = await _safe_collect_run_cost(sf, baseline_usage_id=baseline_usage_id, cfg=cfg)
    if judge_report.candidates_loaded == 0 or judge_report.ranking.total_selected == 0:
        return RunAllReport(
            collect=collect_summary,
            understand=understand_report,
            understand_candidates_by_field=candidates_by_field,
            judge=judge_report,
            unscored_by_ai_count=unscored_count,
            errors=errors,
            cost=cost_summary,
            stopped_stage="judge",
            stop_reason=(
                "Stage 'judge' selected 0 stories "
                f"(candidates_loaded={judge_report.candidates_loaded}, "
                f"total_selected={judge_report.ranking.total_selected})."
            ),
        )

    return RunAllReport(
        collect=collect_summary,
        understand=understand_report,
        understand_candidates_by_field=candidates_by_field,
        judge=judge_report,
        unscored_by_ai_count=unscored_count,
        errors=errors,
        cost=cost_summary,
    )


def _format_field_counts(counts: dict[str, int]) -> str:
    ordered_keys = list(CANONICAL_FIELDS) + [k for k in counts if k not in CANONICAL_FIELDS]
    return ", ".join(f"{k}={counts.get(k, 0)}" for k in ordered_keys)


def format_run_all_report(report: RunAllReport) -> str:
    """Format item counts per stage and per field, errors, real LLM cost, and stop reason."""
    lines: list[str] = ["FAX End-to-End Pipeline Run", "=" * 72]

    if report.collect is not None:
        c = report.collect
        lines.append("1. Collect")
        lines.append(
            f"   Sources   : {c.sources_ok}/{c.sources_total} ok ({c.sources_failed} failed)"
        )
        lines.append(
            f"   Items     : fetched={c.fetched}, inserted={c.inserted}, "
            f"skipped_duplicates={c.skipped_duplicates}"
        )
        lines.append(f"   Fetched/field  : {_format_field_counts(c.fetched_by_field)}")
        lines.append(f"   Inserted/field : {_format_field_counts(c.inserted_by_field)}")
    else:
        lines.append("1. Collect: did not complete")

    if report.understand is not None:
        u = report.understand
        lines.append("")
        lines.append("2. Understand")
        lines.append(f"   Embedded         : {u.articles_embedded} article(s)")
        lines.append(
            f"   Clustering       : clustered={u.clustering.articles_clustered}, "
            f"new_stories={u.clustering.new_stories}, merged={u.clustering.merged_into_existing}"
        )
        lines.append(f"   Classified       : {u.stories_classified} stor(y/ies)")
        lines.append(
            f"   Candidate funnel : evaluated={u.funnel.total_evaluated}, "
            f"selected={u.funnel.selected_count}, "
            f"dropped_window={u.funnel.dropped_outside_window}, "
            f"dropped_cutoff={u.funnel.dropped_below_cutoff}"
        )
        lines.append(
            f"   Candidates/field : {_format_field_counts(report.understand_candidates_by_field)}"
        )

    if report.judge is not None:
        j = report.judge
        lines.append("")
        lines.append("3. Judge")
        lines.append(
            f"   Candidates       : loaded={j.candidates_loaded}, "
            f"anomalies={len(j.anomalies_detected)}"
        )
        lines.append(
            f"   AI scored        : verified={j.verified_by_ai}, "
            f"impact={j.impact_analyzed_by_ai}, life={j.life_scored_by_ai}, "
            f"unscored_fallback={report.unscored_by_ai_count}"
        )
        lines.append(f"   Feed selected    : {j.ranking.total_selected} total")
        lines.append(
            f"   Selected/field   : {_format_field_counts(j.ranking.selected_by_field)}"
        )

    lines.append("")
    lines.append("Errors / Warnings")
    if report.errors:
        for err in report.errors:
            lines.append(f"   - {err}")
    else:
        lines.append("   None")

    lines.append("")
    lines.append("Real LLM Cost & Cache")
    if report.cost is not None:
        cost = report.cost
        lines.append(
            f"   This run total   : ${cost.run_cost_usd:.6f} "
            f"(calls={cost.run_calls}, cache_hits={cost.run_cache_hits}, "
            f"prompt_tok={cost.run_prompt_tokens}, compl_tok={cost.run_completion_tokens})"
        )
        if cost.stages:
            for st in cost.stages:
                lines.append(
                    f"     - {st.stage:<18} ${st.cost_usd:.6f} "
                    f"(calls={st.calls}, hits={st.cache_hits}, "
                    f"tok={st.prompt_tokens}/{st.completion_tokens})"
                )
        lines.append(
            f"   Today's budget   : ${cost.today_total_usd:.6f} / ${cost.daily_budget_usd:.2f}"
        )
        lines.append(
            f"   Monthly budget   : ${cost.month_total_usd:.6f} / ${cost.monthly_budget_usd:.2f}"
        )
    else:
        lines.append("   Unavailable (database not reachable)")

    lines.append("")
    if report.succeeded:
        lines.append("Status: SUCCESS — collect -> understand -> judge completed.")
    else:
        lines.append(
            f"STOPPED at '{report.stopped_stage}': {report.stop_reason}"
        )

    return "\n".join(lines)


async def _run() -> int:
    try:
        report = await run_all_pipeline()
        print(format_run_all_report(report))
        return 0 if report.succeeded else 1
    finally:
        await dispose_engine()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Run FAX collect -> understand -> judge pipeline end-to-end."
    )
    parser.parse_args()
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
