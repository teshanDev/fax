"""Diagnostic CLI (`python -m app.doctor`) verifying DB, pgvector, migrations, keys, sources, pricing, and budgets."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests
from alembic.config import Config as AlembicConfig
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import BaseModel, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.collect.base import create_http_session
from app.collect.models import SourceConfig
from app.collect.registry import load_sources
from app.core.config import Settings
from app.core.config import settings as default_settings
from app.db.session import dispose_engine, get_engine, get_session_factory
from app.llm.base import LLMProvider
from app.llm.exceptions import ConfigurationError, ProviderError, ProviderTransientError
from app.llm.gemini_provider import GeminiProvider
from app.llm.openai_provider import OpenAIProvider
from app.llm.pricing import PricingCatalog
from app.llm.rate_limit import AsyncRateLimiter, retry_with_backoff
from app.llm.repository import LLMRepository

BACKEND_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of a single diagnostic check."""

    name: str
    passed: bool
    detail: str
    fix_hint: str | None = None


class _DoctorPing(BaseModel):
    """Minimal schema used for tiny live structured-output model probes."""

    ok: bool


def _resolve_backend_path(path: str | Path) -> Path:
    file_path = Path(path)
    if file_path.is_absolute():
        return file_path
    candidate = BACKEND_ROOT / file_path
    return candidate if candidate.exists() else file_path


def _safe_host(url: str) -> str:
    parsed = urlsplit(url)
    return parsed.netloc or url


async def check_db_connection(engine: AsyncEngine, *, timeout_seconds: float = 5.0) -> CheckResult:
    """Verify PostgreSQL connectivity via `SELECT 1`."""
    try:
        async def _ping() -> None:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))

        await asyncio.wait_for(_ping(), timeout=timeout_seconds)
        return CheckResult(
            name="Database connection",
            passed=True,
            detail=f"Connected ({engine.dialect.name})",
        )
    except Exception as exc:  # noqa: BLE001 - report any DB driver/auth failure as FAIL
        return CheckResult(
            name="Database connection",
            passed=False,
            detail=f"Connection failed ({type(exc).__name__})",
            fix_hint="Start Postgres (`docker compose up -d` in backend/) and verify DATABASE_URL in backend/.env.",
        )


async def check_pgvector(engine: AsyncEngine, *, db_ok: bool) -> CheckResult:
    """Verify that the pgvector extension is installed in PostgreSQL."""
    if not db_ok:
        return CheckResult(
            name="pgvector extension",
            passed=False,
            detail="Skipped because database connection failed",
            fix_hint="Fix database connection first, then ensure `CREATE EXTENSION IF NOT EXISTS vector;` is applied.",
        )
    if engine.dialect.name != "postgresql":
        return CheckResult(
            name="pgvector extension",
            passed=False,
            detail=f"Unsupported dialect '{engine.dialect.name}' (PostgreSQL + pgvector required)",
            fix_hint="Set DATABASE_URL to a PostgreSQL instance with pgvector installed.",
        )
    try:
        async with engine.connect() as conn:
            res = await conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
            version = res.scalar_one_or_none()
        if version:
            return CheckResult(
                name="pgvector extension",
                passed=True,
                detail=f"Installed (version {version})",
            )
        return CheckResult(
            name="pgvector extension",
            passed=False,
            detail="Extension 'vector' is not enabled in this database",
            fix_hint="Run `alembic upgrade head` or execute `CREATE EXTENSION IF NOT EXISTS vector;` in Postgres.",
        )
    except Exception as exc:  # noqa: BLE001 - report any DB driver/auth failure as FAIL
        return CheckResult(
            name="pgvector extension",
            passed=False,
            detail=f"Failed to query pg_extension ({type(exc).__name__})",
            fix_hint="Verify Postgres permissions and enable pgvector (`CREATE EXTENSION IF NOT EXISTS vector;`).",
        )


async def check_alembic_migrations(
    engine: AsyncEngine,
    *,
    db_ok: bool,
    backend_root: Path = BACKEND_ROOT,
) -> CheckResult:
    """Verify that Alembic migrations have been applied up to head."""
    if not db_ok:
        return CheckResult(
            name="Alembic migrations",
            passed=False,
            detail="Skipped because database connection failed",
            fix_hint="Fix database connection first, then run `alembic upgrade head` in backend/.",
        )

    alembic_ini = backend_root / "alembic.ini"
    alembic_dir = backend_root / "alembic"
    if not alembic_ini.exists() or not alembic_dir.exists():
        return CheckResult(
            name="Alembic migrations",
            passed=False,
            detail="alembic.ini or alembic/ directory not found",
            fix_hint="Run doctor from the backend/ directory with valid Alembic files.",
        )

    try:
        alembic_cfg = AlembicConfig(str(alembic_ini))
        alembic_cfg.set_main_option("script_location", str(alembic_dir))
        script = ScriptDirectory.from_config(alembic_cfg)
        expected_heads = tuple(script.get_heads())

        async with engine.connect() as conn:
            current_heads = await conn.run_sync(
                lambda sync_conn: tuple(MigrationContext.configure(sync_conn).get_current_heads())
            )

        if not current_heads:
            return CheckResult(
                name="Alembic migrations",
                passed=False,
                detail=f"No migrations applied (expected head {', '.join(expected_heads)})",
                fix_hint="Run `alembic upgrade head` in backend/.",
            )
        if set(current_heads) != set(expected_heads):
            return CheckResult(
                name="Alembic migrations",
                passed=False,
                detail=(
                    f"Database revision {', '.join(current_heads)} "
                    f"does not match head {', '.join(expected_heads)}"
                ),
                fix_hint="Run `alembic upgrade head` in backend/.",
            )
        return CheckResult(
            name="Alembic migrations",
            passed=True,
            detail=f"At head ({', '.join(current_heads)})",
        )
    except Exception as exc:  # noqa: BLE001 - report any DB driver/auth failure as FAIL
        return CheckResult(
            name="Alembic migrations",
            passed=False,
            detail=f"Migration check failed ({type(exc).__name__}: {exc})",
            fix_hint="Run `alembic upgrade head` in backend/ and check alembic_version.",
        )


def check_api_keys(cfg: Settings, sources: list[SourceConfig]) -> list[CheckResult]:
    """Check presence of configured API keys without ever printing secret values."""
    provider_keys = {
        "openai": ("OPENAI_API_KEY", cfg.openai_api_key.get_secret_value().strip()),
        "gemini": ("GEMINI_API_KEY", cfg.gemini_api_key.get_secret_value().strip()),
    }

    results: list[CheckResult] = []
    primary = cfg.llm_provider.strip().lower()
    if primary in provider_keys:
        env_name, val = provider_keys[primary]
        results.append(
            CheckResult(
                name=f"API key ({env_name})",
                passed=bool(val),
                detail="Configured (hidden)" if val else f"Missing for primary LLM_PROVIDER={primary}",
                fix_hint=None if val else f"Set {env_name} in backend/.env.",
            )
        )
    else:
        results.append(
            CheckResult(
                name="API key (primary LLM)",
                passed=False,
                detail=f"Unknown LLM_PROVIDER='{cfg.llm_provider}'",
                fix_hint="Set LLM_PROVIDER=openai or LLM_PROVIDER=gemini in backend/.env.",
            )
        )

    fallback = cfg.llm_fallback_provider.strip().lower()
    if fallback and fallback != primary:
        if fallback in provider_keys:
            env_name, val = provider_keys[fallback]
            results.append(
                CheckResult(
                    name=f"API key ({env_name})",
                    passed=bool(val),
                    detail=(
                        f"Configured (hidden, fallback={fallback})"
                        if val
                        else f"Missing for LLM_FALLBACK_PROVIDER={fallback}"
                    ),
                    fix_hint=(
                        None
                        if val
                        else f"Set {env_name} in backend/.env or clear LLM_FALLBACK_PROVIDER."
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name="API key (fallback LLM)",
                    passed=False,
                    detail=f"Unknown LLM_FALLBACK_PROVIDER='{cfg.llm_fallback_provider}'",
                    fix_hint="Set LLM_FALLBACK_PROVIDER=gemini (or openai/empty) in backend/.env.",
                )
            )

    finnhub_enabled = any(
        s.enabled and (s.adapter or s.name.lower().replace(" ", "_")).lower() == "finnhub"
        for s in sources
    )
    finnhub_val = cfg.finnhub_api_key.get_secret_value().strip()
    if finnhub_enabled:
        results.append(
            CheckResult(
                name="API key (FINNHUB_API_KEY)",
                passed=bool(finnhub_val),
                detail=(
                    "Configured (hidden)"
                    if finnhub_val
                    else "Missing (Finnhub News is enabled in sources.yaml)"
                ),
                fix_hint=(
                    None
                    if finnhub_val
                    else "Set FINNHUB_API_KEY in backend/.env or set `enabled: false` on Finnhub News in backend/sources.yaml."
                ),
            )
        )
    else:
        results.append(
            CheckResult(
                name="API key (FINNHUB_API_KEY)",
                passed=True,
                detail="Configured (hidden)" if finnhub_val else "Not set (optional; Finnhub source disabled)",
            )
        )

    optional_keys = [
        ("NEWS_API_KEY", bool(cfg.news_api_key.get_secret_value().strip())),
        ("GNEWS_API_KEY", bool(cfg.gnews_api_key.get_secret_value().strip())),
        ("ALPHA_VANTAGE_API_KEY", bool(cfg.alpha_vantage_api_key.get_secret_value().strip())),
    ]
    configured_opt = [name for name, present in optional_keys if present]
    missing_opt = [name for name, present in optional_keys if not present]
    results.append(
        CheckResult(
            name="API keys (optional sources)",
            passed=True,
            detail=(
                f"Configured: {', '.join(configured_opt) or 'none'}; "
                f"unset (optional): {', '.join(missing_opt) or 'none'}"
            ),
        )
    )
    return results


def check_pricing_entries(cfg: Settings) -> list[CheckResult]:
    """Verify configured models exist with numeric input/output pricing in llm_pricing.yaml."""
    pricing_path = _resolve_backend_path(cfg.llm_pricing_file)
    if not pricing_path.exists():
        return [
            CheckResult(
                name="LLM pricing file",
                passed=False,
                detail=f"Pricing file not found: {pricing_path}",
                fix_hint=f"Create {cfg.llm_pricing_file} in backend/ or update LLM_PRICING_FILE in backend/.env.",
            )
        ]

    catalog = PricingCatalog.from_yaml(pricing_path)
    results: list[CheckResult] = [
        CheckResult(
            name="LLM pricing file",
            passed=True,
            detail=f"Loaded {pricing_path.name}",
        )
    ]

    primary_provider = cfg.llm_provider.strip().lower()
    primary_specs = [
        ("LLM_CHEAP_MODEL", cfg.llm_cheap_model.strip()),
        ("LLM_MID_MODEL", cfg.llm_mid_model.strip()),
        ("LLM_STRONG_MODEL", cfg.llm_strong_model.strip()),
        ("EMBEDDING_MODEL", cfg.embedding_model.strip()),
    ]
    for env_name, model_id in primary_specs:
        if not model_id:
            results.append(
                CheckResult(
                    name=f"Pricing ({primary_provider}/{env_name})",
                    passed=False,
                    detail=f"{env_name} is not set",
                    fix_hint=f"Set {env_name} in backend/.env and add its pricing to backend/{pricing_path.name}.",
                )
            )
            continue
        pricing = catalog.get_pricing(primary_provider, model_id)
        if pricing is None or pricing.input_per_1m is None or pricing.output_per_1m is None:
            results.append(
                CheckResult(
                    name=f"Pricing ({primary_provider}/{model_id})",
                    passed=False,
                    detail=f"Missing or incomplete entry in {pricing_path.name} for {env_name}",
                    fix_hint=(
                        f"Add `providers.{primary_provider}.{model_id}` with numeric "
                        f"`input_per_1m` and `output_per_1m` in backend/{pricing_path.name}."
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name=f"Pricing ({primary_provider}/{model_id})",
                    passed=True,
                    detail=f"in=${pricing.input_per_1m}/1M, out=${pricing.output_per_1m}/1M ({env_name})",
                )
            )

    fallback_provider = cfg.llm_fallback_provider.strip().lower()
    if fallback_provider and fallback_provider != primary_provider:
        fallback_specs = [
            (
                "LLM_FALLBACK_CHEAP_MODEL",
                cfg.llm_fallback_cheap_model.strip() or cfg.llm_cheap_model.strip(),
                bool(cfg.llm_fallback_cheap_model.strip()),
            ),
            (
                "LLM_FALLBACK_MID_MODEL",
                cfg.llm_fallback_mid_model.strip() or cfg.llm_mid_model.strip(),
                bool(cfg.llm_fallback_mid_model.strip()),
            ),
            (
                "LLM_FALLBACK_STRONG_MODEL",
                cfg.llm_fallback_strong_model.strip() or cfg.llm_strong_model.strip(),
                bool(cfg.llm_fallback_strong_model.strip()),
            ),
        ]
        for env_name, effective_model, explicit in fallback_specs:
            if not effective_model:
                results.append(
                    CheckResult(
                        name=f"Pricing ({fallback_provider}/{env_name})",
                        passed=False,
                        detail=f"Neither {env_name} nor primary model is set",
                        fix_hint=f"Set {env_name} in backend/.env and add pricing under providers.{fallback_provider}.",
                    )
                )
                continue
            pricing = catalog.get_pricing(fallback_provider, effective_model)
            if pricing is None or pricing.input_per_1m is None or pricing.output_per_1m is None:
                source_note = env_name if explicit else f"fallback via {env_name} -> {effective_model}"
                results.append(
                    CheckResult(
                        name=f"Pricing ({fallback_provider}/{effective_model})",
                        passed=False,
                        detail=f"Missing or incomplete entry in {pricing_path.name} ({source_note})",
                        fix_hint=(
                            f"Set {env_name} in backend/.env and add `providers.{fallback_provider}.{effective_model}` "
                            f"with numeric `input_per_1m` and `output_per_1m` in backend/{pricing_path.name}."
                        ),
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name=f"Pricing ({fallback_provider}/{effective_model})",
                        passed=True,
                        detail=f"in=${pricing.input_per_1m}/1M, out=${pricing.output_per_1m}/1M ({env_name})",
                    )
                )

        fallback_emb = cfg.llm_fallback_embedding_model.strip()
        if fallback_emb:
            pricing = catalog.get_pricing(fallback_provider, fallback_emb)
            if pricing is None or pricing.input_per_1m is None or pricing.output_per_1m is None:
                results.append(
                    CheckResult(
                        name=f"Pricing ({fallback_provider}/{fallback_emb})",
                        passed=False,
                        detail=(
                            f"Missing or incomplete entry in {pricing_path.name} "
                            "(LLM_FALLBACK_EMBEDDING_MODEL; note embedding fallback is disabled)"
                        ),
                        fix_hint=(
                            f"Add `providers.{fallback_provider}.{fallback_emb}` in backend/{pricing_path.name} "
                            "or clear LLM_FALLBACK_EMBEDDING_MODEL."
                        ),
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name=f"Pricing ({fallback_provider}/{fallback_emb})",
                        passed=True,
                        detail=(
                            f"in=${pricing.input_per_1m}/1M, out=${pricing.output_per_1m}/1M "
                            "(LLM_FALLBACK_EMBEDDING_MODEL; embedding fallback disabled)"
                        ),
                    )
                )

    return results


async def check_budget_caps(
    cfg: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    db_ok: bool,
    migrations_ok: bool,
) -> list[CheckResult]:
    """Validate daily/monthly budget settings and current UTC spend against caps."""
    results: list[CheckResult] = []
    daily_cap = cfg.daily_budget_usd
    monthly_cap = cfg.monthly_budget_usd

    caps_valid = daily_cap > 0 and monthly_cap > 0 and daily_cap <= monthly_cap
    if caps_valid:
        results.append(
            CheckResult(
                name="Budget cap config",
                passed=True,
                detail=f"DAILY_BUDGET_USD=${daily_cap:.2f}, MONTHLY_BUDGET_USD=${monthly_cap:.2f}",
            )
        )
    else:
        results.append(
            CheckResult(
                name="Budget cap config",
                passed=False,
                detail=f"Invalid caps: daily=${daily_cap:.2f}, monthly=${monthly_cap:.2f}",
                fix_hint="Set positive DAILY_BUDGET_USD <= MONTHLY_BUDGET_USD in backend/.env.",
            )
        )

    if not db_ok or not migrations_ok:
        results.append(
            CheckResult(
                name="Budget spend headroom",
                passed=False,
                detail="Skipped because database or migrations check failed",
                fix_hint="Fix DB connection and run `alembic upgrade head` to inspect llm_usage.",
            )
        )
        return results

    try:
        today_usd, month_usd = await LLMRepository(session_factory).get_spend_totals()
        daily_ok = daily_cap <= 0 or today_usd < daily_cap
        monthly_ok = monthly_cap <= 0 or month_usd < monthly_cap
        if daily_ok and monthly_ok:
            results.append(
                CheckResult(
                    name="Budget spend headroom",
                    passed=True,
                    detail=(
                        f"Today ${today_usd:.6f} / ${daily_cap:.2f}; "
                        f"Month ${month_usd:.6f} / ${monthly_cap:.2f}"
                    ),
                )
            )
        else:
            results.append(
                CheckResult(
                    name="Budget spend headroom",
                    passed=False,
                    detail=(
                        f"Budget cap reached: Today ${today_usd:.6f}/${daily_cap:.2f}, "
                        f"Month ${month_usd:.6f}/${monthly_cap:.2f}"
                    ),
                    fix_hint="Wait until UTC reset or raise DAILY_BUDGET_USD / MONTHLY_BUDGET_USD in backend/.env.",
                )
            )
    except Exception as exc:  # noqa: BLE001 - report any DB driver/auth failure as FAIL
        results.append(
            CheckResult(
                name="Budget spend headroom",
                passed=False,
                detail=f"Could not query llm_usage ({type(exc).__name__})",
                fix_hint="Run `alembic upgrade head` in backend/ to ensure llm_usage table exists.",
            )
        )
    return results


def _probe_single_source(
    src: SourceConfig,
    *,
    cfg: Settings,
    session_factory: Callable[[], requests.Session] = create_http_session,
) -> CheckResult:
    adapter_key = (src.adapter or src.name.lower().replace(" ", "_")).lower()
    timeout = min(cfg.collect_timeout_seconds, 10.0)
    host = _safe_host(src.url)

    if adapter_key == "finnhub":
        api_key = cfg.finnhub_api_key.get_secret_value().strip()
        if not api_key:
            return CheckResult(
                name=f"Source ({src.name})",
                passed=False,
                detail="FINNHUB_API_KEY is missing; cannot probe Finnhub endpoint",
                fix_hint="Set FINNHUB_API_KEY in backend/.env or disable Finnhub News in backend/sources.yaml.",
            )
        headers = {"X-Finnhub-Token": api_key}
    else:
        headers = {}

    session = session_factory()
    try:
        if adapter_key == "cse":
            resp = session.post(src.url, data={}, timeout=timeout)
        else:
            resp = session.get(src.url, headers=headers, timeout=timeout, stream=True)
        try:
            if 200 <= resp.status_code < 400:
                return CheckResult(
                    name=f"Source ({src.name})",
                    passed=True,
                    detail=f"HTTP {resp.status_code} ({host})",
                )
            return CheckResult(
                name=f"Source ({src.name})",
                passed=False,
                detail=f"HTTP {resp.status_code} ({host})",
                fix_hint=f"Check URL `{src.url}` in backend/sources.yaml or set `enabled: false` if blocked.",
            )
        finally:
            resp.close()
    except requests.RequestException as exc:
        return CheckResult(
            name=f"Source ({src.name})",
            passed=False,
            detail=f"Request error ({type(exc).__name__}) on {host}",
            fix_hint=f"Check internet/DNS/firewall for {host} or set `enabled: false` in backend/sources.yaml.",
        )
    finally:
        session.close()


async def check_sources_reachable(
    cfg: Settings,
    sources: list[SourceConfig],
    *,
    probe_fn: Callable[[SourceConfig], CheckResult] | None = None,
) -> list[CheckResult]:
    """Check reachability for all enabled news sources concurrently."""
    enabled = [s for s in sources if s.enabled]
    if not enabled:
        return [
            CheckResult(
                name="News sources",
                passed=False,
                detail="No enabled sources found in sources.yaml",
                fix_hint="Enable at least one source in backend/sources.yaml.",
            )
        ]

    fn = probe_fn or (lambda s: _probe_single_source(s, cfg=cfg))
    semaphore = asyncio.Semaphore(6)

    async def _bounded_probe(src: SourceConfig) -> CheckResult:
        async with semaphore:
            return await asyncio.to_thread(fn, src)

    return list(await asyncio.gather(*(_bounded_probe(src) for src in enabled)))


async def check_pgvector_column_dim(
    engine: AsyncEngine,
    cfg: Settings,
    *,
    db_ok: bool,
    migrations_ok: bool,
) -> CheckResult:
    """Verify PostgreSQL pgvector column dimensions match EMBEDDING_DIM."""
    if not db_ok or not migrations_ok:
        return CheckResult(
            name="pgvector column dimension",
            passed=False,
            detail="Skipped because database or migrations check failed",
            fix_hint="Fix DB connection and run `alembic upgrade head` first.",
        )
    if engine.dialect.name != "postgresql":
        return CheckResult(
            name="pgvector column dimension",
            passed=False,
            detail=f"Unsupported dialect '{engine.dialect.name}' (PostgreSQL + pgvector required)",
            fix_hint="Set DATABASE_URL to a PostgreSQL instance with pgvector.",
        )
    try:
        async with engine.connect() as conn:
            rows = (
                await conn.execute(
                    text(
                        """
                        SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod)
                        FROM pg_attribute a
                        JOIN pg_class c ON a.attrelid = c.oid
                        WHERE c.relname IN ('embedding_cache', 'articles', 'stories')
                          AND a.attname IN ('embedding', 'centroid_embedding')
                          AND a.attnum > 0
                          AND NOT a.attisdropped
                        """
                    )
                )
            ).all()
        if not rows:
            return CheckResult(
                name="pgvector column dimension",
                passed=False,
                detail="No pgvector embedding columns found",
                fix_hint="Run `alembic upgrade head` in backend/.",
            )
        expected_type = f"vector({cfg.embedding_dim})"
        mismatched = [f"{tbl}.{col}={ftype}" for tbl, col, ftype in rows if ftype != expected_type]
        if mismatched:
            return CheckResult(
                name="pgvector column dimension",
                passed=False,
                detail=f"Column mismatch against EMBEDDING_DIM={cfg.embedding_dim}: {', '.join(mismatched)}",
                fix_hint=(
                    "Set EMBEDDING_DIM in backend/.env to match the existing pgvector column size "
                    "(or migrate column dimensions consistently)."
                ),
            )
        return CheckResult(
            name="pgvector column dimension",
            passed=True,
            detail=f"All embedding columns match {expected_type}",
        )
    except Exception as exc:  # noqa: BLE001 - report any DB query failure as FAIL
        return CheckResult(
            name="pgvector column dimension",
            passed=False,
            detail=f"Failed to inspect pgvector columns ({type(exc).__name__})",
            fix_hint="Ensure migrations are applied (`alembic upgrade head`).",
        )


def _build_provider_for_doctor(cfg: Settings, provider_name: str) -> LLMProvider:
    name = provider_name.strip().lower()
    if name == "gemini":
        return GeminiProvider(
            api_key=cfg.gemini_api_key.get_secret_value().strip(),
            timeout_seconds=20.0,
        )
    if name == "openai":
        return OpenAIProvider(
            api_key=cfg.openai_api_key.get_secret_value().strip(),
            timeout_seconds=20.0,
        )
    raise ConfigurationError(f"Unknown LLM provider: {provider_name}")


async def check_live_models(
    cfg: Settings,
    *,
    providers: dict[str, LLMProvider] | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
    retry_base_delay: float = 2.0,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> list[CheckResult]:
    """Run one tiny live call per configured model (chat + embedding), respecting RPM limits."""
    primary_name = cfg.llm_provider.strip().lower()
    if primary_name not in {"gemini", "openai"}:
        return [
            CheckResult(
                name="Live model probes",
                passed=False,
                detail=f"Unsupported LLM_PROVIDER='{cfg.llm_provider}'",
                fix_hint="Set LLM_PROVIDER=gemini in backend/.env.",
            )
        ]

    # Group configured chat models by model ID so each unique model gets one tiny live call
    chat_roles_by_model: dict[str, list[str]] = {}
    for role, model_id in (
        ("cheap", cfg.llm_cheap_model.strip()),
        ("mid", cfg.llm_mid_model.strip()),
        ("strong", cfg.llm_strong_model.strip()),
    ):
        if model_id:
            chat_roles_by_model.setdefault(model_id, []).append(role)

    emb_model = cfg.embedding_model.strip()
    limiter = rate_limiter or AsyncRateLimiter(
        requests_per_minute=cfg.llm_rate_limit_rpm,
        sleep_fn=sleep_fn,
    )

    if providers is not None and primary_name in providers:
        provider = providers[primary_name]
    else:
        provider = _build_provider_for_doctor(cfg, primary_name)

    key_env = "GEMINI_API_KEY" if primary_name == "gemini" else "OPENAI_API_KEY"
    key_present = bool(
        cfg.gemini_api_key.get_secret_value().strip()
        if primary_name == "gemini"
        else cfg.openai_api_key.get_secret_value().strip()
    )
    if providers is None and not key_present:
        missing_models = list(chat_roles_by_model.keys()) + ([emb_model] if emb_model else [])
        return [
            CheckResult(
                name=f"Live model ({primary_name}/{mdl})",
                passed=False,
                detail=f"Skipped live call because {key_env} is missing",
                fix_hint=f"Set {key_env} in backend/.env.",
            )
            for mdl in (missing_models or ["unconfigured"])
        ]

    results: list[CheckResult] = []
    if not chat_roles_by_model:
        results.append(
            CheckResult(
                name=f"Live chat models ({primary_name})",
                passed=False,
                detail="No chat models configured (LLM_CHEAP_MODEL / LLM_MID_MODEL / LLM_STRONG_MODEL)",
                fix_hint="Set LLM_CHEAP_MODEL, LLM_MID_MODEL, and LLM_STRONG_MODEL in backend/.env.",
            )
        )

    for model_id, roles in chat_roles_by_model.items():
        role_label = ", ".join(roles)
        try:
            async def _chat_attempt(mdl: str = model_id) -> object:
                await limiter.acquire()
                return await provider.generate_structured(
                    model=mdl,
                    system_prompt='Reply with JSON matching {"ok": true}.',
                    user_input="ping",
                    schema_model=_DoctorPing,
                    temperature=0.0,
                )

            res = await retry_with_backoff(
                _chat_attempt,
                max_retries=min(1, cfg.llm_max_retries),
                base_delay=retry_base_delay,
                sleep_fn=sleep_fn,
            )
            parsed = _DoctorPing.model_validate_json(res.raw_text)
            results.append(
                CheckResult(
                    name=f"Live model ({primary_name}/{model_id})",
                    passed=True,
                    detail=(
                        f"OK ({role_label}; ok={parsed.ok}, "
                        f"tokens={res.prompt_tokens}/{res.completion_tokens})"
                    ),
                )
            )
        except (
            ConfigurationError,
            ProviderTransientError,
            ProviderError,
            ValidationError,
            ValueError,
        ) as exc:
            results.append(
                CheckResult(
                    name=f"Live model ({primary_name}/{model_id})",
                    passed=False,
                    detail=f"Live call failed for {role_label} ({type(exc).__name__}: {exc})",
                    fix_hint=(
                        f"Verify {key_env}, model ID '{model_id}', and API quota/rate limits."
                    ),
                )
            )

    if not emb_model:
        results.append(
            CheckResult(
                name=f"Live embedding model ({primary_name})",
                passed=False,
                detail="EMBEDDING_MODEL is not set",
                fix_hint="Set EMBEDDING_MODEL in backend/.env.",
            )
        )
    else:
        try:
            async def _embed_attempt(mdl: str = emb_model) -> object:
                await limiter.acquire()
                return await provider.embed(
                    model=mdl,
                    texts=["ping"],
                    dimensions=cfg.embedding_dim,
                )

            emb_res = await retry_with_backoff(
                _embed_attempt,
                max_retries=min(1, cfg.llm_max_retries),
                base_delay=retry_base_delay,
                sleep_fn=sleep_fn,
            )
            vec_len = len(emb_res.vectors[0]) if emb_res.vectors else 0
            if len(emb_res.vectors) != 1 or vec_len != cfg.embedding_dim:
                results.append(
                    CheckResult(
                        name=f"Live model ({primary_name}/{emb_model})",
                        passed=False,
                        detail=(
                            f"Output size {vec_len} does not match EMBEDDING_DIM={cfg.embedding_dim}"
                        ),
                        fix_hint="Set EMBEDDING_DIM or embedding model to match the pgvector column.",
                    )
                )
            else:
                results.append(
                    CheckResult(
                        name=f"Live model ({primary_name}/{emb_model})",
                        passed=True,
                        detail=f"OK (embedding, dim={vec_len})",
                    )
                )
        except (
            ConfigurationError,
            ProviderTransientError,
            ProviderError,
            ValueError,
        ) as exc:
            results.append(
                CheckResult(
                    name=f"Live model ({primary_name}/{emb_model})",
                    passed=False,
                    detail=f"Live embed failed ({type(exc).__name__}: {exc})",
                    fix_hint=(
                        f"Verify {key_env}, EMBEDDING_MODEL='{emb_model}', "
                        f"and EMBEDDING_DIM={cfg.embedding_dim}."
                    ),
                )
            )

    return results


async def run_doctor(
    *,
    settings: Settings | None = None,
    engine: AsyncEngine | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    probe_fn: Callable[[SourceConfig], CheckResult] | None = None,
    providers: dict[str, LLMProvider] | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
    retry_base_delay: float = 2.0,
    backend_root: Path = BACKEND_ROOT,
) -> list[CheckResult]:
    """Execute all doctor checks and return structured CheckResult items."""
    cfg = settings or default_settings
    eng = engine or get_engine()
    sf = session_factory or get_session_factory()

    results: list[CheckResult] = []
    db_res = await check_db_connection(eng)
    results.append(db_res)

    pgvec_res = await check_pgvector(eng, db_ok=db_res.passed)
    results.append(pgvec_res)

    mig_res = await check_alembic_migrations(eng, db_ok=db_res.passed, backend_root=backend_root)
    results.append(mig_res)

    results.append(
        await check_pgvector_column_dim(
            eng,
            cfg,
            db_ok=db_res.passed,
            migrations_ok=mig_res.passed,
        )
    )

    try:
        sources = load_sources(cfg.sources_file)
        sources_load_res = CheckResult(
            name="Sources registry",
            passed=True,
            detail=f"Loaded {len(sources)} source(s) ({sum(1 for s in sources if s.enabled)} enabled)",
        )
    except Exception as exc:  # noqa: BLE001 - report any DB driver/auth failure as FAIL
        sources = []
        sources_load_res = CheckResult(
            name="Sources registry",
            passed=False,
            detail=f"Failed to load {cfg.sources_file} ({type(exc).__name__}: {exc})",
            fix_hint="Ensure backend/sources.yaml exists and is valid YAML.",
        )

    results.extend(check_api_keys(cfg, sources))
    results.extend(check_pricing_entries(cfg))
    results.extend(
        await check_live_models(
            cfg,
            providers=providers,
            rate_limiter=rate_limiter,
            retry_base_delay=retry_base_delay,
        )
    )
    results.extend(
        await check_budget_caps(
            cfg,
            sf,
            db_ok=db_res.passed,
            migrations_ok=mig_res.passed,
        )
    )
    results.append(sources_load_res)
    if sources_load_res.passed:
        results.extend(await check_sources_reachable(cfg, sources, probe_fn=probe_fn))

    return results


def format_doctor_report(results: list[CheckResult]) -> str:
    """Format diagnostic checks with PASS/FAIL tags and fix hints."""
    lines = ["FAX Backend Doctor", "=" * 72]
    for item in results:
        tag = "PASS" if item.passed else "FAIL"
        lines.append(f"[{tag}] {item.name}: {item.detail}")
        if not item.passed and item.fix_hint:
            lines.append(f"       Fix: {item.fix_hint}")

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    lines.append("")
    lines.append(f"Doctor summary: {passed_count} passed, {failed_count} failed.")
    return "\n".join(lines)


async def _run() -> int:
    try:
        results = await run_doctor()
        print(format_doctor_report(results))
        return 0 if all(r.passed for r in results) else 1
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FAX backend environment, database, pricing, and source diagnostics."
    )
    parser.parse_args()
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
