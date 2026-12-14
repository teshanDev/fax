"""Unit tests for `python -m app.doctor` diagnostic checks and secret safety."""

from pathlib import Path

import httpx
from pydantic import BaseModel, SecretStr
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.collect.models import SourceConfig
from app.core.config import Settings
from app.db.session import Base
from app.doctor import (
    CheckResult,
    check_alembic_migrations,
    check_api_keys,
    check_budget_caps,
    check_db_connection,
    check_live_models,
    check_pgvector,
    check_pricing_entries,
    check_sources_reachable,
    format_doctor_report,
    run_doctor,
)
from app.llm.base import LLMProvider, ProviderEmbeddingResult, ProviderStructuredResult
from app.llm.gemini_provider import GeminiProvider
from app.llm.rate_limit import AsyncRateLimiter
from app.llm.repository import LLMRepository


def _write_pricing_yaml(path: Path, *, complete: bool = True) -> Path:
    if complete:
        content = """
providers:
  openai:
    gpt-4o-mini:
      input_per_1m: 0.15
      output_per_1m: 0.60
    gpt-4o:
      input_per_1m: 2.50
      output_per_1m: 10.00
    text-embedding-3-small:
      input_per_1m: 0.02
      output_per_1m: 0.0
  gemini:
    gemini-2.0-flash:
      input_per_1m: 0.0
      output_per_1m: 0.0
    text-embedding-004:
      input_per_1m: 0.0
      output_per_1m: 0.0
""".strip()
    else:
        content = """
providers:
  openai:
    gpt-4o-mini:
      input_per_1m: null
      output_per_1m: null
""".strip()
    path.write_text(content + "\n", encoding="utf-8")
    return path


def _make_settings(
    *,
    pricing_file: Path,
    sources_file: Path | None = None,
    openai_key: str = "sk-super-secret-value-12345",
    gemini_key: str = "gm-super-secret-value-67890",
    finnhub_key: str = "fh-super-secret-value-abcde",
    daily_budget_usd: float = 0.50,
    monthly_budget_usd: float = 5.00,
) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="openai",
        llm_fallback_provider="gemini",
        llm_cheap_model="gpt-4o-mini",
        llm_mid_model="gpt-4o-mini",
        llm_strong_model="gpt-4o",
        embedding_model="text-embedding-3-small",
        embedding_dim=4,
        llm_fallback_cheap_model="gemini-2.0-flash",
        llm_fallback_mid_model="gemini-2.0-flash",
        llm_fallback_strong_model="gemini-2.0-flash",
        llm_fallback_embedding_model="text-embedding-004",
        llm_pricing_file=str(pricing_file),
        sources_file=str(sources_file or "sources.yaml"),
        daily_budget_usd=daily_budget_usd,
        monthly_budget_usd=monthly_budget_usd,
        openai_api_key=SecretStr(openai_key),
        gemini_api_key=SecretStr(gemini_key),
        finnhub_api_key=SecretStr(finnhub_key),
    )


def test_doctor_api_keys_never_printed_and_missing_flagged(tmp_path: Path) -> None:
    pricing_path = _write_pricing_yaml(tmp_path / "pricing.yaml", complete=True)
    sources = [
        SourceConfig(
            name="Finnhub News",
            type="api",
            adapter="finnhub",
            url="https://finnhub.io/api/v1/news?category=general",
            field_hint="markets",
            credibility=0.82,
        )
    ]

    ok_cfg = _make_settings(pricing_file=pricing_path)
    ok_checks = check_api_keys(ok_cfg, sources)
    assert all(c.passed for c in ok_checks)

    rendered = format_doctor_report(ok_checks)
    assert "sk-super-secret-value-12345" not in rendered
    assert "gm-super-secret-value-67890" not in rendered
    assert "fh-super-secret-value-abcde" not in rendered

    missing_cfg = _make_settings(
        pricing_file=pricing_path,
        openai_key="",
        gemini_key="",
        finnhub_key="",
    )
    bad_checks = check_api_keys(missing_cfg, sources)
    failed = {c.name: c for c in bad_checks if not c.passed}
    assert "API key (OPENAI_API_KEY)" in failed
    assert "API key (GEMINI_API_KEY)" in failed
    assert "API key (FINNHUB_API_KEY)" in failed
    assert all(c.fix_hint for c in failed.values())


def test_doctor_pricing_entries_pass_and_fail(tmp_path: Path) -> None:
    good_pricing = _write_pricing_yaml(tmp_path / "good.yaml", complete=True)
    good_cfg = _make_settings(pricing_file=good_pricing)
    good_results = check_pricing_entries(good_cfg)
    assert all(r.passed for r in good_results)

    bad_pricing = _write_pricing_yaml(tmp_path / "bad.yaml", complete=False)
    bad_cfg = _make_settings(pricing_file=bad_pricing)
    bad_results = check_pricing_entries(bad_cfg)
    failed = [r for r in bad_results if not r.passed]
    assert len(failed) >= 4
    assert all(r.fix_hint for r in failed)


async def test_doctor_db_pgvector_migrations_and_budget(tmp_path: Path) -> None:
    pricing_path = _write_pricing_yaml(tmp_path / "pricing.yaml", complete=True)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sf = async_sessionmaker(bind=engine, expire_on_commit=False)

    try:
        db_res = await check_db_connection(engine)
        assert db_res.passed is True

        # SQLite does not have pgvector extension; doctor must fail with clear fix hint
        pgvec_res = await check_pgvector(engine, db_ok=True)
        assert pgvec_res.passed is False
        assert pgvec_res.fix_hint

        # No alembic_version table in fresh in-memory DB -> migrations check fails with hint
        mig_res = await check_alembic_migrations(engine, db_ok=True)
        assert mig_res.passed is False
        assert "alembic upgrade head" in (mig_res.fix_hint or "")

        cfg = _make_settings(pricing_file=pricing_path, daily_budget_usd=0.10, monthly_budget_usd=1.00)
        budget_ok = await check_budget_caps(cfg, sf, db_ok=True, migrations_ok=True)
        assert all(r.passed for r in budget_ok)

        # Record spend >= daily cap -> budget check fails
        repo = LLMRepository(sf)
        await repo.record_usage(
            stage="classifier",
            provider="openai",
            model="gpt-4o-mini",
            operation="chat",
            prompt_tokens=100,
            completion_tokens=50,
            estimated_cost_usd=0.15,
            cache_hit=False,
        )
        budget_exceeded = await check_budget_caps(cfg, sf, db_ok=True, migrations_ok=True)
        failed_budget = [r for r in budget_exceeded if not r.passed]
        assert len(failed_budget) == 1
        assert "Budget cap reached" in failed_budget[0].detail
        assert failed_budget[0].fix_hint
    finally:
        await engine.dispose()


async def test_doctor_sources_and_full_report(tmp_path: Path) -> None:
    pricing_path = _write_pricing_yaml(tmp_path / "pricing.yaml", complete=True)
    sources_yaml = tmp_path / "sources.yaml"
    sources_yaml.write_text(
        """
sources:
  - name: Hacker News
    type: api
    adapter: hacker_news
    url: https://hacker-news.firebaseio.com/v0/topstories.json
    field_hint: tech
    credibility: 0.78
  - name: Down Feed
    type: rss
    url: https://example.invalid/rss.xml
    field_hint: global_economics
    credibility: 0.80
""".strip()
        + "\n",
        encoding="utf-8",
    )
    cfg = _make_settings(pricing_file=pricing_path, sources_file=sources_yaml)

    def fake_probe(src: SourceConfig) -> CheckResult:
        if src.name == "Hacker News":
            return CheckResult(name=f"Source ({src.name})", passed=True, detail="HTTP 200")
        return CheckResult(
            name=f"Source ({src.name})",
            passed=False,
            detail="HTTP 503",
            fix_hint="Check source URL or disable it.",
        )

    source_checks = await check_sources_reachable(
        cfg,
        [
            SourceConfig(
                name="Hacker News",
                type="api",
                adapter="hacker_news",
                url="https://hacker-news.firebaseio.com/v0/topstories.json",
                field_hint="tech",
                credibility=0.78,
            ),
            SourceConfig(
                name="Down Feed",
                type="rss",
                url="https://example.invalid/rss.xml",
                field_hint="global_economics",
                credibility=0.80,
            ),
        ],
        probe_fn=fake_probe,
    )
    assert source_checks[0].passed is True
    assert source_checks[1].passed is False

    async def _noop_sleep(_: float) -> None:
        return None

    class _FakeDoctorProvider(LLMProvider):
        name = "openai"

        async def generate_structured(
            self,
            *,
            model: str,
            system_prompt: str,
            user_input: str,
            schema_model: type[BaseModel],
            temperature: float = 0.0,
        ) -> ProviderStructuredResult:
            return ProviderStructuredResult(
                raw_text='{"ok":true}',
                prompt_tokens=4,
                completion_tokens=2,
                provider="openai",
                model=model,
            )

        async def embed(
            self,
            *,
            model: str,
            texts: list[str],
            dimensions: int,
        ) -> ProviderEmbeddingResult:
            return ProviderEmbeddingResult(
                vectors=[[0.1] * dimensions for _ in texts],
                prompt_tokens=1,
                provider="openai",
                model=model,
            )

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sf = async_sessionmaker(bind=engine, expire_on_commit=False)
    try:
        all_results = await run_doctor(
            settings=cfg,
            engine=engine,
            session_factory=sf,
            probe_fn=fake_probe,
            providers={"openai": _FakeDoctorProvider()},
            rate_limiter=AsyncRateLimiter(6000, sleep_fn=_noop_sleep),
            retry_base_delay=0.0,
        )
        rendered = format_doctor_report(all_results)
        assert "[PASS] Source (Hacker News)" in rendered
        assert "[FAIL] Source (Down Feed)" in rendered
        assert "[PASS] Live model (openai/gpt-4o-mini)" in rendered
        assert "Fix:" in rendered
        assert "sk-super-secret-value-12345" not in rendered
    finally:
        await engine.dispose()


async def test_doctor_gemini_primary_with_no_openai_key_and_live_model_calls() -> None:
    backend_dir = Path(__file__).resolve().parents[1]
    cfg = Settings(
        _env_file=None,
        llm_provider="gemini",
        llm_fallback_provider="",
        llm_cheap_model="gemini-3.5-flash-lite",
        llm_mid_model="gemini-3.5-flash-lite",
        llm_strong_model="gemini-3.8-flash",
        embedding_model="gemini-embedding-2",
        embedding_dim=1536,
        llm_pricing_file=str(backend_dir / "llm_pricing.yaml"),
        llm_rate_limit_rpm=10,
        openai_api_key=SecretStr(""),
        gemini_api_key=SecretStr("gm-only-key-secret"),
    )

    key_checks = check_api_keys(cfg, [])
    assert all(c.passed for c in key_checks)
    assert all("OPENAI_API_KEY" not in c.name for c in key_checks)

    pricing_checks = check_pricing_entries(cfg)
    assert all(c.passed for c in pricing_checks)

    called_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_paths.append(request.url.path)
        if request.url.path.endswith(":batchEmbedContents"):
            return httpx.Response(
                200,
                json={"embeddings": [{"values": [0.01] * 1536}]},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
            },
        )

    async def _noop_sleep(_: float) -> None:
        return None

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gemini_prov = GeminiProvider(api_key="gm-only-key-secret", client=client)
        live_checks = await check_live_models(
            cfg,
            providers={"gemini": gemini_prov},
            rate_limiter=AsyncRateLimiter(10, sleep_fn=_noop_sleep),
            retry_base_delay=0.0,
            sleep_fn=_noop_sleep,
        )

    assert len(live_checks) == 3  # 1x flash-lite (cheap+mid), 1x 3.8-flash (strong), 1x embedding-2
    assert all(c.passed for c in live_checks)
    assert any("gemini-3.5-flash-lite:generateContent" in p for p in called_paths)
    assert any("gemini-3.8-flash:generateContent" in p for p in called_paths)
    assert any("gemini-embedding-2:batchEmbedContents" in p for p in called_paths)
    assert "gm-only-key-secret" not in format_doctor_report(live_checks)
