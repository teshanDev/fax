# FAX — Infrastructure & Deployment Plan

> **Design Principle:** Separate the **write path** (scheduled GitHub Actions jobs) from the **read path** (stateless FastAPI server). Both talk to the same managed **Supabase Postgres (`pgvector`)** database. That way, free-tier API hosting can sleep on idle without ever missing a collection cycle or the morning digest.

---

## 1. Topology

```text
  GitHub Actions (Cron)
   ├─ Every 30 min  ──▶ Collector + Deduper (writes raw items & embeddings)
   └─ 06:30 Asia/Colombo (01:00 UTC) ──▶ Digest Pipeline (writes daily top-40 feed)
            │
            ▼  (Direct TLS Postgres connection via DATABASE_URL)
   Supabase Free Postgres (pgvector)
            ▲
            │  (Read-only queries)
   FastAPI Server (Render Free Web Service or Google Cloud Run)
            ▲
            │  (HTTPS JSON)
   Flutter Android App
```

---

## 2. Components

### Database: Supabase Free Postgres (`pgvector`)
- Hosts all application tables, `pgvector` embeddings (`embedding_cache`, story cluster vectors), `llm_cache`, and `llm_usage`.
- Enable the `vector` extension once in Supabase SQL Editor (`CREATE EXTENSION IF NOT EXISTS vector;`) or via Alembic (`0001_create_llm_tables.py`).
- **Connection string note:**
  - For Alembic migrations and GitHub Actions jobs, use Supabase's **Session Pooler** (IPv4-compatible) or direct connection URL with `postgresql+asyncpg://...`.
  - GitHub-hosted runners run on IPv4; Supabase's Session Pooler (`aws-0-<region>.pooler.supabase.com:5432`) supports IPv4 and prepared statements cleanly for `asyncpg`.
  - If using Supabase's Transaction Pooler (port `6543`), disable `asyncpg` statement caching (`statement_cache_size=0`).

### Scheduled Jobs: GitHub Actions Cron
- **Collection workflow** ([collect.yml](../.github/workflows/collect.yml)):
  - Schedule: `*/30 * * * *` (every 30 minutes).
  - Keeps Supabase active continuously (prevents the 7-day inactivity pause on the free plan).
- **Daily digest workflow** ([digest.yml](../.github/workflows/digest.yml)):
  - Schedule: `0 1 * * *` (01:00 UTC = **06:30 Asia/Colombo**, since Sri Lanka is fixed at UTC+05:30 with no DST).
  - Runs classification, impact analysis, verification, ranking, and writing, staying strictly under `DAILY_BUDGET_USD` and `MONTHLY_BUDGET_USD`.
- **Note on private repos:** With 48 collection runs/day (~1,440 runs/month) + 30 digest runs/month, keep workflow runtime minimal (~30–60s via pip/uv dependency caching) if the repo is private, or keep the repo public for unlimited GitHub-hosted runner minutes.

### API Server: Render Free Web Service or Google Cloud Run
Both configurations are included so either host can be chosen:
- **Option A — Render Free Web Service** ([render.yaml](../render.yaml)):
  - Zero-config Blueprint using Docker ([backend/Dockerfile](../backend/Dockerfile)).
  - Spins down after 15 minutes of no HTTP traffic (~1 min cold start when the Android app opens after idle).
  - Reads only from Supabase, so spin-down has zero effect on data freshness.
- **Option B — Google Cloud Run** ([backend/Dockerfile](../backend/Dockerfile)):
  - Deploy the same container image to a Tier-1 region (e.g., `us-central1`) with `--min-instances=0` (scales to zero when idle, fast cold start, generous monthly free tier).
  - Requires a Google Cloud billing account attached even when staying within the free tier.

---

## 3. Secrets Management

Never commit `.env` or real keys. Configure secrets separately in:
1. **Local dev:** `backend/.env` (gitignored).
2. **GitHub Actions:** Repository Settings → Secrets and variables → Actions (`DATABASE_URL`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `LLM_CHEAP_MODEL`, `LLM_MID_MODEL`, `LLM_STRONG_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `DAILY_BUDGET_USD`, `MONTHLY_BUDGET_USD`, news API keys).
3. **Render / Cloud Run:** Service environment variables (`DATABASE_URL`, `APP_ENV=production`, `CORS_ORIGINS`). The API server only needs read access to `DATABASE_URL` and does **not** even need LLM/news API keys once all pipeline stages run in GitHub Actions!

---

## 4. Config Files Implemented

- [backend/Dockerfile](../backend/Dockerfile) — Container image for FastAPI & CLI/job execution.
- [render.yaml](../render.yaml) — Render free-tier web service blueprint.
- [.github/workflows/collect.yml](../.github/workflows/collect.yml) — 30-minute collection cron workflow.
- [.github/workflows/digest.yml](../.github/workflows/digest.yml) — 06:30 `Asia/Colombo` (01:00 UTC) daily digest cron workflow.
