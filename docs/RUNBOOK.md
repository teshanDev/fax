# FAX Backend Runbook (Windows PowerShell)

Operational commands for verifying environment health and running the end-to-end news-intelligence pipeline (`collect -> understand -> judge`) from Windows PowerShell.

---

## Prerequisites

From the repository root (`E:\Projects\FAX`):

```powershell
Set-Location backend
.\.venv\Scripts\Activate.ps1
```

Make sure PostgreSQL (`pgvector`) is running and migrations are up to date before running the pipeline:

```powershell
docker compose up -d
alembic upgrade head
```

*(If you prefer not to activate `.venv`, replace `python` below with `.\.venv\Scripts\python.exe`.)*

---

## 1. Environment & Dependency Doctor (`python -m app.doctor`)

Runs pre-flight checks without printing any secret keys:

- Database connectivity (`SELECT 1`)
- `pgvector` extension installed
- Alembic migration revision at `head`
- Configured API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `FINNHUB_API_KEY`, optional keys — never printed)
- Reachability of all enabled news sources in `backend/sources.yaml`
- `backend/llm_pricing.yaml` pricing entries for every configured primary and fallback model
- `DAILY_BUDGET_USD` / `MONTHLY_BUDGET_USD` configuration and remaining spend headroom

**Run (inside `backend/`):**

```powershell
Set-Location E:\Projects\FAX\backend
.\.venv\Scripts\python.exe -m app.doctor
```

Or with the virtual environment activated:

```powershell
python -m app.doctor
```

**Exit codes:**
- `0` — All checks passed (`[PASS]`).
- `1` — One or more checks failed (`[FAIL]`) with an actionable `Fix:` hint printed beneath each failure.

---

## 2. End-to-End Pipeline Run (`python -m app.run_all`)

Executes `collect -> understand -> judge` on real data while respecting the LLM/embedding cache (`llm_cache`, `embedding_cache`) and hard budget caps (`DAILY_BUDGET_USD`, `MONTHLY_BUDGET_USD`).

**Run (inside `backend/`):**

```powershell
Set-Location E:\Projects\FAX\backend
.\.venv\Scripts\python.exe -m app.run_all
```

Or with the virtual environment activated:

```powershell
python -m app.run_all
```

**What it prints:**
- **Collect:** sources succeeded/failed, fetched/inserted/skipped counts, and per-field counts (`tech`, `lk_legal_econ`, `stocks`, `global_econ`).
- **Understand:** articles embedded, clustering stats, stories classified, candidate funnel counts, and candidate counts per field.
- **Judge:** candidates loaded, Finnhub anomalies detected, AI-scored vs. budget-fallback counts, and selected daily feed counts per field.
- **Errors / Warnings:** per-source errors, stage failures, or budget-cap fallback notices.
- **Real LLM Cost & Cache:** per-stage and total USD cost, live calls, cache hits, token counts for the run, plus today's and monthly spend against budget caps.

**Stop behavior:**
- Stops immediately with exit code `1` and a `STOPPED at '<stage>': ...` message if a stage fails or returns zero items.

---

## 3. Useful Companion Commands

```powershell
# Inspect cumulative today/month LLM spend by stage
.\.venv\Scripts\python.exe -m app.llm.usage

# Start the read-only FastAPI server
.\.venv\Scripts\uvicorn.exe app.main:app --reload --host 0.0.0.0 --port 8000

# Run backend unit tests
.\.venv\Scripts\python.exe -m pytest
```
