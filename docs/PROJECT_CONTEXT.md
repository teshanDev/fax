# FAX — Project Context (Source of Truth)

> This document is the canonical specification and architectural source of truth for all future work on FAX. Every backend pipeline stage, ranking prompt, database schema, API endpoint, and Flutter view must conform to the rules and profile defined here.

---

## 1. Goal

Deliver a **daily personal news-intelligence feed** containing the **top 10 stories in each of 4 fields (40 stories total)**:

1. **Tech**
2. **Sri Lankan legal/economic**
3. **Stock market (CSE + global)**
4. **Global economics**

Within each field, stories are **ranked by IMPACT ON MY LIFE**, not general popularity, viral reach, or mainstream media volume.

---

## 2. Core Ranking Principle: "Gossip That Is Secretly Big News"

- **Never miss "gossip that is secretly big news"** (for example, a CEO's personal scandal that moves a company's stock, triggers regulatory scrutiny, or forces a leadership transition).
- Leadership, legal, health, and family stories about high-leverage people and companies **must be scored on their downstream effect**, not their surface tone or tabloid framing.
- Every story must be evaluated on second- and third-order consequences (market pricing, policy shifts, hiring freezes, platform/vendor risk, currency/yield movement).

---

## 3. Personal Life Profile (Used by the Impact Analyst & Ranker)

- **Education & Location:** 3rd-year BSc IT student at **SLIIT (Malabe)**, **AI specialization**, living with parents in **Pitawalgoda, Urugamuwa-Madayama, Sri Lanka**.
- **Work & Career:** Freelance **AI agent/automation developer**; building a career in **IT/AI**.
- **Assets & Money:**
  - **LKR 50,000** in the **CAL Fixed Income** unit trust fund.
  - **1g of 22kt gold**.
- **Hobby:** Music (songwriting, beat production).

### Topic Weighting Derived from Profile

**High-priority topics (highest impact weight):**
- **Macro & Sri Lanka Fixed Income / Currency:** CBSL rates and policy, T-bill/bond yields (directly affects CAL Fixed Income returns), inflation, LKR/USD exchange rate.
- **Gold:** Gold price in **LKR** and **XAU/USD** (directly affects 22kt gold holding).
- **Cost of Living & Policy:** Fuel, electricity, and tax changes; Sri Lankan legal changes affecting students, freelancers, or investors.
- **Education & Career:** Education and university policy (especially affecting SLIIT / private/state IT degrees), IT-sector jobs and hiring trends.
- **Freelancing & AI Ecosystem:** AI tools, model/API pricing, and platform or payment changes affecting freelance AI agent/automation developers (e.g., Upwork/Fiverr/Stripe/Payoneer/Wise/remittance rules, FX controls).
- **Connectivity:** Internet and telecom costs/reliability in Sri Lanka.

**Low-priority topics (explicitly low-weight):**
- Music and AI-music copyright news (relevant only at low weight unless it creates major platform/legal precedent).

---

## 4. Confidence Labels

Every surfaced story **must** carry one of three confidence labels assigned by the Verifier stage:

- **`Confirmed`** — Corroborated by primary sources (official filings, regulator releases, company statements) or multiple independent reputable outlets.
- **`Developing`** — Credible early reporting or ongoing events where key facts or outcomes are still unfolding.
- **`Unverified rumor`** — Single-source, leaked, social, or speculative reports (including high-impact leadership/market rumors) surfaced with an explicit warning rather than suppressed.

---

## 5. Non-Negotiable Rules & Constraints

1. **Client Scope (Android Only):** Target **Android** exclusively for the Flutter client to keep UI, testing, and deployment lean.
2. **Secrets & API Keys Backend-Only:** All LLM, embedding, and news/market API keys live exclusively on the backend (`.env` / CI secrets, never logged, never committed). The Flutter app **never** calls an LLM or news API directly.
3. **Budget-First LLM Strategy:** Start cheap.
   - **Default LLM provider:** OpenAI (`LLM_PROVIDER=openai`).
   - **Fallback provider:** Gemini free tier (`LLM_FALLBACK_PROVIDER=gemini`) on rate-limit/5xx/provider failure.
   - **Hard budget ceilings:** Configurable `DAILY_BUDGET_USD` and `MONTHLY_BUDGET_USD` via environment variables. When exceeded, raise `BudgetExceededError`; pipeline stages skip gracefully, log the event, and keep going with existing data.
   - **No hardcoded models or prices:** All model IDs (`LLM_CHEAP_MODEL`, `LLM_MID_MODEL`, `LLM_STRONG_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`) live in env vars, and token pricing lives in `backend/llm_pricing.yaml`.
   - **Caching:** LLM responses (`hash(model + prompt + input)`) and embeddings (`pgvector`) are cached in Postgres so we never pay twice for the same input.
4. **No Full-Text Republishing:** Store headlines, short snippets, metadata, embeddings, and our own generated summaries/impact analyses only. Never store or republish full article bodies.
5. **Always Link Sources:** Every story and claim shown to the user must link back to its original source URL(s).

---

## 6. System Architecture

### End-to-End Pipeline

```text
Collector -> Deduper/Clusterer -> Classifier -> Impact Analyst -> Verifier -> Editor/Ranker -> Writer -> FastAPI -> Flutter (Android)
```

1. **Collector:** Ingests headlines, snippets, URLs, and timestamps from configured feeds/APIs (RSS, news APIs, CSE/CBSL/market announcements).
2. **Deduper / Clusterer:** Normalizes URLs/titles and uses `pgvector` embeddings to group duplicate coverage of the same underlying event into story clusters.
3. **Classifier:** Assigns each cluster to one of the 4 target fields (`Tech`, `Sri Lankan legal/economic`, `Stock market (CSE + global)`, `Global economics`) or discards irrelevant items.
4. **Impact Analyst:** Evaluates each cluster against the Personal Life Profile (Section 3) and the downstream-effect principle (Section 2), producing structured impact reasons and a life-impact score.
5. **Verifier:** Cross-checks claims across sources in the cluster and assigns the confidence label (`Confirmed` | `Developing` | `Unverified rumor`).
6. **Editor / Ranker:** Ranks clusters by life impact within each of the 4 fields and selects the daily **top 10 per field (40 total)**, preserving high-impact "secretly big news" items.
7. **Writer:** Generates concise, original summaries, "Why this matters to you" bullets, and source links (no full-text copying).
8. **FastAPI (Read-Only API):** Serves the curated daily feed, story details, and operational endpoints over HTTP/JSON backed by Supabase Postgres (`pgvector`). Deployed on Render free tier or Google Cloud Run.
9. **Scheduled Background Jobs (Write Path):** GitHub Actions cron jobs execute collection every 30 minutes and the daily digest at 6:30am `Asia/Colombo` (01:00 UTC), writing directly to Supabase Postgres. Because the API server only reads from Postgres, scheduled ingestion and ranking continue working even when the API server sleeps.
10. **Flutter (Android):** Android client (Riverpod, Dio, go_router) consuming only the FastAPI backend.

---

## 7. Tech Stack & Monorepo Layout

```text
/backend             Python 3.11+, FastAPI, SQLAlchemy (async), Alembic, Postgres + pgvector
/backend/app/llm     Provider-agnostic LLM + embedding layer, cache, pricing, cost tracking, budget guard
/app                 Flutter Android client (Riverpod, Dio, go_router)
/docs                Documentation & specifications (PROJECT_CONTEXT.md, INFRA.md, FREE_TIER_LIMITS.md)
/.github/workflows   GitHub Actions cron jobs (30-min collector, 6:30am Asia/Colombo digest)
```

See [INFRA.md](INFRA.md) for deployment topology and [FREE_TIER_LIMITS.md](FREE_TIER_LIMITS.md) for verified platform quotas.
