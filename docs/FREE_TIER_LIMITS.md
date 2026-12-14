# FAX — Free-Tier Platform Limits

> Verified against official provider documentation. Always re-check provider pricing/quota pages before scaling usage or upgrading plans.

---

## 1. Supabase (Free Plan)

| Resource | Free-Tier Limit | Notes for FAX |
| --- | --- | --- |
| **Database Size** | **500 MB** per project | Plenty for headlines, snippets, summaries, usage logs, and `pgvector` embeddings; prune old raw snippets/cache if approaching cap. |
| **Bandwidth / Egress** | **5 GB / month** | Covers DB queries and API reads easily for a single-user Android feed. |
| **File Storage** | **1 GB** | Not heavily used (FAX stores text/vectors, not media). |
| **Active Projects** | **2 active projects** per organization | Dedicate 1 project to FAX production. |
| **Inactivity Pausing** | Paused after **7 days (1 week)** of inactivity | Data is kept, compute stops until manually restored. **Mitigated automatically** because our 30-minute GitHub Actions collector keeps the DB active daily. |
| **Backups** | None included | Export periodic snapshots via `pg_dump` if needed. |

---

## 2. GitHub Actions

| Repository Type | Compute Allowance / Month | Storage (Artifacts & Packages) | Cache Storage |
| --- | --- | --- | --- |
| **Public Repository** | **Unlimited** minutes on standard GitHub-hosted runners | Standard usage free | **10 GB** per repo |
| **Private Repository (GitHub Free)** | **$12 USD** included compute (~**2,000 standard Linux minutes/month**) | **500 MB** | **10 GB** per repo |

### Practical Math for FAX (Private Repo)
- Collector (`*/30 * * * *`): 48 runs/day × 30 days = **1,440 runs/month**.
- Daily digest (`0 1 * * *`): **30 runs/month**.
- Total = **1,470 runs/month**.
- To stay comfortably inside **2,000 Linux minutes/month** on a private repo, keep each run **≤ 60–75 seconds** using `actions/setup-python` dependency caching (or make the repo public for unlimited standard Linux minutes).

---

## 3. Render (Free / Hobby Workspace)

| Resource | Free-Tier Limit | Notes for FAX |
| --- | --- | --- |
| **Web Service Instance Hours** | **750 free hours / month** per workspace | Enough to cover 1 service 24/7 (~744 hrs/month), and idle spun-down time does not consume hours. |
| **Idle Spin-Down** | Spins down after **15 minutes** of no inbound traffic | Next request triggers a **~1 minute cold start**. Fine for a personal morning feed; background jobs do not hit Render because they write directly to Supabase. |
| **Outbound Bandwidth** | **5 GB / month** (Hobby workspace baseline) | Sufficient for JSON feed responses to one Android client. |
| **Build Pipeline Minutes** | **500 minutes / month** (Hobby workspace baseline) | Keep deploys infrequent or lightweight. |
| **Render Postgres (avoid)** | **1 GB storage**, **expires 30 days after creation** | **Do not use Render Free Postgres** — use Supabase Free Postgres instead. |

---

## 4. Google Cloud Run (Monthly Always-Free Tier)

*Note: Requires a Google Cloud Billing account attached; usage within the monthly free tier is $0.*

### Request-Based Billing (Default, Scale-to-Zero)

| Resource | Monthly Free Tier | Notes for FAX |
| --- | --- | --- |
| **Requests** | **2,000,000 requests / month** | Far exceeds single-user mobile polling. |
| **CPU** | **180,000 vCPU-seconds / month** | Aggregated across billing account. |
| **Memory** | **360,000 GiB-seconds / month** | Aggregated across billing account. |
| **Network Egress** | **1 GiB / month** from North America | Inbound traffic is free; Tier-1 regions (e.g., `us-central1`) have the lowest overage rates. |

### Instance-Based Billing (If Minimum Instances > 0)
- **240,000 vCPU-seconds / month** and **450,000 GiB-seconds / month** (not recommended for FAX free tier since scale-to-zero saves quota).
