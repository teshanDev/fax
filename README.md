# FAX — Personal News-Intelligence Monorepo

A personal news-intelligence app delivering a daily feed of the **top 10 stories across 4 fields (40 total)**—Tech, Sri Lankan legal/economic, Stock market (CSE + global), and Global economics—ranked strictly by **impact on your life**.

See [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) for the complete specification, personal profile, confidence labeling, rules, and pipeline architecture.

---

## Monorepo Structure

```text
/backend   Python 3.11+, FastAPI, SQLAlchemy (async), Alembic, Postgres + pgvector (docker-compose)
/app       Flutter (Riverpod, Dio, go_router)
/docs      Source-of-truth project documentation
```

---

## Prerequisites

- **Python 3.11+**
- **Docker & Docker Compose** (for Postgres + pgvector)
- **Flutter SDK**
- **Make** (optional; all commands can also be run directly)

---

## Quick Start

### 1. Start Postgres with `pgvector`

```bash
cd backend
cp .env.example .env
docker compose up -d
```

Verify Postgres is healthy:

```bash
docker compose ps
```

### 2. Set Up & Run the Backend (FastAPI)

Create a virtual environment, install dependencies, run Alembic migrations, and start the server:

**Windows (PowerShell):**

```powershell
cd backend
copy .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**macOS / Linux:**

```bash
cd backend
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Verify the health-check endpoint:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok","service":"fax-backend","database":"connected"}
```

*(If Postgres is not started yet, `GET /health` still returns `status: "ok"` with `database: "unavailable"`.)*

### 3. Run the Flutter App

```bash
cd app
flutter pub get
flutter run
```

By default, the app calls:
- `http://10.0.2.2:8000` on Android emulator
- `http://localhost:8000` on Web, Windows, macOS, and iOS simulator

To point at a physical device or custom backend URL:

```bash
flutter run --dart-define=API_BASE_URL=http://192.168.1.100:8000
```

When the backend is reachable, the home screen displays **`Backend OK`**.

---

## Tests

```bash
# Backend
cd backend
pytest

# Flutter
cd app
flutter analyze
flutter test
```

---

## Makefile Shortcuts

From the repository root:

```bash
make help
make db-up
make backend-install
make backend-migrate
make backend-run
make backend-test
make app-get
make app-run
make app-test
```
