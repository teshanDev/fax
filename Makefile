.PHONY: help db-up db-down backend-install backend-migrate backend-run backend-test app-get app-run app-test

help:
	@echo "FAX Monorepo Commands:"
	@echo "  make db-up            Start Postgres + pgvector via docker-compose"
	@echo "  make db-down          Stop Postgres container"
	@echo "  make backend-install  Install backend dependencies into backend/.venv"
	@echo "  make backend-migrate  Run Alembic migrations"
	@echo "  make backend-run      Start FastAPI dev server on http://localhost:8000"
	@echo "  make backend-test     Run backend pytest suite"
	@echo "  make app-get          Run flutter pub get in /app"
	@echo "  make app-run          Run Flutter app (pass API_BASE_URL if needed)"
	@echo "  make app-test         Run Flutter tests"

db-up:
	cd backend && docker compose up -d

db-down:
	cd backend && docker compose down

backend-install:
	cd backend && python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt || (cd backend && .venv/bin/python -m pip install -r requirements.txt)

backend-migrate:
	cd backend && alembic upgrade head

backend-run:
	cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

backend-test:
	cd backend && pytest

app-get:
	cd app && flutter pub get

app-run:
	cd app && flutter run

app-test:
	cd app && flutter test
