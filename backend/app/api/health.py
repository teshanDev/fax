"""Health-check endpoint."""

import asyncio

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import text

from app.db.session import get_engine

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Schema returned by GET /health."""

    status: str
    service: str
    database: str


async def _check_database() -> str:
    """Return 'connected' if Postgres responds quickly, otherwise 'unavailable'."""
    try:
        async def _ping() -> None:
            async with get_engine().connect() as conn:
                await conn.execute(text("SELECT 1"))

        await asyncio.wait_for(_ping(), timeout=1.0)
        return "connected"
    except Exception:
        return "unavailable"


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report backend liveness and optional Postgres connectivity."""
    db_status = await _check_database()
    return HealthResponse(
        status="ok",
        service="fax-backend",
        database=db_status,
    )
