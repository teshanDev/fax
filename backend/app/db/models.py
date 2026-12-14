"""SQLAlchemy ORM models for LLM caching, cost tracking, collection, and story understanding."""

from datetime import UTC, datetime
import json

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from app.core.config import settings
from app.db.session import Base


class EmbeddingVector(TypeDecorator):
    """Stores pgvector vectors on PostgreSQL and JSON-encoded float lists on SQLite."""

    impl = Text
    cache_ok = True

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect):  # type: ignore[override]
        if dialect.name == "postgresql":
            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):  # type: ignore[override]
        if value is None:
            return None
        vector = [float(x) for x in value]
        if dialect.name == "postgresql":
            return vector
        return json.dumps(vector)

    def process_result_value(self, value, dialect):  # type: ignore[override]
        if value is None:
            return None
        if dialect.name == "postgresql":
            return [float(x) for x in value]
        return [float(x) for x in json.loads(value)]


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class LLMCache(Base):
    """Cached structured LLM outputs keyed by SHA-256(model + prompt + input)."""

    __tablename__ = "llm_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cache_key: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    response_json: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


class LLMUsage(Base):
    """Per-call LLM and embedding usage log for cost tracking and budget enforcement."""

    __tablename__ = "llm_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stage: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    operation: Mapped[str] = mapped_column(String(32), default="chat", nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        index=True,
        nullable=False,
    )


class EmbeddingCache(Base):
    """Cached text embeddings stored in pgvector with dimension from EMBEDDING_DIM."""

    __tablename__ = "embedding_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cache_key: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        EmbeddingVector(settings.embedding_dim),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


class Source(Base):
    """Configured news/data source synchronized from backend/sources.yaml."""

    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    type: Mapped[str] = mapped_column(String(16), nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    field_hint: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    credibility: Mapped[float] = mapped_column(Float, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    articles: Mapped[list["Article"]] = relationship(back_populates="source")


class Story(Base):
    """Clustered real-world event aggregating one or more related articles."""

    __tablename__ = "stories"

    story_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    representative_title: Mapped[str] = mapped_column(String(512), nullable=False)
    centroid_embedding: Mapped[list[float]] = mapped_column(
        EmbeddingVector(settings.embedding_dim),
        nullable=False,
    )
    first_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=False,
    )
    last_updated: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=False,
    )
    article_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    velocity: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    field: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    entities_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    event_type: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    classified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    entity_importance: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    candidate_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_candidate: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    drop_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)

    # Judgment layer fields
    market_impact: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    market_reasoning: Mapped[str | None] = mapped_column(Text, nullable=True)
    who_depends: Mapped[str | None] = mapped_column(Text, nullable=True)
    exposed_chains: Mapped[str | None] = mapped_column(Text, nullable=True)
    worst_consequence: Mapped[str | None] = mapped_column(Text, nullable=True)
    affected_assets_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    second_order_effect: Mapped[str | None] = mapped_column(Text, nullable=True)
    theme: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)

    life_impact: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    why_it_affects_you: Mapped[str | None] = mapped_column(Text, nullable=True)
    matched_profile_tags_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    confidence: Mapped[str | None] = mapped_column(String(32), index=True, nullable=True)
    verification_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    anomaly_boost: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    anomaly_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_score: Mapped[float] = mapped_column(Float, default=0.0, index=True, nullable=False)
    daily_rank: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    selected_for_feed: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    ai_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    judged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    articles: Mapped[list["Article"]] = relationship(back_populates="story")


class MarketAnomaly(Base):
    """Detected abnormal price/volume moves for watchlist tickers via Finnhub."""

    __tablename__ = "market_anomalies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    price: Mapped[float] = mapped_column(Float, nullable=False)
    change_pct: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, default="", nullable=False)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        index=True,
        nullable=False,
    )


class Article(Base):
    """Collected headline and short snippet metadata (no full-text republishing)."""

    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[int] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    story_id: Mapped[int | None] = mapped_column(
        ForeignKey("stories.story_id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    url: Mapped[str] = mapped_column(String(1024), unique=True, index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    snippet: Mapped[str] = mapped_column(Text, default="", nullable=False)
    published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        index=True,
        nullable=True,
    )
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        index=True,
        nullable=False,
    )
    field_hint: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    raw_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        EmbeddingVector(settings.embedding_dim),
        nullable=True,
    )

    source: Mapped["Source"] = relationship(back_populates="articles")
    story: Mapped["Story | None"] = relationship(back_populates="articles")
