"""Create stories table and add embedding + story_id columns to articles.

Revision ID: 0003_add_understanding_layer
Revises: 0002_create_sources_and_articles
Create Date: 2026-12-13 16:10:00.000000
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

from app.core.config import settings
from app.db.models import EmbeddingVector

revision: str = "0003_add_understanding_layer"
down_revision: str | None = "0002_create_sources_and_articles"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "stories",
        sa.Column("story_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("representative_title", sa.String(length=512), nullable=False),
        sa.Column("centroid_embedding", EmbeddingVector(settings.embedding_dim), nullable=False),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_updated", sa.DateTime(timezone=True), nullable=False),
        sa.Column("article_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("source_count", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("velocity", sa.Float(), nullable=False, server_default="0"),
        sa.Column("field", sa.String(length=32), nullable=True),
        sa.Column("entities_json", sa.Text(), nullable=True),
        sa.Column("event_type", sa.String(length=32), nullable=True),
        sa.Column("classified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("entity_importance", sa.Float(), nullable=False, server_default="0"),
        sa.Column("candidate_score", sa.Float(), nullable=False, server_default="0"),
        sa.Column("is_candidate", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("drop_reason", sa.String(length=128), nullable=True),
        sa.PrimaryKeyConstraint("story_id"),
    )
    op.create_index("ix_stories_first_seen", "stories", ["first_seen"], unique=False)
    op.create_index("ix_stories_last_updated", "stories", ["last_updated"], unique=False)
    op.create_index("ix_stories_field", "stories", ["field"], unique=False)
    op.create_index("ix_stories_event_type", "stories", ["event_type"], unique=False)
    op.create_index("ix_stories_is_candidate", "stories", ["is_candidate"], unique=False)

    with op.batch_alter_table("articles") as batch_op:
        batch_op.add_column(sa.Column("story_id", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column("embedding", EmbeddingVector(settings.embedding_dim), nullable=True),
        )
        batch_op.create_index("ix_articles_story_id", ["story_id"], unique=False)
        batch_op.create_foreign_key(
            "fk_articles_story_id_stories",
            "stories",
            ["story_id"],
            ["story_id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("articles") as batch_op:
        batch_op.drop_constraint("fk_articles_story_id_stories", type_="foreignkey")
        batch_op.drop_index("ix_articles_story_id")
        batch_op.drop_column("embedding")
        batch_op.drop_column("story_id")

    op.drop_index("ix_stories_is_candidate", table_name="stories")
    op.drop_index("ix_stories_event_type", table_name="stories")
    op.drop_index("ix_stories_field", table_name="stories")
    op.drop_index("ix_stories_last_updated", table_name="stories")
    op.drop_index("ix_stories_first_seen", table_name="stories")
    op.drop_table("stories")
