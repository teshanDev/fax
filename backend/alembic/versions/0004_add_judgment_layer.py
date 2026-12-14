"""Add judgment layer columns to stories and create market_anomalies table.

Revision ID: 0004_add_judgment_layer
Revises: 0003_add_understanding_layer
Create Date: 2026-12-13 16:20:00.000000
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

revision: str = "0004_add_judgment_layer"
down_revision: str | None = "0003_add_understanding_layer"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "market_anomalies",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("price", sa.Float(), nullable=False),
        sa.Column("change_pct", sa.Float(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False, server_default=""),
        sa.Column("detected_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_market_anomalies_symbol", "market_anomalies", ["symbol"], unique=False)
    op.create_index("ix_market_anomalies_detected_at", "market_anomalies", ["detected_at"], unique=False)

    with op.batch_alter_table("stories") as batch_op:
        batch_op.add_column(sa.Column("market_impact", sa.Float(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("market_reasoning", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("who_depends", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("exposed_chains", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("worst_consequence", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("affected_assets_json", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("second_order_effect", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("theme", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("life_impact", sa.Float(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("why_it_affects_you", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("matched_profile_tags_json", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("confidence", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("verification_reason", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("anomaly_boost", sa.Float(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("anomaly_note", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("final_score", sa.Float(), nullable=False, server_default="0"))
        batch_op.add_column(sa.Column("daily_rank", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("selected_for_feed", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch_op.add_column(sa.Column("ai_status", sa.String(length=32), nullable=False, server_default="pending"))
        batch_op.add_column(sa.Column("judged_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.create_index("ix_stories_theme", ["theme"], unique=False)
        batch_op.create_index("ix_stories_confidence", ["confidence"], unique=False)
        batch_op.create_index("ix_stories_final_score", ["final_score"], unique=False)
        batch_op.create_index("ix_stories_daily_rank", ["daily_rank"], unique=False)
        batch_op.create_index("ix_stories_selected_for_feed", ["selected_for_feed"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("stories") as batch_op:
        batch_op.drop_index("ix_stories_selected_for_feed")
        batch_op.drop_index("ix_stories_daily_rank")
        batch_op.drop_index("ix_stories_final_score")
        batch_op.drop_index("ix_stories_confidence")
        batch_op.drop_index("ix_stories_theme")
        for col in (
            "judged_at",
            "ai_status",
            "selected_for_feed",
            "daily_rank",
            "final_score",
            "anomaly_note",
            "anomaly_boost",
            "verification_reason",
            "confidence",
            "matched_profile_tags_json",
            "why_it_affects_you",
            "life_impact",
            "theme",
            "second_order_effect",
            "affected_assets_json",
            "worst_consequence",
            "exposed_chains",
            "who_depends",
            "market_reasoning",
            "market_impact",
        ):
            batch_op.drop_column(col)

    op.drop_index("ix_market_anomalies_detected_at", table_name="market_anomalies")
    op.drop_index("ix_market_anomalies_symbol", table_name="market_anomalies")
    op.drop_table("market_anomalies")
