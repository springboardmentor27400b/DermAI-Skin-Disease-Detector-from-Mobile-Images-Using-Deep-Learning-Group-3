"""add workflow registry tables

Revision ID: b708f4b50d40
Revises: ec2bcf1e5e0b
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "b708f4b50d40"
down_revision = "ec2bcf1e5e0b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Additive and idempotent for legacy databases previously initialized via create_all."""
    metadata = sa.MetaData()
    # Referenced legacy tables are declared for FK resolution but excluded
    # from create_all; this revision never creates or alters them.
    sa.Table("users", metadata, sa.Column("id", sa.Integer(), primary_key=True))
    sa.Table("cases", metadata, sa.Column("id", sa.Integer(), primary_key=True))
    sa.Table("analysis_records", metadata, sa.Column("id", sa.Integer(), primary_key=True))
    model_registrations = sa.Table(
        "model_registrations", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("run_id", sa.String(160), nullable=False),
        sa.Column("architecture", sa.String(80), nullable=False),
        sa.Column("model_version", sa.String(160)),
        sa.Column("availability_state", sa.String(40), nullable=False),
        sa.Column("metadata_snapshot", sa.JSON(), nullable=False),
        sa.Column("registered_by_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("registered_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", name="uq_model_registration_run"),
    )
    sa.Index("ix_model_registrations_id", model_registrations.c.id)

    case_follow_ups = sa.Table(
        "case_follow_ups", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("case_id", sa.Integer(), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_by_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("due_at", sa.DateTime(timezone=True)),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("plan", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("request_id", name="uq_case_follow_up_request"),
    )
    sa.Index("ix_case_follow_ups_case_id", case_follow_ups.c.case_id)
    sa.Index("ix_case_follow_ups_created_by_id", case_follow_ups.c.created_by_id)
    sa.Index("ix_case_follow_ups_id", case_follow_ups.c.id)

    notifications = sa.Table(
        "notifications", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("recipient_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", sa.Integer(), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("follow_up_id", sa.Integer(), sa.ForeignKey("case_follow_ups.id", ondelete="CASCADE"), nullable=False),
        sa.Column("event_type", sa.String(32), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True)),
    )
    sa.Index("ix_notifications_case_id", notifications.c.case_id)
    sa.Index("ix_notifications_follow_up_id", notifications.c.follow_up_id)
    sa.Index("ix_notifications_id", notifications.c.id)
    sa.Index("ix_notifications_recipient_id", notifications.c.recipient_id)

    workflow_notifications = sa.Table(
        "workflow_notifications", metadata,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("recipient_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("case_id", sa.Integer(), sa.ForeignKey("cases.id", ondelete="CASCADE"), nullable=False),
        sa.Column("analysis_id", sa.Integer(), sa.ForeignKey("analysis_records.id", ondelete="CASCADE")),
        sa.Column("event_type", sa.String(40), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("source_key", sa.String(180), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("read_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("source_key", name="uq_workflow_notification_source"),
    )
    sa.Index("ix_workflow_notifications_analysis_id", workflow_notifications.c.analysis_id)
    sa.Index("ix_workflow_notifications_case_id", workflow_notifications.c.case_id)
    sa.Index("ix_workflow_notifications_id", workflow_notifications.c.id)
    sa.Index("ix_workflow_notifications_recipient_id", workflow_notifications.c.recipient_id)

    metadata.create_all(
        op.get_bind(),
        tables=[
            table for table in metadata.sorted_tables
            if table.name in {
                "model_registrations", "case_follow_ups", "notifications", "workflow_notifications"
            }
        ],
        checkfirst=True,
    )


def downgrade() -> None:
    bind = op.get_bind()
    for table_name in (
        "workflow_notifications",
        "notifications",
        "case_follow_ups",
        "model_registrations",
    ):
        if sa.inspect(bind).has_table(table_name):
            op.drop_table(table_name)
