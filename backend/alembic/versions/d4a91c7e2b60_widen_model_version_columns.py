
"""widen model version columns

Revision ID: d4a91c7e2b60
Revises: b708f4b50d40
"""

from alembic import op
import sqlalchemy as sa


revision = "d4a91c7e2b60"
down_revision = "b708f4b50d40"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Batch mode emits ALTER COLUMN on PostgreSQL and safely rebuilds the
    # table on SQLite, whose ALTER TABLE cannot change a column type directly.
    for table in ("analysis_records", "cases"):
        with op.batch_alter_table(table) as batch_op:
            batch_op.alter_column(
                "model_version",
                existing_type=sa.String(length=80),
                type_=sa.String(length=160),
                existing_nullable=True,
            )


def downgrade() -> None:
    bind = op.get_bind()

    for table in ("analysis_records", "cases"):
        max_length = bind.execute(
            sa.text(
                f"SELECT MAX(LENGTH(model_version)) FROM {table}"
            )
        ).scalar()

        if max_length is not None and max_length > 80:
            raise RuntimeError(
                f"Cannot downgrade {table}.model_version: "
                "values longer than 80 characters exist."
            )

    for table in ("analysis_records", "cases"):
        with op.batch_alter_table(table) as batch_op:
            batch_op.alter_column(
                "model_version",
                existing_type=sa.String(length=160),
                type_=sa.String(length=80),
                existing_nullable=True,
            )
