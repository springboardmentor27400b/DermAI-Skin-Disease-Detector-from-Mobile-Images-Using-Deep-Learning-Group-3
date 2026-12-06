from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import engine_from_config, inspect, pool

from app.database import Base
from app import models  # noqa: F401 - import all mapped tables before reading metadata

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

database_url = os.environ.get("DATABASE_URL")
if database_url:
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))

target_metadata = Base.metadata
FEATURE_TABLES = {
    "case_follow_ups",
    "model_registrations",
    "notifications",
    "workflow_notifications",
}


def include_object(object_, name, type_, reflected, compare_to) -> bool:
    """Allow autogeneration of the legacy baseline separately from additive tables."""
    if os.getenv("ALEMBIC_BASELINE_ONLY") == "1" and type_ == "table" and name in FEATURE_TABLES:
        return False
    return True


def _preflight_unversioned_database(connection) -> None:
    """Only adopt a legacy schema when differences are additive missing tables."""
    inspector = inspect(connection)
    tables = set(inspector.get_table_names())
    if not tables:
        return
    if "alembic_version" in tables:
        recorded_revisions = connection.exec_driver_sql(
            "SELECT version_num FROM alembic_version"
        ).fetchall()
        if recorded_revisions:
            return

    compare_context = MigrationContext.configure(
        connection,
        opts={"compare_type": True, "compare_server_default": False},
    )
    differences = compare_metadata(compare_context, target_metadata)
    def is_expected_legacy_or_widening_difference(difference) -> bool:
        if not isinstance(difference, tuple):
            return False

        if (
            len(difference) == 7
            and difference[0] == "modify_type"
        ):
            _, _, table_name, column_name, _, existing_type, target_type = difference
            return (
                (table_name, column_name) in {
                    ("analysis_records", "model_version"),
                    ("cases", "model_version"),
                }
                and getattr(existing_type, "length", None) == 80
                and getattr(target_type, "length", None) == 160
            )

        if (
            len(difference) == 4
            and difference[0] == "remove_column"
        ):
            _, schema, table_name, column = difference
            return (
                schema is None
                and table_name == "users"
                and column.name == "profile_photo_url"
            )

        return False
    def is_addition_for_missing_feature_table(difference) -> bool:
        if not isinstance(difference, tuple) or len(difference) < 2:
            return False
        kind, object_ = difference[0], difference[1]
        if kind == "add_table":
            return getattr(object_, "name", None) in FEATURE_TABLES and getattr(object_, "name", None) not in tables
        table = getattr(object_, "table", None)
        return (
            kind in {"add_index", "add_constraint"}
            and getattr(table, "name", None) in FEATURE_TABLES
            and getattr(table, "name", None) not in tables
        )

    unexpected = [
        difference
        for difference in differences
        if not is_addition_for_missing_feature_table(difference)
        and not is_expected_legacy_or_widening_difference(difference)
    ]


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=False,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        pool_pre_ping=True,
    )
    with connectable.connect() as connection:
        _preflight_unversioned_database(connection)
        # Schema comparison performs SELECTs that autobegin a SQLAlchemy 2.x
        # transaction. Close that read transaction before Alembic establishes
        # its migration transaction, otherwise SQLite can roll back the
        # alembic_version write when the connection is closed.
        if connection.in_transaction():
            connection.commit()
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=False,
            include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()
    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
