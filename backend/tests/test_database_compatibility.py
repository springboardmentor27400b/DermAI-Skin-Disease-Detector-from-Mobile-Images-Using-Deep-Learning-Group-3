"""
Unit and Integration Tests for PostgreSQL Production Compatibility & Database Configuration.
Verifies URL normalization, pool configuration, and dialect handling for Render PostgreSQL
and SQLite backwards compatibility without connecting to a live production database.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import Column, Integer, String, create_engine, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import declarative_base, sessionmaker

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import build_engine_kwargs, get_database_url


def test_1_database_url_precedence():
    """
    Test 1: DATABASE_URL environment variable takes precedence over individual DB_* variables.
    """
    fake_render_url = "postgres://render_user:secret_pass@dpg-ep123.oregon-postgres.render.com/derm_prod"
    with patch.dict(
        os.environ,
        {
            "DATABASE_URL": fake_render_url,
            "DB_HOST": "localhost",
            "DB_USER": "local_user",
            "DB_PASSWORD": "local_password",
            "DB_NAME": "local_db",
        },
        clear=False,
    ):
        resolved_url = get_database_url()
        assert isinstance(resolved_url, str)
        assert "dpg-ep123.oregon-postgres.render.com" in resolved_url
        assert "local_user" not in resolved_url
        assert "localhost" not in resolved_url


def test_2_postgres_scheme_normalization():
    """
    Test 2: postgres:// scheme (injected by Render/Heroku) is normalized to postgresql+psycopg://.
    """
    raw_url = "postgres://test_user:test_pass@render-db-host:5432/dermai_production"
    with patch.dict(os.environ, {"DATABASE_URL": raw_url}):
        resolved = get_database_url()
        assert resolved.startswith("postgresql+psycopg://")
        assert not resolved.startswith("postgres://")
        assert "test_user:test_pass@render-db-host:5432/dermai_production" in resolved


def test_3_postgresql_scheme_normalization():
    """
    Test 3: Standard postgresql:// scheme is normalized to postgresql+psycopg:// for Psycopg 3.
    """
    raw_url = "postgresql://test_user:test_pass@render-db-host:5432/dermai_production"
    with patch.dict(os.environ, {"DATABASE_URL": raw_url}):
        resolved = get_database_url()
        assert resolved.startswith("postgresql+psycopg://")
        assert "test_user:test_pass@render-db-host:5432/dermai_production" in resolved


def test_4_already_normalized_scheme_unchanged():
    """
    Test 4: postgresql+psycopg:// URLs remain unchanged without redundant driver prefixes.
    """
    raw_url = "postgresql+psycopg://test_user:test_pass@db-host:5432/dermai_db"
    with patch.dict(os.environ, {"DATABASE_URL": raw_url}):
        resolved = get_database_url()
        assert resolved == raw_url
        assert not resolved.startswith("postgresql+psycopg://postgresql+psycopg://")


def test_5_query_parameters_preserved():
    """
    Test 5: Query parameters (e.g. ?sslmode=require&connect_timeout=10) are preserved exactly.
    """
    raw_url = "postgres://usr:pwd@host.render.com/db?sslmode=require&connect_timeout=15"
    with patch.dict(os.environ, {"DATABASE_URL": raw_url}):
        resolved = get_database_url()
        assert resolved.startswith("postgresql+psycopg://")
        assert "?sslmode=require&connect_timeout=15" in resolved


def test_6_special_characters_handling():
    """
    Test 6: Special characters and percent-encoded credentials in connection strings are handled safely.
    """
    raw_url = "postgres://svc%40dermai:P%40ss%23w%25rd1@host.render.com:5432/db"
    with patch.dict(os.environ, {"DATABASE_URL": raw_url}):
        resolved = get_database_url()
        assert resolved.startswith("postgresql+psycopg://")
        assert "svc%40dermai:P%40ss%23w%25rd1@host.render.com:5432/db" in resolved


def test_7_db_env_fallback():
    """
    Test 7: When DATABASE_URL is absent or empty, fallback to DB_* variables works and builds a valid URL.
    """
    env_vars = {
        "DB_USER": "test_app_user",
        "DB_PASSWORD": "test_app_password",
        "DB_HOST": "db-cluster.internal",
        "DB_PORT": "5432",
        "DB_NAME": "dermai_fallback_db",
    }
    with patch.dict(os.environ, env_vars, clear=False):
        if "DATABASE_URL" in os.environ:
            del os.environ["DATABASE_URL"]

        resolved = get_database_url()
        assert isinstance(resolved, URL)
        assert resolved.drivername == "postgresql+psycopg"
        assert resolved.username == "test_app_user"
        assert resolved.host == "db-cluster.internal"
        assert resolved.port == 5432
        assert resolved.database == "dermai_fallback_db"


def test_8_engine_pool_pre_ping_enabled():
    """
    Test 8: pool_pre_ping is enabled for PostgreSQL engines to verify connection liveness.
    """
    pg_url = "postgresql+psycopg://usr:pwd@host.render.com:5432/db"
    kwargs = build_engine_kwargs(pg_url)
    assert kwargs.get("pool_pre_ping") is True

    # Validate that an engine instantiated with these kwargs configures pool_pre_ping
    engine = create_engine(pg_url, **kwargs)
    assert getattr(engine.pool, "_pre_ping", False) is True


def test_9_engine_pool_recycle_defaults_and_override():
    """
    Test 9: pool_recycle defaults to 1800s (30m) and can be configured via DB_POOL_RECYCLE.
    """
    pg_url = "postgresql+psycopg://usr:pwd@host.render.com:5432/db"

    # Default check
    with patch.dict(os.environ, {}, clear=False):
        if "DB_POOL_RECYCLE" in os.environ:
            del os.environ["DB_POOL_RECYCLE"]
        kwargs = build_engine_kwargs(pg_url)
        assert kwargs.get("pool_recycle") == 1800
        engine = create_engine(pg_url, **kwargs)
        assert getattr(engine.pool, "_recycle", None) == 1800

    # Custom override check
    with patch.dict(os.environ, {"DB_POOL_RECYCLE": "900"}):
        kwargs_custom = build_engine_kwargs(pg_url)
        assert kwargs_custom.get("pool_recycle") == 900
        engine_custom = create_engine(pg_url, **kwargs_custom)
        assert getattr(engine_custom.pool, "_recycle", None) == 900


def test_10_sqlite_compatibility_and_in_memory_execution():
    """
    Test 10: SQLite URL creates engine with check_same_thread=False, omits pool_size,
    and supports active session read/write in memory without error.
    """
    sqlite_url = "sqlite:///:memory:"
    with patch.dict(os.environ, {"DATABASE_URL": sqlite_url}):
        resolved = get_database_url()
        assert resolved == sqlite_url

    kwargs = build_engine_kwargs(sqlite_url)
    assert "pool_size" not in kwargs
    assert "max_overflow" not in kwargs
    assert kwargs.get("connect_args") == {"check_same_thread": False}

    # Execute end-to-end table creation and query on SQLite in-memory
    test_engine = create_engine(sqlite_url, **kwargs)
    TestBase = declarative_base()

    class HealthCheckModel(TestBase):
        __tablename__ = "test_health_check"
        id = Column(Integer, primary_key=True)
        status = Column(String(50), nullable=False)

    TestBase.metadata.create_all(bind=test_engine)

    TestSession = sessionmaker(bind=test_engine)
    with TestSession() as session:
        session.add(HealthCheckModel(status="healthy"))
        session.commit()

        result = session.execute(select(HealthCheckModel)).scalars().first()
        assert result is not None
        assert result.status == "healthy"

    test_engine.dispose()


if __name__ == "__main__":
    tests = [
        test_1_database_url_precedence,
        test_2_postgres_scheme_normalization,
        test_3_postgresql_scheme_normalization,
        test_4_already_normalized_scheme_unchanged,
        test_5_query_parameters_preserved,
        test_6_special_characters_handling,
        test_7_db_env_fallback,
        test_8_engine_pool_pre_ping_enabled,
        test_9_engine_pool_recycle_defaults_and_override,
        test_10_sqlite_compatibility_and_in_memory_execution,
    ]
    print(f"Running {len(tests)} database compatibility tests...")
    for idx, test in enumerate(tests, 1):
        test()
        print(f"[{idx}/{len(tests)}] PASS: {test.__name__}")
    print("ALL 10 DATABASE COMPATIBILITY TESTS PASSED SUCCESSFULLY!")
