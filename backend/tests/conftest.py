
import io
import sys
from pathlib import Path

import pytest
from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import Base, get_db
from main import app


@pytest.fixture
def client(tmp_path):
    """
    Provides a FastAPI TestClient bound to an isolated,
    temporary SQLite test database.
    """
    test_db_path = tmp_path / "test_dermai.db"

    test_engine = create_engine(
        f"sqlite:///{test_db_path}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(bind=test_engine)

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=test_engine,
    )

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    try:
        if hasattr(app.state, "limiter"):
            app.state.limiter.reset()
        with TestClient(app) as test_client:
            test_client.db_session_factory = TestingSessionLocal
            yield test_client
    finally:
        if hasattr(app.state, "limiter"):
            app.state.limiter.reset()
        app.dependency_overrides.clear()
        test_engine.dispose()


@pytest.fixture
def auth_user(client):
    """
    Registers and logs in a test user.
    """
    email = "researcher.test@dermai.org"
    password = "SecurePassword123!"

    reg_resp = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )

    assert reg_resp.status_code == 201
    user_id = reg_resp.json()["id"]

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )

    assert login_resp.status_code == 200

    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    return {
        "id": user_id,
        "email": email,
        "password": password,
        "token": token,
        "headers": headers,
    }


@pytest.fixture
def db_session(client):
    db = client.db_session_factory()
    try:
        yield db
    finally:
        db.close()


def make_test_image(format="JPEG", size=(320, 240), color=(180, 50, 50)):
    """
    Generates an in-memory test image.
    """
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=format)
    buf.seek(0)
    return buf
