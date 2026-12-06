from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.security import hash_password
from app.core import media
from app.database import Base, get_db
from app.main import app
from app.models import User  # noqa: F401
from app.models.patient import PatientProfile


@pytest.fixture()
def db_engine(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    original = tmp_path / "original"
    profiles = tmp_path / "profiles"
    processed.mkdir()
    original.mkdir()
    profiles.mkdir()
    monkeypatch.setattr("app.core.storage.PROCESSED_DIR", processed)
    monkeypatch.setattr("app.core.storage.ORIGINAL_DIR", original)
    monkeypatch.setattr("app.core.storage.PROFILES_DIR", profiles)
    monkeypatch.setitem(media._MEDIA_ROOTS, "processed-images", processed)
    monkeypatch.setitem(media._MEDIA_ROOTS, "original-images", original)
    monkeypatch.setitem(media._MEDIA_ROOTS, "profile-photos", profiles)
    monkeypatch.setattr("app.routers.patients.PROFILES_DIR", profiles)
    monkeypatch.setattr("app.core.image_processing.PROCESSED_DIR", processed)
    monkeypatch.setattr("app.core.image_processing.ORIGINAL_DIR", original)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def db_session(db_engine):
    TestingSession = sessionmaker(
        bind=db_engine,
        autoflush=False,
        autocommit=False,
    )
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def create_user(db_session, email, role, password="password12", name=None):
    user = User(
        full_name=name or role.replace("_", " ").title(),
        email=email,
        hashed_password=hash_password(password),
        role=role,
        is_active=True,
    )
    db_session.add(user)
    db_session.flush()
    if role == "patient":
        db_session.add(PatientProfile(user_id=user.id))
    db_session.commit()
    db_session.refresh(user)
    return user


def auth_header(client, email, password="password12"):
    response = client.post(
        "/auth/login",
        data={"username": email, "password": password},
    )
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def png_bytes(width=320, height=320, color=(110, 80, 60)):
    buffer = BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()
