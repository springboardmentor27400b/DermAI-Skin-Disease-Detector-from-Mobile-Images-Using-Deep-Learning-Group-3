from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app import main


def test_health_check_reports_database_readiness(monkeypatch):
    engine = MagicMock()
    connection = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection
    monkeypatch.setattr(main, "engine", engine)

    response = TestClient(main.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "database": "ready"}
    connection.execute.assert_called_once()


def test_health_check_returns_503_when_database_is_unavailable(monkeypatch):
    engine = MagicMock()
    engine.connect.side_effect = SQLAlchemyError("private connection detail")
    monkeypatch.setattr(main, "engine", engine)

    response = TestClient(main.app).get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database is not ready"}
    assert "private connection detail" not in response.text
