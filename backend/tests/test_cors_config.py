import pytest

from app.main import parse_cors_origins


def test_cors_defaults_to_local_frontend():
    assert parse_cors_origins("") == ["http://localhost:5173"]


def test_cors_accepts_multiple_explicit_origins():
    assert parse_cors_origins(" https://dermai.example,https://www.dermai.example/ ") == [
        "https://dermai.example",
        "https://www.dermai.example",
    ]


@pytest.mark.parametrize(
    "value",
    ["*", "https://dermai.example/path", "ftp://dermai.example", "https://"],
)
def test_cors_rejects_wildcard_and_non_origin_values(value):
    with pytest.raises(ValueError):
        parse_cors_origins(value)
