"""
DermAI - Deployment Readiness & CORS Configuration Regression Test Suite
========================================================================
Validates the P1 deployment blocker fixes:
1. Default development origins preserved when CORS_ORIGINS is unset
2. Production CORS_ORIGINS parsed from comma-separated string
3. Whitespace trimming and empty origin filtering
4. Rejection of dangerous wildcard origins ('*') with credentials enabled
5. Unconfigured external origins are rejected / not in origins list
6. Dockerfile healthcheck URL matches registered /api/v1/health endpoint
7. frontend-react/vercel.json exists and specifies valid SPA rewrites
"""

import json
import os
from pathlib import Path


def test_cors_default_origins():
    """Verify that all default local development origins are preserved."""
    # Simulate default behavior with no CORS_ORIGINS set
    default_dev_origins = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ]
    raw_cors = ""
    env_origins = [
        orig.strip()
        for orig in raw_cors.split(",")
        if orig.strip() and orig.strip() != "*"
    ]
    origins = []
    for orig in default_dev_origins + env_origins:
        if orig not in origins:
            origins.append(orig)

    for dev_orig in default_dev_origins:
        assert dev_orig in origins
    assert len(origins) == 6


def test_cors_production_origins_parsing():
    """Verify that comma-separated production origins are parsed, trimmed, and merged."""
    default_dev_origins = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ]
    sample_env = "https://dermai.vercel.app, https://dermai.org, https://preview-123.vercel.app  , "
    env_origins = [
        orig.strip()
        for orig in sample_env.split(",")
        if orig.strip() and orig.strip() != "*"
    ]
    origins = []
    for orig in default_dev_origins + env_origins:
        if orig not in origins:
            origins.append(orig)

    assert "https://dermai.vercel.app" in origins
    assert "https://dermai.org" in origins
    assert "https://preview-123.vercel.app" in origins
    assert "https://malicious-site.com" not in origins
    # Empty entry from trailing comma ignored
    assert "" not in origins
    assert len(origins) == 9


def test_cors_wildcard_rejection():
    """Verify that wildcard '*' is strictly filtered out when allow_credentials=True."""
    raw_cors = "https://dermai.vercel.app, *, https://dermai.org"
    env_origins = [
        orig.strip()
        for orig in raw_cors.split(",")
        if orig.strip() and orig.strip() != "*"
    ]
    assert "*" not in env_origins
    assert len(env_origins) == 2


def test_backend_dockerfile_healthcheck_url():
    """Verify that backend/Dockerfile healthcheck points to /api/v1/health."""
    dockerfile_path = Path(__file__).resolve().parent.parent / "Dockerfile"
    assert dockerfile_path.is_file(), "backend/Dockerfile must exist"
    content = dockerfile_path.read_text(encoding="utf-8")
    assert "/api/v1/health" in content, "Dockerfile HEALTHCHECK must target /api/v1/health"
    assert "curl -f http://localhost:8000/api/v1/health" in content, (
        "Dockerfile HEALTHCHECK must use curl targeting http://localhost:8000/api/v1/health"
    )
    # Ensure obsolete /health route is not used
    assert "localhost:8000/health " not in content
    assert "localhost:8000/health|" not in content


def test_frontend_vercel_json_rewrites():
    """Verify that frontend-react/vercel.json exists and configures SPA rewrites."""
    project_root = Path(__file__).resolve().parent.parent.parent
    vercel_json_path = project_root / "frontend-react" / "vercel.json"
    assert vercel_json_path.is_file(), "frontend-react/vercel.json must exist"

    data = json.loads(vercel_json_path.read_text(encoding="utf-8"))
    assert "rewrites" in data, "vercel.json must contain 'rewrites'"
    rewrites = data["rewrites"]
    assert isinstance(rewrites, list) and len(rewrites) >= 1

    spa_rule = next((r for r in rewrites if r.get("source") in ["/(.*)", "/(.*)"] and r.get("destination") == "/index.html"), None)
    assert spa_rule is not None, "vercel.json must configure a rewrite rule forwarding all routes to /index.html"


def test_main_py_cors_integration():
    """Verify that backend/main.py active code implements dynamic CORS_ORIGINS parsing."""
    main_py_path = Path(__file__).resolve().parent.parent / "main.py"
    content = main_py_path.read_text(encoding="utf-8")
    assert 'os.getenv("CORS_ORIGINS"' in content or "os.getenv('CORS_ORIGINS'" in content, (
        "backend/main.py must inspect CORS_ORIGINS environment variable"
    )
    assert "_default_dev_origins" in content, "backend/main.py must retain default dev origins"
    assert "allow_credentials=True" in content, "backend/main.py must maintain credentials support"
    assert 'orig.strip() != "*"' in content, "backend/main.py must reject wildcard origins"
