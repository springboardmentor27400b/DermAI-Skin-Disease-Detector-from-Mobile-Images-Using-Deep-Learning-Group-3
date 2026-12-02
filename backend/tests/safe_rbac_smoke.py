"""
DermAI Milestone 4: Isolated RBAC smoke tests.
Run from the backend directory with the project Python environment.
"""
import os
import sys
from pathlib import Path

backend = Path(__file__).resolve().parents[1]
production = (backend / "dermai.db").resolve()
test_db = (backend / "tests" / "dermai_test.db").resolve()

if not test_db.is_file():
    raise SystemExit("STOP: Isolated test database missing.")

if test_db == production:
    raise SystemExit("STOP: Test database resolves to production database.")

# Configure database BEFORE importing any DermAI application modules.
os.environ["DATABASE_URL"] = "sqlite:///" + test_db.as_posix()
os.chdir(backend)
sys.path.insert(0, str(backend))

from starlette.testclient import TestClient
from app.database import engine
from app.main import app

actual_db = Path(engine.url.database).resolve()
if actual_db != test_db:
    raise SystemExit("STOP: Backend engine is not using the isolated test database.")

print("Database isolation: VERIFIED")
print("Database:", actual_db)

results = []

def check(name, condition, details):
    results.append(bool(condition))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {details}")

with TestClient(app) as client:
    health = client.get("/health")
    check(
        "Backend health",
        health.status_code == 200,
        f"HTTP {health.status_code}",
    )

    check(
        "Unauthenticated admin protection",
        client.get("/admin/stats").status_code == 401,
        "GET /admin/stats requires authentication",
    )

    credentials = {
        "patient": ("patient@dermai.local", "Patient123!"),
        "clinician": ("clinician@dermai.local", "Clinician123!"),
        "researcher": ("researcher@dermai.local", "Researcher123!"),
        "ml_engineer": ("ml@dermai.local", "MlEngineer123!"),
        "admin": ("admin@dermai.local", "Admin123!"),
    }

    tokens = {}

    for role, (email, password) in credentials.items():
        response = client.post(
            "/auth/login",
            json={"email": email, "password": password},
        )
        body = response.json() if response.status_code == 200 else {}
        valid = (
            response.status_code == 200
            and body.get("role") == role
            and bool(body.get("access_token"))
        )
        check(
            f"{role} authentication",
            valid,
            f"HTTP {response.status_code}",
        )
        if valid:
            tokens[role] = body["access_token"]

    if "admin" in tokens:
        headers = {"Authorization": f"Bearer {tokens['admin']}"}
        response = client.get("/admin/stats", headers=headers)
        check(
            "Admin dashboard access",
            response.status_code == 200,
            f"HTTP {response.status_code}",
        )

    for role in ("patient", "clinician", "researcher", "ml_engineer"):
        if role not in tokens:
            continue
        headers = {"Authorization": f"Bearer {tokens[role]}"}
        response = client.get("/admin/stats", headers=headers)
        check(
            f"{role} blocked from admin",
            response.status_code == 403,
            f"HTTP {response.status_code}",
        )


    print("\n===== ADVANCED ANALYTICS SECURITY =====")

    analytics = client.get("/admin/analytics")
    check(
        "Unauthenticated analytics access blocked",
        analytics.status_code == 401,
        f"HTTP {analytics.status_code}",
    )

    if "admin" in tokens:
        response = client.get(
            "/admin/analytics",
            headers={"Authorization": f"Bearer {tokens['admin']}"},
        )
        valid = (
            response.status_code == 200
            and isinstance(response.json(), dict)
            and "total_users" in response.json()
            and "daily_trends" in response.json()
        )
        check(
            "Advanced Analytics API access",
            valid,
            f"Admin HTTP {response.status_code}",
        )

    for role in ("patient", "clinician", "researcher", "ml_engineer"):
        if role not in tokens:
            continue

        response = client.get(
            "/admin/analytics",
            headers={"Authorization": f"Bearer {tokens[role]}"},
        )

        check(
            f"{role} blocked from analytics",
            response.status_code == 403,
            f"HTTP {response.status_code}",
        )

print()
print("=" * 55)
print(f"RESULT: {sum(results)} / {len(results)} checks passed")
print("=" * 55)

sys.exit(0 if results and all(results) else 1)
