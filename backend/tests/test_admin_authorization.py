import unittest
from unittest.mock import patch

import jwt
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main


ADMIN_ENDPOINTS = (
    ("GET", "/admin/overview", None),
    ("GET", "/admin/users", None),
    ("GET", "/admin/activity", None),
    ("PATCH", "/admin/users/7/role", {"role": "patient"}),
    ("PATCH", "/admin/users/7/status", {"is_active": False}),
)

CLINICIAN_ENDPOINTS = (
    ("GET", "/clinician/overview", None),
    ("GET", "/clinician/patients", None),
    ("GET", "/clinician/activity", None),
    ("GET", "/clinician/predictions", None),
    ("POST", "/cases/123/risk-assessments", {"risk_category": "low_risk", "reason": "Authorization test"}),
)

PROTECTED_ENDPOINTS = ADMIN_ENDPOINTS + CLINICIAN_ENDPOINTS + (
    ("GET", "/patient/predictions", None),
    ("GET", "/auth/me", None),
)


class FakeCursor:
    def __init__(self, user):
        self.user = user

    def execute(self, query, parameters):
        self.parameters = parameters

    def fetchone(self):
        return self.user

    def close(self):
        pass


class FakeConnection:
    def __init__(self, user):
        self.cursor_instance = FakeCursor(user)

    def cursor(self):
        return self.cursor_instance

    def close(self):
        pass


class AdminAuthorizationTests(unittest.TestCase):
    def request_as_role(self, role, method, path, body=None):
        previous_override = main.app.dependency_overrides.get(
            main.get_current_user
        )
        main.app.dependency_overrides[main.get_current_user] = lambda: {
            "id": 7,
            "name": "Test User",
            "email": "test@example.test",
            "role": role,
        }

        try:
            with patch.object(
                main,
                "get_db_connection",
                side_effect=AssertionError("Route test must not access the database"),
            ):
                return TestClient(main.app).request(
                    method,
                    path,
                    json=body,
                )
        finally:
            if previous_override is None:
                main.app.dependency_overrides.pop(main.get_current_user, None)
            else:
                main.app.dependency_overrides[main.get_current_user] = previous_override

    def request_unauthenticated(self, method, path, body=None):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Route test must not access the database"),
        ):
            return TestClient(main.app).request(
                method,
                path,
                json=body,
            )

    def credentials(self, user_id=7):
        token = jwt.encode(
            {
                "sub": str(user_id),
                "token_version": 0,
                "exp": main.datetime.now(main.timezone.utc) + main.timedelta(hours=1),
            },
            main.SECRET_KEY,
            algorithm=main.ALGORITHM,
        )
        return token

    def test_missing_credentials_are_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            main.get_current_user(None)

        self.assertEqual(raised.exception.status_code, 401)

    def test_non_admin_is_rejected(self):
        user = (7, "Test Patient", "patient@example.test", "patient", True, 0)
        with patch.object(main, "get_db_connection", return_value=FakeConnection(user)):
            current_user = main.get_current_user(self.credentials())

        with self.assertRaises(HTTPException) as raised:
            main.require_admin(current_user)

        self.assertEqual(raised.exception.status_code, 403)

    def test_admin_is_allowed(self):
        user = (7, "Test Admin", "admin@example.test", "admin", True, 0)
        with patch.object(main, "get_db_connection", return_value=FakeConnection(user)):
            current_user = main.get_current_user(self.credentials())

        self.assertEqual(main.require_admin(current_user)["role"], "admin")

    def test_inactive_account_is_rejected(self):
        user = (7, "Disabled User", "disabled@example.test", "admin", False, 0)
        with patch.object(main, "get_db_connection", return_value=FakeConnection(user)):
            with self.assertRaises(HTTPException) as raised:
                main.get_current_user(self.credentials())

        self.assertEqual(raised.exception.status_code, 401)

    def test_patient_cannot_access_admin_endpoints(self):
        for method, path, body in ADMIN_ENDPOINTS:
            with self.subTest(method=method, path=path):
                response = self.request_as_role("patient", method, path, body)

                self.assertEqual(response.status_code, 403)

    def test_patient_cannot_access_clinician_endpoints(self):
        for method, path, body in CLINICIAN_ENDPOINTS:
            with self.subTest(method=method, path=path):
                response = self.request_as_role("patient", method, path, body)

                self.assertEqual(response.status_code, 403)

    def test_clinician_cannot_access_admin_endpoints(self):
        for method, path, body in ADMIN_ENDPOINTS:
            with self.subTest(method=method, path=path):
                response = self.request_as_role("clinician", method, path, body)

                self.assertEqual(response.status_code, 403)

    def test_researcher_cannot_access_admin_endpoints(self):
        for method, path, body in ADMIN_ENDPOINTS:
            with self.subTest(method=method, path=path):
                response = self.request_as_role("researcher", method, path, body)

                self.assertEqual(response.status_code, 403)

    def test_ml_engineer_cannot_access_admin_endpoints(self):
        for method, path, body in ADMIN_ENDPOINTS:
            with self.subTest(method=method, path=path):
                response = self.request_as_role("ml_engineer", method, path, body)

                self.assertEqual(response.status_code, 403)

    def test_unauthenticated_users_cannot_access_protected_endpoints(self):
        for method, path, body in PROTECTED_ENDPOINTS:
            with self.subTest(method=method, path=path):
                response = self.request_unauthenticated(method, path, body)

                self.assertEqual(response.status_code, 401)

    def test_patient_cannot_promote_themselves_to_admin(self):
        response = self.request_as_role(
            "patient",
            "PATCH",
            "/admin/users/7/role",
            {"role": "admin"},
        )

        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()

