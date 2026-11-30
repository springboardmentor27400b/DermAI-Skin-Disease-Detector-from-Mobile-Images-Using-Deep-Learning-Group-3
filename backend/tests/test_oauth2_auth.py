import unittest
from unittest.mock import patch

import jwt
from fastapi.testclient import TestClient

import main


class FakeCursor:
    def __init__(self, user):
        self.user = user
        self.executions = []

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))

    def fetchone(self):
        return self.user

    def close(self):
        pass


class FakeConnection:
    def __init__(self, user):
        self.cursor_instance = FakeCursor(user)
        self.commits = 0
        self.rollbacks = 0
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


class OAuth2AuthenticationTests(unittest.TestCase):
    user_row = (
        42,
        "Test User",
        "user@example.com",
        "stored-hash",
        "patient",
        True,
        0,
    )

    def test_oauth2_token_generation_and_protected_route_access(self):
        login_connection = FakeConnection(self.user_row)
        profile_connection = FakeConnection(
            (42, "Test User", "user@example.com", "patient", True, 0)
        )

        with (
            patch.object(main.password_hash, "verify", return_value=True),
            patch.object(
                main,
                "get_db_connection",
                side_effect=[login_connection, profile_connection],
            ),
        ):
            client = TestClient(main.app)
            token_response = client.post(
                "/auth/token",
                data={
                    "username": "user@example.com",
                    "password": "test-password",
                },
            )

            self.assertEqual(token_response.status_code, 200)
            token_data = token_response.json()
            self.assertEqual(token_data["token_type"], "bearer")
            claims = jwt.decode(
                token_data["access_token"],
                main.SECRET_KEY,
                algorithms=[main.ALGORITHM],
            )
            self.assertEqual(claims["sub"], "42")
            self.assertEqual(claims["email"], "user@example.com")
            self.assertEqual(claims["token_version"], 0)

            profile_response = client.get(
                "/auth/me",
                headers={
                    "Authorization": f"Bearer {token_data['access_token']}",
                },
            )

        self.assertEqual(profile_response.status_code, 200)
        self.assertEqual(
            profile_response.json(),
            {
                "id": 42,
                "name": "Test User",
                "email": "user@example.com",
                "role": "patient",
                "is_active": True,
            },
        )
        self.assertEqual(login_connection.commits, 1)
        self.assertTrue(login_connection.closed)
        self.assertTrue(profile_connection.closed)

    def test_oauth2_token_rejects_invalid_credentials(self):
        connection = FakeConnection(None)

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).post(
                "/auth/token",
                data={
                    "username": "unknown@example.com",
                    "password": "wrong-password",
                },
            )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Incorrect email or password")
        self.assertEqual(connection.commits, 1)
        self.assertNotIn("wrong-password", response.text)

    def test_swagger_declares_oauth2_password_flow(self):
        schema = TestClient(main.app).get("/openapi.json").json()

        self.assertEqual(
            schema["components"]["securitySchemes"]["OAuth2PasswordBearer"],
            {
                "type": "oauth2",
                "flows": {
                    "password": {
                        "scopes": {},
                        "tokenUrl": "/auth/token",
                    }
                },
            },
        )
        self.assertEqual(
            schema["paths"]["/auth/me"]["get"]["security"],
            [{"OAuth2PasswordBearer": []}],
        )


if __name__ == "__main__":
    unittest.main()
