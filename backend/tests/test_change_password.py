import unittest
from unittest.mock import patch

import jwt
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main


class FakeCursor:
    def __init__(self, results):
        self.results = iter(results)
        self.executions = []
        self.closed = False

    def execute(self, query, parameters):
        self.executions.append((query, parameters))

    def fetchone(self):
        return next(self.results)

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, results):
        self.cursor_instance = FakeCursor(results)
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


class ChangePasswordTests(unittest.TestCase):
    current_user = {
        "id": 42,
        "name": "Test User",
        "email": "user@example.test",
        "role": "patient",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(
            main.get_current_user
        )
        main.app.dependency_overrides[main.get_current_user] = (
            lambda: self.current_user
        )

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = (
                self.previous_override
            )

    def test_password_change_updates_hash_and_increments_token_version(self):
        connection = FakeConnection(
            [
                ("old-password-hash",),
                (8,),
            ]
        )

        with (
            patch.object(main.password_hash, "verify", return_value=True) as verify,
            patch.object(main.password_hash, "hash", return_value="new-password-hash") as hash_password,
            patch.object(main, "get_db_connection", return_value=connection),
        ):
            response = TestClient(main.app).post(
                "/auth/change-password",
                json={
                    "current_password": "current-pass",
                    "new_password": "new-password",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "password_changed")
        verify.assert_called_once_with("current-pass", "old-password-hash")
        hash_password.assert_called_once_with("new-password")
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            (self.current_user["id"],),
        )
        self.assertEqual(len(connection.cursor_instance.executions), 3)
        update_query, update_parameters = connection.cursor_instance.executions[1]
        self.assertIn("SET password_hash = %s", update_query)
        self.assertIn("token_version = token_version + 1", update_query)
        self.assertEqual(update_parameters, ("new-password-hash", self.current_user["id"]))
        self.assertEqual(
            connection.cursor_instance.executions[2][1][1],
            "password_changed",
        )
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)
        self.assertTrue(connection.cursor_instance.closed)
        self.assertTrue(connection.closed)

    def test_incorrect_current_password_is_rejected_without_update(self):
        connection = FakeConnection([("old-password-hash",)])

        with (
            patch.object(main.password_hash, "verify", return_value=False),
            patch.object(main.password_hash, "hash") as hash_password,
            patch.object(main, "get_db_connection", return_value=connection),
        ):
            response = TestClient(main.app).post(
                "/auth/change-password",
                json={
                    "current_password": "incorrect",
                    "new_password": "new-password",
                },
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Current password is incorrect")
        self.assertEqual(len(connection.cursor_instance.executions), 1)
        hash_password.assert_not_called()
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertTrue(connection.closed)

    def test_unauthenticated_request_is_rejected_without_database_access(self):
        main.app.dependency_overrides.pop(main.get_current_user, None)

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated request reached database"),
        ) as get_connection:
            response = TestClient(main.app).post(
                "/auth/change-password",
                json={
                    "current_password": "current-pass",
                    "new_password": "new-password",
                },
            )

        self.assertEqual(response.status_code, 401)
        get_connection.assert_not_called()

    def test_invalid_new_password_lengths_are_rejected_without_database_access(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid password reached database"),
        ) as get_connection:
            for new_password in ("short7!", "p" * 129):
                with self.subTest(length=len(new_password)):
                    response = TestClient(main.app).post(
                        "/auth/change-password",
                        json={
                            "current_password": "current-pass",
                            "new_password": new_password,
                        },
                    )

                    self.assertEqual(response.status_code, 422)

        get_connection.assert_not_called()

    def token_credentials(self, token_version=None, include_version=True):
        claims = {
            "sub": str(self.current_user["id"]),
            "exp": main.datetime.now(main.timezone.utc) + main.timedelta(hours=1),
        }
        if include_version:
            claims["token_version"] = token_version
        token = jwt.encode(claims, main.SECRET_KEY, algorithm=main.ALGORITHM)
        return token

    def test_old_token_is_rejected_after_password_change_version_increment(self):
        credentials = self.token_credentials(token_version=7)
        connection = FakeConnection(
            [
                (
                    self.current_user["id"],
                    self.current_user["name"],
                    self.current_user["email"],
                    self.current_user["role"],
                    True,
                    8,
                )
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            with self.assertRaises(HTTPException) as raised:
                main.get_current_user(credentials)

        self.assertEqual(raised.exception.status_code, 401)
        self.assertTrue(connection.closed)

    def test_token_without_valid_version_is_rejected_before_database_access(self):
        credentials = self.token_credentials(include_version=False)

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid-version token reached database"),
        ) as get_connection:
            with self.assertRaises(HTTPException) as raised:
                main.get_current_user(credentials)

        self.assertEqual(raised.exception.status_code, 401)
        get_connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
