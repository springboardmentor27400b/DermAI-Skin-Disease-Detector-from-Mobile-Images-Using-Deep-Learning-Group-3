import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import main


class FakeCursor:
    def __init__(self, user):
        self.user = user
        self.query = None
        self.parameters = None
        self.executions = []
        self.closed = False

    def execute(self, query, parameters):
        self.query = query
        self.parameters = parameters
        self.executions.append((query, parameters))

    def fetchone(self):
        return self.user

    def close(self):
        self.closed = True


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


class ProfileManagementTests(unittest.TestCase):
    current_user = {
        "id": 42,
        "name": "Existing Name",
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

    def test_authenticated_user_can_update_own_name(self):
        updated_user = (
            42,
            "Updated Name",
            "user@example.test",
            "patient",
        )
        connection = FakeConnection(updated_user)

        with patch.object(
            main,
            "get_db_connection",
            return_value=connection,
        ) as get_connection:
            response = TestClient(main.app).patch(
                "/auth/me",
                json={"name": "  Updated Name  "},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "id": 42,
                "name": "Updated Name",
                "email": "user@example.test",
                "role": "patient",
            },
        )
        get_connection.assert_called_once_with()
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            ("Updated Name", self.current_user["id"]),
        )
        profile_query = connection.cursor_instance.executions[0][0]
        self.assertIn("SET full_name = %s", profile_query)
        self.assertNotIn("email =", profile_query)
        self.assertNotIn("role =", profile_query)
        self.assertNotIn("is_active =", profile_query)
        self.assertNotIn("password_hash =", profile_query)
        self.assertEqual(
            connection.cursor_instance.executions[1][1][1],
            "profile_updated",
        )
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)
        self.assertTrue(connection.cursor_instance.closed)
        self.assertTrue(connection.closed)

    def test_clinician_can_update_own_name(self):
        self.current_user = {
            **self.current_user,
            "role": "clinician",
        }
        connection = FakeConnection(
            (
                42,
                "Updated Clinician",
                "user@example.test",
                "clinician",
            )
        )

        with patch.object(
            main,
            "get_db_connection",
            return_value=connection,
        ):
            response = TestClient(main.app).patch(
                "/auth/me",
                json={"name": "Updated Clinician"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["role"], "clinician")
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            ("Updated Clinician", self.current_user["id"]),
        )
        self.assertEqual(
            connection.cursor_instance.executions[1][1][1],
            "profile_updated",
        )
        self.assertEqual(connection.commits, 1)

    def test_unauthenticated_request_is_rejected(self):
        main.app.dependency_overrides.pop(main.get_current_user, None)

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated request reached database"),
        ) as get_connection:
            response = TestClient(main.app).patch(
                "/auth/me",
                json={"name": "Updated Name"},
            )

        self.assertEqual(response.status_code, 401)
        get_connection.assert_not_called()

    def test_invalid_names_are_rejected_without_database_access(self):
        invalid_names = ("", " ", "A", "A" * 101)

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid name reached database"),
        ) as get_connection:
            for name in invalid_names:
                with self.subTest(name=name):
                    response = TestClient(main.app).patch(
                        "/auth/me",
                        json={"name": name},
                    )

                    self.assertEqual(response.status_code, 422)

        get_connection.assert_not_called()

    def test_protected_fields_are_rejected_without_database_access(self):
        protected_fields = {
            "email": "changed@example.test",
            "role": "admin",
            "is_active": False,
            "password_hash": "changed-hash",
        }

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Protected field reached database"),
        ) as get_connection:
            for field, value in protected_fields.items():
                with self.subTest(field=field):
                    response = TestClient(main.app).patch(
                        "/auth/me",
                        json={"name": "Updated Name", field: value},
                    )

                    self.assertEqual(response.status_code, 422)

        get_connection.assert_not_called()

    def test_missing_profile_is_not_committed(self):
        connection = FakeConnection(None)

        with patch.object(
            main,
            "get_db_connection",
            return_value=connection,
        ):
            response = TestClient(main.app).patch(
                "/auth/me",
                json={"name": "Updated Name"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertTrue(connection.closed)

    def test_database_error_is_reported_and_rolled_back(self):
        connection = FakeConnection(None)
        connection.cursor_instance.execute = unittest.mock.Mock(
            side_effect=RuntimeError("database failure")
        )

        with patch.object(
            main,
            "get_db_connection",
            return_value=connection,
        ):
            response = TestClient(main.app).patch(
                "/auth/me",
                json={"name": "Updated Name"},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["detail"], "Profile update failed")
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)
        self.assertTrue(connection.cursor_instance.closed)
        self.assertTrue(connection.closed)


if __name__ == "__main__":
    unittest.main()
