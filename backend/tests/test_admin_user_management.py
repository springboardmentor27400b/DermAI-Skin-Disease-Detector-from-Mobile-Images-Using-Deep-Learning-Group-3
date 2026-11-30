import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import main


class FakeCursor:
    def __init__(self, one_results=()):
        self.one_results = iter(one_results)
        self.executions = []
        self.closed = False

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))

    def fetchone(self):
        return next(self.one_results, None)

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, one_results=()):
        self.cursor_instance = FakeCursor(one_results)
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


class AdminUserManagementTests(unittest.TestCase):
    admin = {
        "id": 1,
        "name": "Administrator",
        "email": "admin@example.test",
        "role": "admin",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(main.get_current_user)
        main.app.dependency_overrides[main.get_current_user] = lambda: self.admin

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = self.previous_override

    def test_admin_can_view_individual_user_details_and_audit_the_access(self):
        connection = FakeConnection(
            [(7, "User Name", "user@example.com", "patient", True)]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/admin/users/7")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["email"], "user@example.com")
        self.assertIn("INSERT INTO audit_events", connection.cursor_instance.executions[-1][0])
        self.assertEqual(connection.commits, 1)

    def test_admin_can_update_user_name_and_email_atomically(self):
        connection = FakeConnection(
            [
                ("Old Name", "old@example.test", "patient", True),
                None,
                (7, "New Name", "new@example.com", "patient", True),
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).patch(
                "/admin/users/7",
                json={"name": " New Name ", "email": "NEW@example.com"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["user"]["name"], "New Name")
        self.assertEqual(response.json()["user"]["email"], "new@example.com")
        self.assertIn("LOWER(email) = %s", connection.cursor_instance.executions[1][0])
        self.assertIn("INSERT INTO audit_events", connection.cursor_instance.executions[-1][0])
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)
        self.assertTrue(connection.cursor_instance.closed)
        self.assertTrue(connection.closed)

    def test_admin_cannot_assign_an_email_already_in_use(self):
        connection = FakeConnection(
            [
                ("Old Name", "old@example.test", "patient", True),
                (8,),
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).patch(
                "/admin/users/7",
                json={"email": "existing@example.com"},
            )

        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(len(connection.cursor_instance.executions), 2)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)

    def test_non_admin_cannot_read_or_update_user_details(self):
        main.app.dependency_overrides[main.get_current_user] = lambda: {
            **self.admin,
            "role": "patient",
        }
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized request reached the database"),
        ) as get_connection:
            details = TestClient(main.app).get("/admin/users/7")
            update = TestClient(main.app).patch(
                "/admin/users/7",
                json={"name": "Changed Name"},
            )

        self.assertEqual(details.status_code, 403)
        self.assertEqual(update.status_code, 403)
        get_connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
