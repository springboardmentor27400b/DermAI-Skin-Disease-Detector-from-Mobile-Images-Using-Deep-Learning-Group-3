import unittest
from datetime import date, datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

import main


class DashboardCursor:
    def __init__(self, one_results=(), all_results=()):
        self.one_results = iter(one_results)
        self.all_results = iter(all_results)
        self.executions = []
        self.closed = False

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))

    def fetchone(self):
        return next(self.one_results, None)

    def fetchall(self):
        return next(self.all_results, [])

    def close(self):
        self.closed = True


class DashboardConnection:
    def __init__(self, one_results=(), all_results=()):
        self.cursor_instance = DashboardCursor(one_results, all_results)
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


class ResearcherAndMLEngineerDashboardTests(unittest.TestCase):
    user = {
        "id": 18,
        "name": "Fictional Analyst",
        "email": "analyst@example.test",
        "role": "researcher",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(main.get_current_user)
        main.app.dependency_overrides.pop(main.get_current_user, None)

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = self.previous_override

    def authenticate_as(self, role):
        current_user = {**self.user, "role": role}
        main.app.dependency_overrides[main.get_current_user] = lambda: current_user

    def test_researcher_overview_returns_actual_aggregate_data(self):
        self.authenticate_as("researcher")
        connection = DashboardConnection(
            one_results=[(12,)],
            all_results=[
                [("BCC", 4), ("MEL", 8)],
                [(date(2026, 11, 15), 3), (date(2026, 11, 16), 9)],
            ],
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/researcher/overview")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["total_completed_analyses"], 12)
        self.assertEqual(payload["category_distribution"], [
            {"category": "BCC", "count": 4},
            {"category": "MEL", "count": 8},
        ])
        self.assertEqual(payload["daily_activity"][-1]["count"], 9)
        self.assertEqual(payload["dataset"]["name"], "PAD-UFES-20")
        self.assertNotIn("patient_id", str(payload))

    def test_research_history_uses_parameterized_filters_and_paging(self):
        self.authenticate_as("researcher")
        created_at = datetime(2026, 11, 15, tzinfo=timezone.utc)
        connection = DashboardConnection(
            one_results=[(1,)],
            all_results=[[
                ("MEL", 84.2, created_at, "resnet18-v1"),
            ]],
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get(
                "/researcher/history",
                params={
                    "category": "MEL",
                    "search": "MEL",
                    "date_from": "2026-11-15",
                    "date_to": "2026-11-16",
                    "limit": 1,
                    "offset": 0,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["history"][0]["category"], "MEL")
        count_query, count_parameters = connection.cursor_instance.executions[0]
        self.assertIn("p.prediction ILIKE %s", count_query)
        self.assertEqual(
            count_parameters,
            ("MEL", "%MEL%", "%MEL%", date(2026, 11, 15), date(2026, 11, 17)),
        )
        history_query, history_parameters = connection.cursor_instance.executions[1]
        self.assertIn("ORDER BY p.created_at DESC, p.id DESC", history_query)
        self.assertEqual(history_parameters[-2:], (1, 0))

    def test_research_csv_export_has_no_patient_identifiers(self):
        self.authenticate_as("researcher")
        created_at = datetime(2026, 11, 16, tzinfo=timezone.utc)
        connection = DashboardConnection(
            all_results=[[
                ("NEV", 70.0, created_at, "resnet18-v1"),
            ]],
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/researcher/export.csv")

        self.assertEqual(response.status_code, 200)
        self.assertIn("text/csv", response.headers["content-type"])
        self.assertIn("NEV,70.0", response.text)
        self.assertNotIn("patient_id", response.text)
        self.assertNotIn("email", response.text)

    def test_research_history_rejects_reversed_date_range(self):
        self.authenticate_as("researcher")
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid range reached database"),
        ) as get_connection:
            response = TestClient(main.app).get(
                "/researcher/history",
                params={"date_from": "2026-11-16", "date_to": "2026-11-15"},
            )

        self.assertEqual(response.status_code, 422)
        get_connection.assert_not_called()

    def test_ml_engineer_overview_reports_observed_status_without_metrics(self):
        self.authenticate_as("ml_engineer")
        created_at = datetime(2026, 11, 16, tzinfo=timezone.utc)
        connection = DashboardConnection(
            one_results=[(7,)],
            all_results=[
                [("MEL", 5), ("NEV", 2)],
                [("MEL", 81.5, created_at, "resnet18-unversioned")],
            ],
        )
        with (
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main, "model", object()),
            patch.object(main, "class_names", ["MEL", "NEV"]),
            patch.object(main, "MODEL_VERSION", "resnet18-unversioned"),
        ):
            response = TestClient(main.app).get("/ml-engineer/overview")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["model"]["architecture"], "ResNet18")
        self.assertEqual(payload["model"]["input_image_size"], 224)
        self.assertEqual(payload["model"]["categories"], ["MEL", "NEV"])
        self.assertTrue(payload["model"]["loaded"])
        self.assertEqual(payload["prediction_statistics"]["total_patient_predictions"], 7)
        self.assertFalse(payload["training"]["metrics_available"])
        self.assertNotIn("accuracy", payload["training"])
        self.assertNotIn("precision", payload["training"])
        self.assertNotIn("recall", payload["training"])
        self.assertNotIn("f1", payload["training"])

    def test_ml_engineer_overview_does_not_claim_model_is_loaded(self):
        self.authenticate_as("ml_engineer")
        connection = DashboardConnection(one_results=[(0,)], all_results=[[], []])
        with (
            patch.object(main, "get_db_connection", return_value=connection),
            patch.object(main, "model", None),
            patch.object(main, "class_names", []),
        ):
            response = TestClient(main.app).get("/ml-engineer/overview")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["model"]["loaded"])
        self.assertEqual(response.json()["model"]["service_health"], "unavailable")
        self.assertEqual(response.json()["model"]["categories"], [])

    def test_admin_can_access_both_role_data_apis(self):
        self.authenticate_as("admin")
        researcher_connection = DashboardConnection(
            one_results=[(0,)],
            all_results=[[], []],
        )
        with patch.object(main, "get_db_connection", return_value=researcher_connection):
            researcher_response = TestClient(main.app).get("/researcher/overview")
        self.assertEqual(researcher_response.status_code, 200)

        ml_connection = DashboardConnection(one_results=[(0,)], all_results=[[], []])
        with (
            patch.object(main, "get_db_connection", return_value=ml_connection),
            patch.object(main, "model", None),
            patch.object(main, "class_names", []),
        ):
            ml_response = TestClient(main.app).get("/ml-engineer/overview")
        self.assertEqual(ml_response.status_code, 200)

    def test_roles_cannot_access_the_other_role_analytics(self):
        client = TestClient(main.app)
        denied_routes = {
            "patient": (
                "/researcher/overview",
                "/researcher/history",
                "/researcher/export.csv",
                "/ml-engineer/overview",
            ),
            "clinician": (
                "/researcher/overview",
                "/researcher/history",
                "/researcher/export.csv",
                "/ml-engineer/overview",
            ),
            "researcher": ("/ml-engineer/overview",),
            "ml_engineer": (
                "/researcher/overview",
                "/researcher/history",
                "/researcher/export.csv",
            ),
        }
        for role, paths in denied_routes.items():
            self.authenticate_as(role)
            for path in paths:
                with self.subTest(role=role, path=path):
                    with patch.object(
                        main,
                        "get_db_connection",
                        side_effect=AssertionError("Unauthorized route reached database"),
                    ) as get_connection:
                        response = client.get(path)
                    self.assertEqual(response.status_code, 403)
                    get_connection.assert_not_called()

    def test_unauthenticated_user_cannot_access_role_analytics(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated request reached database"),
        ) as get_connection:
            client = TestClient(main.app)
            response = client.get("/researcher/overview")
            model_response = client.get("/ml-engineer/overview")

        self.assertEqual(response.status_code, 401)
        self.assertEqual(model_response.status_code, 401)
        get_connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
