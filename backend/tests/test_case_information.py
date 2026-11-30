import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

import main


class CaseCursor:
    def __init__(self, rows=()):
        self.rows = rows
        self.executions = []
        self.closed = False

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))

    def fetchall(self):
        return self.rows

    def close(self):
        self.closed = True


class CaseConnection:
    def __init__(self, rows=()):
        self.cursor_instance = CaseCursor(rows)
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


class CaseInformationTests(unittest.TestCase):
    user = {
        "id": 42,
        "name": "Test Patient",
        "email": "patient@example.test",
        "role": "patient",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(
            main.get_current_user
        )
        main.app.dependency_overrides.pop(main.get_current_user, None)

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = (
                self.previous_override
            )

    def authenticate_as(self, role):
        user = {**self.user, "role": role}
        main.app.dependency_overrides[main.get_current_user] = lambda: user

    def test_patient_case_list_is_scoped_to_authenticated_user(self):
        self.authenticate_as("patient")
        connection = CaseConnection(
            rows=[
                (
                    123,
                    91,
                    42,
                    "Test Patient",
                    "patient@example.test",
                    "lesion.jpg",
                    date(2026, 3, 1),
                    "Left forearm",
                    "uploaded_image",
                    "completed",
                    "resnet18-unversioned",
                    "target",
                    datetime(2026, 3, 1, tzinfo=timezone.utc),
                    True,
                    "yes",
                    "no",
                    "unknown",
                    "yes",
                    "no",
                    "unknown",
                    "not_assessed",
                    "same_lesion_not_confirmed",
                    "validated_risk_labels_unavailable",
                    "not_established",
                    {
                        "resolution_width": 512,
                        "resolution_height": 512,
                        "blur_laplacian_variance": 123.45,
                        "brightness_mean": 120.0,
                        "contrast_grayscale_std": 45.6,
                        "clinical_quality_assessment": "not_established",
                    },
                    {
                        "assessment_version": "module8_initial",
                        "risk_category": "not_established",
                        "factors": {
                            "model_confidence": {
                                "value_percent": 81.25,
                                "interpretation": "Model confidence is not clinical risk.",
                            },
                            "historical_analysis": {
                                "previous_case_count": 2,
                                "same_lesion_confirmed": False,
                            },
                            "dataset_supported_clinical_labels": {
                                "dataset": "PAD-UFES-20",
                                "validated_severity_or_risk_labels": False,
                            },
                        },
                        "limitations": ["No validated risk labels in the dataset."],
                    },
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/patient/cases")

        self.assertEqual(response.status_code, 200)
        case = response.json()["cases"][0]
        self.assertEqual(case["case_id"], 123)
        self.assertTrue(case["image_available"])
        self.assertEqual(case["itch"], "yes")
        self.assertEqual(case["grew"], "no")
        self.assertEqual(case["hurt"], "unknown")
        self.assertEqual(case["changed"], "yes")
        self.assertEqual(case["bleed"], "no")
        self.assertEqual(case["elevation"], "unknown")
        self.assertEqual(case["risk_category"], "not_established")
        self.assertEqual(
            case["image_quality_details"]["resolution_width"], 512
        )
        self.assertEqual(
            case["assessment_details"]["assessment_version"],
            "module8_initial",
        )
        self.assertEqual(
            case["assessment_details"]["factors"]["model_confidence"]["value_percent"],
            81.25,
        )
        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("WHERE a.user_id = %s", query)
        self.assertEqual(parameters, (42, 50, 0))
        self.assertEqual(connection.commits, 0)

    def test_non_patient_cannot_read_patient_case_list(self):
        self.authenticate_as("clinician")
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized request reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/patient/cases")

        self.assertEqual(response.status_code, 403)
        get_connection.assert_not_called()

    def test_clinician_can_read_patient_cases_and_access_is_audited(self):
        self.authenticate_as("clinician")
        connection = CaseConnection()

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/clinician/cases")

        self.assertEqual(response.status_code, 200)
        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("u.role = 'patient'", query)
        self.assertEqual(parameters, (100, 0))
        self.assertIn(
            "INSERT INTO audit_events",
            connection.cursor_instance.executions[1][0],
        )
        self.assertEqual(connection.commits, 1)

    def test_clinician_case_list_returns_module8_assessment_details(self):
        self.authenticate_as("clinician")

        image_details = {
            "resolution_width": 512,
            "resolution_height": 512,
            "clinical_quality_assessment": "not_established",
        }
        assessment_details = {
            "assessment_version": "module8_initial",
            "risk_category": "not_established",
            "factors": {
                "model_confidence": {
                    "value_percent": 81.25,
                    "interpretation": "Model confidence is not clinical risk.",
                },
                "dataset_supported_clinical_labels": {
                    "dataset": "PAD-UFES-20",
                    "validated_severity_or_risk_labels": False,
                },
            },
            "limitations": ["No validated risk labels in the dataset."],
        }

        connection = CaseConnection(
            rows=[
                (
                    123, 91, 42, "Test Patient", "patient@example.test",
                    "lesion.jpg", date(2026, 3, 1), "Left forearm",
                    "uploaded_image", "completed", "resnet18-unversioned",
                    "target", datetime(2026, 3, 1, tzinfo=timezone.utc), True,
                    "yes", "no", "unknown", "yes", "no", "unknown",
                    "not_assessed", "same_lesion_not_confirmed",
                    "validated_risk_labels_unavailable", "not_established",
                    image_details, assessment_details,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/clinician/cases")

        self.assertEqual(response.status_code, 200)
        case = response.json()["cases"][0]
        self.assertEqual(case["itch"], "yes")
        self.assertEqual(case["grew"], "no")
        self.assertEqual(case["hurt"], "unknown")
        self.assertEqual(case["changed"], "yes")
        self.assertEqual(case["bleed"], "no")
        self.assertEqual(case["elevation"], "unknown")
        self.assertEqual(case["risk_category"], "not_established")
        self.assertEqual(case["image_quality_details"], image_details)
        self.assertEqual(case["assessment_details"], assessment_details)

        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("u.role = 'patient'", query)
        self.assertEqual(parameters, (100, 0))
        self.assertIn(
            "INSERT INTO audit_events",
            connection.cursor_instance.executions[1][0],
        )
        self.assertEqual(connection.commits, 1)

    def test_admin_can_read_patient_cases(self):
        self.authenticate_as("admin")
        connection = CaseConnection()

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/clinician/cases")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(connection.commits, 1)

    def test_researcher_cannot_read_clinician_case_collection(self):
        self.authenticate_as("researcher")
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized request reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/clinician/cases")

        self.assertEqual(response.status_code, 403)
        get_connection.assert_not_called()

    def test_unauthenticated_user_cannot_read_patient_cases(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated request reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/patient/cases")

        self.assertEqual(response.status_code, 401)
        get_connection.assert_not_called()

    def test_analysis_rejects_blank_body_location_before_database_access(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid metadata reached database"),
        ) as get_connection:
            response = TestClient(main.app).post(
                "/analyze",
                files={"file": ("lesion.jpg", b"image", "image/jpeg")},
                data={"body_location": "   "},
            )

        self.assertEqual(response.status_code, 422)
        get_connection.assert_not_called()

    def test_analysis_rejects_future_capture_date_before_database_access(self):
        future_date = date.today() + timedelta(days=1)
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid metadata reached database"),
        ) as get_connection:
            response = TestClient(main.app).post(
                "/analyze",
                files={"file": ("lesion.jpg", b"image", "image/jpeg")},
                data={"capture_date": future_date.isoformat()},
            )

        self.assertEqual(response.status_code, 422)
        get_connection.assert_not_called()
