import unittest
from datetime import date, datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

import main


class FakeCursor:
    def __init__(self, profile_row=None, case_rows=None, note_rows=None):
        self.profile_row = profile_row
        self.case_rows = case_rows or []
        self.note_rows = note_rows or []
        self.executions = []
        self.closed = False
        self.result_index = 0

    def execute(self, query, parameters=None):
        self.executions.append((query, parameters))

    def fetchone(self):
        if self.profile_row is not None:
            row = self.profile_row
            self.profile_row = None
            return row
        return None

    def fetchall(self):
        self.result_index += 1
        if self.result_index == 1:
            return self.case_rows
        if self.result_index == 2:
            return self.note_rows
        return []

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor):
        self.cursor_instance = cursor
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


class PatientDetailsTests(unittest.TestCase):
    patient = {
        "id": 42,
        "name": "Fictional Patient",
        "email": "patient@example.test",
        "role": "patient",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(main.get_current_user)
        main.app.dependency_overrides[main.get_current_user] = lambda: self.patient

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = self.previous_override

    def test_patient_can_view_own_details_without_missing_record_data(self):
        updated = datetime(2026, 11, 20, tzinfo=timezone.utc)
        cursor = FakeCursor(
            profile_row=(42, "Fictional Patient", "patient@example.test", None, None, "", "", updated),
            case_rows=[],
            note_rows=[],
        )
        connection = FakeConnection(cursor)

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/patient/details")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["patient"]["patient_id"], 42)
        self.assertEqual(payload["patient"]["age"], None)
        self.assertEqual(payload["patient"]["gender"], "Not provided")
        self.assertEqual(payload["patient"]["medical_history"], "Not provided")
        self.assertEqual(payload["patient"]["known_allergies"], "Not provided")
        self.assertEqual(payload["analysis_history"], [])
        self.assertEqual(payload["clinical_notes"], [])
        self.assertEqual(cursor.executions[0][1], (42,))
        self.assertIn("WHERE u.id = %s AND u.role = 'patient'", cursor.executions[0][0])
        self.assertEqual(connection.commits, 1)

    def test_patient_details_use_authenticated_user_not_frontend_identity(self):
        cursor = FakeCursor(
            profile_row=(42, "Fictional Patient", "patient@example.test", 35, "female", "", "", None),
            case_rows=[
                (
                    100,
                    91,
                    date(2026, 11, 20),
                    "completed",
                    "resnet18-v1",
                    "MEL",
                    88.25,
                    datetime(2026, 11, 20, 10, 30, tzinfo=timezone.utc),
                    "Back",
                    "mobile_camera",
                    "moderate_risk",
                    "Clinician reason",
                    "Fictional Clinician",
                    datetime(2026, 11, 20, 11, 0, tzinfo=timezone.utc),
                )
            ],
            note_rows=[
                (7, "Read-only fictional note", "Fictional Clinician", datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc))
            ],
        )
        connection = FakeConnection(cursor)

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/patient/details?patient_id=99")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["patient"]["patient_id"], 42)
        self.assertEqual(payload["analysis_history"][0]["prediction"], "MEL")
        self.assertEqual(payload["analysis_history"][0]["confidence"], 88.25)
        self.assertEqual(payload["clinical_notes"][0]["content"], "Read-only fictional note")
        self.assertIn("WHERE a.user_id = %s", cursor.executions[1][0])
        self.assertEqual(cursor.executions[1][1], (42,))
        self.assertIn("WHERE n.patient_id = %s", cursor.executions[2][0])
        self.assertEqual(cursor.executions[2][1], (42,))

    def test_other_roles_are_rejected_before_database_access(self):
        for role in ("clinician", "researcher", "ml_engineer", "admin"):
            with self.subTest(role=role):
                current = {**self.patient, "role": role}
                main.app.dependency_overrides[main.get_current_user] = lambda current=current: current
                with patch.object(
                    main,
                    "get_db_connection",
                    side_effect=AssertionError("Unauthorized details reached database"),
                ) as get_connection:
                    response = TestClient(main.app).get("/patient/details")
                self.assertEqual(response.status_code, 403)
                get_connection.assert_not_called()

    def test_unauthenticated_request_is_rejected(self):
        main.app.dependency_overrides.pop(main.get_current_user, None)
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated details reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/patient/details")
        self.assertEqual(response.status_code, 401)
        get_connection.assert_not_called()

    def test_pdf_download_returns_patient_pdf_and_audit_commit(self):
        cursor = FakeCursor(
            profile_row=(42, "Fictional Patient", "patient@example.test", None, None, "", "", None),
            case_rows=[
                (
                    100,
                    91,
                    date(2026, 11, 20),
                    "completed",
                    "resnet18-v1",
                    "MEL",
                    88.25,
                    datetime(2026, 11, 20, 10, 30, tzinfo=timezone.utc),
                    "Back",
                    "mobile_camera",
                    None,
                    None,
                    None,
                    None,
                )
            ],
            note_rows=[],
        )
        connection = FakeConnection(cursor)

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/patient/details/pdf")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertIn("dermai-patient-details-42.pdf", response.headers["content-disposition"])
        self.assertTrue(response.content.startswith(b"%PDF"))
        audit_call = cursor.executions[-1]
        self.assertIn("INSERT INTO audit_events", audit_call[0])
        self.assertEqual(audit_call[1][1], "patient_details_pdf_downloaded")
        self.assertEqual(connection.commits, 1)

    def test_pdf_multiple_records_and_missing_values_render_without_foreign_data(self):
        report = {
            "patient": {
                "patient_id": 42,
                "full_name": "Fictional Patient",
                "email": "patient@example.test",
                "age": None,
                "gender": "Not provided",
                "contact_information": "Not provided",
                "medical_history": "Not provided",
                "known_allergies": "Not provided",
                "profile_updated_at": None,
            },
            "analysis_history": [
                {
                    "case_id": 100,
                    "prediction_id": 91,
                    "analysis_date": "2026-11-20T10:30:00+00:00",
                    "analysis_status": "completed",
                    "model_version": "resnet18-v1",
                    "prediction": "MEL",
                    "confidence": 88.25,
                    "body_location": "Back",
                    "image_source": "mobile_camera",
                    "clinician_risk_assessment": None,
                },
                {
                    "case_id": 101,
                    "prediction_id": 92,
                    "analysis_date": None,
                    "analysis_status": "pending",
                    "model_version": "Not provided",
                    "prediction": "Not provided",
                    "confidence": None,
                    "body_location": "Not provided",
                    "image_source": "Not provided",
                    "clinician_risk_assessment": None,
                },
            ],
            "clinical_notes": [],
        }
        pdf_bytes = main.patient_details_pdf(report)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 1000)
        self.assertNotIn(b"Fictional Other Patient", pdf_bytes)


if __name__ == "__main__":
    unittest.main()
