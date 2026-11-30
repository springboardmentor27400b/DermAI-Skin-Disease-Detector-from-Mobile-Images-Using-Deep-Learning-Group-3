import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

import main


class FakeCursor:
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


class FakeConnection:
    def __init__(self, one_results=(), all_results=()):
        self.cursor_instance = FakeCursor(one_results, all_results)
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


class PatientInformationTests(unittest.TestCase):
    patient = {
        "id": 42,
        "name": "Fictional Patient",
        "email": "patient@example.test",
        "role": "patient",
    }

    def setUp(self):
        self.previous_override = main.app.dependency_overrides.get(
            main.get_current_user
        )
        self.authenticate_as("patient")

    def tearDown(self):
        if self.previous_override is None:
            main.app.dependency_overrides.pop(main.get_current_user, None)
        else:
            main.app.dependency_overrides[main.get_current_user] = (
                self.previous_override
            )

    def authenticate_as(self, role, user_id=42):
        current_user = {
            **self.patient,
            "id": user_id,
            "role": role,
        }
        main.app.dependency_overrides[main.get_current_user] = (
            lambda: current_user
        )

    def test_patient_can_create_profile_information(self):
        updated_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
        connection = FakeConnection(
            one_results=[
                (42, 34, "female", "Fictional history", "No known allergies", updated_at),
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).put(
                "/patient/profile",
                json={
                    "age": 34,
                    "gender": "female",
                    "medical_history": " Fictional history ",
                    "known_allergies": " No known allergies ",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "patient_id": 42,
                "full_name": "Fictional Patient",
                "email": "patient@example.test",
                "age": 34,
                "gender": "female",
                "medical_history": "Fictional history",
                "known_allergies": "No known allergies",
                "updated_at": updated_at.isoformat(),
            },
        )
        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("INSERT INTO patient_profiles", query)
        self.assertIn("ON CONFLICT (patient_id) DO UPDATE", query)
        self.assertEqual(parameters[-1], 42)
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)
        self.assertTrue(connection.closed)

    def test_patient_can_retrieve_saved_profile(self):
        updated_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
        connection = FakeConnection(
            one_results=[
                (
                    42,
                    "Fictional Patient",
                    "patient@example.test",
                    34,
                    "female",
                    "Fictional history",
                    "No known allergies",
                    updated_at,
                )
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get("/patient/profile")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["patient_id"], 42)
        self.assertEqual(response.json()["full_name"], "Fictional Patient")
        self.assertEqual(response.json()["known_allergies"], "No known allergies")
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            (self.patient["id"],),
        )
        self.assertTrue(connection.closed)

    def test_patient_can_update_existing_profile(self):
        connection = FakeConnection(
            one_results=[
                (42, 35, "prefer_not_to_say", "Updated fictional history", "", None),
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).put(
                "/patient/profile",
                json={
                    "age": 35,
                    "gender": "prefer_not_to_say",
                    "medical_history": "Updated fictional history",
                    "known_allergies": "",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["age"], 35)
        self.assertEqual(response.json()["known_allergies"], "")
        self.assertIn(
            "ON CONFLICT (patient_id) DO UPDATE",
            connection.cursor_instance.executions[0][0],
        )
        self.assertEqual(connection.commits, 1)

    def test_invalid_age_gender_and_text_are_rejected(self):
        invalid_profiles = (
            {"age": -1},
            {"age": 121},
            {"age": True},
            {"gender": "undisclosed-extra"},
            {"medical_history": "x" * 5001},
            {"known_allergies": "x" * 3001},
        )

        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid input reached database"),
        ) as get_connection:
            client = TestClient(main.app)
            for fields in invalid_profiles:
                body = {
                    "age": 34,
                    "gender": "female",
                    "medical_history": "",
                    "known_allergies": "",
                    **fields,
                }
                with self.subTest(fields=tuple(fields)):
                    response = client.put("/patient/profile", json=body)
                    self.assertEqual(response.status_code, 422)

        get_connection.assert_not_called()

    def test_patient_cannot_submit_protected_profile_fields(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Protected field reached database"),
        ) as get_connection:
            response = TestClient(main.app).put(
                "/patient/profile",
                json={
                    "age": 34,
                    "gender": "female",
                    "patient_id": 99,
                    "email": "other@example.test",
                    "role": "admin",
                },
            )

        self.assertEqual(response.status_code, 422)
        get_connection.assert_not_called()

    def test_profile_identity_uses_authenticated_id_not_query_parameter(self):
        connection = FakeConnection(
            one_results=[
                (
                    42,
                    "Fictional Patient",
                    "patient@example.test",
                    None,
                    None,
                    "",
                    "",
                    None,
                )
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get(
                "/patient/profile?patient_id=99"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["patient_id"], 42)
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            (self.patient["id"],),
        )

    def test_non_patient_roles_cannot_access_patient_profile(self):
        self.authenticate_as("researcher")
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Non-patient profile access reached database"),
        ) as get_connection:
            response = TestClient(main.app).get("/patient/profile")

        self.assertEqual(response.status_code, 403)
        get_connection.assert_not_called()

    def test_patient_cannot_read_another_patients_clinical_notes(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthorized patient access reached database"),
        ) as get_connection:
            response = TestClient(main.app).get(
                "/patients/99/clinical-notes"
            )

        self.assertEqual(response.status_code, 403)
        get_connection.assert_not_called()

    def test_patient_cannot_create_or_edit_clinician_notes(self):
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Patient note write reached database"),
        ) as get_connection:
            client = TestClient(main.app)
            create_response = client.post(
                "/patients/42/clinical-notes",
                json={"content": "Patient-authored note"},
            )
            edit_response = client.put(
                "/patients/42/clinical-notes/7",
                json={"content": "Attempt to edit a clinician note"},
            )

        self.assertEqual(create_response.status_code, 403)
        self.assertEqual(edit_response.status_code, 404)
        get_connection.assert_not_called()

    def test_clinician_can_add_note_with_authenticated_author(self):
        self.authenticate_as("clinician", user_id=11)
        clinician = {
            **self.patient,
            "id": 11,
            "name": "Fictional Clinician",
            "role": "clinician",
        }
        main.app.dependency_overrides[main.get_current_user] = lambda: clinician
        created_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
        connection = FakeConnection(
            one_results=[
                (7, 42, 11, "Fictional clinical note", created_at, created_at),
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).post(
                "/patients/42/clinical-notes",
                json={"content": " Fictional clinical note "},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["author_id"], 11)
        self.assertEqual(response.json()["author_name"], "Fictional Clinician")
        self.assertEqual(response.json()["content"], "Fictional clinical note")
        query, parameters = connection.cursor_instance.executions[0]
        self.assertIn("INSERT INTO clinical_notes", query)
        self.assertEqual(parameters, (11, "Fictional clinical note", 42))
        self.assertEqual(connection.commits, 1)
        self.assertEqual(connection.rollbacks, 0)

    def test_invalid_or_blank_clinical_note_is_rejected(self):
        self.authenticate_as("clinician", user_id=11)
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Invalid note reached database"),
        ) as get_connection:
            client = TestClient(main.app)
            for content in (" ", "x" * 5001):
                with self.subTest(length=len(content)):
                    response = client.post(
                        "/patients/42/clinical-notes",
                        json={"content": content},
                    )
                    self.assertEqual(response.status_code, 422)

        get_connection.assert_not_called()

    def test_clinician_cannot_add_note_to_nonexistent_patient(self):
        self.authenticate_as("clinician", user_id=11)
        connection = FakeConnection(one_results=[None])

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).post(
                "/patients/99/clinical-notes",
                json={"content": "Fictional note"},
            )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(connection.commits, 0)
        self.assertEqual(connection.rollbacks, 1)

    def test_patient_can_view_own_clinical_notes(self):
        created_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
        connection = FakeConnection(
            all_results=[
                [
                    (
                        7,
                        42,
                        11,
                        "Fictional Clinician",
                        "Fictional clinical note",
                        created_at,
                        created_at,
                    )
                ]
            ]
        )

        with patch.object(main, "get_db_connection", return_value=connection):
            response = TestClient(main.app).get(
                "/patients/42/clinical-notes"
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["notes"][0]["author_name"], "Fictional Clinician")
        self.assertEqual(
            connection.cursor_instance.executions[0][1],
            (42,),
        )

    def test_unauthenticated_users_cannot_access_patient_information(self):
        main.app.dependency_overrides.pop(main.get_current_user, None)
        with patch.object(
            main,
            "get_db_connection",
            side_effect=AssertionError("Unauthenticated request reached database"),
        ) as get_connection:
            client = TestClient(main.app)
            profile_response = client.get("/patient/profile")
            notes_response = client.get("/patients/42/clinical-notes")

        self.assertEqual(profile_response.status_code, 401)
        self.assertEqual(notes_response.status_code, 401)
        get_connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
